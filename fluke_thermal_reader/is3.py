"""Read Fluke ``.is3`` thermal videos.

An ``.is3`` file is a Matroska container with a standard H.264 track (the visible-light
camera), a ``V_FLUKE/HUFF`` track (the thermal frames, in a proprietary codec) and a
``FlukeAttachments.gpbenc`` protobuf attachment with the camera metadata and calibration.

``read_is3`` extracts the H.264 track, the audio track and the metadata, ``read_is3_frames``
decodes the thermal frames into temperatures and ``read_is3_frame_info`` reads what the
header of each frame says (its time, its measurement range). Fluke does not document the
codec: it was worked out from one Ti480P video and checked on 113 videos of two cameras (a
Ti480P and a Ti300), see ``docs/is3_video_codec_notes.md``.
"""

import mmap
import struct
import warnings
import wave
from collections.abc import Generator, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from ._protobuf import child, first, parse
from .is2 import (
    UnsupportedCameraError,
    _measurement_parameters,
    _ranges,
    _read_ir_data,
    camera_info,
    clock,
    display_settings,
    frame_header,
    frame_range,
    markers,
    range_limits,
    thermal_region,
)

# Matroska element IDs (https://www.matroska.org/technical/elements.html)
_MASTERS = frozenset(
    {
        0x18538067,  # Segment
        0x1549A966,  # Info
        0x1654AE6B,  # Tracks
        0x1F43B675,  # Cluster
        0xA0,  # BlockGroup
        0x1941A469,  # Attachments
    }
)
_TIMECODE_SCALE, _DURATION = 0x2AD7B1, 0x4489
_TRACK_ENTRY, _TRACK_NUMBER, _CODEC_ID, _VIDEO, _AUDIO = 0xAE, 0xD7, 0x86, 0xE0, 0xE1
_PIXEL_WIDTH, _PIXEL_HEIGHT = 0xB0, 0xBA
_SAMPLING_FREQUENCY, _CHANNELS, _BIT_DEPTH = 0xB5, 0x9F, 0x6264
_SIMPLE_BLOCK, _BLOCK = 0xA3, 0xA1
_ATTACHED_FILE, _FILE_NAME, _FILE_DATA = 0x61A7, 0x466E, 0x465C

_THERMAL_CODEC = "V_FLUKE/HUFF"
_PCM_CODEC = "A_PCM/INT/LIT"  # audio samples as they are: signed, little-endian


def _vint(buf: Any, pos: int, keep_marker: bool = False) -> tuple[int, int]:
    """Read an EBML variable-length integer at ``pos``; returns ``(value, next_pos)``."""
    length = 9 - int.from_bytes(buf[pos : pos + 1], "big").bit_length()
    if length > 8 or pos + length > len(buf):
        raise ValueError(f"Invalid or truncated EBML integer at offset {pos}")
    value = int.from_bytes(buf[pos : pos + length], "big")
    return (value if keep_marker else value & ((1 << (7 * length)) - 1)), pos + length


def _elements(
    buf: Any, start: int, end: int, enter: frozenset[int] = frozenset()
) -> Iterator[tuple[int, int, int]]:
    """Yield ``(element_id, data_start, data_end)`` for the elements in ``buf[start:end]``.
    An element whose id is in ``enter`` is not yielded: its children are, in its place."""
    pos, ends = start, [end]  # ends of the entered elements being read, innermost last
    while ends:
        end = ends[-1]
        if pos >= end:
            pos = ends.pop()
            continue
        element_id, pos = _vint(buf, pos, keep_marker=True)
        size_at = pos
        size, pos = _vint(buf, pos)
        unknown_size = size == (1 << (7 * (pos - size_at))) - 1
        data_end = end if unknown_size else pos + size
        if element_id in enter:
            # At the latest it ends where its parent does: one real video declares a Segment
            # 12 bytes longer than the file, and nothing is missing from it.
            ends.append(min(data_end, end))
        elif data_end > end or unknown_size:  # only elements that are entered may be open-ended
            raise ValueError(f"Element at offset {pos} runs past the end: truncated file?")
        else:
            yield element_id, pos, data_end
            pos = data_end


def _children(data: bytes) -> dict[int, bytes]:
    """Direct child elements of a (small) master element, as ``{element_id: payload}``."""
    return {element_id: data[a:b] for element_id, a, b in _elements(data, 0, len(data))}


_UNCHANGED = bytes.fromhex("0000 0100 0000 0100 0000")  # marker, N = 1, the entry (0, 1, 0)
_Frames = dict[int, list[tuple[int, int]]]  # track number -> (start, end) of each frame


def _float(data: bytes, name: str) -> float:
    if len(data) not in (4, 8):
        raise ValueError(f"Invalid Matroska {name}")
    return float(struct.unpack(">d" if len(data) == 8 else ">f", data)[0])


def _index(buf: Any) -> tuple[dict[int, dict[str, Any]], _Frames, Optional[float], bytes]:
    """Walk the container. Returns the tracks (``{number: {"codec", "size", "audio"}}``),
    where the frames of each track are, the duration in seconds and the Fluke attachment."""
    tracks: dict[int, dict[str, Any]] = {}
    frames: _Frames = {}
    scale, duration, attachment = 1_000_000, None, b""
    for element_id, a, b in _elements(buf, 0, len(buf), _MASTERS):
        if element_id in (_SIMPLE_BLOCK, _BLOCK):
            track, pos = _vint(buf, a)
            if pos + 3 > b:
                raise ValueError(f"Truncated Matroska block at offset {a}")
            if buf[pos + 2] & 0x06:  # after the int16 timecode: flags
                raise ValueError("Laced Matroska blocks are not supported")
            frames.setdefault(track, []).append((pos + 3, b))
        elif element_id == _TIMECODE_SCALE:
            if b - a > 8:
                raise ValueError(f"Invalid Matroska TimecodeScale at offset {a}")
            scale = int.from_bytes(buf[a:b], "big")
        elif element_id == _DURATION:
            duration = _float(buf[a:b], f"Duration at offset {a}")
        elif element_id == _TRACK_ENTRY:
            entry = _children(buf[a:b])
            if _TRACK_NUMBER not in entry:
                raise ValueError(f"Matroska track without a number at offset {a}")
            video = _children(entry.get(_VIDEO, b""))
            audio = _children(entry.get(_AUDIO, b""))
            rate = audio.get(_SAMPLING_FREQUENCY)
            tracks[int.from_bytes(entry[_TRACK_NUMBER], "big")] = {
                "codec": entry.get(_CODEC_ID, b"").decode("ascii", "replace"),
                "size": [
                    int.from_bytes(video.get(_PIXEL_WIDTH, b""), "big"),
                    int.from_bytes(video.get(_PIXEL_HEIGHT, b""), "big"),
                ],
                # Samples per second (8000 when not given, as Matroska says), channels (1
                # when not given) and bits per sample of an audio track.
                "audio": (
                    8000.0 if rate is None else _float(rate, f"SamplingFrequency at offset {a}"),
                    int.from_bytes(audio.get(_CHANNELS, b"\x01"), "big"),
                    int.from_bytes(audio.get(_BIT_DEPTH, b""), "big"),
                ),
            }
        elif element_id == _ATTACHED_FILE:
            entry = _children(buf[a:b])
            if b"fluke" in entry.get(_FILE_NAME, b"").lower():
                attachment = entry.get(_FILE_DATA, b"")
    if not attachment:  # the last element of the file: a file cut between two elements has none
        raise ValueError("No Fluke attachment: not a Fluke video, or a truncated file")
    return tracks, frames, None if duration is None else duration * scale / 1e9, attachment


def _is3_path(file_path: Union[str, Path]) -> Path:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() != ".is3":
        raise ValueError(f"Unsupported file format: {path.suffix}. Supported formats: .is3")
    return path


@contextmanager
def _mapped(path: Path) -> Iterator[mmap.mmap]:
    with open(path, "rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        yield buf


def read_is3(
    file_path: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    extract: bool = True,
) -> dict[str, Any]:
    """Read the metadata, the visible-light track and the audio track of a Fluke ``.is3``.

    Writes the visible-light track as a raw H.264 Annex-B stream (``<name>_visible.h264``)
    and the audio track, when there is one, as ``<name>_audio.wav``, next to the source file
    or into ``output_dir`` (created if missing); with ``extract=False`` nothing is written.
    Returns a dict with ``visible_video_path`` and ``audio_path``, ``Duration`` (seconds, as
    the container says), ``FrameCount``, ``StartDateTime``, ``EndDateTime`` and ``FrameRate``
    (from the camera's clock in the first and last frame: the real ones), ``VisibleSize``,
    ``size`` (``[width, height]`` of a thermal frame), ``ThermalRegion`` (``[left, top,
    right, bottom]``: the part of the visible picture, in its pixels, that the thermal
    picture covers according to the file; no parallax correction), ``ThermalCodecID``,
    ``AudioCodecID`` and ``AudioDuration``, the measurement parameters (``Emissivity``,
    ``BackgroundTemp``, ``Transmission``), ``Palette``, ``BlendLevel``, the ``markers``, the
    ``preview`` picture (JPEG ``bytes``) and the camera identification. Keys whose value is
    not present in the file are ``None``, except the measurement parameters, which fall back
    to 0.95, 20 °C and 1 (``read_is3_frames`` refuses a video without an emissivity). The
    thermal frames themselves come from ``read_is3_frames``, what changes from frame to
    frame from ``read_is3_frame_info``.
    """
    path = _is3_path(file_path)
    folder = Path(output_dir or path.parent)
    with _mapped(path) as buf:
        tracks, frames, duration, attachment = _index(buf)
        # Fields 1, 2, 4 and 7 of the attachment are the IRImageInfo, the markers, the
        # CameraInfo and the VLImageInfo of an .is2 file; field 6 is a JPEG. They describe
        # the camera some time before the recording started, not its first frame.
        fields = parse(attachment)
        image_info = child(fields, 1)
        settings = display_settings(image_info)
        preview = first(fields, 6, b"", bytes)
        result: dict[str, Any] = {
            "FileName": path.name,
            "Duration": duration,
            # Of the pictures: an audio track, where there is one, has its own number of blocks.
            "FrameCount": max(
                (len(frames.get(n, ())) for n, t in tracks.items() if t["codec"].startswith("V_")),
                default=0,
            ),
            "StartDateTime": None,
            "EndDateTime": None,
            "FrameRate": None,
            "visible_video_path": None,
            "VisibleSize": None,
            "size": None,
            "ThermalRegion": None,
            "ThermalCodecID": None,
            "audio_path": None,
            "AudioCodecID": None,
            "AudioDuration": None,
            "Palette": settings["Palette"],
            "BlendLevel": settings["BlendLevel"],
            "markers": markers(first(fields, 2, b"", bytes)),
            "preview": preview if preview.startswith(b"\xff\xd8") else None,
        }
        result.update(camera_info(first(fields, 4, b"", bytes))[0])
        result["Emissivity"], result["BackgroundTemp"], result["Transmission"] = (
            _measurement_parameters(image_info)
        )
        visible: list[tuple[int, int]] = []
        sound: list[tuple[int, int]] = []
        rate, channels = 0, 0
        for number, track in tracks.items():
            codec, blocks = track["codec"], frames.get(number, [])
            if codec.startswith("V_MPEG"):
                result["VisibleSize"], visible = track["size"], blocks
            elif codec.startswith("V_FLUKE"):
                width, rows = track["size"]  # the first row of a frame is a header
                result["ThermalCodecID"], result["size"] = codec, [width, max(rows - 1, 0)]
                result.update(_recording_time(buf, blocks, width, rows))
            elif codec.startswith("A_"):
                result["AudioCodecID"] = codec
                hertz, count, bits = track["audio"]
                size = sum(b - a for a, b in blocks)
                # 16-bit PCM is the only audio seen (8000 Hz, one channel): nothing else is
                # written, nor numbers that are no sound or that a WAV header cannot hold. The
                # blocks end to end are one stream without gaps; their timecodes are not used
                # (each is the time at the end of its block).
                if (
                    codec == _PCM_CODEC
                    and bits == 16
                    and 1 <= hertz <= 1_000_000
                    and 1 <= count <= 255
                    and size < 1 << 32
                ):
                    sound, rate, channels = blocks, round(hertz), count
                    result["AudioDuration"] = size / (2 * count * hertz)
        result["ThermalRegion"] = thermal_region(
            first(fields, 7, b"", bytes), result["VisibleSize"]
        )
        # Written last: a damaged file leaves nothing behind.
        if extract and visible:
            folder.mkdir(parents=True, exist_ok=True)
            result["visible_video_path"] = str(folder / f"{path.stem}_visible.h264")
            with open(result["visible_video_path"], "wb") as out:
                out.writelines(buf[a:b] for a, b in visible)
        if extract and sound:
            folder.mkdir(parents=True, exist_ok=True)
            result["audio_path"] = str(folder / f"{path.stem}_audio.wav")
            with wave.open(result["audio_path"], "wb") as audio:
                audio.setnchannels(channels)
                audio.setsampwidth(2)
                audio.setframerate(rate)
                for a, b in sound:
                    audio.writeframesraw(buf[a:b])
    return result


def _recording_time(
    buf: Any, blocks: list[tuple[int, int]], width: int, rows: int
) -> dict[str, Any]:
    """When the first and the last thermal frame were recorded, by the camera's clock, and
    the mean frame rate between them. The container cannot tell: it stamps the pictures 1/9 s
    apart whatever time passed, and a Ti300 usually records 7.3 to 8.4 pictures a second."""
    if not blocks:
        return {}
    try:
        start, end = (
            clock(child(frame_header(row.astype("<u2").tobytes()), 3))
            for row in _decoded(buf, blocks, (0, len(blocks) - 1), width * rows, width)
        )
    except ValueError:  # frames this reader does not decode: the rest of the result stands
        return {}
    rate = (
        (len(blocks) - 1) / (end - start).total_seconds() if start and end and end > start else None
    )
    return {"StartDateTime": start, "EndDateTime": end, "FrameRate": rate}


def read_is3_frames(
    file_path: Union[str, Path], start: int = 0, stop: Optional[int] = None, step: int = 1
) -> Generator[np.ndarray, None, None]:
    """Decode the thermal frames of a Fluke ``.is3`` video, one at a time.

    Yields each frame as a 2D ``float64`` array of temperatures in °C, shape
    ``(height, width)``, computed like the ``data`` of ``read_is2`` with the emissivity,
    background temperature and transmission stored in the video. ``start``, ``stop`` and
    ``step`` select frames like a slice does (``start=-1`` is the last frame); skipped frames
    are only decoded when a selected one depends on them, which is at most back to the
    previous keyframe. A whole video does not fit in memory as an array: reduce each frame as
    it comes.

    Cameras now and then record a frame that is not a picture, or only the top of one (one to
    three frames in 19 of the 45 Ti300 videos read, none in the 68 Ti480P ones). Such a frame
    is yielded as all ``NaN``, with a warning.
    """
    path = _is3_path(file_path)
    if step < 1:
        raise ValueError("step must be 1 or more")
    return _frames(path, start, stop, step)


def read_is3_frame_info(
    file_path: Union[str, Path], start: int = 0, stop: Optional[int] = None, step: int = 1
) -> Generator[dict[str, Any], None, None]:
    """Read what the header of each thermal frame of a Fluke ``.is3`` video says.

    Yields one dict per frame, selected like ``read_is3_frames`` does (so the two can be
    zipped): ``Index``, ``Time`` (the camera's clock when the frame was recorded, a
    ``datetime`` without time zone), ``MeasurementRange`` and ``RangeLimits`` (the range the
    frame was taken in: it changes during a video), ``DisplayRange`` (the colour scale the
    camera was showing) and ``Distance`` (metres). Only the first row of each frame is
    decoded, which takes about 2 ms a frame. Everything but ``Index`` is ``None`` for a
    frame without a header; a picture that stops part way (see ``read_is3_frames``) has one.

    ``Time`` is what tells how much time passed: the container stamps the frames 1/9 s apart
    even when the camera recorded fewer (a Ti300 usually does 7.3 to 8.4 a second). The clock runs
    right over a video but single frames are stamped up to a few tenths of a second late.
    """
    path = _is3_path(file_path)
    if step < 1:
        raise ValueError("step must be 1 or more")
    return _frame_info(path, start, stop, step)


def _thermal_track(
    path: Path, tracks: dict[int, dict[str, Any]], frames: _Frames
) -> tuple[int, int, list[tuple[int, int]]]:
    """Width, rows (the first one is a header) and blocks of the thermal track."""
    number = next((n for n, track in tracks.items() if track["codec"] == _THERMAL_CODEC), None)
    if number is None:
        raise UnsupportedCameraError(f"No {_THERMAL_CODEC} thermal track in {path.name}.")
    width, rows = tracks[number]["size"]
    return width, rows, frames.get(number, [])


def _decoded(
    buf: Any,
    blocks: list[tuple[int, int]],
    indices: Iterable[int],
    count: int,
    limit: Optional[int] = None,
) -> Iterator[np.ndarray]:
    """Decode the frames ``indices`` (ascending) of a thermal track, or their first ``limit``
    samples. Frames in between are only decoded when a wanted one depends on them."""
    samples: Optional[np.ndarray] = None
    decoded = -1  # index of the frame `samples` holds
    for index in indices:
        # A delta frame (first payload byte 0) needs every frame since the last one that is
        # not.
        begin = index
        while begin > decoded + 1 and buf[blocks[begin][0] : blocks[begin][0] + 1] == b"\x00":
            begin -= 1
        for a, b in blocks[begin : index + 1]:
            samples = _decode_frame(buf[a:b], samples, count, limit)
        decoded = index
        assert samples is not None
        yield samples


def _frame_info(
    path: Path, start: int, stop: Optional[int], step: int
) -> Generator[dict[str, Any], None, None]:
    with _mapped(path) as buf:
        tracks, frames, _, attachment = _index(buf)
        width, rows, blocks = _thermal_track(path, tracks, frames)
        ranges = _ranges(first(parse(attachment), 5, b"", bytes))
        indices = range(*slice(start, stop, step).indices(len(blocks)))
        for index, row in zip(indices, _decoded(buf, blocks, indices, width * rows, width)):
            header = frame_header(row.astype("<u2").tobytes())
            settings = display_settings(header)
            calibration_range = ranges[0] if len(ranges) == 1 else frame_range(ranges, header)
            yield {
                "Index": index,
                "Time": clock(child(header, 3)),
                **range_limits(calibration_range if header else None),
                "DisplayRange": settings["DisplayRange"],
                "Distance": settings["Distance"],
            }


def _frames(
    path: Path, start: int, stop: Optional[int], step: int
) -> Generator[np.ndarray, None, None]:
    with _mapped(path) as buf:
        tracks, frames, _, attachment = _index(buf)
        width, rows, blocks = _thermal_track(path, tracks, frames)
        # Fields 1 and 5 of the attachment are the IRImageInfo and CalibrationData of an .is2.
        fields = parse(attachment)
        image_info = child(fields, 1)
        calibration = first(fields, 5, b"", bytes)
        if 10 not in image_info:  # as for .is2: it decides the result, never assume one
            raise UnsupportedCameraError(f"No emissivity in the attachment of {path.name}.")
        emissivity, background, transmission = _measurement_parameters(image_info)

        indices = range(*slice(start, stop, step).indices(len(blocks)))
        for index, samples in zip(indices, _decoded(buf, blocks, indices, width * rows)):
            # A decoded frame is laid out like the IR.data of an .is2: header row, then counts.
            raw = samples.astype("<u2").tobytes()
            if frame_header(raw[: 2 * width]) and samples[width:].all():
                yield _read_ir_data(
                    raw,
                    calibration,
                    image_info,
                    (width, rows - 1),
                    emissivity * transmission,
                    background,
                )[0]
            else:
                # Not a decoding error: the camera stored a stretch of its memory in place of
                # a frame, or a picture that stops part way and goes on as counts of 0 (which
                # no measurement gives). The frames after it are coded as differences from it.
                warnings.warn(
                    f"Frame {index} of {path.name} is not a picture, or only part of one (no "
                    "frame header, or counts of 0): returned as NaN.",
                    stacklevel=2,
                )
                yield np.full((rows - 1, width), np.nan)


def _decode_frame(
    payload: bytes, previous: Optional[np.ndarray], count: int, limit: Optional[int] = None
) -> np.ndarray:
    """Decode one ``V_FLUKE/HUFF`` frame into its ``count`` ``uint16`` samples, or into the
    first ``limit`` of them (``previous`` is then the same part of the previous frame).

    The payload is a 2-byte marker, an int16 N, N table entries of three int16 (code, code
    length, value) and a bitstream that is read least significant bit first. An entry matches
    when the next ``length`` bits equal the low bits of its code; the last entry is an escape,
    followed by the symbol itself as 16 bits. Symbols are differences: to the previous sample
    in a keyframe (marker 01 01), to the same sample of the previous frame otherwise (00 01).
    Two more kinds of frame hold no such stream: the samples as they are (first byte 02), and
    "same as the previous frame" (00 00).
    """
    marker, entries = payload[:2], int.from_bytes(payload[2:4], "little")
    wanted = count if limit is None else limit
    if marker in (b"\x02\x00", b"\x02\x01"):  # not coded: bytes 2-3 mean nothing here
        if len(payload) != 4 + 2 * count or wanted > count:
            raise ValueError(f"Truncated {_THERMAL_CODEC} frame")
        return np.frombuffer(payload, "<u2", wanted, 4)
    # Seen in one form only: a table of the single code 0 for the symbol 0, then 0 bits.
    if (
        previous is not None
        and len(payload) == len(_UNCHANGED) + 2 * -(-count // 16)
        and payload.startswith(_UNCHANGED)
        and not any(payload[len(_UNCHANGED) :])
    ):
        return previous
    if len(marker) == 2 and marker not in (b"\x01\x01", b"\x00\x01"):  # before trusting N
        raise UnsupportedCameraError(f"Unknown {_THERMAL_CODEC} frame type {marker.hex()!r}.")
    if not entries or len(payload) < 4 + 6 * entries:
        raise ValueError(f"Truncated {_THERMAL_CODEC} frame")
    if not marker[0] and previous is None:
        raise ValueError(f"The first {_THERMAL_CODEC} frame is not a keyframe")
    table = np.frombuffer(payload, "<i2", 3 * entries, 4).reshape(-1, 3)
    code, length, value = table.T.astype(np.int64)
    if length.min() < 1 or length.max() > 16:
        raise ValueError(f"Corrupt {_THERMAL_CODEC} frame: code length outside 1..16")

    # entry_of[w]: the entry matching a 16-bit window w of the stream (bit 0 is read first).
    entry_of = np.full(1 << 16, -1, np.int32)
    for entry, (bits, size) in enumerate(zip(code.tolist(), length.tolist())):
        entry_of[bits & ((1 << size) - 1) :: 1 << size] = entry
    if (entry_of < 0).any() or (65536 >> length).sum() != 65536:
        raise ValueError(f"Corrupt {_THERMAL_CODEC} frame: the table is not a prefix code")

    # window[p]: the 16 bits starting at bit p, for every p (and a little past the end, where
    # the 16 bits after an escape may reach). A symbol takes 32 bits at most.
    body = payload[4 + 6 * entries :] if limit is None else payload[4 + 6 * entries :][: 4 * limit]
    stream = np.zeros(len(body) + 4, np.uint32)
    stream[:-4] = np.frombuffer(body, np.uint8)
    three_bytes = stream[:-2] | stream[1:-1] << 8 | stream[2:] << 16
    window = ((three_bytes[:, None] >> np.arange(8, dtype=np.uint32)) & 0xFFFF).ravel()

    # Where each symbol starts. Only this walk is sequential: a symbol's position depends on
    # the lengths of all those before it.
    advance = length.astype(np.uint8)
    advance[-1] += 16  # the escape and its 16-bit symbol
    step = advance[entry_of][window].tobytes()
    is_start, position = bytearray(len(step)), 0
    try:
        for _ in range(wanted):
            is_start[position] = 1
            position += step[position]
    except IndexError:  # ran off the end
        position = -1
    # The symbols end inside the stream, and a whole frame uses it up but for the padding to
    # 16 bits.
    spare = 8 * len(body) - position
    if position < 0 or spare < 0 or (limit is None and spare >= 16):
        raise ValueError(f"Corrupt or truncated {_THERMAL_CODEC} frame")

    starts = np.flatnonzero(np.frombuffer(is_start, np.uint8))
    entry = entry_of[window[starts]]
    symbols = value[entry]
    escaped = entry == entries - 1
    symbols[escaped] = window[starts[escaped] + length[-1]]
    if marker[0]:  # keyframe: running sum, continuing across row ends
        return np.cumsum(symbols).astype(np.uint16)
    return (previous + symbols).astype(np.uint16)
