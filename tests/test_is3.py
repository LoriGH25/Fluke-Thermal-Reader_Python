"""``read_is3``, ``read_is3_frames`` and ``read_is3_frame_info`` on videos that the tests write."""

import struct
import wave
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from builders import (
    BOTH_RANGES,
    HEIGHT,
    HIGH_RANGE,
    HUFF_REPEAT,
    LOW_RANGE,
    TEMPERATURES,
    VIDEO_MARKERS,
    WIDE,
    WIDE_TEMPERATURES,
    WIDTH,
    calibration,
    camera_info,
    clip,
    clock,
    encode,
    huff_frame,
    is3_video,
    jpeg,
    raw_frame,
    sint,
    unchanged,
)
from fluke_thermal_reader import (
    UnsupportedCameraError,
    is3,
    read_is3,
    read_is3_frame_info,
    read_is3_frames,
)
from fluke_thermal_reader._huff import decode_frame
from fluke_thermal_reader.cli import main


def test_is3_extracts_visible_track_and_metadata_synthetic(tmp_path, capsys):
    frames = [b"\x00\x00\x00\x01first", b"\x00\x00\x00\x01second"]
    path = tmp_path / "CLIP.IS3"  # cameras write upper-case extensions
    # A 640x720 picture (sizes are stored doubled): a 480x540 part with its corner at 80, 90.
    visible_info = encode((1, 1280), (2, 1440), (17, 960), (18, 1080), (15, 160), (16, 180))
    is3_video(path, frames, [b"thermal"] * 2, encode((4, camera_info()), (7, visible_info)))
    video = read_is3(path, output_dir=tmp_path / "out")
    assert Path(video["visible_video_path"]) == tmp_path / "out" / "CLIP_visible.h264"
    assert (tmp_path / "out" / "CLIP_visible.h264").read_bytes() == b"".join(frames)
    assert (video["Duration"], video["FrameCount"]) == (5.0, 2)
    assert (video["VisibleSize"], video["size"]) == ([640, 480], [640, 480])
    assert video["ThermalRegion"] == [80, 60, 560, 420]  # in pixels of the visible picture
    for attachment in (encode((4, camera_info())), encode((7, encode((1, 1280))))):
        other = is3_video(tmp_path / "other.is3", frames, [b"thermal"] * 2, attachment)
        assert read_is3(other, output_dir=tmp_path / "out")["ThermalRegion"] is None
    is3_video(tmp_path / "other.is3", frames, [b"thermal"], encode((7, encode((17, 1.5)))))
    with pytest.raises(ValueError, match="unexpected type"):  # a size that is not a whole number
        read_is3(tmp_path / "other.is3", output_dir=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()  # nothing is left behind
    assert (video["CameraModel"], video["ThermalCodecID"]) == ("TiTest", "V_FLUKE/HUFF")
    assert (video["FileName"], video["CameraManufacturer"]) == ("CLIP.IS3", "Fluke")
    # Thermal frames that cannot be decoded cost what only they can tell, nothing else.
    assert video["StartDateTime"] is video["EndDateTime"] is video["FrameRate"] is None
    assert video["markers"] == [] and video["preview"] is None and video["audio_path"] is None
    # What the command line refuses it refuses before reading: nothing is written.
    assert main([str(path), "--export-csv", str(tmp_path / "out.csv")]) == 1
    assert "Only .is2" in capsys.readouterr().err
    assert not (tmp_path / "CLIP_visible.h264").exists()
    assert main([str(tmp_path / "x.mkv")]) == 1 and ".is3" in capsys.readouterr().err
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "5.0 s, 2 frames" in out and "640 x 480 -> " in out  # sizes as for an image
    assert (tmp_path / "CLIP_visible.h264").exists()  # default: next to the source


def _decoder_calls(monkeypatch):
    """A list that fills with what the readers ask of the frame decoder: payload, previous
    frame, samples and limit of each call."""
    calls = []

    def spy(*asked, **more):
        calls.append(asked)
        return decode_frame(*asked, **more)

    monkeypatch.setattr(is3, "decode_frame", spy)
    return calls


def test_is3_thermal_frames_synthetic(tmp_path, monkeypatch):
    info = encode((10, 0.9), (11, 90.0), (12, 0.8))  # effective emissivity 0.72
    attachment = encode((1, info), (4, camera_info()), (5, calibration(*BOTH_RANGES)))
    # (object temperatures, calibration curve, header flags = 511 - range number)
    scenes = [
        (TEMPERATURES, LOW_RANGE, 511),
        (TEMPERATURES[::-1], LOW_RANGE, 511),
        (TEMPERATURES[::-1], LOW_RANGE, 511),
        (TEMPERATURES, HIGH_RANGE, 507),  # the camera switched measurement range
        (TEMPERATURES[::-1], HIGH_RANGE, 507),
    ]
    raw = [np.frombuffer(raw_frame(t, s, 0.72, 90.0, flags), "<u2") for t, s, flags in scenes]
    frames = [
        huff_frame(raw[0]),
        huff_frame(raw[1], raw[0]),
        huff_frame(raw[2], raw[1], HUFF_REPEAT),
        huff_frame(raw[3]),
        huff_frame(raw[4], raw[3]),
    ]
    size = (WIDTH, HEIGHT + 1)
    path = is3_video(tmp_path / "clip.is3", [], frames, attachment, size)

    decoded = list(read_is3_frames(path))
    assert len(decoded) == 5 and decoded[0].shape == (HEIGHT, WIDTH)
    assert decoded[0].dtype == np.float64
    for frame, (temperatures, _, _) in zip(decoded, scenes):
        np.testing.assert_allclose(frame.ravel(), temperatures, atol=0.5)
    # Selected frames come out the same whatever was skipped: delta frames are decoded from
    # their keyframe.
    for selection in [
        (2, None, 1),
        (-1, None, 1),
        (1, 4, 1),
        (0, None, 2),
        (2, None, 2),
        (4, 9, 3),
    ]:
        chosen, expected = list(read_is3_frames(path, *selection)), decoded[slice(*selection)]
        assert len(chosen) == len(expected) > 0
        assert all(np.array_equal(a, b) for a, b in zip(chosen, expected))
    assert list(read_is3_frames(path, 5)) == []
    # ... and nothing else is decoded: frame 4 needs its keyframe, frame 3, and no more.
    calls = _decoder_calls(monkeypatch)
    assert len(list(read_is3_frames(path))) == len(calls) == 5
    assert len(list(read_is3_frames(path, 4))) == 1 and len(calls) == 5 + 2
    monkeypatch.undo()

    video = read_is3(path)
    assert (video["size"], video["FrameCount"]) == ([WIDTH, HEIGHT], 5)
    assert (video["Emissivity"], video["BackgroundTemp"], video["Transmission"]) == (0.9, 90.0, 0.8)
    assert video["visible_video_path"] is None  # no visible-light frames in this file

    with pytest.raises(FileNotFoundError):
        read_is3_frames(tmp_path / "missing.is3")  # before the first frame is asked for
    for step in (0, -1):
        with pytest.raises(ValueError, match="step"):
            read_is3_frames(path, step=step)
    with pytest.raises(ValueError, match="keyframe"):
        next(read_is3_frames(is3_video(tmp_path / "a.is3", [], frames[1:], attachment, size)))
    with pytest.raises(UnsupportedCameraError, match="emissivity"):
        next(read_is3_frames(is3_video(tmp_path / "b.is3", [], frames, encode((4, b"")), size)))
    no_curves = encode((1, info), (5, encode((3, 1))))  # a number where a range belongs
    with pytest.raises(ValueError, match="Not a protobuf message"):
        next(read_is3_frames(is3_video(tmp_path / "d.is3", [], frames, no_curves, size)))
    with pytest.raises(ValueError, match="Not a protobuf message"):  # whatever is selected
        list(read_is3_frames(tmp_path / "d.is3", len(frames)))
    other = tmp_path / "c.is3"
    other.write_bytes(path.read_bytes().replace(b"V_FLUKE/HUFF", b"V_OTHER/CODE"))
    with pytest.raises(UnsupportedCameraError, match="thermal track"):
        next(read_is3_frames(other))


def test_is3_each_reader_has_arrays_of_its_own(tmp_path, monkeypatch):
    # The decoder's large arrays are kept from frame to frame, but by the reader that asked for
    # the frames: two of them may run in two threads.
    attachment = encode((1, encode((10, 0.9), (11, 22.0))), (5, calibration(*BOTH_RANGES)))
    raw = np.frombuffer(raw_frame(TEMPERATURES, LOW_RANGE, 0.9, 22.0, 511), "<u2")
    frames = [huff_frame(raw), huff_frame(raw, raw)]
    path = is3_video(tmp_path / "clip.is3", [], frames, attachment, (WIDTH, HEIGHT + 1))
    kept = []

    def spy(*asked, scratch):
        kept.append(scratch)
        return decode_frame(*asked, scratch=scratch)

    monkeypatch.setattr(is3, "decode_frame", spy)
    for _ in range(2):
        assert len(list(read_is3_frames(path))) == 2
    assert kept[0] is kept[1] and kept[2] is kept[3] and kept[0] is not kept[2]


def test_picture_of_more_rows_than_are_converted_at_once(tmp_path):
    # 70 rows, not a multiple of the 32 converted together, no two alike, and with fewer count
    # values than pixels. And a picture of no rows: nothing to convert, no error.
    attachment = encode((1, encode((10, 0.9), (11, 22.0))), (5, calibration(*BOTH_RANGES[:1])))
    scene = np.linspace(30.0, 38.0, 70 * WIDTH)
    frame = raw_frame(scene, LOW_RANGE, 0.9, 22.0, 511)
    counts = np.frombuffer(frame, "<u2")[WIDTH:]
    assert int(counts.max()) - int(counts.min()) < counts.size
    path = is3_video(tmp_path / "a.is3", [], [b"\x02\x00\x00\x00" + frame], attachment, (WIDTH, 71))
    np.testing.assert_allclose(next(read_is3_frames(path)).ravel(), scene, atol=0.02)
    empty = b"\x02\x00\x00\x00" + frame[: 2 * WIDTH]
    path = is3_video(tmp_path / "b.is3", [], [empty], attachment, (WIDTH, 1))
    assert next(read_is3_frames(path)).shape == (0, WIDTH)


def test_is3_frames_stored_unchanged_or_not_pictures(tmp_path, monkeypatch):
    info = encode((10, 0.9), (11, 22.0), (12, 1.0))
    attachment = encode((1, info), (4, camera_info()), (5, calibration(*BOTH_RANGES)))
    scenes = TEMPERATURES, TEMPERATURES[::-1]
    hot, cold = (np.frombuffer(raw_frame(t, LOW_RANGE, 0.9, 22.0, 511), "<u2") for t in scenes)
    junk = np.arange(1, hot.size + 1, dtype=np.uint16) * 257  # its first row is no header
    cut = np.where(np.arange(hot.size) < 3 * WIDTH, hot, 0)  # a header, a picture cut short
    frames = [
        huff_frame(hot),
        b"\x02\x00\x00\x00" + cold.tobytes(),  # stored as it is, where coding would not pay
        huff_frame(hot, cold),  # the difference from that frame, not from the keyframe
        unchanged(hot.size),
        huff_frame(junk, hot),  # the camera's own picture turns into junk for two frames
        unchanged(hot.size),
        huff_frame(cold, junk),  # and back: what comes after is still right
        huff_frame(cut, cold),
    ]
    path = tmp_path / "clip.is3"
    is3_video(path, [b"visible"] * 8, frames, attachment, (WIDTH, HEIGHT + 1), audio=[b"pcm"] * 9)

    with pytest.warns(UserWarning, match="not a picture") as caught:
        decoded = list(read_is3_frames(path))
    assert [str(warning.message).split()[1] for warning in caught] == ["4", "5", "7"]
    not_pictures = [bool(np.isnan(frame).all()) for frame in decoded]
    assert not_pictures == [False] * 4 + [True] * 2 + [False, True]
    assert decoded[4].shape == (HEIGHT, WIDTH) and decoded[4].dtype == np.float64
    for index, temperatures in zip((0, 1, 2, 3, 6), (0, 1, 0, 0, 1)):
        np.testing.assert_allclose(decoded[index].ravel(), scenes[temperatures], atol=0.5)
    # Frame 3 needs the frames since the stored one, and no more.
    calls = _decoder_calls(monkeypatch)
    assert np.array_equal(next(read_is3_frames(path, 3)), decoded[3]) and len(calls) == 3
    assert read_is3(path)["FrameCount"] == 8  # pictures: the audio track has more blocks


def test_is3_one_count_of_zero_is_enough(tmp_path):
    attachment = encode(
        (1, encode((10, 0.9), (11, 22.0))), (4, camera_info()), (5, calibration(*BOTH_RANGES))
    )
    raw = np.frombuffer(raw_frame(TEMPERATURES, LOW_RANGE, 0.9, 22.0, 511), "<u2")
    frames = [raw.copy() for _ in range(5)]
    frames[1][WIDTH] = 0  # the first count
    frames[2][-1] = 0  # the last
    frames[3][3 * WIDTH + 2] = 0  # one in between
    # A first row that is the start of a longer message: memory, not a header.
    row = encode((1, encode((1, 0), (2, 511), (30, b"\x01" * 14))))
    assert len(row) == 2 * WIDTH + 8
    frames[4][: len(row) // 2] = np.frombuffer(row, "<u2")
    assert 0 not in frames[4][WIDTH:]
    stored = [b"\x02\x00\x00\x00" + frame.tobytes() for frame in frames]
    path = is3_video(tmp_path / "clip.is3", [], stored, attachment, (WIDTH, HEIGHT + 1))
    with pytest.warns(UserWarning, match="not a picture") as caught:
        decoded = list(read_is3_frames(path))
    assert [bool(np.isnan(frame).all()) for frame in decoded] == [False] + [True] * 4
    # Each warning points at the line that asked for the frame, not into the library.
    assert len(caught) == 4 and {warning.filename for warning in caught} == {__file__}


def test_is3_frame_info_recording_time_and_audio(tmp_path, monkeypatch):
    start = datetime(2018, 9, 16, 23, 59, 59, 900000)  # the clock passes midnight
    times = [start + timedelta(milliseconds=ms) for ms in (0, 111, 151, 1500, 1611)]

    def picture(index, flags, segments, display=(20.0, 400.0), distance=588.68):
        info = (
            (3, clock(times[index])),
            (14, encode((6, display[0]), (7, display[1]))),
            (19, encode((1, distance))),
        )
        data = raw_frame(WIDE_TEMPERATURES, segments, 0.9, 22.0, flags, index, info, WIDE)
        return np.frombuffer(data, "<u2")

    raw = [
        picture(0, 511, LOW_RANGE),
        picture(1, 511, LOW_RANGE, distance=-1.0),  # no distance measured
        picture(2, 507, HIGH_RANGE, display=(-273.15, 1.5)),  # a new range: no colour scale yet
        np.arange(1, 5 * WIDE + 1, dtype=np.uint16) * 257,  # not a picture: no header
        picture(4, 507, HIGH_RANGE),
    ]
    frames = [
        huff_frame(raw[0]),
        huff_frame(raw[1], raw[0]),
        b"\x02\x00\x00\x00" + raw[2].tobytes(),
        huff_frame(raw[3], raw[2]),
        huff_frame(raw[4], raw[3]),
    ]
    image_info = encode(
        (3, clock(start - timedelta(seconds=51))),  # some time before the recording
        (10, 0.9),
        (11, 22.0),
        (12, 1.0),
        (13, encode((1, sint(165)))),
        (14, encode((2, 19), (6, 5.0), (7, 6.0))),
    )
    camera = camera_info(
        None, (WIDE, 4), (20, encode((1, sint(2017)), (2, sint(2)), (3, sint(7)), (4, 0)))
    )
    attachment = encode(
        (1, image_info),
        (2, VIDEO_MARKERS),
        (4, camera),
        (5, calibration(*BOTH_RANGES)),
        (6, jpeg(640, 480)),
    )
    sounds = [np.arange(888, dtype="<i2").tobytes(), np.arange(-896, 0, dtype="<i2").tobytes()]
    path = tmp_path / "clip.is3"
    is3_video(path, [b"visible"] * 5, frames, attachment, (WIDE, 5), sounds, (8000.0, 1, 16))

    low = {"MeasurementRange": [-20.0, 400.0], "RangeLimits": [-30.0, 410.0]}
    high = {"MeasurementRange": [-20.0, 650.0], "RangeLimits": [-30.0, 660.0]}
    shown = {"DisplayRange": [20.0, 400.0], "Distance": 0.58868}
    nothing = dict.fromkeys(("MeasurementRange", "RangeLimits", "DisplayRange", "Distance"))
    expected = [
        {"Index": 0, "Time": times[0], **low, **shown},
        {"Index": 1, "Time": times[1], **low, **shown, "Distance": None},
        {"Index": 2, "Time": times[2], **high, **shown, "DisplayRange": None},
        {"Index": 3, "Time": None, **nothing},
        {"Index": 4, "Time": times[4], **high, **shown},
    ]
    info = list(read_is3_frame_info(path))
    assert info == expected
    assert info[0]["MeasurementRange"] is not info[1]["MeasurementRange"]  # each its own list
    assert [list(frame) for frame in info] == [list(expected[0])] * 5  # the keys, in this order
    for selection in [
        (2, None, 1),
        (-1, None, 1),
        (1, 4, 1),
        (0, None, 2),
        (4, 9, 3),
        (5, None, 1),
    ]:
        assert list(read_is3_frame_info(path, *selection)) == expected[slice(*selection)]
    # It goes with read_is3_frames frame by frame ...
    with pytest.warns(UserWarning, match="Frame 3"):
        decoded = list(read_is3_frames(path))
    assert [bool(np.isnan(frame).all()) for frame in decoded] == [False, False, False, True, False]
    for frame, limits in zip(decoded[:3], (low, low, high)):
        assert limits["RangeLimits"][0] <= frame.min() and frame.max() <= limits["RangeLimits"][1]
    # ... but decodes the header rows only, of the frames it needs only.
    calls = _decoder_calls(monkeypatch)
    assert list(read_is3_frame_info(path, 4)) == expected[4:]
    assert [call[2:] for call in calls] == [(5 * WIDE, WIDE)] * 3  # the stored frame, and on
    monkeypatch.undo()
    for step in (0, -1):
        with pytest.raises(ValueError, match="step"):
            read_is3_frame_info(path, step=step)
    with pytest.raises(FileNotFoundError):
        read_is3_frame_info(tmp_path / "missing.is3")  # before the first frame is asked for

    video = read_is3(path, output_dir=tmp_path / "out")
    # The camera's clock in the first and last frame, not the 2.5 s the container declares.
    assert (video["StartDateTime"], video["EndDateTime"]) == (times[0], times[4])
    assert video["FrameRate"] == pytest.approx(4 / 1.611) and video["FrameCount"] == 5
    assert video["CalibrationDate"] == date(2017, 2, 7) and video["FirmwareVersion"] is None
    assert video["Palette"] == 19 and video["BlendLevel"] == 165 / 255
    assert video["preview"] == jpeg(640, 480)
    assert [(m["role"], m["shape"], m["points"]) for m in video["markers"]] == [
        ("center_point", "point", [[15, 1]]),
        ("center_box", "box", [[8, 1], [23, 2]]),
        ("hot_point", "point", None),
        ("cold_point", "point", None),
    ]
    assert video["markers"][0]["visible"] is True and video["markers"][1]["name"] == "Spotbox"
    # The audio blocks end to end, as a WAV file.
    assert Path(video["audio_path"]) == tmp_path / "out" / "clip_audio.wav"
    assert video["AudioCodecID"] == "A_PCM/INT/LIT" and video["AudioDuration"] == (888 + 896) / 8000
    with wave.open(video["audio_path"]) as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (8000, 1, 2)
        assert audio.readframes(audio.getnframes()) == b"".join(sounds)
    assert (tmp_path / "out" / "clip_visible.h264").read_bytes() == b"visible" * 5

    # Nothing is written unless asked for; the rest of the result is the same.
    quiet = read_is3(path, output_dir=tmp_path / "none", extract=False)
    assert not (tmp_path / "none").exists() and not (tmp_path / "clip_audio.wav").exists()
    assert quiet["visible_video_path"] is quiet["audio_path"] is None
    written = {"visible_video_path", "audio_path"}
    assert {k: v for k, v in quiet.items() if k not in written} == {
        k: v for k, v in video.items() if k not in written
    }
    # Sound in a form that was never seen is named, not written.
    forms = (8000.0, 1, 8), (0.0, 1, 16), (8000.0, 0, 16), (float("inf"), 1, 16), (5e9, 1, 16)
    for form in (*forms, None):
        is3_video(path, [b"visible"] * 5, frames, attachment, (WIDE, 5), sounds, form)
        video = read_is3(path, output_dir=tmp_path / "other")
        assert (video["AudioCodecID"], video["audio_path"]) == ("A_PCM/INT/LIT", None)
        assert (
            video["AudioDuration"] is None and not (tmp_path / "other" / "clip_audio.wav").exists()
        )
    # A marker list that is damaged is an error, and nothing is written then either.
    damaged = encode((1, image_info), (2, encode((1, 7))), (4, camera))
    is3_video(path, [b"visible"] * 5, frames, damaged, (WIDE, 5))
    with pytest.raises(ValueError, match="protobuf"):
        read_is3(path, output_dir=tmp_path / "damaged")
    assert not (tmp_path / "damaged").exists()


def test_is3_unusual_or_damaged_container(tmp_path):
    info = encode((10, 0.9), (11, 22.0), (12, 1.0))
    attachment = encode((1, info), (4, camera_info()), (5, calibration(*BOTH_RANGES)))
    scenes = TEMPERATURES, TEMPERATURES[::-1]
    raw = [np.frombuffer(raw_frame(t, LOW_RANGE, 0.9, 22.0, 511), "<u2") for t in scenes]
    frames = [huff_frame(raw[0]), huff_frame(raw[1], raw[0])]
    size = (WIDTH, HEIGHT + 1)
    path = is3_video(tmp_path / "clip.is3", [b"visible"], frames, attachment, size)
    good, decoded = path.read_bytes(), list(read_is3_frames(path))

    def resized(data, payload_at, size):  # another declared size for the element starting there
        return data[: payload_at - 8] + (1 << 56 | size).to_bytes(8, "big") + data[payload_at:]

    # Sizes that were never written (all size bits set), as a streamed Matroska file has them,
    # and more Clusters than Python lets calls nest. Segment and Cluster ids are 4 bytes.
    cluster, unknown = good.index(b"\x1f\x43\xb6\x75"), (1 << 56) - 1
    unsized = resized(resized(good, 12, unknown), cluster + 12, unknown)
    path.write_bytes(unsized[:cluster] + unsized[cluster : cluster + 12] * 1100 + unsized[cluster:])
    again = list(read_is3_frames(path))
    assert len(again) == 2 and all(np.array_equal(a, b) for a, b in zip(again, decoded))
    # Frames as Blocks in BlockGroups, Matroska's other way to store them (no real video has
    # it): they count and decode like the others.
    is3_video(path, [b"visible"], frames, attachment, size, grouped=True)
    again = list(read_is3_frames(path))
    assert len(again) == 2 and all(np.array_equal(a, b) for a, b in zip(again, decoded))
    assert read_is3(path, extract=False)["FrameCount"] == 2
    # A Segment declared longer than the file, as one real video has it: nothing is missing.
    path.write_bytes(resized(good, 12, len(good)))
    again = list(read_is3_frames(path))
    assert len(again) == 2 and all(np.array_equal(a, b) for a, b in zip(again, decoded))
    path.write_bytes(b"\xa0\xff" * 2000)  # as many nested unknown-size BlockGroups
    with pytest.raises(ValueError, match="No Fluke attachment"):
        read_is3(path)

    # Damage ends in ValueError, which callers and the command line handle, not in whatever
    # the first out-of-place byte happens to break.
    track_number = b"\xd7" + (1 << 56 | 1).to_bytes(8, "big") + b"\x02"
    no_integer = "Invalid or truncated EBML integer"
    damaged = [
        (no_integer, good[:3]),  # cut inside the first element id
        (no_integer, good[:4]),  # or right after it
        (no_integer, good[:9]),  # or inside the size that follows
        (no_integer, good[: cluster + 6]),  # or inside a later one
        (no_integer, good[:cluster] + bytes(20) + good[cluster + 20 :]),  # none starts with 0
        ("past the end", good[: good.index(frames[0]) + 9]),  # cut inside a frame
        ("No Fluke attachment", good[: good.index(frames[1]) - 13]),  # or between two elements
        ("past the end", good[:300] + b"\xff" * (len(good) - 300)),  # a block of unknown size
        ("past the end", resized(good, cluster + 12, 5)),  # a Cluster shorter than its first block
        ("Duration", resized(good, good.index(struct.pack(">d", 2500.0)), 3)),
        ("block", resized(good, good.index(b"\x82\x00\x00\x00" + frames[1]), 1)),
        ("track without a number", good.replace(track_number, b"\xec" + track_number[1:])),
        ("Laced", good.replace(b"\x82\x00\x00\x00" + frames[1], b"\x82\x00\x00\x02" + frames[1])),
        ("TimecodeScale", resized(good, good.index((2_000_000).to_bytes(3, "big")), 9)),
        ("unexpected type", is3_video(path, [b"visible"], frames, b"\x08\x01", size).read_bytes()),
    ]
    for message, content in damaged:
        path.write_bytes(content)
        for read in (read_is3, lambda video: list(read_is3_frames(video))):
            with pytest.raises(ValueError, match=message):
                read(path)
    assert not (tmp_path / "clip_visible.h264").exists()  # also with a damaged attachment


def test_is3_audio_in_other_forms(tmp_path):
    frames, attachment, _ = clip()
    sounds = [np.arange(888, dtype="<i2").tobytes(), np.arange(-896, 0, dtype="<i2").tobytes()]
    path = tmp_path / "clip.is3"
    rate = struct.pack(">f", 16000.0)  # Matroska floats are 4 or 8 bytes: this one is 4
    is3_video(path, [b"visible"] * 5, frames, attachment, (WIDE, 5), sounds, (rate, 2, 16))
    video = read_is3(path, output_dir=tmp_path / "out")
    assert video["AudioDuration"] == (888 + 896) / 2 / 16000  # two channels
    with wave.open(video["audio_path"]) as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 2, 2)
        assert audio.readframes(audio.getnframes()) == b"".join(sounds)
    # 8000 Hz and one channel when the track does not say, as Matroska has it.
    is3_video(path, [], frames, attachment, (WIDE, 5), sounds, (None, None, 16))
    video = read_is3(path, output_dir=tmp_path / "out")
    assert video["AudioDuration"] == (888 + 896) / 8000
    with wave.open(video["audio_path"]) as audio:
        assert (audio.getframerate(), audio.getnchannels()) == (8000, 1)
    # Another byte order is another codec: named, not written.
    path.write_bytes(path.read_bytes().replace(b"A_PCM/INT/LIT", b"A_PCM/INT/BIG"))
    video = read_is3(path, output_dir=tmp_path / "other")
    assert (video["AudioCodecID"], video["audio_path"]) == ("A_PCM/INT/BIG", None)
    assert not (tmp_path / "other" / "clip_audio.wav").exists()
    # A frequency that is no number is damage, and so is a damaged attachment: no sound is
    # written for either.
    is3_video(path, [], frames, attachment, (WIDE, 5), sounds, (b"\x01\x02\x03", 1, 16))
    with pytest.raises(ValueError, match="SamplingFrequency"):
        read_is3(path, output_dir=tmp_path / "bad")
    damaged = clip(extra=((7, encode((17, 1.5))),))[1]
    is3_video(path, [], frames, damaged, (WIDE, 5), sounds, (8000.0, 1, 16))
    with pytest.raises(ValueError, match="unexpected type"):
        read_is3(path, output_dir=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_is3_recording_time_of_one_frame_or_none(tmp_path, monkeypatch):
    visible_info = encode((1, 1280), (2, 1440), (17, 960), (18, 1080), (15, 160), (16, 180))
    frames, attachment, times = clip(extra=((6, b"\x89PNG"), (7, visible_info)))
    path = tmp_path / "clip.is3"
    video = read_is3(is3_video(path, [b"v"], frames[:1], attachment, (WIDE, 5)), extract=False)
    assert (video["StartDateTime"], video["EndDateTime"]) == (times[0], times[0])
    assert video["FrameRate"] is None  # one frame: no time passed
    assert video["preview"] is None  # field 6 is not a JPEG
    # The region is in pixels of the visible picture (640x480), not of the thermal one.
    assert video["size"] == [WIDE, 4] and video["ThermalRegion"] == [80, 60, 560, 420]
    video = read_is3(is3_video(path, [b"v"], [], attachment, (WIDE, 5)), extract=False)
    assert video["StartDateTime"] is video["EndDateTime"] is video["FrameRate"] is None
    assert video["FrameCount"] == 1 and video["size"] == [WIDE, 4]
    calls = _decoder_calls(monkeypatch)
    read_is3(is3_video(path, [b"v"], frames, attachment, (WIDE, 5)), extract=False)
    assert calls and all(call[3:] == (WIDE,) for call in calls)  # header rows only
    path.write_bytes(path.read_bytes().replace(b"V_FLUKE/HUFF", b"V_FLUKE/ABCD"))
    video = read_is3(path, extract=False)  # another Fluke codec is named, not decoded
    assert video["ThermalCodecID"] == "V_FLUKE/ABCD" and video["StartDateTime"] is None


def test_is3_frame_info_with_one_range_one_frame_at_a_time(tmp_path, monkeypatch):
    # One range, whatever the flags say (as read_is3_frames has it), and nothing for a frame
    # that is no picture.
    frames, attachment, _ = clip(BOTH_RANGES[:1], flags=(507, 507, 507, None, 507))
    path = is3_video(tmp_path / "clip.is3", [], frames, attachment, (WIDE, 5))
    info = list(read_is3_frame_info(path))
    assert [frame["RangeLimits"] for frame in info] == [[-30.0, 410.0]] * 3 + [None, [-30.0, 410.0]]
    assert info[3] == dict.fromkeys(info[0], None) | {"Index": 3}
    calls = _decoder_calls(monkeypatch)
    generator = read_is3_frame_info(path)
    assert calls == []
    assert next(generator)["Index"] == 0 and len(calls) == 1


def test_is3_output_path_is_relative_when_the_given_one_is(tmp_path, monkeypatch):
    frames, attachment, _ = clip()
    is3_video(tmp_path / "clip.is3", [b"v"], frames, attachment, (WIDE, 5))
    monkeypatch.chdir(tmp_path)
    assert read_is3("clip.is3")["visible_video_path"] == "clip_visible.h264"
