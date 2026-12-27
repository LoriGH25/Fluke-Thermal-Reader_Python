"""Writers of the tiny ``.is2`` and ``.is3`` files the tests read, and of what goes in them.

They write what the format notes in ``docs/`` say cameras write, so they prove that the reader
agrees with the notes, not that the notes agree with Fluke: only ``test_samples.py`` does.
"""

import struct
import zipfile
from datetime import datetime, timedelta

import numpy as np


def _varint(value: int) -> bytes:
    value &= (1 << 64) - 1
    out = bytearray()
    while True:
        value, low = value >> 7, value & 0x7F
        out.append(low | (0x80 if value else 0))
        if not value:
            return bytes(out)


def encode(*fields) -> bytes:
    """Encode (number, value) pairs: int -> varint, float -> fixed32, bytes/str -> bytes."""
    out = bytearray()
    for number, value in fields:
        if isinstance(value, str):
            value = value.encode()
        if isinstance(value, bytes):
            out += _varint(number << 3 | 2) + _varint(len(value)) + value
        elif isinstance(value, float):
            out += _varint(number << 3 | 5) + struct.pack("<f", value)
        else:
            out += _varint(number << 3) + _varint(value)
    return bytes(out)


WIDTH, HEIGHT = 8, 6
# (t_low, t_high, c, b, a) with counts = a*T^2 + b*T + c: increasing, continuous at 100 °C,
# and starting with the flat placeholder segment real files have (three coefficients of 1e-9).
LOW_RANGE = [
    (-273.1, -50.0, 1e-9, 1e-9, 1e-9),
    (-50.0, 100.0, 3000.0, 50.0, 0.25),
    (100.0, 400.0, 2500.0, 60.0, 0.2),
]
HIGH_RANGE = [(-50.0, 700.0, 250.0, 4.0, 0.0)]  # linear, unlike LOW_RANGE


def _counts(segments, celsius):
    for t_low, t_high, c, b, a in segments:
        if t_low <= celsius <= t_high:
            return a * celsius**2 + b * celsius + c
    raise ValueError(celsius)


def sint(value: int) -> int:
    """The varint a file holds for a size, a coordinate or a date field."""
    return 2 * value if value >= 0 else -2 * value - 1


def camera_info(model=None, size=(WIDTH, HEIGHT), *more):
    extra = [(26, model)] if model else []
    return encode(
        (10, sint(size[0])),
        (11, sint(size[1])),
        (22, "Fluke"),
        (23, "TiTest-123"),
        (24, "E1"),
        *extra,
        *more,
    )


def calibration(*ranges):
    return encode(
        *(
            (
                3,
                encode(
                    (1, index),
                    (3, -20.0),  # the calibrated range: 10 °C inside the limits, as in real files
                    (4, limit - 10.0),
                    (5, -30.0),
                    (6, limit),
                    *((9, encode(*enumerate(s, 1))) for s in segments),
                ),
            )
            for index, limit, segments in ranges
        )
    )


def raw_frame(
    temperatures, segments, emissivity, background, flags=None, index=0, info=(), width=WIDTH
):
    """A frame as cameras store it: a header row (the frame counter, the range flags and
    whatever else ``info`` adds), then the counts of objects at ``temperatures`` (°C)."""
    seen = [
        emissivity * _counts(segments, t) + (1 - emissivity) * _counts(segments, background)
        for t in temperatures
    ]
    fields = (1, sint(index)), (2, flags), *info
    header = encode((1, encode(*fields))) if flags is not None else b""
    assert len(header) <= 2 * width
    return header.ljust(2 * width, b"\x00") + np.round(seen).astype("<u2").tobytes()


def classic_is2(
    path, temperatures, segments, emissivity, background, flags=None, display=None, ranges=None
):
    """Write an IR.data-style .is2 whose pixels are objects at ``temperatures`` (°C)."""
    ir_data = raw_frame(temperatures, segments, emissivity, background, flags)
    image_info = [(10, emissivity), (11, background), (12, 1.0)]
    if display:
        image_info.append((14, encode((6, display[0]), (7, display[1]))))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("CameraInfo.gpbenc", camera_info())
        archive.writestr("CalibrationData.gpbenc", calibration(*(ranges or [(0, 410.0, segments)])))
        archive.writestr("Images/Main/IRImageInfo.gpbenc", encode(*image_info))
        archive.writestr("Images/Main/IR.data", ir_data)
        archive.writestr("Images/Main/0280.jpg", b"small")
        archive.writestr("Images/Main/0A00.jpg", b"the larger photo")
        archive.writestr("Thumbnails/0140.jpg", b"thumb")
        archive.writestr(
            "ImageProperties.json", '{"IRPROP_THERMAL_IMAGE_TITLE":"\\"weld\\""}'.encode("utf-16")
        )
    return path


TEMPERATURES = np.linspace(-20.0, 390.0, WIDTH * HEIGHT)
BOTH_RANGES = [(0, 410.0, LOW_RANGE), (4, 660.0, HIGH_RANGE)]


def rex_is2(path, model, pixels, lut=(), reference=2110, palette=()):
    frame = encode(
        *((4, int(v)) for v in lut),
        *((11, int(p)) for p in pixels),
        *((12, colour) for colour in palette),
        (13, 0.0),
    )
    rex = encode((4, frame), (6, encode((18, reference))), (7, encode((27, reference))))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("CameraInfo.gpbenc", camera_info(model))
        archive.writestr(
            "Images/Main/IRImageInfo.gpbenc", encode((10, 85.0), (11, 22.0), (12, 1.0))
        )
        archive.writestr("CalTempDataRex.gpbenc", rex)
    return path


WIDE = 32  # a header row long enough to say when the frame was taken
WIDE_TEMPERATURES = np.linspace(-20.0, 390.0, WIDE * 4)


def clock(moment):
    """A date and time as files store it: milliseconds since midnight, day, month, year."""
    midnight = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    milliseconds = (moment - midnight) // timedelta(milliseconds=1)
    values = milliseconds, moment.day, moment.month, moment.year
    return encode(*((number, sint(value)) for number, value in enumerate(values, 1)))


def xy(x, y):
    return encode((1, sint(x)), (2, sint(y)))


def jpeg(width, height):
    """The start of a JPEG: an application segment, then the frame header with the size."""
    frame = b"\xff\xc0\x00\x11\x08" + struct.pack(">HH", height, width) + bytes(12)
    return b"\xff\xd8" + b"\xff\xe0\x00\x04\x00\x00" + frame


# Device settings of a marker, as Fluke's desktop software writes them.
MARKER_OPTIONS = (
    "<ConfigData><ConfigDataItem><ConfigDataItemKey>MarkerColor</ConfigDataItemKey>"
    "<ConfigDataItemValue>Tomato</ConfigDataItemValue></ConfigDataItem><ConfigDataItem>"
    "<ConfigDataItemKey>UserAnnotations</ConfigDataItemKey><ConfigDataItemValue>"
    "<annotations /></ConfigDataItemValue></ConfigDataItem></ConfigData>"
)
ANNOTATIONS = (
    '<?xml version="1.0" encoding="utf-8"?><annotations>'
    '<anncat name="__UserEnteredString__" type="user"><it checked="true">panel 3</it>'
    '<it checked="false"></it></anncat></annotations>'
)
POLYGON_ID = "0f8fad5b-d9cb-469f-a165-70867728950e"
# Slot -> shape -> marker, as in the attachment of a video (and in every frame header): the
# camera's four markers, of which it computes neither the hot nor the cold point.
VIDEO_MARKERS = encode(
    (1, encode((1, encode((1, xy(15, 1)), (2, encode((2, "Centerpoint"), (3, 1))))))),
    (
        2,
        encode(
            (
                3,
                encode((1, xy(8, 1)), (2, xy(23, 2)), (3, encode((2, "Spotbox")))),
            )
        ),
    ),
    (3, encode((1, encode((1, xy(-1, -1)), (2, encode((2, "Hotpoint"))))))),
    (4, encode((1, encode((1, xy(-1, -1)), (2, encode((2, "Coldpoint"))))))),
)

TAKEN = datetime(2026, 12, 18, 10, 50, 20, 135000)  # the camera's clock: in the header row
SAVED = datetime(2027, 1, 5, 9, 0, 0, 500000)  # the computer's clock: in IRImageInfo


def wide_is2(path, members=(), header=True, ranges=BOTH_RANGES, saved_from_video=True):
    """An .is2 like the ones Fluke's desktop software saves from a frame of a video: every
    member that says something about the picture is there. ``members`` replaces some."""
    frame_info = (3, clock(TAKEN)), (14, encode((6, 1.0), (7, 2.0))), (19, encode((1, 9.0)))
    ir_data = raw_frame(
        WIDE_TEMPERATURES, LOW_RANGE, 0.9, 22.0, 511 if header else None, 134, frame_info, WIDE
    )
    image_info = encode(
        (3, clock(SAVED)),
        (10, 0.9),
        (11, 22.0),
        (12, 1.0),
        (13, encode((1, sint(210)))),
        (14, encode((2, 19), (6, -24.5), (7, 394.25))),
        (19, encode((1, 364.28))),
    )
    camera = camera_info(
        None,
        (WIDE, 4),
        (20, encode((1, sint(2024)), (2, sint(10)), (3, sint(28)), (4, 0))),
        (21, encode((1, sint(6)), (2, sint(3)), (3, sint(66)))),
    )
    polygon = encode(
        (1, xy(1, 1)),
        (1, xy(5, 1)),
        (1, xy(3, 3)),
        (2, encode((1, POLYGON_ID), (2, "A0"), (3, 1), (4, 0), (8, 0.664), (9, 25.0))),
    )
    visible_info = ((1, 640), (2, 480), (15, 120), (16, 81), (17, 400), (18, 300))
    content = {
        "CameraInfo.gpbenc": camera,
        "CalibrationData.gpbenc": calibration(*ranges),
        "Images/Main/IRImageInfo.gpbenc": image_info,
        "Images/Main/IR.data": ir_data,
        "Images/Main/VLImageInfo.gpbenc": encode(*((n, sint(v)) for n, v in visible_info)),
        "Images/Main/050003C0.jpg": jpeg(1280, 960),
        "Markers/Standard/Centerpoint.gpbenc": encode(
            (1, xy(WIDE // 2, 2)), (2, encode((2, "Punto centrale"), (3, 1), (4, 1)))
        ),
        "Markers/Standard/Centerbox.gpbenc": encode(
            (1, xy(8, 1)), (2, xy(23, 2)), (3, encode((2, "Spotbox"), (4, 1)))
        ),
        "Markers/Standard/Hotpoint.gpbenc": encode(
            (1, xy(-1, -1)), (2, encode((2, "Hotpoint"), (4, 1)))
        ),
        "Markers/Standard/Coldpoint.gpbenc": encode(
            (1, xy(0, 0)), (2, encode((2, "Coldpoint"), (11, MARKER_OPTIONS)))
        ),
        f"Markers/UserDefined/Polygons/{POLYGON_ID}.gpbenc": polygon,
        "Markers/UserDefined/Points/p.gpbenc": encode((1, xy(4, 0)), (2, b"")),
        "Markers/UserDefined/Lines/l.gpbenc": b"\x08\x01",  # a kind never seen: left out
        "Annotations/ImageAnnotations.xml": ANNOTATIONS,
        # What Fluke's software writes for 10:50:20.135: not used.
        "ImageProperties.json": '{"IRPROP_THERMAL_IMAGE_CAPTURE_DATE_TIME":"2026-12-18 00:00:39"}',
        **dict(members),
    }
    if saved_from_video:
        content.setdefault("AttachmentsList/FlukeAttachments.gpbenc", b"")
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in content.items():
            if data is not None:
                archive.writestr(name, data)
    return path


def _ebml(element_id, *children):
    """A Matroska element with an 8-byte size."""
    payload = b"".join(children)
    id_bytes = element_id.to_bytes((element_id.bit_length() + 7) // 8, "big")
    return id_bytes + (1 << 56 | len(payload)).to_bytes(8, "big") + payload


def is3_video(
    path, visible, thermal, attachment, thermal_size=(640, 481), audio=(), sound=None, grouped=False
):
    """Write a Matroska file laid out like an .is3: an H.264 track, a V_FLUKE/HUFF track,
    the audio track some videos have (``sound``: its samples per second, channels and bits
    per sample; ``None`` for one the track does not give, bytes for a frequency as they are)
    and the Fluke attachment. ``grouped``: frames as Blocks in BlockGroups."""

    def track(number, codec, width, height):
        size = _ebml(0xB0, width.to_bytes(2, "big")), _ebml(0xBA, height.to_bytes(2, "big"))
        return _ebml(0xAE, _ebml(0xD7, bytes([number])), _ebml(0x86, codec), _ebml(0xE0, *size))

    def block(number, frame):  # track, int16 timecode, flags, frame
        content = bytes([0x80 | number, 0, 0, 0]) + frame
        return _ebml(0xA0, _ebml(0xA1, content)) if grouped else _ebml(0xA3, content)

    info = _ebml(0x2AD7B1, (2_000_000).to_bytes(3, "big")), _ebml(0x4489, struct.pack(">d", 2500.0))
    tracks = [track(1, b"V_MPEG4/ISO/AVC", 640, 480), track(2, b"V_FLUKE/HUFF", *thermal_size)]
    blocks = [block(1, frame) for frame in visible] + [block(2, frame) for frame in thermal]
    if audio:
        entry = [_ebml(0xD7, b"\x03"), _ebml(0x86, b"A_PCM/INT/LIT")]
        if sound:
            rate, channels, bits = sound
            numbers = [_ebml(0x6264, bytes([bits]))]
            if channels is not None:
                numbers.append(_ebml(0x9F, bytes([channels])))
            if rate is not None:
                packed = rate if isinstance(rate, bytes) else struct.pack(">d", rate)
                numbers.append(_ebml(0xB5, packed))
            entry.append(_ebml(0xE1, *numbers))
        tracks.append(_ebml(0xAE, *entry))
        blocks += [block(3, samples) for samples in audio]
    attached = _ebml(0x466E, b"FlukeAttachments.gpbenc"), _ebml(0x465C, attachment)
    path.write_bytes(
        _ebml(
            0x18538067,
            _ebml(0x1549A966, *info),
            _ebml(0x1654AE6B, *tracks),
            _ebml(0x1F43B675, *blocks),
            _ebml(0x1941A469, _ebml(0x61A7, *attached)),
        )
    )
    return path


# (code, code length, value). The first bit read is bit 0 of the code; the last entry is the
# escape, whatever its value, and an ordinary entry may hold that value too.
HUFF_TABLE = [(0b0, 1, 0), (0b01, 2, 1), (0b011, 3, -1), (0b111, 3, -1)]
HUFF_REPEAT = [(0b1, 1, 0), (0b0, 1, -1)]  # what cameras write when the image did not change


def huff_frame(samples, previous=None, table=HUFF_TABLE):
    """Encode ``uint16`` samples as a V_FLUKE/HUFF frame: a keyframe, or a delta frame against
    the samples of the ``previous`` frame."""
    samples = samples.astype(np.int64)
    symbols = np.diff(samples, prepend=0) if previous is None else samples - previous
    codes = {value: (code, length) for code, length, value in table[:-1]}
    bits = size = 0
    for symbol in symbols.tolist():
        code, length = codes.get(symbol, table[-1][:2])
        bits |= (code & ((1 << length) - 1)) << size
        size += length
        if symbol not in codes:  # escaped: the symbol itself follows
            bits |= (symbol & 0xFFFF) << size
            size += 16
    marker = b"\x01\x01" if previous is None else b"\x00\x01"
    entries = struct.pack(f"<{3 * len(table)}h", *(field for entry in table for field in entry))
    return (
        marker
        + struct.pack("<h", len(table))
        + entries
        + bits.to_bytes(-(-size // 16) * 2, "little")
    )


def unchanged(count):
    """The "same as the previous frame" frame: a table of one 1-bit code, then 0 bits."""
    return bytes.fromhex("0000 0100 0000 0100 0000") + bytes(2 * -(-count // 16))


def clip(ranges=BOTH_RANGES, extra=(), flags=(511, 511, 507, None, 507)):
    """The frames and the attachment of a short video and the camera's clock in each frame:
    one picture per entry of ``flags``, ``None`` for a frame that is no picture."""
    start = datetime(2018, 9, 16, 23, 59, 59, 900000)
    times = [start + timedelta(milliseconds=ms) for ms in (0, 111, 151, 1500, 1611)]
    raw = []
    for index, flag in enumerate(flags):
        if flag is None:
            raw.append(np.arange(1, 5 * WIDE + 1, dtype=np.uint16) * 257)
            continue
        segments = LOW_RANGE if flag == 511 else HIGH_RANGE
        info = ((3, clock(times[index])),)
        data = raw_frame(WIDE_TEMPERATURES, segments, 0.9, 22.0, flag, index, info, WIDE)
        raw.append(np.frombuffer(data, "<u2"))
    frames = [huff_frame(raw[0])] + [huff_frame(b, a) for a, b in zip(raw, raw[1:])]
    attachment = encode(
        (1, encode((10, 0.9), (11, 22.0), (12, 1.0))),
        (2, VIDEO_MARKERS),
        (4, camera_info(None, (WIDE, 4))),
        (5, calibration(*ranges)),
        *extra,
    )
    return frames, attachment, times
