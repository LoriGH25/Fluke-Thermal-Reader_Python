"""Tests for fluke_thermal_reader.

The synthetic tests build tiny .is2 archives in memory, so they run anywhere (including CI).
The regression tests compare real sample files against per-pixel SmartView exports; the
samples are not distributed with the repository, so those tests skip when they are absent.
"""

import struct
import wave
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from fluke_thermal_reader import (
    UnsupportedCameraError,
    is2,
    is3,
    read_is2,
    read_is3,
    read_is3_frame_info,
    read_is3_frames,
)
from fluke_thermal_reader._protobuf import parse, signed, varint_fields, zigzag
from fluke_thermal_reader.cli import main
from fluke_thermal_reader.is2 import _REX_CONVERTERS, frame_header
from fluke_thermal_reader.is3 import _decode_frame

# --- minimal protobuf writer ----------------------------------------------------------


def _varint(value: int) -> bytes:
    value &= (1 << 64) - 1
    out = bytearray()
    while True:
        value, low = value >> 7, value & 0x7F
        out.append(low | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _message(*fields) -> bytes:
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


def test_protobuf_reader_round_trip():
    raw = _message((1, 128), (2, 1.5), (3, "abc"), (1, -2), (4, _message((1, 7))))
    message = parse(raw + b"\x00" * 8)  # zero padding is ignored
    assert message[1][0] == 128 and signed(message[1][1]) == -2
    assert message[2] == [1.5] and message[3] == [b"abc"]
    assert parse(message[4][0]) == {1: [7]}
    assert parse(b"\x08" + b"\xff" * 9 + b"\x01") == {1: [2**64 - 1]}  # the longest varint
    assert parse(b"\x08" + b"\xff" * 10 + b"\x01") == {}  # a longer one is not protobuf
    # Sizes, coordinates and dates are stored as sint: 640 is the varint 1280, "not set" is 1.
    assert [zigzag(value) for value in (0, 1, 2, 3, 4, 1280)] == [0, -1, 1, -2, 2, 640]


def test_varint_fields_matches_scalar_decoder():
    values = [0, 1, -1, 127, 128, -300, 2**40, -(2**62)]
    raw = _message((3, len(values)), *((11, v) for v in values), (16, 5), (13, 1.5), (11, 9))
    decoded = varint_fields(raw)
    assert decoded[11].tolist() == values  # stops at the float: the trailing 9 is ignored
    assert decoded[3].tolist() == [len(values)] and decoded[16].tolist() == [5]
    assert varint_fields(b"") == {}


# --- synthetic .is2 files -------------------------------------------------------------

WIDTH, HEIGHT = 8, 6
# (t_low, t_high, c, b, a) with counts = a*T^2 + b*T + c: increasing, continuous at 100 °C,
# and starting with the all-zero placeholder segment real files have.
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


def _sint(value: int) -> int:
    """The varint a file holds for a size, a coordinate or a date field."""
    return 2 * value if value >= 0 else -2 * value - 1


def _camera_info(model=None, size=(WIDTH, HEIGHT), *more):
    extra = [(26, model)] if model else []
    return _message(
        (10, _sint(size[0])),
        (11, _sint(size[1])),
        (22, "Fluke"),
        (23, "TiTest-123"),
        (24, "E1"),
        *extra,
        *more,
    )


def _calibration(*ranges):
    return _message(
        *(
            (
                3,
                _message(
                    (1, index),
                    (3, -20.0),  # the calibrated range: 10 °C inside the limits, as in real files
                    (4, limit - 10.0),
                    (5, -30.0),
                    (6, limit),
                    *((9, _message(*enumerate(s, 1))) for s in segments),
                ),
            )
            for index, limit, segments in ranges
        )
    )


def _ir_data(
    temperatures, segments, emissivity, background, flags=None, index=0, info=(), width=WIDTH
):
    """A frame as cameras store it: a header row (the frame counter, the range flags and
    whatever else ``info`` adds), then the counts of objects at ``temperatures`` (°C)."""
    seen = [
        emissivity * _counts(segments, t) + (1 - emissivity) * _counts(segments, background)
        for t in temperatures
    ]
    fields = (1, _sint(index)), (2, flags), *info
    header = _message((1, _message(*fields))) if flags is not None else b""
    assert len(header) <= 2 * width
    return header.ljust(2 * width, b"\x00") + np.round(seen).astype("<u2").tobytes()


def _classic_is2(
    path, temperatures, segments, emissivity, background, flags=None, display=None, ranges=None
):
    """Write an IR.data-style .is2 whose pixels are objects at ``temperatures`` (°C)."""
    ir_data = _ir_data(temperatures, segments, emissivity, background, flags)
    image_info = [(10, emissivity), (11, background), (12, 1.0)]
    if display:
        image_info.append((14, _message((6, display[0]), (7, display[1]))))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("CameraInfo.gpbenc", _camera_info())
        archive.writestr(
            "CalibrationData.gpbenc", _calibration(*(ranges or [(0, 410.0, segments)]))
        )
        archive.writestr("Images/Main/IRImageInfo.gpbenc", _message(*image_info))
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


def test_classic_file_round_trips_temperatures(tmp_path):
    # Like real files: upper-case extension, three-decimal emissivity, and a background in the
    # second calibration segment.
    path = _classic_is2(
        tmp_path / "A.IS2", TEMPERATURES, LOW_RANGE, emissivity=0.268, background=150.0
    )
    image = read_is2(path)
    assert image["size"] == [WIDTH, HEIGHT] and image["data"].shape == (HEIGHT, WIDTH)
    # Counts are rounded to integers: 1 count is at most 1/(0.268 * 40) °C here.
    np.testing.assert_allclose(image["data"].ravel(), TEMPERATURES, atol=0.1)
    assert (
        image["Emissivity"] == 0.268
        and image["BackgroundTemp"] == 150.0
        and image["Transmission"] == 1.0
    )
    assert image["MinTemp"] == image["data"].min() and image["MaxTemp"] == image["data"].max()
    assert image["CenterTemp"] == image["data"][2, 3]
    assert (image["CameraModel"], image["CameraSerial"], image["EngineSerial"]) == (
        "TiTest",
        "TiTest-123",
        "E1",
    )
    assert image["Title"] == "weld" and image["CaptureDateTime"] is None
    assert image["photo"] == b"the larger photo" and image["thumbnail"] == b"thumb"
    assert image["AvgTemp"] == image["data"].mean()


@pytest.mark.parametrize("index, segments", [(0, LOW_RANGE), (4, HIGH_RANGE)])
def test_measurement_range_is_selected_from_frame_header(tmp_path, index, segments):
    path = _classic_is2(
        tmp_path / "a.is2", TEMPERATURES, segments, 0.9, 22.0, flags=511 - index, ranges=BOTH_RANGES
    )
    image = read_is2(path)
    np.testing.assert_allclose(image["data"].ravel(), TEMPERATURES, atol=0.5)
    limit = 660.0 if index else 410.0  # the range that was used is the one reported
    assert image["RangeLimits"] == [-30.0, limit]
    assert image["MeasurementRange"] == [-20.0, limit - 10.0]


def test_measurement_range_falls_back_to_display_range(tmp_path):
    kwargs = dict(emissivity=0.9, background=22.0, ranges=BOTH_RANGES)
    path = _classic_is2(
        tmp_path / "a.is2", TEMPERATURES, HIGH_RANGE, display=(-20.0, 390.0), **kwargs
    )
    with pytest.warns(UserWarning, match="Measurement range"):
        image = read_is2(path)
    np.testing.assert_allclose(image["data"].ravel(), TEMPERATURES, atol=0.5)
    assert image["RangeLimits"] == [-30.0, 660.0]
    with pytest.raises(UnsupportedCameraError, match="measurement range"):
        read_is2(_classic_is2(tmp_path / "b.is2", TEMPERATURES, HIGH_RANGE, **kwargs))


def test_temperatures_are_clamped_to_the_range_limits(tmp_path):
    hot = np.full(WIDTH * HEIGHT, 399.0)
    hot[:2] = -45.0, -60.0  # below the low limit; the second is also below the curve
    path = _classic_is2(
        tmp_path / "a.is2", hot, LOW_RANGE, 1.0, 22.0, ranges=[(0, 350.0, LOW_RANGE)]
    )
    image = read_is2(path)
    assert image["MaxTemp"] == 350.0 and image["data"].ravel()[:2].tolist() == [-30.0, -30.0]
    assert image["RangeLimits"] == [-30.0, 350.0] and image["MeasurementRange"] == [-20.0, 340.0]
    # A range that does not say what it is calibrated for still has its limits.
    curve = ((9, _message(*enumerate(segment, 1))) for segment in LOW_RANGE)
    bare = _message((3, _message((1, 0), (5, -30.0), (6, 410.0), *curve)))
    members = {"CalibrationData.gpbenc": bare}
    image = read_is2(_wide_is2(tmp_path / "b.is2", members, header=False, saved_from_video=False))
    assert image["MeasurementRange"] is None and image["RangeLimits"] == [-30.0, 410.0]


def test_conversion_once_per_count_value_gives_the_same_numbers(tmp_path):
    # A picture whose counts span fewer values than it has pixels is converted once per value,
    # any other pixel by pixel. Two far pixels make the second kind of the first.
    near = np.linspace(30.0, 30.3, WIDTH * HEIGHT)
    far = near.copy()
    far[[0, -1]] = -20.0, 390.0
    images = []
    for name, scene in (("near.is2", near), ("far.is2", far)):
        path = _classic_is2(tmp_path / name, scene, LOW_RANGE, 0.9, 22.0)
        with zipfile.ZipFile(path) as archive:
            counts = np.frombuffer(archive.read("Images/Main/IR.data"), "<u2")[WIDTH:]
        span = int(counts.max()) - int(counts.min())
        assert (span < counts.size) == (name == "near.is2")
        images.append(read_is2(path)["data"].ravel())
    assert np.array_equal(images[0][1:-1], images[1][1:-1])
    np.testing.assert_allclose(images[0], near, atol=0.02)
    np.testing.assert_allclose(images[1], far, atol=0.02)


def _rex_is2(path, model, pixels, lut=(), reference=2110, palette=()):
    frame = _message(
        *((4, int(v)) for v in lut),
        *((11, int(p)) for p in pixels),
        *((12, colour) for colour in palette),
        (13, 0.0),
    )
    rex = _message((4, frame), (6, _message((18, reference))), (7, _message((27, reference))))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("CameraInfo.gpbenc", _camera_info(model))
        archive.writestr(
            "Images/Main/IRImageInfo.gpbenc", _message((10, 85.0), (11, 22.0), (12, 1.0))
        )
        archive.writestr("CalTempDataRex.gpbenc", rex)
    return path


def test_rex_file_decodes_signed_pixels(tmp_path):
    pixels = np.arange(WIDTH * HEIGHT) - 10  # includes -1, which is a regular value
    image = read_is2(_rex_is2(tmp_path / "a.is2", "PTi120", pixels))
    np.testing.assert_allclose(image["data"].ravel(), 21.10 + 0.02534 * pixels)
    assert image["Emissivity"] == 0.85 and image["PaletteColors"] is None
    # These files have no measurement ranges and no header row; they hold their palette, as
    # 0xAARRGGBB in signed 64-bit numbers.
    assert image["MeasurementRange"] is None and image["CaptureDateTime"] is None
    colours = [0xFF000000 - 2**32, 0xFF102030 - 2**32, 0xFFFFFFFF - 2**32]
    image = read_is2(_rex_is2(tmp_path / "b.is2", "PTi120", pixels, palette=colours))
    assert image["PaletteColors"].dtype == np.uint8
    assert image["PaletteColors"].tolist() == [[0, 0, 0], [16, 32, 48], [255, 255, 255]]


def test_tis75_looks_pixels_up_in_the_lut(tmp_path):
    lut = np.arange(-400, 600, 2)  # tenths of °C; the -5.00 °C reference is entry 175
    pixels = np.arange(WIDTH * HEIGHT) - 10
    pixels[[0, -1]] = -1000, 1000  # beyond both ends of the table
    image = read_is2(_rex_is2(tmp_path / "a.is2", "TiS75+", pixels, lut, reference=-500))
    expected = -15.0 + 0.2 * pixels  # pixel 0 is entry 175 - 50
    expected[[0, -1]] = -40.0, 59.8
    np.testing.assert_allclose(image["data"].ravel(), expected)


def test_unsupported_files_raise(tmp_path):
    with pytest.raises(FileNotFoundError, match="File not found"):
        read_is2("nonexistent.is2")
    (tmp_path / "file.txt").write_text("not a thermal file")
    with pytest.raises(ValueError, match="Unsupported file format"):
        read_is2(tmp_path / "file.txt")
    with pytest.raises(UnsupportedCameraError, match="camera model 'TiNew'"):
        read_is2(_rex_is2(tmp_path / "a.is2", "TiNew", range(WIDTH * HEIGHT)))
    with zipfile.ZipFile(tmp_path / "empty.is2", "w"):
        pass
    with pytest.raises(UnsupportedCameraError, match="No thermal payload"):
        read_is2(tmp_path / "empty.is2")
    with zipfile.ZipFile(tmp_path / "bare.is2", "w") as archive:
        archive.writestr("Images/Main/IR.data", b"")
    with pytest.raises(UnsupportedCameraError, match="No emissivity"):
        read_is2(tmp_path / "bare.is2")
    for reader in (read_is3, read_is3_frames, read_is3_frame_info):
        with pytest.raises(ValueError, match="Unsupported file format"):
            reader(tmp_path / "file.txt")
    (tmp_path / "cut.is3").write_bytes(b"\x1a\x45\xdf\xa3\x88abc")  # 8 bytes declared, 3 present
    with pytest.raises(ValueError, match="past the end"):
        read_is3(tmp_path / "cut.is3")


WIDE = 32  # a header row long enough to say when the frame was taken
WIDE_TEMPERATURES = np.linspace(-20.0, 390.0, WIDE * 4)


def _clock(moment):
    """A date and time as files store it: milliseconds since midnight, day, month, year."""
    midnight = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    milliseconds = (moment - midnight) // timedelta(milliseconds=1)
    values = milliseconds, moment.day, moment.month, moment.year
    return _message(*((number, _sint(value)) for number, value in enumerate(values, 1)))


def _position(x, y):
    return _message((1, _sint(x)), (2, _sint(y)))


def _jpeg(width, height):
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
VIDEO_MARKERS = _message(
    (1, _message((1, _message((1, _position(15, 1)), (2, _message((2, "Centerpoint"), (3, 1))))))),
    (
        2,
        _message(
            (
                3,
                _message(
                    (1, _position(8, 1)), (2, _position(23, 2)), (3, _message((2, "Spotbox")))
                ),
            )
        ),
    ),
    (3, _message((1, _message((1, _position(-1, -1)), (2, _message((2, "Hotpoint"))))))),
    (4, _message((1, _message((1, _position(-1, -1)), (2, _message((2, "Coldpoint"))))))),
)


def _wide_is2(path, members=(), header=True, ranges=BOTH_RANGES, saved_from_video=True):
    """An .is2 like the ones Fluke's desktop software saves from a frame of a video: every
    member that says something about the picture is there. ``members`` replaces some."""
    taken = datetime(2026, 12, 18, 10, 50, 20, 135000)  # the camera's clock: in the header row
    saved = datetime(2027, 1, 5, 9, 0, 0, 500000)  # the computer's clock: in IRImageInfo
    frame_info = (3, _clock(taken)), (14, _message((6, 1.0), (7, 2.0))), (19, _message((1, 9.0)))
    ir_data = _ir_data(
        WIDE_TEMPERATURES, LOW_RANGE, 0.9, 22.0, 511 if header else None, 134, frame_info, WIDE
    )
    image_info = _message(
        (3, _clock(saved)),
        (10, 0.9),
        (11, 22.0),
        (12, 1.0),
        (13, _message((1, _sint(210)))),
        (14, _message((2, 19), (6, -24.5), (7, 394.25))),
        (19, _message((1, 364.28))),
    )
    camera = _camera_info(
        None,
        (WIDE, 4),
        (20, _message((1, _sint(2024)), (2, _sint(10)), (3, _sint(28)), (4, 0))),
        (21, _message((1, _sint(6)), (2, _sint(3)), (3, _sint(66)))),
    )
    polygon = _message(
        (1, _position(1, 1)),
        (1, _position(5, 1)),
        (1, _position(3, 3)),
        (2, _message((1, POLYGON_ID), (2, "A0"), (3, 1), (4, 0), (8, 0.664), (9, 25.0))),
    )
    visible_info = ((1, 640), (2, 480), (15, 120), (16, 81), (17, 400), (18, 300))
    content = {
        "CameraInfo.gpbenc": camera,
        "CalibrationData.gpbenc": _calibration(*ranges),
        "Images/Main/IRImageInfo.gpbenc": image_info,
        "Images/Main/IR.data": ir_data,
        "Images/Main/VLImageInfo.gpbenc": _message(*((n, _sint(v)) for n, v in visible_info)),
        "Images/Main/050003C0.jpg": _jpeg(1280, 960),
        "Markers/Standard/Centerpoint.gpbenc": _message(
            (1, _position(WIDE // 2, 2)), (2, _message((2, "Punto centrale"), (3, 1), (4, 1)))
        ),
        "Markers/Standard/Centerbox.gpbenc": _message(
            (1, _position(8, 1)), (2, _position(23, 2)), (3, _message((2, "Spotbox"), (4, 1)))
        ),
        "Markers/Standard/Hotpoint.gpbenc": _message(
            (1, _position(-1, -1)), (2, _message((2, "Hotpoint"), (4, 1)))
        ),
        "Markers/Standard/Coldpoint.gpbenc": _message(
            (1, _position(0, 0)), (2, _message((2, "Coldpoint"), (11, MARKER_OPTIONS)))
        ),
        f"Markers/UserDefined/Polygons/{POLYGON_ID}.gpbenc": polygon,
        "Markers/UserDefined/Points/p.gpbenc": _message((1, _position(4, 0)), (2, b"")),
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


def test_is2_tells_when_and_how_the_picture_was_taken(tmp_path):
    taken, saved = datetime(2026, 12, 18, 10, 50, 20, 135000), datetime(2027, 1, 5, 9, 0, 0, 500000)
    image = read_is2(_wide_is2(tmp_path / "a.is2"))
    np.testing.assert_allclose(image["data"].ravel(), WIDE_TEMPERATURES, atol=0.5)
    # The frame's own header says when it was taken and which frame of the video it is.
    assert (image["CaptureDateTime"], image["SavedDateTime"]) == (taken, saved)
    assert image["VideoFrameIndex"] == 134
    assert image["CalibrationDate"] == date(2024, 10, 28) and image["FirmwareVersion"] == "6.3.66"
    assert image["MeasurementRange"] == [-20.0, 400.0] and image["RangeLimits"] == [-30.0, 410.0]
    # The colour scale and the blend level are those of IRImageInfo, which go with the still
    # as it was saved; the distance is the frame's own, from its header row (9 mm).
    assert image["DisplayRange"] == [-24.5, 394.25] and image["Palette"] == 19
    assert image["BlendLevel"] == 210 / 255 and image["Distance"] == 0.009
    assert image["VisibleSize"] == [1280, 960] and image["photo"] == _jpeg(1280, 960)
    # A 400x300 part of a 640x480 picture, with its corner at 120, 81: twice that in the photo.
    assert image["ThermalRegion"] == [240, 162, 1040, 762]
    assert image["annotations"] == [
        {"category": "__UserEnteredString__", "type": "user", "text": "panel 3", "checked": True},
        {"category": "__UserEnteredString__", "type": "user", "text": "", "checked": False},
    ]

    markers = image["markers"]
    assert [(marker["role"], marker["shape"]) for marker in markers] == [
        ("center_point", "point"),
        ("center_box", "box"),
        ("hot_point", "point"),
        ("cold_point", "point"),
        ("user", "point"),
        ("user", "polygon"),
    ]
    assert [marker["points"] for marker in markers] == [
        [[WIDE // 2, 2]],
        [[8, 1], [23, 2]],
        None,  # (-1, -1): the camera computed no hot point
        [[0, 0]],
        [[4, 0]],
        [[1, 1], [5, 1], [3, 3]],
    ]
    # The centre reading is the pixel of the centre marker, wherever a model puts it.
    assert image["CenterTemp"] == image["data"][2, WIDE // 2] != image["data"][1, WIDE // 2 - 1]
    assert markers[0]["name"] == "Punto centrale" and markers[0]["visible"] is True
    assert markers[3]["options"] == {"MarkerColor": "Tomato", "UserAnnotations": ""}
    assert markers[3]["visible"] is False and markers[3]["id"] is None
    assert markers[5] == {
        "role": "user",
        "shape": "polygon",
        "name": "A0",
        "points": [[1, 1], [5, 1], [3, 3]],
        "visible": True,
        "id": POLYGON_ID,
        "emissivity": 0.664,
        "background": 25.0,
        "options": {},
    }

    # A still that does not come from a video was never saved by anything but the camera.
    image = read_is2(_wide_is2(tmp_path / "b.is2", saved_from_video=False))
    assert (image["CaptureDateTime"], image["SavedDateTime"]) == (taken, None)
    assert image["VideoFrameIndex"] is None
    # Without a header row (a still taken by the camera) IRImageInfo holds the camera's
    # clock and the distance, in millimetres ...
    one_range = dict(header=False, ranges=BOTH_RANGES[:1])
    image = read_is2(_wide_is2(tmp_path / "c.is2", saved_from_video=False, **one_range))
    assert image["CaptureDateTime"] == saved and image["Distance"] == 0.36428
    # ... but not in a still saved from a video, where it is the computer's.
    image = read_is2(_wide_is2(tmp_path / "d.is2", **one_range))
    assert (image["CaptureDateTime"], image["SavedDateTime"]) == (None, saved)
    assert image["VideoFrameIndex"] is None

    # Fields that are not set: -1 for dates and versions, -273 for the colour scale, -1 for
    # the distance, no markers, no visible picture.
    unset = _message(
        (3, _message((1, 1), (2, 1), (3, 1), (4, 1))),
        (10, 0.9),
        (14, _message((6, -273.0), (7, -273.0))),
        (19, _message((1, -1.0))),
    )
    with zipfile.ZipFile(tmp_path / "a.is2") as archive:
        absent = dict.fromkeys(archive.namelist())
    bare = {
        **absent,
        "CalibrationData.gpbenc": _calibration(*BOTH_RANGES),
        # A header row that says nothing but the range: IRImageInfo is asked for the distance.
        "Images/Main/IR.data": _ir_data(WIDE_TEMPERATURES, LOW_RANGE, 0.9, 22.0, 511, width=WIDE),
        "Images/Main/IRImageInfo.gpbenc": unset,
        "CameraInfo.gpbenc": _camera_info(
            None, (WIDE, 4), (20, _message((1, 1), (2, 1), (3, 1), (4, 1))), (21, b"")
        ),
    }
    image = read_is2(_wide_is2(tmp_path / "e.is2", bare, saved_from_video=False))
    for key in ("CalibrationDate", "FirmwareVersion", "DisplayRange", "Distance", "Palette"):
        assert image[key] is None, key
    assert image["BlendLevel"] is None and image["ThermalRegion"] is None
    assert image["VisibleSize"] is None and image["markers"] == [] and image["annotations"] == []
    assert image["CenterTemp"] == image["data"][1, WIDE // 2 - 1]  # the centre, without a marker
    assert image["CaptureDateTime"] is None  # nor does that header row hold a clock

    # Notes and marker settings are XML: damage there, entity declarations or an encoding the
    # parser refuses cost the notes, not the picture. Damage in a marker itself is an error
    # like any other.
    declared = (
        '<!DOCTYPE annotations [<!ENTITY b "c">]><annotations><anncat name="n" type="user">'
        '<it checked="true">&b;</it></anncat></annotations>'
    )
    encoded = '<?xml version="1.0" encoding="{}"?><annotations/>'
    for xml in (
        "<annotations><anncat",
        "",
        declared,  # well-formed: the parser would put "c" in the note
        declared.encode("utf-16"),
        encoded.format("nope"),  # a LookupError inside the parser
        encoded.format("shift_jis"),  # a ValueError: it reads no multi-byte encoding
    ):
        cold = _message((1, _position(0, 0)), (2, _message((11, xml))))
        members = {
            "Annotations/ImageAnnotations.xml": xml,
            "Markers/Standard/Coldpoint.gpbenc": cold,
        }
        image = read_is2(_wide_is2(tmp_path / "g.is2", members))
        assert image["annotations"] == [] and image["markers"][3]["options"] == {}, xml
    # Notes are the items of a category, not also those of a category inside it.
    nested = (
        '<annotations><anncat name="a" type="user"><anncat name="b" type="user">'
        '<it checked="true">x</it></anncat></anncat></annotations>'
    )
    image = read_is2(_wide_is2(tmp_path / "g.is2", {"Annotations/ImageAnnotations.xml": nested}))
    assert image["annotations"] == [{"category": "b", "type": "user", "text": "x", "checked": True}]
    # The JSON is optional: one that is no object, or too deep to read, counts as absent, and
    # a title that is null is no title.
    for text in ("5", "[" * 100_000 + "]" * 100_000, '{"IRPROP_THERMAL_IMAGE_TITLE":null}'):
        image = read_is2(_wide_is2(tmp_path / "g.is2", {"ImageProperties.json": text}))
        assert image["Title"] is None and image["Comments"] is None, text[:40]
    for damaged in (_message((1, 7)), _message((1, _message((1, 1.5), (2, 2)))), b"\x12\x02\x08"):
        members = {"Markers/Standard/Centerpoint.gpbenc": damaged}
        if damaged == b"\x12\x02\x08":  # properties cut short: what is there is read
            assert read_is2(_wide_is2(tmp_path / "h.is2", members))["markers"][0]["points"] is None
            continue
        with pytest.raises(ValueError, match="protobuf|unexpected type"):
            read_is2(_wide_is2(tmp_path / "h.is2", members))


def test_clock_is_a_time_of_day_and_a_date(tmp_path):
    good = dict(enumerate((2 * 1000, 2 * 18, 2 * 12, 2 * 2026), 1))
    still = dict(header=False, ranges=BOTH_RANGES[:1], saved_from_video=False)

    def captured(fields):  # in a still taken by the camera, where IRImageInfo holds its clock
        info = _message((3, _message(*fields.items())), (10, 0.9), (11, 22.0))
        members = {"Images/Main/IRImageInfo.gpbenc": info}
        return read_is2(_wide_is2(tmp_path / "f.is2", members, **still))["CaptureDateTime"]

    assert captured(good) == datetime(2026, 12, 18, 0, 0, 1)
    assert captured(good | {1: _sint(86_399_999)}) == datetime(2026, 12, 18, 23, 59, 59, 999000)
    for wrong in (
        (1, _sint(86_400_000)),  # one millisecond past the end of the day
        (1, _sint(-1)),  # "not set", next to a date that is
        (3, _sint(13)),
        (2, 0),
        (4, 2**63),  # a year no C int holds
    ):
        assert captured(good | dict([wrong])) is None, wrong


def test_centre_marker_outside_the_picture_or_absent(tmp_path):
    for outside in ((WIDE, 2), (0, 4)):
        centre = _message((1, _position(*outside)), (2, _message((2, "c"))))
        members = {"Markers/Standard/Centerpoint.gpbenc": centre}
        image = read_is2(_wide_is2(tmp_path / "o.is2", members))
        assert image["CenterTemp"] == image["data"][1, WIDE // 2 - 1], outside
    image = read_is2(_wide_is2(tmp_path / "o.is2", {"Markers/Standard/Centerpoint.gpbenc": None}))
    assert image["markers"][0]["role"] == "center_box"  # no other marker stands in for it
    assert image["CenterTemp"] == image["data"][1, WIDE // 2 - 1]


def test_camera_info_with_numbers_that_are_no_date_or_version(tmp_path):
    camera = _camera_info(
        None,
        (WIDE, 4),
        (20, _message((1, 2**63), (2, _sint(10)), (3, _sint(28)))),
        (21, _message((1, _sint(6)), (2, _sint(3)))),  # the third number is not set
    )
    image = read_is2(_wide_is2(tmp_path / "a.is2", {"CameraInfo.gpbenc": camera}))
    assert image["CalibrationDate"] is None and image["FirmwareVersion"] is None
    # A serial number that does not start with the model leaves the model unknown.
    camera = _message((10, _sint(WIDE)), (11, _sint(4)), (23, "12345"))
    image = read_is2(_wide_is2(tmp_path / "a.is2", {"CameraInfo.gpbenc": camera}))
    assert image["CameraModel"] is None and image["CameraSerial"] == "12345"
    # A date that is not a message is damage, not a date that is not set.
    camera = _camera_info(None, (WIDE, 4), (20, 7))
    with pytest.raises(ValueError, match="unexpected type"):
        read_is2(_wide_is2(tmp_path / "a.is2", {"CameraInfo.gpbenc": camera}))


def test_thermal_region_needs_a_size_and_a_corner_in_the_picture():
    full = {1: 640, 2: 480, 15: 120, 16: 81, 17: 400, 18: 300}

    def region(changes=(), picture=(1280, 960)):
        fields = {**full, **dict(changes)}.items()
        return is2.thermal_region(_message(*((n, _sint(v)) for n, v in fields)), list(picture))

    assert region() == [240, 162, 1040, 762]
    assert region(picture=(1000, 750))[1] == 127  # 81 * 1.5625 = 126.5625: rounded, not cut
    for change in ({17: 0}, {18: 0}, {15: -1}, {16: -1}):
        assert region(change) is None, change


def test_markers_a_user_drew_in_a_video():
    polygon = _message(
        (1, _position(1, 1)),
        (1, _position(5, 1)),
        (1, _position(3, 3)),
        (2, _message((1, POLYGON_ID), (2, "A0"), (3, 1))),
    )
    point = _message((1, _position(4, 0)), (2, _message((2, "P0"))))
    more = _message(
        (5, _message((5, polygon))),  # as one real video has it: slot 5, shape 5
        (5, _message((1, point))),
        (6, _message((7, b"\x08\x01"), (1, point), (1, point))),  # a shape never seen: left out
    )
    decoded = is2.markers(VIDEO_MARKERS + more)
    assert [(marker["role"], marker["shape"]) for marker in decoded[4:]] == [
        ("user", "polygon"),
        ("user", "point"),
        ("user", "point"),
        ("user", "point"),
    ]
    assert decoded[4]["points"] == [[1, 1], [5, 1], [3, 3]] and decoded[4]["id"] == POLYGON_ID


def test_jpeg_size_is_that_of_the_frame_segment():
    def segment(marker, height, width):
        size = struct.pack(">HH", height, width)
        return bytes([0xFF, marker]) + b"\x00\x11\x08" + size + bytes(10)

    # A Huffman table first (read as a size it would be 2x1), then a progressive frame.
    picture = b"\xff\xd8" + segment(0xC4, 1, 2) + segment(0xC2, 960, 1280)
    assert is2._jpeg_size(picture) == [1280, 960]


def test_colour_scale_not_set_around_a_change_of_range():
    for low in (-273.15, -104.2, -103.6):  # the three values real frames hold
        info = parse(_message((14, _message((6, low), (7, 20.0)))))
        assert is2.display_settings(info)["DisplayRange"] is None, low
    info = parse(_message((14, _message((6, -40.0), (7, 20.0)))))
    assert is2.display_settings(info)["DisplayRange"] == [-40.0, 20.0]


def test_damaged_archive_is_a_bad_zip_file(tmp_path):
    good = _classic_is2(tmp_path / "a.is2", TEMPERATURES, LOW_RANGE, 0.95, 22.0).read_bytes()
    entry = good.rindex(b"PK\x01\x02")  # the last entry of the directory
    # The version needed to read it, the "encrypted" flag, the compression method: what
    # zipfile reports as NotImplementedError or RuntimeError, some of it only when reading.
    for offset, value in ((6, 99), (8, 1), (10, 99)):
        damaged = bytearray(good)
        damaged[entry + offset] = value
        (tmp_path / "bad.is2").write_bytes(damaged)
        with pytest.raises(zipfile.BadZipFile):
            read_is2(tmp_path / "bad.is2")
        assert main([str(tmp_path / "bad.is2")]) == 1


def test_cli_prints_summary_and_exports_csv(tmp_path, capsys):
    path = _classic_is2(tmp_path / "a.is2", TEMPERATURES, LOW_RANGE, 0.95, 22.0)
    assert main([str(path), "--export-csv", str(tmp_path / "out.csv")]) == 0
    out = capsys.readouterr().out
    assert "Size: 8 x 6" in out and "Emissivity: 0.95, transmission: 1, background: 22.0" in out
    assert "Captured: unknown" in out
    assert "min -20.0 °C, max 390.0 °C, average 185.0 °C, center 145.7 °C" in out
    np.testing.assert_allclose(
        np.loadtxt(tmp_path / "out.csv", delimiter=","), read_is2(path)["data"], atol=0.005
    )
    assert main([str(tmp_path / "missing.is2")]) == 1
    assert main([str(_rex_is2(tmp_path / "b.is2", "TiNew", range(WIDTH * HEIGHT)))]) == 1
    (tmp_path / "cut.is2").write_bytes(path.read_bytes()[:-30])  # a half-copied file
    assert main([str(tmp_path / "cut.is2")]) == 1
    capsys.readouterr()
    assert main([str(_wide_is2(tmp_path / "wide.is2"))]) == 0
    assert "Captured: 2026-12-18 10:50:20.135" in capsys.readouterr().out.splitlines()


def _ebml(element_id, *children):
    """A Matroska element with an 8-byte size."""
    payload = b"".join(children)
    id_bytes = element_id.to_bytes((element_id.bit_length() + 7) // 8, "big")
    return id_bytes + (1 << 56 | len(payload)).to_bytes(8, "big") + payload


def _is3(path, visible, thermal, attachment, thermal_size=(640, 481), audio=(), sound=None):
    """Write a Matroska file laid out like an .is3: an H.264 track, a V_FLUKE/HUFF track,
    the audio track some videos have (``sound``: its samples per second, channels and bits
    per sample; ``None`` for one the track does not give, bytes for a frequency as they are)
    and the Fluke attachment."""

    def track(number, codec, width, height):
        size = _ebml(0xB0, width.to_bytes(2, "big")), _ebml(0xBA, height.to_bytes(2, "big"))
        return _ebml(0xAE, _ebml(0xD7, bytes([number])), _ebml(0x86, codec), _ebml(0xE0, *size))

    def block(number, frame):  # SimpleBlock: track, int16 timecode, flags, frame
        return _ebml(0xA3, bytes([0x80 | number, 0, 0, 0]) + frame)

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


def test_is3_extracts_visible_track_and_metadata_synthetic(tmp_path, capsys):
    frames = [b"\x00\x00\x00\x01first", b"\x00\x00\x00\x01second"]
    path = tmp_path / "CLIP.IS3"  # cameras write upper-case extensions
    # A 640x720 picture (sizes are stored doubled): a 480x540 part with its corner at 80, 90.
    visible_info = _message((1, 1280), (2, 1440), (17, 960), (18, 1080), (15, 160), (16, 180))
    _is3(path, frames, [b"thermal"] * 2, _message((4, _camera_info()), (7, visible_info)))
    video = read_is3(path, output_dir=tmp_path / "out")
    assert Path(video["visible_video_path"]) == tmp_path / "out" / "CLIP_visible.h264"
    assert (tmp_path / "out" / "CLIP_visible.h264").read_bytes() == b"".join(frames)
    assert (video["Duration"], video["FrameCount"]) == (5.0, 2)
    assert (video["VisibleSize"], video["size"]) == ([640, 480], [640, 480])
    assert video["ThermalRegion"] == [80, 60, 560, 420]  # in pixels of the visible picture
    for attachment in (_message((4, _camera_info())), _message((7, _message((1, 1280))))):
        other = _is3(tmp_path / "other.is3", frames, [b"thermal"] * 2, attachment)
        assert read_is3(other, output_dir=tmp_path / "out")["ThermalRegion"] is None
    _is3(tmp_path / "other.is3", frames, [b"thermal"], _message((7, _message((17, 1.5)))))
    with pytest.raises(ValueError, match="unexpected type"):  # a size that is not a whole number
        read_is3(tmp_path / "other.is3", output_dir=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()  # nothing is left behind
    assert (video["CameraModel"], video["ThermalCodecID"]) == ("TiTest", "V_FLUKE/HUFF")
    # Thermal frames that cannot be decoded cost what only they can tell, nothing else.
    assert video["StartDateTime"] is video["EndDateTime"] is video["FrameRate"] is None
    assert video["markers"] == [] and video["preview"] is None and video["audio_path"] is None
    assert main([str(path)]) == 0 and "5.0 s, 2 frames" in capsys.readouterr().out
    assert (tmp_path / "CLIP_visible.h264").exists()  # default: next to the source
    assert main([str(path), "--export-csv", str(tmp_path / "out.csv")]) == 1
    assert "Only .is2" in capsys.readouterr().err


# (code, code length, value). The first bit read is bit 0 of the code; the last entry is the
# escape, whatever its value, and an ordinary entry may hold that value too.
HUFF_TABLE = [(0b0, 1, 0), (0b01, 2, 1), (0b011, 3, -1), (0b111, 3, -1)]
HUFF_REPEAT = [(0b1, 1, 0), (0b0, 1, -1)]  # what cameras write when the image did not change
# As in real frames: codes of 1 to 16 bits, one of them sixteen 1 bits (-1 as an int16). Here
# 2 is coded with it, 0, -1 and -2 with 2 to 4 bits, and the escape is the 1-bit code.
HUFF_LONG = [(-1, 16, 2), *(((1 << n) - 1, n + 1, 1 - n) for n in range(15, -1, -1))]


def _huff_frame(samples, previous=None, table=HUFF_TABLE):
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


def _unchanged(count):
    """The "same as the previous frame" frame: a table of one 1-bit code, then 0 bits."""
    return bytes.fromhex("0000 0100 0000 0100 0000") + bytes(2 * -(-count // 16))


def test_huff_frames_round_trip():
    rng = np.random.default_rng(0)
    # Steps of 0 and ±1 use the table, ±2 and the jumps are escaped; sums wrap at 16 bits.
    key = np.cumsum(rng.integers(-2, 3, 600)) % 65536
    key[:5] = 0, 65535, 0, 40000, 39999
    delta = (key + rng.integers(-2, 3, key.size)) % 65536
    decoded_key = _decode_frame(_huff_frame(key), None, key.size)
    assert decoded_key.dtype == np.uint16 and np.array_equal(decoded_key, key)
    assert np.array_equal(_decode_frame(_huff_frame(delta, key), decoded_key, key.size), delta)
    assert np.array_equal(
        _decode_frame(_huff_frame(delta, delta, HUFF_REPEAT), delta, key.size), delta
    )
    assert np.array_equal(_decode_frame(_huff_frame(key, table=HUFF_LONG), None, key.size), key)
    for damaged, error in [
        (_huff_frame(key)[:-2], "truncated"),  # the stream ends early
        (_huff_frame(key)[:100], "truncated"),  # or much earlier: the walk runs off its end
        (_huff_frame(key) + b"\x00\x00", "truncated"),  # or goes on after the last sample
        (_huff_frame(key)[:9], "Truncated"),  # cut inside the table
        (_huff_frame(key, table=HUFF_TABLE[1:]), "prefix code"),  # a window matches no entry
        (_huff_frame(key, table=[(0, 1, 0), (1, 1, 1), (1, 2, -1)]), "prefix code"),  # or two
        (_huff_frame(key, table=[(0, 0, 0), *HUFF_TABLE]), "code length"),
        (_huff_frame(key, table=[(0, 17, 0), *HUFF_TABLE]), "code length"),
    ]:
        with pytest.raises(ValueError, match=error):
            _decode_frame(damaged, None, key.size)
    # Two kinds of frame are not coded: the samples as they are, and "nothing changed".
    for marker in (b"\x02\x00", b"\x02\x01"):
        stored = marker + b"\x07\x00" + key.astype("<u2").tobytes()
        assert np.array_equal(_decode_frame(stored, None, key.size), key)
        for wrong_length in (stored[:-2], stored + b"\x00\x00"):
            with pytest.raises(ValueError, match="Truncated"):
                _decode_frame(wrong_length, None, key.size)
    assert np.array_equal(_decode_frame(_unchanged(key.size), delta, key.size), delta)
    # The first samples alone (the header row of a frame) come out the same, whatever the
    # kind of frame, from the start of the stream.
    for limit in (1, 7, key.size):
        part = _decode_frame(_huff_frame(key), None, key.size, limit)
        assert part.dtype == np.uint16 and np.array_equal(part, key[:limit])
        following = _decode_frame(_huff_frame(delta, key), part, key.size, limit)
        assert np.array_equal(following, delta[:limit])
        long_codes = _decode_frame(_huff_frame(key, table=HUFF_LONG), None, key.size, limit)
        assert np.array_equal(long_codes, key[:limit])
        assert np.array_equal(_decode_frame(stored, None, key.size, limit), key[:limit])
        assert _decode_frame(_unchanged(key.size), part, key.size, limit) is part
    with pytest.raises(ValueError, match="truncated"):  # the stream ends before the 600th
        _decode_frame(_huff_frame(key)[:60], None, key.size, key.size)
    ones = _huff_frame(np.zeros(16, np.uint16), table=HUFF_REPEAT)  # 16 one-bit symbols
    assert _decode_frame(ones, None, 40, 16).tolist() == [0] * 16
    with pytest.raises(ValueError, match="truncated"):  # the 17th would be read from nothing
        _decode_frame(ones, None, 40, 17)
    with pytest.raises(ValueError, match="Truncated"):  # a stored frame is checked whole
        _decode_frame(stored[:-2], None, key.size, 7)
    still = np.zeros(320 * 241, np.uint16)  # a real frame: a multiple of 16 samples, 9650 bytes
    assert _decode_frame(is3._UNCHANGED + bytes(9640), still, still.size) is still
    for unknown in (
        b"\x01\x02" + _huff_frame(key)[2:],
        b"\x03\x01" + bytes(100),
        b"\x02\x02" + stored[2:],  # only 02 00 and 02 01 were seen
        b"\x00\x00" + _huff_frame(delta, key)[2:],  # 00 00 is known in one form only
        _unchanged(key.size) + b"\x00\x00",
        _unchanged(key.size)[:-1] + b"\x01",  # a bit set where all were 0
    ):
        with pytest.raises(UnsupportedCameraError, match="frame type"):
            _decode_frame(unknown, key, key.size)
    with pytest.raises(UnsupportedCameraError, match="frame type"):  # nothing to repeat
        _decode_frame(_unchanged(key.size), None, key.size)
    full = _huff_frame(np.zeros(16, np.uint16), table=HUFF_REPEAT)  # 16 one-bit symbols
    assert _decode_frame(full, None, 1).tolist() == [0]  # 15 bits of padding are fine
    for payload, count in [(full, 17), (full + b"\x00\x00", 16)]:  # 1 bit short, 16 spare
        with pytest.raises(ValueError, match="truncated"):
            _decode_frame(payload, None, count)
    # A size no picture has is refused without building anything of that size.
    with pytest.raises(UnsupportedCameraError, match="frame type"):
        _decode_frame(_unchanged(16), still, 1 << 62)
    with pytest.raises(ValueError, match="Truncated"):  # more samples than the frame has
        _decode_frame(stored, None, key.size, key.size + 1)
    # Every symbol escaped with a 16-bit escape code: 32 bits each, the most there can be,
    # which is what bounds the bytes read for the first samples.
    table = [*(((1 << n) - 1, n + 1, 1 - n) for n in range(15)), (0x7FFF, 16, 99), (-1, 16, 0)]
    samples = (np.arange(1, 41) * 1000).astype(np.uint16)
    longest = _huff_frame(samples, table=table)
    assert len(longest) == 4 + 6 * len(table) + 4 * samples.size
    for limit in (None, 1, 7, samples.size):
        assert np.array_equal(_decode_frame(longest, None, 40, limit), samples[:limit])
    assert is3._float(struct.pack(">f", 2.5), "x") == 2.5  # floats of 4 bytes are read too


def test_is3_thermal_frames_synthetic(tmp_path, monkeypatch):
    info = _message((10, 0.9), (11, 90.0), (12, 0.8))  # effective emissivity 0.72
    attachment = _message((1, info), (4, _camera_info()), (5, _calibration(*BOTH_RANGES)))
    # (object temperatures, calibration curve, header flags = 511 - range number)
    scenes = [
        (TEMPERATURES, LOW_RANGE, 511),
        (TEMPERATURES[::-1], LOW_RANGE, 511),
        (TEMPERATURES[::-1], LOW_RANGE, 511),
        (TEMPERATURES, HIGH_RANGE, 507),  # the camera switched measurement range
        (TEMPERATURES[::-1], HIGH_RANGE, 507),
    ]
    raw = [np.frombuffer(_ir_data(t, s, 0.72, 90.0, flags), "<u2") for t, s, flags in scenes]
    frames = [
        _huff_frame(raw[0]),
        _huff_frame(raw[1], raw[0]),
        _huff_frame(raw[2], raw[1], HUFF_REPEAT),
        _huff_frame(raw[3]),
        _huff_frame(raw[4], raw[3]),
    ]
    size = (WIDTH, HEIGHT + 1)
    path = _is3(tmp_path / "clip.is3", [], frames, attachment, size)

    decoded = list(read_is3_frames(path))
    assert len(decoded) == 5 and decoded[0].shape == (HEIGHT, WIDTH)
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
    calls = []
    monkeypatch.setattr(is3, "_decode_frame", lambda *a, f=_decode_frame: calls.append(a) or f(*a))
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
        next(read_is3_frames(_is3(tmp_path / "a.is3", [], frames[1:], attachment, size)))
    with pytest.raises(UnsupportedCameraError, match="emissivity"):
        next(read_is3_frames(_is3(tmp_path / "b.is3", [], frames, _message((4, b"")), size)))
    no_curves = _message((1, info), (5, _message((3, 1))))  # a number where a range belongs
    with pytest.raises(ValueError, match="Not a protobuf message"):
        next(read_is3_frames(_is3(tmp_path / "d.is3", [], frames, no_curves, size)))
    other = tmp_path / "c.is3"
    other.write_bytes(path.read_bytes().replace(b"V_FLUKE/HUFF", b"V_OTHER/CODE"))
    with pytest.raises(UnsupportedCameraError, match="thermal track"):
        next(read_is3_frames(other))


def test_is3_frames_stored_unchanged_or_not_pictures(tmp_path, monkeypatch):
    info = _message((10, 0.9), (11, 22.0), (12, 1.0))
    attachment = _message((1, info), (4, _camera_info()), (5, _calibration(*BOTH_RANGES)))
    scenes = TEMPERATURES, TEMPERATURES[::-1]
    hot, cold = (np.frombuffer(_ir_data(t, LOW_RANGE, 0.9, 22.0, 511), "<u2") for t in scenes)
    junk = np.arange(1, hot.size + 1, dtype=np.uint16) * 257  # its first row is no header
    cut = np.where(np.arange(hot.size) < 3 * WIDTH, hot, 0)  # a header, a picture cut short
    frames = [
        _huff_frame(hot),
        b"\x02\x00\x00\x00" + cold.tobytes(),  # stored as it is, where coding would not pay
        _huff_frame(hot, cold),  # the difference from that frame, not from the keyframe
        _unchanged(hot.size),
        _huff_frame(junk, hot),  # the camera's own picture turns into junk for two frames
        _unchanged(hot.size),
        _huff_frame(cold, junk),  # and back: what comes after is still right
        _huff_frame(cut, cold),
    ]
    path = tmp_path / "clip.is3"
    _is3(path, [b"visible"] * 8, frames, attachment, (WIDTH, HEIGHT + 1), audio=[b"pcm"] * 9)

    with pytest.warns(UserWarning, match="not a picture") as caught:
        decoded = list(read_is3_frames(path))
    assert [str(warning.message).split()[1] for warning in caught] == ["4", "5", "7"]
    not_pictures = [bool(np.isnan(frame).all()) for frame in decoded]
    assert not_pictures == [False] * 4 + [True] * 2 + [False, True]
    assert decoded[4].shape == (HEIGHT, WIDTH)
    for index, temperatures in zip((0, 1, 2, 3, 6), (0, 1, 0, 0, 1)):
        np.testing.assert_allclose(decoded[index].ravel(), scenes[temperatures], atol=0.5)
    # Frame 3 needs the frames since the stored one, and no more.
    calls = []
    monkeypatch.setattr(is3, "_decode_frame", lambda *a, f=_decode_frame: calls.append(a) or f(*a))
    assert np.array_equal(next(read_is3_frames(path, 3)), decoded[3]) and len(calls) == 3
    assert read_is3(path)["FrameCount"] == 8  # pictures: the audio track has more blocks
    # A header is field 1 holding the numbers 1 and 2: one of the two, or a number, is not.
    for row in (_message((1, _message((1, 0)))), _message((1, _message((2, 511)))), b"\x08\x07"):
        assert frame_header(row) == {}
    assert frame_header(_message((1, _message((1, 0), (2, 511))))) == {1: [0], 2: [511]}


def test_is3_frame_info_recording_time_and_audio(tmp_path, monkeypatch):
    start = datetime(2018, 9, 16, 23, 59, 59, 900000)  # the clock passes midnight
    times = [start + timedelta(milliseconds=ms) for ms in (0, 111, 151, 1500, 1611)]

    def picture(index, flags, segments, display=(20.0, 400.0), distance=588.68):
        info = (
            (3, _clock(times[index])),
            (14, _message((6, display[0]), (7, display[1]))),
            (19, _message((1, distance))),
        )
        data = _ir_data(WIDE_TEMPERATURES, segments, 0.9, 22.0, flags, index, info, WIDE)
        return np.frombuffer(data, "<u2")

    raw = [
        picture(0, 511, LOW_RANGE),
        picture(1, 511, LOW_RANGE, distance=-1.0),  # no distance measured
        picture(2, 507, HIGH_RANGE, display=(-273.15, 1.5)),  # a new range: no colour scale yet
        np.arange(1, 5 * WIDE + 1, dtype=np.uint16) * 257,  # not a picture: no header
        picture(4, 507, HIGH_RANGE),
    ]
    frames = [
        _huff_frame(raw[0]),
        _huff_frame(raw[1], raw[0]),
        b"\x02\x00\x00\x00" + raw[2].tobytes(),
        _huff_frame(raw[3], raw[2]),
        _huff_frame(raw[4], raw[3]),
    ]
    image_info = _message(
        (3, _clock(start - timedelta(seconds=51))),  # some time before the recording
        (10, 0.9),
        (11, 22.0),
        (12, 1.0),
        (13, _message((1, _sint(165)))),
        (14, _message((2, 19), (6, 5.0), (7, 6.0))),
    )
    camera = _camera_info(
        None, (WIDE, 4), (20, _message((1, _sint(2017)), (2, _sint(2)), (3, _sint(7)), (4, 0)))
    )
    attachment = _message(
        (1, image_info),
        (2, VIDEO_MARKERS),
        (4, camera),
        (5, _calibration(*BOTH_RANGES)),
        (6, _jpeg(640, 480)),
    )
    sounds = [np.arange(888, dtype="<i2").tobytes(), np.arange(-896, 0, dtype="<i2").tobytes()]
    path = tmp_path / "clip.is3"
    _is3(path, [b"visible"] * 5, frames, attachment, (WIDE, 5), sounds, (8000.0, 1, 16))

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
    assert [bool(np.isnan(frame).all()) for frame in decoded] == [t is None for t in times[:3]] + [
        True,
        False,
    ]
    for frame, limits in zip(decoded[:3], (low, low, high)):
        assert limits["RangeLimits"][0] <= frame.min() and frame.max() <= limits["RangeLimits"][1]
    # ... but decodes the header rows only, of the frames it needs only.
    calls = []
    monkeypatch.setattr(is3, "_decode_frame", lambda *a, f=_decode_frame: calls.append(a) or f(*a))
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
    assert video["preview"] == _jpeg(640, 480)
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
        _is3(path, [b"visible"] * 5, frames, attachment, (WIDE, 5), sounds, form)
        video = read_is3(path, output_dir=tmp_path / "other")
        assert (video["AudioCodecID"], video["audio_path"]) == ("A_PCM/INT/LIT", None)
        assert (
            video["AudioDuration"] is None and not (tmp_path / "other" / "clip_audio.wav").exists()
        )
    # A marker list that is damaged is an error, and nothing is written then either.
    damaged = _message((1, image_info), (2, _message((1, 7))), (4, camera))
    _is3(path, [b"visible"] * 5, frames, damaged, (WIDE, 5))
    with pytest.raises(ValueError, match="protobuf"):
        read_is3(path, output_dir=tmp_path / "damaged")
    assert not (tmp_path / "damaged").exists()


def test_is3_unusual_or_damaged_container(tmp_path):
    info = _message((10, 0.9), (11, 22.0), (12, 1.0))
    attachment = _message((1, info), (4, _camera_info()), (5, _calibration(*BOTH_RANGES)))
    scenes = TEMPERATURES, TEMPERATURES[::-1]
    raw = [np.frombuffer(_ir_data(t, LOW_RANGE, 0.9, 22.0, 511), "<u2") for t in scenes]
    frames = [_huff_frame(raw[0]), _huff_frame(raw[1], raw[0])]
    size = (WIDTH, HEIGHT + 1)
    path = _is3(tmp_path / "clip.is3", [b"visible"], frames, attachment, size)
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
    damaged = [
        ("truncated", good[:3]),  # cut inside the first element id
        ("past the end", good[: good.index(frames[0]) + 9]),  # cut inside a frame
        ("No Fluke attachment", good[: good.index(frames[1]) - 13]),  # or between two elements
        ("past the end", good[:300] + b"\xff" * (len(good) - 300)),  # a block of unknown size
        ("past the end", resized(good, cluster + 12, 5)),  # a Cluster shorter than its first block
        ("Duration", resized(good, good.index(struct.pack(">d", 2500.0)), 3)),
        ("block", resized(good, good.index(b"\x82\x00\x00\x00" + frames[1]), 1)),
        ("track without a number", good.replace(track_number, b"\xec" + track_number[1:])),
        ("Laced", good.replace(b"\x82\x00\x00\x00" + frames[1], b"\x82\x00\x00\x02" + frames[1])),
        ("TimecodeScale", resized(good, good.index((2_000_000).to_bytes(3, "big")), 9)),
        ("unexpected type", _is3(path, [b"visible"], frames, b"\x08\x01", size).read_bytes()),
    ]
    for message, content in damaged:
        path.write_bytes(content)
        for read in (read_is3, lambda video: list(read_is3_frames(video))):
            with pytest.raises(ValueError, match=message):
                read(path)
    assert not (tmp_path / "clip_visible.h264").exists()  # also with a damaged attachment


def _clip(ranges=BOTH_RANGES, extra=(), flags=(511, 511, 507, None, 507)):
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
        info = ((3, _clock(times[index])),)
        data = _ir_data(WIDE_TEMPERATURES, segments, 0.9, 22.0, flag, index, info, WIDE)
        raw.append(np.frombuffer(data, "<u2"))
    frames = [_huff_frame(raw[0])] + [_huff_frame(b, a) for a, b in zip(raw, raw[1:])]
    attachment = _message(
        (1, _message((10, 0.9), (11, 22.0), (12, 1.0))),
        (2, VIDEO_MARKERS),
        (4, _camera_info(None, (WIDE, 4))),
        (5, _calibration(*ranges)),
        *extra,
    )
    return frames, attachment, times


def test_is3_audio_in_other_forms(tmp_path):
    frames, attachment, _ = _clip()
    sounds = [np.arange(888, dtype="<i2").tobytes(), np.arange(-896, 0, dtype="<i2").tobytes()]
    path = tmp_path / "clip.is3"
    _is3(path, [b"visible"] * 5, frames, attachment, (WIDE, 5), sounds, (16000.0, 2, 16))
    video = read_is3(path, output_dir=tmp_path / "out")
    assert video["AudioDuration"] == (888 + 896) / 2 / 16000  # two channels
    with wave.open(video["audio_path"]) as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 2, 2)
        assert audio.readframes(audio.getnframes()) == b"".join(sounds)
    # 8000 Hz and one channel when the track does not say, as Matroska has it.
    _is3(path, [], frames, attachment, (WIDE, 5), sounds, (None, None, 16))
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
    _is3(path, [], frames, attachment, (WIDE, 5), sounds, (b"\x01\x02\x03", 1, 16))
    with pytest.raises(ValueError, match="SamplingFrequency"):
        read_is3(path, output_dir=tmp_path / "bad")
    damaged = _clip(extra=((7, _message((17, 1.5))),))[1]
    _is3(path, [], frames, damaged, (WIDE, 5), sounds, (8000.0, 1, 16))
    with pytest.raises(ValueError, match="unexpected type"):
        read_is3(path, output_dir=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_is3_recording_time_of_one_frame_or_none(tmp_path, monkeypatch):
    visible_info = _message((1, 1280), (2, 1440), (17, 960), (18, 1080), (15, 160), (16, 180))
    frames, attachment, times = _clip(extra=((6, b"\x89PNG"), (7, visible_info)))
    path = tmp_path / "clip.is3"
    video = read_is3(_is3(path, [b"v"], frames[:1], attachment, (WIDE, 5)), extract=False)
    assert (video["StartDateTime"], video["EndDateTime"]) == (times[0], times[0])
    assert video["FrameRate"] is None  # one frame: no time passed
    assert video["preview"] is None  # field 6 is not a JPEG
    # The region is in pixels of the visible picture (640x480), not of the thermal one.
    assert video["size"] == [WIDE, 4] and video["ThermalRegion"] == [80, 60, 560, 420]
    video = read_is3(_is3(path, [b"v"], [], attachment, (WIDE, 5)), extract=False)
    assert video["StartDateTime"] is video["EndDateTime"] is video["FrameRate"] is None
    assert video["FrameCount"] == 1 and video["size"] == [WIDE, 4]
    calls = []
    monkeypatch.setattr(is3, "_decode_frame", lambda *a, f=_decode_frame: calls.append(a) or f(*a))
    read_is3(_is3(path, [b"v"], frames, attachment, (WIDE, 5)), extract=False)
    assert calls and all(call[3:] == (WIDE,) for call in calls)  # header rows only


def test_is3_frame_info_with_one_range_one_frame_at_a_time(tmp_path, monkeypatch):
    # One range, whatever the flags say (as read_is3_frames has it), and nothing for a frame
    # that is no picture.
    frames, attachment, _ = _clip(BOTH_RANGES[:1], flags=(507, 507, 507, None, 507))
    path = _is3(tmp_path / "clip.is3", [], frames, attachment, (WIDE, 5))
    info = list(read_is3_frame_info(path))
    assert [frame["RangeLimits"] for frame in info] == [[-30.0, 410.0]] * 3 + [None, [-30.0, 410.0]]
    assert info[3] == dict.fromkeys(info[0], None) | {"Index": 3}
    calls = []
    monkeypatch.setattr(is3, "_decode_frame", lambda *a, f=_decode_frame: calls.append(a) or f(*a))
    generator = read_is3_frame_info(path)
    assert calls == []
    assert next(generator)["Index"] == 0 and len(calls) == 1


def test_cli_describes_a_video(tmp_path, capsys):
    frames, attachment, _ = _clip()
    sounds = [np.arange(888, dtype="<i2").tobytes()]
    path = tmp_path / "clip.is3"
    _is3(path, [b"visible"] * 5, frames, attachment, (WIDE, 5), sounds, (8000.0, 1, 16))
    assert main([str(path)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "Recorded: 2018-09-16 23:59:59.900 to 2018-09-17 00:00:01.511" in out
    assert any(line.endswith("5 frames, 2.48 frames/s by the camera's clock") for line in out)
    sound = [line for line in out if line.startswith("Audio: ")]
    assert len(sound) == 1 and sound[0].startswith("Audio: A_PCM/INT/LIT -> ")
    assert sound[0].endswith("clip_audio.wav")
    _is3(path, [b"visible"] * 5, frames, attachment, (WIDE, 5), sounds, (8000.0, 1, 8))
    assert main([str(path)]) == 0
    assert "Audio: A_PCM/INT/LIT -> not written" in capsys.readouterr().out.splitlines()
    _is3(path, [b"visible"] * 5, frames, attachment, (WIDE, 5))
    assert main([str(path)]) == 0
    assert "Audio" not in capsys.readouterr().out


# --- regression tests against real sample files ---------------------------------------

ROOT = Path(__file__).resolve().parent.parent
# samples/is2/<camera model>/<name>.IS2 (+ <name>.txt or .csv SmartView export), samples/is3/*.IS3
SAMPLES = sorted(p for p in (ROOT / "samples").rglob("*") if p.is_file())
IS2_SAMPLES = [p for p in SAMPLES if p.suffix.lower() == ".is2"]
IS3_SAMPLES = [p for p in SAMPLES if p.suffix.lower() == ".is3"]

# SmartView's export is rounded to 0.1 °C. IR.data models reproduce it: every pixel has to be
# within that rounding. The TiS75+/PTi120 conversions rely on empirical constants (see is2.py):
# these are the mean absolute errors (°C) allowed for their samples.
REX_MEAN_TOLERANCE_C = {"00001": 0.15, "00002": 0.2, "00003": 0.2, "00004": 0.35, "PTi120_ex": 0.15}
REX_DEFAULT_MEAN_TOLERANCE_C, REX_MAX_TOLERANCE_C = 0.35, 1.0


def _load_smartview_export(path: Path) -> np.ndarray:
    """Parse a SmartView "all temperatures" export: UTF-16, one header row and column of pixel
    indices; tab-separated with a decimal comma (.txt) or comma-separated (.csv). A leading '~'
    flags values outside the calibrated range."""
    lines = path.read_bytes().decode("utf-16").splitlines()
    separator = "," if path.suffix.lower() == ".csv" else "\t"
    header = next(
        i for i, line in enumerate(lines) if line.startswith(separator) and line[1:2].isdigit()
    )
    return np.array(
        [
            [
                float(cell.replace(",", ".").lstrip("~"))
                for cell in line.split(separator)[1:]
                if cell.strip()
            ]
            for line in lines[header + 1 :]
            if line.strip()
        ]
    )


@pytest.mark.parametrize("path", IS2_SAMPLES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_sample_matches_smartview(path):
    image = read_is2(path)
    data = image["data"]
    assert data.shape == (image["size"][1], image["size"][0]) and np.isfinite(data).all()
    # What the file says about the picture agrees with the picture.
    assert isinstance(image["CaptureDateTime"], datetime)
    markers = {marker["role"]: marker for marker in image["markers"]}
    x, y = markers["center_point"]["points"][0]
    assert image["CenterTemp"] == data[y, x]
    for role, extreme in (("hot_point", data.max()), ("cold_point", data.min())):
        if markers[role]["points"]:  # not computed by a Ti300 or Ti480P itself
            x, y = markers[role]["points"][0]
            assert data[y, x] == extreme, role
    left, top, right, bottom = image["ThermalRegion"]
    assert 0 <= left < right <= image["VisibleSize"][0]
    assert 0 <= top < bottom <= image["VisibleSize"][1]
    if image["MeasurementRange"]:
        low, high = image["RangeLimits"]
        assert low <= image["MeasurementRange"][0] < image["MeasurementRange"][1] <= high
        assert low <= data.min() and data.max() <= high
    export = next((e for e in map(path.with_suffix, (".txt", ".csv")) if e.exists()), None)
    if export is None:
        pytest.skip("no SmartView export for this sample")
    reference = _load_smartview_export(export)
    # SmartView exports a frame saved from a video (the Ti480P samples) as 480x360 cells: the
    # first values of the 640x480 frame in file order, cut into rows of the wrong length.
    # Comparing in file order covers that case and is the plain comparison for every other file.
    assert reference.size == data.size or reference.shape == (360, 480)
    error = np.abs(data.ravel()[: reference.size] - reference.ravel())
    if image["CameraModel"] in _REX_CONVERTERS:
        assert error.mean() < REX_MEAN_TOLERANCE_C.get(path.stem, REX_DEFAULT_MEAN_TOLERANCE_C)
        assert error.max() < REX_MAX_TOLERANCE_C
    else:
        assert error.max() < 0.051


@pytest.mark.parametrize("path", IS3_SAMPLES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_is3_extracts_visible_track_and_metadata(path, tmp_path):
    video = read_is3(path, output_dir=tmp_path)
    assert video["FrameCount"] > 0 and video["Duration"] > 0
    assert video["VisibleSize"] == [640, 480] and video["CameraModel"]
    stream = Path(video["visible_video_path"])
    assert stream.parent == tmp_path
    assert stream.read_bytes()[:4] == b"\x00\x00\x00\x01"  # H.264 Annex-B start code
    assert video["size"] in ([640, 480], [320, 240]) and 0 < video["Emissivity"] <= 1
    assert video["ThermalRegion"] in ([80, 60, 560, 420], [120, 90, 520, 390])  # Ti480P, Ti300
    assert video["preview"][:2] == b"\xff\xd8" and isinstance(video["CalibrationDate"], date)
    roles = [marker["role"] for marker in video["markers"]]
    assert roles[:4] == ["center_point", "center_box", "hot_point", "cold_point"]
    # The camera's clock, frame by frame: it never goes back, and it tells the real frame rate
    # (the container says 9 frames a second for every video).
    info = list(read_is3_frame_info(path))
    assert [frame["Index"] for frame in info] == list(range(video["FrameCount"]))
    times = [frame["Time"] for frame in info if frame["Time"]]
    assert times == sorted(times) and len(set(times)) == len(times)
    assert (video["StartDateTime"], video["EndDateTime"]) == (times[0], times[-1])
    assert 7.0 < video["FrameRate"] < 9.1
    assert list(read_is3_frame_info(path, -3)) == info[-3:]
    for index in (0, len(info) // 2, len(info) - 1):  # the range in the header is the frame's
        frame, (low, high) = next(read_is3_frames(path, index)), info[index]["RangeLimits"]
        assert low <= frame.min() and frame.max() <= high
        assert info[index]["DisplayRange"][0] < info[index]["DisplayRange"][1]


@pytest.mark.parametrize("path", IS3_SAMPLES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_is3_thermal_frames_match_export(path, tmp_path):
    """Against a per-frame temperature export of the video: a MATLAB v7.3 file with the frames
    as ``T_matrix`` (uint16, scaled linearly between its ``Tmin`` and ``Tmax`` attributes)."""
    h5py = pytest.importorskip("h5py")
    export = path.with_suffix(".mat")
    if not export.exists():
        pytest.skip("no temperature export for this sample")
    with h5py.File(export, "r") as mat:
        reference = mat["T_matrix"]
        low, high = (float(np.ravel(mat.attrs[name])[0]) for name in ("Tmin", "Tmax"))
        count = reference.shape[0]
        assert read_is3(path, output_dir=tmp_path)["FrameCount"] == count
        # A keyframe, its delta frames and the next keyframe; the frames around the change of
        # measurement range of the sample video; then some from all over it.
        picked = [*range(10), 346, 347, *range(250, count, 250), count - 1]
        for index in (i for i in picked if i < count):
            frame = next(read_is3_frames(path, index))
            expected = low + reference[index] * ((high - low) / 65535)
            assert frame.shape == expected.shape
            assert np.abs(frame - expected).max() < 0.02, index  # the export resolves 0.009 °C
