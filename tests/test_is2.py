"""``read_is2`` on ``.is2`` files that the tests write."""

import struct
import zipfile
from datetime import date, datetime

import numpy as np
import pytest

from builders import (
    BOTH_RANGES,
    HEIGHT,
    HIGH_RANGE,
    LOW_RANGE,
    POLYGON_ID,
    SAVED,
    TAKEN,
    TEMPERATURES,
    WIDE,
    WIDE_TEMPERATURES,
    WIDTH,
    calibration,
    camera_info,
    classic_is2,
    encode,
    is3_video,
    jpeg,
    raw_frame,
    rex_is2,
    sint,
    wide_is2,
    xy,
)
from fluke_thermal_reader import (
    UnsupportedCameraError,
    is2,
    read_is2,
    read_is3,
    read_is3_frame_info,
    read_is3_frames,
)
from fluke_thermal_reader.cli import main


def _counts_of(path):
    """The counts of the pixels of a file that `classic_is2` wrote."""
    with zipfile.ZipFile(path) as archive:
        return np.frombuffer(archive.read("Images/Main/IR.data"), "<u2")[WIDTH:].astype(int)


def test_classic_file_round_trips_temperatures(tmp_path):
    # Like real files: upper-case extension, three-decimal emissivity, and a background in the
    # second calibration segment.
    path = classic_is2(
        tmp_path / "A.IS2", TEMPERATURES, LOW_RANGE, emissivity=0.268, background=150.0
    )
    image = read_is2(path)
    assert image["size"] == [WIDTH, HEIGHT] and image["data"].shape == (HEIGHT, WIDTH)
    assert image["data"].dtype == np.float64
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
    assert (image["FileName"], image["CameraManufacturer"]) == ("A.IS2", "Fluke")
    assert image["photo"] == b"the larger photo" and image["thumbnail"] == b"thumb"
    assert image["AvgTemp"] == image["data"].mean()


def test_conversion_goes_by_whole_counts(tmp_path):
    # The counts of the background (338.4 here) and those of the object are whole numbers, as in
    # SmartView. This curve is a line, so the temperatures can be told to the last digit.
    path = classic_is2(tmp_path / "a.is2", TEMPERATURES, HIGH_RANGE, 0.3, background=22.1)
    objects = np.round((_counts_of(path) - (1 - 0.3) * 338) / 0.3)
    np.testing.assert_allclose(read_is2(path)["data"].ravel(), (objects - 250) / 4, atol=1e-9)


@pytest.mark.parametrize("index, segments", [(0, LOW_RANGE), (4, HIGH_RANGE)])
def test_measurement_range_is_selected_from_frame_header(tmp_path, index, segments):
    path = classic_is2(
        tmp_path / "a.is2", TEMPERATURES, segments, 0.9, 22.0, flags=511 - index, ranges=BOTH_RANGES
    )
    image = read_is2(path)
    np.testing.assert_allclose(image["data"].ravel(), TEMPERATURES, atol=0.5)
    limit = 660.0 if index else 410.0  # the range that was used is the one reported
    assert image["RangeLimits"] == [-30.0, limit]
    assert image["MeasurementRange"] == [-20.0, limit - 10.0]


def test_ir_data_with_a_byte_too_many_or_a_header_that_runs_on(tmp_path):
    path = classic_is2(
        tmp_path / "a.is2", TEMPERATURES, LOW_RANGE, 0.9, 22.0, flags=511, ranges=BOTH_RANGES
    )
    expected = read_is2(path)["data"]
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    # A header ends in its row: a message that goes on into the counts is none, and the range is
    # then guessed (from a colour scale that this file does not have).
    row = encode((1, encode((1, 0), (2, 511), (30, b"\x01" * 12))))
    assert len(row) > 2 * WIDTH
    ir_data = members["Images/Main/IR.data"]
    for changed, refused in [(ir_data + b"\x00", False), (row + ir_data[len(row) :], True)]:
        with zipfile.ZipFile(path, "w") as archive:
            for name, content in {**members, "Images/Main/IR.data": changed}.items():
                archive.writestr(name, content)
        if refused:
            with pytest.raises(UnsupportedCameraError, match="measurement range"):
                read_is2(path)
        else:
            assert np.array_equal(read_is2(path)["data"], expected)


def test_measurement_range_falls_back_to_display_range(tmp_path):
    kwargs = dict(emissivity=0.9, background=22.0, ranges=BOTH_RANGES)
    path = classic_is2(
        tmp_path / "a.is2", TEMPERATURES, HIGH_RANGE, display=(-20.0, 390.0), **kwargs
    )
    with pytest.warns(UserWarning, match="Measurement range"):
        image = read_is2(path)
    np.testing.assert_allclose(image["data"].ravel(), TEMPERATURES, atol=0.5)
    assert image["RangeLimits"] == [-30.0, 660.0]
    with pytest.raises(UnsupportedCameraError, match="measurement range"):
        read_is2(classic_is2(tmp_path / "b.is2", TEMPERATURES, HIGH_RANGE, **kwargs))
    # A colour scale that is not set (see display_settings) is nothing to guess from.
    unset = classic_is2(
        tmp_path / "c.is2", TEMPERATURES, HIGH_RANGE, display=(-273.15, 390.0), **kwargs
    )
    with pytest.raises(UnsupportedCameraError, match="measurement range"):
        read_is2(unset)


def test_temperatures_are_clamped_to_the_range_limits(tmp_path):
    hot = np.full(WIDTH * HEIGHT, 399.0)
    hot[:2] = -45.0, -60.0  # below the low limit; the second is also below the curve
    path = classic_is2(
        tmp_path / "a.is2", hot, LOW_RANGE, 1.0, 22.0, ranges=[(0, 350.0, LOW_RANGE)]
    )
    image = read_is2(path)
    assert image["MaxTemp"] == 350.0 and image["data"].ravel()[:2].tolist() == [-30.0, -30.0]
    assert image["RangeLimits"] == [-30.0, 350.0] and image["MeasurementRange"] == [-20.0, 340.0]


def test_range_that_does_not_say_what_it_is_calibrated_for(tmp_path):
    # It still has its limits.
    curve = ((9, encode(*enumerate(segment, 1))) for segment in LOW_RANGE)
    bare = encode((3, encode((1, 0), (5, -30.0), (6, 410.0), *curve)))
    members = {"CalibrationData.gpbenc": bare}
    image = read_is2(wide_is2(tmp_path / "b.is2", members, header=False, saved_from_video=False))
    assert image["MeasurementRange"] is None and image["RangeLimits"] == [-30.0, 410.0]


def test_conversion_once_per_count_value_gives_the_same_numbers(tmp_path):
    # A picture whose counts span fewer values than it has pixels is converted once per value,
    # any other pixel by pixel. Two far pixels make the second kind of the first.
    near = np.linspace(30.0, 30.3, WIDTH * HEIGHT)
    far = near.copy()
    far[[0, -1]] = -20.0, 390.0
    images = []
    for name, scene in (("near.is2", near), ("far.is2", far)):
        path = classic_is2(tmp_path / name, scene, LOW_RANGE, 0.9, 22.0)
        counts = _counts_of(path)
        assert (counts.max() - counts.min() < counts.size) == (name == "near.is2")
        images.append(read_is2(path)["data"].ravel())
    assert np.array_equal(images[0][1:-1], images[1][1:-1])
    np.testing.assert_allclose(images[0], near, atol=0.02)
    np.testing.assert_allclose(images[1], far, atol=0.02)


def test_rex_file_decodes_signed_pixels(tmp_path):
    pixels = np.arange(WIDTH * HEIGHT) - 10  # includes -1, which is a regular value
    image = read_is2(rex_is2(tmp_path / "a.is2", "PTi120", pixels))
    np.testing.assert_allclose(image["data"].ravel(), 21.10 + 0.02534 * pixels)
    assert image["data"].dtype == np.float64
    assert image["Emissivity"] == 0.85 and image["PaletteColors"] is None
    # These files have no measurement ranges and no header row; they hold their palette, as
    # 0xAARRGGBB in signed 64-bit numbers.
    assert image["MeasurementRange"] is None and image["CaptureDateTime"] is None
    colours = [0xFF000000 - 2**32, 0xFF102030 - 2**32, 0xFFFFFFFF - 2**32]
    image = read_is2(rex_is2(tmp_path / "b.is2", "PTi120", pixels, palette=colours))
    assert image["PaletteColors"].dtype == np.uint8
    assert image["PaletteColors"].tolist() == [[0, 0, 0], [16, 32, 48], [255, 255, 255]]


def test_tis75_looks_pixels_up_in_the_lut(tmp_path):
    lut = np.arange(-400, 600, 2)  # tenths of °C; the -5.00 °C reference is entry 175
    pixels = np.arange(WIDTH * HEIGHT) - 10
    pixels[[0, -1]] = -1000, 1000  # beyond both ends of the table
    image = read_is2(rex_is2(tmp_path / "a.is2", "TiS75+", pixels, lut, reference=-500))
    expected = -15.0 + 0.2 * pixels  # pixel 0 is entry 175 - 50
    expected[[0, -1]] = -40.0, 59.8
    np.testing.assert_allclose(image["data"].ravel(), expected)
    assert image["data"].dtype == np.float64


def test_unsupported_files_raise(tmp_path):
    with pytest.raises(FileNotFoundError, match="File not found"):
        read_is2("nonexistent.is2")
    (tmp_path / "file.txt").write_text("not a thermal file")
    with pytest.raises(ValueError, match="Unsupported file format"):
        read_is2(tmp_path / "file.txt")
    with pytest.raises(UnsupportedCameraError, match="camera model 'TiNew'"):
        read_is2(rex_is2(tmp_path / "a.is2", "TiNew", range(WIDTH * HEIGHT)))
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


def test_files_without_what_the_conversion_needs_are_refused(tmp_path):
    placeholder = [(-1.0, -1.0, -1.0, -1.0, -1.0)]  # CalibrationData of a TiS75+ or PTi120
    path = classic_is2(
        tmp_path / "a.is2", TEMPERATURES, LOW_RANGE, 0.9, 22.0, ranges=[(0, 410.0, placeholder)]
    )
    with pytest.raises(UnsupportedCameraError, match="No calibration curve"):
        read_is2(path)
    # Nor has a range that holds nothing but the flat segment the real curves start with.
    with pytest.raises(UnsupportedCameraError, match="No calibration curve"):
        read_is2(wide_is2(tmp_path / "flat.is2", ranges=[(0, 410.0, LOW_RANGE[:1])]))
    pixels = range(WIDTH * HEIGHT)
    with pytest.raises(UnsupportedCameraError, match="No temperature table"):
        read_is2(rex_is2(tmp_path / "b.is2", "TiS75+", pixels))
    with pytest.raises(UnsupportedCameraError, match="No thermal frame"):
        read_is2(rex_is2(tmp_path / "c.is2", "PTi120", ()))
    rex = encode((4, encode(*((11, p) for p in pixels), (13, 0.0))))
    with zipfile.ZipFile(tmp_path / "d.is2", "w") as archive:
        archive.writestr("CameraInfo.gpbenc", camera_info("PTi120"))
        archive.writestr("CalTempDataRex.gpbenc", rex)
    with pytest.raises(UnsupportedCameraError, match=r"No reference temperature \(field 6\.18\)"):
        read_is2(tmp_path / "d.is2")


def test_is2_tells_when_and_how_the_picture_was_taken(tmp_path):
    image = read_is2(wide_is2(tmp_path / "a.is2"))
    np.testing.assert_allclose(image["data"].ravel(), WIDE_TEMPERATURES, atol=0.5)
    # The frame's own header says when it was taken and which frame of the video it is.
    assert (image["CaptureDateTime"], image["SavedDateTime"]) == (TAKEN, SAVED)
    assert image["VideoFrameIndex"] == 134
    assert image["CalibrationDate"] == date(2024, 10, 28) and image["FirmwareVersion"] == "6.3.66"
    assert image["MeasurementRange"] == [-20.0, 400.0] and image["RangeLimits"] == [-30.0, 410.0]
    # The colour scale and the blend level are those of IRImageInfo, which go with the still
    # as it was saved; the distance is the frame's own, from its header row (9 mm).
    assert image["DisplayRange"] == [-24.5, 394.25] and image["Palette"] == 19
    assert image["BlendLevel"] == 210 / 255 and image["Distance"] == 0.009
    assert image["VisibleSize"] == [1280, 960] and image["photo"] == jpeg(1280, 960)
    # A 400x300 part of a 640x480 picture, with its corner at 120, 81: twice that in the photo.
    assert image["ThermalRegion"] == [240, 162, 1040, 762]
    assert image["annotations"] == [
        {"category": "__UserEnteredString__", "type": "user", "text": "panel 3", "checked": True},
        {"category": "__UserEnteredString__", "type": "user", "text": "", "checked": False},
    ]


def test_is2_markers(tmp_path):
    image = read_is2(wide_is2(tmp_path / "a.is2"))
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


def test_is2_capture_time_depends_on_who_wrote_the_still(tmp_path):
    # A still that does not come from a video was never saved by anything but the camera.
    image = read_is2(wide_is2(tmp_path / "b.is2", saved_from_video=False))
    assert (image["CaptureDateTime"], image["SavedDateTime"]) == (TAKEN, None)
    assert image["VideoFrameIndex"] is None
    # Without a header row (a still taken by the camera) IRImageInfo holds the camera's
    # clock and the distance, in millimetres ...
    one_range = dict(header=False, ranges=BOTH_RANGES[:1])
    image = read_is2(wide_is2(tmp_path / "c.is2", saved_from_video=False, **one_range))
    assert image["CaptureDateTime"] == SAVED and image["Distance"] == 0.36428
    # ... but not in a still saved from a video, where it is the computer's.
    image = read_is2(wide_is2(tmp_path / "d.is2", **one_range))
    assert (image["CaptureDateTime"], image["SavedDateTime"]) == (None, SAVED)
    assert image["VideoFrameIndex"] is None


def test_is2_fields_that_are_not_set_read_as_none(tmp_path):
    # Fields that are not set: -1 for dates and versions, -273 for the colour scale, -1 for
    # the distance, no markers, no visible picture.
    unset = encode(
        (3, encode((1, 1), (2, 1), (3, 1), (4, 1))),
        (10, 0.9),
        (14, encode((6, -273.0), (7, -273.0))),
        (19, encode((1, -1.0))),
    )
    with zipfile.ZipFile(wide_is2(tmp_path / "a.is2")) as archive:
        absent = dict.fromkeys(archive.namelist())
    bare = {
        **absent,
        "CalibrationData.gpbenc": calibration(*BOTH_RANGES),
        # A header row that says nothing but the range: IRImageInfo is asked for the distance.
        "Images/Main/IR.data": raw_frame(WIDE_TEMPERATURES, LOW_RANGE, 0.9, 22.0, 511, width=WIDE),
        "Images/Main/IRImageInfo.gpbenc": unset,
        "CameraInfo.gpbenc": camera_info(
            None, (WIDE, 4), (20, encode((1, 1), (2, 1), (3, 1), (4, 1))), (21, b"")
        ),
    }
    image = read_is2(wide_is2(tmp_path / "e.is2", bare, saved_from_video=False))
    for key in ("CalibrationDate", "FirmwareVersion", "DisplayRange", "Distance", "Palette"):
        assert image[key] is None, key
    assert image["BlendLevel"] is None and image["ThermalRegion"] is None
    assert image["VisibleSize"] is None and image["markers"] == [] and image["annotations"] == []
    assert image["CenterTemp"] == image["data"][1, WIDE // 2 - 1]  # the centre, without a marker
    assert image["CaptureDateTime"] is None  # nor does that header row hold a clock


def test_is2_damaged_notes_or_json_cost_only_themselves(tmp_path):
    # Notes and marker settings are XML: damage there, entity declarations or an encoding the
    # parser refuses cost the notes, not the picture.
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
        cold = encode((1, xy(0, 0)), (2, encode((11, xml))))
        members = {
            "Annotations/ImageAnnotations.xml": xml,
            "Markers/Standard/Coldpoint.gpbenc": cold,
        }
        image = read_is2(wide_is2(tmp_path / "g.is2", members))
        assert image["annotations"] == [] and image["markers"][3]["options"] == {}, xml
    # Notes are the items of a category, not also those of a category inside it.
    nested = (
        '<annotations><anncat name="a" type="user"><anncat name="b" type="user">'
        '<it checked="true">x</it></anncat></anncat></annotations>'
    )
    image = read_is2(wide_is2(tmp_path / "g.is2", {"Annotations/ImageAnnotations.xml": nested}))
    assert image["annotations"] == [{"category": "b", "type": "user", "text": "x", "checked": True}]
    # The JSON is optional: one that is no object, or too deep to read, counts as absent, and
    # a title that is null is no title.
    for text in ("5", "[" * 100_000 + "]" * 100_000, '{"IRPROP_THERMAL_IMAGE_TITLE":null}'):
        image = read_is2(wide_is2(tmp_path / "g.is2", {"ImageProperties.json": text}))
        assert image["Title"] is None and image["Comments"] is None, text[:40]


def test_is2_damaged_marker_is_an_error(tmp_path):
    # Unlike its notes, damage in a marker itself is an error like any other.
    for damaged in (encode((1, 7)), encode((1, encode((1, 1.5), (2, 2)))), b"\x12\x02\x08"):
        members = {"Markers/Standard/Centerpoint.gpbenc": damaged}
        if damaged == b"\x12\x02\x08":  # properties cut short: what is there is read
            assert read_is2(wide_is2(tmp_path / "h.is2", members))["markers"][0]["points"] is None
            continue
        with pytest.raises(ValueError, match="protobuf|unexpected type"):
            read_is2(wide_is2(tmp_path / "h.is2", members))


def test_text_properties_from_the_json(tmp_path):
    names = ("IMAGE_COMMENTS", "IMAGER_IR_LENSES", "IMAGER_IR_LENSES_SN")
    text = "{" + ",".join(f'"IRPROP_THERMAL_{name}":"{name}"' for name in names) + "}"
    image = read_is2(wide_is2(tmp_path / "j.is2", {"ImageProperties.json": text}))
    assert (image["Comments"], image["IRLenses"], image["IRLensesSerial"]) == names


def test_clock_is_a_time_of_day_and_a_date(tmp_path):
    good = dict(enumerate((2 * 1000, 2 * 18, 2 * 12, 2 * 2026), 1))
    still = dict(header=False, ranges=BOTH_RANGES[:1], saved_from_video=False)

    def captured(fields):  # in a still taken by the camera, where IRImageInfo holds its clock
        info = encode((3, encode(*fields.items())), (10, 0.9), (11, 22.0))
        members = {"Images/Main/IRImageInfo.gpbenc": info}
        return read_is2(wide_is2(tmp_path / "f.is2", members, **still))["CaptureDateTime"]

    assert captured(good) == datetime(2026, 12, 18, 0, 0, 1)
    assert captured(good | {1: sint(86_399_999)}) == datetime(2026, 12, 18, 23, 59, 59, 999000)
    for wrong in (
        (1, sint(86_400_000)),  # one millisecond past the end of the day
        (1, sint(-1)),  # "not set", next to a date that is
        (3, sint(13)),
        (2, 0),
        (4, 2**63),  # a year no C int holds
    ):
        assert captured(good | dict([wrong])) is None, wrong


def test_centre_marker_outside_the_picture_or_absent(tmp_path):
    for outside in ((WIDE, 2), (0, 4)):
        centre = encode((1, xy(*outside)), (2, encode((2, "c"))))
        members = {"Markers/Standard/Centerpoint.gpbenc": centre}
        image = read_is2(wide_is2(tmp_path / "o.is2", members))
        assert image["CenterTemp"] == image["data"][1, WIDE // 2 - 1], outside
    image = read_is2(wide_is2(tmp_path / "o.is2", {"Markers/Standard/Centerpoint.gpbenc": None}))
    assert image["markers"][0]["role"] == "center_box"  # no other marker stands in for it
    assert image["CenterTemp"] == image["data"][1, WIDE // 2 - 1]


def test_camera_info_with_numbers_that_are_no_date_or_version(tmp_path):
    camera = camera_info(
        None,
        (WIDE, 4),
        (20, encode((1, 2**63), (2, sint(10)), (3, sint(28)))),
        (21, encode((1, sint(6)), (2, sint(3)))),  # the third number is not set
    )
    image = read_is2(wide_is2(tmp_path / "a.is2", {"CameraInfo.gpbenc": camera}))
    assert image["CalibrationDate"] is None and image["FirmwareVersion"] is None
    # A serial number that does not start with the model leaves the model unknown.
    camera = encode((10, sint(WIDE)), (11, sint(4)), (23, "12345"))
    image = read_is2(wide_is2(tmp_path / "a.is2", {"CameraInfo.gpbenc": camera}))
    assert image["CameraModel"] is None and image["CameraSerial"] == "12345"
    # A date that is not a message is damage, not a date that is not set.
    camera = camera_info(None, (WIDE, 4), (20, 7))
    with pytest.raises(ValueError, match="unexpected type"):
        read_is2(wide_is2(tmp_path / "a.is2", {"CameraInfo.gpbenc": camera}))


def test_jpeg_size_is_that_of_the_frame_segment():
    def segment(marker, height, width):
        size = struct.pack(">HH", height, width)
        return bytes([0xFF, marker]) + b"\x00\x11\x08" + size + bytes(10)

    # A Huffman table first (read as a size it would be 2x1), then a progressive frame.
    picture = b"\xff\xd8" + segment(0xC4, 1, 2) + segment(0xC2, 960, 1280)
    assert is2._jpeg_size(picture) == [1280, 960]


def test_damaged_archive_is_a_bad_zip_file(tmp_path):
    good = classic_is2(tmp_path / "a.is2", TEMPERATURES, LOW_RANGE, 0.95, 22.0).read_bytes()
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
    # A deflate stream that cannot be inflated, which zipfile lets through as zlib.error.
    with zipfile.ZipFile(tmp_path / "bad.is2", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("CameraInfo.gpbenc", camera_info() * 20)
    damaged = bytearray((tmp_path / "bad.is2").read_bytes())
    damaged[30 + len("CameraInfo.gpbenc")] = 0x07  # a block type deflate does not have
    (tmp_path / "bad.is2").write_bytes(damaged)
    with pytest.raises(zipfile.BadZipFile):
        read_is2(tmp_path / "bad.is2")
    assert main([str(tmp_path / "bad.is2")]) == 1


def test_measurement_parameters_missing_or_below_one(tmp_path):
    member = "Images/Main/IRImageInfo.gpbenc"
    image = read_is2(wide_is2(tmp_path / "a.is2", {member: encode((10, 0.9))}))
    assert (image["BackgroundTemp"], image["Transmission"]) == (20.0, 1.0)
    # A transmission below 1 is applied with the emissivity: 1.0 * 0.9 is the 0.9 of the counts.
    info = encode((10, 1.0), (11, 22.0), (12, 0.9))
    image = read_is2(wide_is2(tmp_path / "b.is2", {member: info}))
    assert (image["Emissivity"], image["Transmission"]) == (1.0, 0.9)
    np.testing.assert_allclose(image["data"].ravel(), WIDE_TEMPERATURES, atol=0.5)
    bare = is3_video(tmp_path / "c.is3", [], [], encode((4, camera_info())))
    video = read_is3(bare, extract=False)
    assert [video[k] for k in ("Emissivity", "BackgroundTemp", "Transmission")] == [0.95, 20.0, 1.0]


def test_emissivity_that_no_surface_has(tmp_path):
    # Above 1 (150 is a percentage) it counts as 1; 0 divides nothing by zero.
    member = "Images/Main/IRImageInfo.gpbenc"
    black, more, none = (
        read_is2(wide_is2(tmp_path / "a.is2", {member: encode((10, e), (11, 22.0))}))["data"]
        for e in (1.0, 150.0, 0.0)
    )
    assert np.array_equal(more, black) and np.isfinite(none).all()
