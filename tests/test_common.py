"""What images and videos have in common, on messages of its own."""

import pytest

from builders import POLYGON_ID, VIDEO_MARKERS, encode, sint, xy
from fluke_thermal_reader import UnsupportedCameraError
from fluke_thermal_reader._common import (
    display_settings,
    frame_header,
    markers,
    payload_shape,
    thermal_region,
)
from fluke_thermal_reader._protobuf import parse


def test_image_size_is_worked_out_when_camera_info_has_none():
    # The detectors seen, with and without a header row; then a payload that is not 4:3.
    for width, height, header_rows in ((320, 240, 1), (640, 480, 1), (384, 288, 0), (120, 90, 0)):
        assert payload_shape((0, 0), width * (height + header_rows), header_rows) == (height, width)
    with pytest.raises(UnsupportedCameraError, match="image size"):
        payload_shape((0, 0), 320 * 241 + 2, 1)


def test_thermal_region_needs_a_size_and_a_corner_in_the_picture():
    full = {1: 640, 2: 480, 15: 120, 16: 81, 17: 400, 18: 300}

    def region(changes=(), picture=(1280, 960)):
        fields = {**full, **dict(changes)}.items()
        return thermal_region(encode(*((n, sint(v)) for n, v in fields)), list(picture))

    assert region() == [240, 162, 1040, 762]
    assert region(picture=(1000, 750))[1] == 127  # 81 * 1.5625 = 126.5625: rounded, not cut
    for change in ({17: 0}, {18: 0}, {15: -1}, {16: -1}):
        assert region(change) is None, change


def test_markers_a_user_drew_in_a_video():
    polygon = encode(
        (1, xy(1, 1)),
        (1, xy(5, 1)),
        (1, xy(3, 3)),
        (2, encode((1, POLYGON_ID), (2, "A0"), (3, 1))),
    )
    point = encode((1, xy(4, 0)), (2, encode((2, "P0"))))
    more = encode(
        (5, encode((5, polygon))),  # as one real video has it: slot 5, shape 5
        (5, encode((1, point))),
        (6, encode((7, b"\x08\x01"), (1, point), (1, point))),  # a shape never seen: left out
    )
    decoded = markers(VIDEO_MARKERS + more)
    assert [(marker["role"], marker["shape"]) for marker in decoded[4:]] == [
        ("user", "polygon"),
        ("user", "point"),
        ("user", "point"),
        ("user", "point"),
    ]
    assert decoded[4]["points"] == [[1, 1], [5, 1], [3, 3]] and decoded[4]["id"] == POLYGON_ID


def test_colour_scale_not_set_around_a_change_of_range():
    for low in (-273.15, -104.2, -103.6):  # the three values real frames hold
        info = parse(encode((14, encode((6, low), (7, 20.0)))))
        assert display_settings(info)["DisplayRange"] is None, low
    info = parse(encode((14, encode((6, -40.0), (7, 20.0)))))
    assert display_settings(info)["DisplayRange"] == [-40.0, 20.0]


def test_frame_header_holds_the_counter_and_the_range_flags():
    # A header is field 1 holding the numbers 1 and 2: one of the two, or a number, is not.
    for row in (encode((1, encode((1, 0)))), encode((1, encode((2, 511)))), b"\x08\x07"):
        assert frame_header(row) == {}
    assert frame_header(encode((1, encode((1, 0), (2, 511))))) == {1: [0], 2: [511]}
