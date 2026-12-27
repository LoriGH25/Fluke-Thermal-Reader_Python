"""The protobuf wire-format reader."""

import struct

from builders import encode
from fluke_thermal_reader._protobuf import parse, signed, varint_fields, zigzag


def test_protobuf_reader_round_trip():
    raw = encode((1, 128), (2, 1.5), (3, "abc"), (1, -2), (4, encode((1, 7))))
    message = parse(raw + b"\x00" * 8)  # zero padding is ignored
    assert message[1][0] == 128 and signed(message[1][1]) == -2
    assert message[2] == [1.5] and message[3] == [b"abc"]
    assert parse(message[4][0]) == {1: [7]}
    assert parse(b"\x08" + b"\xff" * 9 + b"\x01") == {1: [2**64 - 1]}  # the longest varint
    assert parse(b"\x08" + b"\xff" * 10 + b"\x01") == {}  # a longer one is not protobuf
    # A fixed64 is read as a double, and the field after it is found: 8 bytes were taken.
    assert parse(b"\x09" + struct.pack("<d", 2.5) + b"\x10\x07") == {1: [2.5], 2: [7]}
    assert parse(b"\x08\x01\x0b\x08\x02") == {1: [1]}  # reading ends at a wire type not handled
    # Sizes, coordinates and dates are stored as sint: 640 is the varint 1280, "not set" is 1.
    assert [zigzag(value) for value in (0, 1, 2, 3, 4, 1280)] == [0, -1, 1, -2, 2, 640]


def test_varint_fields_matches_scalar_decoder():
    values = [0, 1, -1, 127, 128, -300, 2**40, -(2**62)]
    raw = encode((3, len(values)), *((11, v) for v in values), (16, 5), (13, 1.5), (11, 9))
    decoded = varint_fields(raw)
    assert decoded[11].tolist() == values  # stops at the float: the trailing 9 is ignored
    assert decoded[3].tolist() == [len(values)] and decoded[16].tolist() == [5]
    assert varint_fields(b"") == {}
