"""Minimal schema-less protobuf wire-format reader.

Fluke ``*.gpbenc`` files are plain protobuf messages. No schema is public, so messages are
decoded into ``{field_number: [values, ...]}`` and callers pick fields by number.
"""

import struct
from collections.abc import Iterator
from typing import Any

import numpy as np

Message = dict[int, list[Any]]


def _varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if byte < 0x80:
            return result, pos
        shift += 7
        if shift > 63:  # more than the 10 bytes of a 64-bit varint: not protobuf
            raise IndexError


def fields(buf: bytes) -> Iterator[tuple[int, Any]]:
    """Yield ``(field_number, value)`` for each top-level field of a message.

    Varints come back as unsigned ``int`` (see :func:`signed`), fixed32/fixed64 as ``float``
    (Fluke only stores floats and doubles in them) and length-delimited fields as ``bytes``.
    Decoding stops silently at the first byte that is not valid protobuf, so a message
    followed by zero padding can be passed as is.
    """
    pos, end = 0, len(buf)
    try:
        while pos < end:
            tag, pos = _varint(buf, pos)
            number, wire_type = tag >> 3, tag & 7
            value: Any
            if number == 0:
                return
            if wire_type == 0:
                value, pos = _varint(buf, pos)
            elif wire_type == 1:
                value, pos = struct.unpack_from("<d", buf, pos)[0], pos + 8
            elif wire_type == 5:
                value, pos = struct.unpack_from("<f", buf, pos)[0], pos + 4
            elif wire_type == 2:
                size, pos = _varint(buf, pos)
                if pos + size > end:
                    return
                value, pos = bytes(buf[pos : pos + size]), pos + size
            else:
                return
            yield number, value
    except (IndexError, struct.error):  # truncated field
        return


def parse(buf: bytes) -> Message:
    """Decode a message into ``{field_number: [values in order of appearance]}``."""
    if not isinstance(buf, bytes):
        raise ValueError("Not a protobuf message where one was expected: damaged file?")
    message: Message = {}
    for number, value in fields(buf):
        message.setdefault(number, []).append(value)
    return message


def first(message: Message, number: int, default: Any = None, kind: Any = (int, float)) -> Any:
    """First value of a field, or ``default`` when the field is absent. The value has to be
    of the expected ``kind`` (a number, unless ``bytes`` is asked for): a damaged file can
    hold any wire type under any number, and that is an error, not an absent field."""
    values = message.get(number)
    if not values:
        return default
    if not isinstance(values[0], kind):
        raise ValueError(f"Protobuf field {number} has an unexpected type: damaged file?")
    return values[0]


def child(message: Message, number: int) -> Message:
    """The sub-message in a field, decoded; an empty message when the field is absent."""
    return parse(first(message, number, b"", bytes))


def signed(value: int) -> int:
    """Reinterpret an unsigned varint as a two's-complement ``int64``."""
    return value - (1 << 64) if value >= 1 << 63 else value


def zigzag(value: int) -> int:
    """Decode a protobuf ``sint`` varint (0, 1, 2, 3, 4 stand for 0, -1, 1, -2, 2). Fluke
    stores sizes, coordinates, dates and counters this way: a size of 640 is the varint
    1280, and a field that is not set holds 1, which is -1."""
    return (value >> 1) ^ -(value & 1)


def varint_fields(buf: bytes) -> dict[int, np.ndarray]:
    """Vectorised decode of the leading run of varint fields of a message.

    Returns ``{field_number: int64 array of that field's values}``. This is for the large
    unpacked ``repeated`` fields that hold thermal frames (one tag plus up to ten value bytes
    per pixel), where a Python loop is ~50x slower. Fields after the first non-varint field
    are ignored.
    """
    data = np.frombuffer(buf, dtype=np.uint8)
    ends = np.flatnonzero(data < 0x80)  # last byte of every varint
    starts = np.concatenate(([0], ends[:-1] + 1))
    lengths = ends - starts + 1
    too_long = np.flatnonzero(lengths > 10)  # not a varint: stop there
    count = (int(too_long[0]) if too_long.size else ends.size) // 2 * 2  # whole (tag, value) pairs
    if count == 0:
        return {}
    starts, lengths = starts[:count], lengths[:count]
    size = int(starts[-1] + lengths[-1])
    shifts = (np.arange(size) - np.repeat(starts, lengths)) * 7
    septets = (data[:size] & 0x7F).astype(np.uint64) << shifts.astype(np.uint64)
    tokens = np.add.reduceat(septets, starts)
    tags, values = tokens[0::2], tokens[1::2].view(np.int64)
    other = np.flatnonzero(((tags & 7) != 0) | (tags < 8))  # first non-varint or invalid tag
    if other.size:
        tags, values = tags[: other[0]], values[: other[0]]
    numbers = tags >> 3
    return {int(number): values[numbers == number] for number in np.unique(numbers)}
