"""The ``V_FLUKE/HUFF`` codec, on frames that the tests encode."""

import struct

import numpy as np
import pytest

from builders import HUFF_REPEAT, HUFF_TABLE, WIDE, huff_frame, unchanged
from fluke_thermal_reader import UnsupportedCameraError, _huff
from fluke_thermal_reader._huff import decode_frame

# As in real frames: codes of 1 to 16 bits, one of them sixteen 1 bits (-1 as an int16). Here
# 2 is coded with it, 0, -1 and -2 with 2 to 4 bits, and the escape is the 1-bit code.
HUFF_LONG = [(-1, 16, 2), *(((1 << n) - 1, n + 1, 1 - n) for n in range(15, -1, -1))]


def _set_walkers(monkeypatch):
    """Give the decoder the numbers that the frames of the tests below are made for, so that
    they still test what they say when it is tuned."""
    for name, number in [("_WALK", 160), ("_RUN_UP", 40), ("_FEWEST", 128), ("_HOPS", 400)]:
        monkeypatch.setattr(_huff, name, number)


def _followed_by_loop(monkeypatch):
    """A list that fills, for each frame read by walkers, with how often the chain of symbols
    was not on the walkers' hops and how many symbols the Python loop read for it then."""
    frames = []
    followed = _huff._followed

    def spy(*given):
        starts, runs, position = followed(*given)
        frames.append((len(runs), len(starts)))
        return starts, runs, position

    monkeypatch.setattr(_huff, "_followed", spy)
    return frames


def test_huff_frames_round_trip():
    rng = np.random.default_rng(0)
    # Steps of 0 and ±1 use the table, ±2 and the jumps are escaped; sums wrap at 16 bits.
    key = np.cumsum(rng.integers(-2, 3, 600)) % 65536
    key[:5] = 0, 65535, 0, 40000, 39999
    delta = (key + rng.integers(-2, 3, key.size)) % 65536
    decoded_key = decode_frame(huff_frame(key), None, key.size)
    assert decoded_key.dtype == np.uint16 and np.array_equal(decoded_key, key)
    assert np.array_equal(decode_frame(huff_frame(delta, key), decoded_key, key.size), delta)
    assert np.array_equal(
        decode_frame(huff_frame(delta, delta, HUFF_REPEAT), delta, key.size), delta
    )
    assert np.array_equal(decode_frame(huff_frame(key, table=HUFF_LONG), None, key.size), key)
    for damaged, error in [
        (huff_frame(key)[:-2], "truncated"),  # the stream ends early
        (huff_frame(key)[:100], "truncated"),  # or much earlier: the walk runs off its end
        (huff_frame(key) + b"\x00\x00", "truncated"),  # or goes on after the last sample
        (huff_frame(key)[:9], "Truncated"),  # cut inside the table
        (huff_frame(key, table=HUFF_TABLE[1:]), "prefix code"),  # a window matches no entry
        (huff_frame(key, table=[(0, 1, 0), (1, 1, 1), (1, 2, -1)]), "prefix code"),  # or two
        # Or the lengths are those of a prefix code, and still two codes start alike.
        (huff_frame(key, table=[(0, 1, 0), (0b00, 2, 1), (0b01, 2, -1)]), "prefix code"),
        (huff_frame(key, table=[(0, 0, 0), *HUFF_TABLE]), "code length"),
        (huff_frame(key, table=[(0, 17, 0), *HUFF_TABLE]), "code length"),
    ]:
        with pytest.raises(ValueError, match=error):
            decode_frame(damaged, None, key.size)
    # Two kinds of frame are not coded: the samples as they are, and "nothing changed".
    for marker in (b"\x02\x00", b"\x02\x01"):
        stored = marker + b"\x07\x00" + key.astype("<u2").tobytes()
        assert np.array_equal(decode_frame(stored, None, key.size), key)
        for wrong_length in (stored[:-2], stored + b"\x00\x00"):
            with pytest.raises(ValueError, match="Truncated"):
                decode_frame(wrong_length, None, key.size)
    assert np.array_equal(decode_frame(unchanged(key.size), delta, key.size), delta)
    # The first samples alone (the header row of a frame) come out the same, whatever the
    # kind of frame, from the start of the stream.
    for limit in (1, 7, key.size):
        part = decode_frame(huff_frame(key), None, key.size, limit)
        assert part.dtype == np.uint16 and np.array_equal(part, key[:limit])
        following = decode_frame(huff_frame(delta, key), part, key.size, limit)
        assert np.array_equal(following, delta[:limit])
        long_codes = decode_frame(huff_frame(key, table=HUFF_LONG), None, key.size, limit)
        assert np.array_equal(long_codes, key[:limit])
        assert np.array_equal(decode_frame(stored, None, key.size, limit), key[:limit])
        assert decode_frame(unchanged(key.size), part, key.size, limit) is part
    with pytest.raises(ValueError, match="truncated"):  # the stream ends before the 600th
        decode_frame(huff_frame(key)[:60], None, key.size, key.size)
    ones = huff_frame(np.zeros(16, np.uint16), table=HUFF_REPEAT)  # 16 one-bit symbols
    assert decode_frame(ones, None, 40, 16).tolist() == [0] * 16
    with pytest.raises(ValueError, match="truncated"):  # the 17th would be read from nothing
        decode_frame(ones, None, 40, 17)
    with pytest.raises(ValueError, match="Truncated"):  # a stored frame is checked whole
        decode_frame(stored[:-2], None, key.size, 7)
    still = np.zeros(320 * 241, np.uint16)  # a real frame: a multiple of 16 samples, 9650 bytes
    assert decode_frame(_huff._UNCHANGED + bytes(9640), still, still.size) is still
    for unknown in (
        b"\x01\x02" + huff_frame(key)[2:],
        b"\x03\x01" + bytes(100),
        b"\x02\x02" + stored[2:],  # only 02 00 and 02 01 were seen
        b"\x00\x00" + huff_frame(delta, key)[2:],  # 00 00 is known in one form only
        unchanged(key.size) + b"\x00\x00",
        unchanged(key.size)[:-1] + b"\x01",  # a bit set where all were 0
    ):
        with pytest.raises(UnsupportedCameraError, match="frame type"):
            decode_frame(unknown, key, key.size)
    with pytest.raises(UnsupportedCameraError, match="frame type"):  # nothing to repeat
        decode_frame(unchanged(key.size), None, key.size)
    assert decode_frame(ones, None, 1).tolist() == [0]  # 15 bits of padding are fine
    for payload, count in [(ones, 17), (ones + b"\x00\x00", 16)]:  # 1 bit short, 16 spare
        with pytest.raises(ValueError, match="truncated"):
            decode_frame(payload, None, count)
    # A size no picture has is refused without building anything of that size.
    with pytest.raises(UnsupportedCameraError, match="frame type"):
        decode_frame(unchanged(16), still, 1 << 62)
    with pytest.raises(ValueError, match="Truncated"):  # more samples than the frame has
        decode_frame(stored, None, key.size, key.size + 1)
    # Every symbol escaped with a 16-bit escape code: 32 bits each, the most there can be,
    # which is what bounds the bytes read for the first samples.
    table = [*(((1 << n) - 1, n + 1, 1 - n) for n in range(15)), (0x7FFF, 16, 99), (-1, 16, 0)]
    samples = (np.arange(1, 41) * 1000).astype(np.uint16)
    longest = huff_frame(samples, table=table)
    assert len(longest) == 4 + 6 * len(table) + 4 * samples.size
    for limit in (None, 1, 7, samples.size):
        assert np.array_equal(decode_frame(longest, None, 40, limit), samples[:limit])


def test_huff_which_refusal_a_damaged_head_gets():
    key = np.arange(600) % 7
    frame, table_end = huff_frame(key), 4 + 6 * len(HUFF_TABLE)
    # What is wrong is named, not only refused: no head, no table, a table cut before its last
    # byte, a table and no stream.
    for damaged, words in [
        (b"", "Truncated V_FLUKE/HUFF frame"),
        (b"\x01", "Truncated V_FLUKE/HUFF frame"),
        (b"\x01\x01\x00\x00" + bytes(100), "Truncated V_FLUKE/HUFF frame"),
        (frame[: table_end - 1], "Truncated V_FLUKE/HUFF frame"),
        (frame[:table_end], "Corrupt or truncated V_FLUKE/HUFF frame"),
    ]:
        for limit in (None, 7):
            with pytest.raises(ValueError, match=f"^{words}$"):
                decode_frame(damaged, None, key.size, limit)
    # The kind of frame comes before the number of entries, which in an unknown kind may be
    # anything, more than the frame holds too.
    with pytest.raises(UnsupportedCameraError, match="frame type '0102'"):
        decode_frame(b"\x01\x02\xff\xff" + bytes(100), None, key.size)
    # 00 00 is known with one table only: here the code stands for 1.
    other = unchanged(key.size)
    with pytest.raises(UnsupportedCameraError, match="frame type '0000'"):
        decode_frame(other[:8] + b"\x01\x00" + other[10:], key.astype(np.uint16), key.size)


def test_huff_stream_that_ends_in_or_before_an_escape():
    # The bits past the end read as 0, so a stream can seem to go on. It is refused as
    # truncated all the same, however far past the end the symbol of an escape would be.
    # The escape is a 1 and fifteen 0s, and the stream seven 0s and its first bit:
    # the symbol would start 15 bits past the end, the furthest it can.
    table = [(0, 1, 0), *((1 - (1 << (n - 1)), n, n) for n in range(2, 17)), (1, 16, 0)]
    head = b"\x01\x01" + struct.pack(f"<h{3 * len(table)}h", len(table), *sum(table, ()))
    with pytest.raises(ValueError, match="^Corrupt or truncated"):
        decode_frame(head + b"\x80", None, 8, 8)
    # The escape is sixteen 0s, and the stream sixteen 1s, each a symbol. A 17th is wanted: it
    # would start at the end, as an escape.
    table = [*((-(1 << n), n + 1, n) for n in range(16)), (0, 16, 0)]
    head = b"\x01\x01" + struct.pack(f"<h{3 * len(table)}h", len(table), *sum(table, ()))
    assert decode_frame(head + b"\xff\xff", None, 40, 16).tolist() == [0] * 16
    with pytest.raises(ValueError, match="^Corrupt or truncated"):
        decode_frame(head + b"\xff\xff", None, 40, 17)


def test_huff_bits_above_a_code_mean_nothing():
    # A code is the low bits of its int16, as many as its length says; the others may be set.
    key = np.cumsum(np.random.default_rng(5).choice([0, -1, -2, -5, 2, 1000], 24_000)) % 65536
    noisy = [(code | -(1 << length), length, value) for code, length, value in HUFF_TABLE]
    assert np.array_equal(decode_frame(huff_frame(key[:600], table=noisy), None, 600), key[:600])
    # HUFF_LONG with the other bit everywhere: the escape is the code 1, of 1 bit (17 with its
    # symbol, the fewest an escape can take), and the codes have bits set above their length.
    other = [(~code, length, value) for code, length, value in HUFF_LONG]
    assert np.array_equal(decode_frame(huff_frame(key, table=other), None, key.size), key)


def test_huff_whole_frames_decode_alike_whichever_way(monkeypatch):
    """A whole frame has two ways round the loop that goes from one symbol to the next: many
    walkers read a long one at once, and one that repeats the frame before it is read from
    its few other symbols. Both must give the samples the loop gives and refuse what it
    refuses; which way a frame went, and how long it took, is not looked at."""
    rng = np.random.default_rng(1)
    # Long enough for walkers, with symbols of 2 to 17 bits. The first quarter of the second
    # frame hardly changes: its stretches hold many more symbols than the others, and the
    # walkers stop hopping before those of that quarter are through them.
    count = _huff._FEWEST * _huff._WALK + 3_520  # 24,000
    key = np.cumsum(rng.choice([0, -1, -2, -5, 2, 1000], count)) % 65536
    steps = rng.choice([0, -1, -3, 2, -700], count)
    steps[: count // 4] = rng.choice([0, 0, 0, 0, 0, 0, 0, 0, 0, -1], count // 4)
    delta = (key + steps) % 65536
    frames = [huff_frame(key, table=HUFF_LONG), huff_frame(delta, key, HUFF_LONG)]
    # A stream that keeps a walker out of step: 2-bit codes that read as 2-bit codes one bit
    # off as well, and now and then a 3-bit one, after which the symbols start on the other
    # bits: a walker that sets off on the old ones is out of step, the others in.
    table = [(0b00, 2, 0), (0b10, 2, 1), (0b01, 2, 5), (0b011, 3, -1), (0b111, 3, 7)]
    steps = rng.choice([0, 1], count)
    steps[100::240] = -1
    off_step = np.cumsum(steps)
    frames.append(huff_frame(off_step, table=table))
    # Four 2-bit codes and no other symbol: every stretch is 160 symbols to the bit, and
    # every walker lands on the very end of its own.
    table = [(0b00, 2, 0), (0b01, 2, 1), (0b10, 2, 5), (0b11, 2, -1)]
    even = np.cumsum(rng.choice([0, 1], count))
    frames.append(huff_frame(even, table=table))
    assert len(frames[3]) == 4 + 6 * 4 + 2 * count // 8
    # A table of 256 codes, as real ones have and more (up to 4088).
    wide = np.cumsum(rng.integers(-128, 127, count)) % 65536
    frames.append(huff_frame(wide, table=[(n, 8, n - 128) for n in range(256)]))
    for walk in (_huff._WALK, count):  # with the walkers, then too few symbols for them
        monkeypatch.setattr(_huff, "_WALK", walk)
        decoded = decode_frame(frames[0], None, count)
        assert decoded.dtype == np.uint16 and np.array_equal(decoded, key)
        assert np.array_equal(decode_frame(frames[1], decoded, count), delta)
        assert np.array_equal(decode_frame(frames[2], None, count), off_step)
        assert np.array_equal(decode_frame(frames[3], None, count), even)
        assert np.array_equal(decode_frame(frames[4], None, count), wide)
        table_only = frames[0][: 4 + 6 * len(HUFF_LONG)]
        for damaged, samples in [(frames[0][:-2], count), (frames[0] + bytes(2), count)] + [
            (frames[0], count + 1),  # one more than there are: read from the padding
            (table_only + bytes(2), count),  # hardly any stream: no stretch to cut it into
            # A bit a sample, all of them the 1-bit code, which here is the escape: each
            # needs 16 bits more.
            (table_only + bytes(count // 8), count),
        ]:
            with pytest.raises(ValueError, match="truncated"):
                decode_frame(damaged, None, samples)

    # A frame that repeats the one before it but for a few samples: the first two, one in the
    # middle that is escaped, the last. Then a keyframe whose 1-bit code is the other bit, is
    # not the first entry and stands for a step of -3, with two escapes (the first symbol is
    # one) and two steps of 0 (the last symbol is one).
    still = key[:600].copy()
    still[[0, 1, 300, 599]] += np.array([1, -1, 500, -1])
    repeated = huff_frame(still % 65536, key[:600])
    table = [(0b10, 2, 0), (0b1, 1, -3), (0b00, 2, 9)]
    falling = np.full(600, -3)
    falling[[0, 7, 8, 599]] = 60_000, 0, 1000, 0
    slope = huff_frame(np.cumsum(falling), table=table)
    for payload, previous, expected in [
        (repeated, key[:600].astype(np.uint16), still % 65536),
        (slope, None, np.cumsum(falling)),
    ]:
        assert 8 * (len(payload) - 4 - 6 * payload[2]) < 1.25 * 600  # hardly a bit a symbol
        assert np.array_equal(decode_frame(payload, previous, 600), expected)
        # Too short, too long, more samples than there are symbols, a size no picture has
        # (it does not fit a float), and more bits than that many symbols can take, which
        # is refused before the stream is looked at.
        for damaged, samples in [(payload[:-2], 600), (payload + bytes(2), 600), (payload, 617)] + [
            (payload, 1 << 1100),
            (payload + bytes(4000), 600),
        ]:
            with pytest.raises(ValueError, match="truncated"):
                decode_frame(damaged, previous, samples)
    # The fewest and the most bits a frame can have: every symbol the 1-bit code and no
    # padding, every symbol escaped under a 16-bit code and a byte left over.
    same = huff_frame(key[:608], key[:608])
    assert 8 * (len(same) - 4 - 6 * same[2]) == 608
    assert np.array_equal(decode_frame(same, key[:608].astype(np.uint16), 608), key[:608])
    table = [*(((1 << n) - 1, n + 1, n) for n in range(15)), (0x7FFF, 16, 15), (-1, 16, 0)]
    climb = np.cumsum(np.full(40, 1000))
    longest = huff_frame(climb, table=table) + bytes(1)
    assert 8 * (len(longest) - 4 - 6 * longest[2]) == 32 * 40 + 8
    assert np.array_equal(decode_frame(longest, None, 40), climb)


def test_huff_walkers_only_save_time(monkeypatch):
    """The symbols of a long frame are those on the chain, the path from bit 0. Walkers find
    most of it; where none is on it a Python loop reads it, and the samples are the same.
    These frames put the walkers on the chain, off it, or stop them early. How much the loop
    read is looked at where that is what the frame is for."""
    loop = _followed_by_loop(monkeypatch)
    _set_walkers(monkeypatch)
    rng = np.random.default_rng(2)
    count = 24_000

    # Codes of 4 bits and an escape of 20: a symbol starts on a multiple of 4 bits. A stretch
    # of 160 average symbols is 642 bits here, and of walkers that set off every 642 bits
    # every other one would stand between symbols for good. Stretches are cut on multiples
    # of 4 bits, and the walkers find every symbol.
    table = [(n, 4, n - 8) for n in range(16)]
    steps = rng.integers(-8, 7, count)
    steps[rng.choice(count, 24, replace=False)] = 1000
    nibbles = 30_000 + np.cumsum(steps)
    frame = huff_frame(nibbles, table=table)
    assert (_huff._WALK * 8 * (len(frame) - 4 - 6 * len(table)) // count) % 4
    assert np.array_equal(decode_frame(frame, None, count), nibbles)
    assert loop[-1] == (0, 0)

    # Codes of 9 bits: two do not fit in the 16 bits a walker looks at, so it hops a symbol
    # at a time and makes 40 hops before it is in its stretch, more than the 32 among which
    # the bit where the chain comes in is first looked for. The walkers find every symbol.
    table = [(n, 9, n - 256) for n in range(512)]
    steps = rng.integers(-40, 41, count)
    steps[:200] = 254  # (up to where the sum will not wrap: that would be an escape, 25 bits)
    wide = np.cumsum(steps)
    assert np.array_equal(decode_frame(huff_frame(wide, table=table), None, count), wide)
    assert loop[-1] == (0, 0)

    # Seven codes of 3 bits and the escape, 19 bits. The steps used have one 1 bit at most, so
    # they read as codes of 3 bits from any bit: a walker that sets off between two symbols
    # stays there. Walkers set off on multiples of 3 bits, and each escape moves the symbols
    # on by one bit: after 27 escapes the walkers are on the chain, after the next off it,
    # after two more on it again. Hops are two symbols, and a stretch is 161 symbols, so the
    # chain also comes to a walker between the two symbols of its hop. (In the first frame the
    # escape that puts the walkers on it again is the last symbol of a stretch: it ends on a
    # bit where the walker of that stretch stood too, but after the hops of its stretch.)
    table = [*((n, 3, n) for n in range(7)), (7, 3, 0)]
    for off, still_off, on, least, most in [
        # Off the chain for most of the frame: the loop reads that.
        (27, 11_000, 22_060, 3 * count // 4, count),
        # Off it for an eighth of the frame: the walkers are found again after it.
        (2_000, 3_500, 5_000, 0, count // 8),
    ]:
        steps = rng.choice([0, 1, 2, 4], count)
        steps[[off - 1, still_off - 1, on - 1]] = 0  # (no three 1 bits but in an escape)
        steps[[*range(27), off, still_off, on]] = 8
        drifting = np.cumsum(steps)
        assert np.array_equal(
            decode_frame(huff_frame(drifting, table=table), None, count), drifting
        )
        assert least < loop[-1][1] < most

    # Walkers that are given too few hops to get through their stretches, or to them at all:
    # the loop reads what they did not, from wherever they stopped.
    key = np.cumsum(rng.choice([0, -1, -2, -5, 2, 1000], count)) % 65536
    frame = huff_frame(key, table=HUFF_LONG)
    for hops in (_huff._HOPS, 100, 60, 30, 1):
        with monkeypatch.context() as patch:
            patch.setattr(_huff, "_HOPS", hops)
            assert np.array_equal(decode_frame(frame, None, count), key)
    assert loop[-5][1] < count // 50 < count // 8 < loop[-1][1]  # with all their hops, with one

    # Four codes of 2 bits, one of them the escape (18 bits), which is every 160th symbol: a
    # stretch is 160 symbols to the bit, and every walker does what the one before it did.
    # Stopped after 80 hops, each stands one symbol short of the bit the next one set off
    # from. After 81 it stands one symbol past that bit, between the two symbols of the next
    # one's first hop.
    table = [(0b00, 2, 0), (0b10, 2, 1), (0b01, 2, 5), (0b11, 2, -1)]
    steps = rng.choice([0, 1], count)
    steps[::160] = 3
    regular = np.cumsum(steps)
    frame = huff_frame(regular, table=table)
    for hops in range(76, 86):
        with monkeypatch.context() as patch:
            patch.setattr(_huff, "_HOPS", hops)
            assert np.array_equal(decode_frame(frame, None, count), regular)
        if hops >= 80:  # (148 of the 150 walkers: the first sets off at bit 0 and gets further)
            assert loop[-1] == ((148, 148) if hops == 80 else (0, 0))

    # Codes of 2 bits and escapes of 32, in a frame of such a length that the last stretch is
    # 1 bit: 22,550 symbols, 54 of them escaped, are 46,720 bits; a stretch is 331 bits and
    # its walker sets off 82 bits before it; hops are made up to bit 46,672, 48 from the end.
    # The chain hops from bit 46,670 to 46,674, over the last stretch, and the walker of that
    # stretch from 46,668 to 46,672 to 46,676: the chain could join it between two symbols,
    # but past all the hops it made for its stretch. So the loop takes over there.
    table = [*(((1 << n) - 1, n + 1, n) for n in range(15)), (0x7FFF, 16, 15), (-1, 16, 0)]
    steps = np.ones(22_550, np.int64)
    steps[:54] = 300
    frame = huff_frame(np.cumsum(steps), table=table)
    assert len(frame) == 4 + 6 * len(table) + 46_720 // 8
    assert np.array_equal(decode_frame(frame, None, steps.size), np.cumsum(steps))
    assert loop[-1] == (1, 0)

    # The same codes, and a frame that ends with an escape and 2 or 15 bits of padding (the
    # most there can be), asked for one sample fewer than it holds. The loop then has 34 or 47
    # bits left over and refuses the frame, so no walker may hop over that escape: it would
    # have used the stream up. (In frames of several lengths: the walkers stop sooner or later
    # before the end.)
    for fewer in (0, 40, 80, 120):
        for more, padding in ((0, 2), (1, 15)):  # one code more, and one of them of 3 bits
            size = count - fewer + more
            steps = np.ones(size, np.int64)
            steps[[0, -1]] = 1 + more, -1000
            frame = huff_frame(np.cumsum(steps), table=table)
            stream = 2 * (size - 1) + more + 32 + padding
            assert len(frame) == 4 + 6 * len(table) + stream // 8 and stream % 16 == 0
            assert np.array_equal(decode_frame(frame, None, size), np.cumsum(steps))
            with pytest.raises(ValueError, match="truncated"):
                decode_frame(frame, None, size - 1)


def test_huff_walkers_slow_late_or_one_bit_away(monkeypatch):
    _set_walkers(monkeypatch)
    count = 24_000

    # A code of 16 bits, "11", thirteen 0s and "1", again and again: read from the bit before
    # it, it is "111" and thirteen codes of 1 bit, which takes seven hops where the code takes
    # one. A stretch is 160 of these codes to the bit (the escape, 32 bits, makes up for the
    # code of 1 bit), so the walkers are all in step up to that code, near the end, and all out
    # of step after it. When the first ones are done the others are still in their run-ups:
    # they never come to where the chain enters, and the loop reads the rest. (The code differs
    # from that of the escape in the last of its 16 bits only: the loop looks at them all.)
    table = [(0, 1, 0), (1, 2, 1), (7, 3, 2), *((3 - (1 << (n - 1)), n, n) for n in range(4, 17))]
    table.append((3, 16, 0))
    steps = np.full(count, 16)
    steps[[0, 22_000]] = 5000, 0
    slow = np.cumsum(steps) % 65536
    assert np.array_equal(decode_frame(huff_frame(slow, table=table), None, count), slow)

    # Escapes of 32 bits, then 21,400 codes of 1 bit in the last fifth of the stream: a walker
    # there has 350 hops to make in its stretch (more than fit in 8 bits, and more with its
    # run-up than the 400 there are), and there are too many of them to be left to the loop.
    table = [*(((1 << n) - 1, n + 1, n) for n in range(15)), (0x7FFF, 16, 15), (-1, 16, 0)]
    steps = np.zeros(count, np.int64)
    steps[:2_600] = 300
    dense = np.cumsum(steps) % 65536
    assert np.array_equal(decode_frame(huff_frame(dense, table=table), None, count), dense)

    # Codes of 1 bit and an escape every 40th symbol: every walker does what the one before it
    # did. After 62 hops each stands one bit short of where the next one set off, and that is
    # not on it. (A step of 1 is the escape here.)
    steps = np.zeros(count, np.int64)
    steps[::40] = 1
    regular = np.cumsum(steps)
    frame = huff_frame(regular, table=[(1, 1, 0), (0, 1, 9)])
    # After 31 hops there are 32 rows of stands, as many as are looked at first.
    for hops in (62, 31):
        with monkeypatch.context() as patch:
            patch.setattr(_huff, "_HOPS", hops)
            assert np.array_equal(decode_frame(frame, None, count), regular)


def test_huff_long_frame_that_nearly_repeats():
    """A frame that mostly repeats the one before it is read from its other symbols. Here one
    sample in fourteen changed, some next to each other, and forty are escaped with 16 bits of
    both values, which must not be taken for symbols. A frame with twice the changes is over
    the 1.25 bits a sample to which frames are read that way, and comes out right too."""
    rng = np.random.default_rng(4)
    count = 24_000
    previous = rng.integers(1000, 50_000, count).astype(np.uint16)
    for changes, thin in [(0.07, True), (0.2, False)]:
        steps = rng.choice([0, 1, -1], count, p=[1 - changes, 0.7 * changes, 0.3 * changes])
        steps[rng.choice(count, 40, replace=False)] = 0x35CA
        steps[[0, -1]] = 0x35CA, 1  # the first symbol is an escape, the last is not the 1-bit code
        expected = previous + steps
        payload = huff_frame(expected, previous)
        assert (8 * (len(payload) - 4 - 6 * len(HUFF_TABLE)) < 1.25 * count) == thin
        assert np.array_equal(decode_frame(payload, previous, count), expected)
        for damaged, samples in [(payload[:-2], count), (payload + bytes(2), count)] + [
            (payload, count + 17),
        ]:
            with pytest.raises(ValueError, match="truncated"):
                decode_frame(damaged, previous, samples)


def test_huff_any_buffer_any_size_and_arrays_kept_between_frames():
    """The three ways to read a frame (a loop for short frames and first rows, walkers, the
    other symbols of a frame that repeats) take any buffer of bytes, and give the same samples
    on either side of the sizes that part them. A caller that decodes frame after frame may
    hand in a dict in which the decoder keeps its large arrays: only the time changes."""
    rng = np.random.default_rng(3)
    gate = _huff._FEWEST * _huff._WALK  # from this many samples on, walkers
    key = np.cumsum(rng.choice([0, -1, -2, -5, 2, 1000], 2 * gate)) % 65536
    whole = {size: huff_frame(key[:size], table=HUFF_LONG) for size in (gate - 1, gate, 2 * gate)}
    for size, payload in whole.items():
        assert np.array_equal(decode_frame(payload, None, size), key[:size])
    # First rows are read by the loop however long they are, and only as far as asked.
    for limit in (1, WIDE, gate - 1, gate, gate + 1000):
        assert np.array_equal(decode_frame(whole[2 * gate], None, 2 * gate, limit), key[:limit])

    previous = key[:gate].astype(np.uint16)
    still = previous.copy()
    still[::50] += 1
    stored = b"\x02\x00\x00\x00" + previous.tobytes()
    for payload, before, limit, expected in [
        (whole[gate], None, None, previous),  # walkers
        (whole[gate - 1], None, None, previous[:-1]),  # the loop
        (whole[gate], None, WIDE, previous[:WIDE]),  # a first row
        (huff_frame(still, previous), previous, None, still),  # a frame that repeats
        (stored, None, None, previous),
        (unchanged(gate), previous, None, previous),
    ]:
        for buffer in (memoryview(payload), bytearray(payload)):
            decoded = decode_frame(buffer, before, len(expected) if limit is None else gate, limit)
            assert decoded.dtype == np.uint16 and np.array_equal(decoded, expected)

    kept = {}
    first = decode_frame(whole[gate], None, gate, scratch=kept)
    assert kept and np.array_equal(first, previous)
    longer = decode_frame(whole[2 * gate], None, 2 * gate, scratch=kept)  # needs larger arrays
    arrays = dict(kept)
    with pytest.raises(ValueError, match="truncated"):
        decode_frame(whole[gate][:-2], None, gate, scratch=kept)
    again = decode_frame(whole[gate], None, gate, scratch=kept)  # and fits in them
    assert all(kept[name] is array for name, array in arrays.items())
    # What was returned is not written to by the frames after it, nor part of what is kept.
    assert np.array_equal(first, previous) and np.array_equal(again, previous)
    assert np.array_equal(longer, key)
    for returned in (first, longer, again):
        assert not any(np.shares_memory(returned, array) for array in kept.values())
