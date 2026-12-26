"""The ``V_FLUKE/HUFF`` codec: the thermal frames of a Fluke ``.is3`` video.

A frame starts with a marker of two bytes. In a keyframe (``01 01``) and a delta frame
(``00 01``) the number N of entries of a code table follows, then the table (N times code, code
length and value, all ``int16``) and a stream of bits, read from the lowest bit of each byte on.
The stream is one symbol per sample: a code of the table, which stands for its value, or the
last code of the table (the escape) and after it the symbol itself in 16 bits. A keyframe's
symbols are the differences from sample to sample, a delta frame's the differences from the
frame before. Two more kinds of frame are not coded: the samples as they are (``02 00`` and
``02 01``), and "the same as the frame before" (``00 00``).
``docs/is3_video_codec_notes.md`` has how all this was worked out.

Turning symbols into samples is one NumPy operation. Finding where each symbol starts is not: a
symbol starts where the one before it ends. `decode_frame` has three ways to it, which give the
same samples and refuse the same frames:

* `_one_by_one`: a Python loop from symbol to symbol, for first rows and small frames;
* `_repeated`: for a frame that is nearly all the 1-bit code (it repeats the frame before), only
  the few symbols that are not that code are looked at;
* `_walked`: the stream is cut into stretches and all of them are read at once, each from a
  little before its start. A step is then a few NumPy operations, however many stretches.
"""

from functools import partial
from typing import Callable, NamedTuple, Optional

import numpy as np

from .is2 import UnsupportedCameraError

THERMAL_CODEC = "V_FLUKE/HUFF"
_UNCHANGED = bytes.fromhex("0000 0100 0000 0100 0000")  # marker, N = 1, the entry (0, 1, 0)

# These numbers change how long a frame takes, not what comes out.
# `_walked`: a stretch of the stream holds `_WALK` symbols if they are of average length, and
# its walker sets off `_RUN_UP` such symbols before it. Frames of fewer than `_FEWEST` stretches
# are read by `_one_by_one`: near that size it is as fast, on smaller frames faster. (No stretch
# may be empty: `_WALK` has to be 32 or more and `_FEWEST` 2 or more.)
_WALK, _RUN_UP, _FEWEST = 160, 40, 128
# `_hopped`: the walkers stop when all but one in `_LATE` have left their stretches, which is
# looked at every `_LOOK` hops, and after `_HOPS` hops at the latest.
_LATE, _LOOK, _HOPS = 8, 8, 2 * (_WALK + _RUN_UP)


def decode_frame(
    payload: bytes,
    previous: Optional[np.ndarray],
    count: int,
    limit: Optional[int] = None,
    scratch: Optional[dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """The ``count`` samples of the frame ``payload`` (any buffer of bytes), as ``uint16``.

    ``previous`` is the frame before it, ``None`` for the first: a delta frame is added to it and
    an unchanged frame is it. With ``limit`` only the first ``limit`` samples are decoded, from
    at most four bytes of stream each, and ``previous`` holds as many.

    ``scratch`` is a dict that a caller who decodes frame after frame keeps for them: the large
    arrays of `_walked` then stay in it from one frame to the next (`_room` says why). The
    samples returned are never among them, but those of a frame that is stored as it is are a
    view of ``payload``, and those of an unchanged frame are ``previous`` itself.

    A damaged or truncated frame is a ``ValueError``, a frame type never seen an
    ``UnsupportedCameraError``.
    """
    marker, entries = payload[:2], int.from_bytes(payload[2:4], "little")
    wanted = count if limit is None else limit
    if marker in (b"\x02\x00", b"\x02\x01"):  # not coded: bytes 2-3 mean nothing here
        if len(payload) != 4 + 2 * count or wanted > count:
            raise ValueError(f"Truncated {THERMAL_CODEC} frame")
        return np.frombuffer(payload, "<u2", wanted, 4)
    # Seen in one form only: a table of the single code 0 for the symbol 0, then 0 bits.
    if (
        previous is not None
        and len(payload) == len(_UNCHANGED) + 2 * -(-count // 16)
        and payload[: len(_UNCHANGED)] == _UNCHANGED
        and not any(payload[len(_UNCHANGED) :])
    ):
        return previous
    if len(marker) == 2 and marker not in (b"\x01\x01", b"\x00\x01"):  # before trusting N
        raise UnsupportedCameraError(f"Unknown {THERMAL_CODEC} frame type {marker.hex()!r}.")
    if not entries or len(payload) < 4 + 6 * entries:
        raise ValueError(f"Truncated {THERMAL_CODEC} frame")
    if not marker[0] and previous is None:
        raise ValueError(f"The first {THERMAL_CODEC} frame is not a keyframe")
    table = np.frombuffer(payload, "<i2", 3 * entries, 4).reshape(-1, 3)
    code, length, value = table.T.astype(np.int64)
    if length.min() < 1 or length.max() > 16:
        raise ValueError(f"Corrupt {THERMAL_CODEC} frame: code length outside 1..16")
    advance = length.copy()  # the bits from the start of a symbol to the next one
    advance[-1] += 16  # the escape and its 16-bit symbol
    book = _code_book(code, length, advance, value)
    # Every 16 bits start with a code, and with one only: the numbers of them that start with
    # each code add up to all there are.
    if not book.min() or (65536 >> length).sum() != 65536:
        raise ValueError(f"Corrupt {THERMAL_CODEC} frame: the table is not a prefix code")

    body = payload[4 + 6 * entries :] if limit is None else payload[4 + 6 * entries :][: 4 * limit]
    bits = 8 * len(body)
    # A symbol takes 1 to 32 bits, and a whole frame uses its stream up but for the padding.
    if limit is None and not wanted <= bits <= 32 * wanted + 15:
        raise ValueError(f"Corrupt or truncated {THERMAL_CODEC} frame")

    short = np.flatnonzero(length[:-1] == 1)  # a 1-bit code that is not the escape
    if limit is None and short.size and 4 * bits < 5 * wanted:  # under 1.25 bits a symbol
        symbols, position = _repeated(body, wanted, book, int(code[short[0]]) & 1)
    elif limit is None and _FEWEST * _WALK <= wanted and bits < 1 << 30:  # positions are int32
        shared = int(np.gcd.reduce(advance))
        kept = {} if scratch is None else scratch
        symbols, position = _walked(body, wanted, book, shared, kept)
    else:
        symbols, position = _one_by_one(body, wanted, book)
    # The symbols end inside the stream, and a whole frame uses it up but for the padding to
    # 16 bits.
    spare = bits - position
    if spare < 0 or (limit is None and spare >= 16):
        raise ValueError(f"Corrupt or truncated {THERMAL_CODEC} frame")

    if marker[0]:  # keyframe: running sum, continuing across row ends
        return np.cumsum(symbols, dtype=np.uint16)
    assert previous is not None
    return (previous + symbols).astype(np.uint16, copy=False)


def _code_book(
    code: np.ndarray, length: np.ndarray, advance: np.ndarray, value: np.ndarray
) -> np.ndarray:
    """The symbol that any 16 bits of stream start with: a table by the value of those bits.

    Entry ``w`` (the first bit of the stream is the lowest of ``w``) is, for the code that ``w``
    starts with, its ``advance`` (1 to 16 bits, 17 to 32 for the escape) plus 256 times its
    value as ``uint16``: samples are sums modulo 65536, so 16 bits of a value are enough. The
    entry is 0 where no code starts ``w``. In a prefix code no two codes start the same ``w``.

    The table by the lowest n bits is the one by n - 1 bits twice over (the new bit is the
    highest), with the codes of n bits then written into it: 16 steps, however many codes there
    are, instead of one for each.
    """
    order = np.argsort(length, kind="stable")
    low = (code & ((1 << length) - 1))[order]
    entry = (advance | (value & 0xFFFF) << 8)[order]
    shorter = np.searchsorted(length[order], np.arange(18)).tolist()  # codes of fewer bits
    book = np.empty(1 << 16, np.uint32)
    book[0] = 0  # by 0 bits: no code
    for size in range(1, 17):
        half = 1 << (size - 1)
        book[half : 2 * half] = book[:half]
        same = slice(shorter[size], shorter[size + 1])
        book[low[same]] = entry[same]
    return book


def _words(body: bytes, every: int) -> np.ndarray:
    """The stream as 32-bit words that overlap: the 4 bytes from every ``every``-th byte on.

    Past the end of the stream the bits are 0. The last word holds nothing else, so a walker
    that is further on is given that one (`_hopped`: ``mode="clip"``). With ``every`` = 1 the
    last two do: the symbol after an escape code can start up to 15 bits past the end.
    """
    padded = b"".join((body, bytes(8)))  # join, not +: the body may be any buffer
    return np.ndarray(len(body) // every + 2, "<i4", padded, strides=(every,)).astype(np.int32)


def _windows(words: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The 16 bits of the stream from each of the bits ``at`` on (those past its end are 0).

    ``words`` is ``_words(body, 2)``: bit ``at`` is one of the low 16 of word ``at >> 4``, so
    the 16 bits from it on are all in that word.
    """
    return (words[at >> 4] >> (at & 15)) & 0xFFFF


def _read(
    book: np.ndarray, peek: Callable[[np.ndarray], np.ndarray], starts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The symbols that start at the bits ``starts``, and the bits that each takes.

    ``peek`` gives the 16 bits of the stream from each of some bits on.
    """
    entry = book[peek(starts)]
    taken = (entry & 0xFF).astype(np.intp)
    symbols = (entry >> 8).astype(np.uint16)
    escaped = np.flatnonzero(taken > 16)  # their symbols are the last 16 of those bits
    symbols[escaped] = peek(starts[escaped] + taken[escaped] - 16)
    return symbols, taken


def _one_by_one(
    body: bytes, wanted: int, book: np.ndarray, position: int = 0
) -> tuple[np.ndarray, int]:
    """``wanted`` symbols from bit ``position`` on and the bit after them, a symbol at a time.

    The loop only notes where symbols start: for each it looks up, by the 16 bits there, how
    many bits it takes. The symbols themselves are read afterwards, all at once.
    """
    words = _words(body, 1)
    window = np.empty(8 * len(words), np.uint16)  # the 16 bits from every bit of the stream on
    for shift in range(8):
        window[shift::8] = words  # stored as 16 bits: the ones above are dropped
        words >>= 1
    tape, taken = memoryview(window)[: 8 * len(body)], book.astype(np.uint8).tobytes()
    started = bytearray(len(tape))
    try:
        for _ in range(wanted):
            started[position] = 1
            position += taken[tape[position]]
    except IndexError:  # nothing left to read the symbol from
        raise ValueError(f"Corrupt or truncated {THERMAL_CODEC} frame") from None
    starts = np.flatnonzero(np.frombuffer(started, np.uint8))
    return _read(book, window.__getitem__, starts)[0], position


def _repeated(body: bytes, wanted: int, book: np.ndarray, fill: int) -> tuple[np.ndarray, int]:
    """The symbols of a stream that is nearly all one code of 1 bit, and the bit after them.

    ``fill`` is that bit. A bit of the other value is not that code, so it is the start of
    another symbol or lies inside one. Each such bit is read as if a symbol started there; the
    ones where one does are then picked by going from the first of them to the first at or after
    its end, and so on. Every bit outside those symbols is one symbol, the 1-bit code.
    """
    words = _words(body, 2)
    every_bit = np.unpackbits(np.frombuffer(body, np.uint8), bitorder="little")
    starts = np.flatnonzero(every_bit != fill)
    symbols, taken = _read(book, partial(_windows, words), starts)
    following = np.searchsorted(starts, starts + taken).tolist()
    real, link = [], 0
    while link < len(following):
        real.append(link)
        link = following[link]
    starts, more = starts[real], taken[real] - 1  # the bits they take beyond the one of a code
    number = starts - np.cumsum(more) + more  # which symbol of the frame each of them is
    last = int(np.searchsorted(number, wanted))
    position = wanted + int(more[:last].sum())
    everything = np.full(wanted, book[fill] >> 8, np.uint16)
    everything[number[:last]] = symbols[real[:last]]
    return everything, position


class _Hops(NamedTuple):
    """What a walker's hop takes from each 16 bits of stream, by their value (`_hop_tables`)."""

    taken: np.ndarray  # the bits of the first symbol (over 16: it is an escape)
    span: np.ndarray  # the bits of the hop: of the first two symbols where both fit, else `taken`
    pair: np.ndarray  # the values of the two symbols: one uint32 that is viewed as two uint16
    both: np.ndarray  # whether the hop holds each of the two: one uint16 viewed as two bool


def _hop_tables(book: np.ndarray) -> _Hops:
    """The tables for hops of two symbols at a time, from the table for one (`_code_book`).

    A hop looks at 16 bits. The second symbol is read from what is left of them after the
    first, with zeros for the bits above: it is part of the hop if it ends inside the 16 bits,
    because then no zero was read as part of it.
    """
    taken = book.astype(np.uint8)
    rest = np.arange(1 << 16, dtype=np.intp) >> taken
    two = taken + taken[rest]
    paired = two <= 16
    symbol = (book >> 8).astype(np.uint16)
    pair = np.empty((1 << 16, 2), np.uint16)
    pair[:, 0], pair[:, 1] = symbol, symbol[rest]
    both = np.ones((1 << 16, 2), np.bool_)
    both[:, 1] = paired
    span = np.where(paired, two, taken)
    return _Hops(taken, span, pair.view(np.uint32).ravel(), both.view(np.uint16).ravel())


def _room(scratch: dict[str, np.ndarray], name: str, size: int, dtype: type) -> np.ndarray:
    """An array of ``size`` to write into: the one kept in ``scratch`` as ``name``, if it is
    large enough, else a new one that is kept from now on.

    A new array of more than 1 MB is new memory from the system at every frame where the
    allocator does not keep such blocks (Windows): each page of it costs a fault when it is first
    written, about 0.2 ms a megabyte. An array kept from the frame before costs nothing.
    """
    kept = scratch.get(name)
    if kept is None or kept.size < size:
        kept = scratch[name] = np.empty(size, dtype)
    return kept[:size]


def _walked(
    body: bytes, wanted: int, book: np.ndarray, shared: int, scratch: dict[str, np.ndarray]
) -> tuple[np.ndarray, int]:
    """The first ``wanted`` symbols of a long stream and the bit after them, found by walkers.

    The stream is cut into stretches of as many bits as `_WALK` average symbols take. Each has
    a walker, which sets off `_RUN_UP` average symbols before the stretch, from a bit where no
    symbol need start, and hops from what it takes for a symbol to the next. A prefix code read
    from a wrong bit soon falls into step with the symbols, so nearly every walker is on them by
    the time it reaches its stretch. All walkers hop at once (`_hopped`).

    Nothing is taken on trust, though. The symbols are those on the chain, the one path that
    starts at bit 0. What a hop takes depends on the bit it starts from and on nothing else, so
    a walker that stood on one bit of the chain made the chain's hops from there on. The chain
    enters a stretch at the bit where it left the one before. If the walker of the stretch
    stood on that bit, or on the one after the symbol that starts there, the chain goes on with
    its hops (`_stitched`); if not, the chain is read in a Python loop until it is on a bit
    where a walker stood (`_followed`). The result is the same whatever the walkers did; only
    the time differs.

    ``shared`` is the largest number that divides the bits of every symbol.
    """
    bits = 8 * len(body)
    words = _words(body, 2)
    hops = _hop_tables(book)
    # Of a walker's hops only those from bits before `reach` are used. A hop takes at most 32
    # bits, so they read real bits and end 17 bits or more before the end of the stream (and so
    # does a hop of the chain that ends where one of them does, see `between`). The symbols
    # after them are read one at a time below: only there can one start past the end.
    reach = bits - 48
    # Symbols start at multiples of `shared` only, so stretches and run-ups are multiples too:
    # a walker that set off from another bit would never stand on a symbol.
    stretch = _WALK * bits // wanted // shared * shared
    run_up = _RUN_UP * bits // wanted // shared * shared
    begin = np.arange(0, reach, stretch, dtype=np.int32)
    end = np.minimum(begin + stretch, reach)
    start = np.maximum(begin - run_up, 0)
    at, seen = _hopped(words, hops.span, start, end, scratch)
    since, until, joined, enters, between = _stitched(words, hops.taken, at, end)
    extra, runs, position = _followed(words, hops.taken, at, end, enters, joined, since, until)

    # Where the chain enters a stretch between the two symbols of its walker's hop (`_stitched`),
    # it makes a hop of one symbol, which takes the place of that hop of the walker. Only now:
    # `_followed` may have found that the chain does not enter there after all. (The bit in `at`
    # can stay: only that of an escape is looked at, and a symbol shorter than a hop is none.)
    between = between[joined[between]]
    since[between] -= 1
    seen[since[between], between] = _windows(words, enters[between])
    values, real, offset = _symbols_walked(words, hops, at, seen, since, until, scratch)
    real[2 * offset[between] + 1] = False  # one symbol, whatever else the 16 bits there hold
    more = _read(book, partial(_windows, words), np.array(extra, np.intp))[0]

    # The last symbols: as many as are still wanted. With more symbols than wanted before
    # `reach`, none: the caller then finds 17 bits or more to spare and refuses the frame.
    byte = position // 8
    missing = wanted - int(np.count_nonzero(real)) - len(more)
    tail, position = _one_by_one(body[byte:], missing, book, position - 8 * byte)

    # In the order of the stream: the symbols of a run that `_followed` read come before those
    # of the walker that the run met. (`values` and `real` have two entries for each hop.)
    parts, done, used = [], 0, 0
    for walker, upto in runs:
        cut = 2 * int(offset[walker])
        parts += [values[done:cut][real[done:cut]], more[used:upto]]
        done, used = cut, upto
    return np.concatenate([*parts, values[done:][real[done:]], tail]), 8 * byte + position


def _hopped(
    words: np.ndarray,
    span: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    scratch: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Let the walkers hop from ``start`` until they have left their stretches at ``end``.

    Returns ``at`` and ``seen``: row r of ``at`` is the bit each walker stands on before its hop
    r (the row after the last hop is where they ended), row r of ``seen`` the 16 bits it sees
    there, which say what the hop takes (`_Hops`).

    A stretch can hold many more symbols than the average one, and its walker needs as many
    more hops. The others do not wait for it: the hops end when few walkers are still inside,
    and after `_HOPS` at the latest. What a walker did not get to, `_followed` reads. A walker
    goes on hopping after it has left its stretch, past the end of the stream too (there it
    sees zeros): no symbol is taken from those hops.
    """
    walkers = len(start)
    seen = _room(scratch, "seen", _HOPS * walkers, np.uint16).reshape(-1, walkers)
    at = _room(scratch, "at", (_HOPS + 1) * walkers, np.int32).reshape(-1, walkers)
    at[0] = start
    hop = span.astype(np.int32)
    for steps in range(_HOPS):
        here = at[steps]
        if not steps % _LOOK and np.count_nonzero(here < end) <= walkers // _LATE:
            return at[: steps + 1], seen[:steps]
        # `_windows`, but for its mask: stored as 16 bits, the ones above are dropped.
        seen[steps] = words.take(here >> 4, mode="clip") >> (here & 15)
        at[steps + 1] = here + hop.take(seen[steps])
    return at, seen


def _stitched(
    words: np.ndarray, taken: np.ndarray, at: np.ndarray, end: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Which hops of each walker are the chain's, if the chain is on the walker before it.

    Returns for each walker: ``since`` and ``until``, the rows of its first hop of the chain
    and of the first that is not; ``joined``, whether the chain goes on with its hops;
    ``enters``, the bit where the walker before it left off. Walker 0 sets off with the chain.
    For the others all of this holds only as long as the walker before is on the chain until it
    leaves: `_followed` puts right what comes after a walker that is not ``joined``.

    Also returns the walkers that the chain comes to between two of their stands. Those of them
    that are ``joined`` do not stand on ``enters``: the chain takes one symbol from there to the
    first of its walker's hops, which `_walked` adds.
    """
    walker = np.arange(len(end))
    # The hops of a walker's stretch start before the end of the stretch. `leaves` is where it
    # stands after them: in the next stretch (past it, if that is the last one and only a few
    # bits), or short of it when the hops ended too soon.
    until = np.count_nonzero(at[:-1] < end, axis=0)
    leaves = at[until, walker]
    enters = np.append(np.int32(0), leaves[:-1])
    # `met` is the row of the walker's first stand at or after `enters`, `ahead` that bit. Only
    # the hops of the run-up come before it, so few rows are looked at.
    depth = 32
    while depth < len(at) and (at[depth] < enters).any():
        depth *= 2
    met = np.count_nonzero(at[:depth] < enters, axis=0)
    ahead = at[np.minimum(met, len(at) - 1), walker]
    # A hop is two symbols, so the chain may enter where the second one of a hop starts. Then
    # the walker does not stand on `enters`, but the symbol that starts there ends on `ahead`.
    # (Not before the walker's first stand: that symbol would be in none of its hops.)
    between = np.flatnonzero((enters < ahead) & (met > 0))
    symbol = taken[_windows(words, enters[between])]
    joined = enters == ahead
    joined[between] = enters[between] + symbol == ahead[between]
    # Nor is the chain on a walker that it meets past the hops of its stretch: the chain can
    # hop over the whole of the last stretch, which may be a few bits.
    joined &= met <= until
    return np.where(joined, met, until), until, joined, enters, between


def _followed(
    words: np.ndarray,
    taken: np.ndarray,
    at: np.ndarray,
    end: np.ndarray,
    enters: np.ndarray,
    joined: np.ndarray,
    since: np.ndarray,
    until: np.ndarray,
) -> tuple[list[int], list[tuple[int, int]], int]:
    """Read the chain in a Python loop, symbol by symbol, wherever it is on no walker's hops.

    From the bit ``enters`` of a walker that is not ``joined``, the chain is followed until it
    is on a bit where that walker stood: from that row on, which ``since`` is set to, the
    walker's hops are the chain's again. A walker that the chain does not meet before the end
    of the stretch has no hop of the chain (``since`` is set to ``until``). The chain may then
    enter the next stretch elsewhere than `_stitched` assumed, so that one is taken as not
    ``joined`` either.

    Returns the bits where the symbols read here start; for each run of them, the walker that
    it met (the last walker if it met none to the end) and how many there are up to its end;
    and the bit the chain is on after the last stretch, here or on the last walker's hops.

    In a real frame the loop usually reads some hundred symbols (29% of the frame in the worst of
    407,000). It reads most of a frame only where walkers cannot fall into step: in long runs of
    a code of several bits that reads as itself from other bits too. (An encoder gives a symbol
    with long runs a code of 1 bit.) A frame made up to be like that takes up to twice as long as
    `_one_by_one` alone would.
    """
    tape, stride = memoryview(words), taken.tobytes()
    starts: list[int] = []
    runs: list[tuple[int, int]] = []
    walker, last = -1, len(end) - 1
    position = int(at[until[last], last])  # where the last walker left: the chain too, if on it
    for astray in np.flatnonzero(~joined).tolist():
        if astray <= walker:  # reached already, from a stretch before it
            continue
        walker, bit = astray, int(enters[astray])
        while True:
            stop = int(end[walker])
            stands = at[: until[walker] + 1, walker].tolist()
            stood = set(stands)
            while bit < stop and bit not in stood:
                starts.append(bit)
                bit += stride[tape[bit >> 4] >> (bit & 15) & 0xFFFF]
            if bit in stood:
                since[walker] = stands.index(bit)
                break
            since[walker] = until[walker]
            if walker == last:
                position = bit
                break
            walker += 1
            joined[walker] = False
        runs.append((walker, len(starts)))
    return starts, runs, position


def _symbols_walked(
    words: np.ndarray,
    hops: _Hops,
    at: np.ndarray,
    seen: np.ndarray,
    since: np.ndarray,
    until: np.ndarray,
    scratch: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The symbols of the hops of the chain that walkers made, in the order of the stream.

    They are the hops ``since`` to ``until`` of each walker. Returns two values for each hop,
    whether each of the two is a symbol of it (the first always is), and where the hops of
    each walker start among all of them, with the number of hops as one entry more.
    """
    # What the hops saw, walker after walker. The rows are compared as small numbers: this
    # goes over every hop that was made.
    row = np.arange(len(seen), dtype=np.uint16)[:, None]
    chain = seen.T[((row >= since.astype(np.uint16)) & (row < until.astype(np.uint16))).T]
    offset = np.append(0, np.cumsum(until - since))
    index = _room(scratch, "index", len(chain), np.intp)
    np.copyto(index, chain)
    values = hops.pair[index].view(np.uint16)
    real = hops.both[index].view(np.bool_)
    # An escape is a hop of its own. Its symbol is in the stream after its code, and where that
    # is, the row of its walker says. (The lowest 16 bits that start with the escape are its code
    # and zeros.)
    code = int(np.argmax(hops.taken > 16))
    size = int(hops.taken[code]) - 16
    escaped = np.flatnonzero((chain & ((1 << size) - 1)) == code)
    walker = np.searchsorted(offset, escaped, "right") - 1
    start = at[since[walker] + escaped - offset[walker], walker]
    values[2 * escaped] = _windows(words, start + size)
    return values, real, offset
