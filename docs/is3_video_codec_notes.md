# .is3 thermal video: reverse-engineering notes

This document records what's been learned about the Fluke `.is3` video format,
specifically the proprietary thermal codec (`V_FLUKE/HUFF`) that is **not**
implemented by this library. It exists so the next attempt doesn't have to
start from zero. Everything here was derived from a single Ti480P sample video
cross-checked against a matching ground-truth export (a MATLAB `.mat` file with
the true per-frame temperature matrix); nothing here is confirmed against Fluke
documentation or a reference decoder, because none was found (see "Prior art"
below).

## Container: solved

`.is3` is a standard **Matroska (MKV)** container (EBML header, `DocType:
matroska`). It has:

- **Track 1** — `V_MPEG4/ISO/AVC` (standard H.264/AVC), the visible-light
  camera, `640x480`. Fully standard — decodable/playable by anything that
  reads H.264. This is what `IS3Parser`/`read_is3()` extracts today, written
  out as a raw Annex-B elementary stream (`<name>_visible.h264`; mux to
  `.mp4` with e.g. `ffmpeg -i x.h264 -c copy x.mp4` if needed).
- **Track 2** — `V_FLUKE/HUFF`, the thermal data, declared `640x481` (**481**,
  one row taller than the visible track — see "Open questions").
- An **attachment** named `FlukeAttachments.gpbenc`
  (`application/protobuf`), containing camera/calibration metadata in the
  **same magic-byte format** already used by `.is2`'s `CalibrationData.gpbenc`
  (search for bytes `(74, 25, 13)` — see `parsers.py::_read_calibration_data`
  and `_build_calibration_curve_lut`). The camera model string (e.g.
  `"Ti480"`) also appears as a plain ASCII substring, so
  `camera_profiles.detect_model_from_camera_info()` works on it unmodified.
  This is what `IS3Parser` extracts today for `CameraModel`.

Frame counts line up exactly: the sample has 1498 `V_FLUKE/HUFF` blocks in
file order, and the ground-truth `.mat`'s `T_matrix` dataset has exactly 1498
frames (shape `(1498, 480, 640)`, `uint16`, root attrs `Tmin=10.0`,
`Tmax=600.0` — real temperature = `Tmin + raw * (Tmax - Tmin) / 65535`, the
same formula as `utilities.scale_uint16_to_temperature`). This is strong
(though not 100%-proven) evidence that thermal frame *i* in the `.is3`
corresponds to `T_matrix[i]`, in order.

Keyframes occur every 9 frames (GOP size 9), flagged via the standard
Matroska `SimpleBlock` flags byte (bit `0x80`).

## Per-frame thermal payload: partially solved

Each `V_FLUKE/HUFF` frame payload:

```
[2 bytes]   frame marker: 0x01 0x01 for a keyframe, 0x00 0x01 for a delta (P) frame
[2 bytes]   int16 LE: N = number of Huffman table entries
[N * 6 bytes]  N table entries, each 3x int16 LE: (delta_value, huffman_code, code_length)
[remainder] the Huffman-coded bitstream
```

**The table format is verified with high confidence.** For the sample
keyframe (frame index 0), `N = 109`. The `huffman_code` column, reinterpreted
as an *unsigned* value masked to `code_length` bits and then **bit-reversed**,
forms a complete, valid prefix-free (canonical-style) code:

- Zero prefix conflicts across all `109 * 108` ordered pairs (checked
  exhaustively).
- The Kraft sum (`sum(2**-length for each entry)`) is **exactly 1.0** at
  `N=109` — this is the mathematical condition for a *complete* prefix code,
  and it's what independently confirmed `N=109` is the right table size (not
  a byte-offset guess).
- Un-reversed codes give ~77 conflicts, i.e. not usable as-is; codes must be
  bit-reversed before use. (This is a known real-world convention — e.g.
  DEFLATE also stores/builds Huffman codes in a bit-reversed form relative to
  their canonical definition.)

Table size `N` varies a lot per frame: as low as 2 for a near-static delta
frame (many of the small ~38.5 KB delta frames in the sample have `N=2`), up
to several hundred for keyframes late in the video (as the scene heats up and
gets visually busier). **The `N=2` case is not understood** — its two entries
decoded as `code_length` values of `0` and `-1`, which doesn't fit the normal
"3 int16 per entry" layout; small tables might be serialized differently.
Worth investigating on its own, since a 2-symbol alphabet has almost no
alignment ambiguity if the format can be pinned down.

## What's NOT solved: mapping decoded symbols to pixels

Decoding the bitstream with the verified table produces a sequence of small
integers (mostly in the table's delta-value range) that consumes almost
exactly the expected number of bits for one frame (~305k of ~307k-307.8k
pixels) **without ever hitting an invalid code** — but this is a weaker
signal than it sounds: *any* complete prefix code will consume an arbitrary
bitstream without erroring, since completeness alone guarantees every bit
sequence eventually matches some codeword. It says the table is well-formed;
it says nothing about whether the *specific symbols* decoded are the ones the
encoder actually emitted (i.e. whether bit-reading order/alignment is
correct).

Cross-checked directly against `T_matrix[0]` (the true frame) and found
**no correlation under any hypothesis tried** (`|r| < 0.01`, both Pearson and
Spearman/rank — rank correlation was included specifically to catch a
possible nonlinear relationship, e.g. if the codec operates in a raw
sensor-count domain related to temperature by the same nonlinear radiative
calibration curve `.is2` uses). Hypotheses tested, all in combination:

- **Predictors**: left (row-wise), top (column-wise), 2D gradient
  (left+top-topleft — numerically unstable/diverges, likely wrong), left
  seeded from the row above.
- **Scan order**: row-major, column-major, each with all 4
  horizontal/vertical flip combinations.
- **Bit reading**: MSB-first and LSB-first per byte, **and**, independently,
  two different ways of accumulating read bits into a code value
  (shift-left-append vs. a DEFLATE-style low-bit-first buffer) — 4 core
  combinations, doubled again by trying both the raw and bit-reversed table
  codes (8 total decode variants).
- **Block/tile scan order**: 4x4, 8x8, 8x16, 16x8, 16x16, 32x32, 64x64,
  single-row, single-column tiling, left-predictor reset per tile.
- An "escape symbol" hypothesis for the table's one out-of-range entry
  (assumed 16 raw extra bits follow) — made results worse, not pursued
  further; may not be an escape at all.

None of the above produced any real signal. The remaining unknown is
almost certainly something not yet tried: a fundamentally different scan
order (e.g. a space-filling curve), a per-tile *adaptive* structure not
captured by a single flat table, or a transform this investigation didn't
consider at all.

## Prior art

No public documentation, SDK reference, or open-source decoder for
`V_FLUKE/HUFF` was found (checked general web search; the one related
project found, a GitLab repo for extracting `.is2` frames from `.is3`,
explicitly relies on Fluke's own Connect/SmartView software to do the
extraction — it does not decode the codec itself).

## Suggested next steps

1. Nail down the `N=2` degenerate table format — it's the simplest possible
   case and might reveal the general bit-packing convention with much less
   ambiguity than a 109-entry table.
2. Try non-raster scan orders (Hilbert/Morton/Z-order, diagonal).
3. Compare **two consecutive keyframes'** tables (e.g. frame 0 vs. frame 9):
   if the delta-value sets/ordering follow a predictable rule as the scene
   changes, that constrains the format further.
4. If available, inspect the Fluke Connect / SmartView desktop application
   binaries for the actual decode routine — out of scope for this session,
   but likely the fastest path to a real answer.
5. Re-run the correlation checks in this doc against a P-frame with a
   *previous-frame* temporal predictor (`T_matrix[i] - T_matrix[i-1]`) instead
   of a spatial one — not yet tried, since the table-format side quest above
   (point 1) came up first when looking at P-frames.
