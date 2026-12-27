# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`fluke-thermal-reader` is a pure-Python library (only dependency: `numpy`) that reads Fluke thermal imaging files:
- **`.is2`** (still images) — implemented. `read_is2()` returns a temperature array in °C plus everything
  else the file says that was identified (time, range, display settings, markers, notes, pictures).
- **`.is3`** (video) — implemented. `.is3` is a Matroska container; `read_is3()` extracts the standard
  H.264 visible-light track, the audio track and the metadata, `read_is3_frames()` decodes the thermal track
  (`V_FLUKE/HUFF`, an undocumented Huffman codec worked out in `docs/is3_video_codec_notes.md`) into
  temperature arrays, one frame at a time, and `read_is3_frame_info()` reads each frame's header (its
  time, range, colour scale). Worked out on one Ti480P video, then run over 113 videos of
  two cameras (a Ti480P and a Ti300).

The repo is public (github.com/LoriGH25/Fluke-Thermal-Reader_Python) and intended to be useful to other Fluke camera owners, so all code, comments, docstrings, and commit messages must be in **English** even though the maintainer communicates in Italian.

Do not push to GitHub — the user pushes manually.

## Commands

```bash
pip install -e ".[dev]"      # pytest, ruff, mypy, build, twine

pytest
pytest tests/test_is2.py::test_classic_file_round_trips_temperatures

ruff check . && ruff format --check .   # line length 100
mypy                                    # package only, disallow_untyped_defs

python -m build && twine check --strict dist/*   # release artifacts; version lives in fluke_thermal_reader/__init__.py
```

`.github/workflows/ci.yml` runs ruff, mypy, pytest and the build on the oldest and newest supported Python (3.9, 3.15), and pytest on the
oldest supported NumPy (1.20), on `ubuntu-24.04`
because newer runner images have no Python 3.9. `publish.yml` uploads to PyPI when a GitHub release
is published (its tag has to be `v` and `__version__`), as a PyPI trusted publisher: there is no token.

## Sample data and how correctness is checked

`samples/is2/<camera model>/` (not in the repository; git-ignored) contains real `.IS2` files, most paired with a `.txt` exported
from Fluke SmartView ("Tutte le temperature in °C": UTF-16, tab-separated grid of per-pixel temperatures
rounded to 0.1 °C; a leading `~` marks a value outside the calibrated range) or a `.csv` (same grid,
comma-separated). These pairs are the ground truth. `tests/test_samples.py::test_sample_matches_smartview` compares `read_is2(file)["data"]` with the
export: every pixel within the export's rounding for `IR.data` cameras, a mean-error tolerance for the
TiS75+/PTi120.

`samples/is3/` (large, also not in the repository) holds one `.is3` paired with a `.mat` (MATLAB v7.3/HDF5)
export: `T_matrix`, shape `(frames, height, width)` `uint16`, with `Tmin`/`Tmax` root attrs for linear
scaling to °C. Eleven of its 1498 frames (186-188, 523-530) are wrong in the export itself; the notes
explain how that was established. `test_is3_thermal_frames_match_export` compares a spread of frames with
it and needs `h5py`, which is deliberately not a dev dependency (`pip install h5py`; skipped without).
To compare all 1498 frames (about half a minute), loop over `read_is3_frames` and `T_matrix` yourself.

The codec was also run over 113 videos, the sample and 112 that are not in `samples/` (68 from the Ti480P, 45 from a Ti300,
two of which are the same recording under two names: counts are of files;
407,000 frames, 87 videos with an export). What they showed is in the notes; the rules that
came out of it are under "`.is3`" below. An export is wrong on exactly the frames whose chain of delta
frames holds a table with the code word of sixteen 1 bits (5,259 frames, no exception either
way), so a difference on such a frame is not a finding.

Rules learned the hard way:

- **"Parses and looks plausible" is not validation.** Every serious bug this project had produced a
  smooth, plausible image: wrong emissivity source, wrong emissivity law, wrong calibration range, wrong
  payload extraction. When touching temperature conversion, run the suite and look at the error against
  SmartView, per file.
- The synthetic tests (tiny `.is2` and `.is3` files that the tests write themselves) are what CI
  can run. They prove the code is self-consistent, not that it matches Fluke. Only the sample files do
  (`tests/test_samples.py`). There is one test file per module; what writes the tiny files is in
  `tests/builders.py`. Keep `tests/` without an `__init__.py` and the root without a `conftest.py`: either
  would put the checkout on `sys.path`, and CI would no longer test the installed wheel.
  They were checked with 1,117 faults planted in `_huff.py`, `is2.py` (then with `_common.py` in it) and `is3.py`: the ones no test caught
  got a test, except those that change nothing, only the time, or only a big-endian machine or a frame of
  over 64 MB. No test measures time.
- pytest turns warnings into errors (`filterwarnings` in `pyproject.toml`): a test that expects one says so.
- SmartView's export of the three Ti480P frames it saved from a video is scrambled:
  480x360 cells holding the first 172,800 values of the 640x480 frame in file order, i.e. rows cut at the
  wrong length. The reader's 640x480 image is the right one. The values are still ground truth when
  compared in file order, which is what the test does.
- `ImageProperties.json` is not an oracle: emissivity is rounded to one decimal, min/max/average/centre
  describe frame 0 of the video until a still saved from one is saved again, and the capture time is
  garbled in every file (milliseconds printed as microseconds: 10:57:39 reads 00:00:39). Only its text
  fields are used. The display range in `IRImageInfo` (14.6/14.7) is both ends of the colour scale (not
  level/span), close to min/max but not equal.
- **Sizes, coordinates, dates and counters are protobuf `sint` (zigzag)**: "twice the detector size" was
  a zigzag 640, and 1 is -1, "not set". Codes (palette, range flags, make) are plain. Decode with
  `_protobuf.zigzag` before believing a number.
- Field meanings were settled by a second, independent source each (a camera screenshot, the JSON, a
  video frame against its saved still), counted over 113 videos and 38 stills. Where there is only one
  such source the docs say so (`FirmwareVersion`, the marker `visible` flag, `Distance` in millimetres).
  Keep that habit: a field is "identified" when something outside the file agrees with it.

## Architecture

Seven small modules, no classes besides two `NamedTuple`s and one exception:

- `_protobuf.py` — schema-less protobuf wire-format reader. All Fluke `*.gpbenc` files are protobuf
  messages; `parse()` returns `{field_number: [values]}`, and `first()` returns one value and checks its
  wire type (numbers by default, pass `bytes` for sub-messages and text): a damaged file must end in
  `ValueError`, never in a `TypeError` further down. `child()` is `parse(first(..., bytes))`, `zigzag()`
  decodes a `sint`. `varint_fields()` is a NumPy-vectorised decoder
  for the huge unpacked repeated-varint fields that hold `CalTempDataRex` frames.
- `_common.py` — what both formats share: `UnsupportedCameraError`, the messages a video holds like an
  image does (`camera_info`, `clock`, `display_settings`, `measurement_parameters`, `thermal_region`,
  `markers`), the calibration (`calibration_ranges`, `frame_range`, `range_limits`), `frame_header`, and
  `read_ir_data`, which turns a header row and counts into temperatures. It knows nothing of files.
  Names without a leading underscore are for `is2.py` and `is3.py`, which do not import each other; none
  is public API (`__init__` exports only the exception).
- `is2.py` — `read_is2()` and what only an `.is2` has (`CalTempDataRex`, notes, JSON, JPEGs). Reads ZIP members straight from the archive (nothing is extracted to disk).
  An entry that is not stored or deflated, or is encrypted, is refused as `BadZipFile` up front (real
  files have neither; `zipfile` would raise `NotImplementedError` or `RuntimeError` later).
- `is3.py` — `read_is3()`, `read_is3_frames()` and `read_is3_frame_info()`. `_decoded` walks the chain of
  delta frames for both generators; with `limit` `decode_frame` stops after the first row, which is all
  the header reader needs (0.3 ms a frame). `_index` is a minimal EBML walker over an `mmap` of the
  file (`_elements` keeps a stack instead of recursing: nested or unknown-size elements must not hit the
  recursion limit) that records where the frames of each track are. H.264 frames
  are copied from the map to the output file, audio blocks into a WAV with the stdlib `wave`, both only
  after everything else was read (a damaged file leaves nothing behind).
- `_huff.py` — the thermal codec. `decode_frame()` turns the bytes of one frame into its samples; it knows
  nothing of files, headers or temperatures.
- `cli.py` — `fluke_thermal_reader FILE [--export-csv OUT]`.
- `__init__.py` — public API (`read_is2`, `read_is3`, `read_is3_frames`, `read_is3_frame_info`, `UnsupportedCameraError`) and `__version__`
  (single source of the version; `pyproject.toml` reads it).

`docs/is2_format.md` documents every field number the code relies on and how it was established.
Keep it in sync when the code learns something new: the field numbers are meaningless without it.

### `.is2`: two thermal payloads

**`Images/Main/IR.data`** (Ti300, Ti480P; expected for other models with the same layout). Fully
self-describing, handled generically, no per-model code:

- `uint16`, `width * (height + 1)`: row 0 is a zero-padded protobuf header, the rest is radiometric counts.
- `CalibrationData.gpbenc` holds one calibration (`_Range`) per **measurement range** of the camera, each a
  piecewise quadratic `counts = a*T² + b*T + c`. They are not alternative candidates: exactly one applies,
  the one the frame was captured in, identified by header field `1.2 == 511 - range number`. That rule holds
  on all 12 files that have the header (Ti300: 511 and 507; Ti480P: 511 and 509; all of them stills saved from a video: the one
  still a Ti300 took itself has another, non-protobuf header and a single calibration), and on the 11 with an
  export every range with a different curve is off by 70 °C or more (Ti300 ranges 0 and 2 share one
  curve and differ only in their limits, so its 511 stills do not tell them apart; its videos do: frames
  with 511 are capped below 90 °C in the exports, frames with 509 go on to 260 °C). It is still inferred, not documented, so there is
  a fallback that picks the range reproducing the display range and emits a warning (and refuses the file
  when it has no display range either). If that warning ever
  fires on a real file, the header rule needs revisiting.
- Emissivity is corrected **in the count domain** (`counts = e*S(T_obj) + (1-e)*S(T_bg)`), with the precise
  emissivity from `IRImageInfo` field 10. `S(T_bg)` and the corrected counts are each rounded to whole
  counts, as SmartView does: with both roundings every exported pixel is reproduced to the export's
  rounding (0.025 °C mean, 0.05 °C max; nine Ti300 files, 17-660 °C, emissivity 0.27-0.67; three Ti480P
  frames, 22-366 °C, emissivity 0.95, both ranges), without them a quarter of the pixels are off by up
  to 0.27 °C. Do not go back to a T⁴ law, and do not drop the rounding.
- An `IR.data` file without an emissivity (IRImageInfo field 10) raises: it decides the result, so it
  is never assumed.
- Results are clamped to the range's hard limits (fields 5/6), as SmartView does.
- `convert` in `read_ir_data` runs the conversion once per count value when the counts span fewer
  values than the picture has pixels (nearly always), then looks the pixels up: 23 ms -> 1 ms at
  640x480. It is bit-identical only because every step is per pixel (38 stills and 1,859 frames of
  the 113 videos, old against new): a step that looks at a pixel's neighbours must not go in there.
- Unverified: transmission < 1 (applied as `e * transmission`; every `IR.data` sample has 1.0). The
  SmartView exports of the Ti480P stop at row 270, but whole Ti480P frames decoded from the sample video
  match its `.mat` on all 480 rows.

**`CalTempDataRex.gpbenc`** (TiS75+, PTi120). Pixels (field 4.11) are signed counts relative to an internal
reference. Conversion needs per-model constants, in `_REX_CONVERTERS`; an unknown model raises
`UnsupportedCameraError` on purpose rather than guessing.

- TiS75+: LUT in field 4.4 (count -> 0.1 °C), anchored at the reference temperature in field 7.27 minus an
  **empirical** 50 counts. 0.06-0.29 °C mean error on four files from one camera.
- PTi120: `T = ref(6.18) + 0.02534 * pixel`, slope fitted on **one** 19-37 °C export. The file has
  temperature->count LUTs that a proper solution should use; one sample can't determine how.
- Emissivity is not re-applied for these models.
- The pixel value -1 is an ordinary value. (It was once mistaken for an invalid-pixel sentinel.)

To add a camera: if it stores `IR.data` it should already work — verify against an export. If it stores
`CalTempDataRex`, dump the message (`parse`, `varint_fields`), find how its reference and tables relate to
a SmartView export, add a converter, and record the findings in `docs/is2_format.md`.

### Result dict

`read_is2` returns a plain `dict` (documented in `README.md`; the table there is the contract).
`MinTemp`/`MaxTemp`/`AvgTemp`/`CenterTemp` are computed from `data`. `photo`/`thumbnail` are JPEG `bytes`.
Don't add a parallel object API, and no raw-dump API either: a key is added when its field is identified.

- `CaptureDateTime` is the camera's clock: from the header row of `IR.data` when there is one, else from
  `IRImageInfo.gpbenc` field 3, except in a still saved from a video (told by its
  `AttachmentsList/FlukeAttachments.gpbenc`), whose `IRImageInfo.gpbenc` holds the computer's clock at
  saving (`SavedDateTime`). Never from the JSON.
- `CenterTemp` is the pixel of the centre marker: `((w-1)//2, (h-1)//2)` on the Ti300/Ti480P, `(w//2, h//2)`
  on the TiS75+/PTi120 (35.4 °C on the PTi120 sample, whose screen prints 35.1; the other pixel gives 33.6). It is
  the desktop software's centre point (16 of 16 JSONs); a camera's screen may print another number.
- `MeasurementRange` is the calibrated range (fields 3/4), `RangeLimits` the clamp (5/6).
- `DisplayRange` is `None` when the lower end is below -100: -273 on the TiS75+/PTi120, -273.15 or about
  -104 in 29 frame headers near a change of range (13 of them before it).
- In a still saved from a video, `DisplayRange`/`Palette`/`BlendLevel` are `IRImageInfo.gpbenc`'s: the
  desktop software's, which go with the still as saved (its emissivity may have been edited). `Distance`
  is the frame's own, from the header row, as `read_is3_frame_info` gives it (the member repeats the
  attachment's, different on 12 of 32 stills). The thumbnail there is a bare rendering or absent.
- Markers: `Markers/Standard/*` and `Markers/UserDefined/{Points,Polygons}/*` in an `.is2`, field 2 of the
  attachment in an `.is3` (slot -> shape -> marker). Hot/cold point are the first max/min of the clamped
  temperatures in row order (37 of 37 stills): a cheap regression check on any change to the conversion.
  A user marker's own emissivity is reported, not applied.
- XML (annotations, marker options) is only parsed when it declares no DTD or entity; a bad one reads as
  empty. Damage in a protobuf member is still a `ValueError`.
- Deliberately not exposed: `CurrentControlImage`, `TrackNumbers/`, `PrivateProperties.xml`,
  `metadata.json`, `logo.png`, the attachment's own clock, Matroska plumbing (Cues, Tags, WritingApp),
  and the fields listed as not identified in `docs/is2_format.md`.

### `.is3`

`docs/is3_video_codec_notes.md` is the format reference; keep it in sync like `docs/is2_format.md`.

- A decoded thermal frame is laid out exactly like an `.is2` `IR.data` payload (header row, then counts), so
  `read_is3_frames` hands each one to `_common.read_ir_data` with the attachment's `IRImageInfo` (field 1) and
  `CalibrationData` (field 5). The measurement range is read from each frame's own header: the sample video
  switches range at frame 347.
- `read_is3_frames` is a generator on purpose: 1498 frames are 3.7 GB as `float64`. `start`/`stop`/`step`
  work like a slice; a delta frame (first payload byte 0) is decoded from the last frame before it that is
  not one, frames nobody needs are skipped. Path and `step` are checked when it is called, the file is
  opened at the first `next()`.
- Five frame markers exist: `01 01` keyframe, `00 01` delta, `02 00`/`02 01` stored as raw samples (the
  camera does it at a change of range and after a bad frame; the delta frames after it are relative to
  it), `00 00` "same as the previous frame" (seen 4 times, in one byte-exact form, which is all the
  decoder accepts).
- The decoder refuses what it has not seen rather than guess: any other marker, a stored frame of another
  length, a table that is not a complete prefix code, a bitstream not used up to its padding (under 16
  bits). Do not relax these without a sample that needs it.
- **Frames that are not pictures.** The Ti300 now and then records a stretch of its memory in place of a
  frame (first row is no header), or a picture that stops part way and goes on as counts of 0 (header
  right): 27 frames in 19 of its 45 videos. It is the camera, not the decoder: the
  frames coded as differences from them come out right. `_frames` yields them as all `NaN` with a warning
  (no header, or any count of 0). Do not convert them (the result is a plausible picture at the range's
  limits) and do not skip them (indices must keep matching the visible track).
- Container: an entered element ends at its parent's end at the latest (one real video declares a Segment
  12 bytes too long), a leaf that runs past the end or has an unknown size is damage, and so is a file
  without the Fluke attachment (it is the last element, so that is what a file cut between two elements
  looks like). `FrameCount` counts the blocks of a video track: 10 videos have an audio track with
  its own number of blocks (more than the pictures in 9, fewer in 1).
- **Time.** The container's picture timecodes are synthetic (`round((i+1)*1000/9)` ms on every frame) and
  `Duration` is `(FrameCount+1)/9` s, or the audio's length when there is audio. The real time is the
  camera's clock in each frame header (`read_is3_frame_info`, `StartDateTime`/`EndDateTime`/`FrameRate`):
  a Ti300 records 7.3-8.4 frames/s in 41 of 45 videos, a Ti480P 9. Never derive time from frame index / 9.
  Audio is real time (its length matches the frame clocks' span to 3 s in all 10) and is written as WAV
  only in the one form seen (`A_PCM/INT/LIT`, 16 bit).
- The attachment is the camera some time before the recording (its clock is 2-551 s before frame 0), but
  emissivity, background and transmission in the headers never differ from it (0 of 406,937), so
  `read_is3_frames` taking them from the attachment is right. Marker positions and `VLImageInfo` do not
  change within a video either.
- Known difference from the reference: in the low range of the Ti300 (flags 511, limits -30..90 in the
  file) the exports stop at 85 °C. The 85 is Fluke's desktop software, not the camera: 22 of the 28 `.is2`
  stills it saved from these videos hold 85 in their own calibration next to a copy of the video's attachment
  that says 90, and the one video it rewrote holds 85 (there reader and export agree). No rule on a range's
  fields gives 85 without breaking another range (exports reach 260 in the Ti300's middle range, 110 in the
  Ti480P's low one), so the reader follows whichever limit the file holds: do not hard-code 85. Readings of
  85 to 90 °C there are measurements above the calibrated 80 °C. Every other pixel of those frames agrees.
- The sample's `.mat` disagrees on 11 frames and is the wrong side there (see the notes). Do not "fix" the
  decoder to match them.
- About 5 ms per 640x480 frame (2.5 ms at 320x240), conversion included; 32 ms (9 ms) when a
  Python loop found where every symbol starts, the only sequential step. `decode_frame` now has three ways
  to it: that loop (`_one_by_one`: first rows, frames under 20,480 samples, the last symbols of a longer
  one); walkers (`_walked`: the stream is cut into stretches, each read from a little before it, all
  walkers hopping two symbols at once in a few NumPy operations; `_stitched` keeps only the hops on the
  chain that starts at bit 0 and `_followed` reads in a loop what is on none, 0.13% of the symbols); and,
  for a frame that repeats the one before it (one in three), its few symbols that are not the 1-bit code
  (`_repeated`). They give the same samples: compared bit for bit with the loop alone on every frame of
  the 113 videos, through `decode_frame` and through the public functions. Do not touch them without
  running both again, and time them too: the tests do not notice a decoder that got slow. The numbers at
  the top of the module change the time only. What no video holds only the tests and made-up frames
  cover: refusals (300,000 made-up and damaged frames, the loop's outcome on each) and a Block in a
  BlockGroup (a new constant once overwrote the Matroska Block id, which no video could show).
- `scratch` (`_decoded` -> `decode_frame`) keeps the decoder's large arrays from frame to frame, a gain only
  where the allocator returns them to the system (Windows). It belongs to one generator: shared, two
  threads get each other's temperatures. No array of it may be returned.
- Tried and left out: `zlib` for the bitstream (it takes canonical codes only; none of the sample's tables
  is), and two symbols a step in `_followed` too (faster on made-up frames only, for 70 lines more).
- Jumping to one frame costs about 30 ms (20 ms): the index of the file and the delta frames
  before it. Several processes can each read their own run of frames (8 s, 4 s with four, 3 s
  with eight for the 1498 frames of the sample).
- `read_is3`'s `ThermalRegion` is where the thermal picture lies in the visible one (VLImageInfo, attachment
  field 7: corner in 15/16, size in 17/18, in pixels of the picture whose size is in 1/2, all zigzag; 9/10
  is in other units and wrong on a camera still). It is the same in every video of a camera:
  nominal, no parallax correction (edge fits on 14 videos: best overlay 2-10 px away). An application that
  wants the visible frames can open the `.is3` itself with PyAV/ffmpeg; the library stays numpy-only.
- `read_is3`'s `size` is the frame size (640x480), not the declared track size (640x481, with the header
  row). `thermal_data`/`thermal_status` of 0.3.0 are gone.
