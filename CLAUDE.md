# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`fluke-thermal-reader` is a pure-Python library (only dependency: `numpy`) that reads Fluke thermal imaging files:
- **`.is2`** (still images) — implemented, working for known camera models.
- **`.is3`** (video) — **partially implemented**. `.is3` is a Matroska container; `read_is3()` extracts the
  standard H.264 visible-light track and camera/calibration metadata, but does **not** decode the thermal
  video track, which uses an undocumented proprietary codec (`V_FLUKE/HUFF`). See
  `docs/is3_video_codec_notes.md` for what's been reverse-engineered (container structure and the
  per-frame Huffman table format, both verified) and what's still unsolved (mapping decoded symbols back
  to pixels). This is the main open task — read that doc before attempting it, it's a substantial amount
  of prior work you don't want to redo.

The repo is public (github.com/LoriGH25/FlukeReader_Python) and intended to be useful to other Fluke camera owners, so all code, comments, docstrings, and commit messages must be in **English** even though the maintainer communicates in Italian.

Do not push to GitHub — the user pushes manually.

## Commands

```bash
# Editable install with dev dependencies (pytest, black, flake8, mypy)
pip install -e ".[dev]"

# Run the test suite
pytest

# Run a single test
pytest tests/test_reader.py::test_read_is2_file_not_found

# Format / lint / type-check (configured in pyproject.toml)
black .
flake8
mypy fluke_thermal_reader

# Build sdist + wheel and validate with twine (see scripts/build.py, or scripts/publish_to_pypi.py --dry-run)
python scripts/build.py
```

`.github/workflows/ci.yml` runs `pytest` on pushes/PRs across Python 3.8-3.12.

## Sample data (`IS2ref/`)

`IS2ref/` contains real `.IS2` sample files from multiple camera models, several paired with a `.txt` file exported from Fluke SmartView ("Tutte le temperature in °C" — a tab-separated, UTF-16-encoded grid of ground-truth per-pixel temperatures; a leading `~` on a value flags a pixel SmartView itself considers approximate/out-of-range). These pairs are the ground truth for validating parser correctness — `tests/test_reader.py::test_read_is2_matches_smartview_ground_truth` compares `read_is2(file)["data"]` against the matching `.txt` grid (mean-abs-error tolerance, per file, in `GROUND_TRUTH_MEAN_TOLERANCE_C`). When changing temperature-conversion logic, run this suite and check the printed mean error rather than trusting that a change merely "doesn't throw" — this is exactly how the two bugs below were caught (both looked like successful parses with plausible-looking numbers).

`IS3ref/` (when present — it's large, ~225 MB, and not guaranteed to be in every checkout) contains one `.is3` sample paired with a `.mat` (MATLAB v7.3/HDF5) export: `T_matrix`, shape `(frame_count, height, width)` `uint16`, with `Tmin`/`Tmax` root attrs for the same linear scaling `utilities.scale_uint16_to_temperature` already implements. This is the ground truth used (unsuccessfully so far) to try to crack the `V_FLUKE/HUFF` thermal codec — see `docs/is3_video_codec_notes.md`.

## Architecture

### Single dict-based API

`read_is2(path)` / `IS2Parser` (`reader.py`, `parsers.py`) is the one real path. It returns a plain `dict` (fields like `data`, `size`, `CameraModel`, `Emissivity`, `BackgroundTemp`, ...) as documented in `README.md`. `FlukeReader.read_file()` (`reader.py`) is a thin wrapper that returns this same dict; `cli.py` consumes it directly. (There used to be a second, unused dataclass-based surface in `models.py` that `cli.py` was incorrectly written against — it's been removed; don't reintroduce a parallel object API without wiring it all the way through.)

### Camera profile registry (`camera_profiles.py`)

Per-model quirks (file names inside the ZIP, byte layouts, thermal payload location, dimensions, calibration handling) are centralized in `CAMERA_PROFILES`, keyed by canonical model name. `get_camera_profile()` resolves a profile from the detected model string, falling back to a generic "classic" profile (`_profile_ir_data`, IR.data + ImageProperties.json + Latin-1 layout at bytes 97:103) for unknown models that follow the same layout as Ti300/Ti480P.

**To add support for a new camera model**, add one entry to `CAMERA_PROFILES` (dict key order = detection order, so more specific model names must precede more generic ones) rather than adding conditionals elsewhere in the parser. `detect_model_from_camera_info()` and `get_camera_profile()` are the two functions that consume the registry. When a model's dimensions are known and fixed (`KEY_THERMAL_DIMENSIONS`), dimension-resolution code prefers that over guessing from JPG filenames or file-length heuristics — those guesses exist only for models without a profile entry, and are inherently less reliable (see the dimension-fallback note below).

### `.is2` parse pipeline (`IS2Parser.parse` in `parsers.py`)

An `.is2` file is a ZIP archive extracted to a temp dir (`temp_fluke_reader/`, cleaned up in a `finally`). Parsing runs as an ordered sequence of `_read_*` steps that each mutate a shared `ir` dict: detect camera model → resolve profile → camera info → image properties (JSON metadata) → calibration data → IR image info (emissivity/background/transmission) → IR thermal data → thumbnail → photo.

Two mutually exclusive thermal payload formats exist, selected by which file is present in the ZIP:
- **`Images/Main/IR.data`** — raw `uint16` array, with a header of `width` or `height` samples to skip (profile-dependent) before the `width*height` payload, read in `_read_ir_data_from_ir_data`. If the declared size doesn't exactly fit the file length (`offset + w*h == len(d)`), the code searches known candidates (profile fixed dims first) for an exact fit rather than silently truncating — this is what fixed a Ti300 sample whose dimensions used to be guessed from the wrong JPG (a bundled full-res visible-light photo, not the IR-registered one) and came out as `[320, 233]` instead of the correct `[320, 240]`.
- **`CalTempDataRex.gpbenc`** — tried as three format strategies from most to least specific, since this file encodes the frame differently on different models: (1) an exact-length-delimited raw `uint16` blob (`_extract_thermal_from_caltempdatarex`), (2) a real protobuf message with an unpacked repeated varint field — only tried for profiles that set `KEY_CALTEMPDATAREX_FORMAT = "varint_protobuf"` (currently TiS75+ and PTi120; do **not** try this generically, a raw uint16 blob can coincidentally "decode" this way on smooth image data and produce garbage), and (3) a last-resort guess from the file's trailing bytes. See `_read_ir_data_from_caltempdatarex` for the dispatch order and why it matters. **TiS75+ used strategy (3) until a ground-truth export revealed it was silently reading garbage** (60-77°C mean error despite "plausible-looking" min/max) — it's actually the same varint-protobuf format as PTi120, just not flagged as such originally, because nobody had a reference export to notice the extracted pixels didn't correlate with reality. When adding a new model here, treat "produces a plausible-looking image" as unverified until checked against a real ground-truth export — it is not the same as "produces the correct image." Within the varint format, only the exact value `-1` (protobuf `int64`, decoded as `2**64-1` unsigned) is the invalid-pixel sentinel — treating *every* negative value as invalid (an earlier bug) silently discarded ~88% of a real TiS75+ frame as NaN, because most legitimate readings there are negative (below the frame's zero-count reference).

### Temperature conversion has two independent paths

1. **Calibration LUT** (`_read_calibration_data`): scans `CalibrationData.gpbenc` for magic bytes `(74, 25, 13)` marking quadratic calibration curve segments (`a`, `b`, `c` + a covered temperature sub-range), and inverts each into a `count -> radiative °C` LUT. **The file can contain more than one complete calibration table back to back** (e.g. a standard `-273..350°C` table and a separate extended-range table up to `~2100°C` for high-temperature scenes) — a new table starts whenever a segment's low end resets to `~-273.1°C`. Each table is kept as a separate candidate in `ir['conversion_candidates']` rather than merged into one dict (merging silently let a later table overwrite an earlier, possibly-correct one for any raw count both covered — this produced errors of 300°C+ on some Ti300 samples before being fixed). `_select_calibration_conversion` picks the right candidate once actual pixel data is available, by converting the image's real raw counts through each candidate and comparing the resulting min/max to the file's own `MinTemp`/`MaxTemp` (from `ImageProperties.json` — these come straight from the camera's onboard-computed stats and are a reliable oracle). The pick is only trusted when it's a clear winner (score at least 2x better than the runner-up); otherwise the code falls back to the last candidate rather than confidently returning the least-bad of several apparently-wrong options — this matters for at least one Ti480P sample, where *no* candidate table's output matches its stated `MinTemp`/`MaxTemp` well and the root cause hasn't been found yet (possibly a `CalibrationData.gpbenc` byte-layout difference on Ti480P vs. Ti300 that the fixed offsets in `_build_calibration_curve_lut` don't account for). If you pick this up, you'll need either a ground-truth `.txt` export for a Ti480P sample or another camera-reported source of truth to make progress. Separately, one Ti300 sample with a small overexposed highlight shows a systematic ~22-23°C underestimate on its ~20 hottest pixels only (mean error over the whole image is still ~1.6°C) — it has only a *single* calibration candidate, so this isn't the multi-table bug; more likely a precision/edge-case issue in the curve segment nearest the file's peak temperature. Not root-caused; tracked via a looser regression tolerance rather than ignored.
2. **Linear fallback** (`utilities.scale_uint16_to_temperature` / `counts_to_temperature_linear`): used when no calibration candidate and no `KEY_FIXED_LINEAR_SCALE` is available — rescales raw counts linearly into a temperature range taken from `TempRangeMin/Max`, file min/max, or a window around `BackgroundTemp`. This is a coarse approximation with no cross-validation against metadata; accuracy work on new/unsupported models should focus on finding real calibration data before falling back to this path. `KEY_FIXED_LINEAR_SCALE` (`camera_profiles.py`) is a per-model escape hatch for cameras with a placeholder/absent calibration curve *and* no usable embedded temperature range: a `(slope, intercept)` pair applied directly (`utilities.counts_to_temperature_fixed_scale`), checked in `_read_ir_data_from_caltempdatarex` before the generic fallback. `intercept` can be a fixed number (PTi120: fit against one SmartView reference export, r=0.9996, ~0.07°C mean residual — a single-sample fit, not derived from the file, so refit if it's off for a different unit/scene) or the sentinel string `"BackgroundTemp"` (TiS75+: slope is stable across 4 reference exports (~0.031, r>0.98 each) but the intercept isn't derivable from anything in the file — `ir['BackgroundTemp']` is the best available per-file anchor, leaving ~0.4-4.4°C residual error across those same 4 files, still far better than the ~60-77°C error before this was fixed). For TiS75+ specifically, the file's `TempRangeMin`/`TempRangeMax`-shaped fields turned out to be a near-constant **configured measurement range** (e.g. `22-95°C` on every sample, not the real scene's temperature) rather than genuine per-file data — don't read `KEY_IR_IMAGE_INFO_TEMP_RANGE` for it, that's what caused the original 60-77°C bug once combined with the wrong extraction strategy above.

Both `_read_image_properties` (JSON) and `_read_ir_image_info` (binary `IRImageInfo.gpbenc`) can set `Emissivity`/`BackgroundTemp`, and the former always runs first and always sets *something* (a real value, or its own hardcoded default when JSON has neither) — so `_read_ir_image_info`'s real per-file reading has to check for "still equals the hardcoded default" as well as "key missing" before it's allowed to override, or a model whose JSON never carries these fields (like TiS75+) permanently gets stuck on the JSON step's placeholder. Keep this in mind if you add a field that has the same two-source pattern.

Camera dimensions are resolved with fallbacks in priority order: metadata (JSON) → camera profile's fixed dimensions (when known) → main JPEG filename (hex-encoded width/height in the smallest-resolution candidate 8-char stem under `Images/Main/*.jpg`, since the visible-light photo is always >= the IR sensor's resolution) → payload-size guessing against known widths validated by exact file-length fit.

### `.is3` container (`is3_parser.py`)

`.is3` is a Matroska (MKV) container, parsed with a small hand-rolled EBML reader in `is3_parser.py`
(kept separate from the `.is2` code path — nothing shared). `IS3Parser.parse()` extracts: the H.264
visible-light track (written out as a raw Annex-B `.h264` elementary stream next to the source file, or
to `output_dir`), the container's `Duration`/`FrameCount`, and camera model info from an attached
`FlukeAttachments.gpbenc` (reuses `camera_profiles.detect_model_from_camera_info`, since the model
string and calibration magic-byte format are the same as `.is2`'s `CameraInfo.gpbenc`/`CalibrationData.gpbenc`).
The thermal track itself (`CodecID` `V_FLUKE/HUFF`) is **not decoded** — the result dict's
`thermal_data` is always `None`, with `thermal_status` explaining why. Don't try to reverse-engineer
this codec without first reading `docs/is3_video_codec_notes.md` — it documents a large amount of
already-ruled-out hypotheses (scan orders, predictors, bit-reading conventions) that would otherwise
get re-tried from scratch.
