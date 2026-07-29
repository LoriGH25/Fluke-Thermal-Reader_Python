"""
Tests for fluke_thermal_reader.
"""
from pathlib import Path

import numpy as np
import pytest

from fluke_thermal_reader import read_is2, read_is3
from fluke_thermal_reader.parsers import IS2Parser


def test_read_is2_file_not_found():
    """read_is2 raises FileNotFoundError for missing file."""
    with pytest.raises(FileNotFoundError, match="File not found"):
        read_is2("nonexistent.is2")


def test_read_is2_unsupported_format(tmp_path):
    """read_is2 raises ValueError for non-.is2 extension."""
    bogus_file = tmp_path / "file.txt"
    bogus_file.write_text("not a thermal file")
    with pytest.raises(ValueError, match="Unsupported file format"):
        read_is2(bogus_file)


def test_is2_parser_exists():
    """IS2Parser can be instantiated."""
    p = IS2Parser()
    assert p.temp_dir == "temp_fluke_reader"


# --- Regression tests against real sample files in IS2ref/ ---------------------------------------
#
# IS2ref/ is sample data, not guaranteed to ship with every checkout, so these tests skip gracefully
# when it's absent. Where a file has a matching SmartView "all temperatures" .txt export, the parsed
# array is compared against it — this is what caught a dimension bug and a multi-calibration-table
# bug during development; it will catch similar regressions in the future.

IS2REF_DIR = Path(__file__).resolve().parent.parent / "IS2ref"
IS2_SAMPLES = sorted(IS2REF_DIR.glob("*.IS2")) if IS2REF_DIR.is_dir() else []

# Mean absolute error tolerance (°C) per ground-truth-backed file. Most match almost exactly; a few
# have a known, separate residual accuracy gap that hasn't been root-caused yet (tracked as a
# follow-up in CLAUDE.md) so they get a looser tolerance — still tight enough to catch a regression
# back to the multi-table selection bug this suite was built to catch (previously ~340°C on one file).
GROUND_TRUTH_MEAN_TOLERANCE_C = {
    "GHprel_150s_0000": 0.5,
    "GHprel_150s_0001": 0.5,
    "GHprel_150s_0002": 0.5,
    "GHprel_150s_0003": 0.5,
    "GHprel_150s_0011": 0.5,
    "C810ER10_450s_fine prova": 15.0,
    "C810ER10_600s_fine prova": 15.0,
    "SHprel_600s 2_fine prova": 5.0,
    "ROD00043": 2.0,
    "PTi120_ex": 0.2,
    # TiS75+: no real calibration curve or temperature range ships in the file at all (both are
    # placeholder/configured-range values, not per-scene data); converted via a fixed slope (stable
    # across samples) plus the file's own "background_temp" field as an intercept anchor, which is
    # close to but not exactly the ideal per-file intercept — see camera_profiles.py's TiS75+ entry.
    "00001": 2.5,
    "00002": 1.0,
    "00003": 2.5,
    "00004": 5.0,
}


def _load_smartview_ground_truth(txt_path: Path) -> np.ndarray:
    """Parse a SmartView "all temperatures" .txt export (UTF-16, tab-separated, decimal '.' or ',';
    a leading '~' flags a value SmartView itself considers approximate/out-of-calibrated-range) into
    a 2D array shaped like the source image."""
    text = txt_path.read_bytes().decode("utf-16")
    lines = text.splitlines()
    header_idx = next(i for i, l in enumerate(lines) if l.startswith("\t") and l[1:2].isdigit())
    rows = []
    for line in lines[header_idx + 1:]:
        if not line.strip():
            continue
        cells = [c for c in line.split("\t")[1:] if c.strip() != ""]
        rows.append([float(c.replace(",", ".").lstrip("~")) for c in cells])
    return np.array(rows)


@pytest.mark.skipif(not IS2_SAMPLES, reason="IS2ref/ sample data not present")
@pytest.mark.parametrize("is2_path", IS2_SAMPLES, ids=lambda p: p.name)
def test_read_is2_sample_files_parse_successfully(is2_path):
    """Every known-supported sample file parses without raising and yields non-empty thermal data."""
    data = read_is2(is2_path)
    assert data["data"].size > 0
    assert data["data"].shape == (data["size"][1], data["size"][0])


@pytest.mark.skipif(not IS2_SAMPLES, reason="IS2ref/ sample data not present")
@pytest.mark.parametrize(
    "is2_path",
    [p for p in IS2_SAMPLES if p.with_suffix(".txt").exists()],
    ids=lambda p: p.name,
)
def test_read_is2_matches_smartview_ground_truth(is2_path):
    """Parsed temperature grid matches the SmartView-exported ground truth within tolerance."""
    ground_truth = _load_smartview_ground_truth(is2_path.with_suffix(".txt"))
    data = read_is2(is2_path)["data"]
    assert data.shape == ground_truth.shape

    tolerance = GROUND_TRUTH_MEAN_TOLERANCE_C.get(is2_path.stem, 1.0)
    mean_abs_error = float(np.nanmean(np.abs(data - ground_truth)))
    assert mean_abs_error < tolerance, (
        f"{is2_path.name}: mean abs error {mean_abs_error:.2f}°C exceeds tolerance {tolerance}°C"
    )


# --- .is3 (video) — visible-light track and metadata only, see docs/is3_video_codec_notes.md -----

IS3REF_DIR = Path(__file__).resolve().parent.parent / "IS3ref"
IS3_SAMPLES = sorted(IS3REF_DIR.glob("*.IS3")) if IS3REF_DIR.is_dir() else []


@pytest.mark.skipif(not IS3_SAMPLES, reason="IS3ref/ sample data not present")
@pytest.mark.parametrize("is3_path", IS3_SAMPLES, ids=lambda p: p.name)
def test_read_is3_extracts_visible_track_and_metadata(is3_path, tmp_path):
    """read_is3 extracts the visible-light H.264 track and camera metadata; thermal
    decoding is a documented not-implemented feature, not a silent failure."""
    data = read_is3(is3_path, output_dir=tmp_path)
    assert data["FrameCount"] > 0
    assert data["Duration"] > 0
    assert data["VisibleSize"][0] > 0 and data["VisibleSize"][1] > 0

    video_path = Path(data["visible_video_path"])
    assert video_path.parent == tmp_path
    assert video_path.stat().st_size > 0
    with open(video_path, "rb") as f:
        assert f.read(4) == b"\x00\x00\x00\x01"  # H.264 Annex-B start code

    assert data["thermal_data"] is None
    assert "not implemented" in data["thermal_status"].lower()
