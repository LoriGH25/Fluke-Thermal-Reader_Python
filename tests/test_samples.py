"""Real files against reference exports: SmartView's per-pixel export for a still, a per-frame
``.mat`` for a video. The samples are not distributed with the repository, so these tests skip
when they are absent."""

from datetime import date, datetime
from pathlib import Path

import numpy as np
import pytest

from fluke_thermal_reader import read_is2, read_is3, read_is3_frame_info, read_is3_frames
from fluke_thermal_reader.is2 import _REX_CONVERTERS

ROOT = Path(__file__).resolve().parent.parent
# samples/is2/<camera model>/<name>.IS2 (+ <name>.txt or .csv SmartView export), samples/is3/*.IS3
SAMPLES = sorted(p for p in (ROOT / "samples").rglob("*") if p.is_file())
IS2_SAMPLES = [p for p in SAMPLES if p.suffix.lower() == ".is2"]
IS3_SAMPLES = [p for p in SAMPLES if p.suffix.lower() == ".is3"]

# SmartView's export is rounded to 0.1 °C. IR.data models reproduce it: every pixel has to be
# within that rounding. The TiS75+/PTi120 conversions rely on empirical constants (see is2.py):
# these are the mean absolute errors (°C) allowed for their samples.
REX_MEAN_TOLERANCE_C = {"00001": 0.15, "00002": 0.2, "00003": 0.2, "00004": 0.35, "PTi120_ex": 0.15}
REX_DEFAULT_MEAN_TOLERANCE_C, REX_MAX_TOLERANCE_C = 0.35, 1.0


def _load_smartview_export(path: Path) -> np.ndarray:
    """Parse a SmartView "all temperatures" export: UTF-16, one header row and column of pixel
    indices; tab-separated with a decimal comma (.txt) or comma-separated (.csv). A leading '~'
    flags values outside the calibrated range."""
    lines = path.read_bytes().decode("utf-16").splitlines()
    separator = "," if path.suffix.lower() == ".csv" else "\t"
    header = next(
        i for i, line in enumerate(lines) if line.startswith(separator) and line[1:2].isdigit()
    )
    return np.array(
        [
            [
                float(cell.replace(",", ".").lstrip("~"))
                for cell in line.split(separator)[1:]
                if cell.strip()
            ]
            for line in lines[header + 1 :]
            if line.strip()
        ]
    )


@pytest.mark.parametrize("path", IS2_SAMPLES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_sample_matches_smartview(path):
    image = read_is2(path)
    data = image["data"]
    assert data.shape == (image["size"][1], image["size"][0]) and np.isfinite(data).all()
    # What the file says about the picture agrees with the picture.
    assert isinstance(image["CaptureDateTime"], datetime)
    markers = {marker["role"]: marker for marker in image["markers"]}
    x, y = markers["center_point"]["points"][0]
    assert image["CenterTemp"] == data[y, x]
    for role, extreme in (("hot_point", data.max()), ("cold_point", data.min())):
        if markers[role]["points"]:  # not computed by a Ti300 or Ti480P itself
            x, y = markers[role]["points"][0]
            assert data[y, x] == extreme, role
    left, top, right, bottom = image["ThermalRegion"]
    assert 0 <= left < right <= image["VisibleSize"][0]
    assert 0 <= top < bottom <= image["VisibleSize"][1]
    if image["MeasurementRange"]:
        low, high = image["RangeLimits"]
        assert low <= image["MeasurementRange"][0] < image["MeasurementRange"][1] <= high
        assert low <= data.min() and data.max() <= high
    export = next((e for e in map(path.with_suffix, (".txt", ".csv")) if e.exists()), None)
    if export is None:
        pytest.skip("no SmartView export for this sample")
    reference = _load_smartview_export(export)
    # SmartView exports a frame saved from a video (the Ti480P samples) as 480x360 cells: the
    # first values of the 640x480 frame in file order, cut into rows of the wrong length.
    # Comparing in file order covers that case and is the plain comparison for every other file.
    assert reference.size == data.size or reference.shape == (360, 480)
    error = np.abs(data.ravel()[: reference.size] - reference.ravel())
    if image["CameraModel"] in _REX_CONVERTERS:
        assert error.mean() < REX_MEAN_TOLERANCE_C.get(path.stem, REX_DEFAULT_MEAN_TOLERANCE_C)
        assert error.max() < REX_MAX_TOLERANCE_C
    else:
        assert error.max() < 0.051


@pytest.mark.parametrize("path", IS3_SAMPLES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_is3_extracts_visible_track_and_metadata(path, tmp_path):
    video = read_is3(path, output_dir=tmp_path)
    assert video["FrameCount"] > 0 and video["Duration"] > 0
    assert video["VisibleSize"] == [640, 480] and video["CameraModel"]
    stream = Path(video["visible_video_path"])
    assert stream.parent == tmp_path
    assert stream.read_bytes()[:4] == b"\x00\x00\x00\x01"  # H.264 Annex-B start code
    assert video["size"] in ([640, 480], [320, 240]) and 0 < video["Emissivity"] <= 1
    assert video["ThermalRegion"] in ([80, 60, 560, 420], [120, 90, 520, 390])  # Ti480P, Ti300
    assert video["preview"][:2] == b"\xff\xd8" and isinstance(video["CalibrationDate"], date)
    roles = [marker["role"] for marker in video["markers"]]
    assert roles[:4] == ["center_point", "center_box", "hot_point", "cold_point"]
    # The camera's clock, frame by frame: it never goes back, and it tells the real frame rate
    # (the container says 9 frames a second for every video).
    info = list(read_is3_frame_info(path))
    assert [frame["Index"] for frame in info] == list(range(video["FrameCount"]))
    times = [frame["Time"] for frame in info if frame["Time"]]
    assert times == sorted(times) and len(set(times)) == len(times)
    assert (video["StartDateTime"], video["EndDateTime"]) == (times[0], times[-1])
    assert 7.0 < video["FrameRate"] < 9.1
    assert list(read_is3_frame_info(path, -3)) == info[-3:]
    for index in (0, len(info) // 2, len(info) - 1):  # the range in the header is the frame's
        frame, (low, high) = next(read_is3_frames(path, index)), info[index]["RangeLimits"]
        assert low <= frame.min() and frame.max() <= high
        assert info[index]["DisplayRange"][0] < info[index]["DisplayRange"][1]


@pytest.mark.parametrize("path", IS3_SAMPLES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_is3_thermal_frames_match_export(path, tmp_path):
    """Against a per-frame temperature export of the video: a MATLAB v7.3 file with the frames
    as ``T_matrix`` (uint16, scaled linearly between its ``Tmin`` and ``Tmax`` attributes)."""
    h5py = pytest.importorskip("h5py")
    export = path.with_suffix(".mat")
    if not export.exists():
        pytest.skip("no temperature export for this sample")
    with h5py.File(export, "r") as mat:
        reference = mat["T_matrix"]
        low, high = (float(np.ravel(mat.attrs[name])[0]) for name in ("Tmin", "Tmax"))
        count = reference.shape[0]
        assert read_is3(path, output_dir=tmp_path)["FrameCount"] == count
        # A keyframe, its delta frames and the next keyframe; the frames around the change of
        # measurement range of the sample video; then some from all over it.
        picked = [*range(10), 346, 347, *range(250, count, 250), count - 1]
        for index in (i for i in picked if i < count):
            frame = next(read_is3_frames(path, index))
            expected = low + reference[index] * ((high - low) / 65535)
            assert frame.shape == expected.shape
            assert np.abs(frame - expected).max() < 0.02, index  # the export resolves 0.009 °C
