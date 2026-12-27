"""The command line."""

import numpy as np

from builders import (
    HEIGHT,
    LOW_RANGE,
    TEMPERATURES,
    WIDE,
    WIDTH,
    classic_is2,
    clip,
    is3_video,
    rex_is2,
    wide_is2,
)
from fluke_thermal_reader import read_is2
from fluke_thermal_reader.cli import main


def test_cli_prints_summary_and_exports_csv(tmp_path, capsys):
    path = classic_is2(tmp_path / "a.is2", TEMPERATURES, LOW_RANGE, 0.95, 22.0)
    assert main([str(path), "--export-csv", str(tmp_path / "out.csv")]) == 0
    out = capsys.readouterr().out
    assert "Size: 8 x 6" in out and "Emissivity: 0.95, transmission: 1, background: 22.0" in out
    assert "Captured: unknown" in out
    assert "File: a.is2" in out and "Camera: Fluke TiTest (serial TiTest-123)" in out
    assert main([str(path), "--info"]) == 0 and main([str(path), "--stats"]) == 0  # still accepted
    assert "min -20.0 °C, max 390.0 °C, average 185.0 °C, center 145.7 °C" in out
    np.testing.assert_allclose(
        np.loadtxt(tmp_path / "out.csv", delimiter=","), read_is2(path)["data"], atol=0.005
    )
    assert main([str(tmp_path / "missing.is2")]) == 1
    assert main([str(rex_is2(tmp_path / "b.is2", "TiNew", range(WIDTH * HEIGHT)))]) == 1
    (tmp_path / "cut.is2").write_bytes(path.read_bytes()[:-30])  # a half-copied file
    assert main([str(tmp_path / "cut.is2")]) == 1
    capsys.readouterr()
    assert main([str(wide_is2(tmp_path / "wide.is2"))]) == 0
    assert "Captured: 2026-12-18 10:50:20.135" in capsys.readouterr().out.splitlines()


def test_cli_describes_a_video(tmp_path, capsys):
    frames, attachment, _ = clip()
    sounds = [np.arange(888, dtype="<i2").tobytes()]
    path = tmp_path / "clip.is3"
    is3_video(path, [b"visible"] * 5, frames, attachment, (WIDE, 5), sounds, (8000.0, 1, 16))
    assert main([str(path)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "Recorded: 2018-09-16 23:59:59.900 to 2018-09-17 00:00:01.511" in out
    assert any(line.endswith("5 frames, 2.48 frames/s by the camera's clock") for line in out)
    sound = [line for line in out if line.startswith("Audio: ")]
    assert len(sound) == 1 and sound[0].startswith("Audio: A_PCM/INT/LIT -> ")
    assert sound[0].endswith("clip_audio.wav")
    is3_video(path, [b"visible"] * 5, frames, attachment, (WIDE, 5), sounds, (8000.0, 1, 8))
    assert main([str(path)]) == 0
    assert "Audio: A_PCM/INT/LIT -> not written" in capsys.readouterr().out.splitlines()
    is3_video(path, [b"visible"] * 5, frames, attachment, (WIDE, 5))
    assert main([str(path)]) == 0
    assert "Audio" not in capsys.readouterr().out
    # What the file does not say is not printed as None: no visible frames, no Duration element.
    is3_video(path, [], frames, attachment, (WIDE, 5))
    path.write_bytes(path.read_bytes().replace(b"\x44\x89", b"\x44\x88", 1))
    assert main([str(path)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "Visible-light video: 640 x 480 -> not written" in out
    assert any(line.startswith("Duration: unknown, 5 frames") for line in out)
