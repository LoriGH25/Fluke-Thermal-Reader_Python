"""Command-line interface: ``fluke_thermal_reader FILE [--export-csv OUT]``."""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from zipfile import BadZipFile

import numpy as np

from . import __version__, read_is2, read_is3


def _time(moment: Optional[datetime]) -> str:
    return moment.isoformat(" ", "milliseconds") if moment else "unknown"


def _size(size: Optional[list[int]]) -> str:
    return "{} x {}".format(*size) if size else "unknown"


def _describe(data: dict[str, Any]) -> list[str]:
    lines = [f"File: {data['FileName']}"]
    camera = " ".join(filter(None, (data.get("CameraManufacturer"), data.get("CameraModel"))))
    lines.append(f"Camera: {camera or 'unknown'} (serial {data.get('CameraSerial') or 'unknown'})")
    if data.get("data") is None:  # .is3
        rate, duration = data["FrameRate"], data["Duration"]
        lines += [
            f"Recorded: {_time(data['StartDateTime'])} to {_time(data['EndDateTime'])}",
            f"Duration: {'unknown' if duration is None else f'{duration:.1f} s'}, "
            f"{data['FrameCount']} frames"
            + (f", {rate:.2f} frames/s by the camera's clock" if rate else ""),
            f"Visible-light video: {_size(data['VisibleSize'])} -> "
            f"{data['visible_video_path'] or 'not written'}",
            f"Thermal frames: {_size(data['size'])}, emissivity {data['Emissivity']:.3g} "
            "(read them with read_is3_frames)",
        ]
        if data["AudioCodecID"]:
            lines.append(f"Audio: {data['AudioCodecID']} -> {data['audio_path'] or 'not written'}")
    else:
        lines += [
            f"Captured: {_time(data['CaptureDateTime'])}",
            f"Size: {_size(data['size'])}",
            f"Emissivity: {data['Emissivity']:.3g}, transmission: {data['Transmission']:.3g}, "
            f"background: {data['BackgroundTemp']:.1f} °C",
            f"Temperature: min {data['MinTemp']:.1f} °C, max {data['MaxTemp']:.1f} °C, "
            f"average {data['AvgTemp']:.1f} °C, center {data['CenterTemp']:.1f} °C",
        ]
    return lines


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fluke_thermal_reader",
        description="Read Fluke thermal files (.is2 images, .is3 videos).",
    )
    parser.add_argument("file", type=Path, help="path to a .is2 or .is3 file")
    parser.add_argument(
        "--export-csv", type=Path, metavar="OUT", help="write the .is2 temperature grid (°C) as CSV"
    )
    parser.add_argument("--version", action="version", version=__version__)
    # Accepted for backward compatibility: everything they used to select is always printed.
    parser.add_argument("--info", "--stats", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    suffix = args.file.suffix.lower()
    try:
        if suffix not in (".is2", ".is3"):
            raise ValueError(f"Unsupported file format: {args.file.suffix}. Supported: .is2, .is3")
        if suffix == ".is3" and args.export_csv:  # before the video's tracks are written
            raise ValueError("Only .is2 images can be exported (videos: use read_is3_frames).")
        data = (read_is3 if suffix == ".is3" else read_is2)(args.file)
        print("\n".join(_describe(data)))
        if args.export_csv:
            np.savetxt(args.export_csv, data["data"], fmt="%.2f", delimiter=",")
            print(f"Temperatures written to {args.export_csv}")
    except (OSError, ValueError, BadZipFile) as error:  # the last: a damaged .is2
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
