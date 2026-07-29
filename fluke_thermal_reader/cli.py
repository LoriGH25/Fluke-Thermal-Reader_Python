"""Command-line interface for FlukeReader."""

import argparse
import sys
import numpy as np
from .reader import FlukeReader


def main():
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        description="Fluke thermal file reader (.is2 and .is3)"
    )

    parser.add_argument(
        "file_path",
        help="Path to the thermal file to read"
    )

    parser.add_argument(
        "--info",
        action="store_true",
        help="Show thermographic data information"
    )

    parser.add_argument(
        "--export-csv",
        type=str,
        help="Export temperature data to CSV file"
    )

    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show temperature statistics"
    )

    args = parser.parse_args()

    try:
        reader = FlukeReader()
        data = reader.read_file(args.file_path)
        is_video = data.get("data") is None and "thermal_status" in data

        if args.info:
            print_video_info(data) if is_video else print_info(data)

        if args.stats:
            if is_video:
                print("Temperature statistics are not available for .is3 files:")
                print(f"  {data['thermal_status']}")
            else:
                print_stats(data)

        if args.export_csv:
            if is_video:
                print("Cannot export temperature data: " + data["thermal_status"], file=sys.stderr)
                sys.exit(1)
            export_to_csv(data, args.export_csv)
            print(f"Data exported to: {args.export_csv}")

        if not any([args.info, args.stats, args.export_csv]):
            if is_video:
                print_video_info(data)
            else:
                thermal_data = data["data"]
                print(f"File loaded successfully: {args.file_path}")
                print(f"Image size: {tuple(data.get('size', thermal_data.shape[::-1]))}")
                print(f"Average temperature: {float(np.nanmean(thermal_data)):.2f}°C")

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def print_info(data):
    """Print thermographic data information."""
    print("\n=== THERMOGRAPHIC INFORMATION ===")
    print(f"Camera model: {data.get('CameraModel', 'Unknown')}")
    if data.get("CameraSerial"):
        print(f"Serial: {data['CameraSerial']}")
    print(f"Image size: {tuple(data.get('size', ()))}")
    print(f"Capture date: {data.get('CaptureDateTime') or 'N/A'}")
    print(f"Emissivity: {data.get('Emissivity')}")
    print(f"Transmission: {data.get('Transmission')}")
    print(f"Background temperature: {data.get('BackgroundTemp')}°C")


def print_video_info(data):
    """Print .is3 video information."""
    print("\n=== THERMAL VIDEO INFORMATION ===")
    print(f"Camera model: {data.get('CameraModel', 'Unknown')}")
    print(f"Duration: {data.get('Duration')}s")
    print(f"Frame count: {data.get('FrameCount')}")
    print(f"Visible-light video size: {tuple(data.get('VisibleSize', ()))}")
    print(f"Thermal track size: {tuple(data.get('size', ()))}")
    if data.get("visible_video_path"):
        print(f"Visible-light video extracted to: {data['visible_video_path']}")
    print(f"Thermal data: {data.get('thermal_status')}")


def print_stats(data):
    """Print temperature statistics."""
    thermal_data = data["data"]
    temp_min = float(np.nanmin(thermal_data))
    temp_max = float(np.nanmax(thermal_data))
    temp_avg = float(np.nanmean(thermal_data))

    print("\n=== TEMPERATURE STATISTICS ===")
    print(f"Minimum temperature: {temp_min:.2f}°C")
    print(f"Maximum temperature: {temp_max:.2f}°C")
    print(f"Average temperature: {temp_avg:.2f}°C")
    print(f"Temperature range: {temp_max - temp_min:.2f}°C")


def export_to_csv(data, output_path):
    """Export temperature data to CSV format."""
    import csv

    thermal_data = data["data"]

    with open(output_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)

        # Header
        writer.writerow(["X", "Y", "Temperature_C"])

        # Data
        for y in range(thermal_data.shape[0]):
            for x in range(thermal_data.shape[1]):
                writer.writerow([x, y, thermal_data[y, x]])


if __name__ == "__main__":
    main()
