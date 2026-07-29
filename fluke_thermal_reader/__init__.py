"""
Fluke Thermal Reader - Python library for reading Fluke thermal files.

.is2 (still images) is fully supported. .is3 (video) is partially supported:
the visible-light H.264 track and camera/calibration metadata are extracted,
but the thermal video track uses an undocumented, proprietary codec
('V_FLUKE/HUFF') that has not been reverse-engineered yet — see
docs/is3_video_codec_notes.md and read_is3()'s docstring.

This library allows you to read and analyze thermal files generated
by Fluke measurement devices.

Package name: fluke-thermal-reader
Module name: fluke_thermal_reader

Main usage:
    import fluke_thermal_reader

    # Load a thermal .is2 file
    data = fluke_thermal_reader.read_is2("thermal_image.is2")

    # Access the data
    temperature_data = data['data']

    # Load a .is3 video (visible-light track + metadata only, see above)
    video = fluke_thermal_reader.read_is3("thermal_video.is3")
"""

__version__ = "0.3.0"
__author__ = "Lorenzo Ghidini"
__email__ = "lorigh46@gmail.com"

from .reader import read_is2, read_is3, FlukeReader
from .parsers import IS2Parser
from .is3_parser import IS3Parser
from .camera_profiles import UnsupportedCameraError

__all__ = [
    "read_is2",
    "read_is3",
    "FlukeReader",
    "IS2Parser",
    "IS3Parser",
    "UnsupportedCameraError",
]
