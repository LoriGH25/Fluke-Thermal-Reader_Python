"""Read Fluke thermal imaging files.

``read_is2`` decodes ``.is2`` still images into a temperature array (°C) plus metadata.
``read_is3`` extracts the visible-light track, the audio and the metadata of ``.is3`` videos,
``read_is3_frames`` decodes their thermal frames into temperature arrays, one at a time, and
``read_is3_frame_info`` tells when each frame was recorded and in which measurement range.

    from fluke_thermal_reader import read_is2, read_is3_frames

    image = read_is2("thermal_image.is2")
    image["data"]  # 2D numpy array, °C

    for frame in read_is3_frames("thermal_video.is3"):
        frame.max()  # same kind of array, one per video frame
"""

from .is2 import UnsupportedCameraError, read_is2
from .is3 import read_is3, read_is3_frame_info, read_is3_frames

__version__ = "0.4.0"

__all__ = [
    "read_is2",
    "read_is3",
    "read_is3_frames",
    "read_is3_frame_info",
    "UnsupportedCameraError",
    "__version__",
]
