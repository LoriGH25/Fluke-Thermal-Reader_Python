"""Read Fluke ``.is2`` thermal images.

An ``.is2`` file is a ZIP archive whose ``*.gpbenc`` members are protobuf messages. No schema
is public: the field numbers used here were reverse-engineered and validated against
per-pixel SmartView exports (see ``docs/is2_format.md``). Two thermal payloads exist:

* ``Images/Main/IR.data`` (Ti300, Ti480P, ...): raw radiometric counts, with the calibration
  curves in ``CalibrationData.gpbenc``. Fully self-describing, so any model using this layout
  is read generically.
* ``CalTempDataRex.gpbenc`` (TiS75+, PTi120): counts relative to an internal reference. Their
  conversion is only partly understood and needs per-model constants (``_REX_CONVERTERS``).
"""

import json
import zlib
from pathlib import Path
from typing import Any, Callable, Optional, Union
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

import numpy as np

from ._common import (
    UnsupportedCameraError,
    calibration_ranges,
    camera_info,
    clock,
    decode_marker,
    display_settings,
    frame_header,
    measurement_parameters,
    parse_xml,
    payload_shape,
    range_limits,
    read_ir_data,
    thermal_region,
)
from ._protobuf import Message, child, first, parse, signed, varint_fields, zigzag

__all__ = ["UnsupportedCameraError", "read_is2"]

_IR_DATA = "Images/Main/IR.data"
_REX = "CalTempDataRex.gpbenc"
_VIDEO_ATTACHMENT = "AttachmentsList/FlukeAttachments.gpbenc"  # in a still saved from a video

# Text properties copied from ImageProperties.json (written by Fluke's desktop software).
# Nothing else is taken from it. Its capture time is garbled (the milliseconds since midnight
# printed as if they were microseconds: 10:57:39 reads 00:00:39), its emissivity is rounded
# to one decimal, and in a still saved from a video its min/max/average/centre are those of
# the first frame of the video until the still is saved again.
_JSON_PROPERTIES = {
    "Title": "IRPROP_THERMAL_IMAGE_TITLE",
    "Comments": "IRPROP_THERMAL_IMAGE_COMMENTS",
    "IRLenses": "IRPROP_THERMAL_IMAGER_IR_LENSES",
    "IRLensesSerial": "IRPROP_THERMAL_IMAGER_IR_LENSES_SN",
}
_STANDARD_MARKERS = {  # Markers/Standard/<name>.gpbenc: (role, shape)
    "Centerpoint": ("center_point", "point"),
    "Centerbox": ("center_box", "box"),
    "Hotpoint": ("hot_point", "point"),
    "Coldpoint": ("cold_point", "point"),
}
_USER_MARKERS = {  # folder of the <id>.gpbenc members: shape
    "Markers/UserDefined/Points": "point",
    "Markers/UserDefined/Polygons": "polygon",
}


def read_is2(file_path: Union[str, Path]) -> dict[str, Any]:
    """Read a Fluke ``.is2`` file.

    Returns a dict with ``data`` (2D ``float64`` array of temperatures in °C, shape
    ``(height, width)``), ``size`` (``[width, height]``), the measurement parameters stored
    in the file (``Emissivity``, ``BackgroundTemp``, ``Transmission``), statistics computed
    from ``data`` (``MinTemp``, ``MaxTemp``, ``AvgTemp``, ``CenterTemp``), when and how the
    picture was taken (``CaptureDateTime``, ``MeasurementRange``, ``Distance``, ...), what
    the camera displayed (``DisplayRange``, ``Palette``, ``BlendLevel``), the ``markers`` and
    ``annotations``, camera identification and the embedded JPEGs as ``bytes``
    (``thumbnail``, ``photo``, with ``ThermalRegion`` telling where the thermal picture lies
    in the photo). The README lists every key. Keys whose value is not present in the file
    are ``None``, except the measurement parameters: a background temperature or transmission
    that is missing reads as 20 °C or 1, and so does an emissivity (0.95) on the TiS75+ and
    PTi120; without one, an ``IR.data`` file is refused.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() != ".is2":
        raise ValueError(f"Unsupported file format: {path.suffix}. Supported formats: .is2")

    try:
        archive = ZipFile(path)
    except NotImplementedError as error:  # a "version needed" that no ZIP has
        raise BadZipFile(f"{path.name}: {error}") from error
    with archive:
        # Cameras and Fluke's software store or deflate their members and encrypt nothing.
        # Anything else is damage, which zipfile reports in half a dozen other ways.
        for entry in archive.infolist():
            if entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED) or entry.flag_bits & 0x61:
                raise BadZipFile(f"{path.name}: damaged entry {entry.filename!r}")
        names = set(archive.namelist())

        def member(name: str) -> bytes:
            return _entry(archive, name) if name in names else b""

        camera, sensor_size = camera_info(member("CameraInfo.gpbenc"))
        image_info = parse(member("Images/Main/IRImageInfo.gpbenc"))
        emissivity, background, transmission = measurement_parameters(image_info)
        header: Message = {}  # the frame's own IRImageInfo, from the first row of IR.data
        calibration_range, palette = None, None

        if _IR_DATA in names:
            if 10 not in image_info:  # it decides the result: never assume one
                raise UnsupportedCameraError("No emissivity in IRImageInfo.gpbenc.")
            ir_data = member(_IR_DATA)
            data, calibration_range = read_ir_data(
                np.frombuffer(ir_data[: len(ir_data) // 2 * 2], dtype="<u2"),
                calibration_ranges(member("CalibrationData.gpbenc")),
                image_info,
                sensor_size,
                emissivity * transmission,  # window assumed at background temperature
                background,
            )
            header = frame_header(ir_data[: 2 * data.shape[1]])
        elif _REX in names:
            data, palette = _read_rex(member(_REX), sensor_size, camera["CameraModel"])
        else:
            raise UnsupportedCameraError(
                f"No thermal payload ({_IR_DATA} or {_REX}) in {path.name}."
            )

        height, width = data.shape
        marker_list = [
            decode_marker(member(f"Markers/Standard/{name}.gpbenc"), role, shape)
            for name, (role, shape) in _STANDARD_MARKERS.items()
            if f"Markers/Standard/{name}.gpbenc" in names
        ]
        for name in sorted(names):
            folder, _, file_name = name.rpartition("/")
            shape = _USER_MARKERS.get(folder)
            if shape and file_name.endswith(".gpbenc"):
                marker_list.append(decode_marker(member(name), "user", shape))
        # The centre point reading is the pixel of the centre marker: ((w-1)//2, (h-1)//2) on
        # the Ti300 and Ti480P, (w//2, h//2) on the TiS75+ and PTi120.
        x, y = next(
            (
                marker["points"][0]
                for marker in marker_list
                if marker["role"] == "center_point"
                and marker["points"]
                and marker["points"][0][0] < width
                and marker["points"][0][1] < height
            ),
            ((width - 1) // 2, (height - 1) // 2),
        )
        # A still saved from a video is the frame as the camera recorded it, header row
        # included, next to an IRImageInfo the desktop software wrote when it saved the still.
        from_video = _VIDEO_ATTACHMENT in names
        settings = display_settings(image_info)
        if 19 in header:
            # The frame's own distance, like its time: IRImageInfo.gpbenc of a still saved
            # from a video repeats the one in the video's attachment.
            settings["Distance"] = display_settings(header)["Distance"]
        photo = _largest_jpeg(archive, "Images/Main/")
        result: dict[str, Any] = dict(
            FileName=path.name,
            **camera,
            data=data,
            size=[width, height],
            Emissivity=emissivity,
            BackgroundTemp=background,
            Transmission=transmission,
            MinTemp=float(np.min(data)),
            MaxTemp=float(np.max(data)),
            AvgTemp=float(np.mean(data)),
            CenterTemp=float(data[y, x]),
            CaptureDateTime=clock(child(header if header or from_video else image_info, 3)),
            SavedDateTime=clock(child(image_info, 3)) if from_video else None,
            VideoFrameIndex=zigzag(first(header, 1, 0, int)) if from_video and header else None,
            **range_limits(calibration_range),
            **settings,
            PaletteColors=palette,
            markers=marker_list,
            annotations=_annotations(member("Annotations/ImageAnnotations.xml")),
        )
        result.update(_json_properties(member("ImageProperties.json")))
        result["thumbnail"] = _largest_jpeg(archive, "Thumbnails/")
        result["photo"] = photo
        result["VisibleSize"] = _jpeg_size(photo or b"")
        result["ThermalRegion"] = thermal_region(
            member("Images/Main/VLImageInfo.gpbenc"), result["VisibleSize"]
        )
    return result


# --------------------------------------------------------------------------------------
# CalTempDataRex.gpbenc: reference-relative counts
# --------------------------------------------------------------------------------------


def _reference(rex: Message, outer: int, inner: int) -> int:
    """The reference temperature stored in field ``outer.inner``, in the file's own unit."""
    value = first(parse(first(rex, outer, b"", bytes)), inner, None, int)
    if value is None:
        raise UnsupportedCameraError(f"No reference temperature (field {outer}.{inner}) in {_REX}.")
    return signed(value)


def _tis75_to_celsius(counts: np.ndarray, rex: Message, frame: dict[int, np.ndarray]) -> np.ndarray:
    """Field 4.4 is a LUT from absolute counts to tenths of °C; pixel values are relative to
    the counts of an internal reference whose temperature is field 7.27 (hundredths of °C)."""
    lut = frame.get(4)
    if lut is None:
        raise UnsupportedCameraError(f"No temperature table (field 4.4) in {_REX}.")
    reference = _reference(rex, 7, 27) / 10.0
    # Empirical: SmartView's zero sits 50 counts (~1.5 °C) below that reference. Fitted on 4
    # exports of one camera (0.06-0.3 °C mean error); refit if more samples disagree.
    zero = int(np.searchsorted(lut, reference)) - 50
    return lut[np.clip(counts + zero, 0, lut.size - 1)] / 10.0


def _pti120_to_celsius(
    counts: np.ndarray, rex: Message, frame: dict[int, np.ndarray]
) -> np.ndarray:
    """Pixel value 0 is the reference temperature in field 6.18 (hundredths of °C)."""
    reference = _reference(rex, 6, 18) / 100.0
    # Empirical slope, fitted on a single 19-37 °C export (0.07 °C mean error). The file
    # also carries temperature->count LUTs (fields 4.4-4.10) that would be needed far from
    # ambient, but one sample is not enough to pin down how they apply.
    return reference + 0.02534 * counts


_REX_CONVERTERS: dict[str, Callable[[np.ndarray, Message, dict[int, np.ndarray]], np.ndarray]] = {
    "TiS75+": _tis75_to_celsius,
    "PTi120": _pti120_to_celsius,
}


def _read_rex(
    raw: bytes, sensor_size: tuple[int, int], model: Optional[str]
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Temperatures of a ``CalTempDataRex`` payload, and the colours of the palette in use."""
    rex = parse(raw)
    frame = varint_fields(first(rex, 4, b"", bytes))  # 4.11 = pixels, row-major
    counts = frame.get(11)
    if counts is None:
        raise UnsupportedCameraError(f"No thermal frame in {_REX}.")
    convert = _REX_CONVERTERS.get(model or "")
    if convert is None:
        raise UnsupportedCameraError(f"No {_REX} calibration is known for camera model {model!r}.")
    counts = counts.reshape(payload_shape(sensor_size, counts.size, header_rows=0))
    # Field 4.12: the palette the camera was displaying, coldest colour first, as 0xAARRGGBB.
    colours = frame.get(12)
    palette = None if colours is None else (colours[:, None] >> (16, 8, 0)).astype(np.uint8)
    # Emissivity is not re-applied: these conversions were fitted against SmartView exports
    # taken with the emissivity stored in the file (0.85-0.95).
    return convert(counts, rex, frame), palette


# --------------------------------------------------------------------------------------
# Notes, properties and pictures
# --------------------------------------------------------------------------------------


def _annotations(raw: bytes) -> list[dict[str, Any]]:
    """Notes entered on the camera (``Annotations/ImageAnnotations.xml``)."""
    return [
        {
            "category": category.get("name"),
            "type": category.get("type"),
            "text": item.text or "",
            "checked": item.get("checked") == "true",
        }
        for category in parse_xml(raw).iter("anncat")
        for item in category.findall("it")
    ]


def _json_properties(raw: bytes) -> dict[str, Optional[str]]:
    try:
        properties = json.loads(raw)  # bytes: json detects UTF-8/16/32, with or without BOM
    except (ValueError, RecursionError):  # absent or malformed: the file is optional
        properties = {}
    if not isinstance(properties, dict):
        properties = {}
    return {
        key: None if properties.get(name) is None else str(properties[name]).strip('"')
        for key, name in _JSON_PROPERTIES.items()
    }


def _jpeg_size(jpeg: bytes) -> Optional[list[int]]:
    """``[width, height]`` of a JPEG, read from its start-of-frame segment."""
    pos = 2
    while pos + 9 <= len(jpeg) and jpeg[pos] == 0xFF:
        marker = jpeg[pos + 1]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return [int.from_bytes(jpeg[pos + n : pos + n + 2], "big") for n in (7, 5)]
        pos += 2 + int.from_bytes(jpeg[pos + 2 : pos + 4], "big")
    return None


def _entry(archive: ZipFile, entry: Union[str, ZipInfo]) -> bytes:
    """The content of a member. A deflate stream that cannot be inflated is damage like a
    wrong CRC, which zipfile itself reports as ``BadZipFile``."""
    try:
        return archive.read(entry)
    except zlib.error as error:
        raise BadZipFile(f"Damaged entry in the archive: {error}") from error


def _largest_jpeg(archive: ZipFile, prefix: str) -> Optional[bytes]:
    """The largest JPEG under ``prefix`` (the full-resolution visible-light photo, for
    ``Images/Main/``), or ``None``."""
    jpegs = [
        info
        for info in archive.infolist()
        if info.filename.startswith(prefix) and info.filename.lower().endswith(".jpg")
    ]
    return _entry(archive, max(jpegs, key=lambda info: info.file_size)) if jpegs else None
