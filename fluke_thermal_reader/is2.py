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
import math
import warnings
import zlib
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional, Union
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

import numpy as np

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


class UnsupportedCameraError(ValueError):
    """The file is a valid .is2 or .is3 but its thermal data cannot be decoded."""

    def __init__(self, message: str) -> None:
        super().__init__(
            f"{message} Please open an issue with a sample file at "
            "https://github.com/LoriGH25/Fluke-Thermal-Reader_Python/issues "
            "so support can be added."
        )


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
        emissivity, background, transmission = _measurement_parameters(image_info)
        header: Message = {}  # the frame's own IRImageInfo, from the first row of IR.data
        calibration_range, palette = None, None

        if _IR_DATA in names:
            if 10 not in image_info:  # it decides the result: never assume one
                raise UnsupportedCameraError("No emissivity in IRImageInfo.gpbenc.")
            ir_data = member(_IR_DATA)
            data, calibration_range = _read_ir_data(
                np.frombuffer(ir_data[: len(ir_data) // 2 * 2], dtype="<u2"),
                _ranges(member("CalibrationData.gpbenc")),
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
            _marker(member(f"Markers/Standard/{name}.gpbenc"), role, shape)
            for name, (role, shape) in _STANDARD_MARKERS.items()
            if f"Markers/Standard/{name}.gpbenc" in names
        ]
        for name in sorted(names):
            folder, _, file_name = name.rpartition("/")
            shape = _USER_MARKERS.get(folder)
            if shape and file_name.endswith(".gpbenc"):
                marker_list.append(_marker(member(name), "user", shape))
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


def camera_info(raw: bytes) -> tuple[dict[str, Any], tuple[int, int]]:
    """Decode a ``CameraInfo`` message (also embedded in ``.is3`` attachments) into the
    camera identification keys of the result dict and the detector ``(width, height)``."""
    info = parse(raw)

    def text(number: int) -> Optional[str]:
        value = first(info, number, None, bytes)
        return value.decode("utf-8", "replace") if value else None

    def numbers(number: int) -> list[int]:
        message = child(info, number)
        return [zigzag(first(message, n, 1, int)) for n in (1, 2, 3)]  # 1 is -1: not set

    serial = text(23)  # "<model>-<serial number>", e.g. "Ti300-12345678"
    model = text(26) or (serial.rpartition("-")[0] if serial else None) or None
    year_month_day = numbers(20)
    try:
        calibrated: Optional[date] = date(*year_month_day)
    except (ValueError, OverflowError):  # -1, -1, -1 on the TiS75+ and PTi120
        calibrated = None
    camera = {
        "CameraManufacturer": text(22),
        "CameraModel": model,
        "CameraSerial": serial,
        "EngineSerial": text(24),
        # Three numbers that read like a version. The one file that also holds a version text
        # (a PTi120, in the EXIF of its screenshot: "V1.0.0...") agrees.
        "FirmwareVersion": ".".join(map(str, numbers(21))) if min(numbers(21)) >= 0 else None,
        "CalibrationDate": calibrated,
    }
    return camera, (zigzag(first(info, 10, 0, int)), zigzag(first(info, 11, 0, int)))


def clock(message: Message) -> Optional[datetime]:
    """Decode a date and time (``IRImageInfo`` field 3: milliseconds since midnight, day,
    month, year), or ``None`` when it is absent or not a date. It is the clock of the device
    that wrote it, as its user set it: no time zone, and not necessarily right."""
    milliseconds, day, month, year = (zigzag(first(message, n, 0, int)) for n in (1, 2, 3, 4))
    try:
        if not 0 <= milliseconds < 86_400_000:
            return None
        return datetime(year, month, day) + timedelta(milliseconds=milliseconds)
    except (ValueError, OverflowError):
        return None


def frame_header(row: bytes) -> Message:
    """The header of a frame: field 1 of its first row, a zero-padded message. It is the
    frame's own ``IRImageInfo`` and must hold the frame counter (1.1) and the measurement
    range flags (1.2); an empty message is returned for a row that is no header."""
    try:
        header = child(parse(row), 1)
        return header if first(header, 1) is not None and first(header, 2) is not None else {}
    except ValueError:
        return {}


def display_settings(image_info: Message) -> dict[str, Any]:
    """What the camera was showing, from an ``IRImageInfo`` message."""
    display = child(image_info, 14)
    low, high = first(display, 6), first(display, 7)
    blend = first(child(image_info, 13), 1, None, int)
    distance = first(child(image_info, 19), 1)
    return {
        # Both ends of the colour scale, in °C. Not set: -273 on the TiS75+ and PTi120, and
        # -273.15 or about -104 for two or three frames near some changes of range in a video.
        "DisplayRange": None if low is None or high is None or low < -100 else [low, high],
        "Palette": first(display, 2, None, int),
        "BlendLevel": None if blend is None else zigzag(blend) / 255,
        # Millimetres in the file; -1 when the camera measured none.
        "Distance": None if distance is None or distance < 0 else round(distance / 1000, 6),
    }


def thermal_region(vl_image_info: bytes, picture: Optional[list[int]]) -> Optional[list[int]]:
    """Where the thermal picture lies in a visible picture of ``picture`` pixels (``[width,
    height]``), as ``[left, top, right, bottom]``. ``VLImageInfo`` gives the size of the full
    visible picture (fields 1, 2) and, in those pixels, the corner (15, 16) and the size (17,
    18) of the part the thermal picture covers. In a video it is the camera's nominal
    rectangle, without parallax correction; a still taken by the camera holds the one it
    used for that shot."""
    info = parse(vl_image_info)
    full_w, full_h, left, top, wide, high = (
        zigzag(first(info, n, 0, int)) for n in (1, 2, 15, 16, 17, 18)
    )
    if not picture or min(*picture, full_w, full_h, wide, high) <= 0 or min(left, top) < 0:
        return None
    x, y = picture[0] / full_w, picture[1] / full_h
    return [round(left * x), round(top * y), round((left + wide) * x), round((top + high) * y)]


def _measurement_parameters(image_info: Message) -> tuple[float, float, float]:
    """(emissivity, background temperature in °C, transmission) from ``IRImageInfo``."""

    def fraction(value: float) -> float:  # newer models store percent (95.0), older a fraction
        return round(value / 100.0 if value > 1.0 else value, 6)  # also drops float32 noise

    return (
        fraction(first(image_info, 10, 0.95)),
        float(first(image_info, 11, 20.0)),
        fraction(first(image_info, 12, 1.0)),
    )


def _shape(sensor_size: tuple[int, int], samples: int, header_rows: int) -> tuple[int, int]:
    """(height, width) of a payload of ``samples`` values preceded by ``header_rows`` rows."""
    width, height = sensor_size
    if width > 0 and width * (height + header_rows) == samples:
        return height, width
    # CameraInfo did not help (unknown layout): assume a 4:3 detector and solve
    # width * (0.75 * width + header_rows) == samples.
    width = round((math.sqrt(header_rows**2 + 3 * samples) - header_rows) / 1.5)
    height = width * 3 // 4
    if width > 0 and width % 4 == 0 and width * (height + header_rows) == samples:
        return height, width
    raise UnsupportedCameraError(f"Cannot determine the image size of a {samples}-sample payload.")


# --------------------------------------------------------------------------------------
# Markers and annotations
# --------------------------------------------------------------------------------------

_STANDARD_MARKERS = {  # Markers/Standard/<name>.gpbenc: (role, shape), in the order of _SLOTS
    "Centerpoint": ("center_point", "point"),
    "Centerbox": ("center_box", "box"),
    "Hotpoint": ("hot_point", "point"),
    "Coldpoint": ("cold_point", "point"),
}
_USER_MARKERS = {  # folder of the <id>.gpbenc members: shape
    "Markers/UserDefined/Points": "point",
    "Markers/UserDefined/Polygons": "polygon",
}
_SLOTS = {1: "center_point", 2: "center_box", 3: "hot_point", 4: "cold_point"}  # 5 and up: user
_SHAPES = {1: "point", 3: "box", 5: "polygon"}


def markers(raw: bytes) -> list[dict[str, Any]]:
    """Decode the marker list of an ``.is3`` attachment (its field 2). Each field is a slot
    (see ``_SLOTS``) holding one field whose number is the marker's shape."""
    return [
        _marker(marker, _SLOTS.get(slot, "user"), _SHAPES[shape])
        for slot, wrappers in parse(raw).items()
        for wrapper in wrappers
        for shape, values in parse(wrapper).items()
        if shape in _SHAPES
        for marker in values
    ]


def _marker(raw: bytes, role: str, shape: str) -> dict[str, Any]:
    """Decode one marker. Positions are messages ``{1: x, 2: y}`` in detector pixels: field
    1 of a point, fields 1 and 2 of a box (opposite corners, both inside it), every field 1
    of a polygon (its vertices). The next field holds the properties."""
    message = parse(raw)
    properties = child(message, 3 if shape == "box" else 2)
    points = [
        [zigzag(first(position, 1, 1, int)), zigzag(first(position, 2, 1, int))]
        for position in map(parse, message.get(1, []) + message.get(2, []) * (shape == "box"))
    ]
    emissivity = first(properties, 8)
    options = _xml(first(properties, 11, b"", bytes)).iter("ConfigDataItem")
    return {
        "role": role,  # the name is no identifier: the desktop software translates it
        "shape": shape,
        "name": first(properties, 2, b"", bytes).decode("utf-8", "replace"),
        # (-1, -1) is "not computed": the hot and cold point of a camera that tracks neither.
        "points": points if points and min(map(min, points)) >= 0 else None,
        "visible": bool(first(properties, 3, 0, int)),
        "id": first(properties, 1, b"", bytes).decode("utf-8", "replace") or None,
        "emissivity": None if emissivity is None else round(emissivity, 6),  # drops float32 noise
        "background": first(properties, 9),
        "options": {
            item.findtext("ConfigDataItemKey") or "": item.findtext("ConfigDataItemValue") or ""
            for item in options
        },
    }


def _annotations(raw: bytes) -> list[dict[str, Any]]:
    """Notes entered on the camera (``Annotations/ImageAnnotations.xml``)."""
    return [
        {
            "category": category.get("name"),
            "type": category.get("type"),
            "text": item.text or "",
            "checked": item.get("checked") == "true",
        }
        for category in _xml(raw).iter("anncat")
        for item in category.findall("it")
    ]


def _xml(raw: bytes) -> ElementTree.Element:
    """Root element of an XML text. These texts hold labels and notes, nothing a temperature
    depends on: one that is absent or damaged, or that declares entities (which a parser
    would expand), reads as an empty element instead of being an error."""
    plain = raw.replace(b"\x00", b"")  # so that the test also sees UTF-16
    try:
        if b"<!DOCTYPE" not in plain and b"<!ENTITY" not in plain:
            return ElementTree.fromstring(raw)
    except (ElementTree.ParseError, ValueError, LookupError):
        pass
    return ElementTree.Element("none")


# --------------------------------------------------------------------------------------
# IR.data: radiometric counts + calibration curves
# --------------------------------------------------------------------------------------


class _Range(NamedTuple):
    """One measurement range of the camera (e.g. -20..650 °C) and its calibration curve."""

    number: int  # the varint as stored: 0, 2, 4 for the first, second and third range
    low: float  # SmartView clamps temperatures to [low, high]
    high: float
    segments: list[tuple[float, float, float, float]]  # (t_low, c, b, a), ascending
    calibrated: Optional[list[float]]  # the range proper, inside [low, high]; e.g. -20..650 °C

    def to_counts(self, celsius: float) -> float:
        """Radiometric counts of a blackbody at ``celsius``."""
        _, c, b, a = next((s for s in reversed(self.segments) if celsius >= s[0]), self.segments[0])
        return a * celsius * celsius + b * celsius + c

    def to_celsius(self, counts: np.ndarray) -> np.ndarray:
        """Invert the piecewise curve ``counts = a*T**2 + b*T + c``."""
        celsius = np.full(counts.shape, self.low)
        for t_low, c, b, a in self.segments:
            mask = counts >= a * t_low * t_low + b * t_low + c
            x = counts[mask]
            if a:
                celsius[mask] = (np.sqrt(np.maximum(b * b - 4 * a * (c - x), 0.0)) - b) / (2 * a)
            else:
                celsius[mask] = (x - c) / b
        return np.clip(celsius, self.low, self.high)


def _ranges(calibration: bytes) -> list[_Range]:
    """Measurement ranges stored in ``CalibrationData.gpbenc`` (one message per field 3)."""
    ranges = []
    for raw in parse(calibration).get(3, []):
        table = parse(raw)
        segments = []
        for segment in table.get(9, []):
            t_low, t_high, c, b, a = (
                float(first(parse(segment), number, 0.0)) for number in range(1, 6)
            )
            span = (a * t_high * t_high + b * t_high + c) - (a * t_low * t_low + b * t_low + c)
            if span >= 1.0:  # skips the flat placeholder below -180 °C (1e-9) and -1.0 placeholders
                segments.append((t_low, c, b, a))
        if segments:
            low, high = float(first(table, 5, -273.15)), float(first(table, 6, math.inf))
            calibrated = [first(table, 3), first(table, 4)]
            ranges.append(
                _Range(
                    first(table, 1, 0, int),
                    low,
                    high,
                    sorted(segments),
                    None if None in calibrated else [float(limit) for limit in calibrated],
                )
            )
    return ranges


def frame_range(ranges: list[_Range], header: Message) -> Optional[_Range]:
    """The measurement range a frame was captured in: field 1.2 of its header is 511 minus
    the number of the range."""
    flags = first(header, 2, None, int)
    return next((r for r in ranges if flags is not None and r.number == 511 - flags), None)


def range_limits(calibration_range: Optional[_Range]) -> dict[str, Optional[list[float]]]:
    """The result keys that describe a measurement range."""
    if calibration_range is None:
        return {"MeasurementRange": None, "RangeLimits": None}
    calibrated = calibration_range.calibrated
    return {
        "MeasurementRange": None if calibrated is None else list(calibrated),  # the caller's own
        "RangeLimits": [calibration_range.low, calibration_range.high],
    }


def _read_ir_data(
    samples: np.ndarray,
    ranges: list[_Range],
    image_info: Message,
    sensor_size: tuple[int, int],
    emissivity: float,
    background: float,
) -> tuple[np.ndarray, _Range]:
    """Temperatures of an ``IR.data`` payload, given as its little-endian ``uint16`` samples
    (the header row first), and the one of the camera's measurement ``ranges`` (see
    ``_ranges``) it was taken in."""
    height, width = _shape(sensor_size, samples.size, header_rows=1)
    header, counts = samples[:width].tobytes(), samples[width:].reshape(height, width)

    if not ranges:
        raise UnsupportedCameraError("No calibration curve in CalibrationData.gpbenc.")
    emissivity = min(max(emissivity, 1e-6), 1.0)

    def convert(calibration_range: _Range) -> np.ndarray:
        # Emissivity is corrected in the count (radiance) domain, as SmartView does: the
        # sensor sees e*S(object) + (1-e)*S(background). SmartView works in whole counts:
        # without the two roundings a quarter of the pixels miss its export by up to 0.27 °C.
        # `emissivity` is the effective one (emissivity * transmission); the transmission
        # part is unverified, every IR.data reference sample has transmission == 1.
        reflected = (1.0 - emissivity) * np.round(calibration_range.to_counts(background))

        def celsius(seen: np.ndarray) -> np.ndarray:
            return calibration_range.to_celsius(np.round((seen - reflected) / emissivity))

        # Every step works on one pixel at a time, so a picture whose counts span fewer values
        # than it has pixels (nearly every one) is converted once per value: same numbers, 1 ms
        # instead of 23 for 640x480.
        if counts.size:
            lowest, highest = int(counts.min()), int(counts.max())
            if highest - lowest < counts.size:
                by_count = np.empty(highest + 1)  # not set below `lowest`, and not read there
                by_count[lowest:] = celsius(np.arange(lowest, highest + 1))
                temperatures = np.empty(counts.shape)
                # Some rows at a time: the index that NumPy needs, four times the size of the
                # counts, then stays in the processor's cache.
                for row in range(0, height, 32):
                    index = counts[row : row + 32].astype(np.intp)
                    temperatures[row : row + 32] = by_count[index]
                return temperatures
        return celsius(counts)

    if len(ranges) == 1:
        return convert(ranges[0]), ranges[0]

    # Several ranges: the first row of IR.data is a zero-padded protobuf message whose
    # field 1 tells which one the frame was captured in.
    calibration_range = frame_range(ranges, child(parse(header), 1))
    if calibration_range is not None:
        return convert(calibration_range), calibration_range

    # Unknown header: keep the range that best reproduces the colour scale the camera
    # displayed (IRImageInfo 14.6 / 14.7), which follows the picture's minimum and maximum.
    display = display_settings(image_info)["DisplayRange"]
    if display is None:
        raise UnsupportedCameraError("Cannot tell which measurement range the image was taken in.")
    low, high = display
    warnings.warn(
        "Measurement range not identified in IR.data; guessed from the display range. "
        "Please report this file so the format can be confirmed.",
        stacklevel=3,
    )
    images = ((convert(calibration_range), calibration_range) for calibration_range in ranges)
    return min(images, key=lambda t: abs(float(t[0].min()) - low) + abs(float(t[0].max()) - high))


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
    counts = counts.reshape(_shape(sensor_size, counts.size, header_rows=0))
    # Field 4.12: the palette the camera was displaying, coldest colour first, as 0xAARRGGBB.
    colours = frame.get(12)
    palette = None if colours is None else (colours[:, None] >> (16, 8, 0)).astype(np.uint8)
    # Emissivity is not re-applied: these conversions were fitted against SmartView exports
    # taken with the emissivity stored in the file (0.85-0.95).
    return convert(counts, rex, frame), palette


# --------------------------------------------------------------------------------------
# Metadata and pictures
# --------------------------------------------------------------------------------------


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
