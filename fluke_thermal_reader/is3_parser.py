"""Parse Fluke .is3 thermal video files.

An .is3 file is a Matroska (MKV) container with two video tracks:
  - a standard H.264 track (the visible-light camera), and
  - a track using a proprietary codec ("V_FLUKE/HUFF") carrying the actual
    thermal frames, compressed with an undocumented entropy coder.

Camera/calibration metadata is stored in a "FlukeAttachments.gpbenc" file
attached to the container, in the same magic-byte calibration-curve format
already used by .is2 (see camera_profiles.py / parsers.py).

Decoding the V_FLUKE/HUFF thermal track is NOT implemented: it is a genuine
proprietary, undocumented format with no known public specification or prior
implementation. Reverse-engineering attempts (documented in
docs/is3_video_codec_notes.md) confirmed the per-frame Huffman code table
format with high confidence (a complete, verified prefix code) but could not
determine how decoded values map back to pixels. This module extracts what
*is* solved: the visible-light video track and the camera/calibration
metadata attachment.
"""

import os
import struct
from typing import Any, Dict, List, Optional, Tuple

from .camera_profiles import detect_model_from_camera_info


# -----------------------------------------------------------------------------
# Minimal EBML/Matroska primitives
# -----------------------------------------------------------------------------

def _read_vint(buf: bytes, pos: int, keep_marker: bool = False) -> Tuple[Optional[int], int]:
    """Read an EBML variable-length integer at `pos`. Returns (value, new_pos)."""
    b0 = buf[pos]
    if b0 == 0:
        return None, pos + 1  # reserved "unknown size" marker (extremely long form); treat as unknown
    length = 1
    mask = 0x80
    while not (b0 & mask):
        length += 1
        mask >>= 1
    value = b0 if keep_marker else (b0 & (mask - 1))
    for i in range(1, length):
        value = (value << 8) | buf[pos + i]
    return value, pos + length


def _read_id(buf: bytes, pos: int) -> Tuple[int, int]:
    """Read an EBML element ID (keeps the length-marker bits, per spec) at `pos`."""
    return _read_vint(buf, pos, keep_marker=True)


# Element IDs relevant to what this parser extracts.
_ID_SEGMENT = 0x18538067
_ID_INFO = 0x1549A966
_ID_TIMECODE_SCALE = 0x2AD7B1
_ID_DURATION = 0x4489
_ID_TRACKS = 0x1654AE6B
_ID_TRACK_ENTRY = 0xAE
_ID_TRACK_NUMBER = 0xD7
_ID_CODEC_ID = 0x86
_ID_VIDEO = 0xE0
_ID_PIXEL_WIDTH = 0xB0
_ID_PIXEL_HEIGHT = 0xBA
_ID_CLUSTER = 0x1F43B675
_ID_TIMECODE = 0xE7
_ID_SIMPLE_BLOCK = 0xA3
_ID_BLOCK_GROUP = 0xA0
_ID_BLOCK = 0xA1
_ID_ATTACHMENTS = 0x1941A469
_ID_ATTACHED_FILE = 0x61A7
_ID_FILE_NAME = 0x466E
_ID_FILE_DATA = 0x465C

_MASTER_IDS = {
    _ID_SEGMENT, _ID_INFO, _ID_TRACKS, _ID_TRACK_ENTRY, _ID_VIDEO,
    _ID_CLUSTER, _ID_BLOCK_GROUP, _ID_ATTACHMENTS, _ID_ATTACHED_FILE,
}


def _parse_simple_block(payload: bytes) -> Tuple[int, List[bytes]]:
    """Parse a (Simple)Block payload. Returns (track_number, [frame_bytes...]).
    Only "no lacing" and fixed-size lacing are needed for known .is3 samples;
    Xiph/EBML lacing are also handled for robustness."""
    pos = 0
    track, pos = _read_vint(payload, pos)
    pos += 2  # int16 timecode, relative to the cluster
    flags = payload[pos]
    pos += 1
    lacing = (flags >> 1) & 0x3
    if lacing == 0:
        return track, [payload[pos:]]
    num_frames = payload[pos] + 1
    pos += 1
    sizes: List[int] = []
    if lacing == 2:  # fixed-size lacing
        total = len(payload) - pos
        sizes = [total // num_frames] * num_frames
    elif lacing == 1:  # Xiph lacing
        for _ in range(num_frames - 1):
            size = 0
            while True:
                b = payload[pos]
                pos += 1
                size += b
                if b != 255:
                    break
            sizes.append(size)
        sizes.append(len(payload) - pos - sum(sizes))
    else:  # EBML lacing
        first, pos = _read_vint(payload, pos)
        sizes.append(first)
        for _ in range(num_frames - 2):
            delta, pos = _read_vint(payload, pos)
            sizes.append(sizes[-1] + delta)
        sizes.append(len(payload) - pos - sum(sizes))
    frames = []
    for s in sizes:
        frames.append(payload[pos:pos + s])
        pos += s
    return track, frames


class IS3Parser:
    """Parse .is3 (Matroska) thermal video files: extract the visible-light
    H.264 track and camera/calibration metadata. See module docstring for
    what is and isn't implemented."""

    def parse(self, file_path: str, output_dir: Optional[str] = None) -> Dict[str, Any]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        with open(file_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            filesize = f.tell()
            f.seek(0)
            buf = f.read(filesize)

        video = {
            "FileName": os.path.basename(file_path),
            "TimecodeScale": 1_000_000,
            "Duration": None,
            "tracks": {},  # track_number -> {"CodecID": str, "width": int, "height": int}
            "attachment": None,  # FlukeAttachments.gpbenc bytes
        }
        track_frame_counts: Dict[int, int] = {}
        h264_frames: List[bytes] = []
        h264_track_number = None

        def walk(start: int, end: int, cluster_tc=[0]):
            pos = start
            while pos < end:
                eid, pos2 = _read_id(buf, pos)
                size, pos3 = _read_vint(buf, pos2)
                data_start = pos3
                data_end = end if size is None else data_start + size
                if eid == _ID_SEGMENT:
                    walk(data_start, data_end, cluster_tc)
                elif eid == _ID_INFO:
                    _parse_info(data_start, data_end)
                elif eid == _ID_TRACKS:
                    _parse_tracks(data_start, data_end)
                elif eid == _ID_ATTACHMENTS:
                    _parse_attachments(data_start, data_end)
                elif eid == _ID_CLUSTER:
                    walk(data_start, data_end, cluster_tc)
                elif eid == _ID_TIMECODE:
                    cluster_tc[0] = int.from_bytes(buf[data_start:data_end], "big")
                elif eid == _ID_SIMPLE_BLOCK:
                    _handle_block(buf[data_start:data_end])
                elif eid == _ID_BLOCK_GROUP:
                    walk(data_start, data_end, cluster_tc)
                elif eid == _ID_BLOCK:
                    _handle_block(buf[data_start:data_end])
                pos = data_end

        def _parse_info(start: int, end: int):
            pos = start
            while pos < end:
                eid, pos2 = _read_id(buf, pos)
                size, pos3 = _read_vint(buf, pos2)
                data_start, data_end = pos3, pos3 + size
                if eid == _ID_TIMECODE_SCALE:
                    video["TimecodeScale"] = int.from_bytes(buf[data_start:data_end], "big")
                elif eid == _ID_DURATION:
                    raw = buf[data_start:data_end]
                    fmt = ">d" if len(raw) == 8 else ">f"
                    video["Duration"] = struct.unpack(fmt, raw)[0]
                pos = data_end

        def _parse_tracks(start: int, end: int):
            pos = start
            while pos < end:
                eid, pos2 = _read_id(buf, pos)
                size, pos3 = _read_vint(buf, pos2)
                data_start, data_end = pos3, pos3 + size
                if eid == _ID_TRACK_ENTRY:
                    _parse_track_entry(data_start, data_end)
                pos = data_end

        def _parse_track_entry(start: int, end: int):
            info = {"CodecID": None, "width": None, "height": None}
            track_number = None
            pos = start
            while pos < end:
                eid, pos2 = _read_id(buf, pos)
                size, pos3 = _read_vint(buf, pos2)
                data_start, data_end = pos3, pos3 + size
                if eid == _ID_TRACK_NUMBER:
                    track_number = int.from_bytes(buf[data_start:data_end], "big")
                elif eid == _ID_CODEC_ID:
                    info["CodecID"] = buf[data_start:data_end].decode("ascii", errors="replace")
                elif eid == _ID_VIDEO:
                    _parse_video_dims(data_start, data_end, info)
                pos = data_end
            if track_number is not None:
                video["tracks"][track_number] = info

        def _parse_video_dims(start: int, end: int, info: dict):
            pos = start
            while pos < end:
                eid, pos2 = _read_id(buf, pos)
                size, pos3 = _read_vint(buf, pos2)
                data_start, data_end = pos3, pos3 + size
                if eid == _ID_PIXEL_WIDTH:
                    info["width"] = int.from_bytes(buf[data_start:data_end], "big")
                elif eid == _ID_PIXEL_HEIGHT:
                    info["height"] = int.from_bytes(buf[data_start:data_end], "big")
                pos = data_end

        def _parse_attachments(start: int, end: int):
            pos = start
            while pos < end:
                eid, pos2 = _read_id(buf, pos)
                size, pos3 = _read_vint(buf, pos2)
                data_start, data_end = pos3, pos3 + size
                if eid == _ID_ATTACHED_FILE:
                    _parse_attached_file(data_start, data_end)
                pos = data_end

        def _parse_attached_file(start: int, end: int):
            name = None
            data = None
            pos = start
            while pos < end:
                eid, pos2 = _read_id(buf, pos)
                size, pos3 = _read_vint(buf, pos2)
                data_start, data_end = pos3, pos3 + size
                if eid == _ID_FILE_NAME:
                    name = buf[data_start:data_end].decode("utf-8", errors="replace")
                elif eid == _ID_FILE_DATA:
                    data = buf[data_start:data_end]
                pos = data_end
            if name and "fluke" in name.lower() and data:
                video["attachment"] = data

        def _handle_block(payload: bytes):
            nonlocal h264_track_number
            track, frames = _parse_simple_block(payload)
            track_frame_counts[track] = track_frame_counts.get(track, 0) + len(frames)
            track_info = video["tracks"].get(track)
            codec = (track_info or {}).get("CodecID") or ""
            if codec.startswith("V_MPEG4") or codec.startswith("V_MPEGH"):
                h264_track_number = track
                h264_frames.extend(frames)

        walk(0, len(buf))

        result: Dict[str, Any] = {
            "FileName": video["FileName"],
            "Duration": (
                None if video["Duration"] is None
                else video["Duration"] * video["TimecodeScale"] / 1e9
            ),
            "FrameCount": max(track_frame_counts.values()) if track_frame_counts else 0,
        }
        for tn, info in video["tracks"].items():
            if tn == h264_track_number:
                result["VisibleSize"] = [info["width"], info["height"]]
            elif (info.get("CodecID") or "").startswith("V_FLUKE"):
                result["ThermalCodecID"] = info["CodecID"]
                result["size"] = [info["width"], info["height"]]

        self._read_attachment_metadata(video["attachment"], result)

        if h264_frames:
            out_dir = output_dir or os.path.dirname(os.path.abspath(file_path))
            base = os.path.splitext(os.path.basename(file_path))[0]
            out_path = os.path.join(out_dir, base + "_visible.h264")
            with open(out_path, "wb") as f:
                f.writelines(h264_frames)
            result["visible_video_path"] = out_path

        result["thermal_data"] = None
        result["thermal_status"] = (
            "Not implemented: the thermal track uses a proprietary, undocumented codec "
            "(CodecID 'V_FLUKE/HUFF'). See docs/is3_video_codec_notes.md for what has been "
            "reverse-engineered so far. If you can help identify the format (an SDK, spec, "
            "or reference decoder), please open an issue."
        )
        return result

    @staticmethod
    def _read_attachment_metadata(attachment: Optional[bytes], result: Dict[str, Any]) -> None:
        """Best-effort camera model detection from FlukeAttachments.gpbenc, reusing the
        same detection logic as .is2's CameraInfo.gpbenc (the model name appears as a
        plain ASCII substring in both formats)."""
        if not attachment:
            return
        model = detect_model_from_camera_info(attachment)
        if model:
            result["CameraModel"] = model
