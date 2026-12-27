# Changelog

## 0.4.0 (2026-12-27)

A rewrite of the `.is2` reader after decoding the `*.gpbenc` members as the protobuf messages
they are, instead of reading fixed byte offsets. Temperatures changed for every camera; they now
agree with SmartView to within its 0.1 °C export rounding on `IR.data` cameras. The thermal
frames of `.is3` videos can now be read.

### Added

- `read_is3_frames(path, start, stop, step)` decodes the thermal frames of an `.is3` video
  (Fluke's undocumented `V_FLUKE/HUFF` codec) into temperature arrays, one at a time. Run over
  113 videos from a Ti480P and a Ti300 (407,000 frames): where a per-frame temperature export
  exists, 311,945 of 317,204 frames match it on every exported pixel (within 0.014 °C, or
  0.06 °C where the export is rounded to 0.1 °C), and on the others it is the export that is
  wrong. A frame the camera recorded as something other
  than a picture comes back as `NaN`, with a warning. A 640x480 frame takes about 5 ms, a
  320x240 one 2.5. The codec is described in `docs/is3_video_codec_notes.md`.
- `read_is3` reports `Emissivity`, `BackgroundTemp` and `Transmission`, and `ThermalRegion`:
  the part of the visible picture that the thermal picture covers, for overlaying the two.
- Everything else in the files that could be identified is now returned (the fields are
  listed in `docs/is2_format.md`, with what each rests on):
  - `read_is2`: `SavedDateTime` and `VideoFrameIndex` (for a still saved from a video),
    `MeasurementRange`, `RangeLimits`, `DisplayRange`, `Palette`, `PaletteColors`,
    `BlendLevel`, `Distance`, `FirmwareVersion`, `markers` (centre point and box, hot and
    cold point, the user's points and polygons, with their own emissivity), `annotations`,
    `VisibleSize` and `ThermalRegion`.
  - `read_is3`: `StartDateTime`, `EndDateTime` and `FrameRate` from the camera's clock (the
    container says 9 frames a second for every video; a Ti300 usually records 7.3 to 8.4), the audio
    track as `<name>_audio.wav` (`audio_path`, `AudioCodecID`, `AudioDuration`), `preview`
    (the camera's screen before the recording), `markers`, `Palette`, `BlendLevel`,
    `FirmwareVersion` and `CalibrationDate`. `extract=False` reads the metadata without
    writing any file.
  - `read_is3_frame_info(path, start, stop, step)`: what changes from frame to frame (`Time`,
    `MeasurementRange`, `RangeLimits`, `DisplayRange`, `Distance`), from the header of each
    frame, at under 1 ms a frame.

### Fixed

- **`CaptureDateTime`** is the camera's own record of when the picture was taken. It used to
  be copied from `ImageProperties.json`, where Fluke's desktop software writes a wrong time of
  day in every file (10:57:39 becomes 00:00:39) and, for a still saved from a video, the
  time of another moment. Files without that JSON now have a capture time too.
- **`CenterTemp`** is read at the pixel of the camera's centre marker. On the TiS75+ and
  PTi120 that is one pixel right and down of where it was read before (35.4 °C instead of
  33.6 on the PTi120 sample, whose screen shows 35.1).
- **Emissivity correction** is applied to the sensor counts (radiance), as SmartView does, not
  to the temperature with a T⁴ law. On hot, low-emissivity scenes the old result was far off:
  a Ti300 image at 620 °C with emissivity 0.27 read 442 °C (now 620.6 °C).
- **Emissivity** comes from `IRImageInfo.gpbenc`. `ImageProperties.json` rounds it to one decimal
  (0.268 became 0.3), which alone shifted hot scenes by tens of degrees.
- **Measurement range**: `CalibrationData.gpbenc` holds one calibration per range of the camera
  (for example -20..80, -20..250 and -20..650 °C). The range a frame was taken in is read from
  the frame header instead of being guessed by comparing results with `ImageProperties.json`,
  whose min/max can be stale.
- **TiS75+**: uses the count-to-temperature table stored in the file. Mean error against
  SmartView went from 0.4-4.4 °C to 0.06-0.29 °C, and the result no longer depends on the
  background temperature setting. `Emissivity` was reported from the wrong field (0.96, the
  transmission) and is now correct (0.95).
- **TiS75+ and PTi120**: pixels with the raw value -1 are ordinary pixels. They were returned
  as `NaN`.
- Temperatures beyond the limits of the measurement range are clamped to them, as SmartView does,
  instead of being extrapolated.
- `thumbnail_path` and `photo_path` pointed into a temporary folder that was deleted before
  `read_is2` returned. The JPEGs are now returned as `bytes` in `thumbnail` and `photo`.

### Changed (breaking)

- `CaptureDateTime` is a `datetime` and `CalibrationDate` a `date`; both were strings.
  `CalibrationDate` now comes from `CameraInfo.gpbenc`, so it no longer needs the JSON.
- `read_is3` also writes `<name>_audio.wav` when the video has sound.
- `MinTemp`, `MaxTemp`, `AvgTemp` and `CenterTemp` are computed from `data`, so they always exist
  and always describe the returned array.
- `CameraSerial` is always the camera serial (`Ti300-12345678`) and `EngineSerial` the engine
  serial; they used to depend on whether the file had an `ImageProperties.json`.
- Removed from the result: `thumbnail_path`, `photo_path`, `IRWidth`, `IRHeight`, `VLWidth`,
  `VLHeight` (use `size`), `range`, `transmission` (use `Transmission`), `thermal_source`,
  `calibration_placeholder`, `ContainsAnnotations`, `ContainsAudio`, `ContainsCNXReadings` and the
  internal `_profile` and `conversion_candidates`.
- Removed `FlukeReader`, `IS2Parser` and `IS3Parser`: `read_is2`, `read_is3`,
  `read_is3_frames` and `read_is3_frame_info` are the API.
- `read_is3`: `size` is the size of a thermal frame (`[640, 480]`); it used to include the
  header row the thermal track declares (`[640, 481]`). `thermal_data` (always `None`) and
  `thermal_status` are gone: the frames come from `read_is3_frames`. `visible_video_path` is
  relative when the given path is (without `output_dir` it used to be absolute), and it and
  `CameraModel` are `None` instead of missing when the video has none. `output_dir` is created
  if it does not exist. `FrameCount` is the number of pictures also when the video has an
  audio track. Laced Matroska blocks and a file without the Fluke attachment (a video cut
  short has none) raise `ValueError`.
- Command line: `--export-csv` writes the temperature grid (one image row per line) instead of
  `X,Y,Temperature_C` rows. `--info` and `--stats` are accepted but no longer needed.
- Python 3.9 or newer is required.

### Improved

- Damaged or truncated files raise `ValueError`, or `zipfile.BadZipFile` (rarely `OSError`) for a
  broken `.is2` archive (the command line reports them all as an error), instead of assorted
  internal errors.
- Nothing is extracted to disk any more. `read_is2` used to unpack every file into
  `temp_fluke_reader/` in the current directory, which broke concurrent reads and read-only
  folders.
- Reading is more than ten times faster: 2 to 5 ms for a Ti300 image (it took 80 to 120),
  5 to 7 ms for a Ti480P one (170) and about 30 ms for a TiS75+ one (510 to 575).
- `read_is3` streams the video instead of loading it: peak memory for a 235 MB file went from
  250 MB to under 2 MB. Its result also carries `CameraManufacturer`, `CameraSerial` and
  `EngineSerial`.
- Cameras that store `IR.data` are read generically from what the file declares, so models
  beyond the tested Ti300 and Ti480P should work.
- The package ships its type hints (`py.typed`).

## 0.3.0 (2026-07-29)

- Fixed TiS75+ frames being extracted with the wrong strategy.
- Fixed files with several calibration tables being merged into one lookup table.
- Fixed image dimensions inferred from the wrong bundled JPEG.
- Fixed the command-line interface.
- Added partial `.is3` support (visible-light track and metadata).
- Added initial PTi120 support.

## 0.2.0

- Stable `.is2` parser with emissivity and background temperature correction.

## 0.1.x

- Initial release.
