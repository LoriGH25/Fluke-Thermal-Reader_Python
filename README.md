# Fluke Thermal Reader

Read Fluke thermal camera files in Python, without SmartView:

- **`.is2` images** become a NumPy array of temperatures in °C, plus what else the file
  holds: measurement parameters, capture time, markers, notes, the visible-light photo.
- **`.is3` videos** become the same kind of array for every frame, decoded one at a time, with
  the time each frame was recorded. The visible-light track, the audio track and the metadata
  are extracted too (see [below](#is3-videos)).

The only dependency is NumPy.

Checked against per-pixel temperature exports of images from a Ti300, a Ti480P, a TiS75+ and a
PTi120, and of videos from a Ti300 and a Ti480P. Other models that store their frame the way
the Ti300 does are read by the same code; anything else is refused rather than guessed. See
[Supported cameras and accuracy](#supported-cameras-and-accuracy).

```bash
pip install fluke-thermal-reader
```

## Quick start

```python
from fluke_thermal_reader import read_is2

image = read_is2("thermal_image.is2")

temperatures = image["data"]  # 2D float array, °C, shape (height, width)
print(image["CameraModel"], image["size"])
print(f"{image['MinTemp']:.1f} to {image['MaxTemp']:.1f} °C, emissivity {image['Emissivity']}")
```

Plotting needs matplotlib, which is not installed by this package:

```python
import matplotlib.pyplot as plt

plt.imshow(image["data"], cmap="inferno")
plt.colorbar(label="Temperature (°C)")
plt.show()
```

[`examples/plot_is2.py`](https://github.com/LoriGH25/Fluke-Thermal-Reader_Python/blob/main/examples/plot_is2.py) is a slightly longer version that also marks the
coldest and hottest pixels.

## What `read_is2` returns

A plain `dict`. Keys whose value is not present in the file are `None`, except the
measurement parameters: a missing background temperature or transmission reads as 20 °C or
1, a missing emissivity as 0.95 on the TiS75+ and PTi120 and is an error on the others.

| Key | Type | Description |
|-----|------|-------------|
| `data` | 2D `float64` array | Temperature of every pixel, °C, shape `(height, width)` |
| `size` | `[width, height]` | Image size in pixels |
| `Emissivity`, `BackgroundTemp`, `Transmission` | `float` | Measurement parameters stored in the file |
| `MinTemp`, `MaxTemp`, `AvgTemp`, `CenterTemp` | `float` | Statistics computed from `data`. `CenterTemp` is the pixel of the camera's centre marker |
| `CaptureDateTime` | `datetime` | When the picture was taken, by the camera's clock (no time zone; as right as the clock was set) |
| `SavedDateTime`, `VideoFrameIndex` | `datetime`, `int` | Only for a still that Fluke's software saved from a video: when it was saved, by the computer's clock, and which frame of the video it is |
| `MeasurementRange`, `RangeLimits` | `[low, high]` | The measurement range the picture was taken in, °C (for example `[-20, 650]`), and the limits the temperatures are clamped to (`[-30, 660]`). `None` on the TiS75+ and PTi120 |
| `DisplayRange` | `[low, high]` | Both ends of the colour scale, °C: what the camera was showing or, in a still saved from a video, what Fluke's software stored with the still. `None` on the TiS75+ and PTi120 |
| `Palette`, `BlendLevel` | `int`, `float` | Number of the colour palette in use, and the blend level stored in the file: how much of the thermal picture shows over the visible one (1.0 thermal only, 0.0 visible only). In a still saved from a video, as Fluke's software stored them |
| `PaletteColors` | `(256, 3)` `uint8` array | The colours of that palette, coldest first, RGB. Only on the TiS75+ and PTi120 |
| `Distance` | `float` | Distance to the target in metres, when the camera measured one (in a still saved from a video: at that frame) |
| `markers` | `list` of `dict` | The markers on the picture, see below |
| `annotations` | `list` of `dict` | Notes entered on the camera: `category`, `type`, `text`, `checked` |
| `CameraManufacturer`, `CameraModel`, `CameraSerial`, `EngineSerial` | `str` | Camera identification |
| `FirmwareVersion`, `CalibrationDate` | `str`, `date` | Firmware of the camera (what the file suggests: see the format notes) and the date of its calibration |
| `Title`, `Comments`, `IRLenses`, `IRLensesSerial` | `str` | Copied from `ImageProperties.json`, when the file has one |
| `photo`, `thumbnail` | `bytes` | Embedded JPEGs: the visible-light photo, and a thumbnail (the camera's screen in a still taken by the camera; a plain rendering of the thermal picture, or nothing, in a still saved from a video), ready for `open(..., "wb").write()` or `PIL.Image.open(io.BytesIO(...))` |
| `VisibleSize`, `ThermalRegion` | `[width, height]`, `[left, top, right, bottom]` | Size of `photo`, and the rectangle of it, in its pixels, that the thermal picture covers according to the file |
| `FileName` | `str` | Name of the file that was read |

A marker is a `dict`:

| Key | Description |
|-----|-------------|
| `role` | `"center_point"`, `"center_box"`, `"hot_point"`, `"cold_point"` (the standard ones; the TiS75+ and PTi120 have no centre box) or `"user"` |
| `shape` | `"point"`, `"box"` or `"polygon"` |
| `points` | `[[x, y], ...]` in pixels of `data` (the pixel is `data[y, x]`): one for a point, two opposite corners for a box, the vertices of a polygon. `None` when the camera did not compute it (the hot and cold point of some models) |
| `name`, `id` | The label (`"P0"`, `"A0"`, ...; translated by Fluke's software for the standard ones) and, for a user's marker, its id |
| `visible` | The flag stored with the marker: on most models, whether it was shown |
| `emissivity`, `background` | A user's marker has its own; `None` otherwise. They are not applied to `data` |
| `options` | Display options (`MarkerColor`, `LabelAlignment`, ...), strings as stored (`UserAnnotations`, an empty list of notes in every file seen, reads as `""`) |

```python
for marker in image["markers"]:
    if marker["role"] == "hot_point" and marker["points"]:
        x, y = marker["points"][0]
        print("hottest:", image["data"][y, x], "at", (x, y))
```

Earlier versions returned `CaptureDateTime` as a string taken from `ImageProperties.json`.
That string is wrong in every file that has one (Fluke's software prints 10:57:39 as
00:00:39); the time now comes from the camera's own record.

Errors: `FileNotFoundError` for a missing file, `ValueError` for a wrong extension,
`zipfile.BadZipFile` (rarely `OSError`) for a truncated or damaged file, and
`UnsupportedCameraError` (a `ValueError`) when the file is a valid `.is2` or `.is3` whose
thermal data this library cannot decode. Other damage raises a plain `ValueError`.

## Supported cameras and accuracy

Accuracy is measured against per-pixel temperature exports from Fluke SmartView. Those exports
are rounded to 0.1 °C, so 0.025 °C mean and 0.05 °C at most is the best agreement that can be
observed: the Ti300 and Ti480P files reach it on every exported pixel.

| Camera | Reference files | Scene | Mean error | Largest pixel error |
|--------|-----------------|-------|------------|---------------------|
| Ti300 | 9 | 17 to 660 °C, emissivity 0.27 to 0.67 | 0.025 °C | 0.05 °C |
| Ti480P | 3 | 22 to 366 °C, emissivity 0.95, both measurement ranges | 0.025 °C | 0.05 °C |
| TiS75+ | 4 | 17 to 31 °C | 0.06 to 0.29 °C | 0.5 °C |
| PTi120 | 1 | 19 to 37 °C | 0.07 °C | 0.7 °C |

The Ti480P references are frames saved from a video with SmartView, whose export of these
frames stops after the top 270 of their 480 rows. Whole Ti480P frames were checked through a
video instead.

How far to trust it:

- **Ti300, Ti480P and other cameras that store `IR.data`**: the file contains the raw sensor
  counts and the camera's own calibration curves, and the conversion reproduces SmartView.
  Models that were never tested but use this layout are read by the same generic code.
  Temperatures outside a range's limits are clamped to them, as SmartView does. A window
  transmission below 1 is applied but has no reference file to confirm it.
- **Videos** go through the same conversion, frame by frame. All 407,000 frames of 113 videos
  from a Ti480P (640x480) and a Ti300 (320x240) were decoded, and 87 of the videos compared
  with per-frame temperature exports: 311,945 of 317,204 frames agree on every exported pixel
  (within 0.014 °C, or 0.06 °C where the export is rounded to 0.1 °C; 10 to 600 °C, every
  measurement range of both cameras). On the others it is the export that is wrong; the
  [codec notes](https://github.com/LoriGH25/Fluke-Thermal-Reader_Python/blob/main/docs/is3_video_codec_notes.md) show why. One known
  difference: in the low range of the Ti300 those exports stop at 85 °C, while the file gives
  90 °C as the limit and this library follows the file, so a pixel between 85 and 90 °C reads
  higher here (it happens for up to 25 seconds before the camera changes range). Videos from
  other cameras were never tested.
- **TiS75+ and PTi120** store their frame differently, and the conversion relies on constants
  fitted to the reference files listed above. Expect it to hold near room temperature and to
  degrade far from it, especially on the PTi120. The emissivity stored in the file is reported
  but the temperatures are not recomputed for it.
- **Any other model** raises `UnsupportedCameraError`. A sample file plus its SmartView export
  ("all temperatures" text file) in an issue is what makes adding it possible.

## Command line

```bash
fluke_thermal_reader thermal_image.is2
fluke_thermal_reader thermal_image.is2 --export-csv temperatures.csv
fluke_thermal_reader thermal_video.is3
```

For an image it prints the camera, the capture time, the measurement parameters and the
temperature statistics; `--export-csv` writes the temperature grid, one image row per line.
For a video it prints the camera, when it was recorded, the duration, the frame count and
rate and the emissivity, and writes the visible-light track next to the video as
`<name>_visible.h264`, and the audio track, if there is one, as `<name>_audio.wav` (see
below).

## `.is3` videos

```python
from fluke_thermal_reader import read_is3, read_is3_frame_info, read_is3_frames

video = read_is3("thermal_video.is3")  # or read_is3(path, output_dir="somewhere")
print(video["CameraModel"], video["FrameCount"], video["StartDateTime"], video["size"])

hottest = [frame.max() for frame in read_is3_frames("thermal_video.is3")]  # °C, or NaN
times = [info["Time"] for info in read_is3_frame_info("thermal_video.is3")]
```

`read_is3_frames` yields the thermal frames one at a time. Each is a 2D `float64` array of
temperatures in °C, shape `(height, width)`, like the `data` of `read_is2`. A whole video does
not fit in memory as one array (1500 frames of 640x480 are 3.7 GB): reduce or save each frame
as it comes.

- `read_is3_frames(path, start, stop, step)` selects frames the way a slice does:
  `read_is3_frames(path, 100, 200)`, `read_is3_frames(path, -1)` for the last frame,
  `read_is3_frames(path, step=9)` for one frame in nine.
- Decoding takes about 5 ms per 640x480 frame (2.5 ms at 320x240), so a long video takes
  about half a minute. Most frames are stored as the difference from the previous one, with a
  complete frame every 9 frames or sooner: a skipped frame costs nothing unless a selected
  frame depends on it.
- Runs of frames do not depend on each other, so several processes can each read their own
  `start` to `stop`: `concurrent.futures.ProcessPoolExecutor`, with the function it runs
  defined in a module and the pool started under `if __name__ == "__main__":`. Reduce the
  frames in the process that decodes them: one 640x480 frame is 2.5 MB to send back. The
  1498 frames of a 640x480 video took 8 s in one process, 4 s in four and 3 s in eight.
- Now and then a camera records a frame that is not a picture, or only the top of one (one
  to three frames in 19 of the 45 Ti300 videos, none in the 68 Ti480P ones). Such a
  frame is yielded as all `NaN`, with a warning, so that the others keep their place: use
  `np.nanmax` and the like, or skip frames that are `NaN`.
- Temperatures are computed with the emissivity, background temperature and transmission
  stored in the video, which `read_is3` returns as `Emissivity`, `BackgroundTemp` and
  `Transmission`. They are the same for every frame of a video.

A damaged or truncated video is a `ValueError`; `read_is3_frames` and `read_is3_frame_info`
check the path when called and meet the damage when the frames are read.

### What `read_is3` returns

`read_is3(path, output_dir=None, extract=True)` reads the metadata and writes the
visible-light track and the audio track next to the source file, or into `output_dir`
(created if missing). `extract=False` writes nothing. Keys whose value is not in the file are
`None`, except the measurement parameters, which fall back to 0.95, 20 °C and 1.

| Key | Type | Description |
|-----|------|-------------|
| `FrameCount`, `size` | `int`, `[width, height]` | Number of frames and size of a thermal frame |
| `StartDateTime`, `EndDateTime` | `datetime` | The camera's clock in the first and the last thermal frame (`None` when that frame has no header) |
| `FrameRate` | `float` | Frames per second between the two: the real rate. A Ti300 usually records 7.3 to 8.4 frames a second (9 in a few videos), a Ti480P 9 |
| `Duration` | `float` | Seconds, as the container declares: the length of the audio when there is some, else `(FrameCount + 1) / 9`, which can be minutes short of the time that passed |
| `visible_video_path`, `VisibleSize` | `str`, `[width, height]` | The visible-light track, written as a raw H.264 stream (`<name>_visible.h264`), and its picture size |
| `audio_path`, `AudioCodecID`, `AudioDuration` | `str`, `str`, `float` | The audio track, written as `<name>_audio.wav` (16-bit PCM is the only kind seen and written), its codec and its length in seconds. `None` in a video without sound |
| `ThermalRegion` | `[left, top, right, bottom]` | The rectangle of the visible picture, in its pixels, that the thermal picture covers according to the file |
| `ThermalCodecID` | `str` | `V_FLUKE/HUFF` |
| `Emissivity`, `BackgroundTemp`, `Transmission` | `float` | Measurement parameters of every frame |
| `Palette`, `BlendLevel`, `markers` | | As for `read_is2`, as the camera was set shortly before the recording |
| `preview` | `bytes` | A 640x480 JPEG of the camera's screen before the recording |
| `CameraManufacturer`, `CameraModel`, `CameraSerial`, `EngineSerial`, `FirmwareVersion`, `CalibrationDate` | | As for `read_is2` |
| `FileName` | `str` | Name of the file that was read |

### What changes from frame to frame

`read_is3_frame_info(path, start, stop, step)` yields one `dict` per thermal frame, selected
like `read_is3_frames` does, so the two can be zipped. It decodes only the first row of each
frame, under 1 ms a frame.

| Key | Type | Description |
|-----|------|-------------|
| `Index` | `int` | Index of the frame in the video |
| `Time` | `datetime` | The camera's clock when the frame was recorded |
| `MeasurementRange`, `RangeLimits` | `[low, high]` | The range the frame was taken in (a video changes range as the scene heats up) and the limits its temperatures are clamped to, °C |
| `DisplayRange` | `[low, high]` | Both ends of the colour scale the camera was showing, °C. `None` for two or three frames near some changes of range (before or after) |
| `Distance` | `float` | Distance to the target in metres, when the camera measured one |

Everything but `Index` is `None` for a frame without a header. A picture that stops part way
(see above) still has one: to find the frames that are `NaN`, test the frame, not its `Time`.

**Time.** The container stamps the frames 1/9 s apart whatever time passed, and a video player
goes by that. `Time` is what tells how long something took: a Ti300 records fewer than 9
frames a second and now and then stalls for up to 3.4 s. A single frame's `Time` is good to a
few tenths of a second; the time between frames far apart is right. The audio track is in
real time.

### Visible and thermal picture together

- The visible stream carries no timing, so give ffmpeg a frame rate when wrapping it into an
  `.mp4`. Use `video["FrameRate"]` to make it last as long as the recording did (9 is what
  the container assumes):
  `ffmpeg -framerate 7.6 -i video_visible.h264 -c copy video.mp4`.
- `video["ThermalRegion"]` is the rectangle `[left, top, right, bottom]` of the visible
  picture, in its pixels, that the thermal picture covers according to the file
  (`[80, 60, 560, 420]` on the Ti480P, `[120, 90, 520, 390]` on the Ti300): scale a thermal
  frame onto it. The file gives one rectangle for the whole video, with no parallax
  correction: on 14 videos the best overlay was 2 to 10 pixels away from it.
- The visible frames do not need the `.h264` file: an `.is3` is a Matroska file, and a video
  library such as PyAV or ffmpeg opens it as it is and seeks in it (it skips the thermal
  track). Frame `i` of the visible track goes with frame `i` of the thermal one.

Fluke does not document the thermal codec (`V_FLUKE/HUFF`).
[`docs/is3_video_codec_notes.md`](https://github.com/LoriGH25/Fluke-Thermal-Reader_Python/blob/main/docs/is3_video_codec_notes.md)
describes it as worked out from one Ti480P video and checked on 113 videos of two cameras,
that one included.
A video this library cannot decode raises an error rather than returning wrong temperatures;
a sample in an issue is what makes fixing it possible.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
mypy
```

Part of the test suite builds small `.is2` and `.is3` files in a temporary folder and runs
anywhere. The rest compares real files against their reference exports and is skipped when
there are none: the samples are not part of the repository. To run it on your own files, lay
them out like this:

```
samples/
  is2/<camera model>/<name>.IS2    any folder name works; one per camera keeps it tidy
  is2/<camera model>/<name>.txt    optional SmartView export of the same image (or .csv)
  is3/<name>.IS3
  is3/<name>.mat                   optional per-frame temperature export of the video
```

The `.txt` or `.csv` is what SmartView writes with *export all temperatures* (one value per
pixel, °C). An image without it is still checked against itself (capture time, markers against
the temperatures, thermal region, range limits). The `.mat` of a video is a MATLAB v7.3 file
holding the frames as `T_matrix` (`uint16`, frames x height x width, scaled linearly between
the root attributes `Tmin` and `Tmax`, in °C); comparing with it needs `h5py`
(`pip install h5py`), and is skipped without.

[`docs/is2_format.md`](https://github.com/LoriGH25/Fluke-Thermal-Reader_Python/blob/main/docs/is2_format.md) describes the file format as far as it is understood.

To release: set `__version__` in `fluke_thermal_reader/__init__.py`, add a `CHANGELOG.md`
entry, merge into `main`, then publish a GitHub release with the tag `v` and the version
(`v0.4.0`). `.github/workflows/publish.yml` builds the package and uploads it to PyPI.

## License

MIT, see [LICENSE](https://github.com/LoriGH25/Fluke-Thermal-Reader_Python/blob/main/LICENSE). Changes are listed in [CHANGELOG.md](https://github.com/LoriGH25/Fluke-Thermal-Reader_Python/blob/main/CHANGELOG.md).

This project is not affiliated with Fluke Corporation.
