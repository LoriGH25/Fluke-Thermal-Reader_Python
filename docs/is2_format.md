# The `.is2` file format

Notes on the Fluke `.is2` format as far as this library understands it. Nothing here comes
from Fluke documentation: it was worked out from sample files and checked against per-pixel
temperature exports from SmartView. Field numbers are protobuf field numbers; `13.3` means
field 3 of the message in field 13.

An `.is2` file is a ZIP archive. Its `*.gpbenc` members are plain protobuf messages
("Google protocol buffer encoded"). There is no public schema, so `_protobuf.py` decodes them
without one and the code picks fields by number. To look inside a file:

```python
from zipfile import ZipFile
from fluke_thermal_reader._protobuf import parse

parse(ZipFile("image.is2").read("CameraInfo.gpbenc"))  # {field: [values]}
```

Numbers that can be negative or "not set" (sizes, coordinates, dates, counters) are stored
as protobuf `sint`, zigzag-encoded: 640 is the varint 1280, -1 is the varint 1. -1 means "not
set" there. Codes (palette number, range flags) are plain varints. The tables give decoded
values; `_protobuf.zigzag` decodes one.

## Members

| Member | Content |
|--------|---------|
| `CameraInfo.gpbenc` | Camera identification, sizes, calibration date |
| `Images/Main/IRImageInfo.gpbenc` | Measurement parameters, date and time, what the camera displayed |
| `CalibrationData.gpbenc` | Calibration curves, one per measurement range |
| `Images/Main/IR.data` | Thermal frame, older layout (Ti300, Ti480P) |
| `CalTempDataRex.gpbenc` | Thermal frame, newer layout (TiS75+, PTi120) |
| `Images/Main/VLImageInfo.gpbenc` | Where the thermal picture lies in the visible one |
| `Images/Main/*.jpg` | Visible-light photo, at one or more sizes; the file name is the size in hex (`028001E0` = 640x480). The largest is returned as `photo` |
| `Thumbnails/*.jpg` | In a still taken by the camera: what its screen showed (colour scale, readings and clock included). In a still saved from a video: a plain 320x240 rendering of the thermal picture, or no thumbnail at all (17 of 32). Returned as `thumbnail`. Its name is not its size on the TiS75+ |
| `Markers/Standard/*.gpbenc`, `Markers/UserDefined/*/<id>.gpbenc` | Markers, see below |
| `Annotations/ImageAnnotations.xml` | Notes entered on the camera (seen on the TiS75+) |
| `ImageProperties.json` | Summary written by Fluke's desktop software: UTF-16 with a byte-order mark, or UTF-8. Absent on files straight from some cameras. Only its text fields are used, see below |
| `AttachmentsList/FlukeAttachments.gpbenc` | In a still saved from a video: a copy of the video's attachment. Only its presence is used |
| `Images/Main/CurrentControlImage`, `TrackNumbers/*/0`, `PrivateProperties.xml` | In a still saved from a video: the first visible frame of the video (a JPEG), the track numbers of the video, and the state of the desktop software's window. Not read |
| `metadata.json`, `logo.png` | On the newer cameras: empty values, and a logo (a JPEG despite its name). Not read |

### `CameraInfo.gpbenc`

| Field | Meaning |
|-------|---------|
| 1 | A code for the make, a plain varint: 5 on the Ti300 and Ti480P, 10 on the TiS75+ and PTi120. Not read |
| 4, 5 | Size of the reduced visible picture (640x480; 320x240 on the PTi120). Not read |
| 7, 8 | Size of the thumbnail. Not read |
| 10, 11 | Detector width and height (320x240 on a Ti300) |
| 12, 13 | Size of the full visible picture (2560x1920 in a still from a Ti300, 640x480 in a video). Half the photo's on the TiS75+, so `VisibleSize` is read from the JPEG instead |
| 20 | Calibration date: `1` year, `2` month, `3` day. Equal to the date in `ImageProperties.json` on the 32 files that have one; -1, -1, -1 on the TiS75+ and PTi120. Field 2 of `CalibrationData.gpbenc` is a copy |
| 21 | Three numbers that read like a firmware version: 6.0.60 on the Ti300, 6.3.66 on the Ti480P, 1.3.27 on the TiS75+, 1.0.0 on the PTi120. Returned as `FirmwareVersion`, on the strength of one file: the PTi120 screenshot has `V1.0.0...` in its EXIF. No other file holds a version text |
| 22 | Manufacturer |
| 23 | `<model>-<serial>`, e.g. `Ti300-12345678`. On the PTi120 the model part reads `PTi120HT` |
| 24 | Engine serial |
| 26 | Model name; only on newer cameras (TiS75+, PTi120), and the one used when present |
| 2, 3, 6, 9, 14 to 19, 25, 27, 28 | Not identified (16, 17 repeat the detector size on the Ti300 and Ti480P) |

### `IRImageInfo.gpbenc`

The same message describes a still (this member), a video (field 1 of its attachment) and
every single frame (field 1 of the frame's header row, see "`IR.data` layout").

| Field | Meaning |
|-------|---------|
| 1 | In a frame header: the index of the frame in its video |
| 2 | In a frame header: 511 minus the number of the measurement range (see "`IR.data` layout"). The member of a still saved from a video says 511 whatever the range (0 in the still a Ti300 took itself, not set on the TiS75+ and PTi120) |
| 3 | Date and time: `1` milliseconds since midnight, `2` day, `3` month, `4` year. See "Dates and times" |
| 4, 5 | Width and number of rows of the payload. Not read |
| 10 | Emissivity: a fraction on Ti300/Ti480P (0.67), a percentage on TiS75+/PTi120 (95.0) |
| 11 | Background (reflected) temperature, °C |
| 12 | Transmission, fraction |
| 13.1 | Blend level, 0 to 255: how much of the thermal picture shows over the visible one. 255 is thermal only (165 and 210 are the other values in videos), 0 is visible only. Returned as `BlendLevel`, 0 to 1. It is not all that decides what a screen shows: one of the four TiS75+ stills says 226 and its screen shows the visible picture alone, and nothing else in `IRImageInfo` tells it from the others |
| 14.2 | Palette number: 19 in every Ti300 and Ti480P file, 3 or 5 on the TiS75+, 5 on the PTi120. Which palette a number stands for is not in the file; the newer cameras store the colours themselves (`CalTempDataRex` 4.12) |
| 14.6, 14.7 | Lower and upper end of the colour scale, °C. Returned as `DisplayRange` |
| 19.1 | Distance to the target in millimetres, -1 when the camera measured none. Absent on the TiS75+ and PTi120. Returned as `Distance`, in metres, from the frame's header row when it has one: the member of a still saved from a video repeats the distance in the video's attachment, which is not the frame's own on 12 of 32 stills (up to 136 mm apart) |
| 6 to 9, 13.2 to 13.9, 14.1, 14.3 to 14.5, 14.8 to 14.11, 23.1, 24.1 | Not identified |

The colour scale (14.6, 14.7) is not a level and a span, and not the minimum and maximum of
the picture either. With automatic scaling a camera sets it close to them; Fluke's desktop
software writes exactly the minimum minus 1% of the span and the maximum plus 1% of it on 24
of the 32 stills it saved from a video. The 8 others all have user markers and another upper
end (once exactly the range limit); what sets it is not established. It is
not clamped to the limits of the measurement range. It can be unset: -273 on the TiS75+ and
PTi120 (whose scale is not in the file), and -273.15 or about -104 in 29 frame headers of 10
videos: two or three frames near some changes of range of a Ti300, 13 of the 29 before the
change. A lower end below -100 is
therefore returned as `None`.

In a still saved from a video the member's colour scale, palette and blend level are the
desktop software's, not the camera's at that frame (the scale differs from the header row's
on 32 of 32 stills, the blend level on 17). They go with the still as it was saved, whose
emissivity may have been edited since, so they are what `read_is2` returns. Field 14.3 does not reliably tell a manual scale from an
automatic one.

The distance was settled by one file: a Ti300 still holds 364.28 and its thumbnail, the
camera's own screen, prints `D: 0.36 m`.

### Dates and times

Field 3 of an `IRImageInfo` is the clock of the device that wrote the message, as its user set
it: no time zone, and not necessarily right. Which clock that is depends on where the message
is:

- **The header row of `IR.data`** (and of every frame of a video): the camera's clock when
  the frame was recorded.
- **`IRImageInfo.gpbenc` of a still taken by the camera**: the camera's clock at capture. It
  agrees with the time on the camera's screen (the thumbnail) on the six such files, to 2 s.
- **`IRImageInfo.gpbenc` of a still saved from a video**: the computer's clock when the still
  was first saved, months or years from the recording in the samples (and not always after
  it: a camera's clock can be ahead). The header row of its `IR.data`
  is the frame as recorded, byte for byte (32 of 32 stills against their videos), so the time
  of the picture is there. `read_is2` returns the first as `SavedDateTime` and the second as
  `CaptureDateTime`, with the frame's index in the video as `VideoFrameIndex`.

`ImageProperties.json` has a capture time too, and it is wrong on every file that has one:
Fluke's desktop software prints the milliseconds since midnight as if they were microseconds,
so the time of day is `floor(ms / 1,000,000)` seconds (10:57:39.400 reads `00:00:39`). That
rule explains the string on all 32 stills with the file. Its minimum, maximum, average and
centre temperature describe the first frame of the video, not the saved one, until the still
is saved again, and its emissivity is rounded to one decimal. Only its text fields (title,
comments, lens) are used.

### `VLImageInfo.gpbenc`

Sizes and corners in pixels of the visible picture.

| Field | Meaning |
|-------|---------|
| 1, 2 | Size of the full visible picture |
| 3, 4 | Size of the reduced visible picture (640x480; 320x240 on the PTi120). Not read |
| 9, 10 | Size of the thermal picture inside the reduced picture (400x300 on the Ti300, 480x360 on the Ti480P). Not set on the TiS75+ and PTi120 |
| 11, 12 and 13, 14 | Corner and size of the part of the full picture that the reduced one shows. Not set on the TiS75+ and PTi120. Not read: the reduced picture is not returned, `photo` is the largest |
| 15, 16 and 17, 18 | Corner and size of the part of the full picture that the thermal picture covers |
| 5 to 8 | Not identified |

`ThermalRegion` is the rectangle of fields 15 to 18, scaled from the size in fields 1, 2 to
the size of the photo (read from the JPEG: a TiS75+ says 640x480 here and stores a 1280x960
photo). Fields 9, 10 are in other units and are not used.

| File | Full picture | Thermal picture covers |
|------|--------------|------------------------|
| Ti480P, video or a still saved from one | 640x480 | 480x360 at 80, 60 |
| Ti300, video or a still saved from one | 640x480 | 400x300 at 120, 90 |
| Ti300, still taken by the camera at 0.36 m | 2560x1920 | 908x681 at 936, 907 |
| TiS75+, four stills | 640x480 | 400x300 at 120, 79 to 82 |
| PTi120 | 320x240 | 246x185 at 22, 42 |

In a video the rectangle is centred and the same in every file of a camera: nominal, with no
correction for the distance of the scene. A still taken by the camera holds the rectangle the
camera used for that shot: off centre by 110 pixels across and 287 down on the Ti300 still,
moving by a few rows from one TiS75+ still to the next.

### Markers

The standard markers are in `Markers/Standard/` (`Centerpoint`, `Centerbox`,
`Hotpoint`, `Coldpoint`; the TiS75+ and PTi120 have no centre box), the ones a user added in `Markers/UserDefined/Points/<id>.gpbenc`
and `Markers/UserDefined/Polygons/<id>.gpbenc`. The header row of `IR.data` and the
attachment of a video hold them too, as one message (their field 2): each field of it is a
slot (1 centre point, 2 centre box, 3 hot point, 4 cold point, 5 and up the user's) wrapping
one field whose number is the shape (1 point, 3 box, 5 polygon) and whose value is the marker.
`read_is2` reads the members, which are the markers as they are now; `read_is3` reads the
attachment.

| Shape | Positions | Properties |
|-------|-----------|------------|
| Point | Field 1 | Field 2 |
| Box | Fields 1 and 2: opposite corners, both inside the box | Field 3 |
| Polygon | Every field 1: its vertices | Field 2 |

A position is `{1: x, 2: y}` in detector pixels, so the pixel is `data[y, x]`; -1, -1 means
the camera did not compute it (the hot and cold point of a Ti300 or Ti480P in a video).

| Property | Meaning |
|----------|---------|
| 1 | An id: a GUID for a user's marker, the file name of its member |
| 2 | Name. `Centerpoint`, `Spotbox`, `P0`, `A0` from the camera; Fluke's desktop software translates the standard ones, so it identifies nothing |
| 3 | Likely whether the marker is shown: set on every user's marker and on the centre point (unless the desktop software hid it), never on the centre box; on the hot and cold point it is set on the TiS75+, whose screen shows them, and not on the Ti300 and Ti480P. Against it: it is also set on the hot and cold point of the PTi120 still, whose screen shows neither |
| 4 | 1 on standard markers, 0 on users'. Not read |
| 8, 9 | Emissivity and background temperature of a user's marker |
| 11 | Display options as XML (`<ConfigData>` with `ConfigDataItemKey` / `ConfigDataItemValue` pairs: `MarkerColor`, `LabelAlignment`, `DisplayTempOnLabel`, ...). Returned as a dict of strings. The value of `UserAnnotations` is an element, an empty `<annotations />` in every file seen, and reads as `""` |

Checked on the pictures: the hot and the cold point are the first pixel, in row order, with
the maximum and the minimum of the temperatures as this library returns them (clamped to the
range limits), on the 37 stills that have them. The centre point is at `((w-1)//2, (h-1)//2)`
on the Ti300 and Ti480P and at `(w//2, h//2)` on the TiS75+ and PTi120; `CenterTemp` is the
pixel of the marker (35.4 °C on the PTi120 sample, where its screen prints 35.1; the other
convention gives 33.6). That is the centre point of Fluke's desktop software: its JSON agrees
to 0.1 °C on the 16 stills whose JSON describes the saved frame. A camera's screen can print
something else: the one still a Ti300 took itself prints 260.7 where the marker pixel is
264.1 (the mean of the 2x2 block at the marker is 260.74; one sample). Marker positions do not change within a video. Shapes other than these three
were never seen and are left out.

### Annotations

`Annotations/ImageAnnotations.xml` holds the notes entered on the camera:
`<annotations><anncat name="..." type="..."><it checked="true">text</it>...</anncat></annotations>`.
`read_is2` returns one dict per `<it>`. XML in these files is parsed only when it declares no
DTD or entity; a damaged one reads as no notes.

## `IR.data` layout

`uint16` little-endian, `width * (height + 1)` values.

- **Row 0 is a header**: a protobuf message padded with zeros. In a frame of a video, and in a
  still saved from one, it holds the
  frame's own `IRImageInfo` (field 1: when it was taken, its index if it comes from a video,
  the colour scale and the distance at that moment), the markers (field 2) and `VLImageInfo`
  (field 7). A row counts as a header when field 1 holds the fields 1 and 2. Field `1.2` is
  `511 - n`, where `n` is the number of the measurement range the frame was taken in (see
  below). This was inferred, not read anywhere: it holds on
  the 12 reference files that have the header (511 and 507 on a Ti300, 511 and 509 on a
  Ti480P; all of them stills saved from a video, so the rule was never seen on a still
  straight from one of these cameras), and on the 11 of them with a SmartView export any range with a different curve is
  wrong by 70 °C or more. Ranges 0 and 2 of a Ti300 share one curve and differ only in their
  limits, so its five 511 files fit both (the hottest one is at 26 °C). Its videos settle it:
  where the frames say 511 the reference exports are capped below 90 °C, where they say 509
  they go on to 260 °C (see `docs/is3_video_codec_notes.md`). The one `IR.data` still in the
  samples that a camera took itself (a Ti300, in 2018) has a different, non-protobuf header
  and a single calibration, so nothing needs selecting. That is not an older firmware: the
  same camera, with the same `CameraInfo` field 21, recorded videos with the protobuf header
  37 minutes later.
- **Rows 1..height** are the radiometric counts, row-major.

### Calibration

`CalibrationData.gpbenc` has one field-3 message per measurement range:

| Field | Meaning |
|-------|---------|
| 1 | Range number `n`, the varint as stored: 0, 2, 4 on a Ti300; 0, 2 on a Ti480P. Read as a `sint` these are 0, 1, 2 (first, second, third range); the `511 - n` rule and the code use the stored value |
| 3, 4 | Calibrated range, °C (e.g. -20, 650): `MeasurementRange` |
| 5, 6 | Hard limits, °C (e.g. -30, 660). SmartView clamps temperatures to these and marks values outside 3..4 with `~`. One exception seen, in videos: range 0 of a Ti300 says 90 here, and the reference exports stop at 85. That 85 is Fluke's desktop software: most `.is2` files it saved from those videos hold 85 in this field, next to a copy of the video's calibration that says 90 (see `docs/is3_video_codec_notes.md`). The reader follows whichever the file holds. |
| 9 (repeated) | Curve segment: `1` = T low, `2` = T high, `3` = c, `4` = b, `5` = a |
| 2, 7, 8 | Not identified |

Fields 5 and 6 are returned as `RangeLimits`. At the top level, field 2 repeats the
calibration date of `CameraInfo` and field 1 is not identified.

Each segment says `counts = a*T² + b*T + c` for a blackbody at `T` °C between T low and T high.
The segments join continuously; the first one (-273.1 to -180 °C) has all coefficients at 1e-9
and is a placeholder. Ranges differ in gain: on the Ti300 the -20..650 °C range has roughly
one twelfth of the counts of the -20..80 °C range for the same temperature, which is why the
range has to be known.

Cameras using the newer layout still ship this file, with every value set to -1.0.

### Counts to temperature

With effective emissivity `e` and background temperature `T_bg`, the sensor sees

    counts = e * S(T_object) + (1 - e) * S(T_bg)

where `S` is the calibration curve. SmartView works in whole counts, so
`T_object = S⁻¹(round((counts - (1 - e) * round(S(T_bg))) / e))`, followed by the clamp to the
hard limits. With both roundings every exported value is reproduced to the export's 0.1 °C
rounding (0.025 °C mean, 0.05 °C at most, over 1.2 million cells) on every reference file:
nine from a Ti300 (17 to 660 °C, emissivity 0.27 to 0.67) and three from a Ti480P (22 to
366 °C, emissivity 0.95). Without them a quarter of the cells are off, by up to 0.27 °C.
Rounding only one of the two terms, or rounding down or up, does not reproduce the exports.

A pixel's temperature depends on its count alone, so the library works the formula out once
for every count value between the lowest and the highest of the picture and looks the pixels
up, unless the counts span more values than the picture has pixels. The numbers are the same
bit for bit; a 640x480 picture takes 1 ms instead of 23.

Applying the correction to temperatures with a T⁴ law instead, as earlier versions did, is only
a good approximation near the background temperature: at 620 °C and emissivity 0.27 it is off
by 160 °C.

The library uses `e = emissivity * transmission`, which treats a window as a grey body at
background temperature. Every `IR.data` reference file has transmission 1, so this part is
unverified.

### Frames saved from a video

SmartView can save one frame of an `.is3` video as an `.is2`. Such a file holds the frame as
the video has it (`IR.data` with its header row) and the video's calibration, plus
`AttachmentsList/FlukeAttachments.gpbenc` (the video's attachment), `TrackNumbers/`,
`Images/Main/CurrentControlImage` and `PrivateProperties.xml`. The attachment is what tells
such a still from one the camera took, which decides whose clock `IRImageInfo.gpbenc` holds
(see "Dates and times"); nothing else of these is read.

SmartView's own temperature export of the three Ti480P frames used as references is wrong:
it writes 480x360 cells for a 640x480 frame, and they are the first 172,800 values of the
frame in file order, so every exported row is cut at the wrong length and the last 210 rows
of the frame are missing. Read in file order the values agree with this library to the
export's rounding. Eight Ti300 frames saved from a video with an earlier SmartView export
completely.

The rows those exports miss are covered another way: 1487 whole frames of a Ti480P video,
decoded as described in `docs/is3_video_codec_notes.md` and converted with this code, match
that video's temperature export on all 480 rows (0.014 °C at most).

## `CalTempDataRex.gpbenc` layout

A protobuf message. Field 4 holds the frame as unpacked repeated varints, which is why the file
is ten times larger than the pixel count:

| Field | Meaning |
|-------|---------|
| 1 | `1` emissivity %, `4` background °C, `5` transmission %. Not read: `IRImageInfo` holds the same values |
| 4.11 | Pixels, row-major, signed (`int64` varints). Values are counts relative to an internal reference, so they are routinely negative; -1 is an ordinary value. |
| 4.12 | The palette in use: 256 colours, coldest first, each `0xAARRGGBB` in a signed 64-bit varint. Returned as `PaletteColors` |

How counts become temperatures differs between the two models seen, and is only partly solved.

**TiS75+**

- `4.4`: 16384 entries, absolute count to temperature in tenths of °C (-30.0 to 155.0),
  identical in every file of the same camera.
- `7.23`, `7.24`, `7.27`: internal temperatures in hundredths of °C, changing from shot to shot.
- Temperature is `lut[pixel + zero] / 10`. The `zero` that reproduces SmartView sits about
  50 counts (1.5 °C) below the LUT position of `7.27`. That offset is empirical: it was fitted
  on four exports from one camera, where it leaves 0.06 to 0.29 °C of mean error. The spread
  (40 to 54 counts across the four files) says the real rule involves something else too,
  possibly `7.23`. The camera does not agree with the export either: the centre, maximum and
  minimum printed on the screen of the four stills (their thumbnails) are 0.8 to 1.5 °C above
  what the export, and so this library, gives. Which of the two Fluke sources is right is
  not established; the library follows the export.

**PTi120**

- `6.18`: reference temperature in hundredths of °C. A pixel value of 0 is exactly this
  temperature in the one reference export (21.10 °C).
- `4.4`, `4.6`, `4.8`, `4.10`: four 2100-entry tables mapping temperature (-30 to 180 °C in
  0.1 °C steps, see `6.15` and `6.16`) to counts. All four cross at 20.5 °C (`6.9`). `4.2` lists
  seven temperatures (0 to 65 °C), presumably the camera temperatures the tables belong to.
- Using a table directly gives the right shape but the wrong slope: the pixel counts need a
  gain of about 0.85 first, and one sample cannot tell which table and which gain are right.
  The library therefore uses a straight line through the reference, `T = ref + 0.02534 * pixel`
  (0.07 °C mean error on the 19 to 37 °C reference). It will drift on scenes far from ambient.

More PTi120 or TiS75+ files with their SmartView exports, ideally of hot scenes and with a
different emissivity setting, would settle both.
