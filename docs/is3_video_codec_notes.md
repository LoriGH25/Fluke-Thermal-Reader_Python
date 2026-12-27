# .is3 thermal video: format notes

A Fluke `.is3` video is a Matroska file whose thermal track uses a proprietary codec,
`V_FLUKE/HUFF`. This document describes the container and the codec. Both were worked out
from a single Ti480P video and then checked on 113 videos from two cameras, that one
included (68 from a Ti480P, 45 from a Ti300), most of them against a per-frame temperature
export of the same video. Two of the Ti300 files are the same recording under two names
(4,558 frames): the counts in this document are counts of files, so there are 112 different
recordings and 402,396 different frames behind them.
Nothing here comes from Fluke documentation or a reference decoder, because none was found
(see "Prior art" below).

`read_is3_frames()` decodes the thermal track as described here (`decode_frame` in
`fluke_thermal_reader/_huff.py`); `read_is3()` extracts the visible-light track, the audio track
and the metadata; `read_is3_frame_info()` reads what the header of each frame says.

## Container

`.is3` is a standard **Matroska (MKV)** container (EBML header, `DocType: matroska`). It has:

- A **visible-light track**, `V_MPEG4/ISO/AVC` (standard H.264/AVC), `640x480` on both
  cameras. Fully standard: decodable and playable by anything that reads H.264. This is what
  `read_is3()` extracts, written out as a raw Annex-B elementary stream
  (`<name>_visible.h264`). The stream has no timing of its own, so give ffmpeg one when
  muxing to `.mp4`: `ffmpeg -framerate <FrameRate> -i x.h264 -c copy x.mp4`, with the
  `FrameRate` that `read_is3()` returns (see "Frames and time" for why not 9).
- A **thermal track**, `V_FLUKE/HUFF`, declared one row taller than the image: `640x481` on
  the Ti480P, `320x241` on the Ti300. Row 0 is a header, see below.
- In 10 of the 113 videos, an **audio track** (`A_PCM/INT/LIT`: 16-bit samples, one channel,
  8000 Hz) numbered between the two. It has its own number of blocks, in 9 of the 10 more
  than there are pictures: tracks are told apart by codec id, and `FrameCount` is the number
  of blocks of a video track (the two video tracks have the same number in every video). Its
  blocks end to end are one stream without gaps, which `read_is3()` writes as
  `<name>_audio.wav` (sample for sample what PyAV decodes from the same file, in all 10).
  Audio in any other form was never seen and is not written.
- An **attachment** named `FlukeAttachments.gpbenc` (`application/protobuf`): a protobuf
  message that bundles the same messages an `.is2` archive stores as separate members (see
  `docs/is2_format.md`, which has their fields). Field 1 is `IRImageInfo`, field 2 the
  markers, field 4 `CameraInfo`, field 5 `CalibrationData`, field 7 `VLImageInfo` (see
  "Visible and thermal picture together"). Field 6 is a 640x480 JPEG (21 to 57 KB, absent in
  one video): the camera's screen before the recording started, the thermal picture full
  screen on the Ti300, inside the visible one on the Ti480P. `read_is3()` returns it as
  `preview`. Fields 11, 12 and 13 exist only in the one video that other software rewrote and
  are not identified.
  It is the last element of the file in every video, so a file cut short between two elements
  has none: a file without it is refused.
- The attachment describes the camera some time before the recording, not its first frame:
  the clock in its `IRImageInfo` is 2.3 to 551 s (median 51 s) earlier than the one in the
  header of frame 0. What that moment is was not established. Its emissivity, background
  temperature and transmission are those of every frame (see "The header row").

Frames and time:

- The blocks of a track are its frames in file order. Thermal frame *i* is the *i*-th block of
  the thermal track.
- A keyframe comes after 9 frames at most. 44,841 of the 45,534 gaps between keyframes are 9
  frames long; the others are 1 to 8. The first frame of every video is a keyframe. The
  decoder goes by the first byte of the frame (see below), not by the Matroska keyframe flag.
- **The time stamps of the pictures are not measurements.** Picture *i* of both video tracks
  is stamped `round((i + 1) * 1000 / 9)` ms, in every video, whatever time passed. The
  camera's clock is in the header of each thermal frame (see "The header row"), and it tells
  another story: the Ti300 records 7.3 to 8.4 pictures a second in 41 of its 45 videos
  (median 7.6; it stalls for 0.5 to 3.4 s now and then and does not catch up), the Ti480P
  8.97 to 9.00 in 67 of its 68 (the other one has a single gap of 74 s). Played at 9 frames a
  second, a Ti300 video runs up to 23% too fast.
- The Segment `Duration` is `(FrameCount + 1) / 9` s in a video without audio, up to 120 s
  short of the time that passed. In a video with audio it is the length of the audio (plus
  its last block). The audio is real time: its length agrees with the span of the frame clocks
  to 3 s in all 10 (the `Duration` itself to 5 s). This is why `FrameCount / Duration` is 7.4 to 7.8 in nine of them.
- `read_is3()` returns `StartDateTime`, `EndDateTime` and `FrameRate` from the clocks of the
  first and the last frame; `read_is3_frame_info()` gives the clock of every frame. The
  stamping has a rhythm of its own (on the Ti480P a cycle of 9 frames, about a second), so a
  single frame's time is good to a few tenths of a second, while the time between frames far
  apart is right.

### Visible and thermal picture together

The two video tracks have the same number of frames, stamped alike, so frame `i` of one goes
with frame `i` of the other. The visible camera sees more than the thermal one. `VLImageInfo`
(attachment field 7; its fields are in `docs/is2_format.md`) says how much, in pixels of the
visible picture: fields 15 and 16 are the corner and fields 17 and 18 the size of the part
the thermal picture covers.

| Camera | Visible picture (1, 2) | Corner (15, 16) | Size (17, 18) | `ThermalRegion` |
|--------|------------------------|-----------------|---------------|-----------------|
| Ti480P | 640x480 | 80, 60 | 480x360 | 80, 60, 560, 420 |
| Ti300 | 640x480 | 120, 90 | 400x300 | 120, 90, 520, 390 |

Every video of a camera holds the same values, in the attachment and in the header of every
frame, so this is the camera's nominal geometry, not a correction for the distance of the
scene. (A still taken by the camera does hold a rectangle of its own, off centre.)
Checked by fitting the edges of a hot thermal frame on those of the visible frame, in 7
videos of each camera: the best overlay is the rectangle moved by 2 to 6 pixels across and
up to 10 down, at a scale of 1.00 to 1.02. `read_is3` returns the rectangle as
`ThermalRegion`.

A Matroska reader that knows H.264 (PyAV 19 was tried) opens an `.is3` as it is, decodes the
visible track and seeks in it by time; it lists the thermal track as a stream of unknown
codec and leaves it alone.

### Reading the container

Two things a reader of the container has to allow for:

- One video, apparently rewritten by other software (its attachment holds other fields),
  declares a Segment 12 bytes longer than the file. Nothing is missing from it: its last
  element ends exactly at the end of the file. So an element that is entered ends where its
  parent does at the latest, while an element that is read as a whole and runs past the end
  means a truncated file.
- Matroska allows an unknown size (all size bits set) on Segment and Cluster. The reader
  accepts one on the elements it enters (Segment, Info, Tracks, Cluster, BlockGroup,
  Attachments); on any other element it is taken as damage. None of the 113 videos has one.

## Thermal track

A decoded frame is `width * rows` `uint16` samples (640x481 or 320x241) laid out like an
`.is2` `IR.data` payload (see `docs/is2_format.md`): row 0 is a zero-padded protobuf header,
the other rows are the radiometric counts. Each `V_FLUKE/HUFF` block holds one frame, and its
first two bytes say how:

| Bytes 0-1 | Frames | Kind |
|-----------|--------|------|
| `01 01` | 45,647 | Keyframe: Huffman-coded differences to the previous sample |
| `00 01` | 361,284 | Delta frame: Huffman-coded differences to the previous frame |
| `02 00`, `02 01` | 18, 1 | Stored frame: the samples as they are |
| `00 00` | 4 | The previous frame again |

(Counts over the 406,954 thermal frames of the 113 videos.)

### Coded frames

```
[2 bytes]      frame marker: 0x01 0x01 for a keyframe, 0x00 0x01 for a delta frame
[2 bytes]      int16 LE: N = number of Huffman table entries
[N * 6 bytes]  N table entries, each 3x int16 LE: (code, code_length, value)
[remainder]    the bitstream, padded with up to 15 bits
```

- **Bit order.** The bitstream is read least significant bit first within each byte. An entry
  matches when the next `code_length` bits (1 to 16), the first one read being bit 0, equal
  the low `code_length` bits of `code` taken as unsigned. Read that way the entries form a
  complete prefix code in every frame: no conflicts and a Kraft sum of exactly 1.
- **Escape.** The last table entry is an escape: the 16 bits that follow it in the bitstream
  (least significant first) are the symbol itself. It is recognised by its position; its
  `value` is -1, and an ordinary entry with value -1 can exist next to it.
- **Samples.** A frame is `width * rows` symbols in raster order, header row included. In a
  keyframe `sample[k] = (sample[k-1] + symbol[k]) mod 65536`, starting from 0 and running on
  across row ends. In a delta frame `sample[k] = (previous_frame[k] + symbol[k]) mod 65536`,
  where the previous frame is the one before it in the file, whatever its kind.
- A delta frame with `N = 2` (a 1-bit code for 0 and the escape) repeats the previous image
  and only updates the header: 574 of the 1331 delta frames of the first video. (In 2 of the
  132,388 such frames a run of 32 samples changes too, through the escape.) `N` otherwise
  goes up to 4088 entries.

### Stored frames

```
[2 bytes]               0x02 0x00 (Ti300) or 0x02 0x01 (the one seen on the Ti480P)
[2 bytes]               not used: see below
[width * rows * 2]      the samples, uint16 LE
```

The payload is exactly `4 + 2 * width * rows` bytes long. The camera stores a frame this way
where coding it would not pay. Of the 19 seen:

- 10 are the first frame after the Ti300 switched from its middle to its high measurement
  range (header flags 509 to 507), where every count drops about tenfold;
- 5 are the good frame that follows a frame that is not a picture (next section), and 3 are
  such frames themselves;
- 1 (the Ti480P's) is an ordinary frame between ordinary frames, for no visible reason.

The delta frames after a stored frame are differences from it: decoded that way, the headers
of all 72 such frames continue the frame counter, and the last of them equals or nearly equals
the keyframe that follows; decoded from the frame before the stored one, none does.

Bytes 2-3 are left over: on the Ti300 they hold the `N` of the last coded frame before (18 of
18); on the Ti480P frame they hold 70 after a frame with `N = 73`. Nothing reads them.

### "Unchanged" frames

Seen 4 times, always as exactly these bytes:

```
00 00 | 01 00 | 00 00 01 00 00 00 | zeros: one bit per sample, padded to 16 bits
```

That is a table with the single entry (code 0, length 1, value 0), not an escape this time,
and a stream of 0 bits: every difference is 0, so the frame is the previous one again. The
delta frames after it, decoded from that, have the right headers (7 of 7) and lead exactly to
the next keyframe. All four follow a frame that is not a picture, in pairs, so the form has
never been seen after a real picture. The reader accepts these exact bytes and refuses any
other `00 00` payload.

### The header row

Row 0 is the same header as in an `.is2`: a protobuf message with fields 1, 2 and 7, then
zeros. Field 1 is an `IRImageInfo` of the frame itself, field 2 the markers, field 7
`VLImageInfo` (`docs/is2_format.md` has the fields of all three). What the frame's own
`IRImageInfo` says:

| Field | Meaning | Over the 406,937 frames with a header |
|-------|---------|---------------------------------------|
| `1.1` | Index of the frame | Equal to its position in the track in every frame |
| `1.2` | 511 minus the number of the measurement range | 511, 509 and 507 for ranges 0, 2 and 4 of the Ti300 (-20..80, -20..250 and -20..650 °C), 511 and 509 for the two of the Ti480P (-20..100 and -20..1000 °C) |
| `1.3` | The camera's clock when the frame was recorded | Increases from each frame to the next; no video crosses midnight |
| `1.10` to `1.12` | Emissivity, background temperature, transmission | Never differ from the attachment's |
| `1.13.1` | Blend level | Differs from the attachment's only in the video other software rewrote. Not returned per frame |
| `1.14.6`, `1.14.7` | The colour scale the camera was showing | Not set in 29 frames of 10 videos: two or three frames near some changes of range of a Ti300, 13 of the 29 before the change |
| `1.19.1` | Distance, millimetres | -1 (none) in 1,514 frames, all in one video |

A video changes range as the scene heats up (151 changes in the 113 videos). The image rows
become temperatures exactly as in an `.is2`, with attachment field 1 as `IRImageInfo` and
field 5 as `CalibrationData`: since the measurement parameters never change within a video,
taking them from the attachment is the same as taking them from each frame.

`read_is3_frame_info()` returns the index, the clock, the range, the colour scale and the
distance of each frame. The header is the first row of the frame and the frame is coded from
its first sample on, so the reader decodes that row alone: 0.3 ms a frame, against 2.5 to 5
for the whole frame. Markers (field 2) and `VLImageInfo` (field 7) are the same in every frame
of a video and come from the attachment.

### Frames that are not pictures

In 19 of the 45 Ti300 videos, and in none of the 68 Ti480P ones, the camera recorded frames
that are not pictures: 27 frames in 22 places, one at a time or up to three in a row. There
are two kinds:

- **A stretch of the camera's memory in place of a frame** (17 frames, in 12 videos). The
  first row is not a header and the "image" is noise with a few structured runs. It arrives
  by every route: stored frames (3), keyframes (3), delta frames (7) and the "unchanged"
  frames that repeat those (4).
- **A picture that stops part way** (10 frames, in 9 videos). The header is right and the
  rows down to some point are the picture (they equal the next frame's); from there on come
  some 15 stray values (1, 4, 15, 15360, 20480, 30720, 40960...) and then counts of 0 to the
  end of the frame. No measurement gives a count of 0: over all the other frames the lowest
  count is 259.

It is the camera that recorded them, not the decoder that misreads them:

- Three of them are stored frames, which involve no decoding at all.
- In 15 of the 22 places the next frame is a delta frame, coded as a difference from the bad
  one: decoded that way it is a picture again, with the right header. (In the other 7 the
  next frame is a stored frame or a keyframe.)
- The same bytes turn up in different videos: 22 identical bytes at the start of a stored
  frame of one video and 12 bytes into a Huffman-coded keyframe of another, and a 16-byte
  run (`01 4e 49 43 65 00 00 00 ...`, the start of the header row of the `.is2` a Ti300 takes itself) in
  11 of the 13 different frames (all 3 stored ones, 2 of the 3 keyframes, 6 of the 7 delta
  frames), at different offsets. A keyframe is a running sum, so finding them
  75,000 samples into one means everything before was summed right.
- The exports hold nonsense in the same frames (10 to 85 °C noise in a 250 °C scene).

`read_is3_frames` yields such a frame as all `NaN`, with a warning: a frame whose first row
is not a header (a message whose field 1 holds the numbers 1 and 2), or that holds a count of
0. The frame keeps its place, so indices still match the visible track and the time stamps.

## How it was checked

All 406,954 thermal frames of the 113 videos were decoded and converted. Every coded frame
has a complete prefix code and uses its bitstream up to at most 15 padding bits; every frame
that is a picture has a header whose field `1.1` is its index. Decoders written from
these notes alone, sharing no code with the package, give the same samples bit for bit on all
1498 frames of the first video and on the frames around those that are not pictures, and
confirm what is said above about stored and "unchanged" frames on the 333 frames around them.

87 videos have a per-frame temperature export that could be read (`T_matrix`
in a `.mat` file, in several layouts: `uint16` scaled between 10 and 600 °C, or `float64`;
whole frames, or the top-left 240x180 of a Ti300 frame; some rounded to 0.1 °C). Converted
with `_common.read_ir_data`:

| Camera | Videos | Export | Frames compared | Agree on every exported pixel | Mean error | Largest error |
|--------|--------|--------|-----------------|-------------------------------|------------|---------------|
| Ti480P | 62 | not rounded, whole frame | 224,360 | 219,114 | 0.003 to 0.005 °C | 0.014 °C |
| Ti300 | 12 | not rounded, top-left 240x180 only | 43,111 | 43,111 | 0.002 to 0.005 °C | 0.014 °C |
| Ti300 | 13 | rounded to 0.1 °C, whole frame | 49,733 | 49,720 | 0.025 °C | 0.061 °C |

(Mean error per video, over the frames that agree. The `uint16` exports have a step of
0.009 °C; rounding to 0.1 °C alone allows 0.025 °C mean and 0.05 °C at most.) Whole Ti300
frames were compared only with the exports rounded to 0.1 °C: the 12 others hold 56% of the
frame. The frames
that agree span 10 to 600 °C, both emissivities the videos were taken with (0.95 and 0.67)
and every measurement range: 23,162 Ti480P frames in the low range and 195,952 in the high
one; 11,083, 40,515 and 41,233 Ti300 frames in its three.

The other 26 videos were only decoded: 19 have no export, 4 have one that was not at hand,
and 3 have a file that holds one value everywhere.

Pixels the export holds at an end of its scale (10 or 600 °C, where it only says "beyond")
were left out; in the frames that agree, the decoded frame is beyond there too.

**One difference in the conversion.** In the low range of the Ti300 (flags 511) no export
goes above 85.0 °C, while the file gives 90 °C as the limit of that range and the reader
follows the file. In 1,525 frames of 18 videos, 45,983 pixels therefore read between 85 and
90 °C here and 85.0 in the export; they were left out of the comparison, and every other
pixel of those frames agrees. It lasts 1.4 to 24 s per video (10 s typically), until the
camera changes range; counting the videos without an export, 34 of the 45 Ti300 videos have
such frames (3,147 frames).

The 85 is Fluke's desktop software, not the camera. All 44 videos as the camera wrote them
hold 90. Of the 28 `.is2` stills that software saved from these videos, 22 hold 85.0 as this
limit in their own `CalibrationData` next to a copy of the video's attachment that says 90.0
(the two messages differ in that one number), 5 hold 90 in both, and 1 holds 85 in both: it
comes from the one video the software rewrote, whose attachment says 85, and there reader
and export agree. No rule on the fields of a range gives 85 here without contradicting
another range: the exports go up to 260.0 °C in the Ti300's middle range and to 110 °C in
the Ti480P's low one, as the files say. So the reader follows whichever limit the file
holds. The two lower ranges of the Ti300 share one calibration curve, so a reading of 85 to
90 °C in a low-range frame is what the same count gives in the next range: a measurement
above the calibrated 80 °C, cut at 90 here and at 85 in the exports.

### Where the exports are wrong

5,259 of the 317,204 compared frames differ from their export, by anything from 1 °C to
hundreds. They are exactly the frames that depend on a table containing the code word of
sixteen 1 bits (`code` = -1, `code_length` = 16): the frame that has it, and the delta frames
after it up to the next keyframe or stored frame. All 5,259 compared frames of that kind
differ, in 61 videos of both cameras, and none of the 311,945 others does. (13 more frames of
that kind, in 3 videos, were not compared: there the export holds its 10 °C floor on every
pixel of an ordinary 10 to 430 °C picture.)

So the software that wrote the exports apparently mishandles that code word, and a decoder
that follows these notes will differ from it on such frames. In the first video these are 11
of 1498 frames (186 to 188 and 523 to 530), and there the export can be seen to be the wrong
side by itself:

- In frame 186 `T_matrix` is, from the first symbol coded with that code word on, an exact
  copy of its own frame 185, while the decoded frame keeps changing like its neighbours.
- In frames 523 to 530 `T_matrix` turns noisy (twice the pixel-to-pixel roughness of the
  decoded frames and of the keyframes on either side) and has pixels at the export's 10 °C
  floor in a 19 to 171 °C scene.

Over all the videos, 2,447 of the 5,259 frames have export pixels at an end of its scale (10
or 600 °C) where the decoded frame has none, 464 of them on more than half the frame. No
frame that agrees has one.

### Not established

- Videos from cameras other than these two, and from other units of these models.
- Why Fluke's software lowers the limit of the Ti300's low range from 90 to 85 °C and what
  it goes by, and so whether other units or models are treated the same way.
- Why a Ti300 records fewer than 9 pictures a second, and why the container says 9 anyway.
- What moment the attachment describes (see "Container").
- The header fields listed as not identified in `docs/is2_format.md`.
- What an "unchanged" frame looks like after a real picture.

## Implementation

The codec is a module of its own, `fluke_thermal_reader/_huff.py`: `decode_frame` takes the
bytes of a frame and the frame before it and returns the samples. It builds a table indexed by
the next 16 bits of the stream, which gives a symbol and the bits it takes in one lookup.
Looking up all the symbols of a frame, and summing them, are NumPy operations. What NumPy
cannot do in one operation is find where the symbols start, because each start depends on the
lengths of all the symbols before it. A Python loop that goes from one symbol to the next does
it for a first row. A whole 640x480 frame read that way takes about 30 ms, so a whole frame is
read in one of two other ways when it can be:

- **A frame that repeats the one before it** but for a few samples has a 1-bit code and a
  stream of under 1.25 bits a sample (37% of the Ti480P's frames, 26% of the Ti300's).
  Nearly all its symbols are that code, and any other symbol starts with the other bit, so
  only the bits that differ from the code are looked at, each as if a symbol started there.
  The real ones are the first, then the first at or after the end of the real one before it.
- **Any other frame of 20,480 samples or more**: read from any bit, a Huffman stream gives a
  few wrong symbols and then the real ones. The stream is cut into stretches of about 160
  symbols and each is read by a walker that sets off a quarter of a stretch before it. All the
  walkers hop at once, in a few NumPy operations, and a hop is two symbols where the next 16
  bits hold two, which is nearly always. The hops of a walker are then checked against the
  *chain*, the one path of symbols that starts at bit 0. What a hop takes depends on the bit
  it starts from and on nothing else, so two paths that share a bit are the same from there
  on. The chain enters a stretch where it left the one before; if the walker of the stretch
  stood on that bit, or on the end of the symbol that starts there, the walker's hops from
  there on are the chain's, and so is the bit at which it leaves. Where the chain is on no
  walker's hops, the Python loop reads it until it is on some again. So nothing is taken on
  trust: where the walkers were only decides how much is left to the loop, which over the 113
  videos was 0.13% of the symbols of the Ti480P's frames and 0.14% of the Ti300's (at most
  29% of a frame). A smaller frame is left to the loop, which is as fast on it.

The three ways give the same samples: they were compared with the loop alone on every frame
of the 113 videos, as whole frames and as first rows, and through `read_is3`,
`read_is3_frames` and `read_is3_frame_info` (temperatures, `NaN` frames and warnings
included). No frame of those videos is refused, so that they refuse the same frames rests on
made-up and damaged ones: about 300,000, the same outcome on each. The tests hold frames built
for the cases that matter: walkers that are out of step, that are stopped before the end of
their stretch, or that the chain meets between the two symbols of a hop, a last stretch of one
bit, the shortest and the longest stream a frame can have.

Decoding and converting a frame takes about 5 ms at 640x480 and 2.5 ms at 320x240; with the
loop on every frame it took 32 and 9. A repeated frame decodes in 0.6 ms, another in
6 ms at 640x480 and 3 ms at 320x240, and the conversion to temperatures, done once per
count value and not once per pixel (see "Counts to temperature" in `docs/is2_format.md`), takes
1 ms at 640x480. What stays slow is a frame in which walkers cannot fall into step: long runs
of a code of several bits that reads as itself from other bits too, or a damaged frame that ends
in zeros. The loop then reads most of it, in up to twice the time it would take alone. No frame
of the 113 videos is like that: an encoder gives a symbol with long runs a code of 1 bit. (Codes
that all have the same length are no such case: when the lengths of a table share a factor, the
walkers set off on multiples of it.)
Runs of frames do not depend on each other, so several processes can each decode their own:
the 1498 frames of the sample take 8 s in one process, 4 s in four and 3 s in eight.

A whole video does not fit in memory as `float64` (1498 frames of 640x480 are
3.7 GB), so frames are produced one at a time. To decode frame *i* alone the reader goes back
to the last frame that is not a delta (a keyframe or a stored frame) and decodes from there.
`read_is3_frame_info()` walks the same chain but stops each frame after its first row
(`limit` in `decode_frame`): a symbol takes 32 bits at most, so the first `4 * width` bytes
of the bitstream are enough.

The decoder is strict, because all of this rests on two cameras: a frame marker other than
the five above, a stored frame of another length, a `00 00` frame in any other form, a table
that is not a complete prefix code, or a bitstream that does not end within its last 16 bits
raises an error instead of yielding numbers.

## Prior art

No public documentation, SDK reference, or open-source decoder for `V_FLUKE/HUFF` was found
(checked general web search; the one related project found, a GitLab repo for extracting
`.is2` frames from `.is3`, explicitly relies on Fluke's own Connect/SmartView software to do
the extraction — it does not decode the codec itself).
