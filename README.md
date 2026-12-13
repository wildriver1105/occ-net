# occ-net

A two-camera experiment rig for occupancy networks on macOS: capture from an
Insta360 GO 3 and an iPhone (Continuity Camera), calibrate them into a common
frame, lift depth into 3D, and fuse everything into a log-odds occupancy grid
you can export as a mesh.

Everything runs locally on Apple silicon (MPS).

---

## Current status of your hardware

| Piece | State |
|---|---|
| iPhone (Continuity Camera) | **Detected** as AVFoundation device `[1] iPhone Camera` |
| MacBook built-in camera | **Detected** as `[0] MacBook Pro Camera` |
| Insta360 GO 3 | **Connected over USB but not a camera yet** — see below |
| Camera permission (TCC) | **Not granted** — see below |

### 1. Put the GO 3 into webcam mode

This is *not* a permission problem. The GO 3 is enumerating with USB interface
class `255` (vendor-specific), which is its file-transfer mode. A UVC webcam
reports interface class `14`, and would appear in `occnet devices`.

To fix it: keep the camera **in the Action Pod**, connect the Pod by USB-C, and
on the USB-mode popup on the Pod's touchscreen choose **Webcam** (needs camera
firmware 1.2.7 or newer). Then:

```bash
uv run occnet devices
```

`Insta360 GO 3` should now be listed. In webcam mode the Pod controls resolution
and FOV from the host, so in-camera settings are disabled — that is expected.

### 2. Grant camera permission

macOS blocks capture until the *host application* has camera access. Right now
OpenCV reports `not authorized to capture video`.

Open **System Settings → Privacy & Security → Camera** and enable the app you
run `occnet` from (Terminal, iTerm, VS Code, Claude…). Quit and relaunch that
app afterwards — the permission is only picked up on a fresh process tree.

Then confirm everything at once:

```bash
uv run occnet doctor
```

### 3. If the GO 3 stays stubborn, use the built-in camera

The pipeline does not care which cameras it gets. A ready-made fallback config
pairs the MacBook's built-in camera with the iPhone:

```bash
uv run occnet preview -c configs/rig-builtin.yaml
```

Everything below works identically with `-c configs/rig-builtin.yaml`.

---

## Quick start

```bash
uv sync
uv run occnet doctor
uv run occnet preview
```

`preview` opens both cameras side by side with live FPS and inter-camera skew.
`q` quits, `s` saves a snapshot pair.

### Picking cameras

You do not have to name them. `--all` (or `cameras: all` in a config) scans at
startup and uses every camera it finds:

```bash
uv run occnet watch --all
uv run occnet watch -c configs/rig-all.yaml
```

This is usually the better choice on macOS, because **AVFoundation reorders its
device list at runtime**. Connecting an iPhone as a Continuity Camera can move
the built-in camera from index 0 to index 1, so any index written into a config
goes stale — and you silently open the wrong camera. Roles (`builtin`,
`iphone`, `insta360`) are matched against a fresh scan every run, and the
`ffmpeg` backend addresses devices by name rather than index.

`occnet doctor` opens every configured camera **at once** and reports each
camera's frame rate and mean image level, which distinguishes "no frames" from
"frames arriving, but black".

### Seeing inference without a camera

`occnet play` runs the same depth and occupancy stack over a video file, so it
needs no cameras and no camera permission. It is the fastest way to see what the
model actually produces.

```bash
uv run occnet play myclip.mp4
uv run occnet play                                   # renders a synthetic test clip
uv run occnet play myclip.mp4 --out out/annotated.mp4 --no-window
```

Three panels: the frame with a near-field alert overlay, the metric depth map,
and a top-down BEV occupancy map with range rings.

Depth colours run **red = near, blue = far**, and the scale spans what the frame
actually contains rather than the full volume — a desk scene at 1–2 m inside an
8 m grid would otherwise land entirely in the orange band and read as flat. The
colour bar in the corner always states the two endpoints in metres. Pass
`--absolute-colors` to compare frames on one fixed scale instead.

A video carries no calibration, so `play` assumes a plain pinhole camera at
`--hfov` degrees — depth is only as metric as that assumption. By default
`--auto-range` sizes the occupancy volume from the clip's own depth
distribution; a grid that does not cover the observed depths silently drops
every point and looks like an empty reconstruction.

Measured at 960px wide on Apple silicon: ~13 fps, of which ~25 ms is the depth
model and most of the rest is free-space carving (lower it with
`--carve-stride`).

## The pipeline

```
cameras ─▶ capture ─▶ undistort ─▶ depth ─▶ lift to 3D ─▶ log-odds fusion ─▶ mesh
          (threaded)  (calib)    (mono/    (point cloud   (voxel grid)     (marching
                                  stereo)   in rig frame)                    cubes)
```

### Step 1 — calibrate

Metric 3D needs real intrinsics. Print the target, then solve each camera:

```bash
uv run occnet board                 # writes out/charuco.png
uv run occnet board --show          # no printer: display it on a monitor instead
```

Print it at **100% scale** (no "fit to page"), then **measure one square with a
ruler** and put the measured value in `board.square_m` in your config. Every
metric distance downstream is scaled by that number.

`--show` puts the board on screen instead. A monitor is perfectly flat and
rigid, which is better than paper taped to a wall — but it cannot be tilted, so
you move the *camera* around the screen rather than the board around the camera.
Measure a square on the glass with a ruler, and do not resize the window
afterwards.

Calibration writes one file per named camera, so it needs explicit names rather
than `--all`. `configs/rig-pair.yaml` pins the two roles the scanner reports:

```bash
uv run occnet calib intrinsics --camera builtin -c configs/rig-pair.yaml
uv run occnet calib intrinsics --camera iphone  -c configs/rig-pair.yaml
```

`--all` also works, picking the named camera out of a live scan:

```bash
uv run occnet calib intrinsics --camera iphone --all
```

Hold the board so it reaches **all four corners** of the frame, and tilt it
**20–45° across several axes**. Tilt is not optional: a board held flat-on to
the camera makes focal length and board distance mathematically ambiguous, so
you get a beautiful sub-pixel reprojection error alongside a focal length that
is 30% wrong. The self-test reproduces exactly this failure if you weaken the
tilt spread.

Use `--model rational` (the default) for the GO 3's wide lens, `--model pinhole`
for the iPhone and built-in camera, and `--model fisheye` only for genuinely
fisheye optics.

Then solve where the cameras sit relative to each other:

```bash
uv run occnet calib stereo -c configs/rig-pair.yaml
```

Which camera is "left" is decided from the solved extrinsics, not from config
order — the block matcher assumes the second camera sits to the right of the
first, and feeding it the wrong way round yields negative disparity everywhere,
so the depth map comes back empty rather than wrong.

Mount both cameras rigidly first, and **do not move them relative to each other
afterwards** — the extrinsics go stale silently, and depth quietly becomes
wrong rather than failing. Check the reported baseline against a tape measure.

### Step 2 — reconstruct

```bash
uv run occnet live --mode mono
```

This spawns the Rerun viewer with the camera frusta, both source images, both
depth maps, the fused point cloud, and the occupancy voxels on a shared
timeline. Ctrl-C stops and writes `out/grid.npz`.

Three modes:

| Mode | Needs | Character |
|---|---|---|
| `mono` | intrinsics only | Dense, works with non-overlapping views, scale from a learned prior |
| `stereo` | intrinsics + extrinsics + real overlap | Sparser, but metrically tied to the measured baseline |
| `both` | all of the above | Mono density continuously rescaled to match stereo truth |

`mono` is the one to start with — it runs before you have extrinsics and it
tolerates the two cameras pointing in different directions.

### Step 2b — scan a space in 3D

`live` and `watch` build the volume in a *fixed* camera frame, so they only ever
see one viewpoint's worth of geometry. `scan` anchors the world to the printed
board instead: every frame that sees it yields an absolute camera pose, so you
can walk the camera around and accumulate.

```bash
uv run occnet scan --all --only iphone --extent 2.0 --ceiling 2.0 --voxel 0.03
```

Lay the board flat in the middle of what you want to capture and move around it,
varying height and angle rather than just circling. The world frame is the board
frame recentred on its middle, with +z rising out of the printed face — so a
flat board gives a z-up world, and the BEV is a genuine floor plan.

Frames where the board is not visible are **skipped**, not guessed at. A frame
integrated at an assumed pose does not blur the map, it writes confident
geometry into the wrong place, and log-odds evidence is expensive to undo. The
overlay shows `TRACKING` / `LOST` per camera plus the running lock rate.

Progress is reported as **distinct viewing directions**, not frames: a scan that
sweeps one wall produces plenty of points while every voxel it filled was seen
from nearly the same angle, and those surfaces come out hollow-backed.

On exit it writes `out/scan.npz` and `out/scan.ply`.

Measured on synthetic ground truth: camera position recovered to 0.62 mm and
rotation to 0.05°, with surfaces from three viewpoints landing within 3 voxels
of each other.

### Step 3 — export

```bash
uv run occnet export --kind mesh   --out out/scene.ply
uv run occnet export --kind points --out out/scene_points.ply
```

---

## Sail shape — `occnet sail`

[AI 트리머 설계와 실선 시험 계획](docs/ai-trimmer-design.ko.md) ([Word](docs/ai-trimmer-design.ko.docx))

Measures the flying shape of a mainsail and a jib from their **draft stripes**,
the way racing programmes do (the VSPARS approach): find each stripe in the image, place it in
3D, and report per stripe the numbers a sailmaker uses.

| Metric | Meaning |
|---|---|
| camber % | deepest point of the stripe from its chord, as % of chord |
| draft % | where that deepest point sits, % of chord from the luff |
| twist ° | chord angle off the boat's centreline (the sheeting angle), positive = leech to starboard |
| vs boom ° | the same angle measured from the boom, with a band on the boom (see below) |
| entry / exit ° | angle of the stripe to its chord at the luff / leech |

It does **not** use the occupancy grid. A sail is a thin, smooth, moving
membrane whose camber is a few centimetres on a metres-long chord; voxels at 3–5
cm cannot resolve that, and free-space carving erodes thin surfaces. Stripes
give a handful of well-defined curves instead, and geometry does the rest.

### Coordinates and config

Everything is in a **boat frame**: origin at the tack (mast at boom height),
**+x aft along the centreline, +y to starboard, +z up the mast**, metres. The
boom swings in this frame, so the cameras must be fixed to the hull.
`configs/sail.yaml` holds the luff length, each stripe's height up the luff and
colour, and where the camera sits (a position and a point it looks at — what
you can measure on deck with a tape). Calibrate the camera's intrinsics with
`occnet calib intrinsics` and point `intrinsics:` at the result; without it a
plain pinhole at `hfov_deg` is assumed and metrics are rough.

### Three ways to measure

```bash
uv run occnet sail demo --bend 0.2              # synthetic sail with known shape, no camera needed
uv run occnet sail measure clip.mp4 -o out/sail.mp4 --csv out/sail.csv          # one camera
uv run occnet sail stereo left.mp4 right.mp4 -o out/sail_stereo.png             # two cameras
```

- **One camera** (`measure`) assumes every stripe flies **level** at its luff
  height, so each pixel ray meets exactly one 3D point. Cheap and robust, but
  blind to a stripe whose leech end rises or drops: in the demo a 20 cm rise
  becomes a ~2° twist error.
- **Two cameras** (`stereo`) fit each stripe as a whole — plane tilt, chord,
  camber line and luff position — to both images at once, so the plane is
  solved rather than assumed. Calibrate the pair with `occnet calib stereo`
  first.
- **Mast bend.** One camera takes each luff point from the image, so bend
  barely affects it. Two cameras fit the luff point too (`fit_mast_bend: true`,
  the default) and report it as the mast's offset from the straight
  tack-to-head line at each stripe, i.e. a measured bend curve, to ~1 cm.
  What assuming a straight mast costs depends on the viewing geometry: from
  the default cameras a 20 cm bend costs little (0.6% camber, 0.35° twist),
  but from cameras aimed high at mid-sail it cost up to 18% draft, 2.4% camber
  and 2.5° twist at the top stripe. For a denser, more precise curve, put
  targets on the mast (below).
- **Detectors.** `--detector color` thresholds the configured stripe colours;
  no training, fine for clean footage. `--detector yolo` uses a YOLO pose model
  that predicts 11 luff-to-leech keypoints per stripe, for glare, shadows and
  creases. Stripes are told apart by **height, not colour** (the luff end of a
  stripe touches the mast, and where that ray meets the mast gives its height),
  so same-coloured stripes work with either detector.

Two placement rules matter more than anything else:

- **Put a stereo baseline across the boat, never along the boom.** Stripes run
  fore and aft, so a fore-aft baseline makes the epipolar lines run along the
  stripes and their depth is barely observable. In testing that turned a 0.1°
  twist error into 15°.
- **Accuracy is about one pixel's footprint divided by the chord.** A 1280 px,
  100° camera sees ~1.3 cm per pixel at 7.5 m; on a 1.4 m top-stripe chord that
  is ~1% camber. Fill the frame with the sail, or add a camera for the head.

### Real photos with no camera pose — `occnet sail image`

A camera clamped under the boom or on the deck, looking straight up the sail
with its lens roughly parallel to the stripes, needs no pose at all. Each
stripe's plane is then nearly parallel to the image, so its image is a scaled
copy of the section, and depth, draft and entry/exit can be read in pixels.
Twist is the chord's angle to the image's horizontal, so it has a fixed zero
(set it against a spar with `--zero-deg`) and tracks changes exactly. This is
how VSPARS-style and Sailemetry-style tools work.

```bash
uv run occnet sail image photos/ --colors amber --stripes 3 --luff right \
    --csv out/sail_image.csv --overlay out/sail_image/
# score against Sailemetry's output for the same photos:
uv run occnet sail image photos/ --colors amber --stripes 3 --luff right --first upper \
    --reference "Sailemetry Output.csv"
```

`--luff` says which side of the image the mast is on. `--first lower` numbers
stripes from the foot (lowest in the image), `--first upper` from the head, as
Sailemetry does. A folder is read in name order. The stripes are the longest
curves that are shaped like a sail section and run roughly parallel to the
longest one. With no pose there is no height check, so the detector also drops
curves whose surroundings are not grey (`--background-max-sat`, default 70):
this keeps out sky, water and skin of the stripe's colour.

**Tested on Sailemetry's public sample**, from an International Moth training
session: 346 deck-camera photos (5568 × 4872 px, GoPro) of a black mainsail
with three amber stripes, 268 of them with Sailemetry's own readings. All three
stripes were found in 255 photos. The other frames are tacks, with the sail on
the far side, or the sailor's body over the sail. Sailemetry still reports
numbers for those frames, some with depths of 36–39%. The table compares the
252 frames that both tools read. The offset is the median of (occnet −
Sailemetry); the errors are after removing it. "Tracks" is the correlation of
both series smoothed over 5 frames, which is what a trimmer would watch.

| stripe | depth: offset / median err / tracks | twist: offset / median err / tracks | draft: offset / median err / tracks |
|---|---|---|---|
| top | −0.66 / 0.22 pts / 0.79 | +4.9° / 0.57° / 0.96 | +2.4 / 2.6 pts / 0.18 |
| middle | −0.29 / 0.09 pts / 0.96 | +4.1° / 0.08° / 0.99 | +0.7 / 1.6 pts / 0.54 |
| bottom | −0.21 / 0.05 pts / 0.93 | +3.9° / 0.03° / 0.99 | −0.2 / 1.2 pts / 0.87 |

Entry and exit angles agree to within 0.8–3.0° (median), and track at
0.84–0.97. The two tools also differ in jitter: from one frame to the next,
each moves by about the same amount (depth about 0.2 points, twist 1.3–2.4°).
Reading these results:

- **Depth and twist** agree to within a fraction of the frame-to-frame jitter.
  The twist offset is the two tools' different zeros: Sailemetry zeroes
  against the spreader.
- **Draft** is a flat maximum, so it is noisy in both tools. Sailemetry gives
  it in whole percent, and it seems to measure draft along the image's
  horizontal rather than along the chord. occnet reports both: `draft_pct` on
  the chord, from its smooth fit, and `draft_x_pct` for comparison.
- **The top stripe** is the weakest: the sail number "USA" crosses it and hides
  its leech end in many frames.
- These are agreements between two tools, not errors against a measured truth.

Three things on that sail broke the old detector:

- **Colour.** The tape's saturation was 78–145, while "orange" needs 120 or
  more. There is now a built-in `amber`, and `stripe_colors:` in `sail.yaml`
  for tape no built-in matches.
- **A shroud across every stripe** cut each one in two. Pieces are now joined
  when their ends are close, they point the same way, and they sit no further
  apart sideways than the tape is wide.
- **Sun and shade:** the same tape was pale near the luff and dark under the
  sailor's shadow. The amber range covers both.

**Curvature, load and lift on video.** `--video` writes an MP4 (H.264 through
ffmpeg when it is installed) with every frame annotated:

```bash
uv run occnet sail image photos/ --colors amber --stripes 3 --luff right --first upper \
    --video out/sail_loads.mp4 --fps 4 [--alpha 2]
```

- Each stripe is coloured by its curvature × chord.
- White arrows show the pressure difference across the cloth. They are normal
  to it and point to leeward.
- A coloured arrow shows the section's lift, drawn from its centre of
  pressure.
- A cyan arrow shows the flow coming in at the luff.
- A side panel gives depth, draft, twist, ideal incidence, Cl and centre of
  pressure per stripe. It also plots curvature and load along the chord, and Cl
  and twist over the last 90 frames.

The load comes from thin-airfoil theory on the stripe's camber line
(`airfoil.py`), so it needs no wind data. By default it is taken at each
section's ideal incidence, the angle at which the flow meets the luff with no
suction peak, with telltales streaming on both sides. `--alpha` adds a fixed
angle to that. It is potential flow (attached, inviscid), per unit span and in
units of q × chord. Real sections carry 10–25% less and stall a few degrees
past ideal, which this does not model.

On the Sailemetry sample, reading and load take 9–13 ms a frame at
`--scale 0.25`. All 346 photos, decoded at 27 MP and encoded to video, take
46 s. Medians over the frames:

| stripe | ideal incidence | Cl | centre of pressure |
|---|---|---|---|
| top | 0.9° | 0.61 | 43% |
| middle | 1.6° | 1.07 | 44% |
| bottom | 2.3° | 1.08 | 41% |

In a few frames the reading is wrong, and the overlay shows it:

- a sun-flare halo read as a stripe, at Cl 3.7;
- stripes cut short by a rope or a glove;
- tacks, when the sail is on the far side.

Frames with fewer stripes than expected are marked, and they are left out of
the time plots.

### Measured on synthetic ground truth

`occnet sail demo --rise 0.2 [--bend 0.2]` (stripes not flying level, image
noise σ=3, worst of the three stripes):

| Method | camber error | draft error | twist error |
|---|---|---|---|
| one camera, straight mast | ≤ 0.18 %-chord | ≤ 0.9 %-chord | ≤ 2.2° (misses the rise) |
| two cameras, straight mast | ≤ 0.27 %-chord | ≤ 1.0 %-chord | ≤ 0.28° |
| one camera, 20 cm mast bend | ≤ 0.29 %-chord | ≤ 1.1 %-chord | ≤ 2.3° (misses the rise) |
| two cameras, 20 cm mast bend | ≤ 0.47 %-chord | ≤ 0.9 %-chord | ≤ 0.34° |

The default cameras aim low (about 20% up the luff) so that the head and the
boom band are both in frame. That also helped the stripes: from cameras aimed
at mid-sail, two-camera twist errors reached 0.77°, mostly on the top stripe,
where one pixel is ~1.3 cm and the chord is 1.4 m.

Draft carries a ~1–2% bias from fitting a smooth cubic camber line to the
synthetic NACA section; camber and twist do not.

### Mast bend from targets on the mast

Stripes only sample the mast where they meet the luff. Targets on the mast
itself measure the bend directly, with one camera or two, and stereo then pins
each stripe's luff to that curve instead of solving for it:

```bash
uv run occnet sail demo --bend 0.2 --markers band    # or --markers aruco
```

No special hardware: either works with `mast_markers` in `configs/sail.yaml`.

- **Tape bands (`kind: band`, recommended).** 5 cm of coloured tape wrapped
  once round the mast, in a colour no stripe uses. A cylinder looks the same
  from every side, and the middle of its silhouette across the mast is the
  mast axis, so there is no offset to correct. Bands carry no ID; like stripes
  they are named by height.
- **ArUco markers (`kind: aruco`).** Printed squares with an ID and four
  sub-pixel corners. A flat marker seen edge-on is unreadable, so each goes on a
  small plate angled toward the camera, and its centre is stepped back one mast
  radius to the axis. They need ~20 px in the image: 25 cm markers reach only
  ~60% up a 10 m mast from the deck.

Each target sits at a known height, so its pixel ray fixes its horizontal
position (two rays with two cameras); minus the straight mast line, that is the
bend there. A quadratic through the targets (cubic from five up), anchored at
the gooseneck, gives the curve, and `max bend` is its largest deflection from
the tack-to-head line, the number riggers quote.

Keep targets at least 0.5 m from any stripe height: on the mast they sit in
front of the luff and hide the stripe's luff end.

Measured with a 20 cm forward bend (`--rise 0.2`, noise σ=3):

| | bend error per target | max bend | stereo twist error (mean / worst) |
|---|---|---|---|
| 4 bands, one camera | ≤ 0.3 cm | 20.0 cm | — |
| 4 bands, two cameras | ≤ 0.2 cm | 19.9 cm | 0.11° / 0.22° (luff pinned) |
| 3 ArUco 25 cm, one camera | ≤ 0.4 cm | 20.8 cm | — |
| 3 ArUco 25 cm, two cameras | ≤ 0.2 cm | 20.4 cm | — |
| no targets, two cameras | ~1 cm (at stripes) | — | 0.22° / 0.34° (luff fitted) |

Pinning the luff to the targets halves the stereo twist error; camber and
draft get slightly worse (mean 0.18 → 0.23 and 0.64 → 0.83 %-chord, 36 fits
over four seeds and three sail shapes).

**Tilt from the marker's distortion.** An ArUco square's perspective distortion
gives its full orientation (PnP), so in principle it tells which way that part
of the mast faces and how it leans. In practice it is only trustworthy when the
marker is large in the image (≥ 40 px a side) **and** seen at an angle (≥ 15°
off head-on). Head-on, small rotations barely change the image, so the pose is
ambiguous: on synthetic markers, 5–27° errors head-on versus 0.1–3° at 20–50°
obliquity, and 6–66° once a marker is under ~30 px. occnet reports a marker's
facing direction only when both conditions hold, and otherwise ignores the
orientation. Bands give none. For mast lean or rotation, the positions of
several targets are the better measurement: a straight line through them is
the lean, and their curve is the bend.

### Boom angle

How far the boom is eased, and how far it lifts, from one 5 cm tape band round
the boom (`boom:` in `configs/sail.yaml`, a colour nothing else uses). The demo
always includes one, 3 m out.

The boom pivots at the gooseneck, so a band a known distance along it lies on a
sphere of that radius round the gooseneck. **One camera** meets that sphere
with the band's pixel ray, which gives angle and lift together without
assuming the boom is level. **Two cameras** triangulate the band, and the
configured distance is only a check. On synthetic boats with the boom between
3° to port and 12° to starboard and lifted up to 4°, both angle and lift come
out within 0.03° (one camera) and 0.12° (two cameras). One pixel at the band,
3 m out, is about 4 mm, a twelfth of a degree.

With the boom known, each stripe's twist is also reported relative to the boom
(`vs boom °`), which is twist in the sailmaker's sense, separate from how far
the whole sail is sheeted.

Requirements: the cameras are fixed to the hull (a camera on the boom swings
with it), the band stays in frame across the boom's range, and `gooseneck` and
`distance_m` are measured with a tape. An error of 1 cm in `distance_m` moves
the one-camera angle by about 0.15°; two cameras do not depend on it.

### The jib

A jib is measured like the main, with its own luff line, the forestay from
`jib.tack` to `jib.head`, and its own camera (`jib:` in `configs/sail.yaml`). A
camera placed for the main sees the jib end-on or behind the mast; the jib
camera sits low on the windward foredeck, looking up and across at its lee side.

```bash
uv run occnet sail measure jib.mp4 --view jib --csv out/jib.csv
uv run occnet sail stereo jibA.mp4 jibB.mp4 --view jib       # needs jib.stereo
uv run occnet sail demo --jib-sag 0.12                       # synthetic main + jib
```

Stripes may share colours across the sails. Every detection is matched against
both luff lines at once (its luff end must lie on one of them, at that line's
stripe height), so a main stripe seen through the slot is not taken for a jib
stripe, and the reverse.

The jib has no boom, so its sheeting angle at the foot is extrapolated from the
stripes' twist. A forestay is never straight, so in stereo each jib stripe's
luff is always fitted, and its offset from the straight tack-to-head line is
reported as **forestay sag**, the way mast bend is for the main.

On the synthetic jib, with 12 cm of sag and the main flying behind it, the
jib's stereo pair recovers camber within 0.4 %-chord, twist within 0.25° and
sag within 1.4 cm at every stripe. The foot angle comes out at 8.8° against a
true 10°. One jib camera misses a rising leech, as it does on the main.

### Main and jib together — `occnet sail flow`

Two sails flying together do not add up to two sails alone. The main's
circulation lifts the flow round the jib's leech, so the jib carries more lift
before it stalls. The jib bends the air ahead of the main, and the main's entry
works in that changed flow. A fixed "slot factor" per sail misses how this
depends on trim. `occnet sail flow` hands the measured shapes to the flow
solver in [`sail_training/trimmer`](../../sail_training/trimmer)
(`lib/cfd/sailFlow.js`). That solver models both sails in one 2D flow solve per
height slice and adds a lifting line over the height; trimmer validates it on
full-scale measured flying shapes. occnet runs it three times: both sails
together, then each sail alone. The interaction is the difference between the
runs.

```bash
uv run occnet sail measure main.mp4 --sections out/main.json
uv run occnet sail measure jib.mp4 --view jib --sections out/jib.json
uv run occnet sail flow out/main.json out/jib.json --awa -30 --aws 7 --heel 15 --boat-speed 5.5
uv run occnet sail demo --jib-sag 0.12 --flow                # the synthetic pair, end to end
```

`flow` prints each sail's drive, side force, lift and drag, together and
alone. For each height slice it gives:

- the angle of attack to the onset flow;
- the lift coefficient and its change from the sail flying alone;
- the separated share of the chord;
- where a slice stalls only in one of the two cases.

The angle of attack is measured against the wind at that height, less the
lifting-line downwash of both sails. The other sail's local up- or downwash is
solved inside the slice, so it shows in the lift coefficient. On the synthetic
pair (AWA −30°, AWS 7 m/s, heel 15°), the jib makes 46% more lift with the main
behind it. The main makes 5% less lift and about 30% less drive, and together
the two sails drive 5% more than the sum of each alone. Solving from the
measured sections rather than the true ones changes the forces by under 6%. That holds for two cameras
per sail. From one camera, the jib's rising leech is missed (about 2° of
twist), which cut the jib's drive with the main up by more than a quarter in
the same scene. Use stereo where the forces matter.

What the solver gets: each sail as horizontal sections from foot to head. The
stripes give the middle sections; the foot and head are added at the configured
tack and head, with chord and chord angle extrapolated linearly from the
stripes and the camber shape of the nearest stripe. The main's foot is set at
the measured boom angle when there is a boom band. Heights are taken above
`deck_z`, where the solver mirrors the sails. The wind is apparent wind angle
and speed, heel and boat speed, taken in the plane normal to the mast as
trimmer's validation does. `--wind-height` says where the wind was measured;
for a masthead instrument, use the mast height above the deck. These are the
same inputs a boat's instruments put out (wind, heel from an IMU, speed
through the water), so they can later come from the boat's data bus instead of
the command line.

Needs `node` and a trimmer checkout with its `npm install` done. It is found at
`--trimmer`, then `$TRIMMER_DIR`, then `../../sail_training/trimmer` from this
repo. The three runs take a few seconds.

### Instrument calibration — `occnet sail calibrate`

**Angle convention for sea trials.** Give `--awa` the direction the apparent
wind comes from. Use +30° for wind from starboard and −30° (or 330°) for
wind from port. Older calls using a positive magnitude on both tacks need
the correct sign. The demo has its sails to starboard and uses −30°.
The solver reflects both sails and wind into one frame. The JSON field
`input_wind.awa_deg` retains the signed boat angle. CLI wind speed is in m/s,
while the instrument CSV uses knots. Optional `--leeway` is positive for
motion to starboard. Give the magnitude of speed through water.

The flow solver is only as good as the wind, heel and speed it is given, and
boat instruments are rarely right out of the box. The masthead unit sits a few
degrees off the centreline. The sails' upwash makes the apparent wind read
wide upwind. The log wheel under-reads, and the IMU is not mounted level.
Each of these can be checked against the boat's own data. Each new piece of
evidence updates a running estimate, the way a metal detector re-balances
against the ground as it sweeps: drift allowed between updates, evidence
weighed by its noise. Scalar corrections use a 3σ gate after two observations.
The speed estimator checks the two velocity components together.

| Correction | Evidence | Formula |
|---|---|---|
| log wheel factor `k`, current | GPS course and speed against heading and log speed | SOG·(cos COG, sin COG) = k·STW·(cos CTW, sin CTW) + current, CTW = HDG + leeway |
| wind angle offset | legs close-hauled on both tacks sail the same true angle | offset = (AWA_stbd + AWA_port) / 2 |
| wind angle wide (upwash), upwind and downwind apart | true wind direction doesn't change because the boat tacked | e = (TWD_stbd − TWD_port) / 2, then \|TWA\| −= e |
| heel offset | heel mirrors across tacks in the same wind, or zero at the dock | offset = (heel_stbd + heel_port) / 2 |
| flow model scale | steady heel and known righting moment | k = RM(heel) / Σ F_side,i · (z_i + d_CLR), summed over all height bands |

```bash
uv run occnet sail simlog out/day1.csv --minutes 60           # a log with known errors, to try it
uv run occnet sail calibrate out/day1.csv --calibration out/sim.json  # keep simulations separate
uv run occnet sail calibrate data/sessions/trip.csv --calibration data/calib/boatA.json \
    --corrected out/trip_checked.csv
uv run occnet sail flow main.json jib.json --awa -30 --aws 7 --heel 15 --boat-speed 5.5 \
    --calibration data/calib/boatA.json --learn-heel
```

The log is a CSV of `t, awa, aws, stw, hdg, sog, cog, heel`: seconds, degrees
(true headings, AWA + = wind from starboard), knots. These are what a boat's
data bus (Signal K, NMEA 2000) carries. The flow model scale needs the boat's
righting moment curve and keel depth (`boat:` in `configs/sail.yaml`). Use
`--wind-frame mast` with both `calibrate` and `flow` for raw apparent wind
in the plane normal to the mast. Calibration divides the transverse wind
component by cos(heel) before the horizontal wind triangle and projects
the corrected apparent wind back to the sensor plane. True wind stays
horizontal. Missing heel prevents that inverse projection. This assumes
horizontal airflow, pure heel and negligible sensor motion. Pitch, masthead
rotation velocity and vertical wind are outside this correction.

Use one raw log per voyage, with increasing timestamps, and a separate
calibration file per boat. Each call learns the log again. Keep the raw log
for replay with a fresh file. Within one `calibrate_log` call, extra solver
passes reuse the same prior and do not count the voyage again.
Each voyage starts a new current estimate
while retaining the wheel factor. Until the course through water changes
by at least 30° from the first accepted fix, the factor stays fixed and
the current estimate is provisional. The optional CSV column `leeway`
is in degrees, positive to starboard. Missing leeway assumes 0° and can
bias current. Missing STW leaves derived true wind blank.

In `--corrected`, `speed_fix_ok` is 1 for accepted velocity pairs, 0 for
rejected pairs and blank when unchecked. A squared Mahalanobis distance
above 16 rejects the pair. The checked row then omits STW, heading, SOG,
COG and derived true wind because this test cannot identify the faulty
sensor. Review rejected rows alongside the original log. The 30° and 16
thresholds are starting values for sea trials. This is an offline calibration
check and does not validate every sensor for autonomous control.

Only use `--learn-heel` on steady samples with the boat's measured stability
curve and actual loading. The example curve in `configs/sail.yaml` is illustrative.
Learning skips unsettled solutions, missing STW or heel, incomplete side loads, inconsistent
wind and sail sides, heel below 2° and heel beyond the table. The saved
moment ratio is diagnostic and does not rescale the wind or solver forces.
The flow JSON's `side_loads` are signed transverse forces in N, positive to
leeward, at heights in m above deck. Their sum must match the negative of
the solver's `total.heel`. The load-weighted `ce_height_m` is retained for
display. Heel calibration uses the first moment of transverse force only.

On simulated logs with known errors (log reading 8% low, current 0.5 kn,
masthead unit 3° off, 2.5° of upwind upwash, IMU 1.5° off, wind oscillating
±6° every 15 minutes, noise on every sensor):

| | after 1 h | after 1 h + 2 h | true |
|---|---|---|---|
| log wheel factor | 1.080 | 1.079 | 1.08 |
| current | 0.50 kn toward 30° | 0.50 kn toward 31° | 0.5 kn toward 30° |
| wind angle offset | 3.5 ± 0.4° | 3.5 ± 0.3° | 3.0° |
| upwind upwash | 2.7 ± 0.9° | 2.1 ± 0.7° | 2.5° |
| heel offset | 1.48 ± 0.22° | 1.48 ± 0.14° | 1.5° |
| wind angle error, rms | 4.8° → 1.3° | 5.8° → 1.5° | (1° sensor noise) |

The flow model scale, with the wind read 10% low and heel noise of 0.7°,
comes out at 1.22 (true 1.21) after four synthetic steady samples.

What this does not calibrate is the cameras: their pose on the hull has to be
measured, and every geometric check depends on it (see the limits below).

### Training the YOLO stripe detector

Needs the optional `sail-yolo` extra. **Ultralytics is AGPL-3.0**: it is kept
optional so the rest of occnet stays Apache-2.0, but a product that ships the
YOLO detector needs an Ultralytics licence or another detector.

```bash
uv sync --extra sail-yolo
uv run occnet sail synth --n 3000 --val 300     # randomised sails -> data/sail_synth (~36 s)
uv run occnet sail train --epochs 30            # -> out/sail_yolo/stripes/weights/best.pt
uv run occnet sail eval -d yolo -w out/sail_yolo/stripes/weights/best.pt
```

`synth` randomises sail size and shape, cloth, sky, lighting, stripe count,
colour and width, and camera placement, and writes exact ground truth next to
every label, so `eval` scores the whole chain (detection → camber, draft,
twist), not just keypoint error. Synthetic data only gets a detector started:
real footage has creases, reflections, battens and crew that a renderer does
not. Label real frames in the same YOLO pose format (one class, 11 keypoints,
luff first), add them to `data/sail_synth/images|labels`, and fine-tune.

First result, yolo11n-pose, 30 epochs on 3000 synthetic images (MPS, about an
hour), scored by `eval` on the 300 validation images (866 stripes) next to the
colour detector:

| Detector | stripes found | camber error median / p90 | twist error median / p90 |
|---|---|---|---|
| colour | 86% | 0.38 / 2.17 %-chord | 0.81° / 3.46° |
| YOLO pose | 97% | 1.12 / 3.43 %-chord | 1.14° / 3.44° |

YOLO finds the stripes the colour threshold misses (glare, shadow, dull
colours; keypoints land within 1.3 px median), but 11 keypoints sample the
camber curve more coarsely than a traced colour mask, so camber is less
precise. The colour scores also cover only the easier stripes it found. A
sensible combination: YOLO to find and name a stripe, then a local colour or
edge trace inside its box for the curve.

### Limits

- The 3D methods (`measure`, `stereo`) are validated on synthetic sails only.
  Real striped-sail photos have been read only through `occnet sail image`
  (see above), which needs no camera pose. Two real onboard films without
  stripes have been run, to see what gets through:
  - A brand film: both detectors at first reported curves on faces, jackets
    and ropes as stripes. Detections whose luff end does not point at the
    mast, and sections no sail could have, are now dropped.
  - A stern GoPro on a 28 ft sportboat with a red gennaker, 321 frames. The
    position gates alone let through 102 stripes, 33 mast bands and 264 boom
    bands, out of about 4,900 raw detections. Size gates now drop most of the
    rest, because a target's size in metres and its distance give its size in
    pixels: stripe thickness against tape width, section chord against the
    sail plan, and band size against the band and spar. That left 21 stripes,
    33 mast bands and 49 boom bands. Those leaks follow from a camera pose
    that was not this boat's: the mast line the gates check against fell
    across a red rope and the video's speed gauge, not on the mast.
  So measure the camera's position on the boat before trusting anything. The
  synthetic-only YOLO model lets more through than the colour detector;
  fine-tune it on real frames, including frames with no stripes in them.
- Without mast targets, bend is measured only where stripes are, from their
  luff ends. The bend curve is a polynomial in height, so a mast with a kink
  (e.g. at the spreaders) is smoothed.
- Stripe heights must be measured on the sail; they anchor every section.
- Three stripes per sail leave the foot and head to extrapolation. The flow
  solver needs them, so its forces depend on that guess, most for the main's
  foot when there is no boom band. More stripes (or a band on the boom) narrow
  it.
- The flow solver is a 2.5D model (2D slices and a lifting line), not a 3D
  CFD. It treats the measured shape as rigid: occnet passes `cloth: false`,
  because the shape was measured under load already. Spinnakers and
  gennakers are not measured.

---

## Configuration

`configs/rig.yaml` is the single source of truth; `-c` selects a different one.
Notable knobs:

- `cameras` — maps a logical name to a role (`insta360` / `iphone` / `builtin`),
  a device-name substring, or an explicit AVFoundation index.
- `reference` — which camera defines the rig frame (its pose is the identity).
- `grid.bounds_min` / `bounds_max` — the volume in metres, in the reference
  camera's frame. Camera axes are OpenCV style: **+x right, +y down, +z
  forward**, so `z` is distance in front of the camera.
- `grid.voxel_size` — 5 cm is a good default; halving it costs 8× the memory.
- `grid.carve_stride` — carve free space with every Nth ray. The cheapest way to
  buy back frame time; `4` roughly triples fusion throughput.
- `mono.input_height` — depth model input size. Lower is faster and coarser.

## Measured performance

MacBook Pro (Apple silicon, MPS), 640×360 input, `depth_stride=3`:

| Stage | Time |
|---|---|
| Depth Anything V2 Small, per camera | ~16 ms |
| Grid integrate, 100k points, `carve_stride=1` | ~58 ms |
| Grid integrate, 100k points, `carve_stride=4` | ~20 ms |
| Occupancy readout + stats | ~3 ms |
| **Full step, `mono`, 2 cameras** | **~95 ms** |
| **Full step, `stereo`** | **~46 ms** |
| **Full step, `both`** | **~123 ms** |

The first inference and the first fusion call are far slower (~2 s and ~900 ms)
because Metal compiles kernels on first use; `occnet live` warms both up before
the loop.

## Layout

```
src/occnet/
  devices.py      AVFoundation enumeration (ffmpeg-backed), role matching
  capture.py      Threaded multi-camera capture, OpenCV + ffmpeg backends
  viewer.py       Live side-by-side window, reused by the calibration flows
  tracking.py     Board-anchored camera pose, viewpoint coverage
  video.py        Video-file input and the synthetic test clip
  overlay.py      Inference panels: depth colormap, near-field alert, BEV
  geometry.py     CameraModel, RigCalibration, transform helpers
  config.py       rig.yaml schema
  pipeline.py     Reconstructor — frames in, occupancy evidence out
  calib/          ChArUco board, intrinsics, rig extrinsics
  depth/          Monocular metric depth (Depth Anything V2), calibrated stereo
  fusion/         Depth lifting, log-odds voxel grid, marching cubes
  viz/            Rerun logging
  sail/           Sail flying shape from draft stripes (`occnet sail`)
    model.py        Parametric mainsail and jib with exact ground truth, boat frame
    render.py       Synthetic stripe images for tests and training
    detect.py       Colour and YOLO stripe detectors, naming stripes by height
    imageplane.py   Sections read straight off the image (no camera pose); Sailemetry comparison
    airfoil.py      Curvature and thin-airfoil load (Cl, centre of pressure, dCp) of a section
    hud.py          Video overlay: curvature, load and lift arrows, side panel; H.264 writer
    measure.py      One-camera (level stripes) and two-camera (fitted plane) sections
    section.py      Camber, draft, twist, entry/exit from a section
    mast.py         Mast targets (tape bands, ArUco) and the bend curve
    boom.py         Boom angle and lift from a band on the boom
    flow.py         Measured sections -> trimmer's flow solver; main-jib interaction
    calibrate.py    Instrument calibration from the boat's own data, kept improving
    trimmer_flow.cjs  Node runner for trimmer's lib/cfd/sailFlow
    dataset.py      YOLO pose dataset writer and training call
scripts/
  selftest.py     Synthetic end-to-end validation — no cameras needed
configs/
  rig.yaml            Insta360 GO 3 + iPhone
  rig-builtin.yaml    MacBook built-in + iPhone (fallback)
  sail.yaml           Main and jib, draft stripes and camera placement for `occnet sail`
```

## Self-test

Validates intrinsics recovery, extrinsics recovery, depth lifting, occupancy
fusion, mesh extraction, sail-shape measurement, and config round-tripping
against synthetic ground truth. No hardware required.

```bash
uv run python scripts/selftest.py
```

Current: 105 checks, all passing — focal length recovered to 0.12%, stereo
baseline to 0.01 mm, rotation to 0.004°; sail camber to under 1 %-chord from
one camera, twist to under 1.25° from two, and a 20 cm mast bend
recovered to under 3 cm from the stripes, or under 1 cm from mast targets;
boom angle and lift to under 0.2°; jib stripes kept apart from the main's
through the slot, forestay sag to under 2 cm; and, with trimmer present, the
main-jib interaction from the flow solver; instrument errors recovered from
simulated logs (wind angle offset within 1°, log factor within 1%);
stripes or bands of the right colour but the wrong size dropped; and, read
straight off an image, stripes cut by a shroud joined back to their full
chord within 0.5%, with depth within 0.3 points and twist within 0.3°; and
thin-airfoil load matching the closed form for a parabolic arc (Cl = 4πh)
within 0.1%.

## Conventions

- Distances are **metres** throughout.
- Poses are **camera-to-world**; `T_wc` maps camera coordinates to world.
- Camera axes are **OpenCV**: +x right, +y down, +z forward.
- Depth maps are metric `float32` with **0 marking invalid**.
- The occupancy grid stores **log-odds**, not probabilities — disagreement
  between the cameras shows up as low-confidence voxels rather than as whichever
  camera wrote last.

## Known limits

- The rig assumes the cameras are **static**. There is no SLAM: the grid is
  built in the reference camera's fixed frame, so moving a camera during a run
  smears the reconstruction. Adding pose tracking is the natural next step.
- Monocular metric depth is a **learned prior**, not a measurement. Indoor
  checkpoints are used by default; `mono.model: outdoor-small` exists for
  outdoor scenes. Use `--mode both` when metric accuracy matters.
- `both` mode's scale fit needs genuine overlap between the two views; with no
  overlap it silently keeps the previous fit.
- Continuity Camera can drop out when the iPhone locks or moves out of range.
  `capture.py` surfaces this as an error rather than hanging.
