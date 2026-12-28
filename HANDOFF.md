# Handoff: pool table tracking and training system

Written 2026-12-28 for coding agents picking this up with no earlier context. The owner is Adam. Read this first, then the document for the milestone you are working on.

## In short

An overhead camera tracks the balls on Adam's 9-ft pool table. A tracker process turns that into table state in millimetres, and a renderer draws it. It is a training tool for position play, angles and shot review. Version 1 shows a laptop screen. Projecting onto the table comes later.

**Where it stands:** design, camera bring-up script (M0) and calibration tools (M1) are written. **Nothing has been confirmed on the real camera yet.** Adam is mounting it now. There is no tracker and no renderer yet.

**What happens next:** Adam runs bring-up and calibration at the table (see "Next steps"). M2, finding balls at rest, starts after that.

## What is known, and how

| Fact | Status |
|---|---|
| Table: Olhausen Grand Champion 3, 9 ft, nominal playing surface 2540 × 1270 mm | Adam says. Not yet tape-measured |
| Cloth Simonis 860 tournament blue; Aramith black ("TV") balls, 57.15 mm | Adam says |
| Cue ball has a logo and several tip-sized black dots | Adam says |
| Bright LED can lights, plus windows. Evenings are the reliable condition | Adam says |
| Ceiling about 9 ft, so about 77" above the cloth | Adam's estimate |
| Camera is centred lengthwise, about 3" off the centre line on the width | Adam measured. Fine: calibration solves for it |
| Lens about 66" above the cloth | Planned. Actual height not reported |
| Sensor AR0234, 1920 × 1200, colour, global shutter | **Assumed.** The listing did not name it |
| High frame rates are MJPEG only over USB 2.0 | **Assumed** |
| 100° lens figure is the diagonal: about 133" × 83" in view at 66", about 33 px per ball | **Calculated from that assumption**, not measured |
| Exposure, gain and white balance can be locked on macOS | **Unknown.** Bring-up tests it |
| Calibration accuracy about 1 mm, about 2 mm in dim or soft pictures | **Simulated pictures only** |
| Test suite: 47 pass, 1 skipped (needs a real clip) | Run on Linux. **Not confirmed on macOS** |

Other hardware: ELP USB 2.0 UVC module, up to 90 fps advertised, M12 lens; 12 ft USB cable; Apple silicon Mac now, perhaps Linux later. The camera was expected on Dec 22 and has a return window whose end date is not recorded here. Ask Adam, because the bring-up decides keep or return.

## Next steps, in order

Steps 1 to 5 need Adam at the table.

1. **Finish the mount.** Lens pointing straight down, long side of the image along the table, all rails in view, everything locked. How the bare board is attached to the mount is not settled as far as we know. The suggestion was a small plastic or plywood plate with M2 screws and nylon standoffs. Ceiling fans stay off while tracking.
2. **Focus at mount height, then lock the lens.** Any later focus change means redoing the lens calibration.
3. **Bring-up:** the checklist in `docs/hardware.md`, using `tools/camera_bringup.py`. It gives the real modes, frame rate, control locking and field of view. If the view is too tight, the chosen replacement lens is the Commonlands CIL027-F2.8-M12A650 (listed at $39 on Dec 20). Adam wants to see the measured view before buying.
4. **Calibration:** `lens`, `table`, `pose`, `markers`, then `validate`, all in `tools/calibrate.py`. Steps are in `docs/calibration.md`. Adam can only print 8.5 × 11, so use the Letter ChArUco board, held 24–30" from the lens. It is too small to read from mount height.
5. **Record the reference clips** listed in `docs/hardware.md`. M2 development and tests depend on them.
6. **Check M0 and M1 against their "done when" lists** in `docs/milestones.md`, then start M2.

M2 can reuse `balls.py`, which already finds balls and measures their centres. Still to build there: averaging at rest, the tracker process and socket, session logs, and tests against real clips. The approach is in `docs/tracking.md`.

## Setup

```sh
brew install uv ffmpeg
uv sync
uv run pytest
uv run tools/print_charts.py --only charuco-letter --only rail-markers   # print/ is git-ignored
```

For camera controls on macOS, build `uvc-util` (see `docs/hardware.md`). The terminal app needs macOS camera permission.

**Not in git:** `print/`, `captures/` and the recordings in `data/clips/`. Copy the last two between machines by hand. Results in `calibration/` are not ignored, so they can be committed. They belong to one camera, lens focus, capture mode and mount position, not to one computer.

## Code map

| Path | What |
|---|---|
| `tools/camera_bringup.py` | M0: modes, real frame rate, control locking, clips |
| `tools/calibrate.py` | M1: `lens`, `table`, `pose`, `markers`, `check`, `validate`, `view` |
| `tools/print_charts.py` | Calibration charts as exact-scale PDFs |
| `src/billiard_tracking/geometry.py` | Table frame, `CameraModel`, pixel to table mapping |
| `.../calibration.py` | Calibration files. `load_camera()` is what the tracker should call |
| `.../lens.py`, `pose.py`, `markers.py`, `validate.py` | The calibration steps |
| `.../balls.py` | Finds balls and measures centres |
| `.../messages.py` | Table-state message schema |
| `.../sources.py` | Frames from a file, OpenCV or ffmpeg; `LatestFrame` for live tools |
| `.../scene.py`, `synth.py` | Simulated pictures: accurate, and simple |

Documents: `architecture.md`, `hardware.md`, `calibration.md`, `tracking.md`, `milestones.md`. Some passages in `hardware.md` still assume a 60" mount. 66" is the current plan.

## Decisions already made

- **Python 3.12 with `uv` for every process**, few dependencies: numpy, opencv-python, Pillow.
- **Classical computer vision first.** Add a neural detector only when something specific fails, most likely ball identity or the cue. No LLM in the real-time loop.
- **Tracker and renderer are separate processes**, joined by newline-delimited JSON over local TCP. The same lines are logged, so sessions can be replayed.
- **Order:** balls at rest, then ball identity, then motion, then the cue. No particular game first. Adam's first goal is to see the tracking working on screen (M3).
- **ffmpeg captures frames**, because OpenCV on macOS often ignores the requested mode.
- **Latency target:** under 100 ms, camera to screen.
- **PoolPhysics is a reference, not a dependency.** At M6 it gets ported to Python and checked against trajectories exported from the C# version. It lives in Adam's separate `poolhall` repo, at `src/PoolPhysics`. On Dec 28 that repo had no git remote and was on the Mac mini at `~/Development/poolhall`, so it has to be copied over before M6. It uses metres with a corner origin and only has a 7-ft table preset. The conversion is in `docs/architecture.md`.
- **Still open:** `pygame-ce` for the renderer is a proposal, to confirm with Adam at M3.

## Easy to get wrong

- **One table frame everywhere:** millimetres, origin at the centre of the playing surface, +x to the foot rail, +y to the left seen from the head, +z up.
- **Parallax.** Ball centres are 28.575 mm above the cloth, which shifts a ball at an end rail by about 24 mm as seen from 60". Map ball pixels with `CameraModel.pixels_to_table`, never with a homography on the cloth.
- **A ball frozen to a cushion sits about 27.5 mm from the nose**, not one radius, because the nose touches it above its widest point.
- **Ball outlines are ellipses away from the centre.** `balls.py` fits the ball's viewing cone. Do not replace it with a circle fit.
- **A low lens RMS error does not prove a good calibration.** In simulation, a page bowed 1 mm moved the focal length 2 % with an RMS of only 0.2 px. The lens solver also solves for the bend.
- **The table looks the same turned end for end.** Only a person can say which end is the head. Press F in the `pose` window to swap it.

## Working with Adam

- Over 25 years a developer: strongest in Clojure and functional programming, comfortable in C#, Python, Ruby and C. Plays pool seriously, so pool terms need no explaining.
- Ask before large or hard-to-reverse choices. For small ones, pick a sensible default and note it.
- Measure, don't guess: report frame rate, latency per stage and position error as numbers, and say plainly what is uncertain.
- Keep the vision code runnable offline against recorded clips, with tests.
- Build only the current milestone. Design for later ones, but keep the code small.
