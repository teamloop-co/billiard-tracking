# Architecture

Status: draft, written before the camera arrived. Anything marked *unverified* depends on the camera bring-up (see `hardware.md`).

## Stack

Decided with Adam on 2026-12-20: **Python for every process for now, with a light dependency list.**

| Piece | Choice | Why | Cost |
|---|---|---|---|
| Language | Python 3.12, managed with `uv` | OpenCV, numpy and the camera tooling live here. `uv` gives one lockfile and fast, reproducible installs on macOS and Linux. | GIL and per-frame Python overhead. At 1920x1200 the heavy work is inside OpenCV/numpy, so this should be fine; we measure per-stage time from M2 on. |
| Vision | `opencv-python` (includes `cv2.aruco` / ChArUco), `numpy` | Classical CV first, as decided. | None beyond the wheel size. |
| Capture | ffmpeg subprocess (default) or `cv2.VideoCapture` | ffmpeg lets us pick the exact mode on both AVFoundation and V4L2. OpenCV's macOS backend often ignores mode requests. The bring-up script tests both and reports what really happens. | An extra binary (`brew install ffmpeg`), one pipe copy per frame. |
| Camera controls | `uvc-util` on macOS, `v4l2-ctl` on Linux | OpenCV's AVFoundation backend does not expose exposure, gain or white balance reliably. *Unverified* on Apple silicon until bring-up. | uvc-util is built from source with Xcode tools. |
| Tracker → renderer | Newline-delimited JSON over a local TCP socket | Standard library only on both ends, readable with `nc`, and the same lines can be written to a log file and replayed. | Not as tidy as ZeroMQ pub/sub; we write about 60 lines of socket code. |
| Renderer | `pygame-ce` (proposed, to confirm at M3) | One dependency, fullscreen on any chosen display, which is exactly what a projector needs later. Simple 2D drawing. | Not a GUI toolkit. If we want menus and forms (drills, M7) we may add a browser front end reading the same stream. |
| Physics (M6) | Python port of `PoolPhysics`, checked against the C# original | Adam asked to treat `PoolPhysics` as a reference, not a dependency. It is about 1,300 lines, analytic and event-based, with no dependencies, so a port is small. | We must keep the port honest: golden trajectories exported from the C# demo become tests. |
| Tests | `pytest`, recorded clips + synthetic clips | Everything runs offline, with no camera. | Synthetic frames are only a smoke test; real clips carry the weight. |

Alternatives considered:

- **Rust or C++ for the tracker.** Faster per frame, but the vision tooling and the iteration speed are in Python. Revisit only if measured per-frame time at the target rate does not fit.
- **ZeroMQ or WebSockets for the stream.** Both are good. ZeroMQ adds a native dependency; WebSockets would let a browser renderer connect directly. The message format below does not change if we switch, so this is cheap to revisit.
- **pythonnet loading the `PoolPhysics` DLL.** It works (the library targets netstandard2.1), but it needs a .NET runtime next to Python and makes debugging cross-language. Kept as the fallback for M6, along with a tiny .NET sidecar process that speaks the same JSON.
- **OpenCV `imshow` as the renderer.** Zero dependencies but poor control of fullscreen and displays. Fine for debug views, not for the product.

## Processes and data flow

```
 camera ──USB──▶ ┌──────────────── tracker process ─────────────────┐
                 │ capture ─▶ detect ─▶ pixels→table ─▶ track ─▶ publish ├──TCP NDJSON──▶ renderer(s)
                 │    │                (ray/plane, z=R)            │     │                 screen (v1)
                 │    └─▶ recorder (clips for offline work)        │     └─▶ session log    projector (later)
                 └──────────────────────────────────────────────────┘          (.ndjson)    predictor (M6)
```

- **Tracker** owns the camera and the calibration. It never draws for the user and never waits for a renderer: each client gets the latest state, and a slow client is dropped rather than allowed to block the loop.
- **Renderer** owns nothing but drawing. It knows the table in millimetres and an *output transform* from table millimetres to output pixels. A screen output is a scale-and-fit transform. A projector output is a table-to-projector homography from projector calibration (the cloth is flat, so a homography is exact for anything drawn on the cloth). Adding the projector is adding an output, with no tracker change.
- **Session log**: the tracker appends every message to `sessions/<date>.ndjson`. Any renderer can play a log at real speed, so shot review and renderer development need neither the camera nor the tracker.
- **Predictor** (M6): takes a table state plus an aim line and returns predicted paths, as a library call inside the renderer or as a separate process on the same protocol. Decided at M6.
- **Later, Linux box**: if the tracker moves to a mini PC by the camera, it binds to the LAN address instead of 127.0.0.1. Nothing else changes.

We do not undistort whole frames. Detection runs on the raw image and only the detected points are mapped through the camera model. This is cheaper and avoids resampling blur. Undistorted, table-aligned images are made for display and debugging only.

## Coordinate conventions

One table frame everywhere, in code, messages, logs and docs.

- **Origin**: centre of the playing surface (the rectangle between cushion noses).
- **+x**: along the long axis, towards the **foot** rail. The head rail (where you break from) is at x = −L/2, the foot rail at x = +L/2.
- **+y**: across the table, to the **left** when standing at the head looking at the foot.
- **+z**: up from the cloth.
- **Units**: millimetres. Times in seconds.
- Nominal L × W = 2540 × 1270 mm. We use the *measured* nose-to-nose size from `calibration/table.json` once it exists.
- Landmarks (nominal): foot spot (+635, 0), head spot (−635, 0), centre spot (0, 0). Diamond spacing 317.5 mm. Long-rail diamond *n* (1–7 from the head) is at x = (n − 4) × 317.5; the side pockets are at n = 4. Short-rail diamond *n* (1–3, from +y to −y) is at y = (2 − n) × 317.5.
- Pocket ids: `HL`, `HR` (head corners, left/right as seen from the head), `SL`, `SR` (sides), `FL`, `FR` (foot corners).

Other frames:

- **Image**: pixels, origin top-left, +u right, +v down, of the raw (distorted) frame at the calibrated mode.
- **Camera**: OpenCV convention (+x right, +y down, +z along the optical axis). Pose: `X_cam = R · X_table + t`.
- **Parallax**: a ball centre is at z = 28.575 mm. Pixels are mapped to table coordinates by intersecting the viewing ray with the plane z = 28.575 mm (`CameraModel.pixels_to_table`). Mapping onto the cloth plane instead puts a ball frozen to the foot rail about 24 mm too far out (`tests/test_geometry.py` checks this).
- **PoolPhysics** uses metres, origin at a corner, X across, Y along the long axis with the head at Y = 0. The conversion is `X_pp = (W/2 − y)/1000`, `Y_pp = (x + L/2)/1000`, which keeps both frames right-handed. It lives in one adapter function and nowhere else.

## Messages

Newline-delimited JSON. Each line is one object with a `type`. The tracker sends `hello` once per connection, then `table_state` for every processed frame, plus `event` lines when something happens. Unknown fields must be ignored by readers. `schema` increases only on incompatible changes. The executable definition is `src/billiard_tracking/messages.py`.

### hello

```json
{"type":"hello","schema":1,"tracker":"0.0.1","calibration_id":"2026-12-23T19:40:02",
 "table":{"length_mm":2540.0,"width_mm":1270.0,"ball_diameter_mm":57.15},
 "camera":{"mode":"1920x1200@60","exposure_us":4000}}
```

### table_state

```json
{"type":"table_state","schema":1,"seq":5123,"frame":5123,
 "t_capture":812.4431,"t_publish":812.4519,"phase":"at_rest",
 "calibration_id":"2026-12-23T19:40:02",
 "balls":[
   {"track":0,"x":-641.2,"y":3.8,"sigma":0.9,"conf":0.99,"number":0,"kind":"cue","id_conf":0.97},
   {"track":1,"x":612.0,"y":-140.5,"sigma":1.1,"conf":0.98,"vx":0.0,"vy":0.0}
 ],
 "timing_ms":{"capture":2.1,"detect":6.3,"map":0.2,"track":0.4,"total":9.0}}
```

| Field | Meaning |
|---|---|
| `seq` | Message counter, per tracker run. Gaps mean dropped messages. |
| `frame` | Camera frame index. Gaps mean dropped frames. |
| `t_capture` / `t_publish` | Tracker monotonic clock, seconds. `t_publish − t_capture` is tracker latency. |
| `phase` | `at_rest`, `in_motion` or `unknown`. |
| `balls[].track` | Tracker id, stable while the ball stays visible. Not the ball number. |
| `balls[].x, y` | Ball centre in table mm, parallax corrected. |
| `balls[].sigma` | 1-sigma position uncertainty in mm, from the detector and averaging. |
| `balls[].conf` | Confidence that this is a real ball, 0–1. |
| `balls[].vx, vy` | mm/s (M5). |
| `balls[].number`, `kind`, `id_conf` | Identity (M4). `number` 0 is the cue ball. |
| `cue` | Cue stick (M6): `{"tip":[x,y],"butt":[x,y],"conf":c}` in table mm. |
| `timing_ms` | Per-stage time for this frame, so latency is always measured, never guessed. |

Fields for later milestones are omitted until they exist.

### event (M5 on)

```json
{"type":"event","kind":"shot_start","t":812.90,"seq":5150}
{"type":"event","kind":"pocketed","t":814.22,"track":7,"pocket":"FL"}
{"type":"event","kind":"shot_end","t":817.05,"seq":5410}
```

## Latency

Target from camera to screen: under 100 ms. Budget at 60 fps: exposure and readout plus USB and decode, about 20–30 ms (*unverified*); detection and tracking under 15 ms; transport under 1 ms on one machine; render and display one or two refresh intervals, 17–33 ms. We measure glass to glass at M3 by filming the table and the screen together with a phone at 240 fps while rolling a ball.

## Repository layout

```
billiard_tracking/
  README.md
  pyproject.toml, uv.lock, .python-version
  docs/                 architecture, calibration, tracking, hardware, milestones
  src/billiard_tracking/
    geometry.py         table constants, CameraModel, pixel <-> table mapping
    messages.py         table-state schema
    sources.py          frame sources: file, OpenCV camera, ffmpeg camera
    calibration.py      calibration files, table measurements, loading the calibrated camera
    lens.py             lens calibration from ChArUco views
    balls.py            find balls and measure their centres
    pose.py             camera pose from cushion-frozen balls
    markers.py          rail markers: bumped-camera detection and repair
    validate.py         accuracy checks
    overlay.py          table outline and top-down view for checking by eye
    synth.py            simple synthetic frames, for plumbing tests
    scene.py            ray-traced frames with exact geometry, for accuracy tests
  tools/
    camera_bringup.py   M0: modes, real frame rate, control locking, sample frames and clips
    calibrate.py        M1: lens, table, pose, markers, check, validate, view
    print_charts.py     ChArUco boards and rail markers as exact-scale PDFs
  tests/                pytest; synthetic clips always, real clips from data/clips/ when present
  data/clips/           reference recordings (git-ignored)
  calibration/          calibration outputs, JSON (M1)
  captures/             bring-up reports and samples (git-ignored)
```
