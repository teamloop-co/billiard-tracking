# billiard_tracking

Camera-based tracking and training system for a 9-ft pool table. An overhead camera tracks the balls (later the cue); a tracker process turns that into table state in millimetres; renderers draw it on a screen now and on the table with a projector later.

Current milestone: **M0, camera bring-up**. See `docs/milestones.md`.

## Quick start

```sh
brew install uv ffmpeg          # macOS; on Linux: uv, ffmpeg, v4l-utils
uv sync                         # creates .venv with numpy, opencv-python, pillow, pytest
uv run pytest                   # offline tests, no camera needed
```

## Before the camera arrives

```sh
uv run tools/print_charts.py    # print/*.pdf: ChArUco boards and rail markers
```

Print at 100 %, measure the scale bar, mount boards flat. Details in `docs/calibration.md`.

## The day the camera arrives

```sh
OUT=captures/bringup-day1
uv run tools/camera_bringup.py list     --out $OUT
uv run tools/camera_bringup.py measure  --out $OUT --device 0 --mode 1920x1200@60 --mode 1920x1200@90
uv run tools/camera_bringup.py controls --out $OUT --device 0 --mode 1920x1200@60
uv run tools/camera_bringup.py record   --device 0 --mode 1920x1200@60 --seconds 20 --name empty_table
```

Results are in `$OUT/report.md`. The full checklist, with pass criteria, is in `docs/hardware.md`. For exposure and white balance control on macOS, build `uvc-util` first (instructions in the same file).

## Calibrate

With the camera mounted and focused:

```sh
uv run tools/calibrate.py lens             # move the printed Letter board around in view
uv run tools/calibrate.py table            # type in tape measurements
uv run tools/calibrate.py pose             # balls frozen to the cushions at the diamonds
uv run tools/calibrate.py markers          # remember where the rail markers are
uv run tools/calibrate.py validate pairs   # how accurate is it?
uv run tools/calibrate.py check            # later: has the camera been bumped?
```

Add `--device` and `--mode` as in bring-up. Step by step: `docs/calibration.md`.

## Layout

| Path | What |
|---|---|
| `docs/` | Architecture, calibration, tracking, hardware, milestones |
| `src/billiard_tracking/` | Library: geometry and camera model, calibration, ball measurement, table-state messages, frame sources, synthetic frames |
| `tools/` | Command-line tools: bring-up, chart printing, calibration |
| `tests/` | pytest. Synthetic clips always; every video in `data/clips/` too, when present |
| `data/clips/` | Reference recordings, git-ignored |
| `captures/` | Bring-up reports and samples, git-ignored |

## Conventions

Table frame: origin at the centre of the playing surface, +x towards the foot rail, +y to the left seen from the head, +z up, millimetres. Ball positions are always parallax corrected (ball centres sit 28.575 mm above the cloth). See `docs/architecture.md`.
