# Calibration

Two calibrations, in this order:

1. **Lens (intrinsics)**: focal length, principal point, distortion. Done once per lens, focus setting and capture mode.
2. **Pose (extrinsics)**: where the camera sits relative to the table frame. Redone whenever the camera moves.

Pose plus intrinsics give a full camera model, so pixels map to table millimetres on any plane, including the ball-centre plane z = 28.575 mm. A cloth-plane homography is not enough on its own because of parallax (about 24 mm at the end rails); see `architecture.md`.

Outputs go to `calibration/` as JSON: `intrinsics.json`, `table.json`, `pose.json`, `markers.json`. Each run gets a `calibration_id` (its timestamp), which the tracker puts in every message.

The calibration tools are M1 work. This document is the procedure they will implement; the chart printing exists now.

## 0. Print the charts (before the camera arrives)

```sh
uv run tools/print_charts.py          # writes print/*.pdf and a .json spec beside each
```

| Chart | Use |
|---|---|
| `charuco-letter.pdf` | Lens calibration with the camera in hand, 0.6–0.75 m from the board. 7 × 9 squares of 25 mm. |
| `charuco-tabloid.pdf` | Same, larger, if you have an 11 × 17 printer. |
| `charuco-poster.pdf` | 24" × 36", for a print shop on foam board. 8 × 13 squares of 65 mm. Usable from the 60" mount. |
| `rail-markers.pdf` | Twelve 60 mm ArUco markers (4x4_50 dictionary), cut apart, for the rail tops. |

- Print at **Actual size / 100 %**, no "fit to page".
- Measure the 100 mm scale bar on each page with a steel rule. If it reads, say, 99.4 mm, note it; the calibration tool takes `--print-scale 0.994`.
- Mount boards dead flat: glue or spray-mount onto foam board, glass or a clipboard. A wavy board is the most common cause of bad lens calibration.

I checked detection on the generated PDFs at simulated camera resolutions: the letter board gives all 48 inner corners at 1.27 px/mm (≈ 0.75 m away) but only 24 of 48 at 0.62 px/mm (the 60" mount), so it is for close-range use only. The poster board gives all 84 corners at 0.62 and 0.5 px/mm. The rail markers decode at 0.62 px/mm.

## 1. Lens calibration

What you do:

1. Set focus first, at the mount height, and lock the lens set screw (hardware bring-up step 4). Focus changes the intrinsics.
2. Capture at the mode you will track at (e.g. 1920 × 1200). A different mode, especially a cropped or binned one, needs its own intrinsics.
3. Either:
   - **Letter board, camera in hand**: lay the board on the table, hold the camera 0.6–0.75 m above it, or
   - **Poster board, camera on the mount**: move the poster around the table.
4. Take 25–40 views. Cover the whole image, especially the corners and edges where distortion lives. Tilt the board up to about 45° in different directions in about half the views. Keep it still for each capture (the tool grabs a frame only when the board has been still for half a second).

What the tool does: detects ChArUco corners, runs `cv2.calibrateCamera` with the board geometry from the chart's `.json` (scaled by `--print-scale`), drops views with per-view error over 1 px and re-solves, and writes `intrinsics.json` with the mode, the RMS reprojection error, and the coverage map.

Pass: RMS reprojection error under 0.5 px, and the coverage map shows corners in all four image corners. The "no distortion" lens claim will show up here as small k1/k2; we still calibrate.

## 2. Measure the table

With a steel tape, nose to nose:

- Length at the head-string diamonds, the centre, and the foot-string diamonds.
- Width at the side pockets and at the second diamond from each end.
- Height of the cushion nose above the cloth (expect ≈ 36 mm) and of the rail top (for the rail markers).

Enter them in `calibration/table.json`. The table frame uses the measured length and width, not the nominal 100" × 50".

## 3. Pose: balls frozen to the cushions

Balls are the best calibration targets here: they are what we measure, and a ball frozen to a cushion has an exactly known distance from the cushion line (its radius), with the centre at exactly z = 28.575 mm.

What you do:

1. Place balls frozen to the cushions at each diamond between pockets: long-rail diamonds 1, 2, 3, 5, 6, 7 on both long rails (12) and diamonds 1, 2, 3 on both short rails (6). That is 18 positions; do it in two rounds if you prefer.
2. Line each ball up with its diamond by sighting across to the matching diamond on the opposite rail. Expect a few millimetres of error *along* the rail; the distance *from* the cushion is exact because the ball is frozen.
3. Run the pose tool with the live camera, or a recorded clip of the layout.

Known positions (with measured L × W):

- Long rail, diamond n: x = (n − 4) · L/8, y = ±(W/2 − 28.575), z = 28.575.
- Short rail, diamond n: x = ±(L/2 − 28.575), y = (2 − n) · W/4, z = 28.575.

What the tool does:

1. Starts from a rough pose: the ideal overhead model at the measured mount height, or four clicked pocket points if that is too far off.
2. Detects the balls (bright circles on blue cloth, radius known from the rough pose), refines each centre with a sub-pixel circle fit to the ball edge, and matches each to its nearest expected position.
3. Solves the pose with `cv2.solvePnP` (intrinsics fixed), then refines. Residuals are reported split into *across* the cushion (should be under 1–2 mm) and *along* it (sighting error, a few mm).
4. Writes `pose.json` with the residuals and the camera centre in table coordinates.

Pass: reprojection RMS under 1 px; across-cushion residuals under 2 mm on every ball.

## 4. Rail markers (drift detection)

Stick 4–8 rail markers on the rail tops or the frame, spread around the table, clear of the diamonds and where your hands do not usually go. Blue painter's tape under them keeps them removable.

After step 3, the tool locates each marker in table coordinates using the pose and the measured rail-top height. From then on the tracker checks the markers every few seconds. If they have moved by more than about 1 px, the camera has been bumped: it re-solves the pose from the markers alone and logs a warning with the size of the move. If too few markers are visible, it says so and stops publishing positions marked as calibrated.

## 5. Validate

Run these after every full calibration and keep the numbers in `calibration/validation.json`:

1. **Frozen pairs**: put two balls frozen together, at ten places across the table including near each corner. The measured centre distance must be 57.15 mm. This checks scale and parallax everywhere without needing to know absolute positions.
2. **Cushion test**: a new set of balls frozen to the cushions, at positions not used in step 3. The across-cushion coordinate is exact truth.
3. **Parallax check**: a ball frozen to the foot rail must read x ≈ L/2 − 28.6, not about 24 mm further out.
4. **Spots**: balls on the foot, head and centre spots, as a sanity check (the spots are only as accurate as whoever placed them).

Report mean, 95th percentile and maximum error in mm for each. The M2 target is centres within 3 mm.

## When to recalibrate

| Change | Lens | Pose |
|---|---|---|
| Camera bumped or remounted | | ✓ (markers detect it) |
| Focus or lens touched | ✓ | ✓ |
| Capture mode changed | ✓ (unless the mode is an exact scale of the calibrated one) | ✓ |
| New cloth, lights, ball set | | |

## Projector (later)

The projector needs its own table-to-projector mapping. With the camera calibrated, this is automatic: the projector shows a pattern of markers, the camera finds them, each found point is mapped to table millimetres on the cloth plane (z = 0), and the pairs (projector pixel, table mm) give a homography. The cloth is flat, so a homography is exact for anything drawn on it. It is saved as `calibration/projector.json` and used only by the projector output in the renderer.
