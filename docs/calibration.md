# Calibration

Two calibrations, in this order:

1. **Lens (intrinsics)**: focal length, principal point, distortion. Done once per lens, focus setting and capture mode.
2. **Pose (extrinsics)**: where the camera sits relative to the table frame. Redone whenever the camera moves.

Pose plus intrinsics give a full camera model, so pixels map to table millimetres on any plane, including the ball-centre plane z = 28.575 mm. A cloth-plane homography is not enough on its own because of parallax (about 24 mm at the end rails); see `architecture.md`.

Outputs go to `calibration/` as JSON: `intrinsics.json`, `table.json`, `pose.json`, `markers.json`, `validation.json`. The lens and pose files each carry a `calibration_id` (the time it was made). The pose one is what the tracker puts in every message. Recalibrating the lens makes the old pose invalid, and the tools refuse to mix them.

Everything is one command, `tools/calibrate.py`:

| Step | Command | How often |
|---|---|---|
| 1 | `uv run tools/calibrate.py lens` | Once per lens, focus and capture mode |
| 2 | `uv run tools/calibrate.py table` | Once |
| 3 | `uv run tools/calibrate.py pose` | When the camera moves |
| 4 | `uv run tools/calibrate.py markers` | After every `pose` |
| 5 | `uv run tools/calibrate.py validate pairs` | After every `pose` |
| | `uv run tools/calibrate.py check` | Any time: has the camera been bumped? |
| | `uv run tools/calibrate.py view` | Any time: the model drawn over the live picture |

Camera options are the same as in bring-up: `--device`, `--mode 1920x1200@60`, `--backend`. Use the same `--mode` for every step. Live runs save their pictures under `captures/calib-*/`, and every step except `table` also takes `--input` with pictures, clips or a folder, so any result can be worked out again without the camera.

## 0. Print the charts (before the camera arrives)

```sh
uv run tools/print_charts.py          # writes print/*.pdf and a .json spec beside each
```

| Chart | Use |
|---|---|
| `charuco-letter.pdf` | Lens calibration, 0.6–0.75 m (24–30") from the camera. The only one needed. 7 × 9 squares of 25 mm. |
| `charuco-tabloid.pdf` | Same, larger, if you have an 11 × 17 printer. |
| `charuco-poster.pdf` | 24" × 36", for a print shop on foam board. 8 × 13 squares of 65 mm. Usable from the 60" mount. |
| `rail-markers.pdf` | Twelve 60 mm ArUco markers (4x4_50 dictionary), cut apart, for the rail tops. |

- Print at **Actual size / 100 %**, no "fit to page".
- Measure the 100 mm scale bar on each page with a steel rule. A small overall error does not matter: the lens result does not depend on the size of the board, and rail markers are measured where they lie. Only a printer that stretches one direction more than the other matters. If the checkerboard is not 175 × 225 mm in proportion, pass what you measured: `--board-size 174.6 225.3`.
- Mount boards dead flat: glue or spray-mount onto foam board, glass or a clipboard. The lens tool measures and corrects a gentle bend (see step 1), but not a crease or a ripple.

I checked detection on the generated PDFs at simulated camera resolutions: the letter board gives all 48 inner corners at 1.27 px/mm (≈ 0.75 m away) but only 24 of 48 at 0.62 px/mm (the 60" mount), so it is for close-range use only. The poster board gives all 84 corners at 0.62 and 0.5 px/mm. The rail markers decode at 0.62 px/mm.

## 1. Lens calibration

```sh
uv run tools/calibrate.py lens
```

Before you start: set the focus at the mount height and lock the lens set screw. Changing the focus afterwards means doing this step again.

What you do:

1. Hold the board 24–30" from the lens. With the camera on its mount, that means holding the board up under the camera, about 3 feet above the cloth. Taking the camera down and moving it over a board on the table works just as well.
2. Watch the laptop. The picture is covered in red squares. Move the board into them, right out to the corners, until they clear.
3. Tilt the board about 30° for half of the pictures, a different way each time.
4. Pause for a moment in each place. It takes the picture by itself when the board is nearly still, and beeps. Fingers over the edge of the board are fine.

It stops by itself when it has enough, usually 35 to 50 pictures. Enter finishes early, R turns the picture around, Q quits.

What the tool does: detects the ChArUco corners, solves the lens, throws out blurred views and stray corners, and solves again. It also solves for the *shape of the board*. In simulation, a page bowed by just 1 mm moved the focal length by 2 % while the RMS error still looked excellent (0.2 px), so a low RMS error alone does not prove a good calibration. With the bend solved for, the focal length came back to within 0.2 %.

Pass (the tool checks these and says what to redo): RMS under 0.5 px, the board seen in all four image corners, focal length uncertainty under 0.2 %, board bend under 2 mm. The "no distortion" lens claim shows up here as small k1 and k2.

## 2. Measure the table

```sh
uv run tools/calibrate.py table
```

It asks for four things. Type inches as `100-1/16in`, or plain millimetres, with several readings separated by commas:

- **Length**, cushion nose to cushion nose: near both long rails and down the middle.
- **Width**, nose to nose: near both ends and either side of the side pockets.
- **Height of the cushion nose** above the cloth (expect about 1-7/16", 36 mm).
- **Height of the rail top** above the cloth, where the rail markers will lie.

The table frame uses the averages, not the nominal 100" × 50". If the length and width do not fit each other, the pose step notices and says so.

## 3. Pose: balls frozen to the cushions

```sh
uv run tools/calibrate.py pose
```

Balls are the best calibration targets here: they are what we measure, and a ball frozen to a cushion has an exactly known distance from the cushion line, with its centre at exactly z = 28.575 mm.

What you do:

1. Take 14 balls: all of them except the blue 2 and 10, which are hardest to see on blue cloth. Freeze them at **diamonds 1, 3, 5 and 7 on both long rails** (8 balls) and **all three diamonds on both short rails** (6 balls). Other layouts work too: at least 8 balls, with some on every rail, and you can measure several layouts in a row with Space.
2. Line each ball up with its diamond by eye. Being a few millimetres out *along* the rail does not matter. Being *frozen* does.
3. In the window, check that every ball has a green ring and that HEAD is at the correct end (the head is where you break from). Press F if it is not. The table looks the same turned around, so only you can tell.
4. Press Enter.

The camera does not have to be centred. The first guess comes from the outline of the cloth, wherever it is in the picture. If that fails (something blue nearby, part of the table covered), press C and click the four corner pockets.

Known positions, with measured L × W and nose height h:

- Distance from the nose to the centre of a frozen ball: d = √(r² − (h − r)²) ≈ 27.5 mm. This is about 1 mm less than the ball radius r = 28.575 mm, because the nose touches the ball above its widest point.
- Long rail, diamond n: x = (n − 4) · L/8, y = ±(W/2 − d), z = r.
- Short rail, diamond n: x = ±(L/2 − d), y = (2 − n) · W/4, z = r.

What the tool does:

1. Finds the balls and measures each centre from its outline (`balls.py`; see `tracking.md` for why it is not a circle fit).
2. Pairs each ball with its nearest diamond and solves the pose by least squares, with the lens fixed. Each ball may slide along its cushion at a small cost, so your aim at the diamonds does not bend the result.
3. Tests every ball against a pose solved without it, and leaves out one that is not frozen, by name.
4. Writes `pose.json`, plus `pose_overlay.jpg` and `pose_topdown.jpg`. Look at them: the green line should follow the cushion noses.

Pass: every ball within 2 mm of its cushion line and reprojection error under 1 px. Compare the reported camera height with your tape as a sanity check.

## 4. Rail markers (drift detection)

```sh
uv run tools/calibrate.py markers          # once, after the pose
uv run tools/calibrate.py check            # any time later
uv run tools/calibrate.py check --update   # save the corrected pose
```

Stick 6 or more rail markers on the rail tops, spread around the table on both long rails and towards both ends, clear of the diamonds and of where your hands go. Keep the white border around each one. Blue painter's tape under them keeps them removable. Have them in place before the `pose` step if you can, so nothing gets nudged in between.

`markers` finds each marker in table coordinates using the pose and the measured rail-top height. `check` compares where they are now:

- All shifted together by more than 1 px: the camera was bumped. It says how far off ball positions had become and works out the new pose from the markers alone. `--update` saves it.
- One marker out of step with the rest: that marker was moved, not the camera. It is named and left out.
- Fewer than 3 visible: it says it cannot tell.

`check` exits with 0 for fine, 1 for moved, 2 for too few markers and 3 for an error. The tracker will run the same check every few seconds (M2).

## 5. Validate

```sh
uv run tools/calibrate.py validate pairs
uv run tools/calibrate.py validate cushion
uv run tools/calibrate.py validate spots
```

Each asks you to lay out balls and press Enter, as many times as you like, then Q. Results are kept in `calibration/validation.json` with the calibration they belong to.

1. **pairs**: two balls frozen together, at ten or more places including near each corner. The centre distance must be 57.15 mm. This checks scale and parallax everywhere, without needing to know absolute positions. Target: within 1.5 mm.
2. **cushion**: balls frozen to the cushions at places *not* used in step 3. The distance from the cushion is exact truth, so this is also the parallax check: uncorrected, a ball on the foot rail would read about 24 mm too far out. Target: within 2 mm.
3. **spots**: balls on the head, centre and foot spots. A sanity check only, as accurate as whoever placed them. Target: within 5 mm.

## What has been tested, and what has not

The tools were built before there was footage from the real camera. They are tested on ray-traced pictures (`scene.py`) with a camera 66" up, 3" off the centre line and tilted up to about 6°, with cushion shadows, glare, noise and JPEG compression. There, balls anywhere on the table land within 1 mm of the truth in clean pictures, and within about 2 mm in soft, dim or noisy ones. Real light, cloth and cushions will differ. The first `validate pairs` and `validate cushion` runs are the real measure.

## When to recalibrate

| Change | Lens | Pose |
|---|---|---|
| Camera bumped or remounted | | ✓ (markers detect it) |
| Focus or lens touched | ✓ | ✓ |
| Capture mode changed | ✓ (unless the mode is an exact scale of the calibrated one) | ✓ |
| New cloth, lights, ball set | | |

## Projector (later)

The projector needs its own table-to-projector mapping. With the camera calibrated, this is automatic: the projector shows a pattern of markers, the camera finds them, each found point is mapped to table millimetres on the cloth plane (z = 0), and the pairs (projector pixel, table mm) give a homography. The cloth is flat, so a homography is exact for anything drawn on it. It is saved as `calibration/projector.json` and used only by the projector output in the renderer.
