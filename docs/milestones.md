# Milestones

Rules: one milestone at a time. Design for the later ones, build only the current one. Every "done" is a measurement that can be rerun offline from recorded clips, unless it is about live hardware.

Adam's goal #1: see the ball tracking mechanics working and showing on screen. That is M0 → M3. Game-specific features wait until drills (M7).

## Setup (done 2026-12-20)

- Repo layout, `uv` project, pytest with synthetic clips and a slot for real clips.
- Design docs (this folder).
- `tools/print_charts.py`: ChArUco boards and rail markers as exact-scale PDFs.
- `tools/camera_bringup.py`: mode list, real frame rate, control locking, sample frames, clips.

## M0: camera bring-up and reference clips

Work: run the checklist in `hardware.md`; print and mount the charts.

Done when:

- `captures/bringup-*/report.md` records: the sensor size and full mode list; the measured frame rate and p99 frame interval at full resolution over the 12 ft cable; whether exposure, gain and white balance hold on macOS and by which route; the LED flicker measurement; and the measured field of view at the mount with mm per px.
- A keep-or-return decision is written down, inside the return window.
- The reference clips listed in `hardware.md` are in `data/clips/` with timestamps and notes, and `uv run pytest` runs the real-clip test against them.

## M1: calibration

Status: tools written and tested on simulated pictures (2026-12-28). The numbers below still have to be met on the real table.

Work: lens calibration tool, table measurements, pose from cushion-frozen balls, rail-marker drift check, validation tool, a debug view showing the undistorted, table-aligned image with the table outline and diamonds drawn from the model.

Done when:

- Lens RMS reprojection error < 0.5 px with corner coverage.
- Pose reprojection RMS < 1 px; across-cushion residual < 2 mm for every calibration ball.
- Frozen-pair distance 57.15 ± 1.5 mm at ten places across the table.
- A deliberately nudged camera is detected by the rail markers and the pose re-solved, with the before and after error reported.
- All of the above runs from a recorded calibration clip with no camera attached, and the validation numbers are saved in `calibration/validation.json`.

## M2: balls at rest

Work: the rest pipeline in `tracking.md`; the tracker process publishing `table_state` over the socket and to a session log.

Done when:

- On the recorded rest layouts (including a rack, frozen-to-cushion balls, balls in pocket jaws, and the 2/10/8 near pockets): every ball found, no false positives over a 5-minute empty-table clip.
- Centre error ≤ 3 mm at the 95th percentile against ground truth from frozen pairs and cushion-frozen balls; maximum reported too.
- Per-stage time per frame (capture, detect, map, publish) reported for full resolution on the Mac, and the frame rate the tracker sustains.
- Tests run the detector against the recorded clips and check the numbers above.

## M3: overhead display

Work: renderer process (pygame-ce, to confirm), screen output transform, live view from the socket, playback from a session log.

Done when:

- The laptop shows a top-down table with balls where they really are, updated live.
- Glass-to-glass latency measured (phone at 240 fps filming the table and the screen while a ball rolls): median and 95th percentile, target < 100 ms.
- The same renderer plays a session log at real speed with no tracker running.
- The output transform is an interface with one implementation (screen), so a projector output is an addition.

## M4: ball identity

Work: labelling session tool, cue ball, solid/stripe/8, then numbers; identity attached to tracks.

Done when:

- Accuracy measured on labelled rest layouts: cue ball ≥ 99.5 %, solid/stripe/8 ≥ 98 %, number ≥ 95 % (initial targets, to revisit with data), with the confusion matrix saved.
- The known confusions in `tracking.md` each have a test clip.

## M5: motion

Work: motion detection and tracking, phase detection, shot events, replay with traced paths.

Done when:

- On recorded slow rolls and ordinary shots: no identity swaps; track continuity ≥ 99 % of frames; positions at rest after the shot within the M2 target.
- `shot_start` / `shot_end` events within 50 ms of the true times (checked by hand-labelled frames on a few clips).
- On breaks: the number of frames with lost or swapped tracks is reported and all identities are correct once the balls stop.
- Replay in the renderer draws each ball's path from the session log.

## M6: cue tracking and predicted paths

Work: cue detection, aim line; Python port of `PoolPhysics` with tests against trajectories exported from the C# demo; predicted paths drawn live.

Done when:

- Aim-line angle error measured against a cue held in a jig at known angles.
- The physics port matches the C# engine on the exported golden shots (positions within 1 mm, event order identical).
- Predicted paths update live within the latency target.

## M7: drills

Work: show a layout, verify ball placement, score cue-ball position after the shot.

Done when: placement check and position scoring work on recorded drill attempts, with tolerances you choose.

## Later

On-table projection (an output transform plus projector calibration), a neural detector where classical CV measurably fails, the LLM coaching layer on top of session logs.
