# Tracking

Order of work, as decided: balls at rest (M2), identity (M4), balls in motion (M5), cue (M6). Classical CV throughout. A neural detector is added only when something specific fails, most likely identity or the cue, and then it runs occasionally with the classical tracker filling in between.

Numbers below assume ≈ 36 px per ball and ≈ 1.6 mm per px (see `hardware.md`); they get replaced by measurements once the camera is here.

## Balls at rest (M2)

### Pipeline

1. **Table mask.** From calibration: the playing surface plus a margin into the pocket mouths, in image pixels. Everything outside is ignored, which removes the rails, the room and the player's body most of the time.
2. **Background.** An empty-table reference, the per-pixel median of a few seconds of the empty table with exposure and white balance locked. Kept per session, and refreshed slowly in areas confirmed empty.
3. **Foreground.** Colour distance from the background in Lab, so that a darker patch of the same cloth colour (a shadow) is not foreground but a ball of a different colour is. Small morphology to clean the mask.
4. **Candidates.** The expected ball radius in pixels at every table position comes from the camera model (it varies slightly across the frame). Candidates are peaks of the distance transform of the foreground mask near that radius, plus a circular Hough transform with a tight radius range as a second opinion. Peaks of the distance transform split touching balls, including a full rack.
5. **Sub-pixel centre.** For each candidate, edge points are sampled along rays from the rough centre, at the expected radius, and the ball's viewing cone is fitted to them robustly (RANSAC, then least squares; `balls.py`). Edge fits are used, not intensity centroids, because the bright highlights from the cans and the stripe pattern would pull a centroid.
6. **Map to table.** The fitted centre pixel goes through `CameraModel.pixels_to_table` at z = 28.575 mm, which removes lens distortion and parallax in one step.
7. **Average while at rest.** When nothing is moving, each ball's position is averaged over the last N frames (around 15), and `sigma` reports the spread. This cuts pixel noise by about 4×.

One subtle point: the outline of a sphere seen off-axis is an ellipse, about 25 % longer than wide at the end rails, and its centre is not where the ball's centre projects. From 60" the difference is about 0.45 mm at the end rails. (An earlier version of this note said under 0.1 mm. That was wrong.) So `balls.py` does not fit a circle in the image: the rays that graze a sphere form a circular cone whose axis points exactly at the ball centre, and it fits that cone to the edge pixels.

### Accuracy budget (target: centres within 3 mm)

| Source | Expected size |
|---|---|
| Sub-pixel circle fit, single frame | 0.1–0.3 px ≈ 0.2–0.5 mm |
| Averaging over 15 frames at rest | reduces the above by ≈ 4× |
| Lens calibration residual | ≈ 0.3–0.5 px ≈ 0.5–0.8 mm, worst in the corners |
| Pose (from cushion-frozen balls) | ≈ 1–2 mm |
| Table not matching nominal size | removed by measuring it |

The pose is the dominant term, which is why calibration validation (frozen pairs, cushion test) is part of M1 and M2.

### Expected failure cases

| Case | Why it fails | Mitigation |
|---|---|---|
| Racked or clustered balls | Merged foreground blob | Distance-transform peaks with a known radius; check that a cluster's area matches the number of balls found |
| Ball frozen to a cushion | Cushion shadow and the rail edge cut into the outline | Fit only the edge arc that faces the cloth; the table mask stops at the cushion nose |
| Ball in the pocket jaws or hanging over the pocket | Outline partly hidden and dark background | Allow partial arcs near pockets; mark `conf` lower |
| 2 and 10 (blue) on tournament blue cloth | Low colour contrast | Edge fit on luminance plus the highlight; measure on real clips first, this is a known risk |
| 8-ball and dark balls near pockets or shadows | Dark on dark | Colour distance plus shape; require a circular outline |
| Specular highlights from several cans | Saturated spots, possibly a false small blob | Ignore blobs far below ball size; exposure set so highlights do not bloom |
| Ball shadows | Shadows touch the ball and enlarge the blob | Shadows keep the cloth's chroma, so the Lab distance mostly rejects them |
| Player's arm, cue or body over the table | Occlusion, new foreground | Keep the last known position while a ball is occluded and the table is at rest; mark it occluded |
| Daylight from windows | Background and colours drift | Evenings first; slow background update; white balance locked |
| Chalk marks, cloth wear | Small foreground blobs | Size and circularity filters; they also enter the slow background update |
| Camera bumped | Every position is off | Rail-marker drift check (see `calibration.md`) |
| Balls near the frame edge | Highest lens distortion, possible clipping at the end rails | Calibration coverage in the corners; flag balls whose outline touches the image edge |

## Ball identity (M4)

Stages: cue ball, then solids versus stripes versus the 8, then individual numbers.

- **Learn the set under your lights.** A labelling session: place each ball alone in a few spots on the table; the tool records its colour statistics (hue and chroma of the coloured part, white fraction) with the locked camera settings. No guessing colours from a catalogue.
- **Cue ball.** Brightest, lowest chroma, almost no coloured pixels. Adam's cue ball has logo marks and several small tip-sized black dots, so a few dark specks inside a white disc are expected and must not push it towards stripe or another ball. The dots will help with spin estimation later.
- **Solid vs stripe.** The fraction of white pixels inside the ball disc. A stripe whose band faces the camera can look nearly solid, and a solid's highlight adds white, so this is a belief accumulated over frames, not a single-frame call. It is most reliable when a ball has rolled and stopped, because we see it again in a new orientation.
- **Number.** Hue of the coloured part, matched against the learned set, with the solid/stripe result.
- **Known confusions to test first:** 4/12 purple against 7/15 maroon; 3/11 red against 5/13 orange under warm light; 1/9 yellow solid against a yellow stripe showing mostly colour; 2/10 blue on blue cloth; 6/14 green on blue; the 8 against pockets.
- **Persistence.** Identity is attached to the track. Once a ball is identified at rest, the tracker carries it through motion and re-checks it when the ball stops. A conflict (two tracks claiming the same number) is resolved by `id_conf` and reported.

This is where a small neural classifier is most likely to earn its place, run on ball crops at rest only.

## Balls in motion (M5)

### Capture choices

- **Frame rate.** At 60 fps a ball at 10 m/s moves 167 mm (about three ball widths) between frames; at 90 fps, 111 mm. Ordinary shots at 1–4 m/s move 17–67 mm per frame at 60 fps, which is easy. The break is the hard case at any rate.
- **Exposure.** Short exposure cuts blur but adds noise and may show LED flicker (see `hardware.md`). We choose after the bring-up measurements, and possibly use a different exposure for motion work than for rest work.

### Pipeline

1. **Detection** as for rest, but with blur expected: a fast ball is a streak, a capsule shape whose length is speed × exposure. Fit a capsule; its centre is the ball position at mid-exposure and its length gives speed directly.
2. **Prediction.** One filter per track with a constant-acceleration model. Rolling balls decelerate slowly and smoothly (rolling resistance), sliding balls faster, so the process noise is tuned from clips.
3. **Association.** Detections are matched to predicted tracks by minimum total distance with a gate of a little over the predicted move. Sixteen balls are few enough to solve exactly.
4. **Collisions.** A ball-ball or cushion contact shows up as a sudden velocity change. When the prediction misses, re-associate within a wider gate and restart the filter's velocity. Physics priors help: contacts only happen where balls touch or at cushions.
5. **Pocketing.** A track that disappears inside a pocket region becomes a `pocketed` event; elsewhere a lost track is held as occluded for a short time.
6. **Phase.** `in_motion` starts when any ball moves more than about 3 mm from its rest position; `at_rest` when every ball's speed has stayed under a small threshold for about half a second. These emit `shot_start` and `shot_end`.
7. **Replay.** The session log already holds every frame's state, so replay with traced paths is a renderer feature.

### Expected failure cases

- Break: many fast, overlapping streaks in the first 100 ms. Expect to lose identity for a few frames and recover it as balls separate and slow, using identity at rest to correct the tracks afterwards.
- Ball jumping (airborne): leaves the z = 28.575 mm plane, so its mapped position is wrong while in the air. Detect from apparent size and flag.
- Arm and cue over moving balls: short occlusions, bridged by prediction.
- Kisses and frozen-ball contacts: two tracks merge into one blob for a frame or two.

## Cue (M6, design only)

The cue is a long thin object entering the table mask from outside, attached to the player. Candidates come from foreground minus known balls; a line fit (Hough or PCA on the blob) gives its axis; the tip is the end nearest the cue ball. Aim line = the extension of that axis through the cue ball. The tip is often under the bridge hand and the stick is partly over the rail, so expect to fit the visible shaft only. This is the second likely place for a learned detector. `PoolPhysics` predictions are driven from the aim line and a chosen speed.
