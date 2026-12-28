# Hardware

## Known

| Item | Value |
|---|---|
| Table | Olhausen Grand Champion 3, 9 ft. Playing surface 100" × 50" nominal (2540 × 1270 mm). Measure nose to nose and record it in `calibration/table.json`. |
| Cloth | Simonis 860, tournament blue |
| Balls | Aramith Tournament black ("TV") set, 57.15 mm |
| Lighting | Bright LED can lights over the table, plus windows. Daylight varies, so evenings are the reliable condition at first. |
| Camera mount | 1524 mm (60") above the cloth, pointing straight down, near table centre. Probably the maximum height. Lens can be changed (M12). |
| Camera | ELP global-shutter USB module, USB 2.0, UVC, "1080p class", up to 90 fps, M12 lens "100° no distortion" |
| Cable | About 12 ft (3.7 m) USB 3 cable. Within the 5 m USB 2.0 limit for a passive cable. |
| Computer | Apple silicon Mac laptop for the prototype. May move processing to Linux later. |
| Display (v1) | The laptop screen |

## Room (from Adam's photos, Dec 20)

- **Mount height.** 60" is to the bottom of a soffit (ductwork) that runs along one long side. The ceiling over the table is higher, so the camera can go up. The soffit cannot block the view: a camera at height H, with the soffit edge s mm to the side at 60", only loses table points farther than s·H/(H − 1524) mm away, which is metres for any realistic s. Raising the camera widens the view the same way a wider lens would, with no new lens:

  | Lens height above cloth | Footprint (100° diag) | Spare past each end rail | Ball |
  |---|---|---|---|
  | 60" (1524 mm) | 121" × 76" | ≈ 4" | ≈ 36 px |
  | 66" (1676 mm) | 133" × 83" | ≈ 10" | ≈ 33 px |
  | 72" (1829 mm) | 146" × 91" | ≈ 16" | ≈ 30 px |

  About 66" is the sweet spot: the same margin as the alternative lens, and still about 33 px per ball. Keep the camera centred over the table even if the ceiling bay is not.
- **Lighting.** General recessed cans, not a fixture over the table. Expect several highlights per ball and uneven brightness towards the ends. Check uniformity on the `empty_table` clip.
- **Ceiling fans.** Spinning blades under the cans make moving shadows and flicker on the cloth. Keep them off during sessions, and keep them out of the camera's view.
- **Daylight.** Windows and French doors put direct sun on the floor near the table. Evenings first, as planned.
- **Rails.** Matte black rails with white round diamond inlays. The inlays are high-contrast landmarks at a known rail-top height, which helps refine the pose. The white rail-marker cards will stand out on black.
- **Balls.** The Aramith black set has black number circles on every ball, and the cue ball has black dots. Dark specks inside a ball are normal, not a sign of a stripe or a shadow.

## Assumed until bring-up

| Assumption | Why it matters | How bring-up checks it |
|---|---|---|
| Sensor is AR0234, 1920 × 1200, colour, global shutter | Resolution and aspect set the pixels per ball | `list` shows the modes; `system_profiler` names the device |
| High frame rates are MJPEG only | 1920 × 1200 YUYV is 4.6 MB a frame; USB 2.0 carries roughly 35–40 MB/s, so uncompressed tops out near 8 fps | Mode list and measured frame rate per mode |
| 100° is the diagonal field of view | Decides whether the rails fit in the frame | Measured footprint at the mount |
| About 30–36 px across a ball | Sets the achievable position accuracy | Measured from sample frames |

### What the numbers predict

From `src/billiard_tracking/geometry.py` (and its tests), for a rectilinear lens, 1920 × 1200, 100° diagonal, 1524 mm up:

- Focal length ≈ 950 px. Footprint on the cloth ≈ 3080 × 1925 mm (121" × 76").
- Scale ≈ 0.62 px/mm at the cloth, so a ball is ≈ 36 px across and 1 px ≈ 1.6 mm.
- The outside of the table (playing surface plus two rails of roughly 150–180 mm each) is ≈ 2850–2900 mm long, which leaves only ≈ 90–115 mm (about 4") spare at each end. A camera a few centimetres off centre, or rotated a degree or two, will clip a rail. Mount carefully and check with the live preview.
- If 100° turns out to be the *horizontal* field, the footprint is ≈ 3630 mm wide (143"): everything fits easily but a ball is only ≈ 30 px.
- Parallax at a ball frozen to an end rail is ≈ 24 mm. The code corrects it; see `architecture.md`.
- Depth of field: an M12 lens of ≈ 2.9 mm focal length at about f/2 has a hyperfocal distance near 0.7 m. Focused at 1.5 m, everything from about 0.5 m outwards is acceptably sharp, which is why lens calibration at 0.6–0.75 m works without refocusing (see `calibration.md`).

### Exposure, motion blur and LED flicker

A moving ball blurs by speed × exposure time. A hard break sends the cue ball at roughly 8–11 m/s; ordinary shots are 1–4 m/s.

| Exposure | Blur at 3 m/s | Blur at 10 m/s |
|---|---|---|
| 8.3 ms | 25 mm | 83 mm |
| 4 ms | 12 mm | 40 mm |
| 1 ms | 3 mm | 10 mm |

LED lights on 60 Hz mains flicker at 120 Hz unless their driver is flicker-free. With a global shutter there is no banding inside a frame, but brightness changes from frame to frame when the exposure is not a multiple of 8.33 ms. The bring-up `measure` step reports this as `luma_flicker_pct` and the dominant frequency. If the cans are flicker-free, use short exposures (1–2 ms) with more gain for motion. If they flicker, we either accept 8.33 ms for balls at rest, or normalise brightness per frame for motion tracking. This is a measurement, not a guess, so it goes in the bring-up report.

## Software to install on the Mac

```sh
brew install ffmpeg uv
# uvc-util, for exposure / gain / white balance on macOS:
git clone https://github.com/jtfrey/uvc-util.git && cd uvc-util/src
gcc -o uvc-util -framework IOKit -framework Foundation uvc-util.m UVCController.m UVCType.m UVCValue.m
sudo install -m 755 uvc-util /usr/local/bin/   # or anywhere on PATH
```

uvc-util talks to the camera through IOKit. It is old and its Apple-silicon support is not something I could confirm in advance, which is exactly what the bring-up tests. Fallbacks, in order: the `CameraController` app (open source, also IOKit) to see whether the camera accepts the controls at all; the camera's own defaults with auto exposure and white balance left on (workable for balls at rest under fixed evening light, poor for motion); the Linux mini PC, where `v4l2-ctl` controls are reliable.

On Linux: `sudo apt install ffmpeg v4l-utils usbutils`.

## Camera bring-up checklist

Do all of this inside the return window. Each step names the command; results land in `captures/bringup-<timestamp>/report.md` and `report.json`. Use one `--out` folder for the whole session so it is one report.

```sh
uv sync
OUT=captures/bringup-day1
```

1. **Identify the camera and its modes.**
   `uv run tools/camera_bringup.py list --out $OUT`
   - Pass: the camera appears; the mode list includes 1920 × 1200 (or tells us the real sensor size); the USB section shows it at 480 Mb/s.
   - Note the device index for `--device` and the uvc-util index for `--uvc-index`.
2. **Real frame rate at full resolution over the 12 ft cable.**
   `uv run tools/camera_bringup.py measure --out $OUT --device 0 --mode 1920x1200@60 --mode 1920x1200@90 --mode 1280x720@90 --seconds 15`
   - Pass: 1920 × 1200 delivers at least 60 unique fps with p99 frame interval under 1.5× the mean. Record what 90 fps really gives.
   - Repeat with `--backend opencv` to see whether OpenCV honours the mode on macOS (the report flags a size mismatch).
   - Check `luma_flicker_pct` with the cans on.
3. **Lock exposure, gain and white balance.**
   `uv run tools/camera_bringup.py controls --out $OUT --device 0 --mode 1920x1200@60 --exposure 40 --gain 16`
   - The script sets each control, reads it back, and checks the pixels: doubling exposure should roughly double brightness, a white balance change should move the colour ratios, and covering half the view (it prompts you) must not change the other half. Then it closes and reopens the stream to see if settings survive.
   - Pass: at least one route (uvc-util or OpenCV) gives exposure *held by pixels* = true and a scene-change brightness change under about 3 %.
   - If the 2× step saturates, lower `--exposure`.
4. **Mount at 60" and measure the field of view.**
   - Mount, aim straight down, image long axis along the table. Use `measure` and open the sample PNG.
   - In the frame, find the two end-rail cushion noses and measure the pixel distance between them along the centre line. mm per pixel = measured nose-to-nose length / that distance. Multiply by 1920 and 1200 for the footprint.
   - Pass: the playing surface and the full rails (diamonds included) are in frame with margin at both ends. If not: raise the camera, swap the lens, or accept cropping the rail tops (diamonds are useful but not essential, see `calibration.md`).
   - Check focus: zoom into a ball edge at the far corner of the frame. Lock the lens set screw once sharp, and do not touch it after lens calibration.
5. **Record reference clips** (evening, cans on, settings locked, 1920 × 1200 at the chosen rate):
   `uv run tools/camera_bringup.py record --device 0 --mode 1920x1200@60 --seconds 20 --name empty_table --notes "cans on, evening"`
   - `empty_table`: 20 s, nothing on the cloth.
   - `rest_layout_01` … `_05`: 10 s each. Include: all 16 balls spread out; a racked cluster; balls frozen to cushions and to each other; balls in the jaws of a pocket; the 2, 10 and 8 near pockets and shadows.
   - `slow_roll_01`, `_02`: a slow cue ball across the whole table and along a rail.
   - `break_01`, `_02`: a hard break, kept rolling until everything stops.
   - `shot_arm_cue_01` … `_03`: normal shots with your arm and cue in frame, including leaning over the table.
   - One clip at a second frame rate (90 fps if 60 was the default) of a medium-speed shot, to compare blur.
   - Clips go to `data/clips/` with a `.timestamps.csv` and a `.json` of notes. Back them up; they are git-ignored.
6. **Decide keep or return.** Keep if steps 2–4 pass. If the field of view or the control locking fails and no lens or Linux fallback fixes it, return the camera and note why in `report.md`.
