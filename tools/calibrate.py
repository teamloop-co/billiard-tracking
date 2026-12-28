#!/usr/bin/env python3
"""Calibrate the lens and the table. docs/calibration.md walks through it.

In order:

    uv run tools/calibrate.py lens                    # move the printed board around in view
    uv run tools/calibrate.py table                   # type in your tape measurements
    uv run tools/calibrate.py pose                    # balls frozen to the cushions at the diamonds
    uv run tools/calibrate.py markers                 # remember where the rail markers are
    uv run tools/calibrate.py validate pairs          # how accurate is it? also: cushion, spots

Any time later:

    uv run tools/calibrate.py check                   # has the camera been bumped?
    uv run tools/calibrate.py check --update          # and if so, fix the pose from the markers
    uv run tools/calibrate.py view                    # table drawn over the live picture

Camera options are the same as in camera_bringup.py (--device, --mode,
--backend). Instead of a camera, --input takes pictures, clips or a folder.
Every live run saves its pictures under captures/, so it can be solved again
with --input. Results go to calibration/ (--dir).
"""

from __future__ import annotations

import argparse
import datetime as dt
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from billiard_tracking import calibration as cal  # noqa: E402
from billiard_tracking import lens, markers, overlay, pose, validate  # noqa: E402
from billiard_tracking.calibration import CalibrationError  # noqa: E402
from billiard_tracking.sources import FileSource, LatestFrame  # noqa: E402
from camera_bringup import Mode, open_camera  # noqa: E402

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi"}
AVERAGE = 15  # frames averaged for one measurement
MAX_SPEED = 40.0  # px/s; slower than this, blur is well under half a pixel
WINDOW = "calibrate"


# ------------------------------------------------------------ pictures in


def input_files(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXT | VIDEO_EXT)
        elif p.exists():
            out.append(p)
        else:
            raise CalibrationError(f"{p} does not exist")
    if not out:
        raise CalibrationError("no pictures or clips found in --input")
    return out


def average(frames: list[np.ndarray]) -> np.ndarray:
    return np.clip(np.mean(np.stack(frames).astype(np.float32), axis=0) + 0.5, 0, 255).astype(np.uint8)


def still_images(paths: list[Path]) -> list[np.ndarray]:
    """One picture per file; the first frames of a clip are averaged."""
    out = []
    for p in input_files(paths):
        if p.suffix.lower() in VIDEO_EXT:
            src = FileSource(p)
            frames = [f.image for f, _ in zip(src, range(AVERAGE))]
            src.close()
            if not frames:
                raise CalibrationError(f"{p} has no readable frames")
            out.append(average(frames))
        else:
            img = cv2.imread(str(p))
            if img is None:
                raise CalibrationError(f"cannot read {p}")
            out.append(img)
    return out


class Camera:
    """A live camera that always hands over the newest frame."""

    def __init__(self, args):
        try:
            self.raw = open_camera(args, args.mode)
        except IOError as e:
            raise CalibrationError(f"{e}. Try: uv run tools/camera_bringup.py list") from e
        self.live = LatestFrame(self.raw)
        self.last = -1
        self.want = (args.mode.width, args.mode.height)
        end = time.monotonic() + args.warmup
        self.frame()
        while time.monotonic() < end:
            self.frame()

    def frame(self):
        f = self.live.get(self.last, timeout=10.0)
        if f is None:
            detail = self.raw.stderr_text().strip() if hasattr(self.raw, "stderr_text") else ""
            self.close()
            raise CalibrationError("no picture from the camera. " + (detail or "Is another app using it?"))
        size = f.image.shape[1::-1]
        if size != self.want:
            self.close()
            raise CalibrationError(f"asked for {self.want[0]}x{self.want[1]} but the camera sent {size[0]}x{size[1]}. "
                                   "Pick a mode it supports with --mode.")
        self.last = f.index
        return f

    def average(self) -> np.ndarray:
        return average([self.frame().image for _ in range(AVERAGE)])

    def close(self) -> None:
        self.live.close()


def one_shot(args) -> list[np.ndarray]:
    if args.input:
        return still_images(args.input)
    cam = Camera(args)
    try:
        return [cam.average()]
    finally:
        cam.close()


def capture_dir(kind: str) -> Path:
    d = Path("captures") / f"calib-{kind}-{dt.datetime.now():%Y%m%d-%H%M%S}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------- the screen


def beep(sound: str = "Tink") -> None:
    """You are looking at the board or the table, not the screen, so say it out loud."""
    if platform.system() == "Darwin" and shutil.which("afplay"):
        subprocess.Popen(["afplay", f"/System/Library/Sounds/{sound}.aiff"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        print("\a", end="", flush=True)


class Screen:
    def __init__(self, on_click=None):
        self.turned, self.scale, self.shape = False, 1.0, (1, 1)
        try:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        except cv2.error as e:
            raise CalibrationError("cannot open a window here. Use --input with saved pictures.") from e
        if on_click:
            def mouse(event, x, y, *_):
                if event == cv2.EVENT_LBUTTONDOWN:
                    if self.turned:
                        x, y = self.shape[1] - 1 - x, self.shape[0] - 1 - y
                    on_click((x / self.scale, y / self.scale))
            cv2.setMouseCallback(WINDOW, mouse)

    def show(self, img: np.ndarray, lines: list[tuple[str, tuple]]) -> str:
        """Draw, return the key pressed ('' if none). R turns the picture upside down."""
        self.scale = 1280 / img.shape[1]
        out = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        self.shape = out.shape
        if self.turned:
            out = cv2.rotate(out, cv2.ROTATE_180)
        for i, (msg, colour) in enumerate(lines):
            overlay.text(out, msg, (16, 34 + 32 * i), colour, 0.8)
        cv2.imshow(WINDOW, out)
        k = cv2.waitKey(1) & 0xFF
        key = {13: "enter", 10: "enter", 27: "q", 32: "space", 255: ""}.get(k, chr(k).lower())
        if key == "r":
            self.turned = not self.turned
        return key

    def close(self) -> None:
        cv2.destroyWindow(WINDOW)
        cv2.waitKey(1)


def report(problems: list[str], ok: str) -> int:
    for p in problems:
        print(f"  ! {p}")
    print(f"\n{'NOT GOOD ENOUGH YET. ' + 'See the notes above.' if problems else ok}")
    return 1 if problems else 0


# ------------------------------------------------------------------- lens


def draw_coverage(img: np.ndarray, col: lens.Collector) -> None:
    w, h = col.image_size
    cw, ch = w / lens.GRID[0], h / lens.GRID[1]
    tint = img.copy()
    for r, c in col.empty_cells:
        cv2.rectangle(tint, (int(c * cw), int(r * ch)), (int((c + 1) * cw), int((r + 1) * ch)), overlay.RED, -1)
    cv2.addWeighted(tint, 0.35, img, 0.65, 0, img)


def lens_live(args, board: lens.Board) -> tuple[lens.LensResult, Path]:
    cam = Camera(args)
    out = capture_dir("lens")
    screen = Screen()
    col = lens.Collector(board, cam.want)
    prev, note, flash = None, "", 0.0
    print("Hold the board 24-30 inches from the camera. It takes a picture (and beeps) whenever the board is still\n"
          "and somewhere new. Enter = finish now, R = turn the picture around, Q = quit.")
    try:
        while True:
            f = cam.frame()
            view = board.detect(f.image)
            shown = f.image.copy()
            status = ("I can't see the board", overlay.RED)
            if view is not None:
                for p in view.px:
                    cv2.circle(shown, (round(p[0]), round(p[1])), 5, overlay.GREEN, -1)
                speed = np.inf
                if prev is not None and f.t > prev[0]:
                    _, i, j = np.intersect1d(view.ids, prev[1].ids, return_indices=True)
                    if len(i):
                        speed = float(np.median(np.linalg.norm(view.px[i] - prev[1].px[j], axis=1))) / (f.t - prev[0])
                prev = (f.t, view)
                if speed > MAX_SPEED:
                    status = ("Hold still", overlay.AMBER)
                else:
                    status = ("Got this one. Move or tilt the board", overlay.GREEN)
                    view.name = f"view_{len(list(out.glob('*.png'))):03d}.png"
                    if len(view.ids) < lens.MIN_CORNERS:
                        status = ("Show more of the board", overlay.AMBER)
                    elif col.offer(view):
                        cv2.imwrite(str(out / view.name), f.image)
                        flash = time.monotonic() + 0.25
                        beep()
            else:
                prev = None
            draw_coverage(shown, col)
            if time.monotonic() < flash:
                cv2.rectangle(shown, (0, 0), (cam.want[0] - 1, cam.want[1] - 1), overlay.GREEN, 30)
            key = screen.show(shown, [
                status, (col.hint(), overlay.WHITE),
                (f"{len(col.views)} pictures, {col.tilted} tilted, {len(col.empty_cells)} red areas left  {note}",
                 overlay.GREY)])
            if key == "q":
                raise CalibrationError(f"stopped. The pictures so far are in {out}")
            if key == "enter" or col.done:
                try:
                    res = lens.solve_lens(board, col.views, cam.want)
                except CalibrationError as e:
                    print(e)
                    continue
                if key == "enter" or not res.problems() or len(col.views) >= 80:
                    beep("Glass")
                    return res, out
                # Dropped views may have reopened a hole: carry on with the good ones.
                gone = {name for name, _ in res.dropped}
                n = len(col.views)
                kept = [(v, t) for v, t in zip(col.views, col.tilts) if v.name not in gone]
                col.views, col.tilts = [v for v, _ in kept], [t for _, t in kept]
                if len(kept) == n and col.done:
                    # Nothing left to collect that would help, so let the report say what is wrong.
                    beep("Basso")
                    return res, out
                note = "(a few were blurred, need some more)"
    finally:
        screen.close()
        cam.close()


def lens_offline(args, board: lens.Board) -> lens.LensResult:
    files = input_files(args.input)
    col, size = None, None

    def offer(img, name, always):
        nonlocal col, size
        if size is None:
            size = img.shape[1::-1]
            col = lens.Collector(board, size)
        if img.shape[1::-1] != size:
            raise CalibrationError(f"{name} is {img.shape[1]}x{img.shape[0]}, the others are {size[0]}x{size[1]}")
        v = board.detect(img, name)
        if v is not None and always:
            col.views.append(v)
        return v

    for p in files:
        if p.suffix.lower() in IMAGE_EXT:
            img = cv2.imread(str(p))
            if img is None:
                raise CalibrationError(f"cannot read {p}")
            offer(img, p.name, True)
            continue
        src, prev = FileSource(p), None
        for f in src:
            v = offer(f.image, f"{p.name}#{f.index}", False)
            if v is not None and prev is not None and f.t > prev[0]:
                _, i, j = np.intersect1d(v.ids, prev[1].ids, return_indices=True)
                if len(i) and np.median(np.linalg.norm(v.px[i] - prev[1].px[j], axis=1)) / (f.t - prev[0]) < MAX_SPEED:
                    col.offer(v)
            prev = (f.t, v) if v is not None else None
        src.close()
    return lens.solve_lens(board, col.views, size)


def cmd_lens(args) -> int:
    size = tuple(cal.parse_length_mm(s) for s in args.board_size) if args.board_size else None
    board = lens.Board.load(args.board, size) if args.board else lens.Board(size_mm=size)
    if args.input:
        res, src = lens_offline(args, board), ", ".join(str(p) for p in args.input)
    else:
        res, src = lens_live(args, board)
    data = {"calibration_id": cal.new_id(), "source": str(src), **res.to_dict()}
    if not args.input:
        data["mode"] = str(args.mode)
    path = cal.save_json(args.dir, cal.INTRINSICS, data)
    print(f"\nLens: {len(res.used)} pictures used, {len(res.dropped)} dropped, {res.tilted} tilted")
    print(f"  RMS error          {res.rms:.3f} px   (want under 0.5)")
    print(f"  focal length       {res.K[0, 0]:.1f} px, uncertain by {res.f_std_px:.1f}")
    print(f"  field of view      {res.diagonal_fov_deg:.1f} degrees corner to corner")
    print(f"  distortion k1, k2  {res.dist[0]:+.4f}, {res.dist[1]:+.4f}")
    print(f"  board bend         {res.bow_mm:.1f} mm   (corrected for)")
    print(f"  saved {path}")
    return report(res.problems(), "Lens calibration is good. Next: uv run tools/calibrate.py table")


# ------------------------------------------------------------------ table


def cmd_table(args) -> int:
    def ask(label, given, many):
        while True:
            text = given if given else input(f"{label}: ")
            try:
                v = [cal.parse_length_mm(x) for x in text.split(",")]
                if len(v) > 1 and not many:
                    raise ValueError("one number, please")
                return v
            except ValueError as e:
                if given:
                    raise CalibrationError(str(e)) from e
                print(f"  {e}")

    if not all((args.length, args.width, args.nose_height, args.rail_height)):
        print('Type lengths as 100-1/16in or in millimetres. Separate several readings with commas.\n')
    L = ask("Length, cushion nose to cushion nose (measure near both long rails and down the middle)", args.length, True)
    W = ask("Width, nose to nose (measure near both ends and either side of the side pockets)", args.width, True)
    N = ask("Height of the cushion nose above the cloth (about 1-7/16in)", args.nose_height, False)
    R = ask("Height of the rail top above the cloth, where the markers go", args.rail_height, False)
    table = cal.Table(float(np.mean(L)), float(np.mean(W)), N[0], R[0], {"length_mm": L, "width_mm": W})
    path = cal.save_json(args.dir, cal.TABLE, table.to_dict())
    print(f"\nTable: {table.length_mm:.1f} x {table.width_mm:.1f} mm "
          f"({table.length_mm / 25.4:.2f} x {table.width_mm / 25.4:.2f} in)")
    print(f"  a frozen ball's centre sits {table.frozen_offset_mm:.2f} mm from the nose")
    print(f"  saved {path}")
    for name, v in (("length", L), ("width", W)):
        if np.ptp(v) > 3:
            print(f"  ! Your {name} readings differ by {np.ptp(v):.1f} mm. Measure again; the cushions should be parallel.")
    print("\nNext: uv run tools/calibrate.py pose")
    return 0


# ------------------------------------------------------------------- pose


def pose_live(args, intr, table) -> tuple[list[np.ndarray], str, list | None, Path]:
    clicks: list = []
    clicking = False

    def click(p):
        if clicking and len(clicks) < 4:
            clicks.append(p)

    cam = Camera(args)
    out = capture_dir("pose")
    screen = Screen(click)
    foot, rounds = args.foot, []
    spots = pose.frozen_spots(table)
    print("SPACE = measure this layout (you can do several), ENTER = solve, F = swap head and foot,\n"
          "C = click the corner pockets by hand, R = turn the picture around, Q = quit.")
    try:
        while True:
            img = cam.frame().image
            shown = img.copy()
            lines = [(f"{len(rounds)} layouts measured", overlay.GREY)]
            if clicking and len(clicks) < 4:
                names = ("HEAD LEFT", "FOOT LEFT", "FOOT RIGHT", "HEAD RIGHT")
                lines.insert(0, (f"Click the {names[len(clicks)]} corner pocket (left as seen from the head)", overlay.AMBER))
                for p in clicks:
                    cv2.circle(shown, (round(p[0]), round(p[1])), 12, overlay.AMBER, 3)
            else:
                try:
                    guess = pose.pose_from_corners(clicks, intr, table) if len(clicks) == 4 \
                        else pose.rough_pose(img, intr, table, foot)
                    px = pose.ball_centres(img, guess)
                    pairs = pose.match(guess, px, spots, 140)
                    if len(pairs) >= pose.MIN_BALLS:
                        try:
                            guess = pose.solve_pose(guess, [px], table).cam
                            pairs = pose.match(guess, px, spots, 60)
                        except CalibrationError:
                            pass
                    overlay.draw_table(shown, guess, table)
                    used = {s for _, s in pairs}
                    overlay.draw_balls(shown, guess, np.array([[s.x, s.y] for i, s in enumerate(spots) if i not in used]),
                                       overlay.GREY)
                    if len(pairs):
                        overlay.draw_balls(shown, guess, guess.pixels_to_table(px[[b for b, _ in pairs]]))
                    lines.insert(0, (f"{len(pairs)} balls found at diamonds", overlay.GREEN if len(pairs) >= 12 else overlay.AMBER))
                    lines.insert(1, ("Is HEAD on the correct end? If not, press F", overlay.WHITE))
                except CalibrationError as e:
                    lines.insert(0, (str(e)[:90], overlay.RED))
                    if len(clicks) == 4:
                        clicks.clear()
            key = screen.show(shown, lines)
            if key == "q":
                raise CalibrationError("stopped, nothing saved")
            if key == "f":
                foot = "left" if foot == "right" else "right"
            if key == "c":
                clicking = True
                clicks.clear()
            if key == "space" or (key == "enter" and not rounds):
                rounds.append(cam.average())
                cv2.imwrite(str(out / f"round_{len(rounds) - 1}.png"), rounds[-1])
                beep()
            if key == "enter":
                return rounds, foot, clicks if len(clicks) == 4 else None, out
    finally:
        screen.close()
        cam.close()


def cmd_pose(args) -> int:
    intr, table = cal.load_intrinsics(args.dir), cal.load_table(args.dir)
    corners = None
    if args.corners:
        try:
            corners = [tuple(float(v) for v in c.split(",")) for c in args.corners]
            assert all(len(c) == 2 for c in corners)
        except (ValueError, AssertionError) as e:
            raise CalibrationError("--corners takes four u,v pixel pairs, e.g. 210,130 1690,170 1660,905 205,880") from e
    if args.input:
        images, foot, src = still_images(args.input), args.foot, args.input[0]
    else:
        images, foot, clicked, src = pose_live(args, intr, table)
        corners = clicked or corners
    check_size(images[0], intr)
    res = pose.solve_from_images(images, intr, table, foot, corners)
    cam, err = res.cam, res.errors_mm
    info = cal.pose_dict(cam)
    cid = cal.new_id()
    path = cal.save_json(args.dir, cal.POSE, {
        "calibration_id": cid, "intrinsics_id": intr.calibration_id, "method": "frozen balls", "source": str(src),
        "foot_side": foot, **info, "rms_px": round(res.rms_px, 4), "rail_bias_mm": res.rail_bias_mm(),
        "balls": [{"at": s.name, "across_mm": round(float(a), 2), "along_mm": round(float(b), 2)}
                  for s, (a, b) in zip(res.spots, err)],
        "rejected": [{"at": s.name, "across_mm": round(e, 2)} for s, e in res.rejected],
        "problems": res.problems()})
    x, y, z = cam.center
    print(f"\nPose from {len(res.spots)} balls")
    print(f"  camera height      {z:.0f} mm = {z / 25.4:.1f} in above the cloth. Compare with your tape: within an inch is fine.")
    print(f"  camera position    {abs(x) / 25.4:.1f} in towards the {'foot' if x > 0 else 'head'}, "
          f"{abs(y) / 25.4:.1f} in to the {'left' if y > 0 else 'right'} of centre (seen from the head)")
    print(f"  camera tilt        {info['tilt_deg']:.1f} degrees")
    print(f"  distance from cushion: rms {np.sqrt(np.mean(err[:, 0] ** 2)):.2f} mm, worst {np.abs(err[:, 0]).max():.2f} mm  (want under 2)")
    print(f"  along the cushion:     rms {np.sqrt(np.mean(err[:, 1] ** 2)):.1f} mm  (your aim at the diamonds, does not matter much)")
    print(f"  saved {path}")
    if (Path(args.dir) / cal.MARKERS).exists():
        print("  The rail markers belong to the previous pose. Run the markers step again.")
    save_picture(args, "pose", images[0], cam, table)
    return report(res.problems(), "Table calibration is good. Next: uv run tools/calibrate.py markers")


def check_size(img, intr) -> None:
    if img.shape[1::-1] != tuple(intr.image_size):
        raise CalibrationError(f"This picture is {img.shape[1]}x{img.shape[0]} but the lens was calibrated at "
                               f"{intr.image_size[0]}x{intr.image_size[1]}. Use the same --mode for both.")


def save_picture(args, name: str, img, cam, table) -> None:
    drawn = img.copy()
    overlay.draw_table(drawn, cam, table)
    xy = cam.pixels_to_table(pose.ball_centres(img, cam))
    overlay.draw_balls(drawn, cam, xy)
    a, b = Path(args.dir) / f"{name}_overlay.jpg", Path(args.dir) / f"{name}_topdown.jpg"
    cv2.imwrite(str(a), drawn)
    cv2.imwrite(str(b), overlay.top_down(img, cam, table, xy))
    print(f"  look at {a} and {b}: the green line should follow the cushion noses")


# ---------------------------------------------------------------- markers


def cmd_markers(args) -> int:
    cam, cid = cal.load_camera(args.dir)
    table = cal.load_table(args.dir)
    img = one_shot(args)[0]
    check_size(img, cam)
    ref = markers.locate(cam, markers.detect_markers(img), table.rail_height_mm)
    half = np.array([table.length_mm / 2, table.width_mm / 2])
    on_bed = [i for i, c in ref.items() if (np.abs(c.mean(0)) < half).all()]
    ref = {i: c for i, c in sorted(ref.items()) if i not in on_bed}
    for i in on_bed:
        print(f"  ignoring marker {i}: it is over the cloth, not on a rail")
    if len(ref) < markers.MIN_MARKERS:
        raise CalibrationError(f"Found {len(ref)} rail markers ({', '.join(map(str, ref)) or 'none'}); need at least "
                               f"{markers.MIN_MARKERS}, and 6 or more is better. They must lie flat, fully in view, "
                               "with their white border showing.")
    path = cal.save_json(args.dir, cal.MARKERS, {
        "pose_id": cid, "rail_height_mm": table.rail_height_mm,
        "markers": {str(i): np.round(c, 3).tolist() for i, c in ref.items()}})
    print(f"\nRegistered {len(ref)} rail markers: {', '.join(map(str, ref))}\n  saved {path}")
    problems = []
    spread = np.ptp(np.array([c.mean(0) for c in ref.values()]), axis=0)
    if len(ref) < 4 or (spread < half).any():
        problems.append("Spread at least 4 markers around the table, on both long rails and towards both ends.")
    return report(problems, "Markers are set. Next: uv run tools/calibrate.py validate pairs")


def cmd_check(args) -> int:
    cam, cid = cal.load_camera(args.dir)
    m = cal.load_json(args.dir, cal.MARKERS)
    if m["pose_id"] != cid:
        raise CalibrationError("The rail markers were registered with an older pose. Run: uv run tools/calibrate.py markers")
    ref = {int(k): np.array(v, float) for k, v in m["markers"].items()}
    img = one_shot(args)[0]
    check_size(img, cam)
    d = markers.check_drift(cam, ref, m["rail_height_mm"], markers.detect_markers(img))
    print(f"Markers seen: {len(d.seen)} of {len(ref)}" + (f" (missing {', '.join(map(str, d.missing))})" if d.missing else ""))
    if d.shift_px is None:
        print("TOO FEW MARKERS to tell whether the camera moved. Clear the rails and try again.")
        return 2
    for i in d.moved_markers:
        print(f"  ! Marker {i} has moved on the rail. Once the camera is right, run the markers step again.")
    if not d.bumped:
        print(f"OK. The camera has not moved (markers are within {d.shift_px:.2f} px).")
        return 0
    grid = np.array([[x, y] for x in (-1100, 0, 1100) for y in (-500, 0, 500)], float)
    px = d.cam.table_to_pixels(np.column_stack([grid, np.full(9, 28.575)]))
    was = np.linalg.norm(cam.pixels_to_table(px) - grid, axis=1)
    print(f"THE CAMERA HAS MOVED. Markers shifted {d.shift_px:.1f} px; ball positions are off by up to {was.max():.0f} mm.")
    print(f"  A new pose from the markers brings them back to {d.after_px:.2f} px.")
    if not args.update:
        print("  Save it with: uv run tools/calibrate.py check --update")
        return 1
    if d.after_px > markers.DRIFT_PX or len(d.seen) - len(d.moved_markers) < 4:
        raise CalibrationError("The markers do not agree well enough to trust a new pose. Redo the pose step with balls.")
    old = cal.load_json(args.dir, cal.POSE)
    new_id = cal.new_id()
    cal.save_json(args.dir, cal.POSE, {
        "calibration_id": new_id, "intrinsics_id": old["intrinsics_id"], "method": "rail markers",
        "previous_id": cid, "foot_side": old.get("foot_side"), **cal.pose_dict(d.cam),
        "marker_shift_px": round(d.shift_px, 3), "marker_error_after_px": round(d.after_px, 3), "problems": []})
    cal.save_json(args.dir, cal.MARKERS, {**m, "pose_id": new_id})
    print("  Saved the new pose.")
    return 0


# --------------------------------------------------------------- validate


def cmd_validate(args) -> int:
    cam, cid = cal.load_camera(args.dir)
    table = cal.load_table(args.dir)
    what = {"pairs": "Put balls down in touching pairs, spread out, some near each corner. Up to 8 pairs at a time.",
            "cushion": "Freeze balls to the cushions at places you did NOT use for the pose step.",
            "spots": "Put balls exactly on the head, centre and foot spots."}[args.kind]
    images = []
    if args.input:
        images = still_images(args.input)
    else:
        print(what)
        cam_live, out = Camera(args), capture_dir(f"validate-{args.kind}")
        try:
            while input("Press Enter to measure, or type Q then Enter when done: ").strip().lower() != "q":
                images.append(cam_live.average())
                cv2.imwrite(str(out / f"layout_{len(images) - 1}.png"), images[-1])
                n = len(measure(args.kind, images[-1], cam, table))
                print(f"  measured {n} {'pairs' if args.kind == 'pairs' else 'balls'}")
        finally:
            cam_live.close()
    if not images:
        raise CalibrationError("nothing measured")
    check_size(images[0], cam)
    rows = [r for img in images for r in measure(args.kind, img, cam, table)]
    s = validate.summarise(args.kind, rows)
    old = cal.load_json(args.dir, cal.VALIDATION) if (Path(args.dir) / cal.VALIDATION).exists() else {}
    if old.get("calibration_id") != cid:
        old = {}  # numbers for another calibration say nothing about this one
    path = cal.save_json(args.dir, cal.VALIDATION, {**old, "calibration_id": cid, args.kind: s})
    if not s["count"]:
        raise CalibrationError("Found nothing to measure. " + what)
    for r in rows:
        print(f"  at x {r['x']:+7.0f}, y {r['y']:+6.0f} mm: {r['error_mm']:+.2f} mm")
    print(f"\n{s['count']} measured: mean error {s['mean_mm']:.2f} mm, 95 % within {s['p95_mm']:.2f} mm, "
          f"worst {s['max_mm']:.2f} mm (target {s['target_mm']:g})\n  saved {path}")
    if args.kind == "pairs" and s["count"] < 10:
        print(f"  {s['count']} pairs is a start; ten across the table makes a fair test.")
    return report([] if s["pass"] else ["The worst error is over the target."], "Passed.")


def measure(kind: str, img, cam, table) -> list[dict]:
    xy = cam.pixels_to_table(pose.ball_centres(img, cam))
    if kind == "pairs":
        return validate.pair_errors(xy)
    return validate.cushion_errors(xy, table) if kind == "cushion" else validate.spot_errors(xy, table)


# ------------------------------------------------------------------- view


def cmd_view(args) -> int:
    cam, _ = cal.load_camera(args.dir)
    table = cal.load_table(args.dir)
    if args.input:
        img = still_images(args.input)[0]
        check_size(img, cam)
        save_picture(args, "view", img, cam, table)
        return 0
    live, screen, flat = Camera(args), Screen(), False
    print("T = switch between camera view and top-down view, R = turn the picture around, Q = quit.")
    try:
        while True:
            img = live.frame().image
            check_size(img, cam)
            try:
                xy = cam.pixels_to_table(pose.ball_centres(img, cam)).reshape(-1, 2)
            except CalibrationError:
                xy = np.empty((0, 2))
            if flat:
                shown = overlay.top_down(img, cam, table, xy)
            else:
                shown = img.copy()
                overlay.draw_table(shown, cam, table)
                overlay.draw_balls(shown, cam, xy)
            key = screen.show(shown, [(f"{len(xy)} balls", overlay.WHITE)])
            flat ^= key == "t"
            if key == "q":
                return 0
    finally:
        screen.close()
        live.close()


# ------------------------------------------------------------------- main


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dir", type=Path, default=Path("calibration"), help="where results are kept")
    cam = argparse.ArgumentParser(add_help=False, parents=[common])
    cam.add_argument("--device", default="0", help="AVFoundation index/name (macOS) or /dev/videoN (Linux)")
    cam.add_argument("--mode", type=Mode.parse, default=Mode(1920, 1200, 60), help="WxH@fps (default 1920x1200@60)")
    cam.add_argument("--backend", choices=["ffmpeg", "opencv"], default="ffmpeg")
    cam.add_argument("--pixel-format", help="ffmpeg pixel format")
    cam.add_argument("--warmup", type=float, default=2.0, help="seconds to let exposure settle")
    cam.add_argument("--input", type=Path, nargs="+", help="pictures, clips or a folder instead of the camera")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("lens", parents=[cam], help="learn how the lens bends the picture")
    p.add_argument("--board", type=Path, help="chart .json from print_charts.py (default: the Letter board)")
    p.add_argument("--board-size", nargs=2, metavar=("SHORT", "LONG"),
                   help="measured size of the printed checkerboard, only needed if the printer stretched one direction")
    p.set_defaults(run=cmd_lens)
    p = sub.add_parser("table", parents=[common], help="enter tape measurements")
    p.add_argument("--length", help='e.g. "100in,100-1/16in,100in"')
    p.add_argument("--width")
    p.add_argument("--nose-height")
    p.add_argument("--rail-height")
    p.set_defaults(run=cmd_table)
    p = sub.add_parser("pose", parents=[cam], help="find the camera from balls frozen to the cushions")
    p.add_argument("--foot", choices=["left", "right"], default="right", help="side of the picture the foot rail is on")
    p.add_argument("--corners", nargs=4, metavar="U,V", help="corner pocket pixels: head-left foot-left foot-right head-right")
    p.set_defaults(run=cmd_pose)
    p = sub.add_parser("markers", parents=[cam], help="remember where the rail markers are")
    p.set_defaults(run=cmd_markers)
    p = sub.add_parser("check", parents=[cam], help="has the camera moved?")
    p.add_argument("--update", action="store_true", help="save the new pose worked out from the markers")
    p.set_defaults(run=cmd_check)
    p = sub.add_parser("validate", parents=[cam], help="measure the accuracy")
    p.add_argument("kind", choices=["pairs", "cushion", "spots"])
    p.set_defaults(run=cmd_validate)
    p = sub.add_parser("view", parents=[cam], help="draw the calibrated table over the picture")
    p.set_defaults(run=cmd_view)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if getattr(args, "input", 1) is None and args.backend == "ffmpeg" and not shutil.which("ffmpeg"):
        print("ffmpeg not found. Install it (brew install ffmpeg) or use --backend opencv.")
        return 3
    try:
        return args.run(args)
    except CalibrationError as e:
        print(f"\n{e}")
        return 3
    except (KeyboardInterrupt, EOFError):
        print("\nstopped")
        return 130


if __name__ == "__main__":
    sys.exit(main())
