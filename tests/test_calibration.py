"""Calibration, checked against ray-traced pictures whose true geometry is known."""

import importlib.util
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from billiard_tracking import calibration as cal
from billiard_tracking import lens, markers, pose, validate
from billiard_tracking.balls import find_balls
from billiard_tracking.calibration import CalibrationError, Intrinsics, Table, parse_length_mm
from billiard_tracking.geometry import BALL_DIAMETER_MM, BALL_RADIUS_MM, CameraModel
from billiard_tracking.scene import finish, render_board, render_table

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("calibrate", ROOT / "tools" / "calibrate.py")
tool = importlib.util.module_from_spec(spec)
sys.modules["calibrate"] = tool
spec.loader.exec_module(tool)

SIZE = (1920, 1200)
K = np.array([[950.0, 0, 972], [0, 951, 594], [0, 0, 1]])
DIST = np.array([-0.03, 0.008, 0.0003, -0.0002, 0.0])
INTR = Intrinsics(K, DIST, SIZE, "lens-1")
TABLE = Table(2541.0, 1268.0, 36.5, 41.0)
MARKERS = {0: (-800, 755, 3), 1: (800, 755, 0), 2: (-800, -755, 2), 3: (800, -755, 5), 4: (-1390, -160, 90), 5: (1390, 160, 88)}


def camera(centre=(15, -76, 1676), tilt=(1.5, -1.0, 1.2)) -> CameraModel:
    """Adam's mount: about 66 in up and 3 in off the centre line, not perfectly level."""
    R = cv2.Rodrigues(np.radians(tilt))[0] @ np.diag([1.0, -1, -1])
    return CameraModel(K, DIST, R, -R @ np.array(centre, float), SIZE)


def table_error(est: CameraModel, true: CameraModel) -> float:
    """Worst error in mm over the whole table for a ball seen by the true camera."""
    g = np.array([[x, y, BALL_RADIUS_MM] for x in np.linspace(-1240, 1240, 9) for y in np.linspace(-600, 600, 5)])
    return float(np.linalg.norm(est.pixels_to_table(true.table_to_pixels(g)) - g[:, :2], axis=1).max())


def layout(seed=0, sigma_along=3.0, loose=None):
    """14 balls, without the blue 2 and 10: long-rail diamonds 1, 3, 5, 7 and every short-rail diamond."""
    rng = np.random.default_rng(seed)
    use = [s for s in pose.frozen_spots(TABLE) if "long" not in s.rail or s.diamond % 2]
    balls = {}
    for num, s in zip([0, 1, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15], use):
        p = np.array([s.x, s.y])
        p[1 - s.across] += rng.normal(0, sigma_along)
        if loose == s.name:
            p[s.across] -= np.sign(p[s.across]) * 8.0
        balls[num] = tuple(p)
    return balls


@pytest.fixture(scope="session")
def pictures(tmp_path_factory):
    d = tmp_path_factory.mktemp("table")
    cam = camera()
    s = np.sqrt(0.5) * BALL_DIAMETER_MM
    pairs = {1: (0, 0), 3: (BALL_DIAMETER_MM, 0), 4: (-1100, 480), 5: (-1100 + s, 480 + s), 6: (1050, -500),
             7: (1050, -500 + BALL_DIAMETER_MM), 8: (1100, 400), 9: (1100 + s, 400 - s), 0: (-900, -450), 11: (-900 + s, -450 - s)}
    bumped = camera((22, -70, 1676), (1.9, -1.2, 1.2))
    for name, img in {
        "frozen": render_table(cam, TABLE, layout(), MARKERS),
        "pairs": render_table(cam, TABLE, pairs, MARKERS, seed=1),
        "bumped": render_table(bumped, TABLE, {}, MARKERS, seed=2),
        "loose": render_table(cam, TABLE, layout(1, loose="foot rail, diamond 2"), MARKERS, seed=3),
    }.items():
        cv2.imwrite(str(d / f"{name}.png"), img)
    return d


def read(pictures, name):
    return cv2.imread(str(pictures / f"{name}.png"))


# ---------------------------------------------------------------- measurements


@pytest.mark.parametrize("text,mm", [
    ("2540", 2540), ("2540 mm", 2540), ("100in", 2540), ('100 1/16"', 2541.5875), ("100-1/16in", 2541.5875), ("1/2 in", 12.7),
    ("50.5 in", 1282.7)])
def test_parse_length(text, mm):
    assert parse_length_mm(text) == pytest.approx(mm)


@pytest.mark.parametrize("text", ["", "abc", "100 1/16", "1/0in", "-5"])
def test_parse_length_rejects(text):
    with pytest.raises(ValueError):
        parse_length_mm(text)


def test_table_in_wrong_units_is_refused():
    with pytest.raises(CalibrationError, match="unit"):
        Table(length_mm=100.0)


def test_frozen_ball_sits_closer_than_its_radius():
    # The nose touches above the ball's equator.
    t = Table(nose_height_mm=36.3)
    assert t.frozen_offset_mm == pytest.approx(27.51, abs=0.01)
    assert t.frozen_offset_mm**2 + (36.3 - BALL_RADIUS_MM) ** 2 == pytest.approx(BALL_RADIUS_MM**2)


# ------------------------------------------------------------------------ lens


def board_views(bow_mm=0.0, n=34, noise=0.12, blurred=()):
    """Corner detections from random board poses, 24-30 in away, over the whole frame."""
    board, rng, views = lens.Board(), np.random.default_rng(5), []
    pts = board.corners.copy()
    pts[:, 2] = bow_mm * (1 - ((pts[:, 0] / 175 - 0.5) * 2) ** 2)
    for i in range(n):
        u, v = ((i * 7) % 8 + 0.5) / 8 * SIZE[0], ((i * 3) % 5 + 0.5) / 5 * SIZE[1]
        z, a, tilt = rng.uniform(610, 760), rng.uniform(0, 2 * np.pi), rng.uniform(20, 38) if i % 2 else rng.uniform(0, 10)
        R = cv2.Rodrigues(np.array([math.cos(a), math.sin(a), 0]) * math.radians(tilt))[0]
        t = np.array([(u - 972) / 950 * z, (v - 594) / 950 * z, z]) - R @ np.array([87.5, 112.5, 0])
        px = cv2.projectPoints(pts, R, t, K, DIST)[0].reshape(-1, 2) + rng.normal(0, 8 if i in blurred else noise, (len(pts), 2))
        ok = ((px > 5) & (px < np.array(SIZE) - 5)).all(1)
        if ok.sum() >= lens.MIN_CORNERS:
            views.append(lens.View(np.nonzero(ok)[0], px[ok], f"v{i}"))
    return board, views


@pytest.mark.parametrize("bow", [0.0, 1.0])
def test_lens_recovered_even_if_the_page_bends(bow):
    board, views = board_views(bow)
    r = lens.solve_lens(board, views, SIZE)
    assert r.K[0, 0] == pytest.approx(950, abs=4)
    assert r.rms < 0.25
    assert r.tilted >= 10
    # What matters: a pose solved with this lens puts balls in the right place.
    intr, true = Intrinsics(r.K, r.dist, SIZE, "x"), camera()
    spots = pose.frozen_spots(TABLE)
    px = true.table_to_pixels(np.array([[s.x, s.y, BALL_RADIUS_MM] for s in spots]))
    guess = cal.camera_from_pose(intr, true.R, true.t)
    assert table_error(pose.solve_pose(guess, [px], TABLE).cam, true) < 1.5


def test_blurred_view_is_dropped():
    board, views = board_views(blurred={6})
    r = lens.solve_lens(board, views, SIZE)
    assert [n for n, _ in r.dropped] == ["v6"]
    assert r.K[0, 0] == pytest.approx(950, abs=4)


def test_few_flat_views_are_not_called_good():
    board, views = board_views()
    r = lens.solve_lens(board, views[::2][:9], SIZE)
    assert r.problems()
    with pytest.raises(CalibrationError, match="usable views"):
        lens.solve_lens(board, views[:3], SIZE)


def test_stretched_printout_can_be_corrected():
    assert lens.Board(size_mm=(175.0, 226.0)).corners[-1][1] == pytest.approx(200 * 226 / 225)
    with pytest.raises(CalibrationError):
        lens.Board(size_mm=(225.0, 175.0))


def test_board_is_detected_in_a_picture():
    board = lens.Board()
    tex = board.cv.generateImage((1750, 2250), marginSize=0, borderBits=1)
    rvec, tvec = np.array([0.4, -0.3, 0.2]), np.array([200.0, 60.0, 700.0])
    img = render_board(K, DIST, SIZE, tex, (175, 225), rvec, tvec)
    v = board.detect(img)
    want = cv2.projectPoints(board.corners[v.ids], rvec, tvec, K, DIST)[0].reshape(-1, 2)
    assert len(v.ids) >= 40  # tilted 29 degrees, so the far edge is small
    err = np.linalg.norm(v.px - want, axis=1)
    assert np.median(err) < 0.2 and err.max() < 1.2
    assert np.linalg.norm(lens.tilt_vector(board, v, SIZE)) == pytest.approx(math.degrees(0.5), abs=4)


def test_collector_wants_new_views_and_says_what_is_missing():
    board, views = board_views(n=80)
    c = lens.Collector(board, SIZE)
    assert c.offer(views[0]) and not c.offer(views[0])
    assert "red" in c.hint() or "Tilt" in c.hint()
    for v in views:
        c.offer(v)
    assert c.done and c.hint() == "Done"
    assert len(c.views) < 80


# ------------------------------------------------------------------------ pose


def test_balls_are_measured_to_a_millimetre(pictures):
    cam = camera()
    xy = cam.pixels_to_table(np.array([f.px for f in find_balls(read(pictures, "frozen"), cam)]))
    true = np.array(list(layout().values()))
    d = np.linalg.norm(xy[:, None] - true[None], axis=2)
    assert len(xy) == 14
    assert d.min(0).max() < 1.5


def test_pose_from_frozen_balls(pictures):
    r = pose.solve_from_images([read(pictures, "frozen")], INTR, TABLE)
    assert len(r.spots) == 14 and not r.rejected
    assert table_error(r.cam, camera()) < 1.5
    assert r.cam.center == pytest.approx(np.array([15, -76, 1676]), abs=4)
    assert np.abs(r.errors_mm[:, 0]).max() < 1.0
    assert r.problems() == []


def test_cushion_shadow_does_not_hide_the_balls():
    """A dark line under the noses used to cut the cushions, and half of each ball, out of the search area."""
    cam = camera((60, -110, 1600), (-5, 3, -4))
    balls = layout(1)
    balls[2], balls[10] = balls.pop(3), balls.pop(11)  # the two blue ones, on blue cloth
    img = render_table(cam, TABLE, balls, noise=0, jpeg=None, blur_px=0)
    img = finish(np.clip(img * 1.35, 0, 255), blur_px=0.8, jpeg=85)
    r = pose.solve_from_images([img], INTR, TABLE)
    assert len(r.spots) == 14 and table_error(r.cam, cam) < 2.0


def test_foot_on_the_left_turns_the_table_around(pictures):
    r = pose.solve_from_images([read(pictures, "frozen")], INTR, TABLE, foot="left")
    assert r.cam.center[:2] == pytest.approx([-15, 76], abs=4)


def test_pose_from_clicked_corners(pictures):
    x, y = TABLE.length_mm / 2, TABLE.width_mm / 2
    clicks = camera().table_to_pixels(np.array([[-x, y, 0], [x, y, 0], [x, -y, 0], [-x, -y, 0]])) + [[9, -7], [-8, 6], [5, 8], [-6, -9]]
    r = pose.solve_from_images([read(pictures, "frozen")], INTR, TABLE, corners_px=clicks)
    assert table_error(r.cam, camera()) < 1.5
    with pytest.raises(CalibrationError, match="order"):
        pose.pose_from_corners(clicks[[1, 0, 2, 3]], INTR, TABLE)


def test_ball_not_frozen_is_named_and_ignored(pictures):
    r = pose.solve_from_images([read(pictures, "loose")], INTR, TABLE)
    assert [s.name for s, _ in r.rejected] == ["foot rail, diamond 2"]
    assert r.rejected[0][1] == pytest.approx(-8, abs=2)
    assert table_error(r.cam, camera()) < 1.5


def exact_px(table=TABLE):
    spots = pose.frozen_spots(table)
    return spots, camera().table_to_pixels(np.array([[s.x, s.y, BALL_RADIUS_MM] for s in spots]))


def test_wrong_tape_measurement_is_noticed():
    _, px = exact_px()
    r = pose.solve_pose(camera(), [px], replace(TABLE, width_mm=TABLE.width_mm + 5))
    assert any("disagree about the table size" in p for p in r.problems())


def test_two_layouts_combine_and_a_missing_rail_is_refused():
    spots, px = exact_px()
    r = pose.solve_pose(camera((40, -40, 1650), (0, 0, 0)), [px[::2], px[1::2]], TABLE)
    assert len(r.spots) == 18 and table_error(r.cam, camera()) < 0.05
    keep = [i for i, s in enumerate(spots) if s.rail != "foot rail"]
    with pytest.raises(CalibrationError, match="foot rail"):
        pose.solve_pose(camera(), [px[keep]], TABLE)
    with pytest.raises(CalibrationError, match="need at least"):
        pose.solve_pose(camera(), [px[:4]], TABLE)


# --------------------------------------------------------------------- markers


def test_bumped_camera_is_detected_and_fixed(pictures):
    cam, bumped = camera(), camera((22, -70, 1676), (1.9, -1.2, 1.2))
    ref = markers.locate(cam, markers.detect_markers(read(pictures, "frozen")), TABLE.rail_height_mm)
    assert sorted(ref) == [0, 1, 2, 3, 4, 5]
    for i, (x, y, _) in MARKERS.items():
        assert ref[i].mean(0) == pytest.approx([x, y], abs=1)
    still = markers.check_drift(cam, ref, TABLE.rail_height_mm, markers.detect_markers(read(pictures, "pairs")))
    assert not still.bumped and still.shift_px < 0.3
    d = markers.check_drift(cam, ref, TABLE.rail_height_mm, markers.detect_markers(read(pictures, "bumped")))
    assert d.bumped and not d.moved_markers
    assert table_error(cam, bumped) > 5
    assert table_error(d.cam, bumped) < 1.5


def test_one_moved_marker_is_not_a_bumped_camera():
    cam = camera()
    half = np.array([[-30, 30], [30, 30], [30, -30], [-30, -30]], float)
    ref = {i: half + [x, y] for i, (x, y, _) in MARKERS.items()}
    seen = {i: cam.table_to_pixels(np.column_stack([c + ([25, 0] if i == 3 else [0, 0]), np.full(4, 41.0)])) for i, c in ref.items()}
    d = markers.check_drift(cam, ref, 41.0, seen)
    assert d.moved_markers == [3] and not d.bumped
    few = markers.check_drift(cam, ref, 41.0, {0: seen[0]})
    assert few.shift_px is None and not few.bumped


# ------------------------------------------------------------------ validation


def test_pair_and_cushion_errors():
    xy = np.array([[0, 0], [BALL_DIAMETER_MM + 1, 0], [500, 0], [500, 200]], float)
    (r,) = validate.pair_errors(xy)
    assert r["error_mm"] == pytest.approx(1.0)
    edge = TABLE.width_mm / 2 - TABLE.frozen_offset_mm
    rows = validate.cushion_errors(np.array([[300, edge + 0.5], [0, 0], [100, -edge + 2]]), TABLE)
    assert [r["error_mm"] for r in rows] == pytest.approx([0.5, -2.0])
    assert validate.summarise("pairs", [])["pass"] is False


# ------------------------------------------------------------ the tool, end to end


def test_whole_table_calibration_from_saved_pictures(pictures, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    run = lambda *a: tool.main([a[0], "--dir", "c", *map(str, a[1:])])  # noqa: E731
    pic = lambda n: pictures / f"{n}.png"  # noqa: E731

    assert run("pose", "--input", pic("frozen")) == 3
    assert "calibrate.py lens" in capsys.readouterr().out
    cal.save_json("c", cal.INTRINSICS, {"calibration_id": "lens-1", "K": K.tolist(), "dist": DIST.tolist(), "image_size": SIZE})
    assert run("table", "--length", "2540,2541,2542", "--width", "1268", "--nose-height", "36.5", "--rail-height", "41") == 0
    assert run("pose", "--input", pic("frozen")) == 0
    assert (tmp_path / "c" / "pose_topdown.jpg").exists()
    assert run("markers", "--input", pic("frozen")) == 0
    assert run("check", "--input", pic("frozen")) == 0
    assert run("validate", "pairs", "--input", pic("pairs")) == 0
    v = json.loads(Path("c/validation.json").read_text())
    assert v["pairs"]["count"] == 5 and v["pairs"]["max_mm"] < 1.5
    assert run("validate", "cushion", "--input", pic("frozen")) == 0
    assert set(json.loads(Path("c/validation.json").read_text())) == {"calibration_id", "pairs", "cushion"}

    assert run("check", "--input", pic("bumped")) == 1
    assert run("check", "--input", pic("bumped"), "--update") == 0
    assert run("check", "--input", pic("bumped")) == 0
    cam, _ = cal.load_camera("c")
    assert table_error(cam, camera((22, -70, 1676), (1.9, -1.2, 1.2))) < 1.5

    # A new lens calibration makes the old pose invalid.
    cal.save_json("c", cal.INTRINSICS, {"calibration_id": "lens-2", "K": K.tolist(), "dist": DIST.tolist(), "image_size": SIZE})
    assert run("check", "--input", pic("frozen")) == 3
