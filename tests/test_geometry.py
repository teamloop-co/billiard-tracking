import numpy as np
import pytest

from billiard_tracking.geometry import (
    BALL_RADIUS_MM,
    PLAY_LENGTH_MM,
    CameraModel,
    field_of_view_mm,
    parallax_shift_mm,
)


def test_field_of_view_matches_brief():
    # 100 deg diagonal, 16:10 sensor, 60" up: about 121" x 76".
    w, h = field_of_view_mm()
    assert w / 25.4 == pytest.approx(121.3, abs=0.5)
    assert h / 25.4 == pytest.approx(75.8, abs=0.5)


def test_ball_diameter_in_pixels():
    cam = CameraModel.ideal_overhead()
    px_per_mm = cam.K[0, 0] / (1524.0 - BALL_RADIUS_MM)
    assert 2 * BALL_RADIUS_MM * px_per_mm == pytest.approx(36.3, abs=0.5)


def test_parallax_near_end_rail_is_about_24mm():
    x = PLAY_LENGTH_MM / 2 - BALL_RADIUS_MM  # ball frozen to the foot rail
    assert parallax_shift_mm(x) == pytest.approx(23.7, abs=0.2)


@pytest.mark.parametrize("offset", [(0.0, 0.0), (120.0, -45.0)])
def test_round_trip_at_ball_height(offset):
    cam = CameraModel.ideal_overhead(dist=[-0.05, 0.01, 0, 0, 0], offset_mm=offset)
    truth = np.array([[0, 0], [1241.4, 606.4], [-1000, -500], [300, 200]], float)
    pts3 = np.column_stack([truth, np.full(len(truth), BALL_RADIUS_MM)])
    px = cam.table_to_pixels(pts3)
    back = cam.pixels_to_table(px)
    assert np.abs(back - truth).max() < 0.01


def test_cloth_plane_mapping_shows_the_parallax_error():
    cam = CameraModel.ideal_overhead()
    x = PLAY_LENGTH_MM / 2 - BALL_RADIUS_MM
    px = cam.table_to_pixels(np.array([[x, 0, BALL_RADIUS_MM]]))
    on_cloth = cam.pixels_to_table(px, z_mm=0.0)[0]
    assert on_cloth[0] - x == pytest.approx(parallax_shift_mm(x), abs=0.05)
