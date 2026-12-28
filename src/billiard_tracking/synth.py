"""Synthetic overhead frames with known ground truth.

Not a substitute for real clips. It exists so the offline test setup works
before the camera arrives, and so geometry code can be checked against exact
answers. Balls are drawn where the camera model projects their centres
(z = ball radius), so parallax is baked into the images the same way it is
in real footage.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import BALL_RADIUS_MM, PLAY_LENGTH_MM, PLAY_WIDTH_MM, CameraModel

CLOTH_BGR = (150, 90, 20)  # roughly tournament blue
RAIL_BGR = (25, 25, 35)
BALL_BGR = {
    0: (235, 235, 235), 1: (0, 200, 240), 2: (180, 60, 20), 3: (30, 30, 210),
    4: (120, 30, 90), 5: (0, 120, 240), 6: (40, 120, 20), 7: (30, 40, 120), 8: (20, 20, 20),
}


def render(cam: CameraModel, balls: dict[int, tuple[float, float]], scale: float = 1.0) -> np.ndarray:
    """Render one frame. balls maps number -> (x, y) table mm."""
    w, h = cam.image_size
    img = np.full((h, w, 3), RAIL_BGR, np.uint8)
    hx, hy = PLAY_LENGTH_MM / 2, PLAY_WIDTH_MM / 2
    corners = cam.table_to_pixels(np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]]))
    cv2.fillPoly(img, [np.round(corners).astype(np.int32)], CLOTH_BGR, cv2.LINE_AA)
    depth_c = cam.center[2] - BALL_RADIUS_MM
    for num, (x, y) in balls.items():
        (u, v), = cam.table_to_pixels(np.array([[x, y, BALL_RADIUS_MM]]))
        r_px = cam.K[0, 0] * BALL_RADIUS_MM / depth_c
        color = BALL_BGR.get(num if num <= 8 else num - 8, (200, 200, 200))
        center = (int(round(u * 16)), int(round(v * 16)))
        cv2.circle(img, center, int(round(r_px * 16)), color, -1, cv2.LINE_AA, shift=4)
        if num > 8:  # stripe: white band
            cv2.circle(img, center, int(round(r_px * 16 * 0.45)), (235, 235, 235), -1, cv2.LINE_AA, shift=4)
        hl = (int(round((u - r_px * 0.3) * 16)), int(round((v - r_px * 0.3) * 16)))
        cv2.circle(img, hl, int(round(r_px * 16 * 0.15)), (255, 255, 255), -1, cv2.LINE_AA, shift=4)
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def write_clip(
    path: str | Path,
    cam: CameraModel,
    frames: list[dict[int, tuple[float, float]]],
    fps: float = 30.0,
) -> Path:
    """Write an MJPEG .avi plus <clip>.truth.json with the ground-truth positions."""
    path = Path(path)
    w, h = cam.image_size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not vw.isOpened():
        raise IOError(f"cannot write {path}")
    for balls in frames:
        vw.write(render(cam, balls))
    vw.release()
    truth = [{str(k): list(v) for k, v in f.items()} for f in frames]
    path.with_suffix(".truth.json").write_text(json.dumps({"fps": fps, "frames": truth}))
    return path
