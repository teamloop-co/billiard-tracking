"""Ray-traced overhead pictures with exact ground truth, for testing calibration.

``synth.render`` draws balls as circles, which is fine for plumbing tests but
hides exactly the effects calibration has to handle. Here every pixel is a
viewing ray through the lens model that hits real shapes: spheres, cushions
with height, rail-top markers, a tilted chart.
"""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

from .calibration import Table
from .geometry import BALL_RADIUS_MM, CameraModel
from .synth import BALL_BGR

SS = 2  # supersampling per axis


@lru_cache(maxsize=2)
def _grid(K: bytes, dist: bytes, box: tuple[int, int, int, int]) -> np.ndarray:
    """Unit viewing rays in the camera frame for every subpixel of box = (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    u = (np.arange((x1 - x0) * SS) + 0.5) / SS + x0 - 0.5
    v = (np.arange((y1 - y0) * SS) + 0.5) / SS + y0 - 0.5
    uu, vv = np.meshgrid(u, v)
    n = cv2.undistortPoints(np.stack([uu, vv], -1).reshape(-1, 1, 2),
                            np.frombuffer(K).reshape(3, 3), np.frombuffer(dist)).reshape(-1, 2)
    d = np.column_stack([n, np.ones(len(n))]).astype(np.float32)
    return (d / np.linalg.norm(d, axis=1, keepdims=True)).reshape(uu.shape + (3,))


def _rays(cam: CameraModel, box=None) -> np.ndarray:
    box = box or (0, 0, *cam.image_size)
    g = _grid(np.asarray(cam.K, float).tobytes(), np.asarray(cam.dist, float).tobytes(), box)
    return g @ cam.R.astype(np.float32)


def finish(img: np.ndarray, blur_px: float = 0.7, noise: float = 2.0, jpeg: int | None = 90, seed: int = 0) -> np.ndarray:
    """Lens blur, sensor noise and MJPEG compression."""
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), blur_px) if blur_px else img.astype(np.float32)
    img = np.clip(img + np.random.default_rng(seed).normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    if jpeg:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1], cv2.IMREAD_COLOR)
    return img


def _down(big: np.ndarray) -> np.ndarray:
    return cv2.resize(big.astype(np.float32), None, fx=1 / SS, fy=1 / SS, interpolation=cv2.INTER_AREA)


def render_table(cam: CameraModel, table: Table, balls: dict[int, tuple[float, float]],
                 markers: dict[int, tuple[float, float, float]] | None = None, **finish_args) -> np.ndarray:
    """balls: number -> (x, y). markers: id -> (x, y, angle in degrees) on the rail top, 60 mm size."""
    d = _rays(cam)
    o = cam.center
    hx, hy = table.length_mm / 2, table.width_mm / 2

    def window(x, y, z, r):
        """Slice of the supersampled picture that contains a disc of radius r mm at (x, y, z)."""
        px = cam.table_to_pixels(np.array([[x + i * r, y + j * r, z] for i in (-1, 1) for j in (-1, 1)])) * SS
        (u0, v0), (u1, v1) = np.maximum(px.min(0) - 8, 0).astype(int), np.maximum(px.max(0) + 8, 0).astype(int)
        return np.s_[v0:v1, u0:u1]

    def hit(z):
        s = (z - o[2]) / d[..., 2]
        return o[0] + s * d[..., 0], o[1] + s * d[..., 1]

    bx, by = hit(0.0)
    bright = 0.85 + 0.2 * np.exp(-((bx / 1100) ** 2 + (by / 800) ** 2))  # cans light the middle more
    img = np.array([150, 90, 20], np.float32) * bright[..., None].astype(np.float32)
    for x, y in balls.values():  # soft contact shadow, off to one side
        w = window(x, y, 0, 100)
        r2 = ((bx[w] - x - 8) ** 2 + (by[w] - y + 6) ** 2) / BALL_RADIUS_MM**2
        img[w] *= (1 - 0.35 * np.exp(-((r2 / 1.3) ** 2)))[..., None]
    nx, ny = hit(table.nose_height_mm)
    out_nose = np.maximum(np.abs(nx) - hx, np.abs(ny) - hy)
    under = (np.maximum(np.abs(bx) - hx, np.abs(by) - hy) > 0) & (out_nose <= 0)
    img[under] *= 0.5
    img[out_nose > 0] = np.array([140.0, 82.0, 18.0])
    rx, ry = hit(table.rail_height_mm)
    out_rail = np.maximum(np.abs(rx) - hx, np.abs(ry) - hy)
    img[out_rail > 50] = (22, 22, 25)
    for n in range(1, 8):
        for s in (-1, 1):
            for px, py in (((n - 4) * table.length_mm / 8, s * (hy + 93.7)), (s * (hx + 93.7), (n - 4) * table.width_mm / 4)):
                if abs(py) < hy + 100 and (abs(px) > hx or n != 4):
                    w = window(px, py, table.rail_height_mm, 10)
                    img[w][(rx[w] - px) ** 2 + (ry[w] - py) ** 2 < 6**2] = 230
    img[out_rail > 160] = (70, 95, 120)
    for px, py in table.pockets:
        r = 62 if abs(px) > 1 else 58
        cx, cy = px + np.sign(px) * 15, py + np.sign(py) * (15 if abs(px) > 1 else 45)
        w = window(cx, cy, table.nose_height_mm, 70)
        img[w][(nx[w] - cx) ** 2 + (ny[w] - cy) ** 2 < r**2] = 8
    for mid, (mx, my, ang) in (markers or {}).items():
        tex = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), mid, 240)
        tex = cv2.copyMakeBorder(tex, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)  # 15 mm white margin
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        w = window(mx, my, table.rail_height_mm, 70)
        dx, dy = rx[w] - mx, ry[w] - my
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        on = (np.abs(lx) < 45) & (np.abs(ly) < 45)
        img[w][on] = (tex[((45 - ly[on]) * 4).astype(int).clip(0, 359), ((lx[on] + 45) * 4).astype(int).clip(0, 359)]
                      * 0.85 + 15)[:, None]
    light = np.array([0.25, 0.2, 1.0]) / np.linalg.norm([0.25, 0.2, 1.0])
    for num, (x, y) in balls.items():
        c = np.array([x, y, BALL_RADIUS_MM])
        w = window(x, y, BALL_RADIUS_MM, 45)
        dn = d[w].astype(float)
        b = dn @ (c - o)
        disc = b**2 - ((c - o) @ (c - o) - BALL_RADIUS_MM**2)
        on = disc > 0
        n = (o + dn[on] * (b[on] - np.sqrt(disc[on]))[:, None] - c) / BALL_RADIUS_MM

        col = np.tile(np.array(BALL_BGR[num if num <= 8 else num - 8], float), (len(n), 1))
        turn = np.random.default_rng(num).normal(size=3)
        turn /= np.linalg.norm(turn)
        if num > 8:
            col[np.abs(n @ turn) > 0.55] = 235
        if num:
            col[np.abs(n @ np.roll(turn, 1)) > 0.93] = 235
        shade = 0.55 + 0.45 * np.clip(n @ light, 0, 1)
        glare = np.zeros(len(n))
        for lx in (-0.3, 0.0, 0.35):
            half = np.array([lx, 0.15, 1.0]) / np.linalg.norm([lx, 0.15, 1.0])
            glare += np.clip(n @ half, 0, 1) ** 400
        img[w][on] = np.clip(col * shade[:, None] + 255 * glare[:, None], 0, 255)
    return finish(_down(img), **finish_args)


def render_board(K, dist, image_size, board_img: np.ndarray, size_mm: tuple[float, float], rvec, tvec,
                 warp_mm: float = 0.0, **finish_args) -> np.ndarray:
    """A printed chart (white-bordered) at a pose, optionally bowed by ``warp_mm`` in the middle."""
    w, h = image_size
    cam = CameraModel(np.asarray(K, float), np.asarray(dist, float), np.eye(3), np.zeros(3), image_size)
    R = cv2.Rodrigues(np.asarray(rvec, float))[0]
    t = np.asarray(tvec, float).reshape(3)
    edge = np.array([[x, y, 0] for x in (-15, size_mm[0] + 15) for y in (-15, size_mm[1] + 15)], float)
    px = cv2.projectPoints(edge, R, t, cam.K, cam.dist)[0].reshape(-1, 2)
    x0, y0 = np.clip(np.floor(px.min(0)).astype(int) - 10, 0, [w - 20, h - 20]).tolist()
    x1, y1 = np.clip(np.ceil(px.max(0)).astype(int) + 10, [x0 + 20, y0 + 20], [w, h]).tolist()
    d = _rays(cam, (x0, y0, x1, y1))
    normal = R[:, 2]
    s = (normal @ t) / (d @ normal)
    p = (d * s[..., None] - t) @ R
    if warp_mm:
        bow = warp_mm * (1 - ((p[..., 0] / size_mm[0] - 0.5) * 2) ** 2)
        s = (normal @ t + bow) / (d @ normal)
        p = (d * s[..., None] - t) @ R
    margin = 12.0
    ph, pw = board_img.shape[:2]
    mx = (p[..., 0] / size_mm[0] * pw - 0.5).astype(np.float32)
    my = (p[..., 1] / size_mm[1] * ph - 0.5).astype(np.float32)
    paper = (np.abs(p[..., 0] - size_mm[0] / 2) < size_mm[0] / 2 + margin) & \
            (np.abs(p[..., 1] - size_mm[1] / 2) < size_mm[1] / 2 + margin) & (s > 0)
    tex = cv2.remap(board_img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    img = np.where(paper, tex * 0.8 + 20.0, 90.0)
    full = np.full((h, w, 3), 90.0, np.float32)
    full[y0:y1, x0:x1] = _down(img)[..., None]
    return finish(full, **finish_args)
