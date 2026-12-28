"""Find balls on the cloth and measure where their centres project.

Seen off-axis, a ball's outline is an ellipse (about 25 % longer than wide at
the end rails) and the ellipse's centre is not where the ball's centre
projects (about 0.45 mm out at the end rails from 60 in). So the outline is not
fitted as a circle in the image. Instead every edge pixel becomes a viewing
ray, and the rays grazing a sphere form a circular cone whose axis points
exactly at the ball centre. Fitting that cone handles perspective and lens
distortion together, and is a linear least-squares problem.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import CalibrationError
from .geometry import BALL_RADIUS_MM, CameraModel


@dataclass
class BallFit:
    px: np.ndarray  # pixel where the ball centre projects
    rms_px: float  # edge fit residual
    arc: float  # fraction of the outline that agreed with the fit
    size_ratio: float  # measured / expected apparent size


def cloth_colour(img: np.ndarray) -> np.ndarray:
    """Lab colour of the cloth: the most common strongly coloured colour in the middle of the frame."""
    h, w = img.shape[:2]
    mid = cv2.cvtColor(img[h // 5:-h // 5, w // 5:-w // 5][::4, ::4], cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(int)
    ab = mid[:, 1:]
    chroma = np.hypot(ab[:, 0] - 128, ab[:, 1] - 128)
    keep = chroma > 10
    if keep.mean() < 0.2:
        raise CalibrationError("cannot see the cloth: the middle of the picture has no clear cloth colour")
    hist = np.bincount((ab[keep, 0] // 4) * 64 + ab[keep, 1] // 4, minlength=4096)
    a, b = divmod(int(hist.argmax()), 64)
    near = keep & (np.hypot(ab[:, 0] - (a * 4 + 2), ab[:, 1] - (b * 4 + 2)) < 10)
    return np.median(mid[near], axis=0).astype(np.float32)


def cloth_distance(img: np.ndarray, colour: np.ndarray) -> np.ndarray:
    """Per-pixel difference from the cloth. Brightness counts less than hue, which plays down shadows."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32) - colour
    return np.sqrt((0.35 * lab[..., 0]) ** 2 + lab[..., 1] ** 2 + lab[..., 2] ** 2)


def cloth_hull(dist: np.ndarray) -> np.ndarray:
    """Convex hull (N, 2) of the biggest cloth-coloured area: bed plus cushions."""
    mask = (dist < 18).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # The dark line under the cushion noses can cut the cushions off from the bed. Bridge it.
    gap = dist.shape[1] // 60 | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        raise CalibrationError("cannot see the cloth")
    k = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    if stats[k, cv2.CC_STAT_AREA] < 0.15 * dist.size:
        raise CalibrationError("the cloth-coloured area is too small to be the table")
    pts = cv2.findContours((labels == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    return cv2.convexHull(np.vstack(pts)).reshape(-1, 2).astype(np.float64)


def _outline(K, dist, centre_cam: np.ndarray, grow: float, n: int) -> np.ndarray:
    """Pixels where a sphere's outline appears, with its angular radius scaled by ``grow``."""
    d = np.linalg.norm(centre_cam)
    axis = centre_cam / d
    alpha = math.asin(BALL_RADIUS_MM / d) * grow
    u = np.cross(axis, [0.0, 1.0, 0.0] if abs(axis[1]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)[:, None]
    rays = math.cos(alpha) * axis + math.sin(alpha) * (np.cos(phi) * u + np.sin(phi) * v)
    return cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)


def outline_pixels(cam: CameraModel, xy, n: int = 72) -> np.ndarray:
    centre = cam.R @ np.array([xy[0], xy[1], BALL_RADIUS_MM]) + cam.t
    return _outline(cam.K, cam.dist, centre, 1.0, n)


def _edge_points(dist_img, cam: CameraModel, xy, search_px: float, n: int = 96) -> np.ndarray:
    """Sub-pixel outline points: the steepest drop back to cloth colour along each outward normal."""
    centre = cam.R @ np.array([xy[0], xy[1], BALL_RADIUS_MM]) + cam.t
    p = _outline(cam.K, cam.dist, centre, 1.0, n)
    q = _outline(cam.K, cam.dist, centre, 1.1, n)
    normal = (q - p) / np.linalg.norm(q - p, axis=1, keepdims=True)
    step = 0.25
    s = np.arange(-search_px, search_px + step / 2, step)
    grid = p[:, None, :] + normal[:, None, :] * s[None, :, None]
    prof = cv2.remap(dist_img, grid[..., 0].astype(np.float32), grid[..., 1].astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    prof = cv2.GaussianBlur(prof, (0, 0), sigmaX=2.0, sigmaY=0.01)
    drop = -np.gradient(prof, axis=1)
    k = drop[:, 1:-1].argmax(1) + 1
    i = np.arange(n)
    a, b, c = drop[i, k - 1], drop[i, k], drop[i, k + 1]
    denom = a - 2 * b + c
    sub = np.where(np.abs(denom) > 1e-9, 0.5 * (a - c) / np.where(np.abs(denom) > 1e-9, denom, 1), 0)
    good = (b > 0.5) & (k > 1) & (k < len(s) - 2)
    return (p + normal * (s[k] + np.clip(sub, -1, 1) * step)[:, None])[good]


def fit_ball(dist_img: np.ndarray, cam: CameraModel, xy, size_tolerance: float = 0.12) -> BallFit | None:
    """Refine a rough ball position (table mm). None if there is no ball-shaped outline there."""
    rng = np.random.default_rng(0)
    xy = np.asarray(xy, float)
    n, fit = 96, None
    f = cam.K[0, 0]
    for attempt in range(3):
        d = np.linalg.norm(cam.R @ np.array([*xy, BALL_RADIUS_MM]) + cam.t)
        alpha0 = math.asin(BALL_RADIUS_MM / d)
        edge = _edge_points(dist_img, cam, xy, search_px=max(4.0, f * alpha0 * (0.45 if attempt == 0 else 0.25)), n=n)
        if len(edge) < 0.35 * n:
            return None
        norm = cv2.undistortPoints(edge.reshape(-1, 1, 2), cam.K, cam.dist).reshape(-1, 2)
        rays = np.column_stack([norm, np.ones(len(norm))])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)

        def solve(idx):
            """Rays on a cone satisfy ray . m = 1 with m = axis / cos(half angle)."""
            m, *_ = np.linalg.lstsq(rays[idx], np.ones(len(rays[idx])), rcond=None)
            size = np.linalg.norm(m)
            if size <= 1.0:
                return None
            axis, alpha = m / size, math.acos(1 / size)
            return axis, alpha, (np.arccos(np.clip(rays @ axis, -1, 1)) - alpha) * f

        best, best_in = None, None
        for _ in range(150):
            r = solve(rng.choice(len(rays), 3, replace=False))
            if r is None or abs(r[1] / alpha0 - 1) > size_tolerance:
                continue
            inl = np.abs(r[2]) < 0.8
            if best_in is None or inl.sum() > best_in.sum():
                best, best_in = r, inl
        if best is None:
            return None
        for _ in range(4):
            r = solve(best_in)
            if r is None:
                return None
            best, best_in = r, np.abs(r[2]) < 0.8
            if best_in.sum() < 0.35 * n:
                return None
        axis, alpha, res = best
        if abs(alpha / alpha0 - 1) > size_tolerance:
            return None
        px = cv2.projectPoints(axis.reshape(1, 3), np.zeros(3), np.zeros(3), cam.K, cam.dist)[0].reshape(2)
        fit = BallFit(px, float(np.sqrt(np.mean(res[best_in] ** 2))), float(best_in.sum() / n), alpha / alpha0)
        new_xy = cam.pixels_to_table(px)[0]
        if np.linalg.norm(new_xy - xy) < 0.5:
            break
        xy = new_xy
    return fit


def find_balls(img: np.ndarray, cam: CameraModel) -> list[BallFit]:
    """Every ball outline on the cloth, touching balls included. ``cam`` may be a rough first guess."""
    dist = cloth_distance(img, cloth_colour(img))
    hull = cloth_hull(dist)
    inside = np.zeros(dist.shape, np.uint8)
    cv2.fillConvexPoly(inside, np.round(hull).astype(np.int32), 255)
    fg = ((cv2.GaussianBlur(dist, (0, 0), 1.0) > 18) & (inside > 0)).astype(np.uint8)
    # Fill numbers and glare inside balls, but not the gaps in a rack.
    contours, tree = cv2.findContours(fg, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    r_px = cam.K[0, 0] * BALL_RADIUS_MM / (cam.center[2] - BALL_RADIUS_MM)
    for c, node in zip(contours, tree[0] if tree is not None else []):
        if node[3] >= 0 and cv2.contourArea(c) < 0.6 * math.pi * r_px**2:
            cv2.drawContours(fg, [c], -1, 1, -1)
    depth = cv2.GaussianBlur(cv2.distanceTransform(fg, cv2.DIST_L2, 5), (0, 0), 1.0)
    window = 2 * int(r_px * 0.5) + 1
    peaks = np.argwhere((depth >= cv2.dilate(depth, np.ones((window, window), np.uint8)) - 1e-6)
                        & (depth > 0.6 * r_px))
    peaks = sorted(peaks, key=lambda p: -depth[p[0], p[1]])
    found: list[tuple[np.ndarray, BallFit]] = []
    for v, u in peaks:
        xy = cam.pixels_to_table(np.array([[u, v]], float))[0]
        fit = fit_ball(dist, cam, xy)
        if fit is None:
            continue
        at = cam.pixels_to_table(fit.px)[0]
        clash = [i for i, (o, _) in enumerate(found) if np.linalg.norm(o - at) < 1.6 * BALL_RADIUS_MM]
        if clash:
            if all(fit.arc > found[i][1].arc for i in clash):
                found = [x for i, x in enumerate(found) if i not in clash] + [(at, fit)]
        else:
            found.append((at, fit))
    return [f for _, f in found]
