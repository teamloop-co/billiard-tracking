"""Lens calibration from ChArUco board views (docs/calibration.md, step 1)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .calibration import CalibrationError

GRID = (8, 5)  # coverage cells across and down the image
VIEWS_PER_CELL = 2  # two, so one bad view cannot leave a hole
MIN_CORNERS = 10
MIN_VIEWS = 25
MIN_TILTED = 12
TILTED_DEG = 18.0

# The letter board from tools/print_charts.py.
LETTER = {"kind": "charuco", "squares_x": 7, "squares_y": 9, "square_mm": 25.0, "marker_mm": 18.75,
          "dictionary": "DICT_5X5_100"}


@dataclass
class View:
    ids: np.ndarray  # (N,) corner ids
    px: np.ndarray  # (N, 2) pixels
    name: str = ""


class Board:
    """A printed ChArUco board.

    ``size_mm`` is the measured (width, height) of the printed pattern. Overall
    scale does not affect the lens result at all (a bigger board further away
    looks the same), but a printer that stretches one direction does.
    """

    def __init__(self, spec: dict | None = None, size_mm: tuple[float, float] | None = None):
        spec = spec or LETTER
        if spec.get("kind") != "charuco":
            raise CalibrationError("that chart is not a ChArUco board")
        self.spec = spec
        nx, ny, sq = spec["squares_x"], spec["squares_y"], spec["square_mm"]
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
        self.cv = cv2.aruco.CharucoBoard((nx, ny), sq, spec["marker_mm"], dictionary)
        self.detector = cv2.aruco.CharucoDetector(self.cv)
        self.corners = np.asarray(self.cv.getChessboardCorners(), np.float64).reshape(-1, 3)
        if size_mm:
            sx, sy = size_mm[0] / (nx * sq), size_mm[1] / (ny * sq)
            if not (0.9 < sx < 1.1 and 0.9 < sy < 1.1):
                raise CalibrationError(
                    f"The measured board size {size_mm[0]:.1f} x {size_mm[1]:.1f} mm is far from the printed "
                    f"{nx * sq:g} x {ny * sq:g} mm. Measure the outside of the checkerboard, short side first.")
            self.corners = self.corners * [sx, sy, 1.0]

    @staticmethod
    def load(path: str | Path, size_mm=None) -> "Board":
        return Board(json.loads(Path(path).read_text()), size_mm)

    def detect(self, img: np.ndarray, name: str = "") -> View | None:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        px, ids, _, _ = self.detector.detectBoard(gray)
        if ids is None or len(ids) < 6:
            return None
        ids, px = np.asarray(ids).ravel(), np.asarray(px, np.float64).reshape(-1, 2)
        pts = self.corners[ids][:, :2]
        # All corners on one line cannot constrain a view.
        if np.linalg.svd(pts - pts.mean(0), compute_uv=False)[1] < 10:
            return None
        return View(ids, px, name)


def view_pose(board: Board, view: View, K: np.ndarray, dist: np.ndarray):
    ok, rvec, tvec = cv2.solvePnP(board.corners[view.ids], view.px, K, dist, flags=cv2.SOLVEPNP_IPPE)
    return (rvec, tvec) if ok else None


def rough_K(image_size: tuple[int, int], diagonal_fov_deg: float = 100.0) -> np.ndarray:
    w, h = image_size
    f = math.hypot(w, h) / 2 / math.tan(math.radians(diagonal_fov_deg) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)


def tilt_vector(board: Board, view: View, image_size) -> np.ndarray:
    """Board tilt as (x, y) degrees: how far its normal leans, and which way in the image."""
    pose = view_pose(board, view, rough_K(image_size), np.zeros(5))
    if pose is None:
        return np.zeros(2)
    n = cv2.Rodrigues(pose[0])[0][:, 2]
    n = n if n[2] > 0 else -n
    lean = math.degrees(math.acos(min(1.0, n[2])))
    xy = n[:2] / max(np.linalg.norm(n[:2]), 1e-9)
    return xy * lean


def coverage_grid(views: list[View], image_size) -> np.ndarray:
    """How many views put a board corner in each image cell, shape (rows, cols)."""
    g = np.zeros((GRID[1], GRID[0]), int)
    for v in views:
        c = np.clip((v.px[:, 0] / image_size[0] * GRID[0]).astype(int), 0, GRID[0] - 1)
        r = np.clip((v.px[:, 1] / image_size[1] * GRID[1]).astype(int), 0, GRID[1] - 1)
        hit = np.zeros_like(g)
        hit[r, c] = 1
        g += hit
    return g


@dataclass
class Collector:
    """Decides which views are worth keeping and what is still missing."""

    board: Board
    image_size: tuple[int, int]
    views: list[View] = field(default_factory=list)
    tilts: list[np.ndarray] = field(default_factory=list)

    def is_new(self, view: View, tilt: np.ndarray, ease: float = 1.0) -> bool:
        """Different enough from every kept view: moved 6 % of the frame width, or leaned 12 degrees."""
        c = view.px.mean(0) / self.image_size[0]
        return all(np.linalg.norm(c - v.px.mean(0) / self.image_size[0]) > 0.06 * ease
                   or np.linalg.norm(tilt - t) > 12 * ease for v, t in zip(self.views, self.tilts))

    def offer(self, view: View) -> bool:
        if len(view.ids) < MIN_CORNERS:
            return False
        tilt = tilt_vector(self.board, view, self.image_size)
        thin = coverage_grid(self.views, self.image_size) < VIEWS_PER_CELL
        fills = (thin & (coverage_grid([view], self.image_size) > 0)).any()
        wanted_tilt = np.linalg.norm(tilt) > TILTED_DEG and self.tilted < MIN_TILTED
        # Always keep something different; past the target count, only what is still missing.
        # A picture that fills a red area only has to be a little different.
        if not self.is_new(view, tilt, 0.4 if fills else 1.0):
            return False
        if len(self.views) >= MIN_VIEWS and not fills and not wanted_tilt:
            return False
        self.views.append(view)
        self.tilts.append(tilt)
        return True

    @property
    def tilted(self) -> int:
        return sum(np.linalg.norm(t) > TILTED_DEG for t in self.tilts)

    @property
    def empty_cells(self) -> list[tuple[int, int]]:
        g = coverage_grid(self.views, self.image_size)
        return [(int(r), int(c)) for r, c in np.argwhere(g < VIEWS_PER_CELL)]

    @property
    def done(self) -> bool:
        """Enough to solve. Up to two thin areas are fine, but not in the corners, where distortion is largest."""
        thin = self.empty_cells
        corner = any(r in (0, GRID[1] - 1) and c in (0, GRID[0] - 1) for r, c in thin)
        return len(self.views) >= MIN_VIEWS and self.tilted >= MIN_TILTED and len(thin) <= 2 and not corner

    def hint(self) -> str:
        if self.done:
            return "Done"
        if self.views and self.tilted < min(MIN_TILTED, len(self.views) * 0.4):
            return "Tilt the board about 30 degrees, a different way each time"
        if self.empty_cells:
            return "Move the board into the red areas"
        if self.tilted < MIN_TILTED:
            return "Tilt the board about 30 degrees, a different way each time"
        return "Keep moving the board around"


@dataclass
class LensResult:
    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]
    rms: float
    view_rms: list[float]
    used: list[View]
    dropped: list[tuple[str, float]]
    tilted: int
    f_std_px: float
    bow_mm: float  # how far the printed board bends away from flat

    @property
    def empty_cells(self) -> int:
        return int((coverage_grid(self.used, self.image_size) == 0).sum())

    @property
    def empty_corners(self) -> int:
        g = coverage_grid(self.used, self.image_size)
        return int((g[[0, 0, -1, -1], [0, -1, 0, -1]] == 0).sum())

    def problems(self) -> list[str]:
        out = []
        if self.rms >= 0.5:
            out.append(f"RMS error {self.rms:.2f} px is over 0.5 px. Usual causes: the board is not flat, "
                       "motion blur, or the lens is out of focus.")
        if self.empty_corners:
            out.append(f"{self.empty_corners} of the 4 image corners never saw the board. "
                       "Lens distortion there is a guess.")
        elif self.empty_cells > 2:
            out.append(f"{self.empty_cells} of {GRID[0] * GRID[1]} image areas never saw the board.")
        if self.tilted < MIN_TILTED // 2:
            out.append(f"Only {self.tilted} tilted views. Without tilt, focal length is poorly measured.")
        if self.bow_mm > 2:
            out.append(f"The board is bent by about {self.bow_mm:.1f} mm. Fix the page to something flat and redo this.")
        if self.f_std_px / self.K[0, 0] > 0.002:
            out.append(f"Focal length is uncertain by {self.f_std_px:.1f} px. Add more tilted views.")
        return out

    @property
    def diagonal_fov_deg(self) -> float:
        w, h = self.image_size
        px = np.array([[[0, 0]], [[w - 1, h - 1]]], float)
        n = cv2.undistortPoints(px, self.K, self.dist).reshape(-1, 2)
        rays = np.column_stack([n, np.ones(2)])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        return math.degrees(math.acos(float(rays[0] @ rays[1])))

    def to_dict(self) -> dict:
        return {
            "K": self.K.tolist(), "dist": self.dist.tolist(), "image_size": list(self.image_size),
            "rms_px": round(self.rms, 4), "focal_std_px": round(self.f_std_px, 3),
            "board_bow_mm": round(self.bow_mm, 2), "diagonal_fov_deg": round(self.diagonal_fov_deg, 2),
            "views_used": len(self.used), "views_tilted": self.tilted,
            "views_dropped": [{"name": n, "rms_px": round(e, 3)} for n, e in self.dropped],
            "coverage": coverage_grid(self.used, self.image_size).tolist(),
            "problems": self.problems(),
        }


def _bow_shapes(board: Board) -> np.ndarray:
    """Smooth ways a sheet can bend, one column each, for every board corner. Flat and tilt are excluded."""
    c = board.corners[:, :2]
    x, y = ((c - c.mean(0)) / (np.ptp(c, axis=0) / 2)).T
    shapes = np.column_stack([x * x, x * y, y * y])
    plane = np.column_stack([np.ones(len(x)), x, y])
    return shapes - plane @ np.linalg.lstsq(plane, shapes, rcond=None)[0]


def _solve_with_bow(board: Board, views: list[View], K, dist, rvecs, tvecs, bow, sigma_bow_mm: float = 2.0):
    """Refine lens, board poses and the shape of the board together (Gauss-Newton with damping).

    A page that bends by just 1 mm shifts the focal length by 2 % while the
    reprojection error still looks excellent, so the bend has to be solved for
    rather than assumed to be zero.
    """
    shapes = _bow_shapes(board)
    n = len(views)
    lens = np.concatenate([[K[0, 0], K[1, 1], K[0, 2], K[1, 2]], np.ravel(dist)[:5]])
    poses = np.array([np.concatenate([np.ravel(r), np.ravel(t)]) for r, t in zip(rvecs, tvecs)])

    def evaluate(lens, bow, poses, jac=False):
        K = np.array([[lens[0], 0, lens[2]], [0, lens[1], lens[3]], [0, 0, 1]])
        res, H, g = [], np.zeros((12 + 6 * n,) * 2), np.zeros(12 + 6 * n)
        z = shapes @ bow
        for i, v in enumerate(views):
            obj = board.corners[v.ids] + np.column_stack([np.zeros((len(v.ids), 2)), z[v.ids]])
            px, J = cv2.projectPoints(obj, poses[i, :3], poses[i, 3:], K, lens[4:])
            r = (px.reshape(-1, 2) - v.px).ravel()
            res.append(r)
            if jac:
                # Raising a corner by dz is the same as moving the board by dz along its normal.
                normal = cv2.Rodrigues(poses[i, :3])[0][:, 2]
                Jz = (J[:, 3:6] @ normal)[:, None] * np.repeat(shapes[v.ids], 2, axis=0)
                A = np.column_stack([J[:, 6:15], Jz, J[:, :6]])
                idx = np.r_[0:12, 12 + 6 * i:18 + 6 * i]
                H[np.ix_(idx, idx)] += A.T @ A
                g[idx] += A.T @ r
        prior = 0.15 / sigma_bow_mm  # corner noise is about 0.15 px
        if jac:
            H[range(9, 12), range(9, 12)] += prior**2
            g[9:12] += prior**2 * bow
        cost = sum(float(r @ r) for r in res) + prior**2 * float(bow @ bow)
        return cost, res, H, g

    lam = 1e-4
    cost, res, H, g = evaluate(lens, bow, poses, True)
    for _ in range(60):
        step = -np.linalg.solve(H + lam * np.diag(np.diag(H)), g)
        new = lens + step[:9], bow + step[9:12], poses + step[12:].reshape(n, 6)
        c2 = evaluate(*new)[0]
        if c2 < cost:
            done = cost - c2 < 1e-9 * cost
            lens, bow, poses = new
            cost, res, H, g = evaluate(lens, bow, poses, True)
            lam = max(lam / 10, 1e-10)
            if done:
                break
        else:
            lam *= 10
            if lam > 1e8:
                break
    count = sum(len(r) for r in res)
    std = np.sqrt(np.diag(np.linalg.inv(H)) * cost / max(count - len(g), 1))
    K = np.array([[lens[0], 0, lens[2]], [0, lens[1], lens[3]], [0, 0, 1]])
    err = np.array([np.sqrt(2 * np.mean(r**2)) for r in res])
    rms = float(np.sqrt(2 * sum(r @ r for r in res) / count))
    corner_err = [np.linalg.norm(r.reshape(-1, 2), axis=1) for r in res]
    return K, lens[4:], poses, corner_err, err, rms, float(std[0]), float(np.ptp(shapes @ bow))


def solve_lens(board: Board, views: list[View], image_size: tuple[int, int]) -> LensResult:
    """Calibrate, drop bad views (over 1 px, or far worse than the rest), and solve again."""
    views = [v for v in views if len(v.ids) >= MIN_CORNERS]
    dropped: list[tuple[str, float]] = []
    trimmed = False
    while True:
        if len(views) < 8:
            raise CalibrationError(
                f"Only {len(views)} usable views of the board; at least 8 are needed and {MIN_VIEWS} are better. "
                "Check that the board is 24-30 inches from the camera, flat and in focus.")
        obj = [board.corners[v.ids].astype(np.float32).reshape(-1, 1, 3) for v in views]
        img = [v.px.astype(np.float32).reshape(-1, 1, 2) for v in views]
        _, K, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj, img, image_size, rough_K(image_size), np.zeros(5), flags=cv2.CALIB_USE_INTRINSIC_GUESS)
        K, dist, poses, corner_err, err, rms, f_std, bow_mm = _solve_with_bow(
            board, views, K, dist, rvecs, tvecs, np.zeros(3))
        limit = min(1.0, max(4 * float(np.median(err)), 0.4))
        bad = err > limit
        # Never throw away more than a fifth at once: then the problem is not a few bad views.
        if not bad.any() or bad.sum() > max(1, len(views) // 5):
            if trimmed:
                break
            # The detector now and then places one corner half a pixel or more out. Leave those corners out, once.
            trimmed = True
            cut = max(0.3, 4 * float(np.median(np.concatenate(corner_err))))
            keep = [e <= cut for e in corner_err]
            views = [View(v.ids[k], v.px[k], v.name) if MIN_CORNERS <= k.sum() < len(k) else v
                     for v, k in zip(views, keep)]
            continue
        dropped += [(v.name, float(e)) for v, e, b in zip(views, err, bad) if b]
        views = [v for v, b in zip(views, bad) if not b]
    lean = [math.degrees(math.acos(min(1.0, abs(cv2.Rodrigues(p[:3])[0][2, 2])))) for p in poses]
    return LensResult(K, dist, image_size, rms, err.tolist(), views, dropped,
                      sum(a > TILTED_DEG for a in lean), f_std, bow_mm)
