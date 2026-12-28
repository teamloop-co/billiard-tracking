"""Where the camera sits over the table, from balls frozen to the cushions.

A frozen ball's distance *from* its cushion is exact. Its position *along* the
cushion is only as good as the eye that lined it up with the diamond. The
solver knows this: each ball may slide along its cushion at a small cost, so
sighting errors do not bend the pose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .balls import cloth_colour, cloth_distance, cloth_hull, find_balls
from .calibration import CalibrationError, Intrinsics, Table, camera_from_pose
from .geometry import BALL_RADIUS_MM, CameraModel

SIGMA_PX = 0.3  # ball centre measurement
SIGMA_ALONG_MM = 5.0  # sighting a ball against its diamond
MIN_BALLS = 8
MAX_ACROSS_MM = 2.0
MAX_RMS_PX = 1.0
RAILS = ("left long rail", "right long rail", "head rail", "foot rail")


@dataclass(frozen=True)
class Spot:
    """Where a ball frozen at a diamond should be."""

    rail: str
    diamond: int
    x: float
    y: float

    @property
    def name(self) -> str:
        return f"{self.rail}, diamond {self.diamond}"

    @property
    def across(self) -> int:
        """Index of the coordinate measured from the cushion: y on long rails, x on short ones."""
        return 1 if "long" in self.rail else 0


def frozen_spots(table: Table) -> list[Spot]:
    """The 18 diamonds between pockets. Left and right are as seen from the head, looking at the foot."""
    x = table.length_mm / 2 - table.frozen_offset_mm
    y = table.width_mm / 2 - table.frozen_offset_mm
    out = [Spot(rail, n, (n - 4) * table.length_mm / 8, s * y)
           for rail, s in (("left long rail", 1), ("right long rail", -1)) for n in (1, 2, 3, 5, 6, 7)]
    out += [Spot(rail, n, s * x, (2 - n) * table.width_mm / 4)
            for rail, s in (("head rail", -1), ("foot rail", 1)) for n in (1, 2, 3)]
    return out


def rough_pose(img: np.ndarray, intr: Intrinsics, table: Table, foot: str = "right") -> CameraModel:
    """First guess from the outline of the cloth. Good to a few centimetres; makes no centring assumption.

    ``foot`` says which side of the picture the foot rail is on. The table
    looks the same turned end for end, so a person has to say.
    """
    try:
        hull = cloth_hull(cloth_distance(img, cloth_colour(img)))
    except CalibrationError as e:
        raise CalibrationError(f"{e}. Check the lights and that the table fills the picture, "
                               "or click the four corners yourself.") from e
    norm = cv2.undistortPoints(hull.reshape(-1, 1, 2), intr.K, intr.dist).reshape(-1, 2)
    (cx, cy), (a, b), angle = cv2.minAreaRect((norm * 1000).astype(np.float32))
    if a < b:
        a, b, angle = b, a, angle + 90
    cushion = 50.0  # cloth-covered cushion top, seen outside the nose
    aspect, want = a / b, (table.length_mm + 2 * cushion) / (table.width_mm + 2 * cushion)
    if abs(aspect / want - 1) > 0.15:
        raise CalibrationError(
            f"The cloth outline is {aspect:.2f} times as long as wide, but the table should be about {want:.2f}. "
            "Part of the table may be hidden or out of frame. Clear it, or click the four corners yourself.")
    depth = (table.length_mm + 2 * cushion) / (a / 1000)
    ang = math.radians((angle + 90) % 180 - 90)
    if foot == "left":
        ang += math.pi
    c, s = math.cos(ang), math.sin(ang)
    R = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1.0]])
    # The middle of the cloth, at cushion height, lies on the ray through the rectangle's centre.
    t = np.array([cx / 1000 * depth, cy / 1000 * depth, depth]) - R @ np.array([0, 0, table.nose_height_mm])
    return camera_from_pose(intr, R, t)


def pose_from_corners(corners_px, intr: Intrinsics, table: Table) -> CameraModel:
    """First guess from the four corner pockets, clicked in the order HL, FL, FR, HR."""
    x, y = table.length_mm / 2, table.width_mm / 2
    obj = np.array([[-x, y, 0], [x, y, 0], [x, -y, 0], [-x, -y, 0]])
    px = np.asarray(corners_px, float).reshape(4, 1, 2)
    ok, rvec, tvec = cv2.solvePnP(obj, px, intr.K, intr.dist, flags=cv2.SOLVEPNP_IPPE)
    cam = camera_from_pose(intr, cv2.Rodrigues(rvec)[0], tvec) if ok else None
    if cam is None or cam.center[2] < 300:
        raise CalibrationError("Those four corners do not make a table seen from above. Click them in this order: "
                               "head-left, foot-left, foot-right, head-right (left as seen from the head).")
    return cam


def match(cam: CameraModel, centres_px: np.ndarray, spots: list[Spot], gate_mm: float) -> list[tuple[int, int]]:
    """Pair ball centres with spots, nearest first, each used once. Returns (ball index, spot index)."""
    if not len(centres_px):
        return []
    at = cam.pixels_to_table(centres_px)
    want = np.array([[s.x, s.y] for s in spots])
    d = np.linalg.norm(at[:, None] - want[None], axis=2)
    pairs, used_b, used_s = [], set(), set()
    for flat in np.argsort(d, axis=None):
        b, s = np.unravel_index(flat, d.shape)
        if d[b, s] > gate_mm:
            break
        if b not in used_b and s not in used_s:
            pairs.append((int(b), int(s)))
            used_b.add(b)
            used_s.add(s)
    return pairs


def _levenberg(residuals, p: np.ndarray, iters: int = 60) -> np.ndarray:
    """Small dense least squares with numerical derivatives. ``p`` should be scaled to about 1 per unit step."""
    lam, r = 1e-3, residuals(p)
    for _ in range(iters):
        J = np.empty((len(r), len(p)))
        for j in range(len(p)):
            step = np.zeros(len(p))
            step[j] = 1e-3
            J[:, j] = (residuals(p + step) - residuals(p - step)) / 2e-3
        H, g = J.T @ J, J.T @ r
        while True:
            delta = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), g)
            r_new = residuals(p + delta)
            if r_new @ r_new <= r @ r:
                break
            lam *= 10
            if lam > 1e10:
                return p
        converged = (r @ r) - (r_new @ r_new) < 1e-10 * (1 + r @ r)
        p, r, lam = p + delta, r_new, max(lam / 10, 1e-9)
        if converged:
            break
    return p


def _apply(cam: CameraModel, p: np.ndarray) -> CameraModel:
    """Move a pose by p = (rotation in milliradians, translation in mm)."""
    dR = cv2.Rodrigues(np.asarray(p[:3], float) * 1e-3)[0]
    return CameraModel(cam.K, cam.dist, dR @ cam.R, cam.t + p[3:6], cam.image_size)


def refine_pose(cam: CameraModel, pts: np.ndarray, px: np.ndarray, slide_axis=None) -> CameraModel:
    """Least-squares pose from table points (N, 3) and pixels (N, 2).

    ``slide_axis`` (N,) names the coordinate (0 = x, 1 = y) along which each
    point's position is only roughly known.
    """
    n = len(pts)

    def residuals(p):
        q = pts
        if slide_axis is not None:
            q = pts.copy()
            q[np.arange(n), slide_axis] += p[6:]
        e = ((_apply(cam, p).table_to_pixels(q) - px) / SIGMA_PX).ravel()
        return e if slide_axis is None else np.concatenate([e, p[6:] / SIGMA_ALONG_MM])

    p = _levenberg(residuals, np.zeros(6 + (0 if slide_axis is None else n)))
    return _apply(cam, p)


@dataclass
class PoseResult:
    cam: CameraModel
    spots: list[Spot]  # one per ball used
    px: np.ndarray
    rejected: list[tuple[Spot, float]]  # ball and how far off its cushion line it read, mm

    @property
    def errors_mm(self) -> np.ndarray:
        """(N, 2) measured minus expected: across the cushion (+ = too far towards the rail), along it."""
        at = self.cam.pixels_to_table(self.px)
        out = np.empty((len(at), 2))
        for i, s in enumerate(self.spots):
            d = at[i] - [s.x, s.y]
            out[i] = d[s.across] * np.sign([s.x, s.y][s.across]), d[1 - s.across]
        return out

    @property
    def rms_px(self) -> float:
        """Reprojection error with each ball allowed to sit where it was actually placed along the rail."""
        err = self.errors_mm
        scale = self.cam.K[0, 0] / (self.cam.center[2] - BALL_RADIUS_MM)
        return float(np.sqrt(np.mean((err[:, 0] * scale) ** 2)))

    def rail_bias_mm(self) -> dict[str, float]:
        err = self.errors_mm[:, 0]
        return {r: round(float(np.mean([e for e, s in zip(err, self.spots) if s.rail == r])), 2)
                for r in RAILS if any(s.rail == r for s in self.spots)}

    def problems(self) -> list[str]:
        out = []
        err = self.errors_mm
        for s, e in zip(self.spots, err):
            if abs(e[0]) > MAX_ACROSS_MM:
                out.append(f"The ball at {s.name} reads {abs(e[0]):.1f} mm "
                           f"{'into' if e[0] > 0 else 'off'} the cushion. Check that it is frozen.")
        for s, e in self.rejected:
            out.append(f"Ignored the ball at {s.name}: it reads {abs(e):.1f} mm {'into' if e > 0 else 'off'} "
                       "the cushion, so it was probably not frozen.")
        if self.rms_px >= MAX_RMS_PX:
            out.append(f"Reprojection error {self.rms_px:.2f} px is over {MAX_RMS_PX:g} px.")
        b = self.rail_bias_mm()
        if len(b) == 4:
            long_, short = (b[RAILS[0]] + b[RAILS[1]]) / 2, (b[RAILS[2]] + b[RAILS[3]]) / 2
            if long_ * short < 0 and abs(long_ - short) > 1.0:
                out.append("The long and short rails disagree about the table size "
                           f"(long {long_:+.1f} mm, short {short:+.1f} mm). Re-measure the length and width.")
        return out


def _enough(spots: list[Spot]) -> str | None:
    if len(spots) < MIN_BALLS:
        return f"found {len(spots)} balls at diamonds, need at least {MIN_BALLS}"
    missing = [r for r in RAILS if not any(s.rail == r for s in spots)]
    return f"no ball found on the {' or the '.join(missing)}" if missing else None


def solve_pose(guess: CameraModel, rounds: list[np.ndarray], table: Table) -> PoseResult:
    """Pose from one or more pictures of frozen balls (each an (N, 2) array of centre pixels)."""
    spots = frozen_spots(table)
    cam = guess
    # Neighbouring spots are 317 mm apart, so a first guess off by up to ~14 cm still pairs up.
    for gate in (140.0, 60.0, 40.0):
        got, px = [], []
        for centres in rounds:
            for b, s in match(cam, np.asarray(centres, float).reshape(-1, 2), spots, gate):
                got.append(spots[s])
                px.append(centres[b])
        why = _enough(got)
        if why:
            raise CalibrationError(f"Not enough to solve the pose: {why}.")
        cam = refine_pose(cam, *_stack(got, px))
    rejected: list[tuple[Spot, float]] = []
    while True:
        res = PoseResult(cam, got, np.array(px), rejected)
        # Leave-one-out: a bad ball drags the pose towards itself, so judge it by a pose it had no say in.
        across = []
        for i in range(len(got)):
            rest = [j for j in range(len(got)) if j != i]
            if _enough([got[j] for j in rest]):
                across.append(0.0)
                continue
            c = refine_pose(cam, *_stack([got[j] for j in rest], [px[j] for j in rest]))
            across.append(PoseResult(c, [got[i]], np.array([px[i]]), []).errors_mm[0, 0])
        worst = int(np.argmax(np.abs(across)))
        spread = float(np.median(np.abs(across)))
        if abs(across[worst]) < max(3.0, 4 * spread) or len(rejected) >= 3:
            return res
        rejected.append((got[worst], float(across[worst])))
        del got[worst], px[worst]
        cam = refine_pose(cam, *_stack(got, px))


def _stack(spots: list[Spot], px):
    pts = np.array([[s.x, s.y, BALL_RADIUS_MM] for s in spots])
    return pts, np.array(px, float), np.array([1 - s.across for s in spots])


def ball_centres(img: np.ndarray, cam: CameraModel) -> np.ndarray:
    return np.array([f.px for f in find_balls(img, cam)]).reshape(-1, 2)


def solve_from_images(images: list[np.ndarray], intr: Intrinsics, table: Table, foot: str = "right",
                      corners_px=None) -> PoseResult:
    guess = pose_from_corners(corners_px, intr, table) if corners_px is not None \
        else rough_pose(images[0], intr, table, foot)
    rounds = [ball_centres(img, guess) for img in images]
    first = solve_pose(guess, rounds, table)
    # Measure the balls again now that their apparent size is known well.
    return solve_pose(first.cam, [ball_centres(img, first.cam) for img in images], table)
