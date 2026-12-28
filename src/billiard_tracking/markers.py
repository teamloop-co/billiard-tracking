"""Rail markers: notice a bumped camera and work out its new pose."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import CameraModel
from .pose import refine_pose

DRIFT_PX = 1.0
MIN_MARKERS = 3


def detect_markers(img: np.ndarray) -> dict[int, np.ndarray]:
    """Marker id -> (4, 2) corner pixels."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 3
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return {}
    ids = np.asarray(ids).ravel().tolist()
    return {i: np.asarray(c, float).reshape(4, 2) for i, c in zip(ids, corners) if ids.count(i) == 1}


def locate(cam: CameraModel, seen: dict[int, np.ndarray], rail_height_mm: float) -> dict[int, np.ndarray]:
    """Marker corners in table mm, (4, 2) each, on the plane of the rail top."""
    return {i: cam.pixels_to_table(px, rail_height_mm) for i, px in seen.items()}


@dataclass
class Drift:
    seen: list[int]
    missing: list[int]
    moved_markers: list[int]  # markers that no longer sit where they were on the rail
    shift_px: float | None  # typical marker movement in the image; None if too few markers
    cam: CameraModel | None  # re-solved pose
    after_px: float | None  # marker error with the re-solved pose

    @property
    def bumped(self) -> bool:
        return self.shift_px is not None and self.shift_px > DRIFT_PX


def _errors(cam, ref, seen, ids, z) -> np.ndarray:
    """Per-marker pixel error, using each marker's four corners together."""
    out = []
    for i in ids:
        want = cam.table_to_pixels(np.column_stack([ref[i], np.full(4, z)]))
        out.append(np.sqrt(np.mean(np.sum((want - seen[i]) ** 2, axis=1))))
    return np.array(out)


def check_drift(cam: CameraModel, ref: dict[int, np.ndarray], rail_height_mm: float,
                seen: dict[int, np.ndarray]) -> Drift:
    """Compare markers now with where they were registered.

    If the camera moved, all markers shift together and one new pose explains
    them. A marker that this new pose cannot explain was itself moved.
    """
    ids = sorted(set(ref) & set(seen))
    missing = sorted(set(ref) - set(seen))
    if len(ids) < MIN_MARKERS:
        return Drift(ids, missing, [], None, None, None)

    def solve(use):
        pts = np.vstack([np.column_stack([ref[i], np.full(4, rail_height_mm)]) for i in use])
        return refine_pose(cam, pts, np.vstack([seen[i] for i in use]))

    # Pose from every set that leaves out up to one marker at a time, dropping the worst while it helps.
    use, moved = list(ids), []
    new = solve(use)
    while True:
        err = _errors(new, ref, seen, use, rail_height_mm)
        if err.max() < 1.0 or len(use) <= MIN_MARKERS:
            break
        trials = []
        for k in range(len(use)):
            rest = use[:k] + use[k + 1:]
            c = solve(rest)
            trials.append((_errors(c, ref, seen, rest, rail_height_mm).max(), k, c))
        _, k, new = min(trials, key=lambda x: x[0])
        moved.append(use.pop(k))
    after = float(np.median(_errors(new, ref, seen, use, rail_height_mm)))
    shift = float(np.median(_errors(cam, ref, seen, use, rail_height_mm)))
    return Drift(ids, missing, sorted(moved), shift, new, after)
