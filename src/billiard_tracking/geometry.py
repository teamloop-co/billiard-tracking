"""Table frame, camera model and parallax-correct pixel <-> table mapping.

Conventions (see docs/architecture.md):

* Table frame: origin at the centre of the playing surface (between cushion
  noses), +x along the long axis towards the foot rail, +y across the table
  (to the left when standing at the head looking at the foot), +z up from the
  cloth. Units are millimetres everywhere.
* Camera frame: OpenCV convention, +x right in the image, +y down, +z forward
  along the optical axis.
* Pose: ``X_cam = R @ X_table + t``.

Parallax is handled by intersecting each pixel's viewing ray with the plane
``z = BALL_RADIUS_MM`` rather than the cloth plane. A homography fitted to
landmarks on the cloth is only the ``z = 0`` special case of this.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

BALL_DIAMETER_MM = 57.15
BALL_RADIUS_MM = BALL_DIAMETER_MM / 2
PLAY_LENGTH_MM = 2540.0  # nose to nose, long axis (x). Nominal; measure yours.
PLAY_WIDTH_MM = 1270.0  # nose to nose, short axis (y). Nominal; measure yours.
DIAMOND_SPACING_MM = PLAY_LENGTH_MM / 8


@dataclass(frozen=True)
class CameraModel:
    """Pinhole camera with OpenCV distortion and a pose in the table frame."""

    K: np.ndarray  # 3x3 intrinsic matrix
    dist: np.ndarray  # OpenCV distortion coefficients (k1, k2, p1, p2, k3, ...)
    R: np.ndarray  # 3x3 rotation, table -> camera
    t: np.ndarray  # 3-vector translation, table -> camera, mm
    image_size: tuple[int, int]  # (width, height) in pixels

    @property
    def center(self) -> np.ndarray:
        """Camera optical centre in table coordinates (mm)."""
        return -self.R.T @ self.t

    def pixels_to_rays(self, px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Undistort pixels and return (origin, unit directions) in the table frame."""
        px = np.asarray(px, dtype=np.float64).reshape(-1, 1, 2)
        norm = cv2.undistortPoints(px, self.K, self.dist).reshape(-1, 2)
        rays_cam = np.column_stack([norm, np.ones(len(norm))])
        dirs = rays_cam @ self.R  # == (R.T @ rays_cam.T).T
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        return self.center, dirs

    def pixels_to_table(self, px: np.ndarray, z_mm: float = BALL_RADIUS_MM) -> np.ndarray:
        """Map pixels to table (x, y) on the plane z = z_mm.

        The default plane is the height of a ball centre, which is the
        parallax correction for detected ball centres. Use z_mm=0 for marks on
        the cloth.
        """
        origin, dirs = self.pixels_to_rays(px)
        s = (z_mm - origin[2]) / dirs[:, 2]
        pts = origin + dirs * s[:, None]
        return pts[:, :2]

    def table_to_pixels(self, pts: np.ndarray) -> np.ndarray:
        """Project table points, (N, 3) in mm, to distorted pixel coordinates."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        rvec, _ = cv2.Rodrigues(self.R)
        px, _ = cv2.projectPoints(pts, rvec, self.t.astype(np.float64), self.K, self.dist)
        return px.reshape(-1, 2)

    @staticmethod
    def ideal_overhead(
        height_mm: float = 1524.0,
        image_size: tuple[int, int] = (1920, 1200),
        diagonal_fov_deg: float = 100.0,
        dist: np.ndarray | None = None,
        offset_mm: tuple[float, float] = (0.0, 0.0),
    ) -> "CameraModel":
        """A camera pointing straight down, image x along table +x.

        Used for tests, simulations and first estimates before calibration.
        """
        w, h = image_size
        f = (math.hypot(w, h) / 2) / math.tan(math.radians(diagonal_fov_deg) / 2)
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
        # cam x = table x, cam y = -table y, cam z = -table z (looking down).
        R = np.diag([1.0, -1.0, -1.0])
        C = np.array([offset_mm[0], offset_mm[1], height_mm])
        t = -R @ C
        return CameraModel(
            K=K,
            dist=np.zeros(5) if dist is None else np.asarray(dist, dtype=np.float64),
            R=R,
            t=t,
            image_size=image_size,
        )


def parallax_shift_mm(
    r_from_nadir_mm: float, camera_height_mm: float = 1524.0, z_mm: float = BALL_RADIUS_MM
) -> float:
    """How far outward a point at height z appears when mapped onto the cloth plane.

    ``r_from_nadir_mm`` is the true horizontal distance from the point directly
    below the camera. Back-of-envelope helper for docs and sanity checks; the
    tracker uses ``CameraModel.pixels_to_table`` instead.
    """
    return r_from_nadir_mm * z_mm / (camera_height_mm - z_mm)


def field_of_view_mm(
    height_mm: float = 1524.0,
    image_size: tuple[int, int] = (1920, 1200),
    diagonal_fov_deg: float = 100.0,
) -> tuple[float, float]:
    """Footprint (width, height) on the cloth for a rectilinear lens looking straight down."""
    w, h = image_size
    diag = 2 * height_mm * math.tan(math.radians(diagonal_fov_deg) / 2)
    d_px = math.hypot(w, h)
    return diag * w / d_px, diag * h / d_px
