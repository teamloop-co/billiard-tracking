"""Calibration files: what they hold, and how to load them into a CameraModel.

Everything lives in one folder (``calibration/`` by default):

    intrinsics.json  lens: K, distortion, image size, how good the fit was
    table.json       tape measurements of the table
    pose.json        where the camera sits in the table frame
    markers.json     rail markers located in the table frame
    validation.json  measured accuracy

``load_camera`` turns the first and third into the ``CameraModel`` that the
tracker uses.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import BALL_RADIUS_MM, CameraModel

INTRINSICS, TABLE, POSE, MARKERS, VALIDATION = (
    "intrinsics.json", "table.json", "pose.json", "markers.json", "validation.json")

SIGHT_FROM_NOSE_MM = 93.7  # 3 11/16 in, the usual distance from cushion nose to diamond centre


class CalibrationError(Exception):
    """Something the person can fix; the message says how."""


def new_id() -> str:
    return dt.datetime.now().isoformat(timespec="milliseconds")


def save_json(folder: str | Path, name: str, data: dict) -> Path:
    path = Path(folder) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)
    return path


def load_json(folder: str | Path, name: str) -> dict:
    path = Path(folder) / name
    if not path.exists():
        step = {INTRINSICS: "lens", TABLE: "table", POSE: "pose", MARKERS: "markers"}.get(name, "")
        raise CalibrationError(f"{path} does not exist yet. Run: uv run tools/calibrate.py {step}")
    return json.loads(path.read_text())


def parse_length_mm(text: str) -> float:
    """'2540', '2540 mm', '100in', '100 1/16"' or '100-1/16 in' -> millimetres.

    A bare number is millimetres. A fraction only makes sense in inches, so it
    needs the unit too.
    """
    m = re.fullmatch(
        r"\s*(?:(\d+(?:\.\d+)?)(?:[\s-]+(\d+)/(\d+))?|(\d+)/(\d+))\s*(mm|in|inch|inches|\")?\s*", text.lower())
    if not m:
        raise ValueError(f'cannot read {text!r} as a length; use e.g. 2540, 100in or 100-1/16in')
    whole, n1, d1, n2, d2, unit = m.groups()
    num, den = (n1 or n2), (d1 or d2)
    if den is not None and int(den) == 0:
        raise ValueError(f"zero denominator in {text!r}")
    value = float(whole or 0) + (int(num) / int(den) if num else 0.0)
    if unit in (None, "mm"):
        if num:
            raise ValueError(f'{text!r} has a fraction but no unit; write it as {text.strip()}in')
        return value
    return value * 25.4


@dataclass(frozen=True)
class Table:
    """Measured table. Lengths and widths are cushion nose to cushion nose."""

    length_mm: float = 2540.0
    width_mm: float = 1270.0
    nose_height_mm: float = 36.3
    rail_height_mm: float = 42.0  # top of the rail above the cloth, where the markers sit
    measurements: dict = field(default_factory=dict)

    def __post_init__(self):
        for name, value, lo, hi in (
            ("length", self.length_mm, 2000, 2700), ("width", self.width_mm, 950, 1400),
            ("cushion nose height", self.nose_height_mm, 28.6, 45),
            ("rail top height", self.rail_height_mm, 28.6, 80),
        ):
            if not lo <= value <= hi:
                raise CalibrationError(
                    f"{name} of {value:.1f} mm is outside the plausible range {lo}-{hi} mm. "
                    "Check the number and its unit (bare numbers are mm).")

    @property
    def frozen_offset_mm(self) -> float:
        """Horizontal distance from the cushion nose to the centre of a ball frozen to it.

        The nose touches the ball above its equator, so this is about 1 mm
        *less* than the ball radius: sqrt(r^2 - (h - r)^2).
        """
        return math.sqrt(BALL_RADIUS_MM**2 - (self.nose_height_mm - BALL_RADIUS_MM) ** 2)

    @property
    def pockets(self) -> np.ndarray:
        x, y = self.length_mm / 2, self.width_mm / 2
        return np.array([[-x, y], [0, y], [x, y], [-x, -y], [0, -y], [x, -y]])

    @property
    def spots(self) -> dict[str, tuple[float, float]]:
        return {"head": (-self.length_mm / 4, 0.0), "centre": (0.0, 0.0), "foot": (self.length_mm / 4, 0.0)}

    def to_dict(self) -> dict:
        return {"length_mm": self.length_mm, "width_mm": self.width_mm,
                "nose_height_mm": self.nose_height_mm, "rail_height_mm": self.rail_height_mm,
                "measurements": self.measurements}

    @staticmethod
    def from_dict(d: dict) -> "Table":
        return Table(**{k: d[k] for k in ("length_mm", "width_mm", "nose_height_mm", "rail_height_mm")},
                     measurements=d.get("measurements", {}))


def load_table(folder: str | Path) -> Table:
    return Table.from_dict(load_json(folder, TABLE))


@dataclass(frozen=True)
class Intrinsics:
    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]
    calibration_id: str = ""


def load_intrinsics(folder: str | Path) -> Intrinsics:
    d = load_json(folder, INTRINSICS)
    return Intrinsics(np.array(d["K"], float), np.array(d["dist"], float), tuple(d["image_size"]),
                      d["calibration_id"])


def camera_from_pose(intr: Intrinsics, R: np.ndarray, t: np.ndarray) -> CameraModel:
    return CameraModel(intr.K, intr.dist, np.asarray(R, float), np.asarray(t, float).reshape(3), intr.image_size)


def load_camera(folder: str | Path) -> tuple[CameraModel, str]:
    """The calibrated camera and its calibration_id."""
    intr = load_intrinsics(folder)
    p = load_json(folder, POSE)
    if p["intrinsics_id"] != intr.calibration_id:
        raise CalibrationError("The lens was recalibrated after the table pose was solved. "
                               "Run the pose step again: uv run tools/calibrate.py pose")
    return camera_from_pose(intr, np.array(p["R"]), np.array(p["t"])), p["calibration_id"]


def pose_dict(cam: CameraModel) -> dict:
    """The parts of pose.json that come straight from the camera model."""
    axis = cam.R[2]  # optical axis in table coordinates
    c = cam.center
    return {"R": cam.R.tolist(), "t": cam.t.tolist(),
            "camera_center_mm": [round(float(v), 2) for v in c],
            "tilt_deg": round(math.degrees(math.acos(min(1.0, -axis[2]))), 3)}
