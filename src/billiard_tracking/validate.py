"""Accuracy checks against things whose true size or place is known."""

from __future__ import annotations

import numpy as np

from .calibration import Table
from .geometry import BALL_DIAMETER_MM

TARGET_MM = {"pairs": 1.5, "cushion": 2.0, "spots": 5.0}


def pair_errors(xy: np.ndarray) -> list[dict]:
    """Frozen pairs: centre distance minus one ball diameter, wherever two balls nearly touch."""
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    np.fill_diagonal(d, np.inf)
    out = []
    for i in range(len(xy)):
        for j in range(i + 1, len(xy)):
            # Mutual nearest neighbours only, so a third ball close by does not make a false pair.
            if d[i, j] < BALL_DIAMETER_MM + 10 and d[i].argmin() == j and d[j].argmin() == i:
                mid = (xy[i] + xy[j]) / 2
                out.append({"x": round(float(mid[0]), 1), "y": round(float(mid[1]), 1),
                            "error_mm": round(float(d[i, j] - BALL_DIAMETER_MM), 3)})
    return out


def cushion_errors(xy: np.ndarray, table: Table) -> list[dict]:
    """Balls frozen to a cushion: how far off the cushion line they read (+ = too far towards the rail)."""
    lim = np.array([table.length_mm / 2, table.width_mm / 2]) - table.frozen_offset_mm
    out = []
    for p in xy:
        over = np.abs(p) - lim
        k = int(np.argmax(over))
        if over[k] > -15:
            out.append({"x": round(float(p[0]), 1), "y": round(float(p[1]), 1), "error_mm": round(float(over[k]), 3)})
    return out


def spot_errors(xy: np.ndarray, table: Table) -> list[dict]:
    out = []
    for name, s in table.spots.items():
        d = np.linalg.norm(xy - np.array(s), axis=1) if len(xy) else np.array([np.inf])
        k = int(d.argmin())
        if d[k] < 30:
            out.append({"spot": name, "x": round(float(xy[k, 0]), 1), "y": round(float(xy[k, 1]), 1),
                        "error_mm": round(float(d[k]), 3)})
    return out


def summarise(kind: str, rows: list[dict]) -> dict:
    e = np.abs([r["error_mm"] for r in rows])
    if not len(e):
        return {"count": 0, "pass": False, "rows": []}
    return {"count": len(rows), "mean_mm": round(float(e.mean()), 3), "p95_mm": round(float(np.percentile(e, 95)), 3),
            "max_mm": round(float(e.max()), 3), "bias_mm": round(float(np.mean([r["error_mm"] for r in rows])), 3),
            "target_mm": TARGET_MM[kind], "pass": bool(e.max() <= TARGET_MM[kind]), "rows": rows}
