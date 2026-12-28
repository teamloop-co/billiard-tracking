"""Drawings that show whether a calibration is right."""

from __future__ import annotations

import cv2
import numpy as np

from .calibration import SIGHT_FROM_NOSE_MM, Table
from .geometry import BALL_RADIUS_MM, CameraModel

GREEN, AMBER, RED, WHITE, GREY = (80, 220, 80), (0, 190, 255), (60, 60, 240), (255, 255, 255), (170, 170, 170)


def text(img, msg: str, at, colour=WHITE, size: float = 0.9) -> None:
    at = (int(at[0]), int(at[1]))
    cv2.putText(img, msg, at, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, msg, at, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 2, cv2.LINE_AA)


def _line(a, b, n=40) -> np.ndarray:
    return np.linspace(a, b, n)


def nose_outline(table: Table) -> np.ndarray:
    x, y, z = table.length_mm / 2, table.width_mm / 2, table.nose_height_mm
    c = [(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    return np.vstack([_line(c[i], c[(i + 1) % 4]) for i in range(4)])


def diamonds(table: Table) -> np.ndarray:
    x, y, z = table.length_mm / 2 + SIGHT_FROM_NOSE_MM, table.width_mm / 2 + SIGHT_FROM_NOSE_MM, table.rail_height_mm
    return np.array([((n - 4) * table.length_mm / 8, s * y, z) for n in (1, 2, 3, 5, 6, 7) for s in (1, -1)]
                    + [(s * x, (2 - n) * table.width_mm / 4, z) for n in (1, 2, 3) for s in (1, -1)])


def draw_table(img: np.ndarray, cam: CameraModel, table: Table) -> None:
    """Cushion line, diamonds and HEAD / FOOT labels where the model says they are."""
    cv2.polylines(img, [np.round(cam.table_to_pixels(nose_outline(table))).astype(np.int32)], True, GREEN, 2, cv2.LINE_AA)
    for p in cam.table_to_pixels(diamonds(table)):
        cv2.circle(img, (round(p[0]), round(p[1])), 9, AMBER, 2, cv2.LINE_AA)
    for name, x in (("HEAD", -table.length_mm * 0.4), ("FOOT", table.length_mm * 0.4)):
        p = cam.table_to_pixels(np.array([[x, 0, 0]]))[0]
        text(img, name, p - [40, 0], AMBER, 1.0)


def draw_balls(img: np.ndarray, cam: CameraModel, xy: np.ndarray, colour=GREEN) -> None:
    from .balls import outline_pixels
    for p in xy:
        cv2.polylines(img, [np.round(outline_pixels(cam, p)).astype(np.int32)], True, colour, 2, cv2.LINE_AA)


def top_down(img: np.ndarray, cam: CameraModel, table: Table, balls_xy=None, mm_per_px: float = 2.0,
             border_mm: float = 180.0) -> np.ndarray:
    """The table seen squarely from above, lens and tilt removed. Exact at ball-centre height."""
    w = round((table.length_mm + 2 * border_mm) / mm_per_px)
    h = round((table.width_mm + 2 * border_mm) / mm_per_px)
    u, v = np.meshgrid(np.arange(w), np.arange(h))

    def to_px(xy):
        xy = np.atleast_2d(xy)
        return np.column_stack([xy[:, 0] + table.length_mm / 2, table.width_mm / 2 - xy[:, 1]]) / mm_per_px \
            + border_mm / mm_per_px

    pts = np.column_stack([u.ravel() * mm_per_px - border_mm - table.length_mm / 2,
                           table.width_mm / 2 + border_mm - v.ravel() * mm_per_px,
                           np.full(u.size, BALL_RADIUS_MM)])
    m = cam.table_to_pixels(pts).astype(np.float32).reshape(h, w, 2)
    out = cv2.remap(img, m, None, cv2.INTER_LINEAR)
    c = to_px(np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]]) * [table.length_mm / 2, table.width_mm / 2])
    cv2.polylines(out, [np.round(c).astype(np.int32)], True, GREEN, 1, cv2.LINE_AA)
    for p in to_px(diamonds(table)[:, :2]):
        cv2.circle(out, (round(p[0]), round(p[1])), 6, AMBER, 1, cv2.LINE_AA)
    for p in to_px(np.array(list(table.spots.values()))):
        cv2.drawMarker(out, (round(p[0]), round(p[1])), GREY, cv2.MARKER_CROSS, 12, 1)
    if balls_xy is not None and len(balls_xy):
        for p, xy in zip(to_px(balls_xy), balls_xy):
            cv2.circle(out, (round(p[0]), round(p[1])), round(BALL_RADIUS_MM / mm_per_px), GREEN, 1, cv2.LINE_AA)
    text(out, "HEAD", (8, h // 2), AMBER, 0.7)
    text(out, "FOOT", (w - 75, h // 2), AMBER, 0.7)
    return out
