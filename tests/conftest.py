"""Offline test setup.

Two kinds of clip:

* synthetic_clip: generated per test session, always available, exact ground truth.
* reference_clip: every real recording in data/clips/ (git-ignored). Tests that
  use it are skipped when the folder is empty, so the suite still passes on a
  fresh checkout. Point BT_CLIPS_DIR elsewhere to use another folder.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from billiard_tracking.geometry import BALL_RADIUS_MM, CameraModel
from billiard_tracking.synth import write_clip

ROOT = Path(__file__).resolve().parents[1]
CLIPS_DIR = Path(os.environ.get("BT_CLIPS_DIR", ROOT / "data" / "clips"))
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi"}


def _reference_clips() -> list[Path]:
    if not CLIPS_DIR.is_dir():
        return []
    return sorted(p for p in CLIPS_DIR.rglob("*") if p.suffix.lower() in VIDEO_EXT)


def pytest_generate_tests(metafunc):
    if "reference_clip" in metafunc.fixturenames:
        clips = _reference_clips()
        if clips:
            metafunc.parametrize("reference_clip", clips, ids=[c.name for c in clips])
        else:
            metafunc.parametrize(
                "reference_clip",
                [pytest.param(None, marks=pytest.mark.skip(reason=f"no clips in {CLIPS_DIR}"))],
            )


@pytest.fixture(scope="session")
def small_camera() -> CameraModel:
    # Quarter resolution keeps the synthetic clips fast to write and read.
    return CameraModel.ideal_overhead(image_size=(480, 300))


@pytest.fixture(scope="session")
def synthetic_clip(tmp_path_factory, small_camera) -> Path:
    """A 20-frame clip: cue ball rolling along the long axis, 8-ball at rest."""
    frames = []
    for i in range(20):
        frames.append({0: (-900.0 + 60.0 * i, 0.0), 8: (800.0, 300.0)})
    path = tmp_path_factory.mktemp("clips") / "synthetic_roll.avi"
    return write_clip(path, small_camera, frames, fps=30.0)
