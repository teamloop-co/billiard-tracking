import json

import numpy as np

from billiard_tracking.sources import FileSource


def test_synthetic_clip_plays_offline(synthetic_clip, small_camera):
    src = FileSource(synthetic_clip)
    frames = list(src)
    src.close()
    assert len(frames) == 20
    assert frames[0].image.shape == (300, 480, 3)
    assert frames[1].t > frames[0].t
    truth = json.loads(synthetic_clip.with_suffix(".truth.json").read_text())
    assert len(truth["frames"]) == 20


def test_cue_ball_moves_in_the_image(synthetic_clip):
    # Brightest blob drifts right as the cue ball rolls toward the foot (+x).
    xs = []
    for f in FileSource(synthetic_clip):
        gray = f.image.max(axis=2)
        ys, xs_ = np.nonzero(gray > 220)
        xs.append(xs_.mean())
    assert xs[-1] - xs[0] > 100


def test_reference_clip_decodes(reference_clip):
    # Runs once per real clip in data/clips/. Skipped until there are clips.
    src = FileSource(reference_clip)
    n = sum(1 for _ in zip(range(30), src))
    src.close()
    assert n > 0
