import json

import pytest

from billiard_tracking.messages import Ball, TableState


def test_round_trip_and_optional_fields_omitted():
    s = TableState(
        seq=1, frame=10, t_capture=1.0, t_publish=1.004, phase="at_rest",
        balls=[Ball(track=0, x=-635.0, y=0.0, sigma=1.5, conf=0.98)],
        timing_ms={"detect": 3.1},
    )
    line = s.to_json()
    assert "\n" not in line
    d = json.loads(line)
    assert "vx" not in d["balls"][0] and "cue" not in d
    assert TableState.from_json(line) == s


def test_rejects_newer_schema():
    with pytest.raises(ValueError):
        TableState.from_json(json.dumps({"type": "table_state", "schema": 99}))
