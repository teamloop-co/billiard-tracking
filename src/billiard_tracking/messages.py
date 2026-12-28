"""Table-state messages: the interface between the tracker and every renderer.

One JSON object per line (NDJSON). The same lines go over the local socket and
into session log files, so a renderer can play a recorded session exactly as
it would a live one. The full schema is in docs/architecture.md; this module
is the executable version of it. Fields for later milestones are optional and
default to None so old logs keep parsing.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

SCHEMA_VERSION = 1

Phase = Literal["at_rest", "in_motion", "unknown"]
BallKind = Literal["cue", "solid", "stripe", "eight"]


@dataclass
class Ball:
    track: int  # tracker-assigned id, stable while the ball stays in view
    x: float  # table mm, parallax corrected
    y: float
    sigma: float  # 1-sigma position uncertainty, mm
    conf: float  # detection confidence 0..1
    vx: float | None = None  # mm/s, M5
    vy: float | None = None
    kind: BallKind | None = None  # M4
    number: int | None = None  # M4: 0 = cue, 1..15
    id_conf: float | None = None  # M4


@dataclass
class TableState:
    seq: int
    frame: int
    t_capture: float  # seconds, tracker monotonic clock, when the frame was exposed/received
    t_publish: float  # seconds, same clock, when this message was sent
    phase: Phase
    balls: list[Ball]
    calibration_id: str | None = None
    cue: dict[str, Any] | None = None  # M6
    timing_ms: dict[str, float] = field(default_factory=dict)  # per-stage latency
    type: str = "table_state"
    schema: int = SCHEMA_VERSION

    def to_json(self) -> str:
        return json.dumps(_drop_none(asdict(self)), separators=(",", ":"))

    @staticmethod
    def from_json(line: str) -> "TableState":
        d = json.loads(line)
        if d.get("type") != "table_state":
            raise ValueError(f"not a table_state message: {d.get('type')!r}")
        if d.get("schema", 0) > SCHEMA_VERSION:
            raise ValueError(f"schema {d['schema']} is newer than this reader ({SCHEMA_VERSION})")
        balls = [Ball(**b) for b in d.pop("balls", [])]
        return TableState(balls=balls, **d)


def _drop_none(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _drop_none(v) for k, v in x.items() if v is not None}
    if isinstance(x, list):
        return [_drop_none(v) for v in x]
    return x
