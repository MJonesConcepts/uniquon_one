from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict
from uuid import uuid4


STANDARD_KINDS = {
    "sensor.raw",
    "claim.observation",
    "value.assessment",
    "emotion.state",
    "decision.draft",
    "decision.challenge",
    "decision.commit",
    "imagination.request",
    "imagination.result",
    "core_adjustment.request",
    "core_adjustment.decision",
    "world.state",
    "body.state",
    "body.assessment",
    "goal.active",
    "stance.update",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Envelope:
    msg_id: str
    ts: str
    window_id: int
    source: str
    kind: str
    payload: Dict[str, Any]
    confidence: float
    priority: int


def make_envelope(
    *,
    window_id: int,
    source: str,
    kind: str,
    payload: Dict[str, Any],
    confidence: float = 1.0,
    priority: int = 0,
) -> Envelope:
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if kind not in STANDARD_KINDS:
        raise ValueError(f"unknown kind '{kind}', expected one of {sorted(STANDARD_KINDS)}")
    return Envelope(
        msg_id=str(uuid4()),
        ts=utc_now_iso(),
        window_id=window_id,
        source=source,
        kind=kind,
        payload=payload,
        confidence=confidence,
        priority=priority,
    )

