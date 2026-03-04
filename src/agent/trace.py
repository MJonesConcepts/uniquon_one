"""Per-tick JSONL trace logger for replay and debugging."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class TickTrace:
    """Data captured for a single tick."""
    window_id: int
    timestamp: str
    draft_action: Dict[str, Any]
    challenges: List[Dict[str, str]]  # [{"source": ..., "reason": ...}, ...]
    committed_action: Dict[str, Any]
    latency_ms: float
    event_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window_id": self.window_id,
            "timestamp": self.timestamp,
            "draft_action": self.draft_action,
            "challenge_count": len(self.challenges),
            "challenges": self.challenges,
            "committed_action": self.committed_action,
            "latency_ms": round(self.latency_ms, 3),
            "event_count": self.event_count,
        }


@dataclass
class TickTracer:
    """Writes one JSON line per tick to a configurable output file.

    Usage:
        tracer = TickTracer()
        tracer.log_tick(trace)
        tracer.close()
    """
    output_path: str = "traces/agent_trace.jsonl"
    _file: Any = field(default=None, init=False, repr=False)
    _traces: List[TickTrace] = field(default_factory=list, init=False, repr=False)

    def _ensure_file(self) -> None:
        if self._file is None:
            directory = os.path.dirname(self.output_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            self._file = open(self.output_path, "a", encoding="utf-8")

    def log_tick(self, trace: TickTrace) -> None:
        """Append a single tick trace as one JSON line."""
        self._ensure_file()
        self._traces.append(trace)
        line = json.dumps(trace.to_dict(), separators=(",", ":"))
        self._file.write(line + "\n")
        self._file.flush()

    def close(self) -> None:
        """Close the output file."""
        if self._file is not None:
            self._file.close()
            self._file = None

    @property
    def traces(self) -> List[TickTrace]:
        """Return all traces logged so far (useful for testing)."""
        return list(self._traces)

    def __del__(self) -> None:
        self.close()


class TickTimer:
    """Context manager to measure tick latency in milliseconds."""

    def __init__(self) -> None:
        self._start: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "TickTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0
