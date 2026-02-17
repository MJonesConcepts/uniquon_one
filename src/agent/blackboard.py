from __future__ import annotations

from collections import defaultdict
from typing import Any, DefaultDict, Dict, List

from .messages import Envelope


class Blackboard:
    """In-memory event bus and state store for one unified agent."""

    def __init__(self) -> None:
        self._events_by_window: DefaultDict[int, List[Envelope]] = defaultdict(list)
        self._state: Dict[str, Any] = {}
        self._challenge_seen: Dict[int, set[str]] = defaultdict(set)

    def publish(self, msg: Envelope) -> None:
        self._events_by_window[msg.window_id].append(msg)

    def events(self, window_id: int, *, kind: str | None = None) -> List[Envelope]:
        events = self._events_by_window.get(window_id, [])
        if kind is None:
            return list(events)
        return [e for e in events if e.kind == kind]

    def latest(self, window_id: int, kind: str) -> Envelope | None:
        items = self.events(window_id, kind=kind)
        return items[-1] if items else None

    def set_state(self, key: str, value: Any) -> None:
        self._state[key] = value

    def get_state(self, key: str, default: Any = None) -> Any:
        return self._state.get(key, default)

    def mark_challenge(self, window_id: int, source: str) -> bool:
        """Returns True if this source can issue its one challenge for the window."""
        seen = self._challenge_seen[window_id]
        if source in seen:
            return False
        seen.add(source)
        return True

