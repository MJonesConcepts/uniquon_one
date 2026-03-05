from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .blackboard import Blackboard
from .messages import utc_now_iso
from .modules import (
    ActiveMemory_Module,
    Auditory_Module,
    Body_Module,
    IO_Module,
    Main_Module,
    Olfactory_Module,
    RemoteArchiveMemory_Module,
    Tactile_Module,
    Visual_Module,
)
from .trace import TickTimer, TickTrace, TickTracer


@dataclass
class TickResult:
    window_id: int
    committed_action: Dict[str, Any]
    event_count: int


class UnifiedAgentRuntime:
    def __init__(self, tracer: Optional[TickTracer] = None) -> None:
        self.blackboard = Blackboard()
        self.io_module = IO_Module()
        self.main_module = Main_Module()
        self.body_module = Body_Module()
        self.visual_module = Visual_Module()
        self.auditory_module = Auditory_Module()
        self.tactile_module = Tactile_Module()
        self.olfactory_module = Olfactory_Module()
        self.active_memory_module = ActiveMemory_Module()
        self.remote_archive_module = RemoteArchiveMemory_Module()
        # Body_Module runs first (after IO) so body.assessment is available
        # to sensory modules and ActiveMemory.
        self.modules = [
            self.body_module,
            self.visual_module,
            self.auditory_module,
            self.tactile_module,
            self.olfactory_module,
            self.active_memory_module,
            self.remote_archive_module,
        ]
        self.window_id = 0
        self.tracer = tracer

    def tick(self, incoming_events: List[Dict[str, Any]]) -> TickResult:
        with TickTimer() as timer:
            self.window_id += 1
            w = self.window_id

            # 1-2) IO ingest and sensor.raw publish.
            self.io_module.process(self.blackboard, w, incoming_events)

            # 3-6) Sensory claims, memory/value/emotion updates, imagination rollout.
            for module in self.modules:
                module.process(self.blackboard, w, incoming_events)

            # 7) Main drafts.
            draft_payload = self.main_module.publish_draft(self.blackboard, w)

            # 8) One challenge per module.
            for module in self.modules:
                maybe = getattr(module, "maybe_challenge", None)
                if callable(maybe):
                    maybe(self.blackboard, w)

            # 9) Main reconsider once and commit final.
            final = self.main_module.reconsider_once(self.blackboard, w)
            commit = self.main_module.publish_commit(self.blackboard, w, final)

        # Gather challenge info for tracing.
        challenges_info = [
            {"source": e.source, "reason": e.payload.get("reason", "")}
            for e in self.blackboard.events(w, kind="decision.challenge")
        ]

        committed_action = commit.get("proposed_action", {})
        event_count = len(self.blackboard.events(w))

        # Log trace if tracer is configured.
        if self.tracer is not None:
            trace = TickTrace(
                window_id=w,
                timestamp=utc_now_iso(),
                draft_action=draft_payload.get("proposed_action", {}),
                challenges=challenges_info,
                committed_action=committed_action,
                latency_ms=timer.elapsed_ms,
                event_count=event_count,
            )
            self.tracer.log_tick(trace)

        # 10) Runtime returns action for Unreal adapter to send.
        return TickResult(
            window_id=w,
            committed_action=committed_action,
            event_count=event_count,
        )

