from __future__ import annotations

from typing import Any, Dict, List

from ..blackboard import Blackboard
from ..protocols import AgentModule


class RemoteArchiveMemory_Module(AgentModule):
    """Optional archive module placeholder."""

    name = "RemoteArchiveMemory_Module"

    def process(self, blackboard: Blackboard, window_id: int, inbox: List[Dict[str, Any]]) -> None:
        # Intentionally no-op in phase 1 scaffold.
        return

