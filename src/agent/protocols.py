from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from .blackboard import Blackboard


class AgentModule(ABC):
    name: str

    @abstractmethod
    def process(self, blackboard: Blackboard, window_id: int, inbox: List[Dict[str, Any]]) -> None:
        raise NotImplementedError

