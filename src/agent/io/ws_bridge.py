from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import websockets

from ..runtime import UnifiedAgentRuntime


@dataclass
class BridgeConfig:
    uri: str = "ws://127.0.0.1:8765"


class UnrealWebSocketBridge:
    """
    Unreal <-> Python adapter contract.
    Unreal sends sensor events as JSON dicts.
    Python responds with action commands as JSON dicts.
    """

    def __init__(self, runtime: Optional[UnifiedAgentRuntime] = None, config: Optional[BridgeConfig] = None) -> None:
        self.runtime = runtime or UnifiedAgentRuntime()
        self.config = config or BridgeConfig()

    async def run(self, *, max_messages: Optional[int] = None) -> None:
        handled = 0
        async with websockets.connect(self.config.uri) as ws:
            while True:
                raw = await ws.recv()
                msg = json.loads(raw)
                events = msg if isinstance(msg, list) else [msg]
                result = self.runtime.tick(events)
                await ws.send(
                    json.dumps(
                        {
                            "window_id": result.window_id,
                            "action": result.committed_action,
                        }
                    )
                )
                handled += 1
                if max_messages is not None and handled >= max_messages:
                    return


def main() -> None:
    bridge = UnrealWebSocketBridge()
    asyncio.run(bridge.run())


if __name__ == "__main__":
    main()
