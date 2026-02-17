from __future__ import annotations

import asyncio

from .mock_unreal_server import MockUnrealServer
from .ws_bridge import BridgeConfig, UnrealWebSocketBridge


async def run_harness(ticks: int = 5) -> None:
    server = MockUnrealServer(ticks=ticks)
    bridge = UnrealWebSocketBridge(config=BridgeConfig(uri=f"ws://{server.host}:{server.port}"))

    server_task = asyncio.create_task(server.run())
    await asyncio.sleep(0.2)
    await bridge.run(max_messages=ticks)
    await server_task

    print(f"harness_ticks={ticks} received_actions={len(server.received_actions)}")
    for i, msg in enumerate(server.received_actions, start=1):
        print(f"tick={i} action={msg.get('action')}")


def main() -> None:
    asyncio.run(run_harness(ticks=5))


if __name__ == "__main__":
    main()

