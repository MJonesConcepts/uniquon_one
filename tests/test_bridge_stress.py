"""Stress tests for the WebSocket bridge:
- Rapid sequential ticks (20+ ticks)
- Connection drop simulation
"""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any, Dict, List

import websockets

from src.agent.io.mock_unreal_server import MockUnrealServer, make_sensor_packet
from src.agent.io.ws_bridge import BridgeConfig, UnrealWebSocketBridge


class TestBridgeRapidTicks(unittest.TestCase):
    """Run many ticks rapidly and verify all are processed correctly."""

    def test_20_ticks_all_processed(self) -> None:
        async def _run():
            ticks = 20
            server = MockUnrealServer(ticks=ticks, port=8780)
            bridge = UnrealWebSocketBridge(
                config=BridgeConfig(uri=f"ws://127.0.0.1:8780")
            )
            server_task = asyncio.create_task(server.run())
            await asyncio.sleep(0.2)
            await bridge.run(max_messages=ticks)
            await server_task
            return server.received_actions

        results = asyncio.run(_run())
        self.assertEqual(len(results), 20)
        # Every response should have a window_id and action
        for i, msg in enumerate(results):
            self.assertIn("window_id", msg, f"tick {i+1} missing window_id")
            self.assertIn("action", msg, f"tick {i+1} missing action")
            self.assertIsNotNone(msg["window_id"])
            self.assertIsInstance(msg["action"], dict)

    def test_50_ticks_all_processed(self) -> None:
        async def _run():
            ticks = 50
            server = MockUnrealServer(ticks=ticks, port=8781)
            bridge = UnrealWebSocketBridge(
                config=BridgeConfig(uri=f"ws://127.0.0.1:8781")
            )
            server_task = asyncio.create_task(server.run())
            await asyncio.sleep(0.2)
            await bridge.run(max_messages=ticks)
            await server_task
            return server.received_actions

        results = asyncio.run(_run())
        self.assertEqual(len(results), 50)

    def test_window_ids_are_sequential(self) -> None:
        async def _run():
            ticks = 15
            server = MockUnrealServer(ticks=ticks, port=8782)
            bridge = UnrealWebSocketBridge(
                config=BridgeConfig(uri=f"ws://127.0.0.1:8782")
            )
            server_task = asyncio.create_task(server.run())
            await asyncio.sleep(0.2)
            await bridge.run(max_messages=ticks)
            await server_task
            return server.received_actions

        results = asyncio.run(_run())
        window_ids = [msg["window_id"] for msg in results]
        expected = list(range(1, 16))
        self.assertEqual(window_ids, expected)

    def test_all_actions_have_valid_type(self) -> None:
        async def _run():
            ticks = 25
            server = MockUnrealServer(ticks=ticks, port=8783)
            bridge = UnrealWebSocketBridge(
                config=BridgeConfig(uri=f"ws://127.0.0.1:8783")
            )
            server_task = asyncio.create_task(server.run())
            await asyncio.sleep(0.2)
            await bridge.run(max_messages=ticks)
            await server_task
            return server.received_actions

        results = asyncio.run(_run())
        valid_action_types = {
            "action.move", "action.interact", "action.look",
            "action.speak", "action.system",
        }
        for i, msg in enumerate(results):
            action_type = msg["action"].get("type", "")
            self.assertIn(
                action_type, valid_action_types,
                f"tick {i+1} has invalid action type: {action_type}"
            )


class _DropConnectionServer:
    """Mock server that drops connection after N ticks."""

    def __init__(self, drop_after: int, host: str = "127.0.0.1", port: int = 8785) -> None:
        self.drop_after = drop_after
        self.host = host
        self.port = port
        self.received: List[Dict[str, Any]] = []

    async def _handler(self, ws) -> None:
        for step in range(1, self.drop_after + 1):
            packet = make_sensor_packet(step)
            await ws.send(json.dumps(packet))
            raw = await ws.recv()
            self.received.append(json.loads(raw))
        # Drop: close without sending more
        await ws.close()

    async def run(self) -> None:
        async with websockets.serve(self._handler, self.host, self.port):
            await asyncio.sleep(3)


class TestBridgeConnectionDrop(unittest.TestCase):
    """Simulate server dropping connection mid-session."""

    def test_bridge_handles_server_close_gracefully(self) -> None:
        """Bridge should not crash when server closes after 3 ticks
        while bridge expects more."""
        async def _run():
            server = _DropConnectionServer(drop_after=3, port=8785)
            bridge = UnrealWebSocketBridge(
                config=BridgeConfig(uri=f"ws://127.0.0.1:8785")
            )
            server_task = asyncio.create_task(server.run())
            await asyncio.sleep(0.2)
            try:
                # Bridge expects 10 messages but server only sends 3
                await bridge.run(max_messages=10)
            except websockets.exceptions.ConnectionClosed:
                pass  # Expected: server dropped
            except websockets.exceptions.ConnectionClosedOK:
                pass  # Also acceptable
            await server_task
            return server.received

        results = asyncio.run(_run())
        # Should have received exactly 3 actions before drop
        self.assertEqual(len(results), 3)
        for msg in results:
            self.assertIn("action", msg)
            self.assertIsInstance(msg["action"], dict)

    def test_bridge_processes_all_ticks_before_drop(self) -> None:
        """All ticks before the drop should have valid responses."""
        async def _run():
            server = _DropConnectionServer(drop_after=5, port=8786)
            bridge = UnrealWebSocketBridge(
                config=BridgeConfig(uri=f"ws://127.0.0.1:8786")
            )
            server_task = asyncio.create_task(server.run())
            await asyncio.sleep(0.2)
            try:
                await bridge.run(max_messages=20)
            except (websockets.exceptions.ConnectionClosed,
                    websockets.exceptions.ConnectionClosedOK):
                pass
            await server_task
            return server.received

        results = asyncio.run(_run())
        self.assertEqual(len(results), 5)
        window_ids = [msg["window_id"] for msg in results]
        self.assertEqual(window_ids, [1, 2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
