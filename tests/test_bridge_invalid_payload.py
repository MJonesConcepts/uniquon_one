"""Tests that the WebSocket bridge returns safe-mode action.system
when the mock Unreal server sends malformed payloads."""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any, Dict, List

import websockets

from src.agent.io.ws_bridge import BridgeConfig, UnrealWebSocketBridge


class _MalformedServer:
    """Mock server that sends a mix of valid and invalid payloads."""

    def __init__(self, payloads: List[Any], host: str = "127.0.0.1", port: int = 8770) -> None:
        self.payloads = payloads
        self.host = host
        self.port = port
        self.received: List[Dict[str, Any]] = []

    async def _handler(self, ws) -> None:
        for payload in self.payloads:
            await ws.send(json.dumps(payload))
            raw = await ws.recv()
            self.received.append(json.loads(raw))
        await ws.close()

    async def run(self) -> None:
        async with websockets.serve(self._handler, self.host, self.port):
            await asyncio.sleep(3)


async def _run_bridge_against(payloads: List[Any], port: int) -> List[Dict[str, Any]]:
    server = _MalformedServer(payloads, port=port)
    bridge = UnrealWebSocketBridge(config=BridgeConfig(uri=f"ws://127.0.0.1:{port}"))
    server_task = asyncio.create_task(server.run())
    await asyncio.sleep(0.2)
    await bridge.run(max_messages=len(payloads))
    await server_task
    return server.received


class TestBridgeInvalidPayload(unittest.TestCase):

    def test_missing_type_field_returns_safe_mode(self) -> None:
        """Payload missing 'type' entirely should trigger safe_mode."""
        payloads = [{"frame_id": 1, "detected_objects": [], "camera_pose": {}}]
        results = asyncio.run(_run_bridge_against(payloads, port=8770))
        self.assertEqual(len(results), 1)
        action = results[0]["action"]
        self.assertEqual(action["type"], "action.system")
        self.assertTrue(action["safe_mode"])
        self.assertIn("error", results[0])

    def test_unsupported_event_type_returns_safe_mode(self) -> None:
        """Payload with unknown sensor type should trigger safe_mode."""
        payloads = [{"type": "sensor.unknown_thing"}]
        results = asyncio.run(_run_bridge_against(payloads, port=8771))
        self.assertEqual(len(results), 1)
        action = results[0]["action"]
        self.assertEqual(action["type"], "action.system")
        self.assertTrue(action["safe_mode"])

    def test_wrong_field_type_returns_safe_mode(self) -> None:
        """sensor.visual with frame_id as string instead of int should trigger safe_mode."""
        payloads = [{
            "type": "sensor.visual",
            "frame_id": "not_an_int",
            "detected_objects": [],
            "camera_pose": {},
        }]
        results = asyncio.run(_run_bridge_against(payloads, port=8772))
        self.assertEqual(len(results), 1)
        action = results[0]["action"]
        self.assertEqual(action["type"], "action.system")
        self.assertTrue(action["safe_mode"])

    def test_non_object_non_array_returns_safe_mode(self) -> None:
        """A plain string payload should trigger safe_mode."""
        payloads = ["just a string"]
        results = asyncio.run(_run_bridge_against(payloads, port=8773))
        self.assertEqual(len(results), 1)
        action = results[0]["action"]
        self.assertEqual(action["type"], "action.system")
        self.assertTrue(action["safe_mode"])

    def test_valid_payload_does_not_trigger_safe_mode(self) -> None:
        """A properly formed payload should NOT trigger safe_mode."""
        payloads = [[
            {
                "type": "sensor.visual",
                "frame_id": 1,
                "detected_objects": [],
                "camera_pose": {"x": 0, "y": 0, "z": 1.6},
            },
        ]]
        results = asyncio.run(_run_bridge_against(payloads, port=8774))
        self.assertEqual(len(results), 1)
        action = results[0]["action"]
        self.assertNotEqual(action.get("type"), "action.system")
        self.assertNotIn("error", results[0])

    def test_mixed_valid_and_invalid_in_batch(self) -> None:
        """A batch where one event is invalid should trigger safe_mode for the whole batch."""
        payloads = [[
            {
                "type": "sensor.visual",
                "frame_id": 1,
                "detected_objects": [],
                "camera_pose": {},
            },
            {
                "type": "sensor.tactile",
                # missing required fields
            },
        ]]
        results = asyncio.run(_run_bridge_against(payloads, port=8775))
        self.assertEqual(len(results), 1)
        action = results[0]["action"]
        self.assertEqual(action["type"], "action.system")
        self.assertTrue(action["safe_mode"])


if __name__ == "__main__":
    unittest.main()
