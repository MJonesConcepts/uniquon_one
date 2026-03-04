"""Tests for per-tick JSONL trace logging."""

import json
import os
import tempfile
import unittest

from src.agent.trace import TickTrace, TickTracer, TickTimer
from src.agent.runtime import UnifiedAgentRuntime


class TestTickTrace(unittest.TestCase):
    def test_to_dict_has_all_fields(self) -> None:
        trace = TickTrace(
            window_id=1,
            timestamp="2025-01-01T00:00:00Z",
            draft_action={"type": "action.look", "target": "forward"},
            challenges=[{"source": "Tactile_Module", "reason": "high force"}],
            committed_action={"type": "action.move", "direction": "backward"},
            latency_ms=1.234,
            event_count=12,
        )
        d = trace.to_dict()
        self.assertEqual(d["window_id"], 1)
        self.assertEqual(d["timestamp"], "2025-01-01T00:00:00Z")
        self.assertEqual(d["draft_action"]["type"], "action.look")
        self.assertEqual(d["challenge_count"], 1)
        self.assertEqual(len(d["challenges"]), 1)
        self.assertEqual(d["committed_action"]["type"], "action.move")
        self.assertEqual(d["latency_ms"], 1.234)
        self.assertEqual(d["event_count"], 12)

    def test_to_dict_rounds_latency(self) -> None:
        trace = TickTrace(
            window_id=1,
            timestamp="t",
            draft_action={},
            challenges=[],
            committed_action={},
            latency_ms=1.23456789,
            event_count=0,
        )
        d = trace.to_dict()
        self.assertEqual(d["latency_ms"], 1.235)


class TestTickTimer(unittest.TestCase):
    def test_elapsed_is_positive(self) -> None:
        with TickTimer() as timer:
            total = sum(range(1000))  # small work
        self.assertGreater(timer.elapsed_ms, 0.0)

    def test_elapsed_is_float(self) -> None:
        with TickTimer() as timer:
            pass
        self.assertIsInstance(timer.elapsed_ms, float)


class TestTickTracer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.trace_path = os.path.join(self.tmpdir, "test_trace.jsonl")

    def tearDown(self) -> None:
        if os.path.exists(self.trace_path):
            os.remove(self.trace_path)
        os.rmdir(self.tmpdir)

    def _make_trace(self, window_id: int = 1) -> TickTrace:
        return TickTrace(
            window_id=window_id,
            timestamp="2025-01-01T00:00:00Z",
            draft_action={"type": "action.look"},
            challenges=[],
            committed_action={"type": "action.move"},
            latency_ms=0.5,
            event_count=5,
        )

    def test_writes_jsonl_file(self) -> None:
        tracer = TickTracer(output_path=self.trace_path)
        tracer.log_tick(self._make_trace(1))
        tracer.log_tick(self._make_trace(2))
        tracer.close()

        with open(self.trace_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        self.assertEqual(len(lines), 2)

        line1 = json.loads(lines[0])
        self.assertEqual(line1["window_id"], 1)
        line2 = json.loads(lines[1])
        self.assertEqual(line2["window_id"], 2)

    def test_each_line_is_valid_json(self) -> None:
        tracer = TickTracer(output_path=self.trace_path)
        for i in range(5):
            tracer.log_tick(self._make_trace(i + 1))
        tracer.close()

        with open(self.trace_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                self.assertIn("window_id", data)
                self.assertIn("timestamp", data)
                self.assertIn("draft_action", data)
                self.assertIn("challenge_count", data)
                self.assertIn("committed_action", data)
                self.assertIn("latency_ms", data)
                self.assertIn("event_count", data)

    def test_traces_property(self) -> None:
        tracer = TickTracer(output_path=self.trace_path)
        tracer.log_tick(self._make_trace(1))
        tracer.log_tick(self._make_trace(2))
        self.assertEqual(len(tracer.traces), 2)
        self.assertEqual(tracer.traces[0].window_id, 1)
        tracer.close()

    def test_creates_directory_if_missing(self) -> None:
        nested_path = os.path.join(self.tmpdir, "sub", "dir", "trace.jsonl")
        tracer = TickTracer(output_path=nested_path)
        tracer.log_tick(self._make_trace(1))
        tracer.close()
        self.assertTrue(os.path.exists(nested_path))
        # Cleanup
        os.remove(nested_path)
        os.rmdir(os.path.join(self.tmpdir, "sub", "dir"))
        os.rmdir(os.path.join(self.tmpdir, "sub"))


class TestRuntimeWithTracer(unittest.TestCase):
    """Integration: runtime produces trace entries when tracer is configured."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.trace_path = os.path.join(self.tmpdir, "runtime_trace.jsonl")

    def tearDown(self) -> None:
        if os.path.exists(self.trace_path):
            os.remove(self.trace_path)
        os.rmdir(self.tmpdir)

    def _basic_events(self) -> list:
        return [
            {"type": "sensor.visual", "frame_id": 1, "detected_objects": [], "camera_pose": {}},
            {"type": "sensor.audio", "sound_events": [], "speech_text": "all clear"},
            {"type": "sensor.tactile", "collision_events": [], "contact_force": 0.2, "material_tags": []},
            {"type": "sensor.olfactory", "gas_type": "none", "concentration": 0.0, "threshold_flags": []},
        ]

    def test_runtime_logs_traces(self) -> None:
        tracer = TickTracer(output_path=self.trace_path)
        runtime = UnifiedAgentRuntime(tracer=tracer)
        for _ in range(3):
            runtime.tick(self._basic_events())
        tracer.close()

        with open(self.trace_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        self.assertEqual(len(lines), 3)

        for i, line in enumerate(lines, start=1):
            data = json.loads(line)
            self.assertEqual(data["window_id"], i)
            self.assertGreater(data["latency_ms"], 0.0)
            self.assertIn("draft_action", data)
            self.assertIn("committed_action", data)

    def test_runtime_without_tracer_still_works(self) -> None:
        runtime = UnifiedAgentRuntime()  # no tracer
        result = runtime.tick(self._basic_events())
        self.assertEqual(result.window_id, 1)

    def test_trace_captures_challenges(self) -> None:
        tracer = TickTracer(output_path=self.trace_path)
        runtime = UnifiedAgentRuntime(tracer=tracer)
        # High contact force triggers tactile challenge
        events = [
            {"type": "sensor.visual", "frame_id": 1, "detected_objects": [], "camera_pose": {}},
            {"type": "sensor.audio", "sound_events": [], "speech_text": "all clear"},
            {"type": "sensor.tactile", "collision_events": ["bump"], "contact_force": 0.9, "material_tags": []},
            {"type": "sensor.olfactory", "gas_type": "none", "concentration": 0.0, "threshold_flags": []},
        ]
        runtime.tick(events)
        tracer.close()

        with open(self.trace_path, "r", encoding="utf-8") as f:
            data = json.loads(f.readline())
        self.assertGreater(data["challenge_count"], 0)
        self.assertTrue(
            any(c["source"] == "Tactile_Module" for c in data["challenges"])
        )


if __name__ == "__main__":
    unittest.main()
