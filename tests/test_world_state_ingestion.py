"""Tests for world.state ingestion through the runtime and
ActiveMemory world_model merge behavior."""

from __future__ import annotations

import unittest

from src.agent.io.contracts import parse_unreal_message
from src.agent.modules.active_memory_module import ActiveMemory_Module, WorldModel
from src.agent.blackboard import Blackboard
from src.agent.runtime import UnifiedAgentRuntime


class TestWorldModelMerge(unittest.TestCase):
    """Unit tests for the WorldModel dataclass directly."""

    def test_entities_merged_from_observations(self) -> None:
        wm = WorldModel()
        observations = [
            {"objects": [{"id": "crate_1", "name": "crate"}, {"id": "barrel_2", "name": "barrel"}]},
            {"objects": [{"id": "crate_1", "name": "crate_updated"}]},
        ]
        state = wm.update(observations)
        # crate_1 should be updated to latest
        self.assertEqual(state["entities"]["crate_1"]["name"], "crate_updated")
        self.assertIn("barrel_2", state["entities"])

    def test_hazards_accumulated_no_duplicates(self) -> None:
        wm = WorldModel()
        observations = [
            {"threshold_flags": ["toxic_gas", "high_temp"]},
            {"threshold_flags": ["toxic_gas", "radiation"]},
        ]
        state = wm.update(observations)
        self.assertEqual(len(state["hazards"]), 3)
        self.assertIn("toxic_gas", state["hazards"])
        self.assertIn("high_temp", state["hazards"])
        self.assertIn("radiation", state["hazards"])

    def test_empty_observations_no_change(self) -> None:
        wm = WorldModel()
        state = wm.update([])
        self.assertEqual(state["entities"], {})
        self.assertEqual(state["hazards"], [])

    def test_observations_without_objects_or_flags(self) -> None:
        wm = WorldModel()
        observations = [{"some_other_key": "value"}]
        state = wm.update(observations)
        self.assertEqual(state["entities"], {})
        self.assertEqual(state["hazards"], [])


class TestActiveMemoryWorldStateIntegration(unittest.TestCase):
    """Tests that ActiveMemory_Module correctly updates blackboard world_model state."""

    def test_world_model_state_set_on_blackboard(self) -> None:
        module = ActiveMemory_Module()
        bb = Blackboard()
        # Simulate some claim.observation already on blackboard
        from src.agent.messages import make_envelope
        bb.publish(make_envelope(
            window_id=1,
            source="Visual_Module",
            kind="claim.observation",
            payload={"objects": [{"id": "obj_a", "name": "rock"}]},
            confidence=0.9,
            priority=8,
        ))
        module.process(bb, 1, [])
        world_state = bb.get_state("world_model")
        self.assertIsNotNone(world_state)
        self.assertIn("obj_a", world_state["entities"])

    def test_hazards_propagate_to_blackboard(self) -> None:
        module = ActiveMemory_Module()
        bb = Blackboard()
        from src.agent.messages import make_envelope
        bb.publish(make_envelope(
            window_id=1,
            source="Olfactory_Module",
            kind="claim.observation",
            payload={"threshold_flags": ["methane_leak"]},
            confidence=0.85,
            priority=7,
        ))
        module.process(bb, 1, [])
        world_state = bb.get_state("world_model")
        self.assertIn("methane_leak", world_state["hazards"])

    def test_multiple_ticks_accumulate_entities(self) -> None:
        module = ActiveMemory_Module()
        bb = Blackboard()
        from src.agent.messages import make_envelope
        bb.publish(make_envelope(
            window_id=1,
            source="Visual_Module",
            kind="claim.observation",
            payload={"objects": [{"id": "obj_1", "name": "tree"}]},
            confidence=0.9,
            priority=8,
        ))
        module.process(bb, 1, [])

        bb.publish(make_envelope(
            window_id=2,
            source="Visual_Module",
            kind="claim.observation",
            payload={"objects": [{"id": "obj_2", "name": "rock"}]},
            confidence=0.9,
            priority=8,
        ))
        module.process(bb, 2, [])

        world_state = bb.get_state("world_model")
        self.assertIn("obj_1", world_state["entities"])
        self.assertIn("obj_2", world_state["entities"])


class TestWorldStateContractValidation(unittest.TestCase):
    """Tests that world.state events are properly validated by contracts."""

    def test_valid_world_state_parses(self) -> None:
        event = {
            "type": "world.state",
            "entities": [{"id": "e1", "type": "npc"}],
            "positions": {"e1": {"x": 1.0, "y": 2.0, "z": 0.0}},
            "velocities": {"e1": {"vx": 0.0, "vy": 0.0, "vz": 0.0}},
            "tags": {"e1": ["friendly"]},
            "environmental_flags": ["clear_sky"],
        }
        result = parse_unreal_message(event)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["type"], "world.state")

    def test_malformed_entities_not_list(self) -> None:
        event = {
            "type": "world.state",
            "entities": {"e1": "npc"},  # should be list
            "positions": {},
            "velocities": {},
            "tags": {},
            "environmental_flags": [],
        }
        with self.assertRaises(ValueError) as ctx:
            parse_unreal_message(event)
        self.assertIn("entities", str(ctx.exception))

    def test_malformed_positions_not_dict(self) -> None:
        event = {
            "type": "world.state",
            "entities": [],
            "positions": [1, 2, 3],  # should be dict
            "velocities": {},
            "tags": {},
            "environmental_flags": [],
        }
        with self.assertRaises(ValueError) as ctx:
            parse_unreal_message(event)
        self.assertIn("positions", str(ctx.exception))

    def test_malformed_environmental_flags_not_list(self) -> None:
        event = {
            "type": "world.state",
            "entities": [],
            "positions": {},
            "velocities": {},
            "tags": {},
            "environmental_flags": "clear",  # should be list
        }
        with self.assertRaises(ValueError) as ctx:
            parse_unreal_message(event)
        self.assertIn("environmental_flags", str(ctx.exception))


class TestWorldModelMergeWorldState(unittest.TestCase):
    """Tests for WorldModel.merge_world_state() — structured world.state payloads."""

    def test_merge_entities(self) -> None:
        wm = WorldModel()
        ws = [{
            "entities": [{"id": "e1", "kind": "npc"}, {"id": "e2", "kind": "item"}],
            "positions": {},
            "velocities": {},
            "tags": {},
            "environmental_flags": [],
        }]
        state = wm.merge_world_state(ws)
        self.assertIn("e1", state["entities"])
        self.assertIn("e2", state["entities"])
        self.assertEqual(state["entities"]["e1"]["kind"], "npc")

    def test_merge_positions_and_velocities(self) -> None:
        wm = WorldModel()
        ws = [{
            "entities": [{"id": "e1"}],
            "positions": {"e1": {"x": 1.0, "y": 2.0, "z": 0.0}},
            "velocities": {"e1": {"x": 0.5, "y": 0.0, "z": 0.0}},
            "tags": {},
            "environmental_flags": [],
        }]
        state = wm.merge_world_state(ws)
        self.assertEqual(state["positions"]["e1"]["x"], 1.0)
        self.assertEqual(state["velocities"]["e1"]["x"], 0.5)

    def test_merge_tags(self) -> None:
        wm = WorldModel()
        ws = [{
            "entities": [],
            "positions": {},
            "velocities": {},
            "tags": {"e1": ["friendly", "npc"]},
            "environmental_flags": [],
        }]
        state = wm.merge_world_state(ws)
        self.assertEqual(state["tags"]["e1"], ["friendly", "npc"])

    def test_merge_environmental_flags_deduplicated(self) -> None:
        wm = WorldModel()
        ws1 = [{
            "entities": [],
            "positions": {},
            "velocities": {},
            "tags": {},
            "environmental_flags": ["fog", "rain"],
        }]
        ws2 = [{
            "entities": [],
            "positions": {},
            "velocities": {},
            "tags": {},
            "environmental_flags": ["fog", "snow"],
        }]
        wm.merge_world_state(ws1)
        state = wm.merge_world_state(ws2)
        self.assertEqual(len(state["environmental_flags"]), 3)
        self.assertIn("fog", state["environmental_flags"])
        self.assertIn("rain", state["environmental_flags"])
        self.assertIn("snow", state["environmental_flags"])

    def test_environmental_flags_also_added_to_hazards(self) -> None:
        wm = WorldModel()
        ws = [{
            "entities": [],
            "positions": {},
            "velocities": {},
            "tags": {},
            "environmental_flags": ["toxic_zone"],
        }]
        state = wm.merge_world_state(ws)
        self.assertIn("toxic_zone", state["hazards"])

    def test_merge_updates_existing_entity(self) -> None:
        wm = WorldModel()
        ws1 = [{"entities": [{"id": "e1", "health": 100}], "positions": {}, "velocities": {}, "tags": {}, "environmental_flags": []}]
        ws2 = [{"entities": [{"id": "e1", "health": 50}], "positions": {}, "velocities": {}, "tags": {}, "environmental_flags": []}]
        wm.merge_world_state(ws1)
        state = wm.merge_world_state(ws2)
        self.assertEqual(state["entities"]["e1"]["health"], 50)

    def test_empty_world_state(self) -> None:
        wm = WorldModel()
        state = wm.merge_world_state([{
            "entities": [],
            "positions": {},
            "velocities": {},
            "tags": {},
            "environmental_flags": [],
        }])
        self.assertEqual(state["entities"], {})
        self.assertEqual(state["positions"], {})

    def test_snapshot_includes_all_fields(self) -> None:
        wm = WorldModel()
        state = wm.merge_world_state([{
            "entities": [{"id": "e1"}],
            "positions": {"e1": {"x": 0}},
            "velocities": {"e1": {"vx": 0}},
            "tags": {"e1": ["a"]},
            "environmental_flags": ["flag1"],
        }])
        for key in ("entities", "hazards", "positions", "velocities", "tags", "environmental_flags"):
            self.assertIn(key, state)


class TestIOModuleWorldStatePublish(unittest.TestCase):
    """Tests that IO_Module publishes world.state events under dedicated kind."""

    def test_world_state_published_as_dedicated_kind(self) -> None:
        from src.agent.modules.io_module import IO_Module
        from src.agent.messages import make_envelope
        io = IO_Module()
        bb = Blackboard()
        events = [{
            "type": "world.state",
            "entities": [{"id": "e1"}],
            "positions": {},
            "velocities": {},
            "tags": {},
            "environmental_flags": [],
        }]
        io.process(bb, 1, events)
        # Should have both sensor.raw and world.state
        raw_events = bb.events(1, kind="sensor.raw")
        ws_events = bb.events(1, kind="world.state")
        self.assertEqual(len(raw_events), 1)
        self.assertEqual(len(ws_events), 1)
        self.assertEqual(ws_events[0].payload["type"], "world.state")

    def test_non_world_state_not_published_as_world_state_kind(self) -> None:
        from src.agent.modules.io_module import IO_Module
        io = IO_Module()
        bb = Blackboard()
        events = [{"type": "sensor.visual", "frame_id": 1, "detected_objects": [], "camera_pose": {}}]
        io.process(bb, 1, events)
        ws_events = bb.events(1, kind="world.state")
        self.assertEqual(len(ws_events), 0)


class TestRuntimeWorldStateTickFlow(unittest.TestCase):
    """End-to-end: runtime tick with world.state event updates world_model."""

    def test_tick_with_world_state_updates_model(self) -> None:
        runtime = UnifiedAgentRuntime()
        events = [
            {
                "type": "sensor.visual",
                "frame_id": 1,
                "detected_objects": [{"id": "npc_1", "name": "guard"}],
                "camera_pose": {"x": 0, "y": 0, "z": 1.6},
            },
            {
                "type": "sensor.olfactory",
                "gas_type": "smoke",
                "concentration": 0.8,
                "threshold_flags": ["smoke_warning"],
            },
        ]
        result = runtime.tick(events)
        world_state = runtime.blackboard.get_state("world_model")
        self.assertIsNotNone(world_state)
        self.assertIn("npc_1", world_state["entities"])
        self.assertIn("smoke_warning", world_state["hazards"])

    def test_tick_with_world_state_event_merges_entities(self) -> None:
        runtime = UnifiedAgentRuntime()
        events = [
            {"type": "sensor.visual", "frame_id": 1, "detected_objects": [], "camera_pose": {}},
            {"type": "sensor.audio", "sound_events": []},
            {"type": "sensor.tactile", "collision_events": [], "contact_force": 0.1, "material_tags": []},
            {"type": "sensor.olfactory", "gas_type": "none", "concentration": 0.0, "threshold_flags": []},
            {
                "type": "world.state",
                "entities": [{"id": "npc_42", "kind": "guard"}],
                "positions": {"npc_42": {"x": 10.0, "y": 5.0, "z": 0.0}},
                "velocities": {"npc_42": {"x": 0.0, "y": 0.0, "z": 0.0}},
                "tags": {"npc_42": ["hostile"]},
                "environmental_flags": ["low_visibility"],
            },
        ]
        runtime.tick(events)
        world_state = runtime.blackboard.get_state("world_model")
        self.assertIn("npc_42", world_state["entities"])
        self.assertEqual(world_state["positions"]["npc_42"]["x"], 10.0)
        self.assertIn("low_visibility", world_state["environmental_flags"])
        self.assertIn("low_visibility", world_state["hazards"])

    def test_multi_tick_world_state_accumulates(self) -> None:
        runtime = UnifiedAgentRuntime()
        base = [
            {"type": "sensor.visual", "frame_id": 1, "detected_objects": [], "camera_pose": {}},
            {"type": "sensor.audio", "sound_events": []},
            {"type": "sensor.tactile", "collision_events": [], "contact_force": 0.1, "material_tags": []},
            {"type": "sensor.olfactory", "gas_type": "none", "concentration": 0.0, "threshold_flags": []},
        ]
        ws1 = {
            "type": "world.state",
            "entities": [{"id": "e1", "kind": "npc"}],
            "positions": {"e1": {"x": 1.0}},
            "velocities": {},
            "tags": {},
            "environmental_flags": [],
        }
        ws2 = {
            "type": "world.state",
            "entities": [{"id": "e2", "kind": "item"}],
            "positions": {"e2": {"x": 5.0}},
            "velocities": {},
            "tags": {},
            "environmental_flags": ["rain"],
        }
        runtime.tick(base + [ws1])
        runtime.tick(base + [ws2])
        world_state = runtime.blackboard.get_state("world_model")
        self.assertIn("e1", world_state["entities"])
        self.assertIn("e2", world_state["entities"])
        self.assertIn("rain", world_state["environmental_flags"])


if __name__ == "__main__":
    unittest.main()
