# Phase 2.5 — Homeostatic Body System

## Step 1: Foundation
- [x] Add `"body.state"` and `"body.assessment"` to `STANDARD_KINDS` in `messages.py`
- [x] Add `BodyStatePayload` and `BodyAssessmentPayload` pydantic models to `schemas.py`
- [x] Add `body.state` validator to `contracts.py` (SENSOR_MODEL_MAP)
- [x] Extend `IO_Module` to publish `body.state` as dedicated kind

## Step 2: Body Module
- [x] Create `src/agent/modules/body_module.py` with:
  - `HomeostaticDrives` dataclass (hunger, thirst, fatigue, stamina, pain, bladder_pressure, temperature_comfort, social_need, morale)
  - `BodyState` dataclass (health, stamina, injury_zones, temperature_exposure, is_sheltered, is_near_companion, movement_penalty)
  - `HomeostaticDriveEngine` (tick-based decay/recovery logic)
  - `Body_Module` (AgentModule) — reads body.state, updates drives, publishes body.assessment
- [x] Export from `modules/__init__.py`

## Step 3: Wire into Pipeline
- [x] Add `Body_Module` to `runtime.py` (between IO and sensory modules)
- [x] Extend `ValueEngine.assess()` to accept body assessment → need-specific value pressure
- [x] Extend `EmotionEngine.compute()` to accept body assessment → modulate emotion signals
- [x] Extend `ImaginationEngine.rollout()` to filter/rank by body constraints

## Step 4: New Action Types
- [x] Add `action.rest`, `action.consume`, `action.eliminate` to interface contract
- [x] Update `docs/UNREAL_INTERFACE_CONTRACT.md` with body.state spec and new actions

## Step 5: Testing & Integration
- [x] Update `run_dummy.py` with body.state events
- [x] Update `mock_unreal_server.py` with body.state events
- [x] Create `tests/test_body_module.py` (40 tests)
- [x] Run full test suite (179 tests pass)
- [x] Commit (82b5bda)
