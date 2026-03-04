# Phase 2.1–2.3 Implementation TODO

## 2.1 — world.state ingestion
- [x] Add `"world.state"` to `STANDARD_KINDS` in `src/agent/messages.py`
- [x] Update `IO_Module` to publish world.state events as dedicated kind
- [x] Extend `WorldModel` with `merge_world_state()` for structured data (entities, positions, velocities, tags, environmental_flags)
- [x] Update `ActiveMemory_Module.process()` to read world.state events from blackboard
- [x] Add world.state events to `run_dummy.py`
- [x] Add world.state events to `mock_unreal_server.py`
- [x] Update/extend `tests/test_world_state_ingestion.py` (IO_Module publish, merge, multi-tick accumulation)

## 2.2 — Pydantic models
- [x] Add `pydantic>=2.0` to `requirements.txt` and install
- [x] Create `src/agent/schemas.py` with pydantic models for all payloads + envelope
- [x] Refactor `src/agent/io/contracts.py` to use pydantic sensor models
- [x] Wire kind validation into `make_envelope()` in `src/agent/messages.py`
- [x] Create `tests/test_schemas.py`
- [x] Verify all existing tests still pass

## 2.3 — Per-tick JSONL trace logging
- [x] Create `src/agent/trace.py` with `TickTracer`, `TickTrace`, `TickTimer`
- [x] Wire tracer into `src/agent/runtime.py` (optional, via constructor)
- [x] Add `traces/` to `.gitignore`
- [x] Create `tests/test_trace.py` (unit + integration with runtime)
- [x] Run dummy environment to verify trace output

## Final
- [x] Run full test suite — 139 tests OK
- [x] Run dummy environment — 10 ticks OK
- [x] Run WebSocket harness — 5/5 ticks OK
- [ ] Commit
