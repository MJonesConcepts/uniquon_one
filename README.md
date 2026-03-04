# Unified Cognitive Agent (Unreal + Python)

This repository contains a Python cognitive layer for a unified Agent embodied in Unreal Engine.

## Scope

- Unreal Engine is the environment simulation and action executor.
- Python is the cognitive system.
- Internal communication uses a blackboard event/state architecture.
- Decision-making follows a single-pass sovereign protocol.

## Current Stage

**Phase 1** scaffold (complete):

- Blackboard core
- Canonical module skeletons
- Single-pass decision flow
- Value and emotion subcomponents
- Internal imagination/world-model stub
- Dummy environment loop for local testing
- WebSocket harness with mock Unreal server
- Strict Unreal payload contract validation

**Phase 2** (complete):

- **2.1 world.state ingestion** — IO_Module publishes world.state as dedicated kind; WorldModel merges entities, positions, velocities, tags, environmental_flags; ActiveMemory reads both claim.observation and world.state from blackboard
- **2.2 Pydantic models** — `src/agent/schemas.py` with typed models for all sensor payloads, internal payloads, and envelopes; contracts.py refactored to use pydantic validation; kind validation in make_envelope()
- **2.3 JSONL trace logging** — `src/agent/trace.py` with TickTracer; per-tick traces (window_id, timestamp, draft, challenges, commit, latency_ms, event_count) written to JSONL; wired into runtime via optional constructor arg

## Quick Start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.agent.run_dummy
```

## WebSocket Harness (Mock Unreal + Agent Bridge)

```powershell
python -m src.agent.io.ws_harness
```

This starts a local mock Unreal WebSocket server, streams sensor packets, and prints action commands committed by the Agent.

## Tests

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

## Layout

- `src/agent/blackboard.py` - envelope and event bus
- `src/agent/messages.py` - message kinds and envelope helpers
- `src/agent/schemas.py` - pydantic models for all payloads and envelopes
- `src/agent/trace.py` - per-tick JSONL trace logger
- `src/agent/modules/` - canonical modules
- `src/agent/runtime.py` - per-tick execution flow (with optional tracer)
- `src/agent/run_dummy.py` - dummy environment simulator
- `src/agent/io/ws_bridge.py` - Unreal bridge contract (WebSocket)
- `src/agent/io/contracts.py` - strict Unreal payload validation (pydantic-backed)
- `src/agent/io/mock_unreal_server.py` - mock Unreal WebSocket server
- `src/agent/io/ws_harness.py` - end-to-end harness runner
- `docs/UNREAL_INTERFACE_CONTRACT.md` - concrete Unreal JSON schema examples
- `TODO.md` - Phase 2 implementation checklist
