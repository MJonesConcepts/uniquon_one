# Unified Cognitive Agent (Unreal + Python)

This repository contains a Python cognitive layer for a unified Agent embodied in Unreal Engine.

## Scope

- Unreal Engine is the environment simulation and action executor.
- Python is the cognitive system.
- Internal communication uses a blackboard event/state architecture.
- Decision-making follows a single-pass sovereign protocol.

## Current Stage

Phase 1 scaffold:

- Blackboard core
- Canonical module skeletons
- Single-pass decision flow
- Value and emotion subcomponents
- Internal imagination/world-model stub
- Dummy environment loop for local testing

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
- `src/agent/modules/` - canonical modules
- `src/agent/runtime.py` - per-tick execution flow
- `src/agent/run_dummy.py` - dummy environment simulator
- `src/agent/io/ws_bridge.py` - Unreal bridge contract (WebSocket-ready stub)
- `src/agent/io/contracts.py` - strict Unreal payload validation
- `docs/UNREAL_INTERFACE_CONTRACT.md` - concrete Unreal JSON schema examples
