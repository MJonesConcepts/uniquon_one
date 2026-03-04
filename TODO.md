# Testing TODO — Remaining Coverage Areas

- [x] 1. `tests/test_bridge_invalid_payload.py` — Invalid payload over WebSocket → safe_mode response
- [x] 2. `tests/test_contracts_edge_cases.py` — Edge cases per sensor type (missing optional fields, empty arrays, zero values, wrong types)
- [x] 3. `tests/test_world_state_ingestion.py` — world.state parsing + ActiveMemory world_model merge
- [x] 4. `tests/test_protocol_edge_cases.py` — No challenges, all modules challenge, exactly one commit, no double challenge
- [x] 5. `tests/test_bridge_stress.py` — Rapid sequential ticks, connection drop simulation
- [x] 6. Run all tests and verify — **82 tests, all OK (44.15s)**
- [ ] 7. Commit
