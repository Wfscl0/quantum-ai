# CHECKMATE Simulator

Pure-Python, deterministic, UI-less simulator for the CHECKMATE battle system in
*Quantum Protocol*, plus a C++17 search core exposed through cffi.

The simulator is the rule reference. The C++ engine mirrors the same rules for
high-throughput search; tests check step-level parity on deterministic paths and
zero-leakage invariants.

## Python API

```python
from checkmate_sim import CheckmateBattleEnv
from checkmate_sim.scenario_yaml import load_training_scenario

battle, metadata = load_training_scenario(
    "../wave_data/scenarios/ascension_4.yaml",
    enemy_csv="../enemy_data/quantum_protocol_enemy_cards_sim.csv",
)
env = CheckmateBattleEnv()
obs = env.reset(battle, seed=123, config=metadata["battle_config"])

actions = env.get_legal_actions()
obs, result = env.step(actions[0])

snapshot = env.serialize()
state_hash = env.get_state_hash()
clone = env.clone()
```

The top-level API also supports `GameState` / `Action` / `ActionType` for typed
legal actions. Illegal actions return `StepResult(legal=False)` without changing
state, logs, RNG state, or the state hash.

Key properties:

- deterministic combat rules, effect resolution and enemy reactions;
- full `serialize` / `deserialize` / `clone` / `replay`;
- SHA-256 `get_state_hash()`;
- canonical scenario YAML loading;
- enemy catalog loading and deterministic A4 level generation;
- Python-side reference search: wave enumeration, global beam search and route
  search.

The A4 generator in this snapshot retains the earlier empirical sector/route
tables used by the frozen 43/50 checkpoint. The later 2026-12-20 extraction of the
game's exact 7-group candidate pools (including the A0-A4 group mapping and Mine
conclusion) is documented in [docs/A4_CANDIDATE_POOLS.md](../docs/A4_CANDIDATE_POOLS.md);
it is reference data and does not retroactively change this snapshot's generator
or checkpoint.

## C++ solver

The C++17 implementation lives in [`cpp_core/`](cpp_core/):

| File | Role |
|---|---|
| `sim_types.hpp` | Flat POD state, scenario context, action/unit enums |
| `sim_engine.hpp` | Deterministic rule engine mirroring the Python simulator |
| `por_search.hpp` | Layer BFS/beam, POR, symmetry, Pareto, bitstate, CVaR and chance nodes |
| `tree_search.hpp` | Optional DFS + nogoods/backjump A/B baseline (not default) |
| `c_api.cpp` | C ABI consumed by cffi |
| `checkmate_sim/cpp_engine.py` | Auto-build, ABI checks, state sync and search wrapper |

First use builds `cpp_core/build/checkmate_cpp.dll` automatically with `g++`.
The build directory is ignored by git.

```python
from checkmate_sim.cpp_engine import (
    build_scenario_context,
    make_search_config,
    search_best_action_cpp,
)
from checkmate_sim.env import CheckmateBattleEnv
from checkmate_sim.scenario_yaml import load_training_scenario

battle, metadata = load_training_scenario(
    "../wave_data/scenarios/ascension_4.yaml",
    enemy_csv="../enemy_data/quantum_protocol_enemy_cards_sim.csv",
)
env = CheckmateBattleEnv()
env.reset(battle, seed=777001, config=metadata["battle_config"])
bundle = build_scenario_context(battle, metadata["battle_config"])

cfg = make_search_config(
    max_depth=4,
    node_cap=8000,
    layer_beam=64,
    num_crisis_worlds=6,
    num_threads=4,
)
action, info = search_best_action_cpp(env, bundle, cfg, step_seed=12345)
print(action, info["best_score"], info["nodes_expanded"])
```

For a runnable example:

```powershell
python scripts/cpp_search_demo.py
python scripts/cpp_search_demo.py --benchmark
```

## Tests

```powershell
python -m pip install -e ".[test]"
python -m pytest -q
```

The current curated suite contains 280 tests, including 17 C++ core/alignment
tests. The full suite is not a quick unit-test suite; see the repository
[REPRODUCTION.md](../REPRODUCTION.md) for timings and the 50-map checkpoint
command.

## Included search tools

- `scripts/enumerate_wave_clears.py` — enumerate action sequences that clear one
  wave (Python reference implementation).
- `scripts/enumerate_global_clears.py` — action-level or wave-level beam search
  for a whole scenario (Python reference implementation).
- `scripts/play_greedy.py` — one-ply greedy baseline.
- `scripts/cpp_search_demo.py` — C++ bridge smoke test and benchmark.

## Scope

This snapshot contains the simulator, C++ action-search solver, core tests and
minimal scenario/enemy data. It intentionally omits the RL training stack,
Gymnasium adapter, AlphaZero/MCTS, route-value models, game images and raw
reverse-engineering data. See the top-level [README](../README.md) and
[NOTICE](../NOTICE.md).
