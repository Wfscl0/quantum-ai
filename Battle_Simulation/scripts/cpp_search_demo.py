"""Small smoke test and benchmark for the C++17 CHECKMATE search core.

Run from Battle_Simulation:

    python scripts/cpp_search_demo.py
    python scripts/cpp_search_demo.py --benchmark

The first call to the C++ bridge auto-compiles cpp_core/c_api.cpp through
cffi/g++.  The generated library lives in cpp_core/build/ and is not tracked.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from checkmate_sim.cpp_engine import (  # noqa: E402
    build_scenario_context,
    make_search_config,
    run_bfs_ablation_cpp,
    run_episode_cpp,
    search_best_action_cpp,
)
from checkmate_sim.env import CheckmateBattleEnv  # noqa: E402
from checkmate_sim.scenario_yaml import load_training_scenario  # noqa: E402


def load_problem(
    scenario: Path,
    enemy_csv: Path,
    seed: int,
) -> tuple[CheckmateBattleEnv, object]:
    battle, metadata = load_training_scenario(scenario, enemy_csv=enemy_csv)
    env = CheckmateBattleEnv()
    env.reset(battle, seed=seed, config=metadata["battle_config"])
    bundle = build_scenario_context(battle, metadata["battle_config"])
    return env, bundle


def run_search(args: argparse.Namespace) -> None:
    env, bundle = load_problem(args.scenario, args.enemy_csv, args.seed)
    cfg = make_search_config(
        max_depth=args.max_depth,
        node_cap=args.node_cap,
        layer_beam=args.layer_beam,
        num_crisis_worlds=args.crisis_worlds,
        num_threads=args.threads,
    )
    action, info = search_best_action_cpp(env, bundle, cfg, step_seed=args.seed)
    roots = sorted(
        info.get("root_actions", []),
        key=lambda item: float(item.get("score", 0.0)),
        reverse=True,
    )[:5]
    print(
        json.dumps(
            {
                "scenario": str(args.scenario),
                "seed": args.seed,
                "best_action": action,
                "best_score": info["best_score"],
                "nodes_expanded": info["nodes_expanded"],
                "reached_depth": info["reached_depth"],
                "frontier_size": info["frontier_size"],
                "used_crisis_cvar": info["used_crisis_cvar"],
                "top_root_actions": roots,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def run_benchmark(args: argparse.Namespace) -> None:
    env, bundle = load_problem(args.scenario, args.enemy_csv, args.seed)
    bfs_cfg = make_search_config(
        max_depth=6,
        node_cap=50_000,
        layer_beam=0,
        num_threads=args.threads,
        pareto_exact_enemy=False,
    )
    ablation = run_bfs_ablation_cpp(env, bundle, bfs_cfg)

    episode_cfg = make_search_config(
        max_depth=4,
        node_cap=4_000,
        layer_beam=32,
        num_crisis_worlds=4,
        num_threads=args.threads,
    )
    episode = run_episode_cpp(
        bundle,
        episode_cfg,
        seed=args.seed,
        max_steps=120,
    )
    print(
        json.dumps(
            {
                "scenario": str(args.scenario),
                "seed": args.seed,
                "bfs_ablation": ablation,
                "native_episode": episode,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        type=Path,
        default=WORKSPACE / "wave_data/scenarios/ascension_4.yaml",
    )
    parser.add_argument(
        "--enemy-csv",
        type=Path,
        default=WORKSPACE / "enemy_data/quantum_protocol_enemy_cards_sim.csv",
    )
    parser.add_argument("--seed", type=int, default=777001)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--node-cap", type=int, default=8_000)
    parser.add_argument("--layer-beam", type=int, default=64)
    parser.add_argument("--crisis-worlds", type=int, default=6)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    if args.benchmark:
        run_benchmark(args)
    else:
        run_search(args)


if __name__ == "__main__":
    main()
