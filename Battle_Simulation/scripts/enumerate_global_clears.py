from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from checkmate_sim.global_search import (  # noqa: E402
    GlobalSearchConfig,
    search_global_clears,
    search_global_clears_by_wave,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Beam-search complete clears for one or more scenarios."
    )
    parser.add_argument("scenarios", type=Path, nargs="+")
    parser.add_argument("--enemy-csv", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--beam-width", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=600)
    parser.add_argument("--max-nodes", type=int, default=500_000)
    parser.add_argument("--max-solutions", type=int, default=20)
    parser.add_argument("--time-limit", type=float, default=900.0)
    parser.add_argument("--restarts", type=int, default=None)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, os.cpu_count() or 4)),
        help="parallel restart processes (CPU cores)",
    )
    parser.add_argument(
        "--strategy",
        choices=("action", "wave"),
        default="action",
        help="action-level beam or per-wave solution composition",
    )
    parser.add_argument("--random-jitter", type=float, default=0.0)
    parser.add_argument("--own-hp-weight", type=float, default=1.0)
    parser.add_argument("--boss-burst-weight", type=float, default=80.0)
    parser.add_argument("--boss-lethal-bonus", type=float, default=25_000.0)
    parser.add_argument("--include-moves", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()

    config = GlobalSearchConfig(
        beam_width=args.beam_width,
        max_depth=args.max_depth,
        max_nodes=args.max_nodes,
        max_solutions=args.max_solutions,
        time_limit_seconds=args.time_limit,
        restarts=(
            args.restarts
            if args.restarts is not None
            else max(1, args.workers)
        ),
        workers=args.workers,
        random_jitter=args.random_jitter,
        include_moves=args.include_moves,
        own_hp_weight=args.own_hp_weight,
        boss_burst_weight=args.boss_burst_weight,
        boss_lethal_bonus=args.boss_lethal_bonus,
    )
    payload = {"results": []}
    for scenario in args.scenarios:
        search = (
            search_global_clears_by_wave
            if args.strategy == "wave"
            else search_global_clears
        )
        result = search(
            scenario,
            config,
            seed=args.seed,
            enemy_csv=args.enemy_csv,
        )
        payload["results"].append(result.to_dict())
        print(
            json.dumps(
                {
                    "scenario": str(scenario),
                    "clears": len(result.clears),
                    "best_wave": result.best_wave,
                    "expanded_nodes": result.expanded_nodes,
                    "truncated": result.truncated,
                    "elapsed_seconds": round(result.elapsed_seconds, 2),
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )

    text = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2 if args.pretty else None,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(str(args.output))
    else:
        print(text)


if __name__ == "__main__":
    main()
