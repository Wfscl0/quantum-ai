from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from checkmate_sim.wave_enumeration import (  # noqa: E402
    WaveEnumerationConfig,
    enumerate_from_state,
    enumerate_scenario_wave,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enumerate action sequences that clear one scenario wave."
    )
    parser.add_argument("scenario", type=Path, nargs="?")
    parser.add_argument("--wave", type=int, default=None, help="1-based wave number")
    parser.add_argument(
        "--start-state",
        type=Path,
        default=None,
        help="serialized env state (env.serialize()) to start from",
    )
    parser.add_argument(
        "--enemy-csv",
        type=Path,
        default=None,
        help="Enemy catalog CSV; defaults to <workspace>/enemy_data/...",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-actions", type=int, default=40)
    parser.add_argument("--max-nodes", type=int, default=20_000)
    parser.add_argument("--max-solutions", type=int, default=20)
    parser.add_argument("--include-moves", action="store_true")
    parser.add_argument("--allow-pass", action="store_true")
    parser.add_argument(
        "--rank-by",
        choices=("discovery", "shortest"),
        default="discovery",
        help="ordering only; the training model should judge solution quality",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()

    config = WaveEnumerationConfig(
        max_actions=args.max_actions,
        max_nodes=args.max_nodes,
        max_solutions=args.max_solutions,
        include_moves=args.include_moves,
        allow_pass=args.allow_pass,
        rank_by=args.rank_by,
    )
    result = None
    if args.start_state is not None:
        state = json.loads(args.start_state.read_text(encoding="utf-8"))
        result = enumerate_from_state(state, config)
        source = str(args.start_state)
    else:
        if args.scenario is None or args.wave is None:
            parser.error("scenario and --wave are required without --start-state")
        result = enumerate_scenario_wave(
            args.scenario,
            args.wave,
            seed=args.seed,
            enemy_csv=args.enemy_csv,
            config=config,
        )
        source = str(args.scenario)
    payload = result.to_dict()
    payload["wave"] = result.wave_index + 1
    payload["source"] = source
    text = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2 if args.pretty else None,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "wave": result.wave_index + 1,
                    "solutions": len(result.solutions),
                    "expanded_nodes": result.expanded_nodes,
                    "elapsed_seconds": round(result.elapsed_seconds, 3),
                },
                ensure_ascii=False,
            )
        )
    else:
        print(text)


if __name__ == "__main__":
    main()
