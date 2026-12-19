"""Evaluate a true-A4 route policy and one C++ search configuration.

Self-contained final runner for the route-value policy: route choices come from
a route pkl (or an explicit choices JSON for controlled comparisons), future
stages are placeholders, and the C++ action search sees only allowed state.
The default route pkl is the frozen mean-outcome model in this directory.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
sys.path.insert(0, str(WORKSPACE / "Battle_Simulation"))
sys.path.insert(0, str(HERE))

from checkmate_sim.a4_generation import A4GenerationConfig  # noqa: E402
from checkmate_sim.a4_route_options import generate_a4_route_options, materialize_a4_level  # noqa: E402
from checkmate_sim.cpp_engine import (  # noqa: E402
    build_scenario_context,
    load_cpp_lib,
    make_search_config,
    search_best_action_cpp,
)
from checkmate_sim.enemy_data import load_enemy_csv  # noqa: E402
from checkmate_sim.env import CheckmateBattleEnv  # noqa: E402
from route_features import route_choices_from_pack  # noqa: E402
from true_a4_utils import PLACEHOLDER_SEED, build_search_level, draw_seeds  # noqa: E402

ENEMY_CSV = WORKSPACE / "enemy_data/quantum_protocol_enemy_cards_sim.csv"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_one(job: dict[str, Any]) -> dict[str, Any]:
    load_cpp_lib()
    seed = int(job["seed"])
    catalog = load_enemy_csv(str(ENEMY_CSV))
    option_level = generate_a4_route_options(catalog, A4GenerationConfig(seed=seed))
    choices = job.get("route_choices")
    if choices is None:
        pack = pickle.load(open(job["route_policy_pkl"], "rb"))
        choices = route_choices_from_pack(
            pack, option_level, banned_enemies=set(job.get("ban_enemies") or [])
        )
    level = materialize_a4_level(catalog, option_level, choices)
    placeholder_options = generate_a4_route_options(catalog, A4GenerationConfig(seed=PLACEHOLDER_SEED))
    placeholder = materialize_a4_level(catalog, placeholder_options, [0, 0, 0])

    env = CheckmateBattleEnv()
    env.reset(level, seed=seed, config=None)
    weights = None
    if job.get("weights_json"):
        weights = json.loads(Path(job["weights_json"]).read_text(encoding="utf-8"))
    selected_config = "custom"
    selector_p = None
    if job.get("selector_pkl"):
        selector = pickle.load(open(job["selector_pkl"], "rb"))
        hand_types = list(selector["hand_types"])
        hand = np.zeros(len(hand_types), dtype=np.float32)
        for card in env.state.hand:
            if card.def_id in hand_types:
                hand[hand_types.index(card.def_id)] += 1.0
        if selector["features"] == "hand":
            features = hand[None, :]
        elif selector["features"] in (
            "hand+chosen_boss+chosen_profile",
            "hand+chosen_boss+chosen_profile+w1_ids",
        ):
            chosen = option_level["route_options"][0][int(choices[0])]
            boss = np.zeros(len(selector["boss_ids"]), dtype=np.float32)
            if chosen["route"]["boss_id"] in selector["boss_ids"]:
                boss[selector["boss_ids"].index(chosen["route"]["boss_id"])] = 1.0
            profile = np.zeros(len(selector["profiles"]), dtype=np.float32)
            if chosen["route"]["route_profile"] in selector["profiles"]:
                profile[selector["profiles"].index(chosen["route"]["route_profile"])] = 1.0
            if selector["features"].endswith("+w1_ids"):
                w1 = np.zeros(len(selector["w1_ids"]), dtype=np.float32)
                for row in env.state.enemy_board:
                    for unit in row:
                        if unit is not None and unit.def_id in selector["w1_ids"]:
                            w1[selector["w1_ids"].index(unit.def_id)] += 1.0
                features = np.concatenate([hand, boss, profile, w1])[None, :]
            else:
                features = np.concatenate([hand, boss, profile])[None, :]
        else:
            raise ValueError("unknown selector feature set: " + str(selector["features"]))
        if hasattr(selector["model"], "predict_proba"):
            selector_p = float(selector["model"].predict_proba(features)[:, 1][0])
        else:
            selector_p = float(selector["model"].predict(features)[0])
        if selector.get("default_config") == "v5on":
            selected_config = "v5off" if selector_p > float(selector["threshold"]) else "v5on"
        else:
            selected_config = "v5on" if selector_p > float(selector["threshold"]) else "v5off"
        use_on = selected_config == "v5on"
    else:
        use_on = bool(job["bitstate"])
    if job.get("selector_pkl"):
        bitstate_flag = sleep_flag = symmetry_flag = use_on
    else:
        bitstate_flag = bool(job["bitstate"])
        sleep_flag = bool(job["sleep"])
        symmetry_flag = bool(job["symmetry"])
    common = dict(
        max_depth=0,
        node_cap=int(job["node_cap"]),
        layer_beam=int(job["layer_beam"]),
        num_crisis_worlds=int(job.get("num_crisis_worlds", 12)),
        crisis_post_depth=3,
        num_threads=int(job["omp_threads"]),
        enable_crisis_cvar=True,
        enable_star1=True,
        stop_at_wave_clear=True,
        enable_enemy_chance_tree=bool(job.get("chance_tree", True)),
        use_nogoods=True,
        use_backjump=True,
        use_tree_search=False,
        use_bitstate_hash=bitstate_flag,
        use_sleep_sets=sleep_flag,
        use_general_symmetry=symmetry_flag,
        weights=weights,
        future_chance_depth=int(job.get("future_chance_depth", 0)),
    )
    cfg = make_search_config(**common)
    t0 = time.perf_counter()
    steps = peak_r = 0
    current_stage = -1
    bundle = None
    while not env.state.terminal and steps < 600:
        w = int(env.state.wave_index)
        stage = 0 if w < 8 else (1 if w < 15 else 2)
        if stage != current_stage:
            stage_level = build_search_level(level, placeholder, stage)
            bundle = build_scenario_context(stage_level, strict_no_future_map=False)
            current_stage = stage
        act, info = search_best_action_cpp(env, bundle, cfg, step_seed=seed * 1009 + steps * 37)
        _, res = env.step(act)
        if not res.legal:
            raw = env.get_legal_actions()
            if not raw:
                break
            env.step(raw[0])
        steps += 1
        peak_r = max(
            peak_r,
            sum(int(u.atk) for row in env.state.player_board for u in row
                if u is not None and u.def_id == "rook"),
        )
    ms = (time.perf_counter() - t0) * 1000.0
    st = env.state
    total_w = len(st.waves)
    w = st.wave_index + 1
    return {
        "seed": seed,
        "route_choices": choices,
        "config": selected_config,
        "selector_p": selector_p,
        "result": st.result or "TRUNC",
        "wave": w,
        "total_waves": total_w,
        "hp": int(st.player_hp),
        "peak_rook": peak_r,
        "steps": steps,
        "wall_s": round(ms / 1000.0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="")
    ap.add_argument("--suite-seed", type=int, default=None)
    ap.add_argument("--num-maps", type=int, default=50)
    ap.add_argument("--route-choices-json", type=Path, default=None)
    ap.add_argument("--route-policy-pkl", type=Path, default=HERE / "route_mean_true.pkl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--omp-threads", type=int, default=4)
    ap.add_argument("--node-cap", type=int, default=280000)
    ap.add_argument("--layer-beam", type=int, default=128)
    ap.add_argument("--bitstate", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sleep", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--symmetry", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--chance-tree", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--future-chance-depth", type=int, default=0)
    ap.add_argument("--weights-json", type=Path, default=None)
    ap.add_argument("--selector-pkl", type=Path, default=None)
    ap.add_argument("--ban-enemy", action="append", default=[],
                    help="Enemy id excluded from route option pools; repeatable")
    ap.add_argument("--label", type=str, default="true_a4_eval")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    if args.seeds:
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    else:
        if args.suite_seed is None:
            raise SystemExit("provide --seeds or --suite-seed")
        seeds = draw_seeds(args.num_maps, args.suite_seed)
    override: dict[int, list[int]] = {}
    if args.route_choices_json is not None:
        data = json.loads(args.route_choices_json.read_text(encoding="utf-8"))
        for ep in data.get("episodes", []):
            override[int(ep["seed"])] = [int(x) for x in ep["route_choices"]]

    jobs = []
    for seed in seeds:
        jobs.append({
            "seed": seed,
            "route_choices": override.get(seed),
            "route_policy_pkl": str(args.route_policy_pkl),
            "omp_threads": args.omp_threads,
            "node_cap": args.node_cap,
            "layer_beam": args.layer_beam,
            "bitstate": args.bitstate,
            "sleep": args.sleep,
            "symmetry": args.symmetry,
            "chance_tree": args.chance_tree,
            "future_chance_depth": args.future_chance_depth,
            "weights_json": str(args.weights_json) if args.weights_json else None,
            "selector_pkl": str(args.selector_pkl) if args.selector_pkl else None,
            "ban_enemies": list(args.ban_enemy),
        })
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for result in ex.map(_run_one, jobs):
            results.append(result)
            print(f"[{len(results):02d}/{len(jobs)}] {result['seed']} {result['result']} "
                  f"W{result['wave']}/{result['total_waves']} hp={result['hp']} "
                  f"config={result['config']} peakR={result['peak_rook']} {result['wall_s']}s", flush=True)
    wins = sum(1 for r in results if r["result"] == "WIN")
    summary = {"episodes": len(results), "wins": wins, "win_rate": round(wins / max(1, len(results)), 4)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    route_meta = None
    if args.route_choices_json is None and args.route_policy_pkl.exists():
        route_meta = {
            "route_policy_pkl": str(args.route_policy_pkl),
            "route_policy_sha256": _sha256(args.route_policy_pkl),
        }
    args.output.write_text(json.dumps({
        "label": args.label,
        "suite_seed": args.suite_seed,
        "num_maps": len(seeds),
        "route_policy": route_meta,
        "ban_enemies": list(args.ban_enemy),
        "selector_pkl": str(args.selector_pkl) if args.selector_pkl else None,
        "selector_sha256": (
            _sha256(args.selector_pkl) if args.selector_pkl and args.selector_pkl.exists() else None
        ),
        "flags": {
            "bitstate": args.bitstate, "sleep": args.sleep, "symmetry": args.symmetry,
            "node_cap": args.node_cap, "layer_beam": args.layer_beam,
            "chance_tree": args.chance_tree, "future_chance_depth": args.future_chance_depth,
            "weights_json": str(args.weights_json) if args.weights_json else None,
        },
        "summary": summary,
        "episodes": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)
    print("saved", args.output, flush=True)


if __name__ == "__main__":
    main()
