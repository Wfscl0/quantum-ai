"""Evaluate a true-A4 route policy and one C++ search configuration.

Self-contained final runner for the route-value policy: route choices come from
a route pkl (or an explicit choices JSON for controlled comparisons), future
stages are placeholders, and the C++ action search sees only allowed state.
If no route pkl/choices JSON is provided, a zero-dependency deterministic
rule baseline (first allowed option per stage) is used.
"""
from __future__ import annotations

import argparse
import concurrent.futures
from functools import lru_cache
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
from route_features import route_choices_from_pack, route_choices_rule  # noqa: E402
from wave_features import extract_wave_features  # noqa: E402
from true_a4_utils import PLACEHOLDER_SEED, build_search_level, draw_seeds, stage_of_wave  # noqa: E402

ENEMY_CSV = WORKSPACE / "enemy_data/quantum_protocol_enemy_cards_sim.csv"


@lru_cache(maxsize=4)
def _load_enemy_catalog(path: str):
    return load_enemy_csv(path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _selector_features(env, option_level, choices, selector):
    hand_types = list(selector["hand_types"])
    hand = np.zeros(len(hand_types), dtype=np.float32)
    for card in env.state.hand:
        if card.def_id in hand_types:
            hand[hand_types.index(card.def_id)] += 1.0
    if selector["features"] == "hand":
        return hand[None, :]
    if selector["features"] not in (
        "hand+chosen_boss+chosen_profile",
        "hand+chosen_boss+chosen_profile+w1_ids",
    ):
        raise ValueError("unknown selector feature set: " + str(selector["features"]))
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
        return np.concatenate([hand, boss, profile, w1])[None, :]
    return np.concatenate([hand, boss, profile])[None, :]


def _run_one(job: dict[str, Any]) -> dict[str, Any]:
    load_cpp_lib()
    seed = int(job["seed"])
    catalog = _load_enemy_catalog(str(ENEMY_CSV))
    option_level = generate_a4_route_options(catalog, A4GenerationConfig(seed=seed))
    choices = job.get("route_choices")
    if choices is None:
        policy_path = job.get("route_policy_pkl")
        if policy_path:
            with open(policy_path, "rb") as fh:
                pack = pickle.load(fh)
            choices = route_choices_from_pack(
                pack,
                option_level,
                banned_enemies=set(job.get("ban_enemies") or []),
                prefer_stage1_boss=job.get("prefer_stage1_boss"),
            )
        else:
            choices = route_choices_rule(
                option_level,
                banned_enemies=set(job.get("ban_enemies") or []),
                prefer_stage1_boss=job.get("prefer_stage1_boss"),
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
        with open(job["selector_pkl"], "rb") as fh:
            selector = pickle.load(fh)
        features = _selector_features(env, option_level, choices, selector)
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
    cvar_p = None
    cvar_on = None
    if job.get("cvar_selector_pkl"):
        with open(job["cvar_selector_pkl"], "rb") as fh:
            cvar_selector = pickle.load(fh)
        if cvar_selector["features"] != "hand+chosen_boss+chosen_profile+w1_ids":
            raise ValueError("cvar selector must use hand+boss+profile+w1 features")
        features = _selector_features(env, option_level, choices, cvar_selector)
        if hasattr(cvar_selector["model"], "predict_proba"):
            cvar_p = float(cvar_selector["model"].predict_proba(features)[:, 1][0])
        else:
            cvar_p = float(cvar_selector["model"].predict(features)[0])
        cvar_on = cvar_p > float(cvar_selector.get("threshold", 0.5))
        always_cvar_effective = bool(cvar_on)
    else:
        always_cvar_effective = bool(job.get("always_cvar", False))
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
        crisis_post_depth=int(job.get("crisis_post_depth", 3)),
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
        always_cvar=always_cvar_effective,
        safe_draw_dominance=bool(job.get("safe_draw_dominance", False)),
        safe_draw_min_cd=int(job.get("safe_draw_min_cd", 2)),
        safe_draw_max_enemy_atk=int(job.get("safe_draw_max_enemy_atk", 0)),
        safe_draw_time_scale=float(job.get("safe_draw_time_scale", 0.0)),
        safe_draw_prune_attack=bool(job.get("safe_draw_prune_attack", True)),
        safe_draw_alert_margin=int(job.get("safe_draw_alert_margin", 1)),
        s1horizon_wave_limit=int(job.get("s1horizon_wave_limit", 0)),
        crisis_draw_verify=bool(job.get("crisis_draw_verify", False)),
        draw_enemy_chance=bool(job.get("draw_enemy_chance", False)),
        draw_time_penalty=bool(job.get("draw_time_penalty", False)),
    )
    cfg = make_search_config(**common)
    wave_policy = None
    if job.get("wave_cvar_selector_pkl"):
        with open(job["wave_cvar_selector_pkl"], "rb") as fh:
            wave_policy = pickle.load(fh)
    log_wave_features = bool(job.get("log_wave_features", False))
    wave_records = []
    wave_rows = []
    wave_start_step = 0
    current_wave = -1
    t0 = time.perf_counter()
    steps = peak_r = 0
    current_stage = None
    bundle = None
    while not env.state.terminal and steps < 600:
        w = int(env.state.wave_index)
        stage = stage_of_wave(w)
        if w != current_wave:
            if current_wave >= 0 and wave_records:
                wave_records[-1]["steps"] = steps - wave_start_step
                wave_records[-1]["end_hp"] = int(env.state.player_hp)
            if stage != current_stage:
                stage_level = build_search_level(level, placeholder, stage)
                if stage >= 0:
                    pools_meta = option_level["route_options"][stage][int(choices[stage])]["pools"]
                    stage_pools = [
                        list(pools_meta.get(key, ())) for key in ("enemies0", "enemies1", "enemies2")
                    ]
                else:
                    stage_pools = None
                bundle = build_scenario_context(
                    stage_level, strict_no_future_map=False, stage_pools=stage_pools,
                    use_next_wave_positions=bool(job.get("next_wave_positions", False)),
                )
                current_stage = stage
            features = None
            if stage >= 0:
                features = extract_wave_features(
                    env, wave_records, stage, option_level, choices, selected_config
                )
            q0 = q1 = None
            if wave_policy is not None and features is not None:
                x0 = np.concatenate([features, [0.0]])[None, :]
                x1 = np.concatenate([features, [1.0]])[None, :]
                q0 = float(wave_policy["model"].predict_proba(x0)[:, 1][0])
                q1 = float(wave_policy["model"].predict_proba(x1)[:, 1][0])
                wave_action = bool(q1 > q0)
                cfg.always_cvar = 1 if wave_action else 0
            else:
                wave_action = bool(always_cvar_effective)
            if log_wave_features:
                wave_rows.append({
                    "wave": w + 1, "stage": stage if stage >= 0 else -1,
                    "hp": int(env.state.player_hp),
                    "action": int(wave_action), "q0": q0, "q1": q1,
                    "features": features.tolist() if features is not None else [],
                })
            wave_records.append({
                "wave": w + 1, "start_hp": int(env.state.player_hp),
                "action": int(wave_action), "steps": 0,
            })
            wave_start_step = steps
            current_wave = w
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
        "cvar_p": cvar_p,
        "cvar_on": cvar_on,
        "result": st.result or "TRUNC",
        "wave": w,
        "total_waves": total_w,
        "hp": int(st.player_hp),
        "peak_rook": peak_r,
        "steps": steps,
        "wall_s": round(ms / 1000.0, 1),
        "wave_rows": wave_rows if log_wave_features else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="")
    ap.add_argument("--suite-seed", type=int, default=None)
    ap.add_argument("--num-maps", type=int, default=50)
    ap.add_argument("--route-choices-json", type=Path, default=None)
    ap.add_argument("--route-policy-pkl", type=Path, default=None,
                    help="Route model pkl; omit for the zero-dependency rule fallback")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--omp-threads", type=int, default=4)
    ap.add_argument("--node-cap", type=int, default=280000)
    ap.add_argument("--layer-beam", type=int, default=128)
    ap.add_argument("--bitstate", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sleep", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--symmetry", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--chance-tree", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--future-chance-depth", type=int, default=0)
    ap.add_argument("--always-cvar", action="store_true")
    ap.add_argument("--weights-json", type=Path, default=None)
    ap.add_argument("--selector-pkl", type=Path, default=None)
    ap.add_argument("--cvar-selector-pkl", type=Path, default=None)
    ap.add_argument("--wave-cvar-selector-pkl", type=Path, default=None)
    ap.add_argument("--log-wave-features", action="store_true")
    ap.add_argument("--next-wave-positions", action="store_true")
    ap.add_argument("--safe-draw-dominance", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--safe-draw-min-cd", type=int, default=2)
    ap.add_argument("--safe-draw-max-enemy-atk", type=int, default=0)
    ap.add_argument("--safe-draw-time-scale", type=float, default=0.0)
    ap.add_argument("--safe-draw-prune-attack", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--safe-draw-alert-margin", type=int, default=1)
    ap.add_argument("--s1horizon-wave-limit", type=int, default=0,
                    help="Enable true-horizon rollout before this wave index; 0 = auto by layout, negative = disabled")
    ap.add_argument("--num-crisis-worlds", type=int, default=12)
    ap.add_argument("--crisis-post-depth", type=int, default=3)
    ap.add_argument("--crisis-draw-verify", action=argparse.BooleanOptionalAction, default=False,
                    help="Re-run draw actions through Crisis m-world CVaR (experimental)")
    ap.add_argument("--draw-enemy-chance", action=argparse.BooleanOptionalAction, default=False,
                    help="Exact root draw chance node uses use_enemy_chance (experimental)")
    ap.add_argument("--draw-time-penalty", action=argparse.BooleanOptionalAction, default=False,
                    help="Subtract time_penalty(w,1) from root draw samples (experimental; default off)")
    # Deprecated aliases: removed experimental dominance knobs are still
    # accepted so old REPRODUCTION.md commands do not fail with an argparse
    # error.  They are ignored (the implementation was removed).
    ap.add_argument("--dominance-prune", action=argparse.BooleanOptionalAction,
                    default=None, help=argparse.SUPPRESS)
    ap.add_argument("--effective-threat-alert-threshold", type=int, default=None,
                    help=argparse.SUPPRESS)
    ap.add_argument("--dominance-shallow-window", type=int, default=None,
                    help=argparse.SUPPRESS)
    ap.add_argument("--ban-enemy", action="append", default=[],
                    help="Enemy id excluded from route option pools; repeatable")
    ap.add_argument("--prefer-stage1-boss", type=str, default=None,
                    help="Prefer Stage 1 route options with this boss_id when available")
    ap.add_argument("--label", type=str, default="true_a4_eval")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    deprecated_dominance = [
        name for name, value in (
            ("--dominance-prune", args.dominance_prune),
            ("--effective-threat-alert-threshold", args.effective_threat_alert_threshold),
            ("--dominance-shallow-window", args.dominance_shallow_window),
        ) if value is not None
    ]
    if deprecated_dominance:
        print(
            "warning: deprecated removed dominance flag(s) accepted but ignored: "
            + ", ".join(deprecated_dominance),
            file=sys.stderr,
            flush=True,
        )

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
    elif args.route_policy_pkl is not None and not args.route_policy_pkl.exists():
        raise SystemExit(
            f"route policy pkl not found: {args.route_policy_pkl}. "
            "Pass an existing --route-policy-pkl or --route-choices-json; "
            "omit --route-policy-pkl to use the built-in rule fallback."
        )

    # Build/verify the native library once before spawning workers, otherwise
    # every ProcessPool worker can race to compile the same output file.
    load_cpp_lib()

    route_policy_source = (
        "route_choices_json"
        if args.route_choices_json is not None
        else ("route_policy_pkl" if args.route_policy_pkl is not None else "rule_first_allowed")
    )
    if route_policy_source == "rule_first_allowed":
        print(
            "no --route-policy-pkl/--route-choices-json provided; "
            "using deterministic rule fallback (first allowed option per stage)",
            flush=True,
        )
    jobs = []
    for seed in seeds:
        jobs.append({
            "seed": seed,
            "route_choices": override.get(seed),
            "route_policy_pkl": str(args.route_policy_pkl) if args.route_policy_pkl is not None else None,
            "omp_threads": args.omp_threads,
            "node_cap": args.node_cap,
            "layer_beam": args.layer_beam,
            "bitstate": args.bitstate,
            "sleep": args.sleep,
            "symmetry": args.symmetry,
            "chance_tree": args.chance_tree,
            "future_chance_depth": args.future_chance_depth,
            "always_cvar": bool(args.always_cvar),
            "weights_json": str(args.weights_json) if args.weights_json else None,
            "selector_pkl": str(args.selector_pkl) if args.selector_pkl else None,
            "cvar_selector_pkl": str(args.cvar_selector_pkl) if args.cvar_selector_pkl else None,
            "wave_cvar_selector_pkl": (
                str(args.wave_cvar_selector_pkl) if args.wave_cvar_selector_pkl else None
            ),
            "log_wave_features": bool(args.log_wave_features),
            "next_wave_positions": bool(args.next_wave_positions),
            "safe_draw_dominance": bool(args.safe_draw_dominance),
            "safe_draw_min_cd": int(args.safe_draw_min_cd),
            "safe_draw_max_enemy_atk": int(args.safe_draw_max_enemy_atk),
            "safe_draw_time_scale": float(args.safe_draw_time_scale),
            "safe_draw_prune_attack": bool(args.safe_draw_prune_attack),
            "safe_draw_alert_margin": int(args.safe_draw_alert_margin),
            "s1horizon_wave_limit": int(args.s1horizon_wave_limit),
            "num_crisis_worlds": int(args.num_crisis_worlds),
            "crisis_post_depth": int(args.crisis_post_depth),
            "crisis_draw_verify": bool(args.crisis_draw_verify),
            "draw_enemy_chance": bool(args.draw_enemy_chance),
            "draw_time_penalty": bool(args.draw_time_penalty),
            "ban_enemies": list(args.ban_enemy),
            "prefer_stage1_boss": args.prefer_stage1_boss,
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
    route_meta: dict[str, Any] = {"source": route_policy_source}
    if args.route_policy_pkl is not None and args.route_policy_pkl.exists():
        route_meta.update({
            "route_policy_pkl": str(args.route_policy_pkl),
            "route_policy_sha256": _sha256(args.route_policy_pkl),
        })
    args.output.write_text(json.dumps({
        "label": args.label,
        "suite_seed": args.suite_seed,
        "num_maps": len(seeds),
        "route_policy": route_meta,
        "ban_enemies": list(args.ban_enemy),
        "prefer_stage1_boss": args.prefer_stage1_boss,
        "selector_pkl": str(args.selector_pkl) if args.selector_pkl else None,
        "selector_sha256": (
            _sha256(args.selector_pkl) if args.selector_pkl and args.selector_pkl.exists() else None
        ),
        "cvar_selector_pkl": str(args.cvar_selector_pkl) if args.cvar_selector_pkl else None,
        "cvar_selector_sha256": (
            _sha256(args.cvar_selector_pkl)
            if args.cvar_selector_pkl and args.cvar_selector_pkl.exists() else None
        ),
        "wave_cvar_selector_pkl": (
            str(args.wave_cvar_selector_pkl) if args.wave_cvar_selector_pkl else None
        ),
        "wave_cvar_selector_sha256": (
            _sha256(args.wave_cvar_selector_pkl)
            if args.wave_cvar_selector_pkl and args.wave_cvar_selector_pkl.exists() else None
        ),
        "log_wave_features": bool(args.log_wave_features),
        "next_wave_positions": bool(args.next_wave_positions),
        "flags": {
            "bitstate": args.bitstate, "sleep": args.sleep, "symmetry": args.symmetry,
            "node_cap": args.node_cap, "layer_beam": args.layer_beam,
            "chance_tree": args.chance_tree, "future_chance_depth": args.future_chance_depth,
            "always_cvar": bool(args.always_cvar),
            "num_crisis_worlds": args.num_crisis_worlds,
            "crisis_post_depth": int(args.crisis_post_depth),
            "safe_draw_dominance": bool(args.safe_draw_dominance),
            "safe_draw_min_cd": int(args.safe_draw_min_cd),
            "safe_draw_max_enemy_atk": int(args.safe_draw_max_enemy_atk),
            "safe_draw_time_scale": float(args.safe_draw_time_scale),
            "safe_draw_prune_attack": bool(args.safe_draw_prune_attack),
            "safe_draw_alert_margin": int(args.safe_draw_alert_margin),
            "s1horizon_wave_limit": int(args.s1horizon_wave_limit),
            "crisis_draw_verify": bool(args.crisis_draw_verify),
            "draw_enemy_chance": bool(args.draw_enemy_chance),
            "draw_time_penalty": bool(args.draw_time_penalty),
            "use_tree_search": False,
            "next_wave_positions": bool(args.next_wave_positions),
            "weights_json": str(args.weights_json) if args.weights_json else None,
        },
        "summary": summary,
        "episodes": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)
    print("saved", args.output, flush=True)


if __name__ == "__main__":
    main()
