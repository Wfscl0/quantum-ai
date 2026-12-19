"""Greedy CHECKMATE player: one-ply lookahead with a hand-written action bias.

This is intentionally not a beam/MCTS search.  It plays the simulator the way a
human would: develop the board, attack, use manuals, and end the turn.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from checkmate_sim import CheckmateBattleEnv  # noqa: E402
from checkmate_sim.scenario_yaml import load_training_scenario  # noqa: E402
from search.evaluate import evaluate  # noqa: E402


def _board_count(env: CheckmateBattleEnv) -> int:
    return sum(
        1
        for row in env.state.player_board
        for card in row
        if card is not None and card.def_id != "checkmate"
    )


def _bias(env: CheckmateBattleEnv, action: dict, child: CheckmateBattleEnv) -> float:
    kind = action["type"]
    bias = {
        "PLAY_CHECKMATE": 200.0,
        "NORMAL_ATTACK": 55.0,
        "MANUAL_EFFECT": 45.0,
        "MANUAL_EFFECT_FROM_TRASH": 20.0,
        "EXECUTE_ROW": -260.0,
        "TURN_DRAW": 20.0,
        "PLAY_CARD": 20.0,
        "MOVE_PROGRAM": -15.0,
        "PASS": -100.0,
    }.get(kind, 0.0)
    if kind == "PLAY_CARD" and _board_count(env) < 6:
        bias += 80.0
    if kind == "NORMAL_ATTACK":
        # Prefer attacks that actually remove an enemy.
        before = sum(1 for row in env.state.enemy_board for p in row if p)
        after = sum(1 for row in child.state.enemy_board for p in row if p)
        if after < before:
            bias += 180.0
    if kind == "EXECUTE_ROW":
        # Only worth it when the row's attack can finish the current wave.
        enemy_hp = sum(
            p.hp for row in env.state.enemy_board for p in row if p is not None
        )
        if enemy_hp > 0:
            bias -= 120.0
    if kind == "PLAY_CHECKMATE":
        ob = child.observe()
        boss_present = any(
            p is not None and p.get("is_boss")
            for row in ob["enemy_board"]
            for p in row
        )
        if not boss_present:
            bias -= 250.0
    if kind == "PLAY_CARD":
        # Front row is the blocking row; value it more when enemies are close.
        params = action.get("params", {})
        if params.get("row") == 1:
            bias += 25.0
    return bias


def play(scenario: Path, seed: int, enemy_csv: Path, max_steps: int = 3000) -> dict:
    battle, meta = load_training_scenario(scenario, enemy_csv=enemy_csv)
    env = CheckmateBattleEnv()
    env.reset(battle, seed=seed, config={"max_actions_per_battle": 500})
    trace = []
    last_hash = None
    same_hash = 0
    terminated = False
    result = None
    while not terminated and len(trace) < max_steps:
        legal = env.get_legal_actions(include_moves=False)
        if not legal:
            break
        state_hash = env.get_state_hash()
        if state_hash == last_hash:
            same_hash += 1
        else:
            same_hash = 0
        last_hash = state_hash

        best_action = None
        best_score = -1e18
        for action in legal:
            child = env.clone_for_search()
            _, res = child.search_step(action)
            if not res.legal:
                continue
            score = evaluate(child) + _bias(env, action, child)
            if score > best_score:
                best_score = score
                best_action = action
        if best_action is None:
            break
        if same_hash >= 2 and best_action["type"] != "PASS":
            best_action = {"type": "PASS", "params": {}}

        obs = env.observe()
        _, result = env.step(best_action)
        trace.append(
            {
                "step": len(trace) + 1,
                "action": best_action,
                "wave": obs["battle"]["wave_index"],
                "hp": obs["player"]["hp"],
                "result": result.result,
            }
        )
        terminated = result.terminal
    final = env.observe()
    return {
        "scenario": str(scenario),
        "seed": seed,
        "result": result.result if result else "UNKNOWN",
        "steps": len(trace),
        "final_wave": final["battle"]["wave_index"],
        "final_hp": final["player"]["hp"],
        "trace": trace,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument(
        "--enemy-csv",
        type=Path,
        default=PROJECT_ROOT.parent / "enemy_data" / "quantum_protocol_enemy_cards_sim.csv",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    payload = play(args.scenario, args.seed, args.enemy_csv)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(json.dumps({k: payload[k] for k in ("scenario", "seed", "result", "steps", "final_wave", "final_hp")}, ensure_ascii=False))
    else:
        print(text)


if __name__ == "__main__":
    main()
