from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .env import CheckmateBattleEnv
from .cards import get_card_def
from .scenario_yaml import load_training_scenario


@dataclass(frozen=True)
class WaveEnumerationConfig:
    """Search limits for enumerating wave-clear action sequences."""

    max_actions: int = 40
    max_nodes: int = 20_000
    max_solutions: int = 20
    include_moves: bool = False
    include_checkmate: bool = True
    allow_pass: bool = False
    play_column_margin: int = 2
    rank_by: str = "discovery"  # "discovery", "shortest"


@dataclass
class WaveClearSolution:
    actions: list[dict[str, Any]]
    readables: list[str]
    action_count: int
    turns: int
    player_hp: int
    alert: int
    wave_index: int
    wave_id: str
    post_state: dict[str, Any] = field(default_factory=dict)
    next_wave_id: str | None = None
    next_wave_enemy_positions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions": self.actions,
            "readable": self.readables,
            "action_count": self.action_count,
            "turns": self.turns,
            "player_hp": self.player_hp,
            "alert": self.alert,
            "wave_index": self.wave_index,
            "wave_id": self.wave_id,
            "post_state": self.post_state,
            "next_wave_id": self.next_wave_id,
            "next_wave_enemy_positions": self.next_wave_enemy_positions,
        }


@dataclass
class WaveEnumerationResult:
    wave_index: int
    wave_id: str
    solutions: list[WaveClearSolution] = field(default_factory=list)
    expanded_nodes: int = 0
    visited_states: int = 0
    truncated: bool = False
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "wave_index": self.wave_index,
            "wave_id": self.wave_id,
            "solutions": [solution.to_dict() for solution in self.solutions],
            "expanded_nodes": self.expanded_nodes,
            "visited_states": self.visited_states,
            "truncated": self.truncated,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
        }


_ACTION_PRIORITY = {
    "PLAY_CHECKMATE": 0,
    "NORMAL_ATTACK": 1,
    "MANUAL_EFFECT": 2,
    "MANUAL_EFFECT_FROM_TRASH": 3,
    "PLAY_CARD": 4,
    "EXECUTE_ROW": 5,
    "TURN_DRAW": 6,
    "PASS": 7,
}


def enumerate_wave_clears(
    env: CheckmateBattleEnv,
    config: WaveEnumerationConfig | None = None,
) -> WaveEnumerationResult:
    """Enumerate action sequences that clear the wave the env is currently on.

    Best-first search over committed actions. The priority is the number of
    actions already taken plus a lower-bound-ish estimate of the remaining
    work, so short aggressive clears are explored first. States are
    deduplicated by a canonical search key that ignores logs, action counters
    and instance ids. The env itself is not modified.
    """
    cfg = config or WaveEnumerationConfig()
    if cfg.rank_by not in {"discovery", "shortest"}:
        raise ValueError('rank_by must be "discovery" or "shortest"')
    started = time.perf_counter()
    if env.state is None:
        raise RuntimeError("reset() or deserialize() must be called first")

    root = env.clone_for_search()
    target_wave = root.state.wave_index  # type: ignore[union-attr]
    target_wave_id = root.state.waves[target_wave].id  # type: ignore[union-attr]
    result = WaveEnumerationResult(wave_index=target_wave, wave_id=target_wave_id)

    best_depth: dict[str, int] = {_state_key(root): 0}
    solution_index: dict[str, int] = {}
    hit_node_limit = False

    def visit(
        node: CheckmateBattleEnv,
        action_path: tuple[dict[str, Any], ...],
        readable_path: tuple[str, ...],
        depth: int,
    ) -> None:
        nonlocal hit_node_limit
        if len(result.solutions) >= cfg.max_solutions or hit_node_limit:
            return
        if depth >= cfg.max_actions:
            return
        children: list[
            tuple[
                int,
                int,
                CheckmateBattleEnv,
                tuple[dict[str, Any], ...],
                tuple[str, ...],
            ]
        ] = []
        for action in _candidate_actions(node, cfg):
            if result.expanded_nodes >= cfg.max_nodes:
                hit_node_limit = True
                break
            child = node.clone_for_search()
            _, step = child.search_step(action)
            result.expanded_nodes += 1
            if not step.legal:
                continue
            if step.terminal and step.result != "WIN":
                continue

            next_actions = action_path + (action,)
            next_readables = readable_path + (_describe_action(node, action),)
            if _cleared_wave(child, target_wave, step.terminal, step.result):
                final_key = _state_key(child)
                solution = _make_solution(
                    child,
                    next_actions,
                    next_readables,
                    target_wave,
                    target_wave_id,
                )
                existing = solution_index.get(final_key)
                if existing is None:
                    solution_index[final_key] = len(result.solutions)
                    result.solutions.append(solution)
                elif solution.action_count < result.solutions[existing].action_count:
                    result.solutions[existing] = solution
                continue

            state_key = _state_key(child)
            next_depth = depth + 1
            previous_depth = best_depth.get(state_key)
            if previous_depth is not None and previous_depth <= next_depth:
                continue
            best_depth[state_key] = next_depth
            children.append(
                (
                    _heuristic(child),
                    len(next_actions),
                    child,
                    next_actions,
                    next_readables,
                )
            )

        children.sort(key=lambda item: (item[0], item[1]))
        for _, _, child, next_actions, next_readables in children:
            if len(result.solutions) >= cfg.max_solutions or hit_node_limit:
                break
            visit(child, next_actions, next_readables, depth + 1)

    visit(root, (), (), 0)

    result.truncated = hit_node_limit
    result.visited_states = len(best_depth)
    if cfg.rank_by == "shortest":
        result.solutions.sort(
            key=lambda item: (item.action_count, -item.player_hp)
        )
    if len(result.solutions) > cfg.max_solutions:
        result.solutions = result.solutions[: cfg.max_solutions]
    result.elapsed_seconds = time.perf_counter() - started
    return result


def build_wave_battle(
    battle_def: dict[str, Any],
    wave_index: int,
) -> dict[str, Any]:
    """Return a battle definition that starts at the requested 0-based wave."""
    waves = battle_def.get("waves", [])
    if not 0 <= wave_index < len(waves):
        raise IndexError(f"wave_index out of range: {wave_index}")
    truncated = copy.deepcopy(battle_def)
    truncated["waves"] = copy.deepcopy(waves[wave_index:])
    return truncated


def enumerate_from_state(
    state: dict[str, Any],
    config: WaveEnumerationConfig | None = None,
) -> WaveEnumerationResult:
    """Enumerate clears from a serialized env state (env.serialize())."""
    env = CheckmateBattleEnv()
    env.deserialize(state)
    return enumerate_wave_clears(env, config)


def enumerate_scenario_wave(
    scenario_path: str | Path,
    wave: int,
    *,
    seed: int | None = None,
    enemy_csv: str | Path | None = None,
    config: WaveEnumerationConfig | None = None,
) -> WaveEnumerationResult:
    """Load a scenario and enumerate clears for a 1-based wave number."""
    if enemy_csv is None:
        candidate = (
            Path(scenario_path).resolve().parents[2]
            / "enemy_data"
            / "quantum_protocol_enemy_cards_sim.csv"
        )
        if candidate.exists():
            enemy_csv = candidate
    battle_def, metadata = load_training_scenario(
        scenario_path, enemy_csv=enemy_csv
    )
    wave_count = len(battle_def.get("waves", []))
    if not 1 <= wave <= wave_count:
        raise IndexError(f"wave must be in 1..{wave_count}, got {wave}")
    env = CheckmateBattleEnv()
    env.reset(
        build_wave_battle(battle_def, wave - 1),
        seed=int(metadata["seed"] if seed is None else seed),
        config=metadata["battle_config"],
    )
    result = enumerate_wave_clears(env, config)
    # Report the original scenario wave number and id, not the truncated index.
    result.wave_index = wave - 1
    result.wave_id = battle_def["waves"][wave - 1]["id"]
    for solution in result.solutions:
        solution.wave_index = wave - 1
        solution.wave_id = result.wave_id
    return result


def _candidate_actions(
    env: CheckmateBattleEnv,
    config: WaveEnumerationConfig,
) -> list[dict[str, Any]]:
    state = env.state
    assert state is not None
    actions = env.get_legal_actions(include_moves=config.include_moves)
    enemy_cols = {
        program.col
        for row in state.enemy_board
        for program in row
        if program is not None and program.hp > 0
    }
    relevant_cols = enemy_cols
    filtered: list[dict[str, Any]] = []
    seen_play: set[tuple[str, int, int]] = set()
    for action in actions:
        action_type = action["type"]
        params = action.get("params", {})
        if action_type == "PASS" and not config.allow_pass:
            continue
        if action_type == "PLAY_CHECKMATE" and not config.include_checkmate:
            continue
        if action_type == "PLAY_CARD":
            hand_index = params.get("hand_index")
            if not isinstance(hand_index, int) or not 0 <= hand_index < len(state.hand):
                continue
            def_id = state.hand[hand_index].def_id
            row = int(params.get("row", 0))
            col = int(params.get("col", 0))
            if (
                def_id not in {"queen", "king"}
                and relevant_cols
                and not any(
                    abs(col - relevant_col) <= config.play_column_margin
                    for relevant_col in relevant_cols
                )
            ):
                continue
            play_key = (def_id, row, col)
            if play_key in seen_play:
                continue
            seen_play.add(play_key)
        filtered.append(action)

    if not filtered:
        # No progress action is available (for example an empty hand and board);
        # waiting is the only way to reach the next turn draw.
        filtered = list(actions)
    filtered.sort(key=_action_rank)
    return filtered


def _heuristic(env: CheckmateBattleEnv) -> int:
    state = env.state
    if state is None:
        return 0
    enemies = [
        program
        for row in state.enemy_board
        for program in row
        if program is not None and program.hp > 0
    ]
    if not enemies:
        return 0
    total_hp = sum(max(0, program.hp) for program in enemies)
    best_atk = 1
    for row in state.player_board:
        for program in row:
            if program is not None:
                best_atk = max(best_atk, program.atk)
    for card in state.hand:
        try:
            best_atk = max(best_atk, get_card_def(card.def_id).atk)
        except ValueError:
            continue
    attacks = math.ceil(total_hp / max(1, best_atk))
    return len(enemies) + attacks


def _action_rank(action: dict[str, Any]) -> tuple[int, str]:
    params = action.get("params", {})
    return (
        _ACTION_PRIORITY.get(action["type"], 99),
        json.dumps(params, sort_keys=True, ensure_ascii=False),
    )


def _cleared_wave(
    env: CheckmateBattleEnv,
    target_wave: int,
    terminal: bool,
    result: str | None,
) -> bool:
    state = env.state
    if state is None:
        return False
    if terminal and result == "WIN":
        return True
    return state.wave_index > target_wave


def _make_solution(
    env: CheckmateBattleEnv,
    actions: tuple[dict[str, Any], ...],
    readables: tuple[str, ...],
    wave_index: int,
    wave_id: str,
) -> WaveClearSolution:
    state = env.state
    assert state is not None
    next_wave_id: str | None = None
    next_positions: list[dict[str, Any]] = []
    if state.wave_index < len(state.waves):
        next_wave = state.waves[state.wave_index]
        next_wave_id = next_wave.id
        next_positions = [
            {"row": spawn.row, "col": spawn.col}
            for spawn in next_wave.spawns
        ]
    return WaveClearSolution(
        actions=[copy.deepcopy(action) for action in actions],
        readables=list(readables),
        action_count=len(actions),
        turns=state.turn_index,
        player_hp=state.player_hp,
        alert=state.alert.value,
        wave_index=wave_index,
        wave_id=wave_id,
        post_state=_post_state(state),
        next_wave_id=next_wave_id,
        next_wave_enemy_positions=next_positions,
    )


def _post_state(state: Any) -> dict[str, Any]:
    """Expose the post-clear state so a trained model can rank solutions."""

    def board(board: list[list[Any]]) -> list[list[dict[str, Any] | None]]:
        return [
            [
                None
                if program is None
                else {
                    "def_id": program.def_id,
                    "row": program.row,
                    "col": program.col,
                    "hp": program.hp,
                    "max_hp": program.max_hp,
                    "atk": program.atk,
                    "level": program.level,
                    "active": program.active,
                    "manual_used": program.manual_used,
                    "countdown": program.countdown,
                    "runtime": copy.deepcopy(program.runtime),
                }
                for program in row
            ]
            for row in board
        ]

    return {
        "player_hp": state.player_hp,
        "player_max_hp": state.player_max_hp,
        "alert": {
            "value": state.alert.value,
            "level": state.alert.level,
            "warning": state.alert.warning,
        },
        "ability_charge": state.ability_charge,
        "ability_charge_max": state.ability_charge_max,
        "hand": [card.def_id for card in state.hand],
        "deck_count": len(state.deck),
        "trash_count": len(state.trash),
        "void_count": len(state.void),
        "total_cards_drawn": int(state.runtime.get("total_cards_drawn", 0)),
        "turn_draw_countdown": int(
            state.runtime.get(
                "turn_draw_countdown",
                state.config.turn_draw_countdown_start,
            )
        ),
        "player_board": board(state.player_board),
        "enemy_board": board(state.enemy_board),
    }


def _state_key(env: CheckmateBattleEnv) -> str:
    state = env.state
    if state is None:
        raise RuntimeError("environment must be initialized")

    def program_key(program: Any) -> tuple[Any, ...]:
        runtime = tuple(
            sorted(
                (key, value)
                for key, value in program.runtime.items()
                if isinstance(value, (int, float, str, bool, type(None)))
            )
        )
        return (
            program.def_id,
            program.owner,
            program.row,
            program.col,
            program.hp,
            program.max_hp,
            program.atk,
            program.level,
            program.active,
            program.manual_used,
            program.countdown,
            runtime,
        )

    boards = tuple(
        tuple(
            None if program is None else program_key(program)
            for program in row
        )
        for row in state.player_board + state.enemy_board
    )
    zones = state.runtime.get("enemy_zones", {})
    zone_key = tuple(
        (
            name,
            tuple(
                (card.get("def_id"), card.get("hp"))
                for card in zones.get(name, [])
            ),
        )
        for name in ("trash", "void", "deck")
    )
    payload = (
        state.player_hp,
        state.player_max_hp,
        state.wave_index,
        state.alert.value,
        state.alert.level,
        state.alert.warning,
        state.alert.decreased_this_turn,
        state.ability_charge,
        int(
            state.runtime.get(
                "turn_draw_countdown",
                state.config.turn_draw_countdown_start,
            )
        ),
        boards,
        tuple(card.def_id for card in state.hand),
        tuple(card.def_id for card in state.deck),
        tuple(card.def_id for card in state.trash),
        tuple(card.def_id for card in state.void),
        zone_key,
        tuple(state.pending_deaths),
        repr(state.rng_state),
    )
    encoded = repr(payload).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()


def _describe_action(env: CheckmateBattleEnv, action: dict[str, Any]) -> str:
    state = env.state
    if state is None:
        return action["type"]
    action_type = action["type"]
    params = action.get("params", {})
    if action_type == "PLAY_CARD":
        index = params.get("hand_index")
        card = state.hand[index] if isinstance(index, int) and 0 <= index < len(state.hand) else None
        def_id = card.def_id if card else "?"
        return f"PLAY {def_id} -> row {params.get('row')} col {params.get('col')}"
    if action_type in {"NORMAL_ATTACK", "MANUAL_EFFECT"}:
        source = _program_name(state, params.get("source_id"))
        target = _program_name(state, params.get("target_id"))
        suffix = f" -> {target}" if target else ""
        return f"{action_type} {source}{suffix}"
    if action_type == "MANUAL_EFFECT_FROM_TRASH":
        return f"KING_MANUAL_FROM_TRASH {params.get('card_instance_id')}"
    if action_type == "MOVE_PROGRAM":
        source = _program_name(state, params.get("source_id"))
        return f"MOVE {source} -> row {params.get('row')} col {params.get('col')}"
    if action_type == "EXECUTE_ROW":
        return f"EXECUTE row {params.get('row')}"
    if action_type == "TURN_DRAW":
        return "TURN_DRAW"
    if action_type == "PLAY_CHECKMATE":
        return (
            f"CHECKMATE -> row {params.get('row')} col {params.get('col')} "
            f"targets {params.get('manual_targets')}"
        )
    if action_type == "PASS":
        return "END_TURN"
    return action_type


def _program_name(state: Any, instance_id: Any) -> str:
    if instance_id is None:
        return "?"
    for board in (state.player_board, state.enemy_board):
        for row in board:
            for program in row:
                if program is not None and program.instance_id == instance_id:
                    return f"{program.def_id}@{program.row},{program.col}"
    return str(instance_id)
