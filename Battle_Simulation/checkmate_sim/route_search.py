"""Play a whole scenario wave by wave and keep full winning action routes.

The existing global beam search explores one action at a time across the whole
battle.  That works for short dungeons, but on 21-wave ascension runs the beam
spreads too thin: it reaches the last boss with a board that is already spent.
This module instead solves *one wave at a time*:

* normal waves use the existing wave-clear enumeration;
* boss waves use a local action beam scored around Boss HP, charge, board
  development and a lethal CHECKMATE window;
* the best post-clear states become the beam that enters the next wave.

The result is a set of ordinary action sequences that can be replayed from
``reset()``.  Search scores only choose which states survive; they never alter
battle rules or the recorded actions.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .boss_catalog import ALL_BOSS_IDS
from .env import CheckmateBattleEnv
from .global_search import (
    GlobalSearchConfig,
    _candidate_actions as _global_candidate_actions,
    _find_boss_wave,
    _post_state,
    _score as _global_score,
    _state_key,
)
from .scenario_yaml import load_training_scenario
from .wave_enumeration import (
    WaveEnumerationConfig,
    _describe_action,
    enumerate_wave_clears,
)


@dataclass(frozen=True)
class RouteSearchConfig:
    """Budgets for the wave-by-wave route search."""

    beam_width: int = 3
    wave_solutions: int = 4
    wave_node_budget: int = 12_000
    normal_action_caps: tuple[int, ...] = (16, 24, 32, 44, 56)
    boss_action_caps: tuple[int, ...] = (48, 64, 80)
    boss_beam_width: int = 36
    boss_node_budget: int = 45_000
    boss_solutions: int = 3
    max_total_actions: int = 300
    max_routes: int = 6
    time_limit_seconds: float = 900.0
    include_moves: bool = False
    play_column_margin: int = 2
    random_jitter: float = 0.0
    verbose: bool = False


@dataclass
class RouteSolution:
    route_id: str
    seed: int
    actions: list[dict[str, Any]]
    readables: list[str]
    action_count: int
    turns: int
    player_hp: int
    alert: int
    ability_charge: int
    cards_drawn: int
    post_state: dict[str, Any] = field(default_factory=dict)
    wave_entries: list[dict[str, Any]] = field(default_factory=list)
    method: str = "wave_by_wave_route_search"

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "seed": self.seed,
            "actions": self.actions,
            "readable": self.readables,
            "action_count": self.action_count,
            "turns": self.turns,
            "player_hp": self.player_hp,
            "alert": self.alert,
            "ability_charge": self.ability_charge,
            "cards_drawn": self.cards_drawn,
            "post_state": self.post_state,
            "wave_entries": self.wave_entries,
            "generation": {"method": self.method},
            "action_sequence_sha256": hashlib.sha256(
                json.dumps(
                    self.actions, sort_keys=True, ensure_ascii=False
                ).encode("utf-8")
            ).hexdigest(),
        }


@dataclass
class RouteSearchResult:
    scenario: str
    seed: int
    routes: list[RouteSolution] = field(default_factory=list)
    best_wave: int = 0
    expanded_nodes: int = 0
    truncated: bool = False
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "seed": self.seed,
            "clears": [route.to_dict() for route in self.routes],
            "best_wave": self.best_wave,
            "expanded_nodes": self.expanded_nodes,
            "truncated": self.truncated,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }


def search_routes(
    scenario_path: str | Path,
    config: RouteSearchConfig | None = None,
    *,
    seed: int | None = None,
    enemy_csv: str | Path | None = None,
) -> RouteSearchResult:
    """Search winning full-run routes for one scenario and shuffle seed."""
    cfg = config or RouteSearchConfig()
    scenario_path = Path(scenario_path)
    if enemy_csv is None:
        candidate = (
            scenario_path.resolve().parents[2]
            / "enemy_data"
            / "quantum_protocol_enemy_cards_sim.csv"
        )
        if candidate.exists():
            enemy_csv = candidate
    battle_def, metadata = load_training_scenario(
        scenario_path, enemy_csv=enemy_csv
    )
    replay_seed = int(metadata["seed"] if seed is None else seed)
    started = time.perf_counter()

    env = CheckmateBattleEnv()
    env.reset(
        copy.deepcopy(battle_def),
        seed=replay_seed,
        config=metadata["battle_config"],
    )
    result = RouteSearchResult(scenario=str(scenario_path), seed=replay_seed)
    _run_wave_beam(env, cfg, result, started)
    result.elapsed_seconds = time.perf_counter() - started
    _dedupe_routes(result)
    return result


def verify_route(
    scenario_path: str | Path,
    actions: list[dict[str, Any]],
    *,
    seed: int | None = None,
    enemy_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Replay a route from a fresh reset and report the final state."""
    scenario_path = Path(scenario_path)
    if enemy_csv is None:
        candidate = (
            scenario_path.resolve().parents[2]
            / "enemy_data"
            / "quantum_protocol_enemy_cards_sim.csv"
        )
        if candidate.exists():
            enemy_csv = candidate
    battle_def, metadata = load_training_scenario(
        scenario_path, enemy_csv=enemy_csv
    )
    replay_seed = int(metadata["seed"] if seed is None else seed)
    env = CheckmateBattleEnv()
    env.reset(
        copy.deepcopy(battle_def),
        seed=replay_seed,
        config=metadata["battle_config"],
    )
    for index, action in enumerate(actions):
        _, step = env.step(action)
        if not step.legal:
            return {
                "result": "ILLEGAL",
                "illegal_step": index,
                "errors": list(step.errors),
                "action": action,
            }
    state = env.state
    assert state is not None
    return {
        "result": state.result,
        "player_hp": state.player_hp,
        "waves": len(state.waves),
        "wave_index": state.wave_index,
        "turns": state.turn_index,
        "action_count": len(actions),
        "post_state": _post_state(state),
    }


def _run_wave_beam(
    env: CheckmateBattleEnv,
    cfg: RouteSearchConfig,
    result: RouteSearchResult,
    started: float,
) -> None:
    state = env.state
    assert state is not None
    wave_count = len(state.waves)
    next_boss = _next_boss_wave(state, 0)
    beam: list[
        tuple[
            CheckmateBattleEnv,
            tuple[dict[str, Any], ...],
            tuple[str, ...],
            tuple[dict[str, Any], ...],
        ]
    ] = [(env.clone_for_search(), (), (), ())]
    for wave_index in range(wave_count):
        if not beam:
            break
        if time.perf_counter() - started >= cfg.time_limit_seconds:
            result.truncated = True
            break
        is_boss = _is_boss_wave(state.waves[wave_index])
        boss_index = wave_index if is_boss else next_boss
        candidates: list[
            tuple[
                float,
                CheckmateBattleEnv,
                tuple[dict[str, Any], ...],
                tuple[str, ...],
                tuple[dict[str, Any], ...],
            ]
        ] = []
        for node, action_path, readable_path, wave_entries in beam:
            if time.perf_counter() - started >= cfg.time_limit_seconds:
                result.truncated = True
                break
            if node.state is None:
                continue
            if node.state.terminal:
                if node.state.result == "WIN":
                    _record_route(
                        node, action_path, readable_path, wave_entries, result
                    )
                continue
            remaining = cfg.max_total_actions - len(action_path)
            if remaining <= 0:
                continue
            entry = {
                "wave": wave_index + 1,
                "first_action": len(action_path) + 1,
                "hp": node.state.player_hp,
                "charge": node.state.ability_charge,
            }
            solutions = _solve_wave(
                node, cfg, result, is_boss, boss_index, remaining, started
            )
            for actions, readables in solutions:
                child = node.clone_for_search()
                legal = True
                for action in actions:
                    _, step = child.search_step(action)
                    if not step.legal:
                        legal = False
                        break
                    if step.terminal and step.result != "WIN":
                        legal = False
                        break
                if not legal or child.state is None:
                    continue
                next_path = action_path + tuple(actions)
                next_readables = readable_path + tuple(readables)
                next_entries = wave_entries + (
                    {**entry, "actions_in_wave": len(actions)},
                )
                if child.state.terminal:
                    if child.state.result == "WIN":
                        _record_route(
                            child,
                            next_path,
                            next_readables,
                            next_entries,
                            result,
                        )
                    continue
                if child.state.wave_index != wave_index + 1:
                    continue
                candidates.append(
                    (
                        _score_state(child, cfg, boss_index),
                        child,
                        next_path,
                        next_readables,
                        next_entries,
                    )
                )
            if len(result.routes) >= cfg.max_routes:
                break
        if not candidates:
            break
        result.best_wave = max(result.best_wave, wave_index + 1)
        candidates = _unique_candidates(candidates)
        candidates.sort(key=lambda item: item[0], reverse=True)
        beam = [
            (child, actions, readables, entries)
            for _, child, actions, readables, entries in candidates[
                : cfg.beam_width
            ]
        ]
        next_boss = _next_boss_wave(state, wave_index + 1)
    if beam:
        result.best_wave = max(
            result.best_wave,
            max(
                node.state.wave_index + 1
                for node, _, _, _ in beam
                if node.state is not None
            ),
        )


def _unique_candidates(
    candidates: list[
        tuple[
            float,
            CheckmateBattleEnv,
            tuple[dict[str, Any], ...],
            tuple[str, ...],
            tuple[dict[str, Any], ...],
        ]
    ],
) -> list[
    tuple[
        float,
        CheckmateBattleEnv,
        tuple[dict[str, Any], ...],
        tuple[str, ...],
        tuple[dict[str, Any], ...],
    ]
]:
    ordered = sorted(candidates, key=lambda item: item[0], reverse=True)
    unique = []
    seen: set[str] = set()
    for item in ordered:
        key = _state_key(item[1])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def _solve_wave(
    env: CheckmateBattleEnv,
    cfg: RouteSearchConfig,
    result: RouteSearchResult,
    is_boss: bool,
    boss_index: int | None,
    remaining: int,
    started: float,
) -> list[tuple[tuple[dict[str, Any], ...], tuple[str, ...]]]:
    if is_boss:
        return _solve_boss_wave(
            env, cfg, result, boss_index, remaining, started
        )
    return _solve_normal_wave(env, cfg, result, remaining)


def _solve_normal_wave(
    env: CheckmateBattleEnv,
    cfg: RouteSearchConfig,
    result: RouteSearchResult,
    remaining: int,
) -> list[tuple[tuple[dict[str, Any], ...], tuple[str, ...]]]:
    scored: list[
        tuple[
            float,
            tuple[dict[str, Any], ...],
            tuple[str, ...],
        ]
    ] = []
    for cap in cfg.normal_action_caps:
        if cap > remaining:
            break
        enumeration = enumerate_wave_clears(
            env,
            WaveEnumerationConfig(
                max_actions=cap,
                max_nodes=cfg.wave_node_budget,
                max_solutions=cfg.wave_solutions,
                include_moves=cfg.include_moves,
                play_column_margin=cfg.play_column_margin,
            ),
        )
        result.expanded_nodes += enumeration.expanded_nodes
        if enumeration.truncated:
            result.truncated = True
        for solution in enumeration.solutions:
            actions = tuple(solution.actions)
            if len(actions) > remaining:
                continue
            child = env.clone_for_search()
            legal = True
            for action in actions:
                _, step = child.search_step(action)
                if not step.legal:
                    legal = False
                    break
            if not legal or child.state is None:
                continue
            scored.append(
                (
                    _score_state(child, cfg, None),
                    actions,
                    tuple(solution.readables),
                )
            )
        if scored:
            break
    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        (actions, readables)
        for _, actions, readables in scored[: cfg.wave_solutions]
    ]


def _solve_boss_wave(
    env: CheckmateBattleEnv,
    cfg: RouteSearchConfig,
    result: RouteSearchResult,
    boss_index: int | None,
    remaining: int,
    started: float,
) -> list[tuple[tuple[dict[str, Any], ...], tuple[str, ...]]]:
    state = env.state
    assert state is not None
    target_wave = state.wave_index
    global_cfg = _boss_global_config(cfg)
    solutions: dict[
        str, tuple[float, tuple[dict[str, Any], ...], tuple[str, ...]]
    ] = {}
    seen = {_state_key(env)}
    beam: list[
        tuple[CheckmateBattleEnv, tuple[dict[str, Any], ...], tuple[str, ...]]
    ] = [(env.clone_for_search(), (), ())]
    max_depth = min(cfg.boss_action_caps[-1], remaining)
    total_nodes = 0
    for _ in range(max_depth):
        if not beam:
            break
        if time.perf_counter() - started >= cfg.time_limit_seconds:
            result.truncated = True
            break
        depth_nodes = 0
        children: list[
            tuple[
                float,
                CheckmateBattleEnv,
                tuple[dict[str, Any], ...],
                tuple[str, ...],
            ]
        ] = []
        for node, action_path, readable_path in beam:
            for action in _global_candidate_actions(node, global_cfg):
                if depth_nodes >= cfg.boss_node_budget:
                    break
                child = node.clone_for_search()
                _, step = child.search_step(action)
                depth_nodes += 1
                if not step.legal:
                    continue
                next_actions = action_path + (action,)
                next_readables = readable_path + (
                    _describe_action(node, action),
                )
                if child.state is None:
                    continue
                if child.state.terminal:
                    if child.state.result == "WIN":
                        key = _state_key(child)
                        solutions[key] = (
                            _score_state(child, cfg, boss_index),
                            next_actions,
                            next_readables,
                        )
                    continue
                if child.state.wave_index > target_wave:
                    key = _state_key(child)
                    solutions[key] = (
                        _score_state(child, cfg, boss_index),
                        next_actions,
                        next_readables,
                    )
                    continue
                key = _state_key(child)
                if key in seen:
                    continue
                seen.add(key)
                children.append(
                    (
                        _boss_score(child, cfg, boss_index),
                        child,
                        next_actions,
                        next_readables,
                    )
                )
            if (
                depth_nodes >= cfg.boss_node_budget
                or len(solutions) >= cfg.boss_solutions
            ):
                break
        total_nodes += depth_nodes
        result.expanded_nodes += depth_nodes
        if total_nodes >= cfg.boss_node_budget:
            result.truncated = True
            break
        if len(solutions) >= cfg.boss_solutions:
            break
        if not children:
            break
        children.sort(key=lambda item: item[0], reverse=True)
        beam = [
            (child, actions, readables)
            for _, child, actions, readables in children[: cfg.boss_beam_width]
        ]
    ordered = sorted(
        solutions.values(),
        key=lambda item: (item[0], -len(item[1])),
        reverse=True,
    )
    return [
        (actions, readables)
        for _, actions, readables in ordered[: cfg.boss_solutions]
    ]


def _record_route(
    env: CheckmateBattleEnv,
    actions: tuple[dict[str, Any], ...],
    readables: tuple[str, ...],
    wave_entries: tuple[dict[str, Any], ...],
    result: RouteSearchResult,
) -> None:
    state = env.state
    if state is None:
        return
    if any(route.actions == list(actions) for route in result.routes):
        return
    result.routes.append(
        RouteSolution(
            route_id="",
            seed=result.seed,
            actions=[copy.deepcopy(action) for action in actions],
            readables=list(readables),
            action_count=len(actions),
            turns=state.turn_index,
            player_hp=state.player_hp,
            alert=state.alert.value,
            ability_charge=state.ability_charge,
            cards_drawn=int(state.runtime.get("total_cards_drawn", 0)),
            post_state=_post_state(state),
            wave_entries=[dict(entry) for entry in wave_entries],
        )
    )
    result.best_wave = max(result.best_wave, len(state.waves))


def _dedupe_routes(result: RouteSearchResult) -> None:
    unique: dict[tuple[str, ...], RouteSolution] = {}
    for route in result.routes:
        key = tuple(
            json.dumps(action, sort_keys=True, ensure_ascii=False)
            for action in route.actions
        )
        unique.setdefault(key, route)
    routes = sorted(
        unique.values(),
        key=lambda route: (-route.player_hp, route.action_count),
    )
    for index, route in enumerate(routes, start=1):
        route.route_id = f"{Path(result.scenario).stem}-{result.seed}-{index:02d}"
    result.routes = routes


def _is_boss_wave(wave: Any) -> bool:
    return any(spawn.enemy_id in ALL_BOSS_IDS for spawn in wave.spawns)


def _next_boss_wave(state: Any, start: int) -> int | None:
    for index in range(start, len(state.waves)):
        if _is_boss_wave(state.waves[index]):
            return index
    return None


def _boss_global_config(cfg: RouteSearchConfig) -> GlobalSearchConfig:
    return GlobalSearchConfig(
        beam_width=cfg.boss_beam_width,
        max_depth=cfg.boss_action_caps[-1],
        max_nodes=cfg.boss_node_budget,
        max_solutions=cfg.boss_solutions,
        include_moves=cfg.include_moves,
        play_column_margin=cfg.play_column_margin,
        boss_hp_weight=2_000.0,
        charge_weight=250.0,
        own_hp_weight=120.0,
        boss_burst_weight=400.0,
        boss_lethal_bonus=2_000_000.0,
        boss_own_hp_weight=60.0,
        rook_atk_weight=120.0,
        pre_boss_charge_weight=250.0,
    )


def _score_state(
    env: CheckmateBattleEnv,
    cfg: RouteSearchConfig,
    boss_wave_index: int | None,
) -> float:
    return _score_with(env, _boss_global_config(cfg), boss_wave_index)


def _boss_score(
    env: CheckmateBattleEnv,
    cfg: RouteSearchConfig,
    boss_wave_index: int | None,
) -> float:
    return _score_with(env, _boss_global_config(cfg), boss_wave_index)


def _score_with(
    env: CheckmateBattleEnv,
    global_cfg: GlobalSearchConfig,
    boss_wave_index: int | None,
) -> float:
    score = _global_score(env, global_cfg, boss_wave_index)
    state = env.state
    if state is None:
        return score
    board_atk = sum(
        max(0, program.atk)
        for row in state.player_board
        for program in row
        if program is not None and program.def_id != "checkmate"
    )
    score += board_atk * 25.0
    score += state.player_hp * 30.0
    score += state.ability_charge * 120.0
    return float(score)
