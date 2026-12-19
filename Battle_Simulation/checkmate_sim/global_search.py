from __future__ import annotations

import copy
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .boss_catalog import ALL_BOSS_IDS
from .checkmate_burst import estimate_checkmate_damage
from .env import CheckmateBattleEnv
from .scenario_yaml import load_training_scenario
from .wave_enumeration import (
    WaveEnumerationConfig,
    _describe_action,
    _post_state,
    _state_key,
    enumerate_wave_clears,
)
from search.evaluate import evaluate


@dataclass(frozen=True)
class GlobalSearchConfig:
    """Beam search over whole-scenario action sequences."""

    beam_width: int = 120
    max_depth: int = 500
    max_nodes: int = 400_000
    max_solutions: int = 20
    time_limit_seconds: float = 900.0
    include_moves: bool = False
    play_column_margin: int = 2
    wave_bonus: float = 5_000.0
    boss_hp_weight: float = 300.0
    charge_weight: float = 5.0
    next_wave_alignment_bonus: float = 40.0
    rook_atk_weight: float = 80.0
    rook_hp_weight: float = 40.0
    rook_low_hp_penalty: float = 150.0
    draw_weight: float = 40.0
    pre_boss_charge_weight: float = 120.0
    pre_boss_board_atk_weight: float = 30.0
    pre_boss_ready_bonus: float = 800.0
    own_hp_weight: float = 1.0
    boss_own_hp_weight: float = 0.0
    boss_burst_weight: float = 80.0
    boss_lethal_bonus: float = 25_000.0
    wave_solutions: int = 8
    wave_beam_width: int = 6
    wave_node_budget: int = 12_000
    restarts: int = 1
    workers: int = 1
    random_jitter: float = 0.0


@dataclass
class GlobalClear:
    actions: list[dict[str, Any]]
    readables: list[str]
    action_count: int
    turns: int
    player_hp: int
    alert: int
    ability_charge: int
    score: float
    cards_drawn: int = 0
    post_state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions": self.actions,
            "readable": self.readables,
            "action_count": self.action_count,
            "turns": self.turns,
            "player_hp": self.player_hp,
            "alert": self.alert,
            "ability_charge": self.ability_charge,
            "score": round(self.score, 2),
            "cards_drawn": self.cards_drawn,
            "post_state": self.post_state,
        }


@dataclass
class GlobalSearchResult:
    scenario: str
    clears: list[GlobalClear] = field(default_factory=list)
    expanded_nodes: int = 0
    visited_states: int = 0
    best_wave: int = 0
    truncated: bool = False
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "clears": [clear.to_dict() for clear in self.clears],
            "expanded_nodes": self.expanded_nodes,
            "visited_states": self.visited_states,
            "best_wave": self.best_wave,
            "truncated": self.truncated,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }


def _default_enemy_csv(scenario_path: Path) -> Path | None:
    for ancestor in scenario_path.resolve().parents:
        candidate = (
            ancestor
            / "enemy_data"
            / "quantum_protocol_enemy_cards_sim.csv"
        )
        if candidate.exists():
            return candidate
    return None


def _run_restart_task(
    job: tuple[dict[str, Any], dict[str, Any], GlobalSearchConfig, int, int | None],
) -> GlobalSearchResult:
    battle_def, metadata, cfg, seed, boss_wave_index = job
    started = time.perf_counter()
    result = GlobalSearchResult(scenario="")
    seen: set[str] = set()
    env = CheckmateBattleEnv()
    env.reset(
        copy.deepcopy(battle_def),
        seed=seed,
        config=metadata["battle_config"],
    )
    _run_beam(
        env,
        cfg,
        result,
        seen,
        started,
        random.Random(seed),
        boss_wave_index,
    )
    result.elapsed_seconds = time.perf_counter() - started
    result.visited_states = len(seen)
    return result


def search_global_clears(
    scenario_path: str | Path,
    config: GlobalSearchConfig | None = None,
    *,
    seed: int | None = None,
    enemy_csv: str | Path | None = None,
) -> GlobalSearchResult:
    """Search complete runs for one scenario and return up to max_solutions."""
    cfg = config or GlobalSearchConfig()
    scenario_path = Path(scenario_path)
    if enemy_csv is None:
        candidate = _default_enemy_csv(scenario_path)
        if candidate is not None:
            enemy_csv = candidate
    battle_def, metadata = load_training_scenario(
        scenario_path, enemy_csv=enemy_csv
    )
    boss_wave_index = _find_boss_wave(battle_def)
    base_seed = int(metadata["seed"] if seed is None else seed)
    started = time.perf_counter()
    result = GlobalSearchResult(scenario=str(scenario_path))
    restart_count = max(1, cfg.restarts)
    jobs = [
        (battle_def, metadata, cfg, base_seed + restart, boss_wave_index)
        for restart in range(restart_count)
    ]
    if cfg.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(
            max_workers=min(cfg.workers, len(jobs))
        ) as pool:
            parts = list(pool.map(_run_restart_task, jobs))
    else:
        parts = [_run_restart_task(job) for job in jobs]

    for part in parts:
        result.clears.extend(part.clears)
        result.expanded_nodes += part.expanded_nodes
        result.visited_states += part.visited_states
        result.best_wave = max(result.best_wave, part.best_wave)
        result.truncated = result.truncated or part.truncated

    result.elapsed_seconds = time.perf_counter() - started
    unique: dict[tuple[str, ...], GlobalClear] = {}
    for clear in result.clears:
        key = tuple(
            json.dumps(action, sort_keys=True, ensure_ascii=False)
            for action in clear.actions
        )
        unique.setdefault(key, clear)
    result.clears = list(unique.values())
    result.clears.sort(
        key=lambda clear: (-clear.player_hp, clear.action_count)
    )
    result.clears = result.clears[: cfg.max_solutions]
    return result


def search_global_clears_by_wave(
    scenario_path: str | Path,
    config: GlobalSearchConfig | None = None,
    *,
    seed: int | None = None,
    enemy_csv: str | Path | None = None,
) -> GlobalSearchResult:
    """Compose per-wave clears and keep runs that match the wave preferences.

    This is slower per wave than the action-level beam, but it can use the
    complete wave-clear enumeration and therefore keeps Rook/draw/burst-setup
    preferences while remaining able to finish hard waves.
    """
    cfg = config or GlobalSearchConfig()
    scenario_path = Path(scenario_path)
    if enemy_csv is None:
        candidate = _default_enemy_csv(scenario_path)
        if candidate is not None:
            enemy_csv = candidate
    battle_def, metadata = load_training_scenario(
        scenario_path, enemy_csv=enemy_csv
    )
    boss_wave_index = _find_boss_wave(battle_def)
    base_seed = int(metadata["seed"] if seed is None else seed)
    started = time.perf_counter()
    result = GlobalSearchResult(scenario=str(scenario_path))
    seen: set[str] = set()

    for restart in range(max(1, cfg.restarts)):
        if len(result.clears) >= cfg.max_solutions:
            break
        env = CheckmateBattleEnv()
        env.reset(
            copy.deepcopy(battle_def),
            seed=base_seed + restart,
            config=metadata["battle_config"],
        )
        beam: list[
            tuple[
                CheckmateBattleEnv,
                tuple[dict[str, Any], ...],
                tuple[str, ...],
            ]
        ] = [(env.clone_for_search(), (), ())]
        for wave_index in range(len(battle_def["waves"])):
            if not beam:
                break
            if time.perf_counter() - started >= cfg.time_limit_seconds:
                result.truncated = True
                break
            if result.expanded_nodes >= cfg.max_nodes:
                result.truncated = True
                break
            children: list[
                tuple[
                    float,
                    CheckmateBattleEnv,
                    tuple[dict[str, Any], ...],
                    tuple[str, ...],
                ]
            ] = []
            for node, action_path, readable_path in beam:
                solve = _solve_one_wave(node, cfg)
                result.expanded_nodes += solve.expanded_nodes
                if not solve.solutions:
                    continue
                for solution in solve.solutions:
                    child = node.clone()
                    legal = True
                    for action in solution.actions:
                        _, step = child.step(action)
                        if not step.legal:
                            legal = False
                            break
                    if not legal:
                        continue
                    if child.state.terminal:
                        if child.state.result == "WIN":
                            result.best_wave = max(
                                result.best_wave, len(child.state.waves)
                            )
                            result.clears.append(
                                _global_clear_from_env(
                                    child,
                                    action_path + tuple(solution.actions),
                                    readable_path + tuple(solution.readables),
                                    cfg,
                                    boss_wave_index,
                                )
                            )
                        continue
                    if child.state.wave_index != wave_index + 1:
                        continue
                    state_key = _state_key(child)
                    if state_key in seen:
                        continue
                    seen.add(state_key)
                    children.append(
                        (
                            _score(child, cfg, boss_wave_index),
                            child,
                            action_path + tuple(solution.actions),
                            readable_path + tuple(solution.readables),
                        )
                    )
            if not children:
                break
            children.sort(key=lambda item: item[0], reverse=True)
            beam = [
                (child, actions, readables)
                for _, child, actions, readables in children[
                    : cfg.wave_beam_width
                ]
            ]
            result.best_wave = max(
                result.best_wave,
                max(child.state.wave_index + 1 for child, _, _ in beam),
            )

    result.elapsed_seconds = time.perf_counter() - started
    result.visited_states = len(seen)
    _dedupe_clears(result, cfg)
    return result


def _solve_one_wave(
    env: CheckmateBattleEnv,
    cfg: GlobalSearchConfig,
):
    result = None
    for max_actions in (12, 20, 32, 44):
        result = enumerate_wave_clears(
            env,
            WaveEnumerationConfig(
                max_actions=max_actions,
                max_nodes=cfg.wave_node_budget,
                max_solutions=cfg.wave_solutions,
                rank_by="discovery",
            ),
        )
        if result.solutions:
            return result
    return result


def _global_clear_from_env(
    env: CheckmateBattleEnv,
    actions: tuple[dict[str, Any], ...],
    readables: tuple[str, ...],
    cfg: GlobalSearchConfig,
    boss_wave_index: int | None,
) -> GlobalClear:
    state = env.state
    assert state is not None
    return GlobalClear(
        actions=[copy.deepcopy(action) for action in actions],
        readables=list(readables),
        action_count=len(actions),
        turns=state.turn_index,
        player_hp=state.player_hp,
        alert=state.alert.value,
        ability_charge=state.ability_charge,
        score=_score(env, cfg, boss_wave_index),
        cards_drawn=int(state.runtime.get("total_cards_drawn", 0)),
        post_state=_post_state(state),
    )


def _dedupe_clears(
    result: GlobalSearchResult,
    cfg: GlobalSearchConfig,
) -> None:
    unique: dict[tuple[str, ...], GlobalClear] = {}
    for clear in result.clears:
        key = tuple(
            json.dumps(action, sort_keys=True, ensure_ascii=False)
            for action in clear.actions
        )
        unique.setdefault(key, clear)
    result.clears = list(unique.values())
    result.clears.sort(
        key=lambda clear: (-clear.player_hp, clear.action_count)
    )
    result.clears = result.clears[: cfg.max_solutions]


def _run_beam(
    env: CheckmateBattleEnv,
    cfg: GlobalSearchConfig,
    result: GlobalSearchResult,
    seen: set[str],
    started: float,
    rng: random.Random,
    boss_wave_index: int | None,
) -> None:
    beam: list[tuple[CheckmateBattleEnv, tuple[dict[str, Any], ...], tuple[str, ...]]] = [
        (env.clone_for_search(), (), ())
    ]
    for depth in range(cfg.max_depth):
        if not beam:
            return
        if time.perf_counter() - started >= cfg.time_limit_seconds:
            result.truncated = True
            return
        if result.expanded_nodes >= cfg.max_nodes:
            result.truncated = True
            return
        candidates: list[
            tuple[
                float,
                CheckmateBattleEnv,
                tuple[dict[str, Any], ...],
                tuple[str, ...],
            ]
        ] = []
        for node, action_path, readable_path in beam:
            if time.perf_counter() - started >= cfg.time_limit_seconds:
                result.truncated = True
                return
            if node.state.terminal:
                if node.state.result == "WIN":
                    _record_clear(
                        node,
                        action_path,
                        readable_path,
                        cfg,
                        result,
                        boss_wave_index,
                    )
                continue
            for action in _candidate_actions(node, cfg):
                if result.expanded_nodes >= cfg.max_nodes:
                    result.truncated = True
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
                if step.terminal and step.result == "WIN":
                    _record_clear(
                        child,
                        next_actions,
                        next_readables,
                        cfg,
                        result,
                        boss_wave_index,
                    )
                    continue
                state_key = _state_key(child)
                if state_key in seen:
                    continue
                seen.add(state_key)
                score = _score(child, cfg, boss_wave_index) + rng.uniform(
                    0.0, cfg.random_jitter
                )
                candidates.append(
                    (score, child, next_actions, next_readables)
                )
            if result.expanded_nodes >= cfg.max_nodes:
                break
        if not candidates:
            return
        candidates.sort(key=lambda item: item[0], reverse=True)
        beam = [
            (child, actions, readables)
            for _, child, actions, readables in candidates[: cfg.beam_width]
        ]
        result.best_wave = max(
            result.best_wave,
            max(child.state.wave_index + 1 for child, _, _ in beam),
        )
        if len(result.clears) >= cfg.max_solutions:
            return


def _record_clear(
    env: CheckmateBattleEnv,
    actions: tuple[dict[str, Any], ...],
    readables: tuple[str, ...],
    cfg: GlobalSearchConfig,
    result: GlobalSearchResult,
    boss_wave_index: int | None,
) -> None:
    state = env.state
    if state is None:
        return
    result.clears.append(
        GlobalClear(
            actions=[copy.deepcopy(action) for action in actions],
            readables=list(readables),
            action_count=len(actions),
            turns=state.turn_index,
            player_hp=state.player_hp,
            alert=state.alert.value,
            ability_charge=state.ability_charge,
            score=_score(env, cfg, boss_wave_index),
            cards_drawn=int(state.runtime.get("total_cards_drawn", 0)),
            post_state=_post_state(state),
        )
    )


def _candidate_actions(
    env: CheckmateBattleEnv,
    cfg: GlobalSearchConfig,
) -> list[dict[str, Any]]:
    state = env.state
    if state is None:
        return []
    actions = env.get_legal_actions(include_moves=cfg.include_moves)
    enemy_cols = {
        program.col
        for row in state.enemy_board
        for program in row
        if program is not None and program.hp > 0
    }
    filtered: list[dict[str, Any]] = []
    seen_play: set[tuple[str, int, int]] = set()
    for action in actions:
        action_type = action["type"]
        if action_type == "PASS":
            continue
        if action_type == "PLAY_CARD":
            params = action["params"]
            hand_index = params.get("hand_index")
            if not isinstance(hand_index, int) or not 0 <= hand_index < len(state.hand):
                continue
            def_id = state.hand[hand_index].def_id
            row = int(params.get("row", 0))
            col = int(params.get("col", 0))
            if (
                def_id not in {"queen", "king"}
                and enemy_cols
                and not any(
                    abs(col - enemy_col) <= cfg.play_column_margin
                    for enemy_col in enemy_cols
                )
            ):
                continue
            play_key = (def_id, row, col)
            if play_key in seen_play:
                continue
            seen_play.add(play_key)
        filtered.append(action)
    if not filtered:
        filtered = list(actions)
    return filtered


def _find_boss_wave(battle_def: dict[str, Any]) -> int | None:
    for index, wave in enumerate(battle_def.get("waves", [])):
        for spawn in wave.get("spawns", []):
            if spawn.get("enemy_id") in ALL_BOSS_IDS:
                return index
    return None


def _boss_burst_damage(state: Any, boss: Any) -> int:
    """CHECKMATE damage currently available at the boss position.

    A charge-0 board is not a burst window, so it scores zero; this keeps the
    normal boss fight unchanged while rewarding a real setup with 5 charge.
    """
    if state.ability_charge < state.config.checkmate_charge_cost:
        return 0
    if not any(cell is None for row in state.player_board for cell in row):
        return 0
    return estimate_checkmate_damage(state)


def _score(
    env: CheckmateBattleEnv,
    cfg: GlobalSearchConfig,
    boss_wave_index: int | None,
) -> float:
    state = env.state
    if state is None:
        return -1_000_000.0
    boss_hp = sum(
        program.hp
        for row in state.enemy_board
        for program in row
        if program is not None and program.def_id in ALL_BOSS_IDS
    )
    score = evaluate(state)
    score += state.player_hp * cfg.own_hp_weight
    score += state.wave_index * cfg.wave_bonus
    score += state.ability_charge * cfg.charge_weight
    score -= boss_hp * cfg.boss_hp_weight
    score += int(state.runtime.get("total_cards_drawn", 0)) * cfg.draw_weight

    boss = next(
        (
            program
            for row in state.enemy_board
            for program in row
            if program is not None and program.def_id in ALL_BOSS_IDS
        ),
        None,
    )
    if boss is not None:
        score += state.player_hp * cfg.boss_own_hp_weight
        burst = _boss_burst_damage(state, boss)
        # Holding Checkmate is only rewarded once the burst is actually lethal;
        # nonlethal potential must not outrank real boss damage.
        if burst >= boss.hp:
            score += burst * cfg.boss_burst_weight
            score += cfg.boss_lethal_bonus

    player_programs = [
        program
        for row in state.player_board
        for program in row
        if program is not None
    ]
    rooks = [
        program for program in player_programs if program.def_id == "rook"
    ]
    rook_atk = sum(program.atk for program in rooks)
    rook_hp = sum(program.hp for program in rooks)
    score += rook_atk * cfg.rook_atk_weight
    has_bishop_in_hand = any(
        card.def_id == "bishop" for card in state.hand
    )
    if has_bishop_in_hand:
        score += rook_hp * cfg.rook_hp_weight
    else:
        # Without a Bishop in hand, 2 HP is the safe floor; below that the
        # Rook dies to a normal 2-damage hit and is penalized.
        for rook in rooks:
            if rook.hp < 2:
                score -= (2 - rook.hp) * cfg.rook_low_hp_penalty

    if (
        boss_wave_index is not None
        and state.wave_index == boss_wave_index - 1
    ):
        score += state.ability_charge * cfg.pre_boss_charge_weight
        score += (
            sum(max(0, program.atk) for program in player_programs)
            * cfg.pre_boss_board_atk_weight
        )
        has_empty_cell = any(
            cell is None for row in state.player_board for cell in row
        )
        if state.ability_charge >= state.config.checkmate_charge_cost and has_empty_cell:
            score += cfg.pre_boss_ready_bonus
    if state.wave_index + 1 < len(state.waves):
        next_cols = {
            spawn.col
            for spawn in state.waves[state.wave_index + 1].spawns
        }
        aligned = sum(
            1
            for program in player_programs
            if program.col in next_cols
        )
        score += aligned * cfg.next_wave_alignment_bonus
    return float(score)
