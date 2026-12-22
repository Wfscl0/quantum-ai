from __future__ import annotations

import copy
import hashlib
import itertools
import json
import random
from collections import Counter
from dataclasses import asdict, fields
from typing import Any

from .alert import (
    alert_dict,
    apply_alert_to_enemy_initial_countdown,
    compute_alert_level,
    resolve_alert_end_of_turn,
)
from .action_log import (
    append_action_snapshot,
    export_action_log_markdown,
    get_action_log,
    render_action_log_markdown,
)
from .cards import CHECKMATE_DEFAULT_DECK, get_card_def
from .boss_catalog import ALL_BOSS_IDS, is_boss_summon
from .enemies import create_enemy, get_default_countdown
from .models import (
    Action,
    ActionType,
    AlertState,
    BattleConfig,
    BattleState,
    CardInstance,
    LogEntry,
    SpawnDef,
    StepResult,
    WaveDef,
)
from .resolver import (
    attack_target,
    create_player_program,
    emit,
    enemy_programs,
    execute_enemy_turn,
    find_program,
    get_card_for_program,
    legal_targets_for_pattern,
    manual_pattern,
    player_programs,
    process_deaths,
    process_event_queue,
    remove_executed_program,
    resolve_init,
    resolve_king_reload,
    resolve_manual,
)
from .serialization import state_from_dict, state_to_dict, tupleize
from .zones import draw_cards
from .enemy_effects import (
    clear_enemy_trash,
    enemy_zones,
    move_program,
    on_cards_drawn,
    on_enemy_spawned,
    on_player_card_played,
    on_player_effect_triggered,
    on_turn_draw,
    on_turn_end,
    on_reprogram_used,
    resolve_enemy_execute,
    resolve_enemy_manual,
    resolve_enemy_reactions,
)


SUPPORTED_ACTIONS = {
    "PLAY_CARD",
    "NORMAL_ATTACK",
    "MANUAL_EFFECT",
    "MANUAL_EFFECT_FROM_TRASH",
    "MOVE_PROGRAM",
    "EXECUTE_ROW",
    "TURN_DRAW",
    "PLAY_CHECKMATE",
    "SELECT_CHECKMATE_TARGET",
    "PASS",
}

CHECKMATE_MANUAL_SELECT_PATTERNS = frozenset(
    {"DIAGONAL_FORWARD_ONE", "KNIGHT_MOVE", "DIAGONAL_ANY_DISTANCE"}
)


class CheckmateBattleEnv:
    def __init__(self) -> None:
        self.state: BattleState | None = None
        self._rng = random.Random()
        self._step_events: list[dict[str, Any]] = []

    def reset(
        self,
        battle_def: dict,
        seed: int = 0,
        config: BattleConfig | dict | None = None,
    ) -> dict:
        cfg = self._coerce_config(config)
        self._rng = random.Random(seed)
        rows = cfg.board_rows
        cols = cfg.board_cols
        waves = self._parse_waves(battle_def.get("waves", []))
        deck_ids = self._parse_deck(battle_def.get("deck", "CHECKMATE_DEFAULT"))
        runtime = {
            "inside_checkmate": False,
            "damage_to_enemy_multiplier": 1,
            "id_counter": 0,
            "enemy_catalog": copy.deepcopy(battle_def.get("enemy_catalog", {})),
            "action_log": [],
            "enemy_reactions": [],
            "turn_draw_countdown": cfg.turn_draw_countdown_start,
            "total_cards_drawn": 0,
        }
        deck: list[CardInstance] = []
        for def_id in deck_ids:
            runtime["id_counter"] += 1
            deck.append(
                CardInstance(
                    instance_id=f"card-{runtime['id_counter']:06d}",
                    def_id=def_id,
                    zone="DECK",
                )
            )
        self._rng.shuffle(deck)
        hp = int(battle_def.get("player_hp", 20))
        self.state = BattleState(
            seed=seed,
            rng_state=self._rng.getstate(),
            player_hp=hp,
            player_max_hp=int(battle_def.get("player_max_hp", hp)),
            wave_index=0,
            action_index=0,
            turn_index=0,
            player_board=[[None for _ in range(cols)] for _ in range(rows)],
            enemy_board=[[None for _ in range(cols)] for _ in range(rows)],
            hand=[],
            deck=deck,
            trash=[],
            void=[],
            initial_deck_ids=list(deck_ids),
            ability_charge=int(battle_def.get("ability_charge", 0)),
            ability_charge_max=int(battle_def.get("ability_charge_max", 5)),
            pending_events=[],
            pending_deaths=[],
            waves=waves,
            alert=AlertState(
                enabled=cfg.alert_enabled,
                min_value=cfg.alert_min,
                max_value=cfg.alert_max,
            ),
            terminal=False,
            result=None,
            config=cfg,
            runtime=runtime,
        )
        self._draw(cfg.starting_hand_size)
        if waves:
            self._start_wave(0)
            self._flush_events()
        else:
            self.state.terminal = True
            self.state.result = "WIN"
        self._sync_rng()
        return self.observe()

    def step(
        self,
        action: Action | dict,
        *,
        _search_fast: bool = False,
    ) -> tuple[dict, StepResult]:
        state = self._require_state()
        action_dict = self._coerce_action(action)
        before_hash = "" if _search_fast else self.get_state_hash()
        alert_before = self.get_alert_state()
        wave_before = state.wave_index
        log_start = len(state.log)
        alert_history_start = len(state.alert.history)
        self._step_events = []
        legal, errors = self.validate_action(action_dict)
        if not legal:
            result = StepResult(
                legal=False,
                terminal=state.terminal,
                result=state.result,
                action=action_dict,
                events=[],
                logs=[],
                errors=errors,
                alert_before=alert_before,
                alert_after=self.get_alert_state(),
                alert_events=[],
                wave_before=wave_before,
                wave_after=state.wave_index,
                state_hash_before=before_hash,
                state_hash_after=before_hash,
            )
            return self.observe(exact_checkmate=not _search_fast), result

        snapshot = None if _search_fast else self.serialize()
        try:
            consumes_turn = self._apply_action(action_dict)
            self._resolve_pending()
            if not state.runtime.get("pending_checkmate"):
                self._resolve_enemy_reactions_after_action()
            if consumes_turn and not state.terminal:
                self._end_player_turn()
            state.action_index += 1
            if consumes_turn:
                state.turn_index += 1
                if action_dict["type"] != "TURN_DRAW":
                    state.runtime["turn_draw_countdown"] = max(
                        0,
                        int(
                            state.runtime.get(
                                "turn_draw_countdown",
                                state.config.turn_draw_countdown_start,
                            )
                        )
                        - 1,
                    )
            if (
                state.config.max_actions_per_battle is not None
                and state.action_index >= state.config.max_actions_per_battle
                and not state.terminal
            ):
                state.terminal = True
                state.result = "LOSE"
                state.log.append(
                    LogEntry("BATTLE_LOSE", {"reason": "max_actions_exceeded"})
                )
            if not _search_fast:
                append_action_snapshot(state, action_dict)
            self._rng.setstate(tupleize(state.rng_state))
        except Exception:
            if snapshot is not None:
                self.deserialize(snapshot)
            raise

        after_hash = "" if _search_fast else self.get_state_hash()
        logs = (
            []
            if _search_fast
            else [asdict(item) for item in state.log[log_start:]]
        )
        alert_events = (
            []
            if _search_fast
            else state.alert.history[alert_history_start:]
        )
        result = StepResult(
            legal=True,
            terminal=state.terminal,
            result=state.result,
            action=action_dict,
            events=list(self._step_events),
            logs=logs,
            errors=[],
            alert_before=alert_before,
            alert_after=self.get_alert_state(),
            alert_events=copy.deepcopy(alert_events),
            wave_before=wave_before,
            wave_after=state.wave_index,
            state_hash_before=before_hash,
            state_hash_after=after_hash,
        )
        return self.observe(exact_checkmate=not _search_fast), result

    def search_step(self, action: Action | dict) -> tuple[dict, StepResult]:
        """Apply an action on a disposable search branch without diagnostics."""
        observation, result = self.step(action, _search_fast=True)
        state = self._require_state()
        state.log.clear()
        state.runtime["action_log"] = []
        return observation, result

    def get_legal_actions(self, *, include_moves: bool = True) -> list[dict]:
        state = self._require_state()
        if state.terminal:
            return []
        pending = state.runtime.get("pending_checkmate")
        if isinstance(pending, dict) and pending.get("current_source_id"):
            source_id = str(pending["current_source_id"])
            return [
                {
                    "type": "SELECT_CHECKMATE_TARGET",
                    "params": {
                        "source_id": source_id,
                        "target_id": str(target_id),
                    },
                }
                for target_id in pending.get("legal_target_ids", [])
            ]
        actions: list[dict] = []
        empty_cells = [
            (row, col)
            for row in range(state.config.board_rows)
            for col in range(state.config.board_cols)
            if state.player_board[row][col] is None
        ]
        for hand_index, card in enumerate(state.hand):
            for row, col in empty_cells:
                actions.append(
                    {
                        "type": "PLAY_CARD",
                        "params": {"hand_index": hand_index, "row": row, "col": col},
                    }
                )
        for source in player_programs(state):
            try:
                definition = get_card_def(source.def_id)
            except ValueError:
                definition = None
            if source.active and source.atk > 0 and definition is not None:
                pattern = definition.normal_attack_pattern or "FRONT"
                for target in legal_targets_for_pattern(state, source, pattern):
                    actions.append(
                        {
                            "type": "NORMAL_ATTACK",
                            "params": {
                                "source_id": source.instance_id,
                                "target_id": target.instance_id,
                            },
                        }
                    )
            if source.active and definition is not None and definition.manual_effect:
                pattern = manual_pattern(source)
                if pattern in {"ALL_ENEMIES", "NONE"}:
                    actions.append(
                        {
                            "type": "MANUAL_EFFECT",
                            "params": {"source_id": source.instance_id},
                        }
                    )
                else:
                    for target in legal_targets_for_pattern(state, source, pattern):
                        actions.append(
                            {
                                "type": "MANUAL_EFFECT",
                                "params": {
                                    "source_id": source.instance_id,
                                    "target_id": target.instance_id,
                                },
                            }
                        )
        for card in state.trash:
            if card.def_id == "king":
                actions.append(
                    {
                        "type": "MANUAL_EFFECT_FROM_TRASH",
                        "params": {"card_instance_id": card.instance_id},
                    }
                )
        if include_moves:
            for source in player_programs(state):
                for row in range(state.config.board_rows):
                    for col in range(state.config.board_cols):
                        if row == source.row and col == source.col:
                            continue
                        actions.append(
                            {
                                "type": "MOVE_PROGRAM",
                                "params": {
                                    "source_id": source.instance_id,
                                    "row": row,
                                    "col": col,
                                },
                            }
                        )
        for row in range(state.config.board_rows):
            if any(state.player_board[row]):
                actions.append({"type": "EXECUTE_ROW", "params": {"row": row}})
        draw_countdown = int(
            state.runtime.get(
                "turn_draw_countdown",
                state.config.turn_draw_countdown_start,
            )
        )
        if draw_countdown <= 0:
            actions.append({"type": "TURN_DRAW", "params": {}})
        if state.ability_charge >= state.config.checkmate_charge_cost:
            actions.extend(self._legal_checkmate_actions(empty_cells))
        # PASS models "end the turn": when Turn Draw is due (countdown 0) the
        # game forces TURN_DRAW instead, so PASS is not a legal option then.
        if draw_countdown > 0:
            actions.append({"type": "PASS", "params": {}})
        return actions

    def legal_actions(self) -> list[Action]:
        """Return all legal player operations as strongly typed Actions."""
        return [Action.from_dict(item) for item in self.get_legal_actions()]

    def apply_action(self, action: Action) -> tuple[dict, StepResult]:
        """Apply a typed Action. Legacy callers may continue using step(dict)."""
        if not isinstance(action, Action):
            raise TypeError("apply_action() requires an Action")
        return self.step(action)

    def validate_action(
        self, action: Action | dict
    ) -> tuple[bool, list[str]]:
        state = self._require_state()
        try:
            data = self._coerce_action(action)
        except (TypeError, ValueError) as exc:
            return False, [str(exc)]
        errors: list[str] = []
        action_type = data["type"]
        params = data["params"]
        if state.terminal:
            errors.append("battle is terminal")
            return False, errors
        if action_type not in SUPPORTED_ACTIONS:
            return False, [f"unsupported action type: {action_type}"]

        pending = state.runtime.get("pending_checkmate")
        if isinstance(pending, dict) and pending.get("current_source_id"):
            if action_type != "SELECT_CHECKMATE_TARGET":
                return False, [
                    "pending checkmate target selection must be resolved first"
                ]
            expected_source = str(pending["current_source_id"])
            source_id = params.get("source_id")
            if source_id is not None and str(source_id) != expected_source:
                errors.append("source_id does not match current pending checkmate source")
            target_id = params.get("target_id")
            legal_ids = [str(tid) for tid in pending.get("legal_target_ids", [])]
            if not target_id or str(target_id) not in legal_ids:
                errors.append("target_id is not a legal target for current pending checkmate source")
            elif find_program(state, str(target_id)) is None:
                errors.append("target is no longer on the board")
            return not errors, errors
        if action_type == "SELECT_CHECKMATE_TARGET":
            return False, ["no pending checkmate target selection"]

        if action_type == "PLAY_CARD":
            index = params.get("hand_index")
            if not isinstance(index, int) or not 0 <= index < len(state.hand):
                errors.append("hand_index is out of range")
            self._validate_empty_player_cell(params, errors)
        elif action_type in {"NORMAL_ATTACK", "MANUAL_EFFECT"}:
            source = find_program(state, str(params.get("source_id", "")))
            if source is None or source.owner != "PLAYER":
                errors.append("source must be on the player board")
            elif not source.active:
                errors.append("source is not active")
            elif action_type == "NORMAL_ATTACK":
                try:
                    definition = get_card_def(source.def_id)
                except ValueError:
                    errors.append("source has no supported player normal attack")
                    definition = None
                if source.atk <= 0:
                    errors.append("source attack must be greater than zero")
                elif definition is not None:
                    self._validate_target(
                        source,
                        params.get("target_id"),
                        definition.normal_attack_pattern or "FRONT",
                        errors,
                    )
            else:
                try:
                    definition = get_card_def(source.def_id)
                except ValueError:
                    definition = None
                if definition is None or not definition.manual_effect:
                    errors.append("source has no manual effect")
                else:
                    pattern = manual_pattern(source)
                    if pattern not in {"ALL_ENEMIES", "NONE"}:
                        self._validate_target(
                            source, params.get("target_id"), pattern, errors
                        )
        elif action_type == "MANUAL_EFFECT_FROM_TRASH":
            card_id = params.get("card_instance_id")
            card = next(
                (item for item in state.trash if item.instance_id == card_id), None
            )
            if card is None or card.def_id != "king":
                errors.append("card must be King in trash")
        elif action_type == "MOVE_PROGRAM":
            source = find_program(state, str(params.get("source_id", "")))
            if source is None or source.owner != "PLAYER":
                errors.append("source must be on the player board")
            row = params.get("row")
            col = params.get("col")
            if not isinstance(row, int) or not isinstance(col, int):
                errors.append("row and col must be integers")
            elif not (
                0 <= row < state.config.board_rows
                and 0 <= col < state.config.board_cols
            ):
                errors.append("destination is out of bounds")
            elif source is not None and row == source.row and col == source.col:
                errors.append("destination must differ from source")
        elif action_type == "EXECUTE_ROW":
            row = params.get("row")
            if not isinstance(row, int) or not 0 <= row < state.config.board_rows:
                errors.append("row is out of range")
            elif not any(state.player_board[row]):
                errors.append("row has no programs")
        elif action_type == "TURN_DRAW":
            if int(
                state.runtime.get(
                    "turn_draw_countdown",
                    state.config.turn_draw_countdown_start,
                )
            ) > 0:
                errors.append("turn draw is only available when its countdown is 0")
        elif action_type == "PASS":
            if int(
                state.runtime.get(
                    "turn_draw_countdown",
                    state.config.turn_draw_countdown_start,
                )
            ) <= 0:
                errors.append("pass is not legal when turn draw countdown is 0")
        elif action_type == "PLAY_CHECKMATE":
            if state.ability_charge < state.config.checkmate_charge_cost:
                errors.append("insufficient ability charge")
            self._validate_empty_player_cell(params, errors)
            interactive = bool(
                params.get(
                    "interactive",
                    state.config.checkmate_interactive_target_selection,
                )
            )
            if not interactive:
                manual_targets = params.get("manual_targets", {})
                if not isinstance(manual_targets, dict):
                    errors.append("manual_targets must be an object")
                else:
                    for source in self._checkmate_manual_sources():
                        pattern = manual_pattern(source)
                        if pattern in {"ALL_ENEMIES", "NONE"}:
                            continue
                        if not legal_targets_for_pattern(state, source, pattern):
                            continue
                        target_id = manual_targets.get(source.instance_id)
                        self._validate_target(source, target_id, pattern, errors)
        return not errors, errors

    def preview_action(self, action: Action | dict) -> dict:
        preview = self.clone()
        obs, result = preview.step(action)
        return {"observation": obs, "result": result.to_dict()}

    def observe(self, *, exact_checkmate: bool = True) -> dict:
        state = self._require_state()
        from .checkmate_burst import burst_observation, checkmate_lethal_now

        enemy_zones = copy.deepcopy(
            state.runtime.get(
                "enemy_zones", {"trash": [], "void": [], "deck": []}
            )
        )
        deck_types = [
            {"def_id": def_id, "count": count}
            for def_id, count in sorted(
                Counter(card.def_id for card in state.deck).items()
            )
        ]
        next_wave_index = state.wave_index + 1
        next_wave = (
            state.waves[next_wave_index]
            if next_wave_index < len(state.waves)
            else None
        )
        observation = {
            "player": {"hp": state.player_hp, "max_hp": state.player_max_hp},
            "battle": {
                "wave_index": state.wave_index,
                "action_index": state.action_index,
                "turn_index": state.turn_index,
                "terminal": state.terminal,
                "result": state.result,
            },
            "alert": {
                "enabled": state.alert.enabled,
                "value": state.alert.value,
                "level": state.alert.level,
                "warning": state.alert.warning,
                "max_value": state.alert.max_value,
                "decreased_this_turn": state.alert.decreased_this_turn,
                "increased_this_turn": state.alert.increased_this_turn,
                "penalty_this_turn": state.alert.penalty_this_turn,
                "ticks_total": state.alert.ticks_total,
                "ticks_this_wave": state.alert.ticks_this_wave,
            },
            "threat": {
                "value": state.alert.value,
                "level": state.alert.level,
                "max_value": state.alert.max_value,
                "warning": state.alert.warning,
            },
            "threat_level": state.alert.level,
            "ability": {
                "charge": state.ability_charge,
                "charge_max": state.ability_charge_max,
            },
            "checkmate": {
                "charge": state.ability_charge,
                "charge_max": state.ability_charge_max,
                "ready": (
                    state.ability_charge >= state.config.checkmate_charge_cost
                ),
            },
            "hand": [asdict(card) for card in state.hand],
            "hand_limit": state.config.hand_limit,
            "turn_draw": {
                "countdown": int(
                    state.runtime.get(
                        "turn_draw_countdown",
                        state.config.turn_draw_countdown_start,
                    )
                ),
                "start": state.config.turn_draw_countdown_start,
                "ready": int(
                    state.runtime.get(
                        "turn_draw_countdown",
                        state.config.turn_draw_countdown_start,
                    )
                )
                <= 0,
            },
            "total_cards_drawn": int(
                state.runtime.get("total_cards_drawn", 0)
            ),
            "deck_count": len(state.deck),
            "deck_top": asdict(state.deck[-1]) if state.deck else None,
            "deck_types": deck_types,
            "draw_pile": {
                "top": asdict(state.deck[-1]) if state.deck else None,
                "count": len(state.deck),
                "types": deck_types,
                "order_known": False,
            },
            "trash": [asdict(card) for card in state.trash],
            "player_trash": [asdict(card) for card in state.trash],
            "void": [asdict(card) for card in state.void],
            "enemy_trash": enemy_zones["trash"],
            "discard_piles": {
                "player": [asdict(card) for card in state.trash],
                "enemy": enemy_zones["trash"],
            },
            "enemy_zones": enemy_zones,
            "next_wave": (
                {
                    "wave_index": next_wave_index,
                    # The next wave is only public as placement, not as enemy
                    # identities; normal play cannot inspect the spawn types.
                    "enemy_positions": [
                        {"row": spawn.row, "col": spawn.col}
                        for spawn in next_wave.spawns
                    ],
                }
                if next_wave is not None
                else None
            ),
            "player_board": self._board_observation(state.player_board),
            "enemy_board": self._board_observation(state.enemy_board),
            "pending_checkmate": self.get_pending_checkmate(),
        }
        observation.update(burst_observation(state))
        if exact_checkmate:
            observation["checkmate_lethal_now"] = checkmate_lethal_now(self)
        return observation

    def get_pending_checkmate(self) -> dict[str, Any] | None:
        """Return the active interactive Checkmate manual target prompt, if any."""
        state = self._require_state()
        pending = state.runtime.get("pending_checkmate")
        if not isinstance(pending, dict) or not pending.get("current_source_id"):
            return None
        source_id = str(pending["current_source_id"])
        source = find_program(state, source_id)
        legal_ids = [str(tid) for tid in pending.get("legal_target_ids", [])]
        legal_targets = []
        for tid in legal_ids:
            target = find_program(state, tid)
            if target is not None:
                legal_targets.append(
                    {
                        "instance_id": target.instance_id,
                        "def_id": target.def_id,
                        "name": target.name,
                        "row": target.row,
                        "col": target.col,
                        "hp": target.hp,
                        "max_hp": target.max_hp,
                    }
                )
        return {
            "active": True,
            "checkmate_id": str(pending.get("checkmate_id", "")),
            "source_id": source_id,
            "source_def_id": source.def_id if source is not None else None,
            "source_row": source.row if source is not None else None,
            "source_col": source.col if source is not None else None,
            "pattern": str(pending.get("pattern", "")),
            "legal_target_ids": legal_ids,
            "legal_targets": legal_targets,
            "remaining_source_ids": [
                str(sid) for sid in pending.get("remaining_source_ids", [])
            ],
        }

    def get_checkmate_target_prompts(self) -> list[dict[str, Any]]:
        """Preview board pieces that require manual target selection on PLAY_CHECKMATE."""
        state = self._require_state()
        prompts: list[dict[str, Any]] = []
        for source in self._checkmate_manual_sources():
            pattern = manual_pattern(source)
            if pattern not in CHECKMATE_MANUAL_SELECT_PATTERNS:
                continue
            targets = legal_targets_for_pattern(state, source, pattern)
            if not targets:
                continue
            prompts.append(
                {
                    "source_id": source.instance_id,
                    "source_def_id": source.def_id,
                    "source_row": source.row,
                    "source_col": source.col,
                    "pattern": pattern,
                    "legal_target_ids": [t.instance_id for t in targets],
                    "legal_targets": [
                        {
                            "instance_id": t.instance_id,
                            "def_id": t.def_id,
                            "name": t.name,
                            "row": t.row,
                            "col": t.col,
                            "hp": t.hp,
                            "max_hp": t.max_hp,
                        }
                        for t in targets
                    ],
                }
            )
        return prompts

    def select_checkmate_target(
        self, target_id: str, source_id: str | None = None
    ) -> tuple[dict, StepResult]:
        """Select a target for the currently pending interactive Checkmate piece."""
        pending = self.get_pending_checkmate()
        resolved_source = (
            source_id
            if source_id is not None
            else (pending["source_id"] if pending is not None else "")
        )
        return self.step(
            {
                "type": "SELECT_CHECKMATE_TARGET",
                "params": {
                    "source_id": resolved_source,
                    "target_id": target_id,
                },
            }
        )

    def get_external_state(self) -> dict:
        """Return the stable public information contract for external clients."""
        return self.observe()

    def serialize(self) -> dict:
        state = self._require_state()
        return state_to_dict(state, self._jsonable_rng_state(state.rng_state))

    def deserialize(self, data: dict) -> None:
        copied = copy.deepcopy(data)
        self.state = state_from_dict(copied)
        self._rng = random.Random()
        self._rng.setstate(tupleize(copied["rng_state"]))
        self.state.rng_state = self._rng.getstate()
        self._step_events = []

    def clone(self) -> "CheckmateBattleEnv":
        clone = CheckmateBattleEnv()
        clone.deserialize(self.serialize())
        return clone

    def clone_for_search(self) -> "CheckmateBattleEnv":
        """Fast independent clone for disposable search nodes."""
        state = self._require_state()
        clone = CheckmateBattleEnv()
        memo: dict[int, Any] = {
            id(state.config): state.config,
            id(state.waves): state.waves,
        }
        enemy_catalog = state.runtime.get("enemy_catalog")
        if enemy_catalog is not None:
            memo[id(enemy_catalog)] = enemy_catalog
        clone.state = copy.deepcopy(state, memo)
        clone.state.log.clear()
        clone.state.runtime["action_log"] = []
        clone._rng = random.Random()
        clone._rng.setstate(tupleize(clone.state.rng_state))
        clone._step_events = []
        return clone

    def get_state_hash(self) -> str:
        canonical = json.dumps(
            self.serialize(),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def replay(
        self,
        battle_def: dict,
        actions: list[dict],
        seed: int = 0,
        config: BattleConfig | dict | None = None,
    ) -> dict:
        self.reset(battle_def, seed=seed, config=config)
        results: list[dict] = []
        for action in actions:
            _, result = self.step(action)
            results.append(result.to_dict())
            if not result.legal or result.terminal:
                break
        state = self._require_state()
        return {
            "final_obs": self.observe(),
            "results": results,
            "final_state_hash": self.get_state_hash(),
            "terminal": state.terminal,
            "result": state.result,
        }

    def get_alert_state(self) -> dict:
        return alert_dict(self._require_state())

    def get_action_log(self) -> list[dict[str, Any]]:
        """Return a detached copy of all post-action board snapshots."""
        return copy.deepcopy(get_action_log(self._require_state()))

    def render_action_log(
        self,
        title: str = "CHECKMATE Battle Action Log",
    ) -> str:
        """Render all recorded actions into one Markdown document."""
        return render_action_log_markdown(self.get_action_log(), title=title)

    def export_action_log(
        self,
        path: str,
        title: str = "CHECKMATE Battle Action Log",
    ) -> str:
        """Write one UTF-8 Markdown log document and return its path."""
        output = export_action_log_markdown(
            self.get_action_log(),
            path,
            title=title,
        )
        return str(output)

    def set_alert(
        self,
        value: int,
        recompute_level: bool = True,
        reason: str = "external_set",
    ) -> dict:
        state = self._require_state()
        old = state.alert.value
        state.alert.value = max(
            state.alert.min_value, min(state.alert.max_value, int(value))
        )
        if recompute_level:
            state.alert.level = compute_alert_level(state.alert.value)
        state.alert.warning = state.alert.value >= state.alert.max_value
        record = {
            "type": "ALERT_SET",
            "payload": {
                "reason": reason,
                "old_value": old,
                "new_value": state.alert.value,
                "level": state.alert.level,
            },
        }
        state.alert.history.append(record)
        state.log.append(LogEntry(**record))
        return self.get_alert_state()

    def trigger_enemy_manual(self, instance_id: str) -> dict:
        """Resolve one scripted enemy Manual without advancing a player turn."""
        state = self._require_state()
        enemy = find_program(state, instance_id)
        if enemy is None or enemy.owner != "ENEMY":
            raise ValueError("enemy instance is not on the enemy board")
        resolve_enemy_manual(state, enemy, self._next_id)
        self._resolve_pending()
        self._rng.setstate(tupleize(state.rng_state))
        return self.observe()

    def trigger_enemy_execute(self, instance_id: str) -> dict:
        """Resolve an enemy Execute effect used by scripted encounters."""
        state = self._require_state()
        enemy = find_program(state, instance_id)
        if enemy is None or enemy.owner != "ENEMY":
            raise ValueError("enemy instance is not on the enemy board")
        resolve_enemy_execute(state, enemy)
        self._resolve_pending()
        return self.observe()

    def notify_reprogram_used(self) -> dict:
        """Notify enemy triggers; this does not implement Reprogram itself."""
        on_reprogram_used(self._require_state())
        return self.observe()

    def _apply_action(self, action: dict) -> bool:
        state = self._require_state()
        action_type = action["type"]
        params = action["params"]
        if action_type == "PLAY_CARD":
            card = state.hand.pop(params["hand_index"])
            card.zone = "BOARD"
            program = create_player_program(
                card,
                params["row"],
                params["col"],
                state.runtime.get("enemy_catalog"),
            )
            state.player_board[program.row][program.col] = program
            emit(state, "AFTER_PLAY_CARD", program.instance_id)
            on_player_card_played(state, program, self._next_id)
            if program.runtime.get("player_owned_enemy_card"):
                effect_types = program.runtime.get("enemy_metadata", {}).get(
                    "effect_types", []
                )
                if "initial" in effect_types:
                    emit(state, "INIT", program.instance_id)
            elif program.def_id == "king":
                if not program.runtime.get("effects_removed", False):
                    emit(state, "INIT", program.instance_id)
                    resolve_king_reload(
                        state, program, self._shuffle, self._draw, self._next_id
                    )
            else:
                resolve_init(state, program)
            try:
                definition = get_card_def(program.def_id)
            except ValueError:
                return True
            return not (
                definition.quick and not state.config.pawn_quick_play_consumes_turn
            )
        if action_type == "NORMAL_ATTACK":
            source = find_program(state, params["source_id"])
            target = find_program(state, params["target_id"])
            assert source is not None and target is not None
            pattern = get_card_def(source.def_id).normal_attack_pattern or "FRONT"
            attack_target(state, source, target, pattern)
            source.active = False
            return True
        if action_type == "MANUAL_EFFECT":
            source = find_program(state, params["source_id"])
            target = (
                find_program(state, params["target_id"])
                if params.get("target_id")
                else None
            )
            assert source is not None
            resolve_manual(state, source, target, self._shuffle, self._draw)
            if find_program(state, source.instance_id) is not None:
                source.active = False
                source.manual_used = True
            return True
        if action_type == "MANUAL_EFFECT_FROM_TRASH":
            card = next(
                item
                for item in state.trash
                if item.instance_id == params["card_instance_id"]
            )
            try:
                definition = get_card_def(card.def_id)
                source_level = definition.level
                source_tags = sorted(definition.tags)
            except ValueError:
                source_level = 0
                source_tags = []
            emit(
                state,
                "BEFORE_MANUAL",
                card.instance_id,
                payload={
                    "source_def_id": card.def_id,
                    "source_level": source_level,
                    "source_tags": source_tags,
                },
            )
            state.trash.remove(card)
            card.zone = "DECK"
            state.deck.append(card)
            self._shuffle(state.deck)
            self._draw(1)
            if state.config.king_return_shuffle_after_draw:
                self._shuffle(state.deck)
            return True
        if action_type == "MOVE_PROGRAM":
            source = find_program(state, params["source_id"])
            assert source is not None
            assert move_program(
                state,
                source,
                params["row"],
                params["col"],
                swap=True,
            )
            return True
        if action_type == "EXECUTE_ROW":
            row = params["row"]
            emit(state, "BEFORE_EXECUTE_ROW", payload={"row": row})
            row_programs = [
                item for item in state.player_board[row] if item is not None
            ]
            # Phase 1: Trigger attacks left-to-right before clearing the row.
            # The executing cards leave the field before pending triggers resolve,
            # so Black.virus's transform trigger sees its damaging card off-field.
            state.runtime["_suppress_black_virus_transform"] = True
            try:
                for program in row_programs:
                    if find_program(state, program.instance_id) is None:
                        continue
                    target = state.enemy_board[row][program.col]
                    if target is not None:
                        attack_target(state, program, target, "FRONT")
                    if state.terminal:
                        break
            finally:
                state.runtime.pop("_suppress_black_virus_transform", None)
            # Phase 2: Resolve player & enemy card effects while row cards are still on board.
            if not state.terminal:
                for program in row_programs:
                    if (
                        find_program(state, program.instance_id) is not None
                        and program.runtime.get("player_owned_enemy_card")
                    ):
                        resolve_enemy_execute(state, program)
                        if state.terminal:
                            break
                self._resolve_pending()
                self._resolve_enemy_reactions_after_action()
            # Phase 3: Clear remaining cards in this row and grant ability charge.
            if not state.terminal:
                for program in [
                    item for item in state.player_board[row] if item is not None
                ]:
                    remove_executed_program(state, program)
                    state.ability_charge = min(
                        state.ability_charge_max,
                        state.ability_charge + program.level,
                    )
                    self._resolve_pending()
                    if state.terminal:
                        break
            emit(state, "AFTER_EXECUTE_ROW", payload={"row": row})
            return True
        if action_type == "TURN_DRAW":
            emit(state, "BEFORE_TURN_DRAW")
            self._draw(1)
            on_turn_draw(state)
            for program in player_programs(state):
                program.active = True
                program.manual_used = False
            state.runtime["turn_draw_countdown"] = (
                state.config.turn_draw_countdown_start
            )
            emit(state, "AFTER_TURN_DRAW")
            return True
        if action_type == "PLAY_CHECKMATE":
            return self._play_checkmate(params)
        if action_type == "SELECT_CHECKMATE_TARGET":
            return self._select_checkmate_target(params)
        if action_type == "PASS":
            return True
        raise ValueError(f"unsupported action type: {action_type}")

    def _play_checkmate(self, params: dict) -> bool:
        state = self._require_state()
        state.ability_charge -= state.config.checkmate_charge_cost
        card = CardInstance(self._next_id("ability"), "checkmate", "BOARD")
        checkmate = create_player_program(card, params["row"], params["col"])
        state.player_board[checkmate.row][checkmate.col] = checkmate
        emit(state, "BEFORE_CHECKMATE", checkmate.instance_id)
        state.runtime["inside_checkmate"] = True
        state.runtime["damage_to_enemy_multiplier"] = (
            state.config.checkmate_damage_multiplier
        )
        # Checkmate's ability effect is an INITIALIZE effect; it activates
        # enemy triggers such as Observer/Guillotine even though it is not
        # played from hand.
        on_player_effect_triggered(state, checkmate)
        ordered_ids = [program.instance_id for program in self._checkmate_manual_sources()]
        interactive = bool(
            params.get(
                "interactive",
                state.config.checkmate_interactive_target_selection,
            )
        )
        if interactive:
            state.runtime["pending_checkmate"] = {
                "checkmate_id": checkmate.instance_id,
                "remaining_source_ids": ordered_ids,
                "current_source_id": None,
                "pattern": None,
                "legal_target_ids": [],
            }
            return self._advance_pending_checkmate()
        manual_targets = params.get("manual_targets", {})
        for source_id in ordered_ids:
            source = find_program(state, source_id)
            if source is None:
                continue
            try:
                definition = get_card_def(source.def_id)
            except ValueError:
                continue
            if not definition.manual_effect:
                continue
            target_id = manual_targets.get(source_id)
            target = find_program(state, target_id) if target_id else None
            pattern = manual_pattern(source)
            if pattern not in {"ALL_ENEMIES", "NONE"} and target is None:
                live_targets = legal_targets_for_pattern(state, source, pattern)
                if live_targets:
                    best_target = live_targets[0]
                    best_sc = -10**9
                    for en in live_targets:
                        is_boss = en.def_id in ALL_BOSS_IDS
                        cd_term = (int(en.countdown) * 10) if en.countdown is not None else 0
                        scv = (1000 if is_boss else 0) + int(en.hp) * 5 - cd_term
                        if not en.runtime.get("effects_removed", False):
                            if en.def_id == "e035_Trance_ex":
                                scv -= 600
                            elif en.def_id in {
                                "e028_Black_virus",
                                "e015_Blue_virus",
                                "e099_Purple_virus",
                            }:
                                scv -= 400
                        if scv > best_sc:
                            best_sc = scv
                            best_target = en
                    target = best_target
            if pattern not in {"ALL_ENEMIES", "NONE"} and target is None:
                state.log.append(
                    LogEntry(
                        "CHECKMATE_MANUAL_FIZZLE",
                        {
                            "source_id": source_id,
                            "target_id": target_id,
                            "reason": "target_left_board",
                        },
                    )
                )
                continue
            resolve_manual(state, source, target, self._shuffle, self._draw)
            if (
                state.config.checkmate_forced_manual_changes_active
                and find_program(state, source_id) is not None
            ):
                source.active = False
                source.manual_used = True
            self._resolve_pending()
            if state.terminal:
                break
        self._finish_checkmate(checkmate.instance_id)
        return True

    def _advance_pending_checkmate(self) -> bool:
        state = self._require_state()
        pending = state.runtime.get("pending_checkmate")
        if not isinstance(pending, dict):
            return True
        checkmate_id = str(pending.get("checkmate_id", ""))
        remaining = list(pending.get("remaining_source_ids", []))
        while remaining and not state.terminal:
            source_id = remaining[0]
            source = find_program(state, source_id)
            if source is None:
                remaining.pop(0)
                continue
            try:
                definition = get_card_def(source.def_id)
            except ValueError:
                remaining.pop(0)
                continue
            if not definition.manual_effect:
                remaining.pop(0)
                continue
            pattern = manual_pattern(source)
            if pattern in CHECKMATE_MANUAL_SELECT_PATTERNS:
                live_targets = legal_targets_for_pattern(state, source, pattern)
                if not live_targets:
                    remaining.pop(0)
                    continue
                pending["remaining_source_ids"] = remaining
                pending["current_source_id"] = source_id
                pending["pattern"] = pattern
                pending["legal_target_ids"] = [t.instance_id for t in live_targets]
                return False
            remaining.pop(0)
            target = None
            if pattern not in {"ALL_ENEMIES", "NONE"}:
                live_targets = legal_targets_for_pattern(state, source, pattern)
                if not live_targets:
                    continue
                target = live_targets[0]
            resolve_manual(state, source, target, self._shuffle, self._draw)
            if (
                state.config.checkmate_forced_manual_changes_active
                and find_program(state, source_id) is not None
            ):
                source.active = False
                source.manual_used = True
            self._resolve_pending()
        self._finish_checkmate(checkmate_id)
        return True

    def _select_checkmate_target(self, params: dict) -> bool:
        state = self._require_state()
        pending = state.runtime.get("pending_checkmate")
        assert isinstance(pending, dict)
        remaining = list(pending.get("remaining_source_ids", []))
        source_id = str(pending["current_source_id"])
        if remaining and remaining[0] == source_id:
            remaining.pop(0)
        pending["remaining_source_ids"] = remaining
        pending["current_source_id"] = None
        pending["pattern"] = None
        pending["legal_target_ids"] = []
        source = find_program(state, source_id)
        target = find_program(state, str(params["target_id"]))
        assert source is not None and target is not None
        resolve_manual(state, source, target, self._shuffle, self._draw)
        if (
            state.config.checkmate_forced_manual_changes_active
            and find_program(state, source_id) is not None
        ):
            source.active = False
            source.manual_used = True
        self._resolve_pending()
        return self._advance_pending_checkmate()

    def _finish_checkmate(self, checkmate_id: str) -> None:
        state = self._require_state()
        state.runtime["damage_to_enemy_multiplier"] = 1
        state.runtime["inside_checkmate"] = False
        state.runtime.pop("pending_checkmate", None)
        emit(state, "AFTER_CHECKMATE", checkmate_id)

    def _end_player_turn(self) -> None:
        state = self._require_state()
        resolve_alert_end_of_turn(state)
        if state.terminal:
            return
        # Enemy turn starts here.  The game clears ENEMY_TRASH at turn start;
        # do it before decrementing/executing enemy countdowns.
        clear_enemy_trash(state)
        ready = []
        for enemy in enemy_programs(state):
            if enemy.countdown is not None:
                enemy.countdown -= 1
                if enemy.countdown <= 0:
                    ready.append(enemy.instance_id)
        for enemy_id in ready:
            enemy = find_program(state, enemy_id)
            if enemy is not None:
                execute_enemy_turn(state, enemy, self._next_id)
                self._resolve_pending()
                if state.terminal:
                    return
        # Enemy HP damage occurs after this turn's Alert tick. It changes the
        # value immediately, but must not suppress the next player's Alert tick.
        state.alert.decreased_this_turn = False
        on_turn_end(state)
        self._check_wave_clear_and_transition()

    def _check_wave_clear_and_transition(self) -> None:
        state = self._require_state()
        if enemy_programs(state) or state.terminal:
            return
        emit(state, "WAVE_CLEAR", payload={"wave_index": state.wave_index})
        state.wave_index += 1
        state.alert.ticks_this_wave = 0
        if state.wave_index < len(state.waves):
            self._start_wave(state.wave_index)
        else:
            state.terminal = True
            state.result = "WIN"
            emit(state, "BATTLE_WIN")
        self._flush_events()

    def _start_wave(self, wave_index: int) -> None:
        state = self._require_state()
        wave = state.waves[wave_index]
        nav_wave = any(spawn.enemy_id == "Navigation" for spawn in wave.spawns)
        if nav_wave:
            # Native A4: the route selector appears and clears the threat
            # value first.  Selecting the route is then one action, which
            # ticks Alert to 1 and the Navigation countdown from 6 to 5.
            self.set_alert(0, reason="route_selector_enter")
        for spawn in wave.spawns:
            row, col = spawn.row, spawn.col
            if state.enemy_board[row][col] is not None:
                slot = self._nearest_empty_enemy_slot(state, row, col)
                if slot is None:
                    raise ValueError(
                        f"duplicate enemy spawn at ({row}, {col}) and no empty slot"
                    )
                row, col = slot
                state.log.append(
                    LogEntry(
                        "ENEMY_SPAWN_RELOCATED",
                        {
                            "wave_index": wave_index,
                            "enemy_id": spawn.enemy_id,
                            "from": [spawn.row, spawn.col],
                            "to": [row, col],
                        },
                    )
                )
            base = (
                spawn.countdown_override
                if spawn.countdown_override is not None
                else get_default_countdown(
                    spawn.enemy_id, state.runtime.get("enemy_catalog")
                )
            )
            countdown = apply_alert_to_enemy_initial_countdown(state, base)
            if spawn.enemy_id == "CorruptedBit":
                countdown = 3
            enemy = create_enemy(
                spawn.enemy_id,
                self._next_id("enemy"),
                row,
                col,
                countdown,
                state.runtime.get("enemy_catalog"),
            )
            state.enemy_board[row][col] = enemy
            on_enemy_spawned(state, enemy, self._next_id)
        if nav_wave:
            # Route choice action: one Alert tick, and the Navigation card's
            # born countdown 6 becomes 5.  The card remains on the board; the
            # stage starts only after it is killed.
            self.set_alert(1, reason="route_select_action")
            for enemy in enemy_programs(state):
                if enemy.def_id == "Navigation":
                    enemy.countdown = 5
        emit(
            state,
            "WAVE_START",
            payload={"wave_index": wave_index, "wave_id": wave.id},
        )

    def _nearest_empty_enemy_slot(
        self,
        state: BattleState,
        row: int,
        col: int,
    ) -> tuple[int, int] | None:
        empty = [
            (candidate_row, candidate_col)
            for candidate_row in range(state.config.board_rows)
            for candidate_col in range(state.config.board_cols)
            if state.enemy_board[candidate_row][candidate_col] is None
        ]
        if not empty:
            return None
        return min(
            empty,
            key=lambda slot: (
                abs(slot[0] - row) + abs(slot[1] - col),
                slot[0] != row,
                abs(slot[1] - col),
                slot,
            ),
        )

    def _resolve_pending(self) -> None:
        self._flush_events()
        process_deaths(self._require_state(), self._next_id)
        self._flush_events()

    def _resolve_enemy_reactions_after_action(self) -> None:
        state = self._require_state()
        while state.runtime.get("enemy_reactions") and not state.terminal:
            resolve_enemy_reactions(state, self._next_id)
            self._resolve_pending()

    def _flush_events(self) -> None:
        self._step_events.extend(process_event_queue(self._require_state()))

    def _draw(self, count: int) -> None:
        state = self._require_state()
        drawn = draw_cards(state, count)
        on_cards_drawn(state, drawn)

    def _shuffle(self, items: list) -> None:
        if self.state is not None:
            self._rng.setstate(tupleize(self.state.rng_state))
        self._rng.shuffle(items)
        self._sync_rng()

    def _sync_rng(self) -> None:
        if self.state is not None:
            self.state.rng_state = self._rng.getstate()

    def _next_id(self, prefix: str) -> str:
        state = self._require_state()
        state.runtime["id_counter"] = int(state.runtime.get("id_counter", 0)) + 1
        return f"{prefix}-{state.runtime['id_counter']:06d}"

    def _legal_checkmate_actions(
        self, empty_cells: list[tuple[int, int]]
    ) -> list[dict]:
        state = self._require_state()
        if state.config.checkmate_interactive_target_selection:
            return [
                {
                    "type": "PLAY_CHECKMATE",
                    "params": {"row": row, "col": col, "interactive": True},
                }
                for row, col in empty_cells
            ]
        targeted: list[tuple[str, list[str]]] = []
        for source in self._checkmate_manual_sources():
            pattern = manual_pattern(source)
            if pattern in {"ALL_ENEMIES", "NONE"}:
                continue
            targets = [
                target.instance_id
                for target in legal_targets_for_pattern(state, source, pattern)
            ]
            if not targets:
                continue
            targeted.append((source.instance_id, targets))
        plans: list[dict[str, str]] = [{}]
        if targeted:
            plans = []
            keys = [item[0] for item in targeted]
            choices = [item[1] for item in targeted]
            for combination in itertools.islice(itertools.product(*choices), 64):
                plans.append(dict(zip(keys, combination)))
        return [
            {
                "type": "PLAY_CHECKMATE",
                "params": {"row": row, "col": col, "manual_targets": plan},
            }
            for row, col in empty_cells
            for plan in plans
        ]

    def _checkmate_manual_sources(self) -> list:
        state = self._require_state()
        sources = []
        for row in range(state.config.board_rows - 1, -1, -1):
            for col in range(state.config.board_cols):
                program = state.player_board[row][col]
                if program is None:
                    continue
                try:
                    definition = get_card_def(program.def_id)
                except ValueError:
                    # A player-owned enemy card (for example Black.virus)
                    # has no chess manual definition.
                    continue
                if definition.manual_effect:
                    sources.append(program)
        return sources

    def _validate_empty_player_cell(
        self, params: dict, errors: list[str]
    ) -> None:
        state = self._require_state()
        row, col = params.get("row"), params.get("col")
        if not isinstance(row, int) or not 0 <= row < state.config.board_rows:
            errors.append("row is out of range")
        if not isinstance(col, int) or not 0 <= col < state.config.board_cols:
            errors.append("col is out of range")
        if (
            isinstance(row, int)
            and isinstance(col, int)
            and 0 <= row < state.config.board_rows
            and 0 <= col < state.config.board_cols
            and state.player_board[row][col] is not None
        ):
            errors.append("player board cell is occupied")

    def _validate_target(
        self,
        source,
        target_id: Any,
        pattern: str,
        errors: list[str],
    ) -> None:
        target = find_program(self._require_state(), str(target_id or ""))
        legal = legal_targets_for_pattern(self._require_state(), source, pattern)
        if target is None or target not in legal:
            errors.append(
                f"illegal or missing target for {source.instance_id} ({pattern})"
            )

    def _board_observation(self, board: list[list]) -> list[list]:
        result = []
        for row in board:
            rendered_row = []
            for program in row:
                if program is None:
                    rendered_row.append(None)
                else:
                    data = asdict(program)
                    data["tags"] = sorted(data["tags"])
                    data["is_boss"] = program.def_id in ALL_BOSS_IDS
                    data["is_boss_summon"] = is_boss_summon(program)
                    rendered_row.append(data)
            result.append(rendered_row)
        return result

    @staticmethod
    def _coerce_action(action: Action | dict) -> dict:
        typed = action if isinstance(action, Action) else Action.from_dict(action)
        return copy.deepcopy(typed.to_legacy_dict())

    @staticmethod
    def _coerce_config(config: BattleConfig | dict | None) -> BattleConfig:
        if config is None:
            return BattleConfig()
        if isinstance(config, BattleConfig):
            return copy.deepcopy(config)
        if not isinstance(config, dict):
            raise TypeError("config must be BattleConfig, dict, or None")
        allowed = {item.name for item in fields(BattleConfig)}
        unknown = set(config) - allowed
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return BattleConfig(**config)

    @staticmethod
    def _parse_deck(deck: Any) -> list[str]:
        if deck == "CHECKMATE_DEFAULT":
            return list(CHECKMATE_DEFAULT_DECK)
        if not isinstance(deck, list):
            raise ValueError("deck must be CHECKMATE_DEFAULT or a list")
        parsed = []
        for item in deck:
            def_id = item if isinstance(item, str) else item.get("def_id")
            parsed.append(get_card_def(def_id).id)
        return parsed

    @staticmethod
    def _parse_waves(waves: Any) -> list[WaveDef]:
        if not isinstance(waves, list):
            raise ValueError("waves must be a list")
        return [
            WaveDef(
                id=wave.get("id", f"wave_{index + 1}"),
                spawns=[SpawnDef(**spawn) for spawn in wave.get("spawns", [])],
            )
            for index, wave in enumerate(waves)
        ]

    @staticmethod
    def _jsonable_rng_state(value: Any) -> Any:
        if isinstance(value, tuple):
            return [CheckmateBattleEnv._jsonable_rng_state(item) for item in value]
        return value

    def _require_state(self) -> BattleState:
        if self.state is None:
            raise RuntimeError("reset() or deserialize() must be called first")
        return self.state
