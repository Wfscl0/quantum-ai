from __future__ import annotations

import math
from dataclasses import asdict

from .models import BattleState, LogEntry


def compute_alert_level(value: int) -> int:
    if value <= 2:
        return 0
    if value <= 5:
        return 1
    if value <= 8:
        return 2
    return 3


def alert_dict(state: BattleState) -> dict:
    return asdict(state.alert)


def _record(state: BattleState, event_type: str, payload: dict) -> None:
    record = {"type": event_type, "payload": payload}
    state.alert.history.append(record)
    state.log.append(LogEntry(event_type, payload))


def decrease_alert(state: BattleState, amount: int, reason: str) -> None:
    if not state.alert.enabled or amount <= 0:
        return
    old = state.alert.value
    new = max(state.alert.min_value, old - amount)
    if new >= old:
        return
    state.alert.value = new
    state.alert.level = compute_alert_level(new)
    state.alert.decreased_this_turn = True
    if new < state.alert.max_value:
        state.alert.warning = False
    _record(
        state,
        "ALERT_DECREASE",
        {"reason": reason, "amount": amount, "old_value": old, "new_value": new, "level": state.alert.level},
    )


def resolve_alert_end_of_turn(state: BattleState) -> None:
    alert = state.alert
    if not alert.enabled:
        return
    alert.ticks_total += 1
    alert.ticks_this_wave += 1
    alert.increased_this_turn = False
    alert.penalty_this_turn = False

    if alert.decreased_this_turn:
        alert.decreased_this_turn = False
        return

    if alert.warning and alert.value >= alert.max_value:
        damage = max(
            state.config.alert_penalty_min_damage,
            math.ceil(state.player_hp * state.config.alert_penalty_ratio),
        )
        state.player_hp -= damage
        alert.value = 0
        alert.level = 0
        alert.warning = False
        alert.penalty_this_turn = True
        _record(
            state,
            "ALERT_PENALTY",
            {"damage": damage, "player_hp_after": state.player_hp, "reset_value": 0},
        )
        if state.player_hp <= 0:
            state.terminal = True
            state.result = "LOSE"
            state.log.append(LogEntry("BATTLE_LOSE", {"reason": "alert_penalty"}))
        return

    old = alert.value
    alert.value = min(alert.max_value, old + 1)
    alert.level = compute_alert_level(alert.value)
    alert.increased_this_turn = True
    _record(state, "ALERT_GAIN", {"old_value": old, "new_value": alert.value, "level": alert.level})
    if alert.value >= alert.max_value:
        alert.warning = True
        _record(state, "ALERT_WARNING", {"value": alert.value})


def apply_alert_to_enemy_initial_countdown(
    state: BattleState, base_countdown: int | None
) -> int | None:
    if base_countdown is None:
        return None
    reduction = (
        state.alert.level
        * state.config.alert_enemy_initial_countdown_reduction_per_level
    )
    return max(0, base_countdown - reduction)
