from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .models import (
    AlertState,
    BattleConfig,
    BattleState,
    CardInstance,
    EnemyIntent,
    Event,
    LogEntry,
    Program,
    SpawnDef,
    WaveDef,
)


def _program_from_dict(data: dict | None) -> Program | None:
    if data is None:
        return None
    copy = dict(data)
    copy["tags"] = set(copy.get("tags", []))
    copy["intents"] = [EnemyIntent(**item) for item in copy.get("intents", [])]
    return Program(**copy)


def state_to_dict(state: BattleState, rng_state: Any) -> dict:
    data = asdict(state)
    data["rng_state"] = rng_state
    for board_name in ("player_board", "enemy_board"):
        for row in data[board_name]:
            for cell in row:
                if cell is not None:
                    cell["tags"] = sorted(cell["tags"])
    return data


def state_from_dict(data: dict) -> BattleState:
    return BattleState(
        seed=data["seed"],
        rng_state=data["rng_state"],
        player_hp=data["player_hp"],
        player_max_hp=data["player_max_hp"],
        wave_index=data["wave_index"],
        action_index=data["action_index"],
        turn_index=data["turn_index"],
        player_board=[
            [_program_from_dict(cell) for cell in row] for row in data["player_board"]
        ],
        enemy_board=[
            [_program_from_dict(cell) for cell in row] for row in data["enemy_board"]
        ],
        hand=[CardInstance(**item) for item in data["hand"]],
        deck=[CardInstance(**item) for item in data["deck"]],
        trash=[CardInstance(**item) for item in data["trash"]],
        void=[CardInstance(**item) for item in data["void"]],
        initial_deck_ids=list(data["initial_deck_ids"]),
        ability_charge=data["ability_charge"],
        ability_charge_max=data["ability_charge_max"],
        pending_events=[Event(**item) for item in data["pending_events"]],
        pending_deaths=list(data["pending_deaths"]),
        waves=[
            WaveDef(
                id=wave["id"],
                spawns=[SpawnDef(**spawn) for spawn in wave["spawns"]],
            )
            for wave in data["waves"]
        ],
        alert=AlertState(**data["alert"]),
        terminal=data["terminal"],
        result=data["result"],
        config=BattleConfig(**data["config"]),
        runtime=dict(data.get("runtime", {})),
        log=[LogEntry(**item) for item in data.get("log", [])],
    )


def tupleize(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(tupleize(item) for item in value)
    return value
