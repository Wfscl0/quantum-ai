from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .boss_catalog import ALL_BOSS_IDS
from .enemy_data import load_enemy_csv


OFFICIAL_ENEMY_IDS = {
    "Bug.mw": "e009_Bug_mw_normal",
    "StrongBug.mw": "e010_StrongBug_mw",
    "Mine.sc": "e017_Mine_sc",
    "RailGun.sc": "e018_RailGun_sc",
    "Artillery.sc": "e019_Artillery_sc",
    "Interceptor.sc": "e020_Interceptor_sc",
    "SourceCache": "e041_SourceCache",
    "Zyrite.z": "e042_Zyrite_z",
    "ZyriteFragment.z": "e043_ZyriteFragment_z",
    "Zlime.z": "e044_Zlime_z",
    "Zlob.z": "e045_Zlob_z",
}

DECK_ALIASES = {
    "CHECKMATE": "CHECKMATE_DEFAULT",
    "CHECKMATE_DEFAULT": "CHECKMATE_DEFAULT",
}


def load_training_scenario(
    path: str | Path,
    *,
    enemy_csv: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert the wave-training YAML format to a simulator battle definition."""
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        scenario = yaml.safe_load(handle)
    if not isinstance(scenario, dict):
        raise ValueError("scenario YAML root must be an object")

    catalog = _runtime_catalog(scenario, enemy_csv)
    waves = []
    for index, wave in enumerate(scenario.get("waves", []), start=1):
        spawns = []
        for enemy in wave.get("enemies", []):
            yaml_id = str(enemy["type"])
            enemy_id = OFFICIAL_ENEMY_IDS.get(yaml_id, yaml_id)
            spawns.append(
                {
                    "enemy_id": enemy_id,
                    "row": _enemy_row(enemy["row"]),
                    "col": int(enemy["col"]),
                    "countdown_override": enemy.get("countdown"),
                }
            )
        waves.append(
            {
                "id": f"{scenario.get('scenario_id', source.stem)}_wave_{index}",
                "spawns": spawns,
            }
        )

    player = scenario.get("player_start", {})
    limits = scenario.get("training_limits", {})
    raw_max_actions = limits.get("max_macro_actions_per_episode", None)
    deck_value = str(scenario.get("deck", "CHECKMATE")).upper()
    deck = DECK_ALIASES.get(deck_value, scenario.get("deck", "CHECKMATE_DEFAULT"))
    battle_def = {
        "id": scenario.get("scenario_id", source.stem),
        "player_hp": int(player.get("hp", 20)),
        "player_max_hp": int(player.get("max_hp", player.get("hp", 20))),
        "deck": deck,
        "enemy_catalog": catalog,
        "waves": waves,
    }
    metadata = {
        "scenario": scenario,
        "seed": int(player.get("rng_seed", 0)),
        "battle_config": {
            "board_rows": 2,
            "board_cols": int(scenario.get("grid", {}).get("columns", 5)),
            "max_actions_per_battle": (
                int(raw_max_actions) if raw_max_actions is not None else None
            ),
        },
        "search": {
            "enabled_in_training": False,
            "enabled_in_eval": False,
        },
        "strategic_stall": scenario.get("strategic_stall"),
    }
    return battle_def, metadata


BOSS_IDS = ALL_BOSS_IDS


def scenario_reward(
    scenario: dict[str, Any],
):
    """Build reward shaping using only public observations and StepResult."""
    reward_config = scenario.get("reward_config", {})
    terminal = reward_config.get("terminal", {})
    shaping = reward_config.get("shaping", {})
    penalties = reward_config.get("penalties", {})
    wave_reward = float(reward_config.get("per_wave_clear", 0.0))
    boss_kill_reward = float(reward_config.get("boss_kill", 0.0))
    damage_reward = float(shaping.get("enemy_damage_dealt", 0.0))
    kill_reward = float(shaping.get("enemy_killed", 0.0))
    boss_damage_reward = float(shaping.get("boss_damage_dealt", 0.0))
    low_countdown_kill_reward = float(
        shaping.get("low_countdown_enemy_killed_bonus", 0.0)
    )
    player_damage_penalty = float(penalties.get("player_damage_taken", 0.0))
    threat_increase_penalty = float(penalties.get("threat_increase", -0.3))
    action_penalty = float(penalties.get("excessive_turn_count", 0.0))

    def reward_fn(
        previous: dict[str, Any],
        current: dict[str, Any],
        result: dict[str, Any],
    ) -> float:
        reward = action_penalty
        previous_enemies = _enemy_map(previous["enemy_board"])
        current_enemies = _enemy_map(current["enemy_board"])
        reward += damage_reward * sum(
            max(
                0,
                int(program.get("hp", 0))
                - int(current_enemies.get(instance_id, {}).get("hp", 0)),
            )
            for instance_id, program in previous_enemies.items()
        )
        killed = [
            program
            for instance_id, program in previous_enemies.items()
            if instance_id not in current_enemies
        ]
        reward += kill_reward * len(killed)
        reward += boss_kill_reward * sum(
            1 for program in killed if program.get("def_id") in BOSS_IDS
        )
        reward += boss_damage_reward * sum(
            max(
                0,
                int(program.get("hp", 0))
                - int(current_enemies.get(instance_id, {}).get("hp", 0)),
            )
            for instance_id, program in previous_enemies.items()
            if program.get("def_id") in BOSS_IDS
        )
        reward += low_countdown_kill_reward * sum(
            1
            for program in killed
            if program.get("countdown") is not None
            and int(program["countdown"]) <= 1
        )
        reward += player_damage_penalty * max(
            0, previous["player"]["hp"] - current["player"]["hp"]
        )
        reward += threat_increase_penalty * max(
            0, current["alert"]["value"] - previous["alert"]["value"]
        )
        reward += wave_reward * max(
            0,
            current["battle"]["wave_index"]
            - previous["battle"]["wave_index"],
        )
        if result["terminal"]:
            reward += float(
                terminal.get(
                    "win" if result["result"] == "WIN" else "lose",
                    0.0,
                )
            )
        return reward

    return reward_fn


def _enemy_map(board: list[list[dict[str, Any] | None]]) -> dict[str, dict[str, Any]]:
    return {
        str(program["instance_id"]): program
        for row in board
        for program in row
        if program is not None
    }


def _runtime_catalog(
    scenario: dict[str, Any],
    enemy_csv: str | Path | None,
) -> dict[str, dict[str, Any]]:
    definitions: dict[str, dict[str, Any]] = {}
    if enemy_csv is not None:
        definitions.update(load_enemy_csv(enemy_csv).runtime_definitions())

    for yaml_id, data in scenario.get("enemy_catalog", {}).items():
        enemy_id = OFFICIAL_ENEMY_IDS.get(yaml_id, yaml_id)
        if enemy_id in definitions:
            continue
        role = (
            "boss"
            if data.get("boss")
            else str(data.get("category", "enemy"))
        )
        definitions[enemy_id] = {
            "id": enemy_id,
            "name": data.get("display_name", yaml_id),
            "level": 1,
            "atk": int(data.get("atk", 0)),
            "hp": int(data.get("hp", 1)),
            "default_countdown": data.get("default_countdown"),
            "countdown_after_action": data.get("default_countdown"),
            "attack_hits": 1,
            "tags": ["ENEMY", role.upper()],
            "metadata": {"role": role},
        }
    return definitions


def _enemy_row(value: Any) -> int:
    mapping = {"enemy_back": 0, "enemy_front": 1}
    if value in mapping:
        return mapping[value]
    row = int(value)
    if row not in {0, 1}:
        raise ValueError(f"enemy row out of range: {value}")
    return row
