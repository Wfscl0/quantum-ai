from __future__ import annotations

from copy import deepcopy

from .models import EnemyIntent, Program


ENEMY_DEFS: dict[str, dict] = {
    "basic_enemy": {
        "name": "Basic Enemy",
        "level": 1,
        "atk": 2,
        "hp": 3,
        "default_countdown": 3,
        "tags": {"ENEMY"},
        "intents": [
            EnemyIntent(
                id="attack_front",
                type="ATTACK_FRONT",
                countdown_after_action=3,
                commands=[{"type": "ATTACK_FRONT"}],
            )
        ],
    }
}


def _definition(enemy_id: str, catalog: dict[str, dict] | None = None) -> dict:
    if catalog and enemy_id in catalog:
        return catalog[enemy_id]
    try:
        return ENEMY_DEFS[enemy_id]
    except KeyError as exc:
        raise ValueError(f"unknown enemy definition: {enemy_id}") from exc


def create_enemy(
    enemy_id: str,
    instance_id: str,
    row: int,
    col: int,
    countdown: int | None = None,
    catalog: dict[str, dict] | None = None,
) -> Program:
    definition = _definition(enemy_id, catalog)
    intents = definition.get("intents")
    if intents is None:
        if definition.get("default_countdown") is None:
            intents = []
        else:
            countdown_after_action = definition.get(
                "countdown_after_action",
                definition["default_countdown"],
            )
            intents = [
                EnemyIntent(
                    id="attack_front",
                    type="ATTACK_FRONT",
                    countdown_after_action=countdown_after_action,
                    commands=[
                        {
                            "type": "ATTACK_FRONT",
                            "hits": definition.get("attack_hits", 1),
                        }
                    ],
                )
            ]
    return Program(
        instance_id=instance_id,
        def_id=enemy_id,
        name=definition["name"],
        owner="ENEMY",
        row=row,
        col=col,
        level=definition["level"],
        atk=definition["atk"],
        hp=definition["hp"],
        max_hp=definition["hp"],
        tags=set(definition.get("tags", {"ENEMY"})),
        countdown=definition["default_countdown"] if countdown is None else countdown,
        intents=deepcopy(intents),
        runtime={"enemy_metadata": deepcopy(definition.get("metadata", {}))},
    )


def get_default_countdown(
    enemy_id: str, catalog: dict[str, dict] | None = None
) -> int | None:
    value = _definition(enemy_id, catalog).get("default_countdown")
    return None if value is None else int(value)
