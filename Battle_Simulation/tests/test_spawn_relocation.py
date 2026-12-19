from __future__ import annotations

from checkmate_sim import CheckmateBattleEnv


def test_duplicate_spawn_positions_are_relocated():
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 20,
            "deck": ["pawn"],
            "enemy_catalog": {
                "Compile": {
                    "id": "Compile",
                    "name": "Compile",
                    "level": 1,
                    "atk": 0,
                    "hp": 1,
                    "default_countdown": None,
                    "countdown_after_action": None,
                    "attack_hits": 0,
                    "tags": ["ENEMY"],
                    "metadata": {"role": "special_object"},
                }
            },
            "waves": [
                {
                    "id": "duplicate",
                    "spawns": [
                        {"enemy_id": "Compile", "row": 1, "col": 1},
                        {"enemy_id": "Compile", "row": 1, "col": 1},
                    ],
                }
            ],
        },
        seed=3,
    )

    enemies = [
        program
        for row in env.state.enemy_board
        for program in row
        if program is not None
    ]
    assert len(enemies) == 2
    assert len({(program.row, program.col) for program in enemies}) == 2
    assert any(
        entry.type == "ENEMY_SPAWN_RELOCATED" for entry in env.state.log
    )
