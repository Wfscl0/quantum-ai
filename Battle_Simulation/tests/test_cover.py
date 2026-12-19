from __future__ import annotations

from checkmate_sim import CheckmateBattleEnv
from checkmate_sim.resolver import legal_targets_for_pattern
from tests.conftest import add_player_program


def _catalog() -> dict:
    return {
        "CoverFront": {
            "id": "CoverFront",
            "name": "CoverFront",
            "level": 1,
            "atk": 2,
            "hp": 5,
            "default_countdown": 6,
            "countdown_after_action": 6,
            "attack_hits": 1,
            "tags": ["ENEMY"],
            "metadata": {"role": "enemy"},
        },
        "CoverBack": {
            "id": "CoverBack",
            "name": "CoverBack",
            "level": 1,
            "atk": 5,
            "hp": 5,
            "default_countdown": 6,
            "countdown_after_action": 6,
            "attack_hits": 1,
            "tags": ["ENEMY"],
            "metadata": {"role": "enemy"},
        },
    }


def _cover_env() -> CheckmateBattleEnv:
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 20,
            "deck": ["pawn", "pawn"],
            "enemy_catalog": _catalog(),
            "waves": [
                {
                    "id": "cover",
                    "spawns": [
                        {
                            "enemy_id": "CoverFront",
                            "row": 1,
                            "col": 2,
                            "countdown_override": 6,
                        },
                        {
                            "enemy_id": "CoverBack",
                            "row": 0,
                            "col": 2,
                            "countdown_override": 6,
                        },
                    ],
                }
            ],
        },
        seed=7,
    )
    return env


def test_player_attack_hits_front_card_not_covered_back_card():
    env = _cover_env()
    pawn = add_player_program(env, "pawn", 0, 2)
    pawn.atk = 3
    front = env.state.enemy_board[1][2]
    back = env.state.enemy_board[0][2]

    attack = next(
        action
        for action in env.get_legal_actions(include_moves=False)
        if action["type"] == "NORMAL_ATTACK"
        and action["params"]["source_id"] == pawn.instance_id
    )
    assert attack["params"]["target_id"] == front.instance_id

    _, result = env.step(
        {
            "type": "NORMAL_ATTACK",
            "params": {
                "source_id": pawn.instance_id,
                "target_id": back.instance_id,
            },
        }
    )
    assert not result.legal
    assert front.hp == 5
    assert back.hp == 5

    _, result = env.step(attack)
    assert result.legal
    assert front.hp == 2
    assert back.hp == 5


def test_enemy_back_row_attack_hits_player_front_card():
    env = _cover_env()
    player_front = add_player_program(env, "pawn", 1, 2)
    player_back = add_player_program(env, "pawn", 0, 2)
    back_enemy = env.state.enemy_board[0][2]
    back_enemy.countdown = 1

    env.step({"type": "PASS", "params": {}})

    assert player_front.hp == 0
    assert player_back.hp == 2


def test_manual_attack_cannot_target_covered_back_card():
    env = _cover_env()
    bishop = add_player_program(env, "bishop", 0, 0)
    back = env.state.enemy_board[0][2]

    targets = legal_targets_for_pattern(
        env.state, bishop, "DIAGONAL_ANY_DISTANCE"
    )

    assert back not in targets
    assert targets == []
