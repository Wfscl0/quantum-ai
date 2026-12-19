from __future__ import annotations

import pytest

from checkmate_sim import CardInstance, CheckmateBattleEnv
from checkmate_sim.resolver import create_player_program


@pytest.fixture
def battle_def():
    return {
        "player_hp": 20,
        "deck": "CHECKMATE_DEFAULT",
        "waves": [
            {
                "id": "wave_1",
                "spawns": [
                    {
                        "enemy_id": "basic_enemy",
                        "row": 0,
                        "col": 2,
                        "countdown_override": 5,
                    }
                ],
            }
        ],
    }


@pytest.fixture
def env(battle_def):
    instance = CheckmateBattleEnv()
    instance.reset(battle_def, seed=123)
    return instance


def add_player_program(env, def_id, row, col, runtime=None):
    card = CardInstance(env._next_id("test"), def_id, "BOARD", runtime or {})
    program = create_player_program(card, row, col)
    env.state.player_board[row][col] = program
    return program


def add_hand_card(env, def_id):
    card = CardInstance(env._next_id("test-card"), def_id, "HAND")
    env.state.hand.append(card)
    return len(env.state.hand) - 1, card
