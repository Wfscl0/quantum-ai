from __future__ import annotations

from checkmate_sim.enemies import create_enemy
from checkmate_sim.resolver import enemy_programs, player_programs
from tests.conftest import add_player_program


def test_player_program_order_is_front_then_back_left_to_right(env):
    back_right = add_player_program(env, "pawn", 0, 4)
    front_right = add_player_program(env, "pawn", 1, 2)
    back_left = add_player_program(env, "pawn", 0, 0)
    front_left = add_player_program(env, "pawn", 1, 0)

    assert player_programs(env.state) == [
        front_left,
        front_right,
        back_left,
        back_right,
    ]


def test_enemy_program_order_is_front_then_back_left_to_right(env):
    env.state.enemy_board = [[None for _ in range(5)] for _ in range(2)]
    back_right = create_enemy("basic_enemy", "e-back-right", 0, 4, 9)
    front_right = create_enemy("basic_enemy", "e-front-right", 1, 2, 9)
    back_left = create_enemy("basic_enemy", "e-back-left", 0, 0, 9)
    front_left = create_enemy("basic_enemy", "e-front-left", 1, 0, 9)
    env.state.enemy_board[0][4] = back_right
    env.state.enemy_board[1][2] = front_right
    env.state.enemy_board[0][0] = back_left
    env.state.enemy_board[1][0] = front_left

    assert enemy_programs(env.state) == [
        front_left,
        front_right,
        back_left,
        back_right,
    ]


def test_checkmate_manual_sources_are_front_then_back(env):
    back = add_player_program(env, "rook", 0, 0)
    front = add_player_program(env, "rook", 1, 4)

    assert env._checkmate_manual_sources() == [front, back]
