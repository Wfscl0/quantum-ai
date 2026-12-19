import pytest

from checkmate_sim import compute_alert_level
from checkmate_sim.alert import decrease_alert


@pytest.mark.parametrize(
    ("value", "level"),
    [(0, 0), (1, 0), (2, 0), (3, 1), (5, 1), (6, 2), (8, 2), (9, 3)],
)
def test_alert_level_groups(value, level):
    assert compute_alert_level(value) == level


def test_alert_gains_each_quiet_turn(env):
    env.step({"type": "PASS", "params": {}})
    assert env.state.alert.value == 1


def test_alert_damage_decrease_suppresses_gain(env):
    env.set_alert(5)
    enemy = env.state.enemy_board[0][2]
    enemy.countdown = 99
    from tests.conftest import add_player_program

    pawn = add_player_program(env, "pawn", 0, 2)
    env.step(
        {
            "type": "NORMAL_ATTACK",
            "params": {"source_id": pawn.instance_id, "target_id": enemy.instance_id},
        }
    )
    assert env.state.alert.value == 4


def test_alert_penalty_rounds_up(env):
    env.state.player_hp = 13
    env.set_alert(9)
    env.step({"type": "PASS", "params": {}})
    assert env.state.player_hp == 9
    assert env.state.alert.value == 0
    assert not env.state.alert.warning


def test_alert_penalty_minimum_one(env):
    env.state.player_hp = 1
    env.set_alert(9)
    env.step({"type": "PASS", "params": {}})
    assert env.state.player_hp == 0
    assert env.state.terminal


def test_alert_level_reduces_next_wave_countdown(env):
    env.set_alert(6)
    env.state.enemy_board[0][2] = None
    env.state.waves.append(
        type(env.state.waves[0])(
            id="wave_2",
            spawns=[
                type(env.state.waves[0].spawns[0])(
                    "basic_enemy", 1, 1, 4
                )
            ],
        )
    )
    env._check_wave_clear_and_transition()
    assert env.state.enemy_board[1][1].countdown == 2


def test_player_hp_damage_decreases_alert(env):
    env.set_alert(5)
    decrease_alert(env.state, 2, "player_hp_damage")
    assert env.state.alert.value == 3
