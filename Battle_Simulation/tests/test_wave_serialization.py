from tests.conftest import add_player_program


def test_wave_transition_preserves_player_resources(env):
    env.state.waves.append(
        type(env.state.waves[0])(
            id="wave_2",
            spawns=[
                type(env.state.waves[0].spawns[0])(
                    "basic_enemy", 1, 4, 3
                )
            ],
        )
    )
    rook = add_player_program(env, "rook", 1, 0)
    env.state.ability_charge = 3
    env.set_alert(4)
    hand_ids = [card.instance_id for card in env.state.hand]
    env.state.enemy_board[0][2] = None
    env._check_wave_clear_and_transition()
    assert env.state.wave_index == 1
    assert env.state.player_board[1][0] is rook
    assert env.state.ability_charge == 3
    assert env.state.alert.value == 4
    assert [card.instance_id for card in env.state.hand] == hand_ids
    assert env.state.alert.ticks_this_wave == 0


def test_last_wave_clear_wins(env):
    env.state.enemy_board[0][2] = None
    env._check_wave_clear_and_transition()
    assert env.state.terminal and env.state.result == "WIN"


def test_deserialized_rng_and_followup_are_identical(env):
    env.step({"type": "PASS", "params": {}})
    clone = env.clone()
    left = env.step({"type": "PASS", "params": {}})
    right = clone.step({"type": "PASS", "params": {}})
    assert left[0] == right[0]
    assert left[1].to_dict() == right[1].to_dict()
    assert env.get_state_hash() == clone.get_state_hash()
