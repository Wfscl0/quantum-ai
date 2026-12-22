import json

import pytest

from checkmate_sim import Action, ActionType, GameState
from tests.conftest import add_player_program


def test_legal_actions_return_typed_actions(env):
    game = GameState(env)
    actions = game.legal_actions()

    assert actions
    assert all(isinstance(action, Action) for action in actions)
    assert all(isinstance(action.type, ActionType) for action in actions)
    json.dumps([action.to_dict() for action in actions])


def test_every_legal_action_can_be_applied_to_a_clone(env):
    game = GameState(env)
    actions = game.legal_actions()

    for action in actions:
        branch = game.clone()
        result = branch.apply_action(action)
        assert result.legal, (action, result.errors)


def test_invalid_action_is_not_returned_by_legal_actions(env):
    game = GameState(env)
    illegal = Action(
        ActionType.PLAY_CARD,
        {"hand_index": 999, "row": 0, "col": 0},
    )

    assert illegal not in game.legal_actions()
    before = env.get_state_hash()
    result = game.apply_action(illegal)
    assert not result.legal
    assert env.get_state_hash() == before


def test_end_turn_appears_when_battle_is_active(env):
    actions = GameState(env).legal_actions()

    end_turn = [
        action for action in actions if action.type is ActionType.END_TURN
    ]
    assert end_turn == [Action(ActionType.END_TURN)]


def test_end_turn_disappears_when_terminal(env):
    env.state.terminal = True
    env.state.result = "WIN"

    assert GameState(env).legal_actions() == []


def test_typed_and_legacy_end_turn_have_same_behavior(env):
    typed = env.clone()
    legacy = env.clone()

    typed_obs, typed_result = typed.apply_action(
        Action(ActionType.END_TURN)
    )
    legacy_obs, legacy_result = legacy.step(
        {"type": "PASS", "params": {}}
    )

    assert typed_result.legal
    assert legacy_result.legal
    assert typed_obs == legacy_obs
    assert typed.get_state_hash() == legacy.get_state_hash()


def test_legacy_dict_is_converted_to_action_by_game_state(env):
    result = GameState(env).apply_action(
        {"type": "PASS", "params": {}}
    )
    assert result.legal


def test_environment_apply_action_rejects_untyped_values(env):
    with pytest.raises(TypeError):
        env.apply_action({"type": "PASS", "params": {}})


def test_move_program_actions_cover_every_empty_player_cell(env):
    rook = add_player_program(env, "rook", 1, 0)
    actions = GameState(env).legal_actions()
    moves = [
        action
        for action in actions
        if action.type is ActionType.MOVE_PROGRAM
        and action.params["source_id"] == rook.instance_id
    ]

    assert len(moves) == 9
    destination = Action(
        ActionType.MOVE_PROGRAM,
        {"source_id": rook.instance_id, "row": 0, "col": 0},
    )
    assert destination in moves

    result = GameState(env).apply_action(destination)

    assert result.legal
    assert env.state.player_board[0][0] is rook
    assert env.state.player_board[1][0] is None


def test_move_to_occupied_cell_swaps_units_and_same_cell_is_illegal(env):
    first = add_player_program(env, "rook", 1, 0)
    second = add_player_program(env, "pawn", 0, 0)
    swap_action = Action(
        ActionType.MOVE_PROGRAM,
        {"source_id": first.instance_id, "row": 0, "col": 0},
    )
    same_cell = Action(
        ActionType.MOVE_PROGRAM,
        {"source_id": first.instance_id, "row": 1, "col": 0},
    )

    legal = GameState(env).legal_actions()
    assert swap_action in legal
    assert same_cell not in legal

    result = GameState(env).apply_action(swap_action)
    assert result.legal
    assert env.state.player_board[0][0] is first
    assert env.state.player_board[1][0] is second
