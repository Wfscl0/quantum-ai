import json

from checkmate_sim import CheckmateBattleEnv, StepResult


def test_reset_and_step_api(env):
    obs = env.observe()
    assert obs["player"]["hp"] == 20
    obs, result = env.step({"type": "PASS", "params": {}})
    assert isinstance(obs, dict)
    assert isinstance(result, StepResult)
    json.dumps(obs)
    json.dumps(result.to_dict())


def test_legal_actions_are_json(env):
    actions = env.get_legal_actions()
    assert actions
    json.dumps(actions)


def test_pass_is_illegal_when_turn_draw_countdown_is_zero(env):
    env.state.runtime["turn_draw_countdown"] = 0
    actions = env.get_legal_actions()
    assert any(a["type"] == "TURN_DRAW" for a in actions)
    assert not any(a["type"] == "PASS" for a in actions)
    ok, errors = env.validate_action({"type": "PASS", "params": {}})
    assert not ok
    assert errors == ["pass is not legal when turn draw countdown is 0"]
    _, result = env.step({"type": "PASS", "params": {}})
    assert not result.legal


def test_invalid_action_is_atomic(env):
    before = env.get_state_hash()
    _, result = env.step(
        {"type": "PLAY_CARD", "params": {"hand_index": 999, "row": 0, "col": 0}}
    )
    assert not result.legal
    assert result.state_hash_before == before == result.state_hash_after
    assert env.get_state_hash() == before


def test_validate_and_preview_do_not_mutate(env):
    action = {"type": "PASS", "params": {}}
    before = env.get_state_hash()
    assert env.validate_action(action)[0]
    assert env.get_state_hash() == before
    preview = env.preview_action(action)
    assert preview["result"]["legal"]
    assert env.get_state_hash() == before


def test_clone_and_serialization(env):
    clone = env.clone()
    assert clone.get_state_hash() == env.get_state_hash()
    clone.step({"type": "PASS", "params": {}})
    assert clone.get_state_hash() != env.get_state_hash()

    restored = CheckmateBattleEnv()
    restored.deserialize(env.serialize())
    assert restored.get_state_hash() == env.get_state_hash()
    assert restored.step({"type": "PASS", "params": {}})[0] == env.step(
        {"type": "PASS", "params": {}}
    )[0]


def test_replay_is_reproducible(battle_def):
    actions = [{"type": "PASS", "params": {}} for _ in range(5)]
    actions.append({"type": "TURN_DRAW", "params": {}})
    first = CheckmateBattleEnv().replay(battle_def, actions, seed=99)
    second = CheckmateBattleEnv().replay(battle_def, actions, seed=99)
    assert first == second
