from checkmate_sim import Event, GameState


def test_game_state_minimal_search_interface(env):
    game = GameState(env)

    actions = game.legal_actions()
    assert actions
    assert not game.is_terminal()
    assert game.result() is None

    result = game.apply_action({"type": "PASS", "params": {}})
    assert result.legal


def test_clone_copies_complete_state_and_isolates_branch(env):
    env.state.pending_events.append(
        Event(
            type="TEST_PENDING_TRIGGER",
            source_id=env.state.hand[0].instance_id,
            payload={"nested": {"value": 1}},
        )
    )
    env.state.pending_deaths.append("not-yet-resolved")
    env.state.alert.value = 6
    env.state.alert.level = 2
    env.state.runtime["search_test"] = {"path": [1, 2, 3]}
    env._sync_rng()

    original = GameState(env)
    original_snapshot = env.serialize()
    branch = original.clone()

    assert branch._env.serialize() == original_snapshot
    assert branch._env.state is not env.state
    assert branch._env.state.hand is not env.state.hand
    assert branch._env.state.deck is not env.state.deck
    assert branch._env.state.player_board is not env.state.player_board
    assert branch._env.state.enemy_board is not env.state.enemy_board
    assert branch._env.state.pending_events is not env.state.pending_events
    assert branch._env.state.pending_events[0] is not env.state.pending_events[0]

    branch._env.state.player_hp -= 3
    branch._env.state.hand.pop()
    branch._env.state.deck.reverse()
    branch._env.state.alert.value = 1
    branch._env.state.pending_events[0].payload["nested"]["value"] = 99
    branch._env.state.runtime["search_test"]["path"].append(4)
    branch._env._rng.random()
    branch._env._sync_rng()

    assert env.serialize() == original_snapshot
    assert branch._env.serialize() != original_snapshot


def test_applying_action_to_clone_does_not_change_original(env):
    original = GameState(env)
    branch = original.clone()
    original_hash = env.get_state_hash()

    result = branch.apply_action({"type": "PASS", "params": {}})

    assert result.legal
    assert env.get_state_hash() == original_hash
    assert branch._env.get_state_hash() != original_hash
