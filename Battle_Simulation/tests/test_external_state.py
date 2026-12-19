from collections import Counter

from checkmate_sim import CardInstance, CheckmateBattleEnv


def test_external_state_exposes_required_public_information(battle_def):
    battle = {
        **battle_def,
        "waves": [
            battle_def["waves"][0],
            {
                "id": "wave_2",
                "spawns": [
                    {
                        "enemy_id": "basic_enemy",
                        "row": 1,
                        "col": 4,
                        "countdown_override": 2,
                    }
                ],
            },
        ],
    }
    env = CheckmateBattleEnv()
    obs = env.reset(battle, seed=123)

    assert obs == env.get_external_state()
    assert obs["player"]["hp"] == 20
    assert obs["player_board"] == [[None] * 5, [None] * 5]
    assert obs["enemy_board"][0][2]["def_id"] == "basic_enemy"
    assert obs["threat_level"] == obs["alert"]["level"] == 0
    assert obs["threat"]["value"] == 0
    assert obs["next_wave"] == {
        "wave_index": 1,
        "enemy_positions": [{"row": 1, "col": 4}],
    }
    assert "id" not in obs["next_wave"]
    assert all(
        "enemy_id" not in position
        for position in obs["next_wave"]["enemy_positions"]
    )
    assert obs["hand"] == [
        {
            "instance_id": card.instance_id,
            "def_id": card.def_id,
            "zone": card.zone,
            "runtime": card.runtime,
        }
        for card in env.state.hand
    ]
    assert obs["player_trash"] == []
    assert obs["enemy_trash"] == []
    assert obs["deck_top"]["instance_id"] == env.state.deck[-1].instance_id
    assert {
        item["def_id"]: item["count"] for item in obs["deck_types"]
    } == Counter(card.def_id for card in env.state.deck)
    assert obs["deck_count"] == len(env.state.deck)
    assert obs["ability"] == {"charge": 0, "charge_max": 5}
    assert obs["checkmate"] == {
        "charge": 0,
        "charge_max": 5,
        "ready": False,
    }
    assert obs["draw_pile"] == {
        "top": obs["deck_top"],
        "count": obs["deck_count"],
        "types": obs["deck_types"],
        "order_known": False,
    }
    assert obs["discard_piles"] == {"player": [], "enemy": []}
    assert obs["hand_limit"] == 7
    assert obs["turn_draw"] == {"countdown": 5, "start": 5, "ready": False}


def test_turn_draw_ticks_until_ready_then_draws_and_resets(env):
    assert env.observe()["turn_draw"]["countdown"] == 5
    enemy = env.state.enemy_board[0][2]
    enemy.countdown = 99
    hand_before = len(env.state.hand)

    for _ in range(4):
        env.step({"type": "PASS", "params": {}})
        assert not env.observe()["turn_draw"]["ready"]

    env.step({"type": "PASS", "params": {}})

    assert env.observe()["turn_draw"]["countdown"] == 0
    assert env.observe()["turn_draw"]["ready"]
    assert enemy.countdown == 94
    assert len(env.state.hand) == hand_before

    env.step({"type": "TURN_DRAW", "params": {}})

    assert env.observe()["turn_draw"]["countdown"] == 5
    assert enemy.countdown == 93
    assert len(env.state.hand) == hand_before + 1


def test_quick_pawn_play_does_not_decrement_draw_countdown(env):
    env.state.hand.insert(0, CardInstance("quick-pawn", "pawn", "HAND"))
    env.step(
        {
            "type": "PLAY_CARD",
            "params": {"hand_index": 0, "row": 1, "col": 0},
        }
    )
    assert env.observe()["turn_draw"]["countdown"] == 5


def test_drawing_at_hand_limit_discards_leftmost_card(env):
    env.state.hand.clear()
    original = [
        CardInstance(f"hand-{index}", "pawn", "HAND")
        for index in range(7)
    ]
    env.state.hand.extend(original)
    drawn = CardInstance("drawn-card", "queen", "DECK")
    env.state.deck.append(drawn)

    env._draw(1)

    assert len(env.state.hand) == 7
    assert env.state.hand[0].instance_id == "hand-1"
    assert env.state.hand[-1].instance_id == "drawn-card"
    assert env.state.trash[-1].instance_id == "hand-0"
    assert env.state.trash[-1].zone == "TRASH"
    assert any(log.type == "HAND_OVERFLOW_DISCARD" for log in env.state.log)


def test_empty_deck_reports_no_top_card(env):
    env.state.deck.clear()
    obs = env.observe()
    assert obs["deck_top"] is None
    assert obs["deck_count"] == 0
    assert obs["deck_types"] == []
