from __future__ import annotations

from pathlib import Path

from checkmate_sim import CardInstance, CheckmateBattleEnv, load_enemy_csv
from checkmate_sim.enemy_effects import on_card_moved, on_player_effect_triggered
from checkmate_sim.resolver import deal_damage
from tests.conftest import add_hand_card, add_player_program


CSV_PATH = (
    Path(__file__).resolve().parents[2]
    / "enemy_data"
    / "quantum_protocol_enemy_cards_sim.csv"
)


def make_enemy_env(enemy_id: str, countdown: int = 99):
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 100,
            "deck": "CHECKMATE_DEFAULT",
            "enemy_catalog": load_enemy_csv(CSV_PATH).runtime_definitions(),
            "waves": [
                {
                    "id": enemy_id,
                    "spawns": [
                        {
                            "enemy_id": enemy_id,
                            "row": 0,
                            "col": 0,
                            "countdown_override": countdown,
                        }
                    ],
                }
            ],
        },
        seed=13,
        config={"alert_enabled": False},
    )
    return env


def make_observer_env():
    return make_enemy_env("e038_Observer_sc")


def test_playing_a_passive_only_card_does_not_activate_observer():
    env = make_observer_env()
    index, _ = add_hand_card(env, "pawn")
    board_before = sum(
        1 for row in env.state.player_board for program in row if program is not None
    )

    env.step(
        {
            "type": "PLAY_CARD",
            "params": {"hand_index": index, "row": 0, "col": 1},
        }
    )

    assert not any(card.def_id == "pawn" for card in env.state.void)
    after = sum(
        1 for row in env.state.player_board for program in row if program is not None
    )
    assert after == board_before + 1


def test_init_effect_activates_observer_but_keeps_source_card():
    env = make_observer_env()
    index, _ = add_hand_card(env, "knight")
    add_hand_card(env, "knight")

    env.step(
        {
            "type": "PLAY_CARD",
            "params": {"hand_index": index, "row": 1, "col": 0},
        }
    )

    source = env.state.player_board[1][0]
    assert source is not None and source.def_id == "knight"
    assert any(card.def_id == "knight" for card in env.state.void)


def test_pawn_trigger_activates_observer():
    env = make_observer_env()
    pawn = add_player_program(env, "pawn", 1, 1)
    add_hand_card(env, "pawn")
    observer = env.state.enemy_board[0][0]

    deal_damage(env.state, pawn, observer, 1, "PHYSICAL")

    assert pawn.runtime["pawn_counter"] == 1
    assert env.state.player_board[1][1] is pawn
    assert any(card.def_id == "pawn" for card in env.state.void)


def test_pawn_trigger_is_disabled_when_effects_are_removed():
    env = make_observer_env()
    pawn = add_player_program(env, "pawn", 1, 1)
    pawn.runtime["effects_removed"] = True
    observer = env.state.enemy_board[0][0]

    deal_damage(env.state, pawn, observer, 1, "PHYSICAL")

    assert pawn.runtime.get("pawn_counter", 0) == 0
    assert not any(card.def_id == "pawn" for card in env.state.void)


def test_chandelier_unique_trigger_fires_once_per_turn():
    env = make_enemy_env("e023_Chandelier_mw")
    chandelier = env.state.enemy_board[0][0]
    pawn_a = add_player_program(env, "pawn", 0, 1)
    pawn_b = add_player_program(env, "pawn", 0, 2)

    on_card_moved(env.state, pawn_a)
    on_card_moved(env.state, pawn_b)
    assert chandelier.atk == 2  # base 1 + one unique trigger

    env.state.turn_index += 1
    on_card_moved(env.state, pawn_a)
    assert chandelier.atk == 3


def test_guillotine_unique_trigger_fires_once_per_turn():
    env = make_enemy_env("e037_Guillotine_ex")
    for row, col in ((0, 1), (0, 2), (0, 3), (1, 1), (1, 2)):
        add_player_program(env, "rook", row, col)
    trigger = next(
        program
        for row in env.state.player_board
        for program in row
        if program is not None
    )

    on_player_effect_triggered(env.state, trigger)
    hp_after_first = [
        program.hp
        for row in env.state.player_board
        for program in row
        if program is not None
    ]
    on_player_effect_triggered(env.state, trigger)
    assert [
        program.hp
        for row in env.state.player_board
        for program in row
        if program is not None
    ] == hp_after_first

    env.state.turn_index += 1
    on_player_effect_triggered(env.state, trigger)
    assert all(
        program.hp < hp_after_first[index]
        for index, program in enumerate(
            program
            for row in env.state.player_board
            for program in row
            if program is not None
        )
    )


def test_decima_move_trigger_is_unique_per_turn():
    env = make_enemy_env("e089_Decima_dark")
    pawn_a = add_player_program(env, "pawn", 0, 1)
    pawn_b = add_player_program(env, "pawn", 0, 2)
    env.state.runtime.setdefault("enemy_zones", {"trash": [], "void": [], "deck": []})
    env.state.runtime["enemy_zones"]["trash"].append({"def_id": "e009_Bug_mw_normal"})

    on_card_moved(env.state, pawn_a)
    assert env.state.runtime["enemy_zones"]["trash"] == []
    on_card_moved(env.state, pawn_b)
    assert env.state.runtime["enemy_zones"]["trash"] == []


def test_king_manual_from_field_activates_observer_after_source_moves():
    env = make_observer_env()
    king = add_player_program(env, "king", 1, 2)
    copy_index, copy = add_hand_card(env, "king")

    env.step(
        {
            "type": "MANUAL_EFFECT",
            "params": {"source_id": king.instance_id},
        }
    )

    assert any(
        card.instance_id == king.instance_id
        for card in env.state.deck + env.state.hand
    )
    assert any(card.instance_id == copy.instance_id for card in env.state.void)


def test_king_manual_from_trash_activates_observer():
    env = make_observer_env()
    king = CardInstance("trash-king", "king", "TRASH")
    env.state.trash.append(king)
    _, copy = add_hand_card(env, "king")

    env.step(
        {
            "type": "MANUAL_EFFECT_FROM_TRASH",
            "params": {"card_instance_id": king.instance_id},
        }
    )

    assert any(
        card.instance_id == king.instance_id
        for card in env.state.deck + env.state.hand
    )
    assert any(card.instance_id == copy.instance_id for card in env.state.void)


def test_checkmate_ability_activates_observer_effect():
    env = make_observer_env()
    env.state.ability_charge = 5
    env.state.hand.append(CardInstance("copy", "checkmate", "HAND"))

    env.step(
        {
            "type": "PLAY_CHECKMATE",
            "params": {"row": 1, "col": 2},
        }
    )

    assert env.state.player_board[1][2] is not None
    assert any(card.def_id == "checkmate" for card in env.state.void)


def test_manual_effect_activates_observer():
    env = make_observer_env()
    knight = add_player_program(env, "knight", 1, 2)
    add_hand_card(env, "knight")
    observer = env.state.enemy_board[0][0]

    env.step(
        {
            "type": "MANUAL_EFFECT",
            "params": {
                "source_id": knight.instance_id,
                "target_id": observer.instance_id,
            },
        }
    )

    assert env.state.player_board[1][2] is knight
    assert any(card.def_id == "knight" for card in env.state.void)
