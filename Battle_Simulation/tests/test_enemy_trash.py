from __future__ import annotations

from pathlib import Path

from checkmate_sim import CheckmateBattleEnv, load_enemy_csv
from checkmate_sim.enemy_effects import attack_front, resolve_enemy_manual
from checkmate_sim.resolver import enemy_programs
from checkmate_sim.enemy_effects import clear_enemy_trash
from tests.conftest import add_player_program


CSV_PATH = (
    Path(__file__).resolve().parents[2]
    / "enemy_data"
    / "quantum_protocol_enemy_cards_sim.csv"
)


def make_b10_env():
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 100,
            "deck": "CHECKMATE_DEFAULT",
            "enemy_catalog": load_enemy_csv(CSV_PATH).runtime_definitions(),
            "waves": [
                {
                    "id": "b10",
                    "spawns": [
                        {
                            "enemy_id": "e089_Decima_dark",
                            "row": 1,
                            "col": 0,
                            "countdown_override": 99,
                        },
                        {
                            "enemy_id": "e093_DarkPower",
                            "row": 0,
                            "col": 1,
                            "countdown_override": 99,
                        },
                    ],
                }
            ],
        },
        seed=7,
        config={"alert_enabled": False},
    )
    return env


def test_enemy_trash_is_cleared_at_enemy_turn_start(env):
    env.state.runtime.setdefault("enemy_zones", {"trash": [], "void": [], "deck": []})
    env.state.runtime["enemy_zones"]["trash"].append({"def_id": "e003_Sentry_sc"})

    # A PASS ends the player turn and therefore starts the enemy turn.
    _, result = env.step({"type": "PASS", "params": {}})

    assert result.legal
    assert env.state.runtime["enemy_zones"]["trash"] == []


def test_clear_enemy_trash_is_idempotent(env):
    state = env.state
    state.runtime.setdefault("enemy_zones", {"trash": [], "void": [], "deck": []})
    state.runtime["enemy_zones"]["trash"].extend(
        [{"def_id": "e003_Sentry_sc"}, {"def_id": "e009_Bug_mw_normal"}]
    )
    assert clear_enemy_trash(state) == 2
    assert clear_enemy_trash(state) == 0


def test_decima_post_attack_decompiles_all_other_field_cards():
    env = make_b10_env()
    target = add_player_program(env, "pawn", 1, 0)
    target.hp = 10
    other = add_player_program(env, "pawn", 0, 4)
    boss = next(p for p in enemy_programs(env.state) if p.def_id == "e089_Decima_dark")

    attack_front(env.state, boss)

    assert env.state.player_board[1][0] is None
    assert env.state.player_board[0][4] is None
    assert env.state.enemy_board[0][1] is None
    player_trash_ids = {card.instance_id for card in env.state.trash}
    assert target.instance_id in player_trash_ids
    assert other.instance_id in player_trash_ids
    enemy_trash_defs = [
        item["def_id"] for item in env.state.runtime["enemy_zones"]["trash"]
    ]
    assert "e093_DarkPower" in enemy_trash_defs
    assert boss in enemy_programs(env.state)


def test_decima_trash_cards_are_placed_left_to_right_front_to_back():
    env = make_b10_env()
    boss = next(p for p in enemy_programs(env.state) if p.def_id == "e089_Decima_dark")
    env.state.runtime.setdefault("enemy_zones", {"trash": [], "void": [], "deck": []})
    env.state.runtime["enemy_zones"]["trash"] = [
        {"def_id": "e009_Bug_mw_normal"},
        {"def_id": "e009_Bug_mw_normal"},
    ]

    resolve_enemy_manual(env.state, boss, env._next_id)

    # The first empty slots in front-to-back/left-to-right order.
    assert env.state.enemy_board[1][1] is not None
    assert env.state.enemy_board[1][2] is not None
    # [3] refills the trash with the three spell-minion cards.
    trash_defs = {
        item["def_id"] for item in env.state.runtime["enemy_zones"]["trash"]
    }
    assert {"e090_Ignis_dark", "e091_Gravitas_dark", "e092_Creo_dark"} <= trash_defs


def test_decima_playing_spell_minion_triggers_initial_effect():
    env = make_b10_env()
    boss = next(p for p in enemy_programs(env.state) if p.def_id == "e089_Decima_dark")
    target = add_player_program(env, "pawn", 1, 1)
    env.state.runtime.setdefault("enemy_zones", {"trash": [], "void": [], "deck": []})
    env.state.runtime["enemy_zones"]["trash"] = [{"def_id": "e090_Ignis_dark"}]

    resolve_enemy_manual(env.state, boss, env._next_id)

    # Ignis.dark is played from the top of trash and its INITIALIZE attacks
    # the front player card.
    assert target.hp == target.max_hp - 1
