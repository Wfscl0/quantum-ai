from pathlib import Path

import pytest

from checkmate_sim import CheckmateBattleEnv, load_enemy_csv
from checkmate_sim.resolver import deal_damage
from tests.conftest import add_player_program


CSV_PATH = (
    Path(__file__).resolve().parents[2]
    / "enemy_data"
    / "quantum_protocol_enemy_cards_sim.csv"
)


@pytest.fixture(scope="module")
def catalog():
    return load_enemy_csv(CSV_PATH).runtime_definitions()


def make_boss_env(catalog, boss_id):
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 100,
            "deck": "CHECKMATE_DEFAULT",
            "enemy_catalog": catalog,
            "waves": [
                {
                    "id": "boss_cycle",
                    "spawns": [
                        {
                            "enemy_id": boss_id,
                            "row": 0,
                            "col": 0,
                            "countdown_override": (
                                catalog[boss_id]["default_countdown"]
                            ),
                        }
                    ],
                }
            ],
        },
        seed=5,
        config={"alert_enabled": False},
    )
    return env


def timer_zero(env, boss):
    boss.countdown = 1
    _, result = env.step({"type": "PASS", "params": {}})
    assert result.legal
    assert boss.countdown == 6


@pytest.mark.parametrize(
    "boss_id",
    [
        "e042_Zyrite_z",
        "e044_Zlime_z",
        "e094_Zyrite_z_",
        "e096_Zlime_z_",
    ],
)
def test_original_countdown_bosses_start_at_four_and_reset_to_six(
    catalog, boss_id
):
    env = make_boss_env(catalog, boss_id)
    boss = env.state.enemy_board[0][0]

    assert boss.countdown == 4
    timer_zero(env, boss)


def boss_logs(env):
    return [
        log
        for log in env.state.log
        if log.type in {"BOSS_MODULE", "BOSS_ATTACK"}
    ]


def test_zyrite_cycle_is_module1_module2_then_attack(catalog):
    env = make_boss_env(catalog, "e042_Zyrite_z")
    boss = env.state.enemy_board[0][0]
    rook = add_player_program(env, "rook", 0, 0)

    timer_zero(env, boss)
    assert sum(
        card is not None and card.def_id == "e043_ZyriteFragment_z"
        for row in env.state.enemy_board
        for card in row
    ) == 2
    assert rook.hp == 4
    assert boss.runtime["boss_next_action"] == "MODULE_2"

    timer_zero(env, boss)
    assert rook.hp == 3
    assert boss.runtime["boss_next_action"] == "ATTACK"

    timer_zero(env, boss)
    assert rook.hp == 2
    assert boss.runtime["boss_action_index"] == 0
    assert boss.runtime["boss_next_action"] == "MODULE_1"
    assert [log.type for log in boss_logs(env)] == [
        "BOSS_MODULE",
        "BOSS_MODULE",
        "BOSS_ATTACK",
    ]
    assert [log.payload.get("module_index") for log in boss_logs(env)[:2]] == [1, 2]


def test_zlime_cycle_is_one_module_then_attack(catalog):
    env = make_boss_env(catalog, "e044_Zlime_z")
    boss = env.state.enemy_board[0][0]
    rook = add_player_program(env, "rook", 0, 0)

    timer_zero(env, boss)
    assert rook.hp == 3
    timer_zero(env, boss)
    assert rook.hp == 2
    assert [log.type for log in boss_logs(env)] == [
        "BOSS_MODULE",
        "BOSS_ATTACK",
    ]


def test_zyrite_plus_modules_are_separate(catalog):
    env = make_boss_env(catalog, "e094_Zyrite_z_")
    boss = env.state.enemy_board[0][0]
    boss.runtime["counter"] = 2
    rook = add_player_program(env, "rook", 0, 0)

    timer_zero(env, boss)
    fragments = [
        card
        for row in env.state.enemy_board
        for card in row
        if card is not None and card.def_id == "e095_ZyriteFragment_z_"
    ]
    assert len(fragments) == 2
    assert all(card.max_hp == 4 for card in fragments)

    boss.hp -= 5
    fragments[0].hp -= 1
    timer_zero(env, boss)
    assert boss.hp == boss.max_hp
    assert fragments[0].hp == fragments[0].max_hp
    assert boss.runtime["counter"] == 3
    assert rook.hp == 4

    timer_zero(env, boss)
    assert rook.hp == 3
    assert [log.type for log in boss_logs(env)] == [
        "BOSS_MODULE",
        "BOSS_MODULE",
        "BOSS_ATTACK",
    ]


def test_zlime_plus_modules_are_separate(catalog):
    env = make_boss_env(catalog, "e096_Zlime_z_")
    boss = env.state.enemy_board[0][0]
    rook = add_player_program(env, "rook", 0, 0)

    timer_zero(env, boss)
    minions = [
        card
        for row in env.state.enemy_board
        for card in row
        if card is not None and card.def_id == "e097_Zlob_z_"
    ]
    assert len(minions) == 8
    assert all(card.hp == 18 for card in minions)
    assert rook.hp == 4

    timer_zero(env, boss)
    assert rook.hp == 3

    timer_zero(env, boss)
    assert rook.hp == 2
    assert [log.type for log in boss_logs(env)] == [
        "BOSS_MODULE",
        "BOSS_MODULE",
        "BOSS_ATTACK",
    ]


@pytest.mark.parametrize(
    ("boss_id", "initial_countdown"),
    [
        ("e042_Zyrite_z", 4),
        ("e044_Zlime_z", 4),
        ("e046_Zarakuri_z", 4),
        ("e047_Zeaper_z", 4),
        ("e050_Zirus_z", 4),
        ("e055_Zira_z_collision_first", 4),
        ("e057_Zira_z_collision_second", 4),
        ("e058_Zira_z_fall_first", 4),
        ("e060_Zira_z_fall_second", 4),
        ("e061_Zira_z_fall_third", 4),
        ("e064_Zira_z_fall_final", 4),
        ("e065_Remi_dark", 4),
        ("e067_Plasma_dark", 4),
        ("e069_MasterKobo_dark", 4),
        ("e074_Demeter_dark", 4),
        ("e076_Persephone_dark", 4),
        ("e078_Lorado_dark", 6),
        ("e082_Griffin_dark", 4),
        ("e085_Amaterasu_dark", 2),
        ("e087_Tsukuyomi_dark", 4),
        ("e089_Decima_dark", 4),
        ("e094_Zyrite_z_", 4),
        ("e096_Zlime_z_", 4),
        ("e098_Zarakuri_z_", 4),
        ("e100_Zeaper_z_", 4),
    ],
)
def test_all_z_and_dark_main_bosses_have_countdowns(
    catalog, boss_id, initial_countdown
):
    env = make_boss_env(catalog, boss_id)
    boss = env.state.enemy_board[0][0]
    assert boss.countdown == initial_countdown
    assert boss.runtime["boss_module_count"] >= 1
    assert boss.runtime["boss_next_action"] == "MODULE_1"


def test_lorado_dark_starts_at_six_and_resets_to_six(catalog):
    env = make_boss_env(catalog, "e078_Lorado_dark")
    boss = env.state.enemy_board[0][0]
    rook = add_player_program(env, "rook", 0, 0)

    assert boss.countdown == 6
    timer_zero(env, boss)
    assert rook.hp == 3


def test_decima_dark_starts_at_four_and_resets_to_six(catalog):
    env = make_boss_env(catalog, "e089_Decima_dark")
    boss = env.state.enemy_board[0][0]

    assert boss.countdown == 4
    boss.countdown = 1
    _, result = env.step({"type": "PASS", "params": {}})

    assert result.legal
    assert boss.countdown == 6


def test_amaterasu_dark_starts_at_two_and_resets_to_six(catalog):
    env = make_boss_env(catalog, "e085_Amaterasu_dark")
    boss = env.state.enemy_board[0][0]

    assert boss.countdown == 2
    boss.countdown = 1
    _, result = env.step({"type": "PASS", "params": {}})

    assert result.legal
    assert boss.countdown == 6


def test_zero_attack_boss_without_attack_growth_only_uses_modules(catalog):
    env = make_boss_env(catalog, "e065_Remi_dark")
    boss = env.state.enemy_board[0][0]
    rook = add_player_program(env, "rook", 0, 0)

    timer_zero(env, boss)
    assert boss.runtime["boss_next_action"] == "MODULE_1"
    assert rook.hp == 4

    timer_zero(env, boss)
    assert boss.runtime["boss_next_action"] == "MODULE_1"
    assert rook.hp == 4
    assert [log.type for log in boss_logs(env)] == [
        "BOSS_MODULE",
        "BOSS_MODULE",
    ]


def test_zero_attack_boss_with_attack_growth_keeps_attack_step(catalog):
    env = make_boss_env(catalog, "e065_Remi_dark")
    boss = env.state.enemy_board[0][0]
    boss.runtime["can_increase_attack"] = True

    timer_zero(env, boss)
    assert boss.runtime["boss_next_action"] == "ATTACK"

    timer_zero(env, boss)
    assert [log.type for log in boss_logs(env)] == [
        "BOSS_MODULE",
        "BOSS_ATTACK",
    ]


def test_boss_reset_countdown_is_not_reduced_by_threat_level(catalog):
    env = make_boss_env(catalog, "e065_Remi_dark")
    boss = env.state.enemy_board[0][0]
    env.state.alert.level = 2
    env.state.alert.value = 6
    boss.countdown = 1

    _, result = env.step({"type": "PASS", "params": {}})

    assert result.legal
    assert boss.countdown == 6


def test_boss_initial_countdown_is_reduced_by_threat_level(catalog):
    env = make_boss_env(catalog, "e065_Remi_dark")
    env.state.enemy_board[0][0] = None
    env.state.alert.level = 2
    env.state.alert.value = 6

    env._start_wave(0)
    boss = env.state.enemy_board[0][0]

    assert boss.countdown == 2
