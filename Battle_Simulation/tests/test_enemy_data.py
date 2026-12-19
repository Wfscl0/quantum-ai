import json
from pathlib import Path

from checkmate_sim import (
    CheckmateBattleEnv,
    LevelGenerationConfig,
    generate_levels,
    load_and_generate_levels,
    load_enemy_csv,
)


CSV_PATH = (
    Path(__file__).resolve().parents[2]
    / "enemy_data"
    / "quantum_protocol_enemy_cards_sim.csv"
)


def test_load_enemy_csv_exposes_records_and_metadata():
    catalog = load_enemy_csv(CSV_PATH)

    assert len(catalog.records) == 103
    sentry = catalog.get("e003_Sentry_sc")
    assert sentry.display_name == "Sentry.sc"
    assert sentry.attack == 1
    assert sentry.hp == 2
    assert sentry.attack_turn == 6
    assert sentry.simulation_ready

    red_wrm = catalog.get("e013_Red_wrm")
    assert red_wrm.attack_turn is None
    assert red_wrm.to_runtime_definition()["default_countdown"] is None

    variable_hp = catalog.get("e097_Zlob_z_")
    assert variable_hp.hp is None
    assert not variable_hp.simulation_ready


def test_z_and_dark_attack_countdowns_use_family_defaults():
    catalog = load_enemy_csv(CSV_PATH)

    for record in catalog.records.values():
        name = (record.display_name or record.name).lower()
        if ".z" not in name and ".dark" not in name:
            continue
        if record.id == "e078_Lorado_dark":
            expected = 6
        elif record.id == "e085_Amaterasu_dark":
            expected = 2
        elif record.role.lower() == "boss":
            expected = 4
        else:
            expected = None if record.attack_turn is None else 4
        assert record.default_countdown == expected
        assert record.to_runtime_definition()["default_countdown"] == expected


def test_all_z_and_dark_main_bosses_reset_to_six():
    catalog = load_enemy_csv(CSV_PATH)

    for record in catalog.records.values():
        name = (record.display_name or record.name).lower()
        if record.role.lower() != "boss":
            continue
        if ".z" not in name and ".dark" not in name:
            continue
        runtime = record.to_runtime_definition()
        assert runtime["countdown_after_action"] == 6


def test_lorado_dark_is_special_six_countdown():
    record = load_enemy_csv(CSV_PATH).get("e078_Lorado_dark")
    runtime = record.to_runtime_definition()

    assert record.attack_turn is None
    assert runtime["default_countdown"] == 6
    assert runtime["countdown_after_action"] == 6


def test_decima_dark_is_special_four_countdown():
    record = load_enemy_csv(CSV_PATH).get("e089_Decima_dark")
    runtime = record.to_runtime_definition()

    assert record.attack_turn is None
    assert runtime["default_countdown"] == 4
    assert runtime["countdown_after_action"] == 6


def test_amaterasu_dark_is_special_two_countdown():
    record = load_enemy_csv(CSV_PATH).get("e085_Amaterasu_dark")
    runtime = record.to_runtime_definition()

    assert record.attack_turn is None
    assert runtime["default_countdown"] == 2
    assert runtime["countdown_after_action"] == 6


def test_generate_multiple_levels_with_multiple_waves_is_deterministic():
    catalog = load_enemy_csv(CSV_PATH)
    config = LevelGenerationConfig(
        level_count=3,
        waves_per_level=4,
        min_enemies_per_wave=2,
        max_enemies_per_wave=3,
        seed=42,
    )

    first = generate_levels(catalog, config)
    second = generate_levels(catalog, config)

    assert first == second
    assert len(first) == 3
    assert all(len(level["waves"]) == 4 for level in first)
    assert all(level["enemy_catalog"] for level in first)
    for level in first:
        for wave in level["waves"]:
            assert 2 <= len(wave["spawns"]) <= 3
            positions = {
                (spawn["row"], spawn["col"]) for spawn in wave["spawns"]
            }
            assert len(positions) == len(wave["spawns"])
    json.dumps(first, ensure_ascii=False)


def test_generated_level_can_reset_existing_simulator():
    levels = load_and_generate_levels(
        CSV_PATH,
        {
            "level_count": 2,
            "waves_per_level": 2,
            "min_enemies_per_wave": 1,
            "max_enemies_per_wave": 2,
            "seed": 7,
        },
    )

    env = CheckmateBattleEnv()
    observation = env.reset(levels[0], seed=99)

    spawned = [
        enemy
        for row in observation["enemy_board"]
        for enemy in row
        if enemy is not None
    ]
    assert spawned
    assert all(enemy["def_id"] in levels[0]["enemy_catalog"] for enemy in spawned)
    assert env.clone().get_state_hash() == env.get_state_hash()


def test_enemy_without_attack_turn_never_gets_countdown_or_auto_attack():
    catalog = load_enemy_csv(CSV_PATH)
    enemy_id = "e013_Red_wrm"
    battle = {
        "player_hp": 20,
        "deck": "CHECKMATE_DEFAULT",
        "enemy_catalog": catalog.runtime_definitions([enemy_id]),
        "waves": [
            {
                "id": "non_attacker",
                "spawns": [
                    {
                        "enemy_id": enemy_id,
                        "row": 0,
                        "col": 0,
                        "countdown_override": None,
                    }
                ],
            }
        ],
    }
    env = CheckmateBattleEnv()
    env.reset(battle, seed=1, config={"alert_enabled": False})
    enemy = env.state.enemy_board[0][0]

    assert enemy.countdown is None
    assert enemy.intents == []
    for _ in range(10):
        env.step({"type": "PASS", "params": {}})
    assert env.state.player_hp == 20


def test_generator_can_place_boss_in_final_wave():
    catalog = load_enemy_csv(CSV_PATH)
    levels = generate_levels(
        catalog,
        {
            "level_count": 1,
            "waves_per_level": 2,
            "min_enemies_per_wave": 1,
            "max_enemies_per_wave": 1,
            "include_boss_final_wave": True,
            "seed": 3,
        },
    )

    final_enemy_id = levels[0]["waves"][-1]["spawns"][0]["enemy_id"]
    assert levels[0]["enemy_catalog"][final_enemy_id]["metadata"]["role"] == "boss"
