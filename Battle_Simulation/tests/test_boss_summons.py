"""Boss summon table checks (data extracted from locEnemy/effectsEnemy)."""

from pathlib import Path

import pytest

from checkmate_sim import CheckmateBattleEnv, load_enemy_csv
from checkmate_sim.boss_catalog import ALL_BOSS_SUMMON_IDS
from checkmate_sim.boss_summons import (
    SUMMON_RULES,
    rules_for,
    summon_boss_minions,
)

CSV_PATH = (
    Path(__file__).resolve().parents[2]
    / "enemy_data"
    / "quantum_protocol_enemy_cards_sim.csv"
)


@pytest.fixture(scope="module")
def catalog():
    return load_enemy_csv(CSV_PATH).runtime_definitions()


def make_env(catalog, boss_id):
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 100,
            "deck": "CHECKMATE_DEFAULT",
            "enemy_catalog": catalog,
            "waves": [
                {
                    "id": "boss_summon",
                    "spawns": [
                        {
                            "enemy_id": boss_id,
                            "row": 0,
                            "col": 2,
                            "countdown_override": catalog[boss_id]["default_countdown"],
                        }
                    ],
                }
            ],
        },
        seed=7,
        config={"alert_enabled": False},
    )
    return env


def enemies(env):
    return [
        card
        for row in env.state.enemy_board
        for card in row
        if card is not None
    ]


def test_all_rule_minions_are_known_boss_summons():
    for boss_id, rules in SUMMON_RULES.items():
        for rule in rules:
            minions = rule.minion if isinstance(rule.minion, tuple) else (rule.minion,)
            for minion in minions:
                assert minion in ALL_BOSS_SUMMON_IDS, (boss_id, minion)


def test_rules_are_declared_for_canonical_bosses():
    canonical = {
        "e042_Zyrite_z",
        "e044_Zlime_z",
        "e046_Zarakuri_z",
        "e047_Zeaper_z",
        "e050_Zirus_z",
        "e065_Remi_dark",
        "e067_Plasma_dark",
        "e074_Demeter_dark",
        "e076_Persephone_dark",
        "e078_Lorado_dark",
        "e083_Treasure_dark",
        "e085_Amaterasu_dark",
        "e087_Tsukuyomi_dark",
    }
    for boss_id in canonical:
        # Zirus itself has no direct summon; its arms do.
        if boss_id == "e050_Zirus_z":
            continue
        assert rules_for(boss_id), boss_id


def test_zyrite_summons_two_fragments(catalog):
    env = make_env(catalog, "e042_Zyrite_z")
    boss = enemies(env)[0]
    summon_boss_minions(env.state, boss, "manual", env._next_id)
    fragments = [c for c in enemies(env) if c.def_id == "e043_ZyriteFragment_z"]
    assert len(fragments) == 2


def test_plus_zyrite_fragments_get_counter_hp(catalog):
    env = make_env(catalog, "e094_Zyrite_z_")
    boss = enemies(env)[0]
    boss.runtime["counter"] = 2
    summon_boss_minions(env.state, boss, "manual", env._next_id)
    fragments = [c for c in enemies(env) if c.def_id == "e095_ZyriteFragment_z_"]
    assert len(fragments) == 2
    assert all(card.max_hp == 4 for card in fragments)


def test_zlime_damage_summons_zlob_with_damage_hp(catalog):
    env = make_env(catalog, "e044_Zlime_z")
    boss = enemies(env)[0]
    summon_boss_minions(env.state, boss, "damaged", env._next_id, damage=3)
    zlobs = [c for c in enemies(env) if c.def_id == "e045_Zlob_z"]
    assert len(zlobs) == 1
    assert zlobs[0].hp == 3


def test_plasma_spawns_energy_per_hand_card(catalog):
    env = make_env(catalog, "e067_Plasma_dark")
    boss = enemies(env)[0]
    hand_count = len(env.state.hand)
    assert hand_count > 0
    summon_boss_minions(env.state, boss, "manual", env._next_id)
    assert len([c for c in enemies(env) if c.def_id == "e068_Energy_dark"]) == hand_count


def test_demeter_minion_hp_uses_empty_player_slots(catalog):
    env = make_env(catalog, "e074_Demeter_dark")
    boss = enemies(env)[0]
    empty_slots = sum(
        1 for row in env.state.player_board for card in row if card is None
    )
    summon_boss_minions(env.state, boss, "manual", env._next_id)
    thorns = [c for c in enemies(env) if c.def_id == "e075_BlackThorns"]
    assert len(thorns) == 1
    assert thorns[0].hp == max(1, empty_slots * 2)
