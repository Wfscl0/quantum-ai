from __future__ import annotations

from pathlib import Path

from checkmate_sim.boss_catalog import (
    ALL_BOSS_IDS,
    ALL_BOSS_SUMMON_IDS,
    BOSS_GROUPS,
    boss_family_for,
    is_boss_id,
    is_boss_summon,
)
from checkmate_sim.enemy_data import load_enemy_csv
from checkmate_sim.scenario_yaml import scenario_reward


ROOT = Path(__file__).resolve().parents[2]


def test_boss_ids_match_local_enemy_catalog():
    catalog = load_enemy_csv(
        ROOT / "enemy_data/quantum_protocol_enemy_cards_sim.csv"
    )
    for boss_id in ALL_BOSS_IDS:
        record = catalog.get(boss_id)
        assert record.role == "boss", boss_id
    for summon_id in ALL_BOSS_SUMMON_IDS:
        record = catalog.get(summon_id)
        assert record.role in {"boss", "boss_minion", "boss_part", "enemy"}


def test_same_boss_is_merged_into_one_family():
    assert len(ALL_BOSS_IDS) == sum(
        len(family["boss_ids"]) for family in BOSS_GROUPS.values()
    )
    assert boss_family_for("e044_Zlime_z") == "Zlime.z"
    assert boss_family_for("e096_Zlime_z_") == "Zlime.z"
    assert boss_family_for("e045_Zlob_z") == "Zlime.z"
    assert is_boss_id("e044_Zlime_z")
    assert not is_boss_id("e045_Zlob_z")


def test_static_enemy_is_not_a_boss_summon():
    class Dummy:
        def __init__(self, def_id, runtime):
            self.def_id = def_id
            self.runtime = runtime

    static_virus = Dummy("e015_Blue_virus", {"enemy_metadata": {"role": "enemy"}})
    summoned_virus = Dummy(
        "e015_Blue_virus",
        {
            "enemy_metadata": {"role": "enemy"},
            "summoned_by_effect": True,
        },
    )
    minion = Dummy(
        "e043_ZyriteFragment_z",
        {"enemy_metadata": {"role": "boss_minion"}},
    )

    assert not is_boss_summon(static_virus)
    assert is_boss_summon(summoned_virus)
    assert is_boss_summon(minion)


def test_boss_kill_is_rewarded_separately_from_summon_kills():
    reward_fn = scenario_reward(
        {
            "reward_config": {
                "boss_kill": 50.0,
                "shaping": {
                    "enemy_killed": 3.0,
                    "boss_damage_dealt": 0.3,
                },
            }
        }
    )
    previous = {
        "enemy_board": [
            [
                {
                    "instance_id": "boss",
                    "def_id": "e044_Zlime_z",
                    "hp": 40,
                    "countdown": 6,
                },
                {
                    "instance_id": "summon",
                    "def_id": "e045_Zlob_z",
                    "hp": 2,
                    "countdown": 6,
                },
            ]
        ],
        "player": {"hp": 16},
        "alert": {"value": 0},
        "battle": {"wave_index": 14},
    }
    current = {
        "enemy_board": [[None, None]],
        "player": {"hp": 16},
        "alert": {"value": 0},
        "battle": {"wave_index": 14},
    }

    reward = reward_fn(previous, current, {"terminal": False, "result": None})

    # 2 kills * 3 + boss kill 50 + 40 boss damage * 0.3 = 68
    assert reward == 68.0
