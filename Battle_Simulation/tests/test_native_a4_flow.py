from __future__ import annotations

import sys
from pathlib import Path

from checkmate_sim.a4_generation import A4GenerationConfig
from checkmate_sim.a4_route_options import generate_a4_route_options, materialize_a4_level
from checkmate_sim.enemy_data import load_enemy_csv

WORKSPACE = Path(__file__).resolve().parents[2]
ENEMY_CSV = WORKSPACE / "enemy_data/quantum_protocol_enemy_cards_sim.csv"
HERE = Path(__file__).resolve().parents[1] / "repro/true_a4"
sys.path.insert(0, str(HERE))

from true_a4_utils import BOSS_WAVES, STAGE_WAVES, build_search_level, stage_of_wave  # noqa: E402


def test_native_a4_phases_hide_future_routes_and_keep_current_public_boss():
    catalog = load_enemy_csv(ENEMY_CSV)
    option_level = generate_a4_route_options(catalog, A4GenerationConfig(seed=20261217))
    choices = [2, 1, 0]
    level = materialize_a4_level(catalog, option_level, choices)
    placeholder_options = generate_a4_route_options(
        catalog, A4GenerationConfig(seed=0)
    )
    placeholder = materialize_a4_level(catalog, placeholder_options, [0, 0, 0])

    assert len(level["waves"]) == 25
    assert [stage_of_wave(w) for w in (0, 1, 2, 9, 10, 17, 18, 24)] == [
        -1, 0, 0, 0, 1, 1, 2, 2
    ]
    assert STAGE_WAVES == [(1, 10), (10, 18), (18, 25)] and BOSS_WAVES == (9, 17, 24)

    # section0: no route was selected yet; all three stage ranges are hidden.
    section0 = build_search_level(level, placeholder, -1)
    assert section0["waves"][0]["spawns"][0]["enemy_id"] == "e040_BitCache_section0"
    for stage in range(3):
        assert section0["routes"][stage] == placeholder["routes"][stage]
        a, b = STAGE_WAVES[stage]
        for wi in range(a, b):
            if wi == BOSS_WAVES[stage]:
                assert section0["waves"][wi]["spawns"] == []
            else:
                assert section0["waves"][wi] == placeholder["waves"][wi]

    # stage1 selected: stage1 public Boss is exact; stage2/3 Bosses hidden.
    stage1 = build_search_level(level, placeholder, 0)
    assert stage1["routes"][0] == level["routes"][0]
    assert stage1["routes"][1] == placeholder["routes"][1]
    assert stage1["waves"][9]["spawns"] == level["waves"][9]["spawns"]
    assert stage1["waves"][17]["spawns"] == [] and stage1["waves"][24]["spawns"] == []
    # The stage's public Boss sits exactly one public CorruptedBit waystone
    # after the last normal wave (and two waves before the route selector).
    assert stage1["waves"][8]["spawns"][0]["enemy_id"] == "CorruptedBit"
    assert stage1["waves"][10]["id"] == "a4_s2_navigation"

    # stage2 selected: stage2 Boss public, stage3 hidden; per-stage route
    # selector waves still sit before their stage.
    stage2 = build_search_level(level, placeholder, 1)
    assert stage2["waves"][17]["spawns"] == level["waves"][17]["spawns"]
    assert stage2["waves"][24]["spawns"] == []
    assert stage2["waves"][18]["id"] == "a4_s3_navigation"
    assert A4GenerationConfig().player_hp == 16
    assert level["player_hp"] == 16
