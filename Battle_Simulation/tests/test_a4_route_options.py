from __future__ import annotations

from pathlib import Path

from checkmate_sim import CheckmateBattleEnv
from checkmate_sim.a4_generation import (
    A4_BOSS_FORMATIONS,
    A4_CACHE_IDS,
    A4_ROUTE_OPTIONS,
    A4_SECTOR_TIER_POOLS,
    A4GenerationConfig,
)
from checkmate_sim.a4_route_options import (
    generate_a4_route_options,
    materialize_a4_level,
)
from checkmate_sim.enemy_data import load_enemy_csv

WORKSPACE = Path(__file__).resolve().parents[2]
ENEMY_CSV = WORKSPACE / "enemy_data/quantum_protocol_enemy_cards_sim.csv"


def test_a4_three_route_options_per_stage_and_materialize():
    catalog = load_enemy_csv(ENEMY_CSV)
    option_level = generate_a4_route_options(
        catalog, A4GenerationConfig(seed=20261217)
    )
    stage_options = option_level["route_options"]
    assert len(stage_options) == 3
    allowed_by_sector = {
        sector: {
            eid
            for tier_entries in tiers.values()
            for eid, _ in tier_entries
        }
        | set(A4_CACHE_IDS)
        for sector, tiers in A4_SECTOR_TIER_POOLS.items()
    }
    for sector, options in enumerate(stage_options, start=1):
        assert len(options) == 3  # three independent route choices
        for option in options:
            route = option["route"]
            pools = option["pools"]
            assert route["sector"] == sector
            assert route["boss_id"] in {
                o.boss_id for o in A4_ROUTE_OPTIONS[sector]
            }
            assert len(pools["enemies0"]) == 4
            assert len(pools["enemies1"]) == 3
            assert len(pools["enemies2"]) == 2
            run_allowed = (
                set(pools["enemies0"])
                | set(pools["enemies1"])
                | set(pools["enemies2"])
                | set(A4_CACHE_IDS)
            )
            assert run_allowed <= allowed_by_sector[sector]

    choices = [0, 1, 2]
    level = materialize_a4_level(catalog, option_level, choices)
    assert len(level["waves"]) == 21
    assert [r["boss_id"] for r in level["routes"]] == [
        stage_options[s - 1][choices[s - 1]]["route"]["boss_id"]
        for s in (1, 2, 3)
    ]
    # The selected options' Boss waves have the exact selected formations.
    for idx, option in zip((7, 14, 20), [stage_options[s][choices[s]] for s in range(3)]):
        boss_id = option["route"]["boss_id"]
        expected = {(eid, row, col) for eid, row, col in A4_BOSS_FORMATIONS[boss_id]}
        actual = {
            (s["enemy_id"], s["row"], s["col"])
            for s in level["waves"][idx]["spawns"]
        }
        assert actual == expected

    # Normal wave spawns stay inside that stage's selected pools.
    for sector, wave_range in ((1, range(0, 6)), (2, range(8, 13)), (3, range(15, 19))):
        selected_pools = stage_options[sector - 1][choices[sector - 1]]["pools"]
        allowed = (
            set(selected_pools["enemies0"])
            | set(selected_pools["enemies1"])
            | set(selected_pools["enemies2"])
            | set(A4_CACHE_IDS)
        )
        for wi in wave_range:
            assert all(s["enemy_id"] in allowed for s in level["waves"][wi]["spawns"])

    # A different triple materializes a different stage content.
    other = materialize_a4_level(catalog, option_level, [2, 0, 1])
    assert other["routes"] != level["routes"]

    env = CheckmateBattleEnv()
    obs = env.reset(level, seed=20261217)
    assert obs["battle"]["wave_index"] == 0
    legal = env.get_legal_actions()
    assert legal
    _, res = env.step(legal[0])
    assert res.legal
