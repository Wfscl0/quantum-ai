import csv
import json
import random
from collections import Counter
from pathlib import Path

from checkmate_sim import (
    A4GenerationConfig,
    CheckmateBattleEnv,
    ObservedTemplateId,
    Position,
    build_preview_density,
    export_generated_a4_waves_csv,
    generate_a4_level,
    generate_a4_wave,
    load_enemy_csv,
    mirror_col,
    symmetry_score,
)


CSV_PATH = (
    Path(__file__).resolve().parents[2]
    / "enemy_data"
    / "quantum_protocol_enemy_cards_sim.csv"
)


def _catalog():
    return load_enemy_csv(CSV_PATH)


def test_a4_level_is_deterministic_serializable_and_simulator_ready():
    catalog = _catalog()
    config = A4GenerationConfig(seed=42, waves_per_sector=2)

    first = generate_a4_level(catalog, config)
    second = generate_a4_level(catalog, config)

    assert first == second
    assert first["ascension"] == 4
    assert first["board"] == {"rows": 2, "cols": 5}
    assert len(first["routes"]) == 3
    assert len(first["waves"]) == 9
    json.dumps(first, ensure_ascii=False)

    env = CheckmateBattleEnv()
    observation = env.reset(first, seed=42)
    assert any(
        enemy is not None
        for row in observation["enemy_board"]
        for enemy in row
    )


def test_a4_positions_are_unique_in_bounds_and_preview_matches():
    catalog = _catalog()
    rng = random.Random(7)
    for sector in range(1, 4):
        for wave_index in range(1, 4):
            wave = generate_a4_wave(
                rng,
                catalog,
                sector,
                wave_index,
                "guillotine_pathogen",
            )
            positions = [enemy.position for enemy in wave.enemies]
            assert len(positions) == len(set(positions))
            assert all(0 <= position.row < 2 for position in positions)
            assert all(0 <= position.col < 5 for position in positions)
            col_density, row_density = build_preview_density(positions, 2, 5)
            assert col_density == wave.preview_col_density
            assert row_density == wave.preview_row_density


def test_a4_average_symmetry_and_noise_rate():
    catalog = _catalog()
    rng = random.Random(1234)
    scores = []
    templates = Counter()
    mirror_presence = 0
    large_waves = 0
    large_structured = 0
    for index in range(1000):
        sector = index % 3 + 1
        wave = generate_a4_wave(
            rng,
            catalog,
            sector,
            index % 3 + 1,
            ("dagger_pressure", "guillotine_predator", "observer_control")[
                sector - 1
            ],
        )
        positions = [enemy.position for enemy in wave.enemies]
        scores.append(symmetry_score(positions, 5))
        templates[wave.position_template_id] += 1
        position_set = set(positions)
        if any(
            Position(position.row, mirror_col(position.col, 5)) in position_set
            and mirror_col(position.col, 5) != position.col
            for position in positions
        ):
            mirror_presence += 1
        if len(positions) >= 5:
            large_waves += 1
            row_counts = Counter(position.row for position in positions)
            col_counts = Counter(position.col for position in positions)
            if max(row_counts.values()) >= 4 or max(col_counts.values()) >= 2:
                large_structured += 1

    assert sum(scores) / len(scores) >= 0.75
    assert mirror_presence / len(scores) >= 0.80
    assert (
        templates[ObservedTemplateId.ASYMMETRIC_NOISE.value] / len(scores)
        <= 0.05
    )
    assert large_structured / large_waves >= 0.65


def test_guillotine_prefers_center_or_backline_and_center_template():
    catalog = _catalog()
    rng = random.Random(91)
    guillotine = catalog.get("e037_Guillotine_ex")
    filler = catalog.get("e015_Blue_virus")
    centered_or_back = 0
    center_templates = 0
    total = 300
    from checkmate_sim.a4_generation import (
        TEMPLATE_PATTERN,
        assign_enemy_positions,
        sample_spawn_template,
    )

    for _ in range(total):
        names = [guillotine.name] + [filler.name] * 4
        template = sample_spawn_template(
            rng, 2, len(names), "guillotine_pathogen", names
        )
        if template is ObservedTemplateId.GUILLOTINE_CENTER_PACKAGE:
            center_templates += 1
        positions = assign_enemy_positions(
            rng,
            names,
            TEMPLATE_PATTERN[template],
            2,
            5,
            template_id=template,
        )
        position = positions[0]
        centered_or_back += position.col == 2 or position.row == 1

    assert center_templates / total >= 0.45
    assert centered_or_back / total >= 0.90


def test_predator_pairs_are_mirrored():
    rng = random.Random(12)
    from checkmate_sim import SpawnPattern, assign_enemy_positions

    names = ["Predator.sc", "Blue.virus", "Predator.sc", "Daggers.ex", "Daggers.ex"]
    positions = assign_enemy_positions(
        rng,
        names,
        SpawnPattern.MIRRORED_TRIANGLE,
        2,
        5,
        template_id=ObservedTemplateId.PREDATOR_WINGS_CENTER_SUPPORT,
    )
    predator_positions = [
        position for name, position in zip(names, positions) if name == "Predator.sc"
    ]
    assert predator_positions[0].row == predator_positions[1].row
    assert predator_positions[0].col == mirror_col(predator_positions[1].col, 5)


def test_pathogen_full_width_band_bias_exists():
    rng = random.Random(55)
    from checkmate_sim.a4_generation import sample_spawn_template

    counts = Counter(
        sample_spawn_template(
            rng,
            3,
            6,
            "guillotine_pathogen",
            ["Pathogen.mw"] * 3 + ["Blue.virus"] * 3,
        )
        for _ in range(300)
    )
    assert counts[ObservedTemplateId.PATHOGEN_FULL_WIDTH_BAND] / 300 >= 0.45


def test_debug_export_contains_template_signature_and_density(tmp_path):
    output = export_generated_a4_waves_csv(
        tmp_path / "a4_debug.csv", _catalog(), seed=42, n=10
    )
    with output.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert all(row["position_template_id"] for row in rows)
    assert all(row["enemy_signature"] for row in rows)
    assert all(row["preview_col_density"] for row in rows)


def test_default_a4_level_matches_real_21_wave_structure_and_pools():
    from checkmate_sim.a4_generation import (
        A4_BOSS_FORMATIONS,
        A4_CACHE_IDS,
        A4_SECTOR_TIER_POOLS,
    )

    catalog = _catalog()
    level = generate_a4_level(catalog, A4GenerationConfig(seed=20261203))
    waves = level["waves"]
    # Real A4: S1 (6 normal + waystone + boss) + S2 (5 + waystone + boss) + S3 (4 + waystone + boss) = 21
    assert len(waves) == 21
    assert "CorruptedBit" in level["enemy_catalog"]
    assert len(level["sector_pools"]) == 3

    # Waystone waves at indices 6, 13, 19 (W7, W14, W20)
    for idx in (6, 13, 19):
        spawns = waves[idx]["spawns"]
        assert len(spawns) == 1
        assert spawns[0]["enemy_id"] == "CorruptedBit"
        assert (spawns[0]["row"], spawns[0]["col"]) == (1, 2)
        assert spawns[0]["countdown_override"] == 3

    # Boss waves at indices 7, 14, 20 (W8, W15, W21) with exact opening minions
    for sector_idx, w_idx in enumerate((7, 14, 20)):
        boss_id = level["routes"][sector_idx]["boss_id"]
        expected = {(eid, r, c) for eid, r, c in A4_BOSS_FORMATIONS[boss_id]}
        actual = {(s["enemy_id"], s["row"], s["col"]) for s in waves[w_idx]["spawns"]}
        assert actual == expected

    # All normal wave spawns across 30 seeds strictly come from that sector's Tier 1/2/3 pools (+ caches)
    allowed_by_sector = {
        sec: {
            eid
            for tier_entries in tiers.values()
            for eid, _ in tier_entries
        }
        | set(A4_CACHE_IDS)
        for sec, tiers in A4_SECTOR_TIER_POOLS.items()
    }
    sector_slices = ((1, range(0, 6)), (2, range(8, 13)), (3, range(15, 19)))
    for seed in range(30):
        lvl = generate_a4_level(catalog, A4GenerationConfig(seed=seed))
        for sec, w_range in sector_slices:
            sp_meta = lvl["sector_pools"][sec - 1]
            assert len(sp_meta["enemies0"]) == 4
            assert len(sp_meta["enemies1"]) == 3
            assert len(sp_meta["enemies2"]) == 2
            run_allowed = (
                set(sp_meta["enemies0"])
                | set(sp_meta["enemies1"])
                | set(sp_meta["enemies2"])
                | set(A4_CACHE_IDS)
            )
            assert run_allowed <= allowed_by_sector[sec]
            for wi in w_range:
                spawns = lvl["waves"][wi]["spawns"]
                assert 3 <= len(spawns) <= 7
                assert all(s["enemy_id"] in run_allowed for s in spawns)
                assert all(s["countdown_override"] is None for s in spawns)

    # Full simulator reset & legal step smoke test on default 21-wave A4 level
    env = CheckmateBattleEnv()
    obs = env.reset(level, seed=20261203)
    assert env.state is not None and len(env.state.waves) == 21
    assert obs["battle"]["wave_index"] == 0
    legal = env.get_legal_actions()
    assert legal
    _, res = env.step(legal[0])
    assert res.legal
