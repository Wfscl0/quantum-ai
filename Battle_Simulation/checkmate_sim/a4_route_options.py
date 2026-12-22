"""True-A4 route-choice level generation.

Real Ascension 4 offers three random route settings at each of the three Boss
stages.  Each setting has its own Tier 1/2/3 monster pools and Boss.  The player
chooses one setting at the start of that stage; future stages' settings are not
visible yet.

This module keeps the existing empirical A4 route/pool tables and exposes the
three options per stage plus a deterministic materializer for a chosen route
triple.  The normal single-route generate_a4_level remains unchanged.
"""
from __future__ import annotations

import random
from dataclasses import asdict
from typing import Any, Sequence

from .a4_generation import (
    A4_CACHE_POS,
    A4_NAVIGATION_BORN_COUNTDOWN,
    A4_NAVIGATION_CATALOG_ENTRY,
    A4_NAVIGATION_ENEMY_ID,
    A4_SECTION0_BITCACHE_CATALOG_ENTRY,
    A4_SECTION0_BITCACHE_COUNTDOWN,
    A4_SECTION0_BITCACHE_ENEMY_ID,
    A4GenerationConfig,
    A4SectorPools,
    CORRUPTED_BIT_CATALOG_ENTRY,
    SIM_ENEMY_FRONT_ROW,
    _build_boss_wave_spawns,
    _coerce_a4_config,
    _resolved_sector_wave_counts,
    _validate_a4_config,
    choose_a4_route,
    generate_a4_wave,
    get_center_cols,
    sample_a4_sector_pools,
)

ROUTE_OPTIONS_PER_STAGE = 3


def _config_payload(cfg: A4GenerationConfig) -> dict[str, Any]:
    return {
        "seed": cfg.seed,
        "player_hp": cfg.player_hp,
        "deck": cfg.deck,
        "board_rows": cfg.board_rows,
        "board_cols": cfg.board_cols,
        "waves_per_sector": cfg.waves_per_sector,
        "sector_wave_counts": list(cfg.sector_wave_counts),
        "alert_level": cfg.alert_level,
        "include_boss_waves": cfg.include_boss_waves,
        "include_waystone_waves": cfg.include_waystone_waves,
        "include_cache_spawns": cfg.include_cache_spawns,
    }


def generate_a4_route_options(
    catalog: Any,
    config: A4GenerationConfig | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Sample 3 independent route settings for each of the 3 stages.

    Only the Option's Tier 1/2/3 pools and Boss are sampled here.  Wave content
    for an option is generated only after that option is chosen.
    """
    cfg = _coerce_a4_config(config)
    _validate_a4_config(cfg)
    rng = random.Random(cfg.seed)
    wave_counts = _resolved_sector_wave_counts(cfg)
    options: list[list[dict[str, Any]]] = []
    for sector in (1, 2, 3):
        stage_options = []
        for option_index in range(ROUTE_OPTIONS_PER_STAGE):
            route = choose_a4_route(rng, sector)
            pools = sample_a4_sector_pools(rng, sector, catalog=catalog)
            stage_options.append(
                {
                    "sector": sector,
                    "option_index": option_index,
                    "num_waves": wave_counts[sector - 1],
                    "route": asdict(route),
                    "pools": {
                        "difficulty": pools.difficulty,
                        "enemies0": list(pools.enemies0),
                        "enemies1": list(pools.enemies1),
                        "enemies2": list(pools.enemies2),
                    },
                }
            )
        options.append(stage_options)
    return {
        "id": f"a4_seed_{cfg.seed}_options",
        "ascension": 4,
        "seed": cfg.seed,
        "player_hp": cfg.player_hp,
        "deck": cfg.deck,
        "board": {"rows": cfg.board_rows, "cols": cfg.board_cols},
        "route_options": options,
        "config": _config_payload(cfg),
    }


def materialize_a4_level(
    catalog: Any,
    option_level: dict[str, Any],
    choices: Sequence[int],
) -> dict[str, Any]:
    """Build the full 21-wave battle for one chosen option per stage.

    The three options remain visible at the current stage only; the caller is
    responsible for enforcing the real timing.  Wave RNGs are derived from the
    map seed, stage and chosen option index so that the selected route's stage
    content is reproducible without revealing unselected stages.
    """
    if len(choices) != 3:
        raise ValueError("choices must contain one option index for each stage")
    cfg = A4GenerationConfig(**option_level["config"])
    wave_counts = _resolved_sector_wave_counts(cfg)
    include_waystones = (
        cfg.include_waystone_waves
        if cfg.include_waystone_waves is not None
        else (cfg.waves_per_sector is None)
    )
    route_options = option_level["route_options"]
    waves: list[dict[str, Any]] = []
    routes: list[dict[str, Any]] = []
    sector_pools_meta: list[dict[str, Any]] = []
    center_col = get_center_cols(cfg.board_cols)[0]
    cache_row, cache_col = A4_CACHE_POS
    cache_row = max(0, min(cache_row, cfg.board_rows - 1))
    cache_col = max(0, min(cache_col, cfg.board_cols - 1))

    # section0: the initial BitCache (countdown 7).  Its disappearance reveals
    # the stage-1 Navigation route selector.
    waves.append(
        {
            "id": "a4_section0",
            "spawns": [
                {
                    "enemy_id": A4_SECTION0_BITCACHE_ENEMY_ID,
                    "row": cache_row,
                    "col": cache_col,
                    "countdown_override": A4_SECTION0_BITCACHE_COUNTDOWN,
                }
            ],
        }
    )

    for sector in (1, 2, 3):
        choice = int(choices[sector - 1])
        stage_options = route_options[sector - 1]
        if choice < 0 or choice >= len(stage_options):
            raise ValueError(f"stage {sector} choice {choice} out of range")
        option = stage_options[choice]
        route = option["route"]
        pools_meta = option["pools"]
        pools = A4SectorPools(
            sector=sector,
            difficulty=int(pools_meta["difficulty"]),
            enemies0=tuple(pools_meta["enemies0"]),
            enemies1=tuple(pools_meta["enemies1"]),
            enemies2=tuple(pools_meta["enemies2"]),
        )
        routes.append(dict(route))
        sector_pools_meta.append(
            {
                "sector": sector,
                "difficulty": pools.difficulty,
                "num_waves": wave_counts[sector - 1],
                "enemies0": list(pools.enemies0),
                "enemies1": list(pools.enemies1),
                "enemies2": list(pools.enemies2),
                "boss_id": route["boss_id"],
                "option_index": choice,
            }
        )
        # Route selector: Navigation spawns with countdown 6.  Picking the
        # route is one action (-> countdown 5, Alert 1); the card remains and
        # must be killed before this stage's first normal wave.
        waves.append(
            {
                "id": f"a4_s{sector}_navigation",
                "spawns": [
                    {
                        "enemy_id": A4_NAVIGATION_ENEMY_ID,
                        "row": cache_row,
                        "col": center_col,
                        "countdown_override": A4_NAVIGATION_BORN_COUNTDOWN,
                    }
                ],
                "route_selector": {"sector": sector},
            }
        )

        # The chosen stage content is generated with its own derived RNG; the
        # option-draw RNG is not advanced by a choice at the current stage.
        wave_rng = random.Random(f"{cfg.seed}:stage_{sector}:choice_{choice}")
        for wave_index in range(1, wave_counts[sector - 1] + 1):
            wave = generate_a4_wave(
                wave_rng,
                catalog,
                sector,
                wave_index,
                route["route_profile"],
                cfg.alert_level,
                rows=cfg.board_rows,
                cols=cfg.board_cols,
                sector_pools=pools,
                include_cache_spawns=cfg.include_cache_spawns,
            )
            waves.append(wave.to_wave_definition())

        if include_waystones:
            center_col = get_center_cols(cfg.board_cols)[0]
            front_row = min(SIM_ENEMY_FRONT_ROW, cfg.board_rows - 1)
            waves.append(
                {
                    "id": f"a4_s{sector}_waystone",
                    "spawns": [
                        {
                            "enemy_id": "CorruptedBit",
                            "row": front_row,
                            "col": center_col,
                            "countdown_override": 3,
                        }
                    ],
                    "waystone": {"sector": sector},
                }
            )

        if cfg.include_boss_waves:
            spawns = _build_boss_wave_spawns(
                catalog,
                route["boss_id"],
                rows=cfg.board_rows,
                cols=cfg.board_cols,
                alert_level=cfg.alert_level,
            )
            waves.append(
                {
                    "id": f"a4_s{sector}_boss",
                    "spawns": spawns,
                    "boss": {
                        "sector": sector,
                        "boss": route["boss"],
                        "boss_id": route["boss_id"],
                        "route_profile": route["route_profile"],
                    },
                }
            )

    runtime_catalog = dict(catalog.runtime_definitions())
    if include_waystones and "CorruptedBit" not in runtime_catalog:
        runtime_catalog["CorruptedBit"] = dict(CORRUPTED_BIT_CATALOG_ENTRY)
    if A4_NAVIGATION_ENEMY_ID not in runtime_catalog:
        runtime_catalog[A4_NAVIGATION_ENEMY_ID] = dict(A4_NAVIGATION_CATALOG_ENTRY)
    runtime_catalog[A4_SECTION0_BITCACHE_ENEMY_ID] = dict(
        A4_SECTION0_BITCACHE_CATALOG_ENTRY
    )
    return {
        "id": f"a4_seed_{cfg.seed}_routes_{'_'.join(str(int(c)) for c in choices)}",
        "ascension": 4,
        "player_hp": cfg.player_hp,
        "deck": cfg.deck,
        "board": {"rows": cfg.board_rows, "cols": cfg.board_cols},
        "routes": routes,
        "sector_pools": sector_pools_meta,
        "route_options": route_options,
        "selected_choices": [int(c) for c in choices],
        "waves": waves,
        "enemy_catalog": runtime_catalog,
    }
