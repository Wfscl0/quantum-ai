"""Vendored true-A4 route-option feature extraction (matches the route pkls).

The vocabulary is derived from the repository's A4 tables so the feature
vectors match the route value models trained from the scratch pipeline.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from checkmate_sim.a4_generation import (
    A4_CACHE_IDS,
    A4_ROUTE_OPTIONS,
    A4_SECTOR_TIER_POOLS,
)

BOSS_IDS = sorted({o.boss_id for opts in A4_ROUTE_OPTIONS.values() for o in opts})
PROFILES = sorted({o.route_profile for opts in A4_ROUTE_OPTIONS.values() for o in opts})
POOL_VOCAB = sorted(
    {
        eid
        for sector in A4_SECTOR_TIER_POOLS.values()
        for tier in sector.values()
        for eid, _ in tier
    }
    | set(A4_CACHE_IDS)
)


def option_features(stage: int, route: dict[str, Any], pools: dict[str, Any]) -> np.ndarray:
    """One-hot stage / Boss / route profile / Tier 1-2-3 pools (78 dims)."""
    freq = np.zeros(3 + len(BOSS_IDS) + len(PROFILES) + 3 * len(POOL_VOCAB), dtype=np.float32)
    freq[stage - 1] = 1.0
    off = 3
    if route["boss_id"] in BOSS_IDS:
        freq[off + BOSS_IDS.index(route["boss_id"])] = 1.0
    off += len(BOSS_IDS)
    if route["route_profile"] in PROFILES:
        freq[off + PROFILES.index(route["route_profile"])] = 1.0
    off += len(PROFILES)
    for tier, key in enumerate(("enemies0", "enemies1", "enemies2")):
        for eid in set(pools[key]):
            if eid in POOL_VOCAB:
                freq[off + tier * len(POOL_VOCAB) + POOL_VOCAB.index(eid)] = 1.0
    return freq


def route_scores(pack: dict[str, Any], stage_options: list[dict[str, Any]], stage: int) -> list[float]:
    model = pack["model"]
    values = []
    for opt in stage_options:
        x = option_features(stage, opt["route"], opt["pools"]).reshape(1, -1)
        values.append(float(model.predict(x)[0]))
    return values


def route_choices_from_pack(
    pack: dict[str, Any],
    option_level: dict[str, Any],
    banned_enemies: set[str] | None = None,
) -> list[int]:
    banned = set(banned_enemies or ())
    choices = []
    for stage in range(3):
        opts = option_level["route_options"][stage]
        values = route_scores(pack, opts, stage + 1)
        allowed = [
            i for i, opt in enumerate(opts)
            if not any(
                eid in banned
                for key in ("enemies0", "enemies1", "enemies2")
                for eid in opt["pools"].get(key, ())
            )
        ]
        if not allowed:
            allowed = list(range(len(opts)))
        choices.append(int(max(allowed, key=lambda i: values[i])))
    return choices


def stage_features(
    option_level: dict[str, Any],
    route_choices: list[int],
    route_pack: dict[str, Any],
    stage: int,
) -> np.ndarray:
    """Three stage options + route-model predictions + chosen-option one-hot."""
    opts = option_level["route_options"][stage]
    feats: list[float] = []
    preds: list[float] = []
    for opt in opts:
        f = option_features(stage + 1, opt["route"], opt["pools"])
        feats.extend(f.tolist())
        preds.append(float(route_pack["model"].predict(f.reshape(1, -1))[0]))
    choice = int(route_choices[stage])
    onehot = [1.0 if i == choice else 0.0 for i in range(3)]
    return np.asarray(feats + preds + onehot, dtype=np.float32).reshape(1, -1)
