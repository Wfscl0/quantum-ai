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


def option_features(
    stage: int,
    route: dict[str, Any],
    pools: dict[str, Any],
    *,
    pool_vocab: list[str] | None = None,
    boss_ids: list[str] | None = None,
    profiles: list[str] | None = None,
) -> np.ndarray:
    """One-hot stage / Boss / route profile / Tier 1-2-3 pools.

    The vocabulary must come from the trained pack.  A route model is tied to
    the A4 pool vocabulary it saw during training; using the live (possibly
    expanded) A4 tables would silently change the feature width.
    """
    pool_vocab = POOL_VOCAB if pool_vocab is None else list(pool_vocab)
    boss_ids = BOSS_IDS if boss_ids is None else list(boss_ids)
    profiles = PROFILES if profiles is None else list(profiles)
    freq = np.zeros(3 + len(boss_ids) + len(profiles) + 3 * len(pool_vocab), dtype=np.float32)
    freq[stage - 1] = 1.0
    off = 3
    if route["boss_id"] in boss_ids:
        freq[off + boss_ids.index(route["boss_id"])] = 1.0
    off += len(boss_ids)
    if route["route_profile"] in profiles:
        freq[off + profiles.index(route["route_profile"])] = 1.0
    off += len(profiles)
    for tier, key in enumerate(("enemies0", "enemies1", "enemies2")):
        for eid in set(pools[key]):
            if eid in pool_vocab:
                freq[off + tier * len(pool_vocab) + pool_vocab.index(eid)] = 1.0
    return freq


def route_scores(pack: dict[str, Any], stage_options: list[dict[str, Any]], stage: int) -> list[float]:
    model = pack["model"]
    values = []
    for opt in stage_options:
        x = option_features(
            stage, opt["route"], opt["pools"],
            pool_vocab=pack.get("pool_vocab"), boss_ids=pack.get("boss_ids"),
            profiles=pack.get("profiles"),
        ).reshape(1, -1)
        if hasattr(model, "predict_proba"):
            values.append(float(model.predict_proba(x)[:, 1][0]))
        else:
            values.append(float(model.predict(x)[0]))
    return values


def route_choices_from_pack(
    pack: dict[str, Any],
    option_level: dict[str, Any],
    banned_enemies: set[str] | None = None,
    prefer_stage1_boss: str | None = None,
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
        if stage == 0 and prefer_stage1_boss:
            preferred = [i for i in allowed if opts[i]["route"].get("boss_id") == prefer_stage1_boss]
            if preferred:
                allowed = preferred
        choices.append(int(max(allowed, key=lambda i: values[i])))
    return choices


def route_choices_rule(
    option_level: dict[str, Any],
    banned_enemies: set[str] | None = None,
    prefer_stage1_boss: str | None = None,
) -> list[int]:
    """Zero-dependency deterministic route baseline (first allowed option)."""
    banned = set(banned_enemies or ())
    choices: list[int] = []
    for stage in range(3):
        opts = option_level["route_options"][stage]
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
        if stage == 0 and prefer_stage1_boss:
            preferred = [i for i in allowed if opts[i]["route"].get("boss_id") == prefer_stage1_boss]
            if preferred:
                allowed = preferred
        choices.append(int(allowed[0]))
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
        f = option_features(
            stage + 1, opt["route"], opt["pools"],
            pool_vocab=route_pack.get("pool_vocab"), boss_ids=route_pack.get("boss_ids"),
            profiles=route_pack.get("profiles"),
        )
        feats.extend(f.tolist())
        preds.append(float(route_pack["model"].predict(f.reshape(1, -1))[0]))
    choice = int(route_choices[stage])
    onehot = [1.0 if i == choice else 0.0 for i in range(3)]
    return np.asarray(feats + preds + onehot, dtype=np.float32).reshape(1, -1)
