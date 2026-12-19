"""Self-contained true-A4 helpers: suite seeding and hidden-future search level."""
from __future__ import annotations

import copy
import random
from typing import Any

USED_FIXED = set(range(777001, 777006)) | set(range(777101, 777111)) | set(range(888001, 888016))
STAGE_WAVES = [(0, 8), (8, 15), (15, 21)]
PLACEHOLDER_SEED = 0
WIN_BONUS = 5.0


def draw_seeds(num_maps: int, suite_seed: int) -> list[int]:
    """Same deterministic suite draw as run_random_maps.draw_seeds."""
    rng = random.Random(int(suite_seed))
    used = set(USED_FIXED)
    seeds: list[int] = []
    while len(seeds) < num_maps:
        s = rng.getrandbits(31)
        if s == 0 or s in used:
            continue
        used.add(s)
        seeds.append(s)
    return seeds


def value_of_episode(e: dict[str, Any], win_bonus: float = WIN_BONUS) -> float:
    win = e["result"] == "WIN"
    total = int(e.get("total_waves", 21))
    last = total if win else max(0, int(e["wave"]) - 1)
    return float(last) + win_bonus * (1.0 if win else 0.0)


def build_search_level(
    level: dict[str, Any], placeholder: dict[str, Any], stage: int
) -> dict[str, Any]:
    """Current/past stages are real; future stages use a fixed neutral map."""
    out = copy.deepcopy(level)
    for future in range(stage + 1, 3):
        a, b = STAGE_WAVES[future]
        out["waves"][a:b] = copy.deepcopy(placeholder["waves"][a:b])
        # Future route choices are not made yet.  Keep the Boss wave index/count
        # but remove the composition so the C++ hidden-Boss chance branch is used.
        boss_idx = (7, 14, 20)[future]
        out["waves"][boss_idx]["spawns"] = []
        out["routes"][future] = copy.deepcopy(placeholder["routes"][future])
        out["sector_pools"][future] = copy.deepcopy(placeholder["sector_pools"][future])
    return out
