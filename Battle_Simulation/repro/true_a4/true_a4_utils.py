"""Self-contained true-A4 helpers: suite seeding and hidden-future search level."""
from __future__ import annotations

import copy
import random
from typing import Any

USED_FIXED = set(range(777001, 777006)) | set(range(777101, 777111)) | set(range(888001, 888016))
# Native A4 layout (25 waves):
#   W1 section0 BitCache (idx 0)
#   W2 Navigation stage-1 route selector (idx 1)
#   stage1: W3-W9 normal+waystone+Boss (idx 2-9, Boss idx 9)
#   W11 Navigation stage-2 route selector (idx 10)
#   stage2: W12-W18 (idx 11-17, Boss idx 17)
#   W19 Navigation stage-3 route selector (idx 18)
#   stage3: W20-W25 (idx 19-24, Boss idx 24)
STAGE_WAVES = [(1, 10), (10, 18), (18, 25)]
BOSS_WAVES = (9, 17, 24)
STAGE_NORMAL_START = (2, 11, 19)
SECTION0_WAVE = 0
PLACEHOLDER_SEED = 0
WIN_BONUS = 5.0


def stage_of_wave(w: int) -> int:
    """Return -1 for section0, 0/1/2 for the three stages (includes selectors)."""
    if w <= 0:
        return -1
    if w <= 9:
        return 0
    if w <= 17:
        return 1
    return 2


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
    total = int(e.get("total_waves", 25))
    last = total if win else max(0, int(e["wave"]) - 1)
    return float(last) + win_bonus * (1.0 if win else 0.0)


def build_search_level(
    level: dict[str, Any], placeholder: dict[str, Any], stage: int
) -> dict[str, Any]:
    """Current/past stages are real; future stages use a fixed neutral map.

    Native A4 phases:
      stage=-1: section0 BitCache only (stage-1 Navigation is still hidden)
      stage=0:  stage1 route selected; stage2/3 hidden
      stage=1:  stage1+2 selected; stage3 hidden
      stage=2:  all stages selected
    A future stage's whole range (including its Navigation selector) is
    replaced, and its Boss composition is removed so the C++ hidden-Boss
    chance fallback cannot leak the future Boss.
    """
    out = copy.deepcopy(level)
    for future in range(stage + 1, 3):
        a, b = STAGE_WAVES[future]
        out["waves"][a:b] = copy.deepcopy(placeholder["waves"][a:b])
        boss_idx = BOSS_WAVES[future]
        out["waves"][boss_idx]["spawns"] = []
        out["routes"][future] = copy.deepcopy(placeholder["routes"][future])
        out["sector_pools"][future] = copy.deepcopy(placeholder["sector_pools"][future])
    return out
