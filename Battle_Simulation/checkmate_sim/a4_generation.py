from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Sequence

from .enemy_data import EnemyCatalog, EnemyDataRecord


ENEMY_ROWS = 2
ENEMY_COLS = 5

# Simulator row convention (matches scenario_yaml.load_training_scenario and resolver.py):
#   row 0 = enemy_back (game EBOARD_ROWS.BACK = 1)
#   row 1 = enemy_front (game EBOARD_ROWS.FRONT = 0)
SIM_ENEMY_BACK_ROW = 0
SIM_ENEMY_FRONT_ROW = 1


class SpawnPattern(str, Enum):
    CENTER_ANCHOR_WINGS = "center_anchor_wings"
    SIDE_STACKS = "side_stacks"
    ROW_BAND = "row_band"
    MIRRORED_TRIANGLE = "mirrored_triangle"
    FULL_WIDTH_BAND = "full_width_band"
    BIG_COLUMN_WITH_MIRROR = "big_column_with_mirror"
    MIRRORED_RECTANGLE = "mirrored_rectangle"
    ASYMMETRIC_NOISE = "asymmetric_noise"


class ObservedTemplateId(str, Enum):
    TOP_BAND_WITH_SIDE_ANCHORS = "top_band_with_side_anchors"
    SIDE_STACKS_2X3 = "side_stacks_2x3"
    PREDATOR_WINGS_CENTER_SUPPORT = "predator_wings_center_support"
    VIRUS_DAGGER_SPLIT = "virus_dagger_split"
    BACKLINE_SUPPORT_PAIR_WITH_CENTER_COLUMN = (
        "backline_support_pair_with_center_column"
    )
    COMPACT_ROW_TRIO = "compact_row_trio"
    GUILLOTINE_CENTER_PACKAGE = "guillotine_center_package"
    PATHOGEN_FULL_WIDTH_BAND = "pathogen_full_width_band"
    ASYMMETRIC_STACK_WITH_ANCHOR = "asymmetric_stack_with_anchor"
    ASYMMETRIC_NOISE = "asymmetric_noise"


@dataclass(frozen=True, order=True)
class Position:
    row: int
    col: int


@dataclass(frozen=True)
class A4RouteOption:
    sector: int
    boss_id: str
    boss: str
    route_profile: str
    weight: float


@dataclass(frozen=True)
class A4WaveBudget:
    min_enemies: int
    max_enemies: int
    max_total_tier: int


@dataclass(frozen=True)
class A4SectorPools:
    """Sampled Tier 1/2/3 (enemies0/enemies1/enemies2) pools for one A4 sector."""

    sector: int
    difficulty: int
    enemies0: tuple[str, ...]
    enemies1: tuple[str, ...]
    enemies2: tuple[str, ...]

    def tier_pool(self, tier: int) -> tuple[str, ...]:
        if tier == 1:
            return self.enemies0
        if tier == 2:
            return self.enemies1
        if tier == 3:
            return self.enemies2
        raise ValueError(f"tier must be 1..3, got {tier}")


@dataclass(frozen=True)
class A4SlotGroup:
    """One or more board positions sharing a single enemy drawn from `tier` (1..3)."""

    positions: tuple[tuple[int, int], ...]
    tier: int


@dataclass(frozen=True)
class A4WaveBlueprint:
    """Observed real-game A4 normal wave blueprint in simulator coordinates."""

    blueprint_id: str
    cycle: int
    weight: float
    template_id: ObservedTemplateId
    groups: tuple[A4SlotGroup, ...]


@dataclass(frozen=True)
class A4GenerationConfig:
    waves_per_sector: int | None = None
    sector_wave_counts: tuple[int, int, int] = (6, 5, 4)
    board_rows: int = ENEMY_ROWS
    board_cols: int = ENEMY_COLS
    player_hp: int = 16
    deck: str = "CHECKMATE_DEFAULT"
    seed: int = 0
    alert_level: int = 0
    include_boss_waves: bool = True
    include_waystone_waves: bool | None = None
    include_cache_spawns: bool = True


@dataclass(frozen=True)
class GeneratedEnemy:
    enemy_id: str
    name: str
    position: Position
    spawn_countdown: int | None
    attack_hits: int
    enemy_signature: str
    tier: int = 1
    countdown_override: int | None = None

    def to_spawn(self) -> dict[str, Any]:
        return {
            "enemy_id": self.enemy_id,
            "row": self.position.row,
            "col": self.position.col,
            "countdown_override": self.countdown_override,
        }


@dataclass(frozen=True)
class GeneratedWave:
    ascension: int
    sector: int
    wave_index: int
    route_profile: str
    preview_shape: SpawnPattern
    position_template_id: str
    preview_col_density: tuple[int, ...]
    preview_row_density: tuple[int, ...]
    enemies: tuple[GeneratedEnemy, ...]
    blueprint_id: str = ""

    def to_wave_definition(self, wave_id: str | None = None) -> dict[str, Any]:
        return {
            "id": wave_id or f"a4_s{self.sector}_wave_{self.wave_index}",
            "spawns": [enemy.to_spawn() for enemy in self.enemies],
            "preview": {
                "ascension": self.ascension,
                "sector": self.sector,
                "wave_index": self.wave_index,
                "route_profile": self.route_profile,
                "shape": self.preview_shape.value,
                "template_id": self.position_template_id,
                "blueprint_id": self.blueprint_id,
                "col_density": list(self.preview_col_density),
                "row_density": list(self.preview_row_density),
            },
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["preview_shape"] = self.preview_shape.value
        return data


# Calibrated from 39 valid Ascension 4 UE4 QPWaveFarm dumps (run1..run59) + 4 human A4 runs.
A4_SECTOR_DIFFICULTY: dict[int, int] = {1: 4, 2: 5, 3: 6}
A4_SECTOR_DEFAULT_WAVES: dict[int, int] = {1: 6, 2: 5, 3: 4}
A4_POOL_SIZES: tuple[int, int, int] = (4, 3, 2)  # (enemies0, enemies1, enemies2)

# Empirical weighted Tier 1 (enemies0), Tier 2 (enemies1), Tier 3 (enemies2) monster pools
# observed directly in Ascension 4 ASpawnController.settings (36 pool-readable dumps).
# Membership is now checked against the game's full AInfiniteSpawnChoices group pools:
# A4 uses groups 4/5/6.  Group 4's enemyWormBlue / enemyMiasma were omitted from the
# empirical dump union even though they are part of the native group 4 candidate pool.
A4_SECTOR_TIER_POOLS: dict[int, dict[int, tuple[tuple[str, float], ...]]] = {
    1: {
        1: (
            ("e026_Disruptor_sc", 15.0),
            ("e019_Artillery_sc", 11.0),
            ("e028_Black_virus", 10.0),
            ("e025_Guardian_sc", 9.0),
            ("e023_Chandelier_mw", 9.0),
            ("e021_Red_ghst", 9.0),
            ("e018_RailGun_sc", 7.0),
            ("e013_Red_wrm", 5.0),
            ("e015_Blue_virus", 1.0),
            ("e014_Blue_wrm", 1.0),
        ),
        2: (
            ("e026_Disruptor_sc", 13.0),
            ("e028_Black_virus", 13.0),
            ("e029_White_tlsm", 12.0),
            ("e036_Predator_sc", 9.0),
            ("e030_Pathogen_mw", 6.0),
            ("e020_Interceptor_sc", 4.0),
        ),
        3: (
            ("e033_Daggers_ex", 19.0),
            ("e035_Trance_ex", 19.0),
            ("e032_Miasma_ex", 1.0),
        ),
    },
    2: {
        1: (
            ("e015_Blue_virus", 9.0),
            ("e030_Pathogen_mw", 9.0),
            ("e026_Disruptor_sc", 8.0),
            ("e028_Black_virus", 5.0),
            ("e036_Predator_sc", 5.0),
        ),
        2: (
            ("e026_Disruptor_sc", 9.0),
            ("e028_Black_virus", 7.0),
            ("e029_White_tlsm", 5.0),
            ("e036_Predator_sc", 4.0),
            ("e020_Interceptor_sc", 1.0),
            ("e030_Pathogen_mw", 1.0),
        ),
        3: (
            ("e037_Guillotine_ex", 9.0),
            ("e035_Trance_ex", 9.0),
        ),
    },
    3: {
        1: (
            ("e020_Interceptor_sc", 8.0),
            ("e030_Pathogen_mw", 8.0),
            ("e036_Predator_sc", 7.0),
            ("e031_Zombie_mw", 5.0),
            ("e026_Disruptor_sc", 4.0),
        ),
        2: (
            ("e028_Black_virus", 8.0),
            ("e031_Zombie_mw", 7.0),
            ("e036_Predator_sc", 5.0),
            ("e030_Pathogen_mw", 3.0),
            ("e034_Venom_mw", 1.0),
        ),
        3: (
            ("e038_Observer_sc", 8.0),
            ("e035_Trance_ex", 8.0),
        ),
    },
}

A4_CACHE_IDS: tuple[str, ...] = ("e039_CryptCache", "e040_BitCache")
A4_CACHE_POS: tuple[int, int] = (SIM_ENEMY_BACK_ROW, 2)
A4_CACHE_RATE_BY_CYCLE: dict[int, float] = {
    0: 13.0 / 78.0,
    1: 13.0 / 69.0,
    2: 13.0 / 59.0,
}

# Native A4 pre-stage / route-selector flow (observed in the A4 video):
#   section0: a single BitCache with countdown 7 -> disappears
#   each stage: a Navigation route-selector card spawns with countdown 6.
#   The player picks one of the stage's three route options; that choice is
#   one action, so the Navigation drops to 5 and the route selector clears then
#   ticks Alert to 1.  The Navigation stays on the board and must be killed
#   before the stage's first wave starts.  The same route selector appears
#   after the stage Boss is killed (for the next stage).
A4_SECTION0_BITCACHE_COUNTDOWN = 7
# Native A4 section0 BitCache is the 3-HP cache shown in the game screenshots
# (0 ATK / 3 HP / countdown 7); normal A4 BitCache/CryptCache drops remain the
# catalog base 1 HP.  A distinct id keeps the section0 special cache separate.
A4_SECTION0_BITCACHE_ENEMY_ID = "e040_BitCache_section0"
A4_NAVIGATION_ENEMY_ID = "Navigation"
A4_NAVIGATION_BORN_COUNTDOWN = 6
A4_ROUTE_SELECTOR_ACTION = "route_select"
A4_NAVIGATION_CATALOG_ENTRY: dict[str, Any] = {
    "id": A4_NAVIGATION_ENEMY_ID,
    "name": A4_NAVIGATION_ENEMY_ID,
    "level": 1,
    "atk": 0,
    "hp": 1,
    "default_countdown": A4_NAVIGATION_BORN_COUNTDOWN,
    "countdown_after_action": A4_NAVIGATION_BORN_COUNTDOWN,
    "attack_hits": 1,
    "tags": ["ENEMY", "SPECIAL_OBJECT", "ROUTE_SELECTOR"],
    "metadata": {"role": "route_selector"},
}

A4_SECTION0_BITCACHE_CATALOG_ENTRY: dict[str, Any] = {
    "id": A4_SECTION0_BITCACHE_ENEMY_ID,
    "name": "BitCache",
    "display_name": "BitCache",
    "level": 1,
    "atk": 0,
    "hp": 3,
    "default_countdown": A4_SECTION0_BITCACHE_COUNTDOWN,
    # BitCache is an effect card, not an attacker: at countdown 0 it voids
    # itself (as the normal A4 BitCache does).  Without the manual effect type
    # the generic enemy turn would treat it as a 0-ATK attacker and reset its
    # countdown to 7 instead of clearing the wave.
    "countdown_after_action": A4_SECTION0_BITCACHE_COUNTDOWN,
    "attack_hits": 0,
    "tags": ["ENEMY", "CACHE"],
    "metadata": {
        "role": "cache",
        "effect_types": ["initial", "manual"],
        "trigger_conditions": ["on_play", "manual_action"],
        "attack_hits": 0,
    },
}

CORRUPTED_BIT_CATALOG_ENTRY: dict[str, Any] = {
    "id": "CorruptedBit",
    "name": "CorruptedBit",
    "level": 1,
    "atk": 0,
    "hp": 1,
    "default_countdown": 3,
    "countdown_after_action": 3,
    "attack_hits": 1,
    "tags": ["ENEMY", "SPECIAL_OBJECT"],
    "metadata": {"role": "special_object"},
}


A4_ROUTE_OPTIONS: dict[int, tuple[A4RouteOption, ...]] = {
    1: (
        A4RouteOption(
            1, "e076_Persephone_dark", "Persephone.dark", "dagger_pressure", 0.5
        ),
        A4RouteOption(
            1, "e078_Lorado_dark", "Lorado.dark", "pathogen_wall", 0.5
        ),
    ),
    2: (
        A4RouteOption(
            2, "e082_Griffin_dark", "Griffin.dark", "guillotine_predator", 0.5
        ),
        A4RouteOption(
            2, "e085_Amaterasu_dark", "Amaterasu.dark", "guillotine_pathogen", 0.5
        ),
    ),
    3: (
        A4RouteOption(
            3, "e087_Tsukuyomi_dark", "Tsukuyomi.dark", "observer_control", 0.5
        ),
        A4RouteOption(
            3, "e089_Decima_dark", "Decima.dark", "guillotine_swarm", 0.5
        ),
    ),
}

# Exact observed Dark Boss opening formations in simulator coordinates (row 0=back, row 1=front).
A4_BOSS_FORMATIONS: dict[str, tuple[tuple[str, int, int], ...]] = {
    "e076_Persephone_dark": (
        ("e077_Thorn", SIM_ENEMY_FRONT_ROW, 1),
        ("e076_Persephone_dark", SIM_ENEMY_FRONT_ROW, 2),
        ("e077_Thorn", SIM_ENEMY_FRONT_ROW, 3),
    ),
    "e078_Lorado_dark": (
        ("e079_Soldier_", SIM_ENEMY_FRONT_ROW, 1),
        ("e078_Lorado_dark", SIM_ENEMY_FRONT_ROW, 2),
        ("e079_Soldier_", SIM_ENEMY_FRONT_ROW, 3),
    ),
    "e082_Griffin_dark": (
        ("e083_Treasure_dark", SIM_ENEMY_BACK_ROW, 2),
        ("e082_Griffin_dark", SIM_ENEMY_FRONT_ROW, 2),
        ("e084_Curse", SIM_ENEMY_FRONT_ROW, 3),
    ),
    "e085_Amaterasu_dark": (
        ("e086_SpiritEmber", SIM_ENEMY_FRONT_ROW, 1),
        ("e085_Amaterasu_dark", SIM_ENEMY_FRONT_ROW, 2),
        ("e086_SpiritEmber", SIM_ENEMY_FRONT_ROW, 3),
    ),
    "e087_Tsukuyomi_dark": (
        ("e088_Moonlight", SIM_ENEMY_FRONT_ROW, 1),
        ("e087_Tsukuyomi_dark", SIM_ENEMY_FRONT_ROW, 2),
        ("e088_Moonlight", SIM_ENEMY_FRONT_ROW, 3),
    ),
    "e089_Decima_dark": (
        ("e089_Decima_dark", SIM_ENEMY_BACK_ROW, 2),
        ("e093_DarkPower", SIM_ENEMY_FRONT_ROW, 1),
        ("e093_DarkPower", SIM_ENEMY_FRONT_ROW, 2),
        ("e093_DarkPower", SIM_ENEMY_FRONT_ROW, 3),
    ),
}


# Cycle-indexed normal-wave budgets matching the real 3-wave cadence:
#   W1 / W4 (cycle 0): 3-4 enemies (+ optional Cache)
#   W2 / W5 (cycle 1): 5 enemies (+ optional Cache)
#   W3 / W6 (cycle 2): 6-7 enemies (+ optional Cache)
A4_WAVE_BUDGETS: dict[int, tuple[A4WaveBudget, ...]] = {
    1: (
        A4WaveBudget(3, 4, 6),
        A4WaveBudget(5, 5, 9),
        A4WaveBudget(6, 7, 12),
        A4WaveBudget(3, 4, 6),
        A4WaveBudget(5, 5, 9),
        A4WaveBudget(6, 7, 12),
    ),
    2: (
        A4WaveBudget(3, 4, 7),
        A4WaveBudget(5, 5, 10),
        A4WaveBudget(6, 7, 13),
        A4WaveBudget(3, 4, 7),
        A4WaveBudget(5, 5, 10),
    ),
    3: (
        A4WaveBudget(3, 4, 7),
        A4WaveBudget(5, 5, 10),
        A4WaveBudget(6, 7, 14),
        A4WaveBudget(3, 4, 7),
    ),
}


# Exact observed real-game wave blueprints (in simulator coords: row 0=back, row 1=front).
# Each slot group samples one monster from the sector's Tier 1/2/3 pool (enemies0/1/2).
A4_WAVE_BLUEPRINTS_BY_CYCLE: dict[int, tuple[A4WaveBlueprint, ...]] = {
    0: (
        A4WaveBlueprint(
            "c0_v_trio",
            0,
            14.0,
            ObservedTemplateId.PREDATOR_WINGS_CENTER_SUPPORT,
            (
                A4SlotGroup(((1, 1), (1, 3)), 1),
                A4SlotGroup(((0, 2),), 2),
            ),
        ),
        A4WaveBlueprint(
            "c0_t_quad_elite",
            0,
            12.0,
            ObservedTemplateId.GUILLOTINE_CENTER_PACKAGE,
            (
                A4SlotGroup(((0, 1), (0, 3)), 1),
                A4SlotGroup(((1, 2),), 2),
                A4SlotGroup(((0, 2),), 3),
            ),
        ),
        A4WaveBlueprint(
            "c0_front_row_trio",
            0,
            11.0,
            ObservedTemplateId.COMPACT_ROW_TRIO,
            (
                A4SlotGroup(((1, 1), (1, 3)), 1),
                A4SlotGroup(((1, 2),), 2),
            ),
        ),
        A4WaveBlueprint(
            "c0_corner_pillars_quad",
            0,
            9.0,
            ObservedTemplateId.VIRUS_DAGGER_SPLIT,
            (
                A4SlotGroup(((1, 0), (1, 4)), 1),
                A4SlotGroup(((0, 0), (0, 4)), 1),
            ),
        ),
        A4WaveBlueprint(
            "c0_right_flank_trio",
            0,
            14.0,
            ObservedTemplateId.ASYMMETRIC_STACK_WITH_ANCHOR,
            (
                A4SlotGroup(((1, 3),), 1),
                A4SlotGroup(((1, 4),), 1),
                A4SlotGroup(((0, 1),), 2),
            ),
        ),
        A4WaveBlueprint(
            "c0_left_flank_trio",
            0,
            12.0,
            ObservedTemplateId.ASYMMETRIC_STACK_WITH_ANCHOR,
            (
                A4SlotGroup(((1, 0),), 1),
                A4SlotGroup(((0, 3),), 1),
                A4SlotGroup(((1, 1),), 2),
            ),
        ),
    ),
    1: (
        A4WaveBlueprint(
            "c1_center_block_a",
            1,
            11.0,
            ObservedTemplateId.TOP_BAND_WITH_SIDE_ANCHORS,
            (
                A4SlotGroup(((1, 1),), 1),
                A4SlotGroup(((1, 2),), 1),
                A4SlotGroup(((0, 1), (0, 2)), 2),
                A4SlotGroup(((0, 3),), 3),
            ),
        ),
        A4WaveBlueprint(
            "c1_center_block_b",
            1,
            9.0,
            ObservedTemplateId.GUILLOTINE_CENTER_PACKAGE,
            (
                A4SlotGroup(((0, 1), (0, 3)), 1),
                A4SlotGroup(((1, 1),), 1),
                A4SlotGroup(((1, 2),), 2),
                A4SlotGroup(((0, 2),), 3),
            ),
        ),
        A4WaveBlueprint(
            "c1_left_heavy_5",
            1,
            16.0,
            ObservedTemplateId.SIDE_STACKS_2X3,
            (
                A4SlotGroup(((0, 0), (0, 4)), 1),
                A4SlotGroup(((0, 2), (1, 2)), 2),
                A4SlotGroup(((1, 0),), 3),
            ),
        ),
        A4WaveBlueprint(
            "c1_wings_back_trio_5",
            1,
            14.0,
            ObservedTemplateId.BACKLINE_SUPPORT_PAIR_WITH_CENTER_COLUMN,
            (
                A4SlotGroup(((1, 0), (1, 4)), 1),
                A4SlotGroup(((0, 1), (0, 3)), 1),
                A4SlotGroup(((0, 2),), 2),
            ),
        ),
        A4WaveBlueprint(
            "c1_back_line_front_pair_5",
            1,
            6.0,
            ObservedTemplateId.TOP_BAND_WITH_SIDE_ANCHORS,
            (
                A4SlotGroup(((0, 0), (0, 2), (0, 4)), 1),
                A4SlotGroup(((1, 1),), 2),
                A4SlotGroup(((1, 3),), 3),
            ),
        ),
        A4WaveBlueprint(
            "c1_right_wall_5",
            1,
            4.0,
            ObservedTemplateId.ASYMMETRIC_STACK_WITH_ANCHOR,
            (
                A4SlotGroup(((0, 1), (0, 3)), 1),
                A4SlotGroup(((0, 4), (1, 4)), 2),
                A4SlotGroup(((0, 2),), 3),
            ),
        ),
        A4WaveBlueprint(
            "c1_front_line_back_pair_5",
            1,
            4.0,
            ObservedTemplateId.PREDATOR_WINGS_CENTER_SUPPORT,
            (
                A4SlotGroup(((1, 0),), 1),
                A4SlotGroup(((1, 4),), 1),
                A4SlotGroup(((0, 1), (0, 3)), 2),
                A4SlotGroup(((1, 2),), 3),
            ),
        ),
    ),
    2: (
        A4WaveBlueprint(
            "c2_full_back_wing_7_inner_t3",
            2,
            9.0,
            ObservedTemplateId.PATHOGEN_FULL_WIDTH_BAND,
            (
                A4SlotGroup(((0, 0), (0, 2), (0, 4), (1, 0), (1, 4)), 1),
                A4SlotGroup(((0, 1), (0, 3)), 3),
            ),
        ),
        A4WaveBlueprint(
            "c2_full_back_wing_7_outer_t3",
            2,
            5.0,
            ObservedTemplateId.PATHOGEN_FULL_WIDTH_BAND,
            (
                A4SlotGroup(((0, 0), (0, 1), (0, 2), (0, 3), (0, 4)), 1),
                A4SlotGroup(((1, 0), (1, 4)), 3),
            ),
        ),
        A4WaveBlueprint(
            "c2_center_box_6_core_t3",
            2,
            7.0,
            ObservedTemplateId.GUILLOTINE_CENTER_PACKAGE,
            (
                A4SlotGroup(((0, 1), (0, 3)), 1),
                A4SlotGroup(((1, 1), (1, 3)), 2),
                A4SlotGroup(((0, 2), (1, 2)), 3),
            ),
        ),
        A4WaveBlueprint(
            "c2_center_box_6_wings_t3",
            2,
            5.0,
            ObservedTemplateId.VIRUS_DAGGER_SPLIT,
            (
                A4SlotGroup(((0, 1), (0, 3)), 1),
                A4SlotGroup(((0, 2), (1, 2)), 2),
                A4SlotGroup(((1, 1), (1, 3)), 3),
            ),
        ),
        A4WaveBlueprint(
            "c2_wide_diamond_6",
            2,
            11.0,
            ObservedTemplateId.BACKLINE_SUPPORT_PAIR_WITH_CENTER_COLUMN,
            (
                A4SlotGroup(((1, 0), (1, 4)), 1),
                A4SlotGroup(((0, 1), (0, 3)), 1),
                A4SlotGroup(((0, 2),), 2),
                A4SlotGroup(((1, 2),), 3),
            ),
        ),
        A4WaveBlueprint(
            "c2_three_columns_6",
            2,
            10.0,
            ObservedTemplateId.SIDE_STACKS_2X3,
            (
                A4SlotGroup(((1, 0), (1, 4)), 1),
                A4SlotGroup(((0, 2), (0, 4)), 2),
                A4SlotGroup(((0, 0), (1, 2)), 3),
            ),
        ),
        A4WaveBlueprint(
            "c2_outer_shoulders_6",
            2,
            8.0,
            ObservedTemplateId.SIDE_STACKS_2X3,
            (
                A4SlotGroup(((1, 1), (1, 3)), 1),
                A4SlotGroup(((0, 0), (0, 4)), 2),
                A4SlotGroup(((0, 1), (0, 3)), 3),
            ),
        ),
    ),
}


A4_OBSERVED_TEMPLATE_BASE_WEIGHTS: dict[
    int, dict[ObservedTemplateId, float]
] = {
    1: {
        ObservedTemplateId.TOP_BAND_WITH_SIDE_ANCHORS: 0.16,
        ObservedTemplateId.SIDE_STACKS_2X3: 0.18,
        ObservedTemplateId.PREDATOR_WINGS_CENTER_SUPPORT: 0.12,
        ObservedTemplateId.VIRUS_DAGGER_SPLIT: 0.16,
        ObservedTemplateId.BACKLINE_SUPPORT_PAIR_WITH_CENTER_COLUMN: 0.10,
        ObservedTemplateId.COMPACT_ROW_TRIO: 0.08,
        ObservedTemplateId.GUILLOTINE_CENTER_PACKAGE: 0.00,
        ObservedTemplateId.PATHOGEN_FULL_WIDTH_BAND: 0.08,
        ObservedTemplateId.ASYMMETRIC_STACK_WITH_ANCHOR: 0.07,
        ObservedTemplateId.ASYMMETRIC_NOISE: 0.05,
    },
    2: {
        ObservedTemplateId.TOP_BAND_WITH_SIDE_ANCHORS: 0.14,
        ObservedTemplateId.SIDE_STACKS_2X3: 0.15,
        ObservedTemplateId.PREDATOR_WINGS_CENTER_SUPPORT: 0.10,
        ObservedTemplateId.VIRUS_DAGGER_SPLIT: 0.08,
        ObservedTemplateId.BACKLINE_SUPPORT_PAIR_WITH_CENTER_COLUMN: 0.10,
        ObservedTemplateId.COMPACT_ROW_TRIO: 0.06,
        ObservedTemplateId.GUILLOTINE_CENTER_PACKAGE: 0.18,
        ObservedTemplateId.PATHOGEN_FULL_WIDTH_BAND: 0.12,
        ObservedTemplateId.ASYMMETRIC_STACK_WITH_ANCHOR: 0.04,
        ObservedTemplateId.ASYMMETRIC_NOISE: 0.03,
    },
    3: {
        ObservedTemplateId.TOP_BAND_WITH_SIDE_ANCHORS: 0.12,
        ObservedTemplateId.SIDE_STACKS_2X3: 0.14,
        ObservedTemplateId.PREDATOR_WINGS_CENTER_SUPPORT: 0.10,
        ObservedTemplateId.VIRUS_DAGGER_SPLIT: 0.04,
        ObservedTemplateId.BACKLINE_SUPPORT_PAIR_WITH_CENTER_COLUMN: 0.10,
        ObservedTemplateId.COMPACT_ROW_TRIO: 0.05,
        ObservedTemplateId.GUILLOTINE_CENTER_PACKAGE: 0.22,
        ObservedTemplateId.PATHOGEN_FULL_WIDTH_BAND: 0.16,
        ObservedTemplateId.ASYMMETRIC_STACK_WITH_ANCHOR: 0.04,
        ObservedTemplateId.ASYMMETRIC_NOISE: 0.03,
    },
}


TEMPLATE_PATTERN: dict[ObservedTemplateId, SpawnPattern] = {
    ObservedTemplateId.TOP_BAND_WITH_SIDE_ANCHORS: SpawnPattern.ROW_BAND,
    ObservedTemplateId.SIDE_STACKS_2X3: SpawnPattern.SIDE_STACKS,
    ObservedTemplateId.PREDATOR_WINGS_CENTER_SUPPORT: SpawnPattern.MIRRORED_TRIANGLE,
    ObservedTemplateId.VIRUS_DAGGER_SPLIT: SpawnPattern.MIRRORED_RECTANGLE,
    ObservedTemplateId.BACKLINE_SUPPORT_PAIR_WITH_CENTER_COLUMN: (
        SpawnPattern.CENTER_ANCHOR_WINGS
    ),
    ObservedTemplateId.COMPACT_ROW_TRIO: SpawnPattern.ROW_BAND,
    ObservedTemplateId.GUILLOTINE_CENTER_PACKAGE: SpawnPattern.CENTER_ANCHOR_WINGS,
    ObservedTemplateId.PATHOGEN_FULL_WIDTH_BAND: SpawnPattern.FULL_WIDTH_BAND,
    ObservedTemplateId.ASYMMETRIC_STACK_WITH_ANCHOR: (
        SpawnPattern.BIG_COLUMN_WITH_MIRROR
    ),
    ObservedTemplateId.ASYMMETRIC_NOISE: SpawnPattern.ASYMMETRIC_NOISE,
}


CENTER_PRIORITY_ENEMIES = {"Guillotine.ex", "Observer.sc", "Trance.ex"}
BACKLINE_ENEMIES = {
    "Guillotine.ex",
    "Observer.sc",
    "Pathogen.mw",
    "Disruptor.sc",
    "White.tlsm",
    "Artillery.sc",
    "RailGun.sc",
    "Chandelier.mw",
    "Trance.ex",
}
FRONTLINE_ENEMIES = {
    "Predator.sc",
    "Interceptor.sc",
    "Zombie.mw",
    "Venom.mw",
    "Black.virus",
    "Blue.virus",
    "Daggers.ex",
    "Red.ghst",
    "Red.wrm",
    "Guardian.sc",
}


ENEMY_SIGNATURES = {
    "Black.virus": "virus_gray_0_1",
    "Venom.mw": "virus_gray_0_1",
    "Trance.ex": "purple_core_0_1",
    "Pathogen.mw": "pathogen_3_5",
    "Predator.sc": "predator_1_5",
    "Daggers.ex": "daggers_1_4",
    "Blue.virus": "blue_virus_1_2",
    "Disruptor.sc": "green_support_2_5",
    "White.tlsm": "white_talisman_0_2",
    "Red.ghst": "red_ghost_2_2",
    "Guillotine.ex": "guillotine_5_8",
    "Observer.sc": "observer_2_6",
    "CryptCache": "cache_0_1",
    "BitCache": "cache_0_1",
}


ROUTE_NAME_WEIGHTS: dict[str, dict[str, float]] = {
    "dagger_pressure": {
        "Daggers.ex": 2.0,
        "Disruptor.sc": 1.3,
        "Artillery.sc": 1.2,
        "Predator.sc": 1.2,
    },
    "pathogen_wall": {
        "Pathogen.mw": 1.8,
        "White.tlsm": 1.3,
        "Guardian.sc": 1.2,
        "Black.virus": 1.2,
    },
    "guillotine_predator": {
        "Guillotine.ex": 1.8,
        "Predator.sc": 1.5,
        "Blue.virus": 1.2,
    },
    "guillotine_pathogen": {
        "Guillotine.ex": 1.8,
        "Pathogen.mw": 1.5,
        "Disruptor.sc": 1.2,
    },
    "observer_control": {
        "Observer.sc": 1.8,
        "Interceptor.sc": 1.3,
        "Disruptor.sc": 1.2,
    },
    "guillotine_swarm": {
        "Observer.sc": 1.5,
        "Trance.ex": 1.5,
        "Zombie.mw": 1.3,
        "Black.virus": 1.2,
    },
}


def mirror_col(col: int, cols: int) -> int:
    return cols - 1 - col


def get_center_cols(cols: int) -> list[int]:
    if cols % 2:
        return [cols // 2]
    return [cols // 2 - 1, cols // 2]


def get_mirror_col_pairs(cols: int) -> list[tuple[int, int]]:
    return [(col, mirror_col(col, cols)) for col in range(cols // 2)]


def row_slots(row: int, cols: int) -> list[Position]:
    return [Position(row, col) for col in range(cols)]


def mirror_pair_slots(
    row: int, cols: int, prefer_outer: bool
) -> list[tuple[Position, Position]]:
    pairs = get_mirror_col_pairs(cols)
    if not prefer_outer:
        pairs = list(reversed(pairs))
    return [(Position(row, left), Position(row, right)) for left, right in pairs]


def center_slots(rows: int, cols: int, prefer_back: bool) -> list[Position]:
    row_order = (
        list(range(rows)) if prefer_back else list(range(rows - 1, -1, -1))
    )
    return [
        Position(row, col)
        for row in row_order
        for col in get_center_cols(cols)
    ]


def symmetry_score(positions: Sequence[Position], cols: int) -> float:
    if not positions:
        return 1.0
    position_set = set(positions)
    matched = sum(
        Position(position.row, mirror_col(position.col, cols)) in position_set
        for position in positions
    )
    return matched / len(positions)


def build_preview_density(
    positions: Iterable[Position], rows: int, cols: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    col_density = [0] * cols
    row_density = [0] * rows
    for position in positions:
        col_density[position.col] += 1
        row_density[position.row] += 1
    return tuple(col_density), tuple(row_density)


def choose_a4_route(rng: random.Random, sector: int) -> A4RouteOption:
    try:
        options = A4_ROUTE_OPTIONS[sector]
    except KeyError as exc:
        raise ValueError(f"sector must be 1..3, got {sector}") from exc
    return _weighted_choice(rng, options, [option.weight for option in options])


def sample_a4_sector_pools(
    rng: random.Random,
    sector: int,
    *,
    catalog: EnemyCatalog | None = None,
) -> A4SectorPools:
    """Sample one sector's Tier 1/2/3 monster pools (4/3/2 distinct).

    Native ``AInfiniteSpawnChoices.getRandomInfiniteSpawnerSetting`` does a
    Fisher-Yates shuffle of the whole group candidate pool and takes the first
    4/3/2 entries, i.e. uniform without replacement.  The old empirical weights
    are not used by the native generation.
    """
    if sector not in A4_SECTOR_TIER_POOLS:
        raise ValueError(f"sector must be 1..3, got {sector}")
    tier_defs = A4_SECTOR_TIER_POOLS[sector]
    sampled: list[tuple[str, ...]] = []
    for tier, target_size in zip((1, 2, 3), A4_POOL_SIZES):
        candidates = [eid for eid, _ in tier_defs[tier]]
        if catalog is not None:
            candidates = [eid for eid in candidates if _catalog_has(catalog, eid)]
        if not candidates:
            raise ValueError(f"no catalog enemies available for A4 sector {sector} tier {tier}")
        rng.shuffle(candidates)
        chosen = candidates[: min(target_size, len(candidates))]
        sampled.append(tuple(chosen))
    return A4SectorPools(
        sector=sector,
        difficulty=A4_SECTOR_DIFFICULTY[sector],
        enemies0=sampled[0],
        enemies1=sampled[1],
        enemies2=sampled[2],
    )


def choose_observed_template_bias(
    selected_enemies: Sequence[str],
) -> dict[ObservedTemplateId, float]:
    counts = Counter(selected_enemies)
    bias: defaultdict[ObservedTemplateId, float] = defaultdict(float)
    if counts["Guillotine.ex"]:
        bias[ObservedTemplateId.GUILLOTINE_CENTER_PACKAGE] += 3.0
        bias[ObservedTemplateId.TOP_BAND_WITH_SIDE_ANCHORS] += 0.8
    if counts["Observer.sc"]:
        bias[
            ObservedTemplateId.BACKLINE_SUPPORT_PAIR_WITH_CENTER_COLUMN
        ] += 2.0
        bias[ObservedTemplateId.GUILLOTINE_CENTER_PACKAGE] += 1.0
    if counts["Pathogen.mw"] >= 3:
        bias[ObservedTemplateId.PATHOGEN_FULL_WIDTH_BAND] += 3.0
        bias[ObservedTemplateId.TOP_BAND_WITH_SIDE_ANCHORS] += 1.0
    if counts["Predator.sc"] >= 2:
        bias[ObservedTemplateId.PREDATOR_WINGS_CENTER_SUPPORT] += 2.5
        bias[ObservedTemplateId.SIDE_STACKS_2X3] += 1.0
    if counts["Daggers.ex"] >= 2:
        bias[ObservedTemplateId.VIRUS_DAGGER_SPLIT] += 2.0
    if counts["White.tlsm"] or counts["Disruptor.sc"]:
        bias[
            ObservedTemplateId.BACKLINE_SUPPORT_PAIR_WITH_CENTER_COLUMN
        ] += 1.5
    return dict(bias)


def sample_spawn_template(
    rng: random.Random,
    sector: int,
    enemy_count: int,
    route_profile: str,
    selected_enemies: Sequence[str],
) -> ObservedTemplateId:
    if sector not in A4_OBSERVED_TEMPLATE_BASE_WEIGHTS:
        raise ValueError(f"sector must be 1..3, got {sector}")
    weights = dict(A4_OBSERVED_TEMPLATE_BASE_WEIGHTS[sector])
    bias = choose_observed_template_bias(selected_enemies)
    for template_id, extra in bias.items():
        weights[template_id] = weights.get(template_id, 0.0) + extra
    if enemy_count == 3:
        weights[ObservedTemplateId.COMPACT_ROW_TRIO] += 0.8
        weights[ObservedTemplateId.PREDATOR_WINGS_CENTER_SUPPORT] += 0.5
    if enemy_count >= 5:
        weights[ObservedTemplateId.PATHOGEN_FULL_WIDTH_BAND] += 0.8
        weights[ObservedTemplateId.SIDE_STACKS_2X3] += 0.5
    if "predator" in route_profile:
        weights[ObservedTemplateId.SIDE_STACKS_2X3] += 0.8
        weights[ObservedTemplateId.PREDATOR_WINGS_CENTER_SUPPORT] += 0.8
    weights[ObservedTemplateId.ASYMMETRIC_NOISE] = min(
        weights[ObservedTemplateId.ASYMMETRIC_NOISE], 0.05
    )
    templates = list(weights)
    return _weighted_choice(rng, templates, [weights[item] for item in templates])


def assign_enemy_positions(
    rng: random.Random,
    enemies: Sequence[str],
    pattern: SpawnPattern,
    rows: int,
    cols: int,
    *,
    template_id: ObservedTemplateId | str | None = None,
) -> list[Position]:
    if len(enemies) > rows * cols:
        raise ValueError("not enough board cells")
    if rows <= 0 or cols <= 0:
        raise ValueError("board dimensions must be positive")
    resolved_template = (
        ObservedTemplateId(template_id)
        if template_id is not None
        else _default_template_for_pattern(pattern)
    )
    positions = _resolve_template_positions(
        rng, resolved_template, len(enemies), rows, cols
    )
    return _assign_names_to_positions(enemies, positions, rows, cols)


def generate_a4_wave(
    rng: random.Random,
    catalog: EnemyCatalog,
    sector: int,
    wave_index: int,
    route_profile: str,
    alert_level: int = 0,
    *,
    rows: int = ENEMY_ROWS,
    cols: int = ENEMY_COLS,
    sector_pools: A4SectorPools | None = None,
    include_cache_spawns: bool = True,
) -> GeneratedWave:
    if sector not in A4_SECTOR_TIER_POOLS:
        raise ValueError(f"sector must be 1..3, got {sector}")
    if wave_index <= 0:
        raise ValueError("wave_index must be positive")
    pools = sector_pools or sample_a4_sector_pools(rng, sector, catalog=catalog)
    cycle = (wave_index - 1) % 3

    if rows == ENEMY_ROWS and cols == ENEMY_COLS:
        blueprints = A4_WAVE_BLUEPRINTS_BY_CYCLE[cycle]
        blueprint = _weighted_choice(
            rng, blueprints, [bp.weight for bp in blueprints]
        )
        placed: dict[Position, tuple[EnemyDataRecord, int]] = {}
        for group in blueprint.groups:
            tier_ids = pools.tier_pool(group.tier)
            eid = rng.choice(tier_ids)
            record = catalog.get(eid)
            for r, c in group.positions:
                placed[Position(r, c)] = (record, group.tier)

        if include_cache_spawns and rng.random() < A4_CACHE_RATE_BY_CYCLE[cycle]:
            cache_id = rng.choice(A4_CACHE_IDS)
            if _catalog_has(catalog, cache_id):
                cache_pos = Position(A4_CACHE_POS[0], A4_CACHE_POS[1])
                placed[cache_pos] = (catalog.get(cache_id), 0)

        ordered_items = sorted(placed.items(), key=lambda item: (item[0].row, item[0].col))
        positions = [pos for pos, _ in ordered_items]
        col_density, row_density = build_preview_density(positions, rows, cols)
        generated = tuple(
            GeneratedEnemy(
                enemy_id=record.id,
                name=record.name,
                position=position,
                spawn_countdown=(
                    max(0, record.default_countdown - alert_level)
                    if record.default_countdown is not None
                    else None
                ),
                attack_hits=record.attack_hits,
                enemy_signature=enemy_signature(record),
                tier=tier,
                countdown_override=(
                    max(0, record.default_countdown - alert_level)
                    if (alert_level > 0 and record.default_countdown is not None)
                    else None
                ),
            )
            for position, (record, tier) in ordered_items
        )
        return GeneratedWave(
            ascension=4,
            sector=sector,
            wave_index=wave_index,
            route_profile=route_profile,
            preview_shape=TEMPLATE_PATTERN[blueprint.template_id],
            position_template_id=blueprint.template_id.value,
            preview_col_density=col_density,
            preview_row_density=row_density,
            enemies=generated,
            blueprint_id=blueprint.blueprint_id,
        )

    # Non-2x5 custom board fallback: still sample strictly from empirical Tier 1/2/3 pools.
    budget = get_a4_wave_budget(sector, wave_index)
    count = rng.randint(
        budget.min_enemies, min(budget.max_enemies, rows * cols)
    )
    selected_with_tiers = sample_enemies_from_sector_pools(
        rng,
        catalog,
        sector_pools=pools,
        enemy_count=count,
        cycle=cycle,
    )
    names = [record.name for record, _ in selected_with_tiers]
    template_id = sample_spawn_template(
        rng, sector, len(selected_with_tiers), route_profile, names
    )
    pattern = TEMPLATE_PATTERN[template_id]
    positions = assign_enemy_positions(
        rng,
        names,
        pattern,
        rows,
        cols,
        template_id=template_id,
    )
    col_density, row_density = build_preview_density(positions, rows, cols)
    generated = tuple(
        GeneratedEnemy(
            enemy_id=record.id,
            name=record.name,
            position=position,
            spawn_countdown=(
                max(0, record.default_countdown - alert_level)
                if record.default_countdown is not None
                else None
            ),
            attack_hits=record.attack_hits,
            enemy_signature=enemy_signature(record),
            tier=tier,
            countdown_override=(
                max(0, record.default_countdown - alert_level)
                if (alert_level > 0 and record.default_countdown is not None)
                else None
            ),
        )
        for (record, tier), position in zip(selected_with_tiers, positions)
    )
    return GeneratedWave(
        ascension=4,
        sector=sector,
        wave_index=wave_index,
        route_profile=route_profile,
        preview_shape=pattern,
        position_template_id=template_id.value,
        preview_col_density=col_density,
        preview_row_density=row_density,
        enemies=generated,
        blueprint_id="custom_board_fallback",
    )


def generate_a4_level(
    catalog: EnemyCatalog,
    config: A4GenerationConfig | dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = _coerce_a4_config(config)
    _validate_a4_config(cfg)
    rng = random.Random(cfg.seed)
    wave_counts = _resolved_sector_wave_counts(cfg)
    include_waystones = (
        cfg.include_waystone_waves
        if cfg.include_waystone_waves is not None
        else (cfg.waves_per_sector is None)
    )

    waves: list[dict[str, Any]] = []
    routes: list[dict[str, Any]] = []
    sector_pools_meta: list[dict[str, Any]] = []

    for sector in range(1, 4):
        route = choose_a4_route(rng, sector)
        pools = sample_a4_sector_pools(rng, sector, catalog=catalog)
        routes.append(asdict(route))
        sector_pools_meta.append(
            {
                "sector": sector,
                "difficulty": pools.difficulty,
                "num_waves": wave_counts[sector - 1],
                "enemies0": list(pools.enemies0),
                "enemies1": list(pools.enemies1),
                "enemies2": list(pools.enemies2),
                "boss_id": route.boss_id,
            }
        )
        for wave_index in range(1, wave_counts[sector - 1] + 1):
            wave = generate_a4_wave(
                rng,
                catalog,
                sector,
                wave_index,
                route.route_profile,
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
                route.boss_id,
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
                        "boss": route.boss,
                        "boss_id": route.boss_id,
                        "route_profile": route.route_profile,
                    },
                }
            )

    runtime_catalog = dict(catalog.runtime_definitions())
    if include_waystones and "CorruptedBit" not in runtime_catalog:
        runtime_catalog["CorruptedBit"] = dict(CORRUPTED_BIT_CATALOG_ENTRY)

    return {
        "id": f"a4_seed_{cfg.seed}",
        "ascension": 4,
        "player_hp": cfg.player_hp,
        "deck": cfg.deck,
        "board": {"rows": cfg.board_rows, "cols": cfg.board_cols},
        "routes": routes,
        "sector_pools": sector_pools_meta,
        "waves": waves,
        "enemy_catalog": runtime_catalog,
    }


def generate_a4_levels(
    catalog: EnemyCatalog,
    level_count: int,
    config: A4GenerationConfig | dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if level_count <= 0:
        raise ValueError("level_count must be positive")
    base = _coerce_a4_config(config)
    return [
        generate_a4_level(
            catalog,
            A4GenerationConfig(
                waves_per_sector=base.waves_per_sector,
                sector_wave_counts=base.sector_wave_counts,
                board_rows=base.board_rows,
                board_cols=base.board_cols,
                player_hp=base.player_hp,
                deck=base.deck,
                seed=base.seed + index,
                alert_level=base.alert_level,
                include_boss_waves=base.include_boss_waves,
                include_waystone_waves=base.include_waystone_waves,
                include_cache_spawns=base.include_cache_spawns,
            ),
        )
        for index in range(level_count)
    ]


def export_generated_a4_waves_csv(
    path: str | Path,
    catalog: EnemyCatalog,
    seed: int,
    n: int,
    *,
    rows: int = ENEMY_ROWS,
    cols: int = ENEMY_COLS,
) -> Path:
    if n <= 0:
        raise ValueError("n must be positive")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    fieldnames = [
        "seed",
        "sector",
        "wave_index",
        "route_profile",
        "preview_shape",
        "position_template_id",
        "blueprint_id",
        "preview_col_density",
        "preview_row_density",
        "enemy_id",
        "enemy_name",
        "tier",
        "row",
        "col",
        "enemy_signature",
        "spawn_countdown",
        "attack_hits",
        "symmetry_score",
    ]
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        routes = {sector: choose_a4_route(rng, sector) for sector in range(1, 4)}
        pools_by_sector = {
            sector: sample_a4_sector_pools(rng, sector, catalog=catalog)
            for sector in range(1, 4)
        }
        for sample_index in range(n):
            sector = sample_index % 3 + 1
            wave_index = sample_index % A4_SECTOR_DEFAULT_WAVES[sector] + 1
            wave = generate_a4_wave(
                rng,
                catalog,
                sector,
                wave_index,
                routes[sector].route_profile,
                rows=rows,
                cols=cols,
                sector_pools=pools_by_sector[sector],
            )
            score = symmetry_score(
                [enemy.position for enemy in wave.enemies], cols
            )
            for enemy in wave.enemies:
                writer.writerow(
                    {
                        "seed": seed,
                        "sector": sector,
                        "wave_index": wave_index,
                        "route_profile": wave.route_profile,
                        "preview_shape": wave.preview_shape.value,
                        "position_template_id": wave.position_template_id,
                        "blueprint_id": wave.blueprint_id,
                        "preview_col_density": ";".join(
                            str(value) for value in wave.preview_col_density
                        ),
                        "preview_row_density": ";".join(
                            str(value) for value in wave.preview_row_density
                        ),
                        "enemy_id": enemy.enemy_id,
                        "enemy_name": enemy.name,
                        "tier": enemy.tier,
                        "row": enemy.position.row,
                        "col": enemy.position.col,
                        "enemy_signature": enemy.enemy_signature,
                        "spawn_countdown": enemy.spawn_countdown,
                        "attack_hits": enemy.attack_hits,
                        "symmetry_score": f"{score:.2f}",
                    }
                )
    return output


def get_a4_wave_budget(sector: int, wave_index: int) -> A4WaveBudget:
    try:
        budgets = A4_WAVE_BUDGETS[sector]
    except KeyError as exc:
        raise ValueError(f"sector must be 1..3, got {sector}") from exc
    if wave_index <= 0:
        raise ValueError("wave_index must be positive")
    return budgets[(wave_index - 1) % len(budgets)]


def sample_enemies_from_sector_pools(
    rng: random.Random,
    catalog: EnemyCatalog,
    *,
    sector_pools: A4SectorPools,
    enemy_count: int,
    cycle: int,
) -> list[tuple[EnemyDataRecord, int]]:
    """Sample `enemy_count` enemies strictly from the sector's Tier 1/2/3 pools."""
    tier_weights_by_cycle = {
        0: (0.65, 0.27, 0.08),
        1: (0.50, 0.30, 0.20),
        2: (0.48, 0.22, 0.30),
    }
    weights = tier_weights_by_cycle.get(cycle, (0.55, 0.27, 0.18))
    selected: list[tuple[EnemyDataRecord, int]] = []
    for _ in range(enemy_count):
        tier = _weighted_choice(rng, (1, 2, 3), weights)
        eid = rng.choice(sector_pools.tier_pool(tier))
        selected.append((catalog.get(eid), tier))
    return selected


def sample_enemies_by_tier_and_route(
    rng: random.Random,
    catalog: EnemyCatalog,
    *,
    sector: int,
    route_profile: str,
    enemy_count: int,
    max_total_tier: int,
    sector_pools: A4SectorPools | None = None,
) -> list[EnemyDataRecord]:
    """Legacy helper retained for compatibility; now draws strictly from calibrated A4 tier pools."""
    pools = sector_pools or sample_a4_sector_pools(rng, sector, catalog=catalog)
    route_weights = ROUTE_NAME_WEIGHTS.get(route_profile, {})
    tier_records: dict[int, list[EnemyDataRecord]] = {
        tier: [catalog.get(eid) for eid in pools.tier_pool(tier)]
        for tier in (1, 2, 3)
    }
    selected: list[EnemyDataRecord] = []
    remaining_budget = max_total_tier
    for slot_index in range(enemy_count):
        slots_left = enemy_count - slot_index - 1
        max_tier = min(3, max(1, remaining_budget - slots_left))
        eligible: list[tuple[EnemyDataRecord, int]] = [
            (rec, tier)
            for tier in range(1, max_tier + 1)
            for rec in tier_records[tier]
        ]
        weights = [
            route_weights.get(rec.name, 1.0) * (1.2 if tier == 1 else (0.9 if tier == 2 else 0.7))
            for rec, tier in eligible
        ]
        chosen_rec, chosen_tier = _weighted_choice(rng, eligible, weights)
        selected.append(chosen_rec)
        remaining_budget -= chosen_tier
    return selected


def enemy_signature(record: EnemyDataRecord) -> str:
    known = ENEMY_SIGNATURES.get(record.name)
    if known:
        return known
    attack = "x" if record.attack is None else str(record.attack)
    hp = "x" if record.hp is None else str(record.hp)
    normalized = (
        record.name.lower()
        .replace(".", "_")
        .replace("+", "_plus")
        .replace("(", "")
        .replace(")", "")
        .replace(" ", "_")
    )
    return f"{normalized}_{attack}_{hp}"


def _build_boss_wave_spawns(
    catalog: EnemyCatalog,
    boss_id: str,
    *,
    rows: int,
    cols: int,
    alert_level: int,
) -> list[dict[str, Any]]:
    if rows == ENEMY_ROWS and cols == ENEMY_COLS and boss_id in A4_BOSS_FORMATIONS:
        spawns: list[dict[str, Any]] = []
        for eid, r, c in A4_BOSS_FORMATIONS[boss_id]:
            rec = catalog.get(eid)
            cd_override = (
                max(0, rec.default_countdown - alert_level)
                if (alert_level > 0 and rec.default_countdown is not None)
                else None
            )
            spawns.append(
                {
                    "enemy_id": rec.id,
                    "row": r,
                    "col": c,
                    "countdown_override": cd_override,
                }
            )
        return spawns
    boss = catalog.get(boss_id)
    front_row = min(SIM_ENEMY_FRONT_ROW, rows - 1)
    return [
        {
            "enemy_id": boss.id,
            "row": front_row,
            "col": get_center_cols(cols)[0],
            "countdown_override": (
                max(0, boss.default_countdown - alert_level)
                if (alert_level > 0 and boss.default_countdown is not None)
                else None
            ),
        }
    ]


def _resolve_template_positions(
    rng: random.Random,
    template_id: ObservedTemplateId,
    count: int,
    rows: int,
    cols: int,
) -> list[Position]:
    if count == 0:
        return []
    # Simulator convention: row 0 = enemy_back, row (rows - 1) = enemy_front.
    back = 0
    front = rows - 1
    if template_id in {
        ObservedTemplateId.TOP_BAND_WITH_SIDE_ANCHORS,
        ObservedTemplateId.PATHOGEN_FULL_WIDTH_BAND,
    }:
        order = _band_order(back, cols) + _band_order(front, cols)
    elif template_id is ObservedTemplateId.SIDE_STACKS_2X3:
        order = _pair_first_order(
            rows, cols, row_order=[front, back] if rows == 2 else list(range(rows)), prefer_outer=True
        )
    elif template_id is ObservedTemplateId.PREDATOR_WINGS_CENTER_SUPPORT:
        order = _center_then_pairs(
            rows, cols, center_row=back, pair_rows=[front, back], prefer_outer=True
        )
    elif template_id is ObservedTemplateId.VIRUS_DAGGER_SPLIT:
        order = _pair_first_order(
            rows, cols, row_order=[front, back], prefer_outer=True
        )
    elif template_id is ObservedTemplateId.BACKLINE_SUPPORT_PAIR_WITH_CENTER_COLUMN:
        order = _center_then_pairs(
            rows, cols, center_row=back, pair_rows=[back, front], prefer_outer=False
        )
    elif template_id is ObservedTemplateId.COMPACT_ROW_TRIO:
        order = _band_order(front, cols) + _band_order(back, cols)
    elif template_id is ObservedTemplateId.GUILLOTINE_CENTER_PACKAGE:
        order = _center_then_pairs(
            rows, cols, center_row=back, pair_rows=[back, front], prefer_outer=True
        )
    elif template_id is ObservedTemplateId.ASYMMETRIC_STACK_WITH_ANCHOR:
        order = _asymmetric_anchor_order(rng, rows, cols)
    elif template_id is ObservedTemplateId.ASYMMETRIC_NOISE:
        order = _asymmetric_anchor_order(rng, rows, cols)
        if len(order) > 3:
            tail = order[2:]
            rng.shuffle(tail)
            order = order[:2] + tail
    else:
        raise ValueError(f"unsupported template: {template_id}")
    unique = list(dict.fromkeys(order))
    if len(unique) < count:
        remainder = [
            Position(row, col)
            for row in range(rows)
            for col in range(cols)
            if Position(row, col) not in unique
        ]
        rng.shuffle(remainder)
        unique.extend(remainder)
    if template_id in {
        ObservedTemplateId.ASYMMETRIC_STACK_WITH_ANCHOR,
        ObservedTemplateId.ASYMMETRIC_NOISE,
    }:
        selected = unique[:count]
    else:
        selected = _take_symmetry_preserving(unique, count, cols)
    if len(set(selected)) != count:
        raise AssertionError("template produced duplicate positions")
    return selected


def _take_symmetry_preserving(
    order: Sequence[Position], count: int, cols: int
) -> list[Position]:
    position_set = set(order)
    centers = [
        position
        for position in order
        if mirror_col(position.col, cols) == position.col
    ]
    pairs: list[tuple[Position, Position]] = []
    seen: set[Position] = set(centers)
    for position in order:
        if position in seen:
            continue
        mirror = Position(position.row, mirror_col(position.col, cols))
        if mirror in position_set and mirror not in seen:
            pairs.append((position, mirror))
            seen.add(position)
            seen.add(mirror)
    result: list[Position] = []
    if count % 2 and centers:
        result.append(centers[0])
    for pair in pairs:
        if len(result) + 2 <= count:
            result.extend(pair)
    for position in order:
        if len(result) >= count:
            break
        if position not in result:
            result.append(position)
    return result


def _assign_names_to_positions(
    enemies: Sequence[str],
    positions: Sequence[Position],
    rows: int,
    cols: int,
) -> list[Position]:
    assignments: dict[int, Position] = {}
    available = set(positions)
    indices_by_name: defaultdict[str, list[int]] = defaultdict(list)
    for index, name in enumerate(enemies):
        indices_by_name[name].append(index)
    mirror_pairs = _available_mirror_pairs(available, cols)

    for name in ("Predator.sc", "Daggers.ex"):
        indices = indices_by_name.get(name, [])
        while len(indices) >= 2 and mirror_pairs:
            first = indices.pop(0)
            second = indices.pop(0)
            left, right = _best_pair_for_name(name, mirror_pairs, rows)
            assignments[first] = left
            assignments[second] = right
            available.remove(left)
            available.remove(right)
            mirror_pairs = _available_mirror_pairs(available, cols)

    center_positions = sorted(
        [
            position
            for position in available
            if position.col in get_center_cols(cols)
        ],
        key=lambda position: (position.row, position.col),
    )
    for index, name in enumerate(enemies):
        if index in assignments or name not in CENTER_PRIORITY_ENEMIES:
            continue
        if center_positions:
            position = center_positions.pop(0)
            assignments[index] = position
            available.remove(position)

    for index, name in enumerate(enemies):
        if index in assignments:
            continue
        candidates = sorted(
            available,
            key=lambda position: _placement_key(name, position, rows, cols),
        )
        position = candidates[0]
        assignments[index] = position
        available.remove(position)
    return [assignments[index] for index in range(len(enemies))]


def _placement_key(
    name: str, position: Position, rows: int, cols: int
) -> tuple[int, int, int]:
    center_distance = min(
        abs(position.col - center_col) for center_col in get_center_cols(cols)
    )
    # row 0 = enemy_back, row (rows - 1) = enemy_front
    if name in CENTER_PRIORITY_ENEMIES:
        return (center_distance, position.row, position.col)
    if name in BACKLINE_ENEMIES:
        return (position.row, center_distance, position.col)
    if name in FRONTLINE_ENEMIES:
        return (rows - 1 - position.row, -center_distance, position.col)
    return (center_distance, rows - 1 - position.row, position.col)


def _best_pair_for_name(
    name: str,
    pairs: Sequence[tuple[Position, Position]],
    rows: int,
) -> tuple[Position, Position]:
    if name in FRONTLINE_ENEMIES:
        return min(pairs, key=lambda pair: (rows - 1 - pair[0].row, pair[0].col))
    return min(pairs, key=lambda pair: (pair[0].row, pair[0].col))


def _available_mirror_pairs(
    positions: set[Position], cols: int
) -> list[tuple[Position, Position]]:
    pairs = []
    for position in sorted(positions):
        mirror = Position(position.row, mirror_col(position.col, cols))
        if position.col < mirror.col and mirror in positions:
            pairs.append((position, mirror))
    return pairs


def _band_order(row: int, cols: int) -> list[Position]:
    center = get_center_cols(cols)
    order = [Position(row, col) for col in center]
    for left, right in reversed(get_mirror_col_pairs(cols)):
        order.extend([Position(row, left), Position(row, right)])
    return order


def _pair_first_order(
    rows: int, cols: int, row_order: Sequence[int], prefer_outer: bool
) -> list[Position]:
    order: list[Position] = []
    pairs = get_mirror_col_pairs(cols)
    if not prefer_outer:
        pairs = list(reversed(pairs))
    for row in row_order:
        for left, right in pairs:
            order.extend([Position(row, left), Position(row, right)])
    for position in center_slots(rows, cols, prefer_back=True):
        order.append(position)
    return order


def _center_then_pairs(
    rows: int,
    cols: int,
    *,
    center_row: int,
    pair_rows: Sequence[int],
    prefer_outer: bool,
) -> list[Position]:
    order = [Position(center_row, col) for col in get_center_cols(cols)]
    pairs = get_mirror_col_pairs(cols)
    if not prefer_outer:
        pairs = list(reversed(pairs))
    for row in pair_rows:
        for left, right in pairs:
            order.extend([Position(row, left), Position(row, right)])
    order.extend(center_slots(rows, cols, prefer_back=True))
    return order


def _asymmetric_anchor_order(
    rng: random.Random, rows: int, cols: int
) -> list[Position]:
    back = 0
    front = rows - 1
    center = get_center_cols(cols)[0]
    side = rng.choice([0, cols - 1])
    near_side = 1 if side == 0 else cols - 2
    opposite = mirror_col(side, cols)
    order = [
        Position(back, center),
        Position(front, side),
        Position(back, side),
        Position(front, opposite),
        Position(back, near_side),
    ]
    order.extend(
        Position(row, col) for row in range(rows) for col in range(cols)
    )
    return order


def _default_template_for_pattern(pattern: SpawnPattern) -> ObservedTemplateId:
    mapping = {
        SpawnPattern.CENTER_ANCHOR_WINGS: (
            ObservedTemplateId.GUILLOTINE_CENTER_PACKAGE
        ),
        SpawnPattern.SIDE_STACKS: ObservedTemplateId.SIDE_STACKS_2X3,
        SpawnPattern.ROW_BAND: ObservedTemplateId.TOP_BAND_WITH_SIDE_ANCHORS,
        SpawnPattern.MIRRORED_TRIANGLE: (
            ObservedTemplateId.PREDATOR_WINGS_CENTER_SUPPORT
        ),
        SpawnPattern.FULL_WIDTH_BAND: (
            ObservedTemplateId.PATHOGEN_FULL_WIDTH_BAND
        ),
        SpawnPattern.BIG_COLUMN_WITH_MIRROR: (
            ObservedTemplateId.ASYMMETRIC_STACK_WITH_ANCHOR
        ),
        SpawnPattern.MIRRORED_RECTANGLE: ObservedTemplateId.VIRUS_DAGGER_SPLIT,
        SpawnPattern.ASYMMETRIC_NOISE: ObservedTemplateId.ASYMMETRIC_NOISE,
    }
    return mapping[pattern]


def _catalog_has(catalog: EnemyCatalog, enemy_id: str) -> bool:
    try:
        catalog.get(enemy_id)
        return True
    except KeyError:
        return False


def _weighted_choice(
    rng: random.Random, values: Sequence[Any], weights: Sequence[float]
) -> Any:
    if not values or len(values) != len(weights):
        raise ValueError("values and weights must be non-empty and equally sized")
    total = sum(max(0.0, weight) for weight in weights)
    if total <= 0:
        raise ValueError("at least one weight must be positive")
    threshold = rng.random() * total
    cumulative = 0.0
    for value, weight in zip(values, weights):
        cumulative += max(0.0, weight)
        if threshold < cumulative:
            return value
    return values[-1]


def _weighted_sample_without_replacement(
    rng: random.Random,
    values: Sequence[Any],
    weights: Sequence[float],
    k: int,
) -> list[Any]:
    pool = list(values)
    w_pool = [max(0.0, float(w)) for w in weights]
    chosen: list[Any] = []
    for _ in range(min(k, len(pool))):
        total = sum(w_pool)
        if total <= 0.0:
            idx = rng.randrange(len(pool))
        else:
            threshold = rng.random() * total
            acc = 0.0
            idx = len(pool) - 1
            for i, w in enumerate(w_pool):
                acc += w
                if threshold < acc:
                    idx = i
                    break
        chosen.append(pool.pop(idx))
        w_pool.pop(idx)
    return chosen


def _resolved_sector_wave_counts(config: A4GenerationConfig) -> tuple[int, int, int]:
    if config.waves_per_sector is not None:
        return (
            config.waves_per_sector,
            config.waves_per_sector,
            config.waves_per_sector,
        )
    return config.sector_wave_counts


def _coerce_a4_config(
    config: A4GenerationConfig | dict[str, Any] | None,
) -> A4GenerationConfig:
    if config is None:
        return A4GenerationConfig()
    if isinstance(config, A4GenerationConfig):
        return config
    return A4GenerationConfig(**config)


def _validate_a4_config(config: A4GenerationConfig) -> None:
    if config.waves_per_sector is not None:
        if config.waves_per_sector <= 0:
            raise ValueError("waves_per_sector must be positive")
        if config.waves_per_sector > 6:
            raise ValueError("waves_per_sector cannot exceed 6")
    if len(config.sector_wave_counts) != 3 or any(
        count <= 0 or count > 6 for count in config.sector_wave_counts
    ):
        raise ValueError("sector_wave_counts must be 3 counts in 1..6")
    if config.board_rows <= 0 or config.board_cols <= 0:
        raise ValueError("board dimensions must be positive")
    if config.board_rows * config.board_cols < 8:
        raise ValueError("A4 board capacity must be at least 8")
    if not 0 <= config.alert_level <= 3:
        raise ValueError("alert_level must be between 0 and 3")


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    from .enemy_data import load_enemy_csv

    parser = argparse.ArgumentParser(
        description="Generate deterministic Quantum Protocol Ascension 4 levels calibrated from real A4 data."
    )
    parser.add_argument("enemy_csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("a4_level.json"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--waves-per-sector",
        type=int,
        default=None,
        help="Override uniform normal wave count per sector (default: real A4 6/5/4).",
    )
    parser.add_argument("--alert-level", type=int, default=0)
    parser.add_argument("--no-boss", action="store_true")
    parser.add_argument("--no-waystone", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--debug-csv",
        type=Path,
        help="Also export sampled wave positions for distribution inspection.",
    )
    parser.add_argument("--debug-samples", type=int, default=100)
    args = parser.parse_args(argv)

    catalog = load_enemy_csv(args.enemy_csv)
    config = A4GenerationConfig(
        seed=args.seed,
        waves_per_sector=args.waves_per_sector,
        alert_level=args.alert_level,
        include_boss_waves=not args.no_boss,
        include_waystone_waves=(False if args.no_waystone else None),
        include_cache_spawns=not args.no_cache,
    )
    level = generate_a4_level(catalog, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(level, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.debug_csv is not None:
        export_generated_a4_waves_csv(
            args.debug_csv,
            catalog,
            seed=args.seed,
            n=args.debug_samples,
            rows=config.board_rows,
            cols=config.board_cols,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
