"""Boss families and their summons.

The wiki lists the same boss across several chapters and across the normal and
"+" variants. This module merges those duplicates into one family per boss and
keeps the enemy IDs from the local enemy catalog as the source of truth for
stats, effects and roles. Nothing here redefines combat values.
"""

from __future__ import annotations

from typing import TypedDict


class BossFamily(TypedDict):
    boss_ids: tuple[str, ...]
    summon_ids: tuple[str, ...]
    chapters: tuple[str, ...]


BOSS_GROUPS: dict[str, BossFamily] = {
    "Zyrite.z": {
        "boss_ids": ("e042_Zyrite_z", "e094_Zyrite_z_"),
        "summon_ids": ("e043_ZyriteFragment_z", "e095_ZyriteFragment_z_"),
        "chapters": ("闇の知識", "裁きの天隕", "アセンション0", "Zyrite"),
    },
    "Zlime.z": {
        "boss_ids": ("e044_Zlime_z", "e096_Zlime_z_"),
        "summon_ids": ("e045_Zlob_z", "e097_Zlob_z_"),
        "chapters": ("ロックダウン", "裁きの天隕", "アセンション0", "Zlime"),
    },
    "Zarakuri.z": {
        "boss_ids": ("e046_Zarakuri_z", "e098_Zarakuri_z_"),
        "summon_ids": (
            "e015_Blue_virus",
            "e016_Red_virus",
            "e099_Purple_virus",
        ),
        "chapters": ("侵入", "アセンション0", "Zarakuri"),
    },
    "Zeaper.z": {
        "boss_ids": ("e047_Zeaper_z", "e100_Zeaper_z_"),
        "summon_ids": (
            "e048_Zcythe_z",
            "e049_Zandle_z",
            "e101_Zcythe_z_",
            "e102_Zagger_z_",
            "e103_Soul",
        ),
        "chapters": ("秘密の地下室", "アセンション0/1", "Zeaper"),
    },
    "Zirus.z": {
        "boss_ids": ("e050_Zirus_z",),
        "summon_ids": (
            "e051_ZightArm_z",
            "e052_ZeftArm_z",
            "e053_Zpike_z",
            "e054_Zingularity_z",
        ),
        "chapters": ("暗流", "アセンション0/1"),
    },
    "Zira.z": {
        "boss_ids": (
            "e055_Zira_z_collision_first",
            "e057_Zira_z_collision_second",
            "e058_Zira_z_fall_first",
            "e060_Zira_z_fall_second",
            "e061_Zira_z_fall_third",
            "e064_Zira_z_fall_final",
        ),
        "summon_ids": (
            "e056_VoidSpike_z",
            "e059_Afterimage",
            "e062_ShadowSabre",
            "e063_Corruption",
        ),
        "chapters": ("衝突する力", "裁きの天隕"),
    },
    "Remi.dark": {
        "boss_ids": ("e065_Remi_dark",),
        "summon_ids": ("e066_Note",),
        "chapters": ("アセンション0/1/2",),
    },
    "Plasma.dark": {
        "boss_ids": ("e067_Plasma_dark",),
        "summon_ids": ("e068_Energy_dark",),
        "chapters": ("アセンション0/1/2",),
    },
    "MasterKobo.dark": {
        "boss_ids": ("e069_MasterKobo_dark",),
        "summon_ids": (
            "e070_Katana_dark",
            "e071_Bow_dark",
            "e072_Kunai_dark",
            "e073_Lantern_dark",
        ),
        "chapters": ("アセンション1/2/3",),
    },
    "Demeter.dark": {
        "boss_ids": ("e074_Demeter_dark",),
        "summon_ids": ("e075_BlackThorns",),
        "chapters": ("アセンション2/3/4",),
    },
    "Persephone.dark": {
        "boss_ids": ("e076_Persephone_dark",),
        "summon_ids": ("e077_Thorn",),
        "chapters": ("アセンション2/3/4",),
    },
    "Lorado.dark": {
        "boss_ids": ("e078_Lorado_dark",),
        "summon_ids": (
            "e079_Soldier_",
            "e080_Soldier_",
            "e081_Soldier_",
        ),
        "chapters": ("アセンション2/3/4",),
    },
    "Griffin.dark": {
        "boss_ids": ("e082_Griffin_dark",),
        "summon_ids": ("e083_Treasure_dark", "e084_Curse"),
        "chapters": ("アセンション3/4",),
    },
    "Amaterasu.dark": {
        "boss_ids": ("e085_Amaterasu_dark",),
        "summon_ids": ("e086_SpiritEmber",),
        "chapters": ("アセンション4",),
    },
    "Tsukuyomi.dark": {
        "boss_ids": ("e087_Tsukuyomi_dark",),
        "summon_ids": ("e088_Moonlight",),
        "chapters": ("アセンション4",),
    },
    "Decima.dark": {
        "boss_ids": ("e089_Decima_dark",),
        "summon_ids": (
            "e090_Ignis_dark",
            "e091_Gravitas_dark",
            "e092_Creo_dark",
            "e093_DarkPower",
        ),
        "chapters": ("アセンション4",),
    },
}


ALL_BOSS_IDS: frozenset[str] = frozenset(
    boss_id
    for family in BOSS_GROUPS.values()
    for boss_id in family["boss_ids"]
)

ALL_BOSS_SUMMON_IDS: frozenset[str] = frozenset(
    summon_id
    for family in BOSS_GROUPS.values()
    for summon_id in family["summon_ids"]
)


def boss_family_for(enemy_id: str) -> str | None:
    """Return the boss family name for a boss or summon ID, if known."""
    for name, family in BOSS_GROUPS.items():
        if enemy_id in family["boss_ids"] or enemy_id in family["summon_ids"]:
            return name
    return None


def is_boss_id(enemy_id: str) -> bool:
    return enemy_id in ALL_BOSS_IDS


def is_boss_summon_id(enemy_id: str) -> bool:
    return enemy_id in ALL_BOSS_SUMMON_IDS


def is_boss_summon(program: object) -> bool:
    """Return True only for a summon instance, not a statically spawned card.

    Some summon IDs (Blue.virus, Red.virus, Purple.virus) are also normal wave
    enemies. The catalog marks their possible use as a summon, while the
    runtime flag and role decide whether this particular instance is one.
    """
    runtime = getattr(program, "runtime", {}) or {}
    role = runtime.get("enemy_metadata", {}).get("role")
    return bool(runtime.get("summoned_by_effect")) or role in {
        "boss_minion",
        "boss_part",
    }
