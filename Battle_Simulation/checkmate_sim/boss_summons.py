"""Boss summon rules extracted from the game's enemy localization/effect tables.

The rules here are the data side of boss summons.  They are deliberately
independent of the per-boss scripting in :mod:`checkmate_sim.enemy_effects` so
that the table can also be inspected by tests and tools.

Source of truth
---------------
- ``TextAssets/en/Card/locEnemy.csv``: internal tag -> display name (which minion
  belongs to which boss).
- ``TextAssets/en/Card/effectsEnemy.csv``: summon trigger/count text.
- ``enemy_data/quantum_protocol_enemy_cards_sim.csv``: official IDs and stats.

The executor selects a minion by boss variant: ``e042_Zyrite_z`` summons
``e043_ZyriteFragment_z`` while ``e094_Zyrite_z_`` summons
``e095_ZyriteFragment_z_``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable


@dataclass(frozen=True)
class SummonRule:
    """One summon trigger for one boss.

    ``count``/``hp``/``atk`` may be an int or one of the formula keys handled by
    :func:`_resolve_value` (``hand``, ``attack``, ``counter``, ``damage``,
    ``player_field_min2``, ``empty_player_slots_minus1``,
    ``empty_player_slots_x2``, ``tsukuyomi``).
    """

    trigger: str  # manual | damaged | player_play | destroyed
    minion: str | tuple[str, ...]
    count: int | str = 1
    hp: int | str | None = None
    atk: int | str | None = None
    placement: str = "random_enemy"  # random_enemy | player_front_same_col | player_front_random
    hp_bonus: str | None = None  # counter -> add boss counter to max HP
    note: str = ""


# Boss ID -> rules.  Variants are listed separately because their minion IDs and
# stat formulas differ.
SUMMON_RULES: dict[str, tuple[SummonRule, ...]] = {
    # Zyrite: manual spawn 2 fragments; + variant gives them +counter HP.
    "e042_Zyrite_z": (
        SummonRule("manual", "e043_ZyriteFragment_z", count=2,
                   note="boss1Effect_spawn: Spawn 2 minion cards."),
    ),
    "e094_Zyrite_z_": (
        SummonRule("manual", "e095_ZyriteFragment_z_", count=2, hp_bonus="counter",
                   note="boss1Effect_spawn.u1: +1 HP per counter on the boss."),
    ),
    # Zlime: whenever damaged, spawn Zlob with HP equal to damage taken.
    "e044_Zlime_z": (
        SummonRule("damaged", "e045_Zlob_z", hp="damage",
                   note="boss2Effect_spawn: minion HP = damage taken."),
    ),
    "e096_Zlime_z_": (
        SummonRule("damaged", "e097_Zlob_z_", hp="damage",
                   note="boss2Effect_spawn: minion HP = damage taken."),
        SummonRule("manual", "e097_Zlob_z_", count="empty_player_slots_minus1",
                   hp="empty_player_slots_x2",
                   note="boss2Effect_superspawn: fill all but one slot."),
    ),
    # Zarakuri: spawn 3 viruses and clear trash; + variant spawns 2 with
    # HP equal to the new counter value.
    "e046_Zarakuri_z": (
        SummonRule("manual", "e015_Blue_virus", count=3,
                   note="boss3Effect_spawn: Spawn 3 minion cards and clear trash."),
    ),
    "e098_Zarakuri_z_": (
        SummonRule("manual", "e099_Purple_virus", count=2, hp="counter",
                   note="boss3Effect_spawn_super: minions gain +1 HP per counter."),
    ),
    # Zeaper: manual spawn 1 scythe; + variant puts Soul on the player's side.
    "e047_Zeaper_z": (
        SummonRule("manual", "e048_Zcythe_z",
                   note="boss4Effect_spawn: Spawn 1 minion card."),
    ),
    "e100_Zeaper_z_": (
        SummonRule("manual", "e103_Soul", placement="player_front_same_col",
                   note="boss4Effect_superspawn: Soul on opponent's front row."),
    ),
    # Zirus arms (the boss itself does not summon).
    "e051_ZightArm_z": (
        SummonRule("manual", "e053_Zpike_z", count=2,
                   note="boss5Effect_Right2: spawn attack minions."),
    ),
    "e052_ZeftArm_z": (
        SummonRule("manual", "e054_Zingularity_z", placement="player_front_same_col",
                   note="boss5Effect_Left2: spawn minion on opponent's front row."),
    ),
    # Zira / Comet phases.
    "e061_Zira_z_fall_third": (
        SummonRule("manual", "e062_ShadowSabre", count=3,
                   note="bossComet3_1: spawn random-stat minions."),
    ),
    "e058_Zira_z_fall_first": (
        SummonRule("damaged", "e059_Afterimage",
                   note="bossComet1_1: leave a minion behind when moved by damage."),
    ),
    # Ascension bosses.
    "e065_Remi_dark": (
        SummonRule("manual", "e066_Note", count=3,
                   note="bossB2_1: spawn 3 minions to random slots."),
    ),
    "e067_Plasma_dark": (
        SummonRule("manual", "e068_Energy_dark", count="hand",
                   note="bossB4_1: play a minion for each card in opponent's hand."),
    ),
    "e069_MasterKobo_dark": (
        SummonRule("manual", ("e070_Katana_dark", "e071_Bow_dark",
                              "e072_Kunai_dark", "e073_Lantern_dark"),
                   count="masterkobo",
                   note="bossB3_1: spawn 2/3 random weapon minions."),
    ),
    "e074_Demeter_dark": (
        SummonRule("manual", "e075_BlackThorns", hp="empty_player_slots_x2",
                   note="bossB1_1: HP = empty opponent slots x2."),
    ),
    "e076_Persephone_dark": (
        SummonRule("manual", "e077_Thorn", count="attack", hp="attack",
                   note="bossB5_1: X minions with HP = boss ATK."),
    ),
    "e078_Lorado_dark": (
        SummonRule("manual", ("e079_Soldier_", "e080_Soldier_", "e081_Soldier_"),
                   count="player_field_min2",
                   note="bossB7_1: spawn minions equal to opponent field count."),
    ),
    "e082_Griffin_dark": (
        SummonRule("manual", "e083_Treasure_dark",
                   note="bossB6: Griffin's extra summon is Treasure.dark."),
    ),
    "e083_Treasure_dark": (
        SummonRule("manual", "e084_Curse", count="counter_min1",
                   note="bossB6_Extra_1: spawn a minion per counter."),
    ),
    "e085_Amaterasu_dark": (
        SummonRule("manual", "e086_SpiritEmber", count=3,
                   note="bossB8_1: spawn 3 minions after destroying own minions."),
        SummonRule("player_play", "e086_SpiritEmber", count=1,
                   atk="counter_min1", hp="counter_min1",
                   note="bossB8_2: summon on opponent play with counter stats."),
    ),
    "e087_Tsukuyomi_dark": (
        SummonRule("manual", "e088_Moonlight", count="tsukuyomi",
                   atk="attack", hp="attack",
                   note="bossB9_1: spawn Moonlights with ATK/HP = boss ATK."),
    ),
    "e089_Decima_dark": (
        SummonRule("manual", "e090_Ignis_dark", count=1,
                   note="bossB10_3: spell minions are created in trash (special-cased)."),
    ),
}


def rules_for(boss_id: str) -> tuple[SummonRule, ...]:
    return SUMMON_RULES.get(boss_id, ())


def _resolve_value(
    value: int | str | None,
    state,
    boss,
    *,
    damage: int = 0,
) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    key = value
    if key == "hand":
        return len(state.hand)
    if key == "attack":
        return max(0, boss.atk)
    if key == "damage":
        return max(1, damage)
    if key == "counter":
        return max(0, boss.runtime.get("counter", 0))
    if key == "counter_min1":
        return max(1, boss.runtime.get("counter", 0))
    if key == "player_field_min2":
        from .enemy_effects import _player_programs

        return max(2, len(_player_programs(state)))
    if key == "empty_player_slots":
        from .enemy_effects import empty_player_slots

        return len(empty_player_slots(state))
    if key == "empty_player_slots_minus1":
        from .enemy_effects import empty_player_slots

        return max(0, len(empty_player_slots(state)) - 1)
    if key == "empty_player_slots_x2":
        from .enemy_effects import empty_player_slots

        return max(1, len(empty_player_slots(state)) * 2)
    if key == "tsukuyomi":
        counter = boss.runtime.get("counter", 0)
        return counter if counter in {4, 8} else 2
    if key == "masterkobo":
        return 3 if boss.runtime.get("counter", 0) else 2
    raise ValueError(f"unknown summon formula: {key}")


def summon_boss_minions(
    state,
    boss,
    trigger: str,
    next_id: Callable[[str], str],
    *,
    damage: int = 0,
) -> list:
    """Execute every summon rule for *boss* matching *trigger*.

    Returns the list of spawned Programs.  Safe to call for bosses without a
    rule (returns an empty list).
    """
    from .enemy_effects import (
        _spawn_enemy_over_player_slot,
        empty_player_slots,
        state_choice,
        spawn_enemy,
    )

    spawned: list = []
    for rule in rules_for(boss.def_id):
        if rule.trigger != trigger:
            continue
        count = _resolve_value(rule.count, state, boss, damage=damage) or 0
        hp = _resolve_value(rule.hp, state, boss, damage=damage)
        atk = _resolve_value(rule.atk, state, boss, damage=damage)
        for _ in range(max(0, int(count))):
            if rule.placement == "player_front_same_col":
                _spawn_enemy_over_player_slot(state, rule.minion, boss.col)
                continue
            if rule.placement == "player_front_random":
                _spawn_enemy_over_player_slot(state, rule.minion, None)
                continue
            minion = rule.minion
            if isinstance(minion, tuple):
                minion = state_choice(state, list(minion))
            program = spawn_enemy(
                state,
                minion,
                next_id,
                hp=hp,
                atk=atk,
            )
            if program is not None:
                if rule.hp_bonus == "counter":
                    bonus = boss.runtime.get("counter", 0)
                    program.max_hp += bonus
                    program.hp += bonus
                spawned.append(program)
    return spawned


def summon_rule_summary() -> Iterable[tuple[str, str, str]]:
    """Yield ``(boss_id, trigger, minion)`` for documentation/tests."""
    for boss_id, rules in SUMMON_RULES.items():
        for rule in rules:
            minion = rule.minion if isinstance(rule.minion, str) else "+".join(rule.minion)
            yield boss_id, rule.trigger, minion
