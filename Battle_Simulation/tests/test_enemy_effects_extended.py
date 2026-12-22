from pathlib import Path

import pytest

from checkmate_sim import CardInstance, CheckmateBattleEnv, load_enemy_csv
from checkmate_sim.enemy_effects import (
    move_program,
    on_card_moved,
    on_cards_drawn,
    on_player_card_played,
    resolve_enemy_manual,
    resolve_enemy_reactions,
)
from checkmate_sim.resolver import (
    attack_target,
    deal_damage,
    process_deaths,
    resolve_init,
    resolve_manual,
)
from tests.conftest import add_player_program


CSV_PATH = (
    Path(__file__).resolve().parents[2]
    / "enemy_data"
    / "quantum_protocol_enemy_cards_sim.csv"
)


@pytest.fixture(scope="module")
def catalog():
    return load_enemy_csv(CSV_PATH).runtime_definitions()


def make_env(catalog, spawns, *, deck=None, hand=5):
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 100,
            "deck": deck or "CHECKMATE_DEFAULT",
            "enemy_catalog": catalog,
            "waves": [{"id": "test", "spawns": spawns}],
        },
        seed=12,
        config={"starting_hand_size": hand, "alert_enabled": False},
    )
    return env


def spawn(enemy_id, row=0, col=0, countdown=None):
    return {
        "enemy_id": enemy_id,
        "row": row,
        "col": col,
        "countdown_override": countdown,
    }


def enemies(env):
    return [card for row in env.state.enemy_board for card in row if card]


def test_initial_decompile_and_cache_drop_effects(catalog):
    destructive = make_env(catalog, [spawn("e005__")])
    add_player_program(destructive, "rook", 1, 1)
    # Re-run the spawn hook against a populated player state.
    from checkmate_sim.enemy_effects import on_enemy_spawned
    on_enemy_spawned(
        destructive.state,
        destructive.state.enemy_board[0][0],
        destructive._next_id,
    )
    assert not destructive.state.hand
    assert not destructive.state.deck
    assert not any(card for row in destructive.state.player_board for card in row)
    assert destructive.state.trash
    assert all(card.runtime.get("effects_removed") for card in destructive.state.trash)

    expected = {
        "e039_CryptCache": 1,
        "e040_BitCache": 1,
        "e041_SourceCache": 5,
    }
    for enemy_id, count in expected.items():
        env = make_env(catalog, [spawn(enemy_id)])
        assert env.state.runtime["drop_items"] == count


@pytest.mark.parametrize(
    ("enemy_id", "damage_type", "amount", "expected_loss"),
    [
        ("e012_Black_tlsm", "MAGIC", 8, 1),
        ("e021_Red_ghst", "PHYSICAL", 8, 1),
        ("e043_ZyriteFragment_z", "TRUE", 8, 1),
        ("e056_VoidSpike_z", "MAGIC", 8, 1),
        ("e073_Lantern_dark", "TRUE", 8, 1),
        ("e080_Soldier_", "PHYSICAL", 8, 1),
        ("e080_Soldier_", "MAGIC", 8, 2),
        ("e095_ZyriteFragment_z_", "TRUE", 8, 1),
    ],
)
def test_one_damage_caps(catalog, enemy_id, damage_type, amount, expected_loss):
    env = make_env(catalog, [spawn(enemy_id)])
    enemy = enemies(env)[0]
    before = enemy.hp
    deal_damage(env.state, None, enemy, amount, damage_type)
    assert before - enemy.hp == expected_loss


def test_queen_init_magic_aoe_bypasses_red_ghost_physical_cap(catalog):
    env = make_env(catalog, [spawn("e021_Red_ghst", 0, 2, 99)])
    queen = add_player_program(env, "queen", 1, 0)
    ally = add_player_program(env, "rook", 1, 1)
    ghost = enemies(env)[0]
    ghost.hp = ghost.max_hp = 10
    ghost_before = ghost.hp
    ally_before = ally.hp

    resolve_init(env.state, queen)

    assert ghost_before - ghost.hp == 2
    assert ally.hp == ally_before


def test_queen_manual_aoe_is_magic_and_only_targets_enemies(catalog):
    env = make_env(catalog, [spawn("e021_Red_ghst", 0, 2, 99)])
    queen = add_player_program(env, "queen", 1, 0)
    ally = add_player_program(env, "rook", 1, 1)
    ghost = enemies(env)[0]
    ghost_before = ghost.hp
    ally_before = ally.hp
    event_start = len(env.state.pending_events)

    resolve_manual(env.state, queen, None, env._shuffle, env._draw)

    damage_events = [
        event
        for event in env.state.pending_events[event_start:]
        if event.type == "AFTER_DAMAGE"
    ]
    assert ghost_before - ghost.hp == 1
    assert ally.hp == ally_before
    assert damage_events
    assert all(event.payload["damage_type"] == "MAGIC" for event in damage_events)
    assert all(event.target_id == ghost.instance_id for event in damage_events)


def test_enemy_multi_target_damage_is_front_then_back_left_to_right(catalog):
    env = make_env(catalog, [spawn("e072_Kunai_dark", 0, 4, 99)])
    back_left = add_player_program(env, "rook", 0, 0)
    back_right = add_player_program(env, "rook", 0, 3)
    front_left = add_player_program(env, "rook", 1, 1)
    source = enemies(env)[0]
    event_start = len(env.state.pending_events)

    resolve_enemy_manual(env.state, source, env._next_id)

    damage_order = [
        event.target_id
        for event in env.state.pending_events[event_start:]
        if event.type == "AFTER_DAMAGE"
    ]
    assert damage_order == [
        front_left.instance_id,
        back_left.instance_id,
        back_right.instance_id,
    ]


def test_black_talisman_manual_strips_then_destroys(catalog):
    env = make_env(catalog, [spawn("e012_Black_tlsm", 0, 0)])
    target = add_player_program(env, "rook", 0, 0)
    talisman = enemies(env)[0]

    resolve_enemy_manual(env.state, talisman, env._next_id)
    assert target.runtime["effects_removed"]
    assert target.hp > 0

    resolve_enemy_manual(env.state, talisman, env._next_id)
    process_deaths(env.state, env._next_id)
    assert env.state.player_board[0][0] is None


def test_blue_worm_row_splash_and_chandelier_reset(catalog):
    env = make_env(
        catalog,
        [
            spawn("e014_Blue_wrm", 0, 0),
            spawn("e023_Chandelier_mw", 1, 4),
        ],
    )
    primary = add_player_program(env, "rook", 0, 0)
    secondary = add_player_program(env, "bishop", 0, 1)
    worm, chandelier = enemies(env)

    from checkmate_sim.enemy_effects import attack_front
    attack_front(env.state, worm)
    assert primary.hp == 3  # Rook physical cap.
    assert secondary.hp == 2  # Same-row magic splash.

    mover = add_player_program(env, "pawn", 1, 1)
    on_card_moved(env.state, mover)
    assert chandelier.atk == 2
    attack_front(env.state, chandelier)
    assert chandelier.atk == 1


def test_mirror_shards_queue_damage_value_counterattacks(catalog):
    env = make_env(
        catalog,
        [
            spawn("e024_MirrorShard_mw", 0, 0),
            spawn("e024_MirrorShard_mw", 1, 1),
        ],
    )
    victim = env.state.enemy_board[0][0]
    other = env.state.enemy_board[1][1]
    player_target = add_player_program(env, "rook", 1, 1)

    deal_damage(env.state, None, victim, 3, "TRUE")
    assert player_target.hp == 4
    resolve_enemy_reactions(env.state, env._next_id)
    assert player_target.hp == 3  # Rook cap applies to temporary ATK 3.
    assert other.atk == 0


def test_guardian_draw_and_daggers_play_triggers(catalog):
    guardian_env = make_env(catalog, [spawn("e025_Guardian_sc")])
    guardian = enemies(guardian_env)[0]
    on_cards_drawn(guardian_env.state, 5)
    assert guardian.atk == 6

    daggers_env = make_env(catalog, [spawn("e033_Daggers_ex", 0, 0)])
    target = add_player_program(daggers_env, "rook", 0, 0)
    played = add_player_program(daggers_env, "pawn", 1, 1)
    daggers = enemies(daggers_env)[0]
    on_player_card_played(daggers_env.state, played, daggers_env._next_id)
    assert target.hp == 4
    resolve_enemy_reactions(daggers_env.state, daggers_env._next_id)
    assert target.hp == 3
    assert daggers.atk == 2


def test_artillery_pathogen_and_zingularity_death_effects(catalog):
    artillery_env = make_env(
        catalog,
        [
            spawn("e019_Artillery_sc", 0, 0),
            spawn("e019_Artillery_sc", 1, 1),
        ],
    )
    first = artillery_env.state.enemy_board[0][0]
    second = artillery_env.state.enemy_board[1][1]
    deal_damage(artillery_env.state, None, first, 99, "TRUE")
    process_deaths(artillery_env.state, artillery_env._next_id)
    assert second.atk == 2

    pathogen_env = make_env(
        catalog,
        [spawn("e030_Pathogen_mw")],
        deck=["pawn"] * 10,
        hand=3,
    )
    old_ids = {card.instance_id for card in pathogen_env.state.hand}
    pathogen = enemies(pathogen_env)[0]
    deal_damage(pathogen_env.state, None, pathogen, 99, "TRUE")
    process_deaths(pathogen_env.state, pathogen_env._next_id)
    assert len(pathogen_env.state.hand) == 3
    assert old_ids.isdisjoint(card.instance_id for card in pathogen_env.state.hand)

    zing_env = make_env(
        catalog,
        [
            spawn("e054_Zingularity_z", 0, 0),
            spawn("e003_Sentry_sc", 1, 1, 99),
        ],
    )
    ally = zing_env.state.enemy_board[1][1]
    zing = zing_env.state.enemy_board[0][0]
    hp_before = zing_env.state.player_hp
    deal_damage(zing_env.state, None, zing, 99, "TRUE")
    process_deaths(zing_env.state, zing_env._next_id)
    assert ally.hp == 0
    assert zing_env.state.player_hp == hp_before - 2


def test_white_talisman_copy_and_zombie_revive(catalog):
    talisman_env = make_env(
        catalog,
        [
            spawn("e029_White_tlsm", 0, 0),
            spawn("e003_Sentry_sc", 1, 1, 99),
        ],
    )
    sentry = talisman_env.state.enemy_board[1][1]
    deal_damage(talisman_env.state, None, sentry, 99, "TRUE")
    process_deaths(talisman_env.state, talisman_env._next_id)
    copied = talisman_env.state.enemy_board[0][0]
    assert copied.def_id == "e003_Sentry_sc"
    assert copied.instance_id != sentry.instance_id

    zombie_env = make_env(
        catalog,
        [
            spawn("e031_Zombie_mw", 0, 0),
            spawn("e003_Sentry_sc", 1, 1, 99),
        ],
    )
    zombie = zombie_env.state.enemy_board[0][0]
    deal_damage(zombie_env.state, None, zombie, 99, "TRUE")
    process_deaths(zombie_env.state, zombie_env._next_id)
    assert not any(card.def_id == "e031_Zombie_mw" for card in enemies(zombie_env))
    zombie_env.state.turn_index += 1
    sentry = zombie_env.state.enemy_board[1][1]
    deal_damage(zombie_env.state, None, sentry, 99, "TRUE")
    process_deaths(zombie_env.state, zombie_env._next_id)
    assert any(card.def_id == "e031_Zombie_mw" for card in enemies(zombie_env))


def test_all_eligible_zombies_revive_from_one_non_zombie_destruction(catalog):
    env = make_env(
        catalog,
        [
            spawn("e031_Zombie_mw", 0, 0),
            spawn("e031_Zombie_mw", 0, 1),
            spawn("e003_Sentry_sc", 1, 1, 99),
        ],
    )
    zombies = [
        env.state.enemy_board[0][0],
        env.state.enemy_board[0][1],
    ]
    for zombie in zombies:
        deal_damage(env.state, None, zombie, 99, "TRUE")
    process_deaths(env.state, env._next_id)
    assert not any(card.def_id == "e031_Zombie_mw" for card in enemies(env))

    env.state.turn_index += 1
    sentry = env.state.enemy_board[1][1]
    deal_damage(env.state, None, sentry, 99, "TRUE")
    process_deaths(env.state, env._next_id)
    assert sum(card.def_id == "e031_Zombie_mw" for card in enemies(env)) == 2


def test_void_spike_suspend_and_afterimage_protection(catalog):
    suspend_env = make_env(
        catalog,
        [
            spawn("e056_VoidSpike_z", 0, 0),
            spawn("e003_Sentry_sc", 1, 1, 1),
        ],
    )
    spike = suspend_env.state.enemy_board[0][0]
    ally = suspend_env.state.enemy_board[1][1]
    deal_damage(suspend_env.state, None, spike, 1, "TRUE")
    assert ally.runtime["suspend_turns"] == 2

    protect_env = make_env(
        catalog,
        [
            spawn("e059_Afterimage", 0, 0),
            spawn("e003_Sentry_sc", 1, 1, 99),
        ],
    )
    protected = protect_env.state.enemy_board[1][1]
    deal_damage(protect_env.state, None, protected, 5, "TRUE")
    assert protected.hp == protected.max_hp


def test_remi_counters_and_note_life_damage(catalog):
    remi_env = make_env(
        catalog,
        [
            spawn("e065_Remi_dark", 0, 0),
            spawn("e066_Note", 1, 1, 99),
        ],
    )
    remi = remi_env.state.enemy_board[0][0]
    resolve_enemy_manual(remi_env.state, remi, remi_env._next_id)
    assert all(card.runtime.get("counter", 0) >= 1 for card in enemies(remi_env))

    note_env = make_env(catalog, [spawn("e066_Note", 0, 0, 99)])
    target = add_player_program(note_env, "rook", 0, 0)
    note = enemies(note_env)[0]
    hp_before = note_env.state.player_hp
    from checkmate_sim.enemy_effects import attack_front
    attack_front(note_env.state, note)
    assert target.hp == 3
    assert note_env.state.player_hp == hp_before - 2


def test_griffin_treasure_and_tsukuyomi_defenses(catalog):
    griffin_env = make_env(
        catalog,
        [
            spawn("e082_Griffin_dark", 0, 0),
            spawn("e003_Sentry_sc", 1, 1, 99),
        ],
    )
    griffin = griffin_env.state.enemy_board[0][0]
    ally = griffin_env.state.enemy_board[1][1]
    deal_damage(griffin_env.state, None, ally, 3, "TRUE")
    assert ally.hp == ally.max_hp
    assert griffin.runtime["counter"] == 3
    deal_damage(griffin_env.state, None, griffin, 8, "TRUE")
    assert griffin.hp == griffin.max_hp - 3
    assert griffin.runtime["counter"] == 0

    treasure_env = make_env(catalog, [spawn("e083_Treasure_dark")])
    treasure = enemies(treasure_env)[0]
    deal_damage(treasure_env.state, None, treasure, 999, "TRUE")
    assert treasure.hp == treasure.max_hp

    moon_env = make_env(
        catalog,
        [
            spawn("e087_Tsukuyomi_dark", 0, 0),
            spawn("e088_Moonlight", 1, 1, 99),
        ],
    )
    moon = moon_env.state.enemy_board[1][1]
    deal_damage(moon_env.state, None, moon, 4, "TRUE")
    assert moon.hp == moon.max_hp  # Counter is neither 4 nor 8: damage -5.


def test_spell_minion_initials_and_second_death_void(catalog):
    ignis_env = make_env(catalog, [spawn("e090_Ignis_dark", 0, 0)])
    target = add_player_program(ignis_env, "rook", 0, 0)
    from checkmate_sim.enemy_effects import on_enemy_spawned
    ignis = enemies(ignis_env)[0]
    on_enemy_spawned(ignis_env.state, ignis, ignis_env._next_id)
    assert target.hp == 3

    for enemy_id in ("e090_Ignis_dark", "e091_Gravitas_dark", "e092_Creo_dark"):
        env = make_env(catalog, [spawn(enemy_id)])
        enemy = enemies(env)[0]
        deal_damage(env.state, None, enemy, 99, "TRUE")
        process_deaths(env.state, env._next_id)
        revived = enemies(env)[0]
        assert revived.max_hp == 2
        deal_damage(env.state, None, revived, 99, "TRUE")
        process_deaths(env.state, env._next_id)
        assert not enemies(env)
        assert env.state.runtime["enemy_zones"]["void"][-1]["def_id"] == enemy_id


def test_purple_virus_and_zarakuri_plus_protection(catalog):
    virus_env = make_env(catalog, [spawn("e099_Purple_virus")])
    virus = enemies(virus_env)[0]
    effectless = add_player_program(virus_env, "pawn", 0, 0)
    effectless.runtime["effects_removed"] = True
    deal_damage(virus_env.state, effectless, virus, 5, "TRUE")
    assert virus.hp == virus.max_hp

    zarakuri_env = make_env(catalog, [spawn("e098_Zarakuri_z_")])
    boss = enemies(zarakuri_env)[0]
    deal_damage(zarakuri_env.state, None, boss, 5, "TRUE")
    assert boss.hp == boss.max_hp
    for col in range(3):
        card = add_player_program(zarakuri_env, "pawn", 0 if col < 2 else 1, col)
        card.runtime["effects_removed"] = True
    deal_damage(zarakuri_env.state, None, boss, 5, "TRUE")
    assert boss.hp == boss.max_hp - 5


def test_blue_ghost_disruptor_plus_and_miasma(catalog):
    ghost_env = make_env(catalog, [spawn("e022_Blue_ghst", 0, 0, 99)])
    source = add_player_program(ghost_env, "pawn", 0, 0)
    ghost = enemies(ghost_env)[0]
    old_position = (source.row, source.col)
    deal_damage(ghost_env.state, source, ghost, 1, "PHYSICAL")
    assert (source.row, source.col) != old_position

    disruptor_env = make_env(catalog, [spawn("e027_Disruptor_sc__plus", 0, 0, 99)])
    source = add_player_program(disruptor_env, "pawn", 0, 0)
    disruptor = enemies(disruptor_env)[0]
    before = len(disruptor_env.state.deck)
    deal_damage(disruptor_env.state, source, disruptor, 1, "PHYSICAL")
    assert len(disruptor_env.state.deck) == before - 1

    miasma_env = make_env(
        catalog,
        [spawn("e032_Miasma_ex", 0, 0), spawn("e003_Sentry_sc", 1, 1, 99)],
    )
    miasma = miasma_env.state.enemy_board[0][0]
    dealt = deal_damage(miasma_env.state, None, miasma, 3, "TRUE")
    assert dealt == 1  # Two distinct allied enemy names reduce damage by 2.


def test_trance_predator_and_guillotine_triggers(catalog):
    trance_env = make_env(catalog, [spawn("e035_Trance_ex")])
    trance = enemies(trance_env)[0]
    before_hp = trance_env.state.player_hp
    resolve_enemy_manual(trance_env.state, trance, trance_env._next_id)
    assert trance_env.state.player_hp == before_hp - 1

    predator_env = make_env(catalog, [spawn("e036_Predator_sc", 1, 4, 99)])
    damaged = add_player_program(predator_env, "rook", 1, 1)
    damaged.hp = 3
    predator = enemies(predator_env)[0]
    move_program(predator_env.state, damaged, 0, 2)
    resolve_enemy_reactions(predator_env.state, predator_env._next_id)
    assert predator.col == 2

    guillotine_env = make_env(catalog, [spawn("e037_Guillotine_ex", 0, 4, 99)])
    players = []
    for row, col in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1)):
        players.append(add_player_program(guillotine_env, "rook", row, col))
    from checkmate_sim.enemy_effects import on_player_effect_triggered
    on_player_effect_triggered(guillotine_env.state, players[0])
    assert all(program.hp == 2 for program in players)


@pytest.mark.parametrize(
    "enemy_id",
    [
        "e045_Zlob_z",
        "e049_Zandle_z",
        "e053_Zpike_z",
        "e062_ShadowSabre",
        "e064_Zira_z_fall_final",
        "e068_Energy_dark",
        "e070_Katana_dark",
        "e072_Kunai_dark",
        "e075_BlackThorns",
        "e077_Thorn",
        "e079_Soldier_",
        "e081_Soldier_",
        "e084_Curse",
        "e086_SpiritEmber",
    ],
)
def test_volatile_enemy_variants_leave_to_void(catalog, enemy_id):
    env = make_env(catalog, [spawn(enemy_id)])
    enemy = enemies(env)[0]
    deal_damage(env.state, None, enemy, 999, "TRUE")
    process_deaths(env.state, env._next_id)
    assert not enemies(env)
    assert env.state.runtime["enemy_zones"]["void"][-1]["def_id"] == enemy_id


@pytest.mark.parametrize("enemy_id", ["e048_Zcythe_z", "e101_Zcythe_z_"])
def test_zcythe_variants_enter_trash_and_buff_allies(catalog, enemy_id):
    env = make_env(
        catalog,
        [spawn(enemy_id, 0, 0), spawn("e003_Sentry_sc", 1, 1, 99)],
    )
    zcythe = env.state.enemy_board[0][0]
    ally = env.state.enemy_board[1][1]
    deal_damage(env.state, None, zcythe, 999, "TRUE")
    process_deaths(env.state, env._next_id)
    assert env.state.runtime["enemy_zones"]["trash"][-1]["def_id"] == enemy_id
    assert ally.atk == 11


def test_zyrite_and_zlime_boss_manual_cycles(catalog):
    zyrite_env = make_env(catalog, [spawn("e042_Zyrite_z")])
    boss = enemies(zyrite_env)[0]
    resolve_enemy_manual(zyrite_env.state, boss, zyrite_env._next_id)
    assert sum(card.def_id == "e043_ZyriteFragment_z" for card in enemies(zyrite_env)) == 2
    target = add_player_program(zyrite_env, "rook", 0, 0)
    resolve_enemy_manual(zyrite_env.state, boss, zyrite_env._next_id)
    assert target.hp == 3

    zlime_env = make_env(catalog, [spawn("e044_Zlime_z", 0, 0)])
    boss = enemies(zlime_env)[0]
    deal_damage(zlime_env.state, None, boss, 4, "TRUE")
    summoned = [card for card in enemies(zlime_env) if card.def_id == "e045_Zlob_z"]
    assert len(summoned) == 1
    assert summoned[0].hp == 4


def test_zarakuri_zeaper_and_arm_boss_manuals(catalog):
    zarakuri_env = make_env(catalog, [spawn("e046_Zarakuri_z")])
    effectless = add_player_program(zarakuri_env, "pawn", 0, 0)
    effectless.runtime["effects_removed"] = True
    boss = enemies(zarakuri_env)[0]
    hp_before = zarakuri_env.state.player_hp
    resolve_enemy_manual(zarakuri_env.state, boss, zarakuri_env._next_id)
    process_deaths(zarakuri_env.state, zarakuri_env._next_id)
    assert zarakuri_env.state.player_hp == hp_before - 2
    assert sum(card.def_id == "e015_Blue_virus" for card in enemies(zarakuri_env)) == 3

    zeaper_env = make_env(catalog, [spawn("e047_Zeaper_z", 0, 0)])
    target = add_player_program(zeaper_env, "rook", 0, 0)
    boss = enemies(zeaper_env)[0]
    resolve_enemy_manual(zeaper_env.state, boss, zeaper_env._next_id)
    assert any(card.def_id == "e048_Zcythe_z" for card in enemies(zeaper_env))
    assert target.hp == 1  # Three attacks, each capped to 1.

    right_env = make_env(catalog, [spawn("e051_ZightArm_z", 0, 0)])
    target = add_player_program(right_env, "rook", 0, 0)
    arm = enemies(right_env)[0]
    resolve_enemy_manual(right_env.state, arm, right_env._next_id)
    assert target.hp == 3
    assert sum(card.def_id == "e053_Zpike_z" for card in enemies(right_env)) == 2

    left_env = make_env(
        catalog,
        [spawn("e052_ZeftArm_z", 0, 2)],
        deck=["pawn"] * 10,
        hand=3,
    )
    arm = enemies(left_env)[0]
    old_hand = {card.instance_id for card in left_env.state.hand}
    resolve_enemy_manual(left_env.state, arm, left_env._next_id)
    assert old_hand.isdisjoint(card.instance_id for card in left_env.state.hand)
    assert left_env.state.player_board[0][2].def_id == "e054_Zingularity_z"


def test_zira_fall_forms_and_corruption(catalog):
    first_env = make_env(catalog, [spawn("e058_Zira_z_fall_first", 0, 0)])
    boss = enemies(first_env)[0]
    old_position = (boss.row, boss.col)
    deal_damage(first_env.state, None, boss, 1, "TRUE")
    assert (boss.row, boss.col) != old_position
    assert any(card.def_id == "e059_Afterimage" for card in enemies(first_env))

    second_env = make_env(catalog, [spawn("e060_Zira_z_fall_second", 0, 0)])
    boss = enemies(second_env)[0]
    target = add_player_program(second_env, "rook", 0, 0)
    deal_damage(second_env.state, None, boss, 1, "TRUE")
    assert boss.runtime["counter"] == 1
    assert boss.runtime["suspend_turns"] == 3
    resolve_enemy_reactions(second_env.state, second_env._next_id)
    assert target.hp == 3

    third_env = make_env(catalog, [spawn("e061_Zira_z_fall_third", 0, 0)])
    boss = enemies(third_env)[0]
    resolve_enemy_manual(third_env.state, boss, third_env._next_id)
    assert sum(card.def_id == "e062_ShadowSabre" for card in enemies(third_env)) == 3
    assert any(
        card and card.def_id == "e063_Corruption"
        for row in third_env.state.player_board
        for card in row
    )

    corruption_env = make_env(catalog, [spawn("e063_Corruption", 0, 0)])
    corruption = enemies(corruption_env)[0]
    hp_before = corruption_env.state.player_hp
    deal_damage(corruption_env.state, None, corruption, 99, "TRUE")
    process_deaths(corruption_env.state, corruption_env._next_id)
    assert corruption_env.state.player_hp == hp_before - 2


def test_plasma_demeter_and_persephone_manuals(catalog):
    plasma_env = make_env(
        catalog,
        [spawn("e067_Plasma_dark")],
        deck=["pawn"] * 10,
        hand=3,
    )
    boss = enemies(plasma_env)[0]
    resolve_enemy_manual(plasma_env.state, boss, plasma_env._next_id)
    assert sum(card.def_id == "e068_Energy_dark" for card in enemies(plasma_env)) == 3
    assert all(card.runtime.get("hand_hp") == 1 for card in plasma_env.state.hand)
    target = add_player_program(plasma_env, "rook", 0, 0)
    boss.runtime["counter"] = 3
    resolve_enemy_manual(plasma_env.state, boss, plasma_env._next_id)
    assert target.hp == 1

    demeter_env = make_env(catalog, [spawn("e074_Demeter_dark")])
    boss = enemies(demeter_env)[0]
    target = add_player_program(demeter_env, "rook", 0, 0)
    resolve_enemy_manual(demeter_env.state, boss, demeter_env._next_id)
    thorn = next(card for card in enemies(demeter_env) if card.def_id == "e075_BlackThorns")
    assert thorn.hp >= 1
    assert target.hp == 3
    assert boss.runtime["counter"] == 3

    persephone_env = make_env(catalog, [spawn("e076_Persephone_dark")])
    boss = enemies(persephone_env)[0]
    old_atk = boss.atk
    resolve_enemy_manual(persephone_env.state, boss, persephone_env._next_id)
    thorns = [card for card in enemies(persephone_env) if card.def_id == "e077_Thorn"]
    assert len(thorns) == old_atk
    assert all(card.hp == old_atk for card in thorns)
    assert boss.atk == old_atk + 1

    # Persephone.dark attack trigger: "VOID all other EXPOSED cards on your opponent's field."
    # Attacked target (1,2), covered back-row (0,2), and covered (0,3) MUST survive;
    # only other exposed units like (1,3) are voided!
    from checkmate_sim.enemy_effects import attack_front

    p_atk_env = make_env(catalog, [spawn("e076_Persephone_dark", row=1, col=2)])
    front_rook = add_player_program(p_atk_env, "rook", 1, 2)
    back_rook = add_player_program(p_atk_env, "rook", 0, 2)
    exposed_pawn = add_player_program(p_atk_env, "pawn", 1, 3)
    covered_pawn = add_player_program(p_atk_env, "pawn", 0, 3)
    p_boss = enemies(p_atk_env)[0]
    attack_front(p_atk_env.state, p_boss)
    assert p_atk_env.state.player_board[1][2] is front_rook
    assert p_atk_env.state.player_board[0][2] is back_rook
    assert p_atk_env.state.player_board[0][3] is covered_pawn
    assert p_atk_env.state.player_board[1][3] is None
    assert any(c.instance_id == exposed_pawn.instance_id for c in p_atk_env.state.void)


def test_lorado_amaterasu_and_decima_manuals(catalog):
    lorado_env = make_env(catalog, [spawn("e078_Lorado_dark")])
    add_player_program(lorado_env, "rook", 0, 0)
    add_player_program(lorado_env, "pawn", 1, 1)
    boss = enemies(lorado_env)[0]
    resolve_enemy_manual(lorado_env.state, boss, lorado_env._next_id)
    soldiers = [
        card
        for card in enemies(lorado_env)
        if card.def_id in {"e079_Soldier_", "e080_Soldier_", "e081_Soldier_"}
    ]
    assert len(soldiers) == 2

    amaterasu_env = make_env(
        catalog,
        [
            spawn("e085_Amaterasu_dark", 0, 0),
            spawn("e086_SpiritEmber", 1, 1, 99),
        ],
    )
    boss = amaterasu_env.state.enemy_board[0][0]
    target = add_player_program(amaterasu_env, "rook", 0, 0)
    hp_before = amaterasu_env.state.player_hp
    resolve_enemy_manual(amaterasu_env.state, boss, amaterasu_env._next_id)
    process_deaths(amaterasu_env.state, amaterasu_env._next_id)
    assert amaterasu_env.state.player_hp == hp_before - 2
    assert sum(card.def_id == "e086_SpiritEmber" for card in enemies(amaterasu_env)) == 3
    assert target.hp == 3

    decima_env = make_env(
        catalog,
        [spawn("e089_Decima_dark", 0, 0), spawn("e093_DarkPower", 1, 1)],
    )
    dark_power = decima_env.state.enemy_board[1][1]
    deal_damage(decima_env.state, None, dark_power, 99, "TRUE")
    process_deaths(decima_env.state, decima_env._next_id)
    boss = decima_env.state.enemy_board[0][0]
    resolve_enemy_manual(decima_env.state, boss, decima_env._next_id)
    assert any(card.def_id == "e093_DarkPower" for card in enemies(decima_env))
    trash_defs = [item["def_id"] for item in decima_env.state.runtime["enemy_zones"]["trash"]]
    assert all(
        spell in trash_defs
        for spell in ("e090_Ignis_dark", "e091_Gravitas_dark", "e092_Creo_dark")
    )


def test_plus_boss_manuals_and_attack_movers(catalog):
    zyrite_env = make_env(catalog, [spawn("e094_Zyrite_z_")])
    boss = enemies(zyrite_env)[0]
    boss.runtime["counter"] = 2
    resolve_enemy_manual(zyrite_env.state, boss, zyrite_env._next_id)
    fragments = [
        card for card in enemies(zyrite_env) if card.def_id == "e095_ZyriteFragment_z_"
    ]
    assert len(fragments) == 2
    assert all(card.max_hp == 4 for card in fragments)

    zlime_env = make_env(catalog, [spawn("e096_Zlime_z_")])
    boss = enemies(zlime_env)[0]
    resolve_enemy_manual(zlime_env.state, boss, zlime_env._next_id)
    minions = [card for card in enemies(zlime_env) if card.def_id == "e097_Zlob_z_"]
    assert len(minions) == 8
    assert all(card.hp == 18 for card in minions)

    for mover_id in ("e101_Zcythe_z_", "e102_Zagger_z_"):
        env = make_env(catalog, [spawn(mover_id, 1, 4, 99)])
        attacker = add_player_program(env, "rook", 0, 0)
        target = env.state.enemy_board[1][4]
        attack_target(env.state, attacker, target, "FRONT")
        assert (target.row, target.col) != (1, 4)


def test_soul_trash_loss_is_explicit(catalog):
    env = make_env(catalog, [spawn("e100_Zeaper_z_", 0, 0)])
    boss = enemies(env)[0]
    resolve_enemy_manual(env.state, boss, env._next_id)
    process_deaths(env.state, env._next_id)
    assert env.state.terminal
    assert env.state.result == "LOSE"


def test_bow_manual_uses_six_damage_and_soul_trash_causes_loss(catalog):
    bow_env = make_env(catalog, [spawn("e071_Bow_dark", 0, 0)])
    target = add_player_program(bow_env, "rook", 0, 0)
    bow = enemies(bow_env)[0]
    resolve_enemy_manual(bow_env.state, bow, bow_env._next_id)
    assert target.hp == 3  # Six physical damage is capped by active Rook.

    soul_env = make_env(catalog, [spawn("e103_Soul", 0, 0)])
    soul = enemies(soul_env)[0]
    soul.owner = "PLAYER"
    soul.runtime["hostile_on_player_board"] = True
    soul_env.state.enemy_board[0][0] = None
    soul_env.state.player_board[0][0] = soul
    deal_damage(soul_env.state, None, soul, 1, "TRUE")
    process_deaths(soul_env.state, soul_env._next_id)
    assert soul_env.state.terminal
    assert soul_env.state.result == "LOSE"


def test_game_analysis_aligned_decima_griffin_moonlight_and_black_virus(catalog):
    from checkmate_sim.enemy_effects import attack_front
    from checkmate_sim.resolver import remove_executed_program

    # 1. Griffin.dark push-back (bossB6_1): row 1 (front) -> row 0 (back); row 0 (back) -> deck
    g_env = make_env(catalog, [spawn("e082_Griffin_dark", 1, 2)])
    front_rook = add_player_program(g_env, "rook", 1, 2)
    back_pawn = add_player_program(g_env, "pawn", 0, 2)
    g_boss = enemies(g_env)[0]
    resolve_enemy_manual(g_env.state, g_boss, g_env._next_id)
    assert g_env.state.player_board[0][2] is front_rook
    assert front_rook.row == 0
    assert g_env.state.player_board[1][2] is None
    assert any(
        c.instance_id == back_pawn.instance_id
        for c in g_env.state.deck + g_env.state.hand
    )

    # 2. Decima.dark attack (bossB10_2): DECOMPILE (send to TRASH, not VOID) all OTHER cards on field
    d_env = make_env(
        catalog,
        [spawn("e089_Decima_dark", 0, 2), spawn("e093_DarkPower", 1, 2)],
        deck=["pawn"] * 5,
        hand=3,
    )
    d_rook = add_player_program(d_env, "rook", 1, 2)
    d_boss = d_env.state.enemy_board[0][2]
    attack_front(d_env.state, d_boss)
    assert d_env.state.player_board[1][2] is None
    assert any(c.instance_id == d_rook.instance_id for c in d_env.state.trash)
    assert not any(c.instance_id == d_rook.instance_id for c in d_env.state.void)
    assert d_env.state.enemy_board[1][2] is None
    assert d_env.state.enemy_board[0][2] is d_boss

    # 3. Moonlight (bossB9_minion_1): VOID only the other card damaged/damaging, NOT whole board
    m_env = make_env(catalog, [spawn("e088_Moonlight", 1, 2)])
    hit_rook = add_player_program(m_env, "rook", 1, 2)
    other_rook = add_player_program(m_env, "rook", 1, 4)
    moon = enemies(m_env)[0]
    attack_front(m_env.state, moon)
    assert m_env.state.player_board[1][2] is None
    assert any(c.instance_id == hit_rook.instance_id for c in m_env.state.void)
    assert m_env.state.player_board[1][4] is other_rook

    # 4. Transformed Black.virus (shared.volatile): VOID on leaving field (EXECUTE_ROW) instead of clogging TRASH
    bv_env = make_env(catalog, [spawn("e028_Black_virus", 1, 2, None)])
    bv_pawn = add_player_program(bv_env, "pawn", 1, 2)
    bv_enemy = enemies(bv_env)[0]
    attack_target(bv_env.state, bv_pawn, bv_enemy, "FRONT")
    assert bv_pawn.def_id == "e028_Black_virus"
    assert "VOLATILE" in bv_pawn.tags
    remove_executed_program(bv_env.state, bv_pawn)
    assert any(c.instance_id == bv_pawn.instance_id for c in bv_env.state.void)
    assert not any(c.instance_id == bv_pawn.instance_id for c in bv_env.state.trash)


def test_execute_row_black_virus_does_not_transform_attacker(catalog):
    # game_analysis EXECUTE_ROW order removes the attacking card before pending
    # resolves; Black.virus's trigger sees its damaging card off-field.
    env = make_env(catalog, [spawn("e028_Black_virus", 1, 2, None)])
    pawn = add_player_program(env, "pawn", 1, 2)
    _, result = env.step({"type": "EXECUTE_ROW", "params": {"row": 1}})
    assert result.legal
    assert env.state.terminal and env.state.result == "WIN"
    assert not any(c.instance_id == pawn.instance_id for c in env.state.void)
    assert any(c.instance_id == pawn.instance_id for c in env.state.trash)
    assert not any(
        program is not None and program.def_id == "e028_Black_virus"
        for row in env.state.player_board
        for program in row
    )


def test_moonlight_only_voids_the_interacting_card(catalog):
    # bossB9_minion_1: "If this card damages or is damaged by another card,
    # VOID that other card. This card must be on the field to resolve this effect."
    env = make_env(catalog, [spawn("e088_Moonlight", 1, 2)])
    attacker = add_player_program(env, "pawn", 1, 2)
    bystander = add_player_program(env, "pawn", 1, 4)
    moon = enemies(env)[0]
    attack_target(env.state, attacker, moon, "FRONT")
    assert any(c.instance_id == attacker.instance_id for c in env.state.void)
    assert env.state.player_board[1][4] is bystander
    assert moon.hp > 0
    # A lethal hit destroys Moonlight; it is no longer on the field to resolve.
    killer_env = make_env(catalog, [spawn("e088_Moonlight", 1, 2)])
    killer = add_player_program(killer_env, "knight", 1, 2)
    bystander2 = add_player_program(killer_env, "pawn", 1, 4)
    attack_target(killer_env.state, killer, enemies(killer_env)[0], "FRONT")
    assert not any(c.instance_id == killer.instance_id for c in killer_env.state.void)
    assert killer_env.state.player_board[1][4] is bystander2
