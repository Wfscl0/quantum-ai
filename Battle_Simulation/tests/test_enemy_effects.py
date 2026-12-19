from pathlib import Path

import pytest

from checkmate_sim import CardInstance, CheckmateBattleEnv, load_enemy_csv
from checkmate_sim.enemy_effects import resolve_enemy_manual, resolve_enemy_reactions
from checkmate_sim.resolver import deal_damage, process_deaths
from tests.conftest import add_hand_card, add_player_program


CSV_PATH = (
    Path(__file__).resolve().parents[2]
    / "enemy_data"
    / "quantum_protocol_enemy_cards_sim.csv"
)


@pytest.fixture(scope="module")
def enemy_catalog():
    return load_enemy_csv(CSV_PATH).runtime_definitions()


def make_enemy_env(enemy_catalog, enemy_id, countdown=None):
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 100,
            "deck": "CHECKMATE_DEFAULT",
            "enemy_catalog": enemy_catalog,
            "waves": [
                {
                    "id": "effects",
                    "spawns": [
                        {
                            "enemy_id": enemy_id,
                            "row": 0,
                            "col": 0,
                            "countdown_override": countdown,
                        }
                    ],
                }
            ],
        },
        seed=77,
        config={"alert_enabled": False},
    )
    return env


def test_sentry2_counterattacks_when_damaged(enemy_catalog):
    env = make_enemy_env(enemy_catalog, "e004_Sentry2_sc", 99)
    pawn = add_player_program(env, "pawn", 0, 0)
    enemy = env.state.enemy_board[0][0]

    deal_damage(env.state, pawn, enemy, 1, "PHYSICAL")

    assert pawn.hp == 2
    resolve_enemy_reactions(env.state, env._next_id)
    assert pawn.hp == 1


def test_interceptor_attacks_when_itself_or_ally_is_damaged(enemy_catalog):
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 20,
            "deck": "CHECKMATE_DEFAULT",
            "enemy_catalog": enemy_catalog,
            "waves": [
                {
                    "id": "interceptor",
                    "spawns": [
                        {
                            "enemy_id": "e015_Blue_virus",
                            "row": 0,
                            "col": 2,
                            "countdown_override": 99,
                        },
                        {
                            "enemy_id": "e020_Interceptor_sc",
                            "row": 1,
                            "col": 2,
                            "countdown_override": None,
                        },
                    ],
                }
            ],
        },
        seed=1,
        config={"alert_enabled": False},
    )
    rook = add_player_program(env, "rook", 1, 2)
    pawn = add_player_program(env, "pawn", 0, 2)
    virus = env.state.enemy_board[0][2]
    interceptor = env.state.enemy_board[1][2]

    deal_damage(env.state, pawn, virus, 1, "PHYSICAL")
    assert (rook.hp, rook.atk) == (4, 0)
    resolve_enemy_reactions(env.state, env._next_id)
    assert (rook.hp, rook.atk) == (3, 1)

    deal_damage(env.state, rook, interceptor, 1, "PHYSICAL")
    assert (rook.hp, rook.atk) == (3, 1)
    resolve_enemy_reactions(env.state, env._next_id)
    # Interceptor's UNIQUE trigger already fired this turn: no second attack.
    assert (rook.hp, rook.atk) == (3, 1)

    env.state.turn_index += 1
    deal_damage(env.state, rook, interceptor, 1, "PHYSICAL")
    resolve_enemy_reactions(env.state, env._next_id)
    assert (rook.hp, rook.atk) == (2, 2)


def test_rook_pierces_same_column_and_blue_virus_removes_effects(enemy_catalog):
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 20,
            "deck": "CHECKMATE_DEFAULT",
            "enemy_catalog": enemy_catalog,
            "waves": [
                {
                    "id": "rook_piercing",
                    "spawns": [
                        {
                            "enemy_id": "e015_Blue_virus",
                            "row": 0,
                            "col": 2,
                            "countdown_override": 99,
                        },
                        {
                            "enemy_id": "e020_Interceptor_sc",
                            "row": 1,
                            "col": 2,
                            "countdown_override": None,
                        },
                    ],
                }
            ],
        },
        seed=1,
        config={"alert_enabled": False},
    )
    rook = add_player_program(env, "rook", 1, 2)
    rook.atk = 2
    interceptor = env.state.enemy_board[1][2]
    virus = env.state.enemy_board[0][2]

    from checkmate_sim.resolver import attack_target
    attack_target(env.state, rook, interceptor, "FRONT_PIERCING")

    assert interceptor.hp == 2
    assert virus.hp <= 0
    assert rook.runtime["effects_removed"]
    assert rook.hp == 4
    resolve_enemy_reactions(env.state, env._next_id)
    # Interceptor's reaction is UNIQUE: one reaction for the whole piercing attack.
    assert rook.hp == 3
    assert rook.atk == 2


def test_railgun_and_disruptor_damage_triggers(enemy_catalog):
    rail = make_enemy_env(enemy_catalog, "e018_RailGun_sc", 99)
    pawn = add_player_program(rail, "pawn", 0, 0)
    enemy = rail.state.enemy_board[0][0]
    deal_damage(rail.state, pawn, enemy, 1, "PHYSICAL")
    assert enemy.atk == 5

    disruptor = make_enemy_env(enemy_catalog, "e026_Disruptor_sc", 99)
    pawn = add_player_program(disruptor, "pawn", 0, 0)
    enemy = disruptor.state.enemy_board[0][0]
    before_deck = len(disruptor.state.deck)
    deal_damage(disruptor.state, pawn, enemy, 1, "PHYSICAL")
    assert len(disruptor.state.deck) == before_deck - 1
    assert len(disruptor.state.trash) == 1


def test_mine_death_damages_both_boards(enemy_catalog):
    env = make_enemy_env(enemy_catalog, "e017_Mine_sc", None)
    rook = add_player_program(env, "rook", 0, 0)
    mine = env.state.enemy_board[0][0]
    deal_damage(env.state, rook, mine, 10, "TRUE")
    process_deaths(env.state, env._next_id)

    assert rook.hp == 3
    assert env.state.runtime["enemy_zones"]["trash"][0]["def_id"] == "e017_Mine_sc"


def test_virus_removes_effects_and_red_virus_checks_no_effect(enemy_catalog):
    env = make_enemy_env(enemy_catalog, "e015_Blue_virus", 99)
    pawn = add_player_program(env, "pawn", 0, 0)
    virus = env.state.enemy_board[0][0]
    deal_damage(env.state, pawn, virus, 1, "PHYSICAL")
    assert pawn.runtime["effects_removed"]

    red = make_enemy_env(enemy_catalog, "e016_Red_virus", 1)
    pawn = add_player_program(red, "pawn", 0, 0)
    pawn.runtime["effects_removed"] = True
    red.step({"type": "PASS", "params": {}})
    assert pawn.hp <= 0


def test_volatile_minion_goes_to_enemy_void(enemy_catalog):
    env = make_enemy_env(enemy_catalog, "e043_ZyriteFragment_z", 99)
    pawn = add_player_program(env, "pawn", 0, 0)
    enemy = env.state.enemy_board[0][0]
    deal_damage(env.state, pawn, enemy, 99, "TRUE")
    deal_damage(env.state, pawn, enemy, 99, "TRUE")
    process_deaths(env.state, env._next_id)

    assert not env.state.runtime["enemy_zones"]["trash"]
    assert env.state.runtime["enemy_zones"]["void"][0]["def_id"] == enemy.def_id


def test_scripted_manual_for_no_countdown_boss(enemy_catalog):
    env = make_enemy_env(enemy_catalog, "e069_MasterKobo_dark", None)
    boss = env.state.enemy_board[0][0]

    env.trigger_enemy_manual(boss.instance_id)

    assert len([x for row in env.state.enemy_board for x in row if x]) == 3
    assert boss.runtime["counter"] == 5


def test_reprogram_hook_only_notifies_enemy(enemy_catalog):
    env = make_enemy_env(enemy_catalog, "e050_Zirus_z", None)
    enemy = env.state.enemy_board[0][0]
    env.notify_reprogram_used()
    assert enemy.atk == 2


def test_countdown_enemy_uses_manual_effect(enemy_catalog):
    env = make_enemy_env(enemy_catalog, "e030_Pathogen_mw", 1)
    rook = add_player_program(env, "rook", 0, 0)

    env.step({"type": "PASS", "params": {}})

    assert rook.hp == 3


def test_enemy_discarded_king_can_spend_one_time_to_return_and_draw(
    enemy_catalog,
):
    env = make_enemy_env(enemy_catalog, "e052_ZeftArm_z", None)
    state = env.state
    king = next(
        card for card in state.hand + state.deck if card.def_id == "king"
    )
    if king in state.hand:
        state.hand.remove(king)
    else:
        state.deck.remove(king)
    for card in state.hand:
        card.zone = "DECK"
    state.deck.extend(state.hand)
    state.hand.clear()
    king.zone = "HAND"
    state.hand.extend(
        [king, CardInstance("discard-companion", "pawn", "HAND")]
    )

    enemy = state.enemy_board[0][0]
    env.trigger_enemy_manual(enemy.instance_id)
    assert king in state.trash

    turn_before = state.turn_index
    draw_count_before = state.runtime["total_cards_drawn"]
    _, result = env.step(
        {
            "type": "MANUAL_EFFECT_FROM_TRASH",
            "params": {"card_instance_id": king.instance_id},
        }
    )

    assert result.legal
    assert state.turn_index == turn_before + 1
    assert state.runtime["total_cards_drawn"] == draw_count_before + 1
    assert king not in state.trash
    assert king in state.deck or king in state.hand


def test_observer_voids_matching_player_cards(enemy_catalog):
    env = make_enemy_env(enemy_catalog, "e038_Observer_sc", None)
    add_player_program(env, "pawn", 0, 0)
    assert any(card.def_id == "pawn" for card in env.state.hand + env.state.deck)

    source = env.state.player_board[0][0]
    from checkmate_sim.enemy_effects import on_player_effect_triggered
    on_player_effect_triggered(env.state, source)

    # game_analysis card text: VOID all OTHER copies with the same name; the
    # card that triggered the effect is explicitly excluded.
    assert all(card.def_id != "pawn" for card in env.state.hand + env.state.deck)
    assert env.state.player_board[0][0] is source
    assert any(card.def_id == "pawn" for card in env.state.void)
    assert not any(card.instance_id == source.instance_id for card in env.state.void)


def test_zira_first_form_transforms_instead_of_leaving_board(enemy_catalog):
    env = make_enemy_env(enemy_catalog, "e055_Zira_z_collision_first", None)
    enemy = env.state.enemy_board[0][0]
    deal_damage(env.state, None, enemy, 999, "TRUE")
    process_deaths(env.state, env._next_id)

    transformed = env.state.enemy_board[0][0]
    assert transformed is not None
    assert transformed.def_id == "e057_Zira_z_collision_second"
    assert transformed.instance_id == enemy.instance_id


def test_soul_sent_from_player_board_to_trash_loses(enemy_catalog):
    env = make_enemy_env(enemy_catalog, "e100_Zeaper_z_", None)
    boss = env.state.enemy_board[0][0]
    env.trigger_enemy_manual(boss.instance_id)

    assert env.state.terminal
    assert env.state.result == "LOSE"


def test_random_enemy_effect_is_clone_deterministic(enemy_catalog):
    env = make_enemy_env(enemy_catalog, "e021_Red_ghst", 99)
    original = env.clone()
    left_enemy = env.state.enemy_board[0][0]
    right_enemy = original.state.enemy_board[0][0]

    deal_damage(env.state, None, left_enemy, 1, "MAGIC")
    deal_damage(original.state, None, right_enemy, 1, "MAGIC")

    assert (left_enemy.row, left_enemy.col) == (right_enemy.row, right_enemy.col)
    assert env.state.rng_state == original.state.rng_state


def test_venom_enters_player_deck_can_be_played_and_execute_damages_life(
    enemy_catalog,
):
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 20,
            "deck": ["pawn", "pawn"],
            "enemy_catalog": enemy_catalog,
            "waves": [
                {
                    "id": "black_virus_venom",
                    "spawns": [
                        {
                            "enemy_id": "e028_Black_virus",
                            "row": 0,
                            "col": 2,
                            "countdown_override": None,
                        },
                        {
                            "enemy_id": "e034_Venom_mw",
                            "row": 1,
                            "col": 4,
                            "countdown_override": None,
                        },
                    ],
                },
                {
                    "id": "continuation",
                    "spawns": [
                        {
                            "enemy_id": "e007_StageMark",
                            "row": 1,
                            "col": 4,
                            "countdown_override": None,
                        }
                    ],
                },
            ],
        },
        seed=0,
        config={"starting_hand_size": 2, "alert_enabled": False},
    )

    env.step(
        {
            "type": "PLAY_CARD",
            "params": {"hand_index": 0, "row": 0, "col": 2},
        }
    )
    pawn_a = env.state.player_board[0][2]
    black_virus = env.state.enemy_board[0][2]
    env.step(
        {
            "type": "NORMAL_ATTACK",
            "params": {
                "source_id": pawn_a.instance_id,
                "target_id": black_virus.instance_id,
            },
        }
    )
    transformed = env.state.player_board[0][2]
    assert transformed.def_id == "e028_Black_virus"
    env.state.ability_charge = 5
    assert env.get_legal_actions()
    env.state.ability_charge = 0

    env.step(
        {
            "type": "PLAY_CARD",
            "params": {"hand_index": 0, "row": 1, "col": 4},
        }
    )
    pawn_b = env.state.player_board[1][4]
    venom = env.state.enemy_board[1][4]
    env.step(
        {
            "type": "NORMAL_ATTACK",
            "params": {
                "source_id": pawn_b.instance_id,
                "target_id": venom.instance_id,
            },
        }
    )
    assert env.state.deck[-1].def_id == "e034_Venom_mw"

    while not any(
        card.def_id == "e034_Venom_mw" for card in env.state.hand
    ):
        if int(env.state.runtime.get("turn_draw_countdown", 0)) > 0:
            env.step({"type": "PASS", "params": {}})
        else:
            env.step({"type": "TURN_DRAW", "params": {}})
    venom_index = next(
        index
        for index, card in enumerate(env.state.hand)
        if card.def_id == "e034_Venom_mw"
    )
    play_obs, play_result = env.step(
        {
            "type": "PLAY_CARD",
            "params": {"hand_index": venom_index, "row": 0, "col": 0},
        }
    )
    assert play_result.legal
    assert play_obs["player_board"][0][0]["def_id"] == "e034_Venom_mw"

    _, execute_result = env.step(
        {"type": "EXECUTE_ROW", "params": {"row": 0}}
    )
    assert execute_result.legal
    assert env.state.player_hp == 18
    assert env.state.player_board[0][0] is None
    assert env.state.player_board[0][2] is None
    assert env.state.ability_charge == 1


def test_all_csv_manual_effects_can_be_resolved(enemy_catalog):
    manual_ids = [
        enemy_id
        for enemy_id, definition in enemy_catalog.items()
        if "manual" in definition["metadata"]["effect_types"]
    ]
    assert len(manual_ids) == 46

    for enemy_id in manual_ids:
        env = make_enemy_env(enemy_catalog, enemy_id, None)
        enemy = env.state.enemy_board[0][0]
        add_player_program(env, "rook", 0, 0)
        resolve_enemy_manual(env.state, enemy, env._next_id)
        process_deaths(env.state, env._next_id)
