from checkmate_sim.resolver import enemy_programs
from tests.conftest import add_player_program


def test_checkmate_doubles_damage_and_stays_on_board(env):
    pawn = add_player_program(env, "pawn", 1, 1)
    enemy = env.state.enemy_board[0][2]
    enemy.row = 0
    enemy.col = 2
    env.state.enemy_board[0][2] = None
    env.state.enemy_board[0][2] = enemy
    # Pawn row 1 may diagonally target enemy row 0, col 2.
    env.state.ability_charge = 5
    action = {
        "type": "PLAY_CHECKMATE",
        "params": {
            "row": 0,
            "col": 0,
            "manual_targets": {pawn.instance_id: enemy.instance_id},
        },
    }
    before_hp = enemy.hp
    _, result = env.step(action)
    assert result.legal
    assert enemy.hp == before_hp - 2
    assert env.state.ability_charge == 0
    checkmate = env.state.player_board[0][0]
    assert checkmate is not None
    assert (checkmate.def_id, checkmate.atk, checkmate.hp) == (
        "checkmate",
        0,
        1,
    )
    assert not any(card.def_id == "checkmate" for card in env.state.void)


def test_checkmate_is_generated_at_five_charge_without_using_draw_pile(env):
    env.state.ability_charge = 5
    hand_before = [card.instance_id for card in env.state.hand]
    deck_before = [card.instance_id for card in env.state.deck]
    actions = env.get_legal_actions()
    checkmate_action = next(
        action
        for action in actions
        if action["type"] == "PLAY_CHECKMATE"
    )

    _, result = env.step(checkmate_action)

    assert result.legal
    assert [card.instance_id for card in env.state.hand] == hand_before
    assert [card.instance_id for card in env.state.deck] == deck_before
    assert env.state.ability_charge == 0
    assert any(
        program is not None and program.def_id == "checkmate"
        for row in env.state.player_board
        for program in row
    )


def test_checkmate_disappears_instead_of_entering_trash(env):
    env.state.ability_charge = 5
    _, result = env.step(
        {
            "type": "PLAY_CHECKMATE",
            "params": {"row": 1, "col": 0, "manual_targets": {}},
        }
    )
    assert result.legal

    _, result = env.step({"type": "EXECUTE_ROW", "params": {"row": 1}})

    assert result.legal
    assert not any(card.def_id == "checkmate" for card in env.state.trash)
    assert any(card.def_id == "checkmate" for card in env.state.void)


def test_checkmate_pawn_promotes_and_queen_init_stays_doubled(env):
    pawn = add_player_program(env, "pawn", 1, 1, {"pawn_counter": 6})
    enemy = env.state.enemy_board[0][2]
    enemy.hp = 20
    enemy.countdown = 99
    env.state.ability_charge = 5
    _, result = env.step(
        {
            "type": "PLAY_CHECKMATE",
            "params": {
                "row": 0,
                "col": 0,
                "manual_targets": {pawn.instance_id: enemy.instance_id},
            },
        }
    )
    assert result.legal
    assert pawn.def_id == "queen"
    # Pawn manual 2 + Queen INIT (Pawn + Checkmate = 2 programs) * 2 = 4.
    assert enemy.hp == 14


def test_checkmate_missing_target_is_atomic(env):
    add_player_program(env, "pawn", 1, 1)
    env.state.ability_charge = 5
    before = env.get_state_hash()
    _, result = env.step(
        {
            "type": "PLAY_CHECKMATE",
            "params": {"row": 0, "col": 0, "manual_targets": {}},
        }
    )
    assert not result.legal
    assert env.get_state_hash() == before


def test_checkmate_later_manual_fizzles_if_planned_target_dies(env):
    first = add_player_program(env, "pawn", 1, 1)
    second = add_player_program(env, "pawn", 1, 3)
    enemy = env.state.enemy_board[0][2]
    enemy.hp = 2
    env.state.ability_charge = 5
    _, result = env.step(
        {
            "type": "PLAY_CHECKMATE",
            "params": {
                "row": 0,
                "col": 0,
                "manual_targets": {
                    first.instance_id: enemy.instance_id,
                    second.instance_id: enemy.instance_id,
                },
            },
        }
    )
    assert result.legal
    assert any(log["type"] == "CHECKMATE_MANUAL_FIZZLE" for log in result.logs)


def test_checkmate_enemy_reaction_and_death_summon(env):
    queen = add_player_program(env, "queen", 1, 0)
    enemy = env.state.enemy_board[0][2]
    enemy.hp = 2
    enemy.runtime["on_death_summon"] = {
        "enemy_id": "basic_enemy",
        "row": 0,
        "col": 2,
        "countdown_override": 4,
    }
    env.state.ability_charge = 5
    _, result = env.step(
        {
            "type": "PLAY_CHECKMATE",
            "params": {"row": 0, "col": 0, "manual_targets": {}},
        }
    )
    assert result.legal
    assert len(enemy_programs(env.state)) == 1
    assert env.state.enemy_board[0][2].instance_id != enemy.instance_id
    assert enemy.runtime["on_damage_counter"] == 1


def test_checkmate_is_one_turn_and_damage_prevents_alert_gain(env):
    queen = add_player_program(env, "queen", 1, 0)
    env.state.ability_charge = 5
    env.set_alert(5)
    before_turn = env.state.turn_index
    env.step(
        {
            "type": "PLAY_CHECKMATE",
            "params": {"row": 0, "col": 0, "manual_targets": {}},
        }
    )
    assert env.state.turn_index == before_turn + 1
    assert env.state.alert.value == 3


def test_checkmate_dual_rook_pierce_then_direct_4x_and_untargeted_ally(env):
    # Front minion at (1, 2) with 2 HP covering back Boss at (0, 2) with 90 HP.
    # Two stacked 25-ATK Rooks at (0, 2) and (1, 2) + an untargeted Pawn at (1, 4).
    # Casting PLAY_CHECKMATE directly without clearing the minion first:
    # - Untargeted Pawn does NOT block PLAY_CHECKMATE.
    # - Rook@(0,2) hits front minion + pierces Boss for 2*25 = 50 (kills minion).
    # - Rook@(1,2) dynamically targets newly exposed Boss directly for 2*25 = 50 -> total 100 dmg (4x single Rook ATK) -> WIN!
    env.state.enemy_board = [[None] * 5 for _ in range(2)]
    from checkmate_sim.enemies import create_enemy

    boss = create_enemy("basic_enemy", "enemy-boss-test", 0, 2, 5)
    boss.hp = 90
    boss.max_hp = 90
    minion = create_enemy("basic_enemy", "enemy-minion-test", 1, 2, 5)
    minion.hp = 2
    minion.max_hp = 2
    env.state.enemy_board[0][2] = boss
    env.state.enemy_board[1][2] = minion

    r_back = add_player_program(env, "rook", 0, 2)
    r_front = add_player_program(env, "rook", 1, 2)
    r_back.atk = 25
    r_front.atk = 25
    add_player_program(env, "pawn", 1, 4)  # No enemy at (0, 3) -> untargeted ally

    env.state.ability_charge = 5
    cm_actions = [a for a in env.get_legal_actions() if a["type"] == "PLAY_CHECKMATE"]
    assert cm_actions, "Untargeted ally must not block PLAY_CHECKMATE"

    _, res = env.step(cm_actions[0])
    assert res.legal
    assert boss.hp == 0
    assert env.state.result == "WIN"


def test_checkmate_interactive_target_selection_dynamic_exposure_and_single_turn(env):
    from checkmate_sim.enemies import create_enemy

    # Board layout:
    # - Enemy front blocker at (1, 1) with 4 HP, covering back enemy at (0, 1) with 10 HP.
    # - Another enemy at (0, 3) with 10 HP.
    # Player board (resolved front row 1 left-to-right, then row 0 left-to-right):
    # - Rook at (1, 1) with 2 ATK -> auto-attacks (1, 1) for 2*2=4 (kills blocker!)
    #   and hits covered (0, 1) twice (piercing 4 + passive 4 = 8 -> now 4 HP & EXPOSED!).
    # - Pawn at (1, 2) -> PAUSES for manual selection between newly exposed (0, 1) and (0, 3)!
    # - Bishop at (1, 4) -> PAUSES for manual selection (can hit diagonal (0, 3))!
    env.state.enemy_board = [[None] * 5 for _ in range(2)]
    blocker = create_enemy("basic_enemy", "enemy-blocker", 1, 1, 5)
    blocker.hp = 4
    blocker.max_hp = 4
    back_enemy = create_enemy("basic_enemy", "enemy-back", 0, 1, 5)
    back_enemy.hp = 12
    back_enemy.max_hp = 12
    side_enemy = create_enemy("basic_enemy", "enemy-side", 0, 3, 5)
    side_enemy.hp = 10
    side_enemy.max_hp = 10
    env.state.enemy_board[1][1] = blocker
    env.state.enemy_board[0][1] = back_enemy
    env.state.enemy_board[0][3] = side_enemy

    rook = add_player_program(env, "rook", 1, 1)
    rook.atk = 2
    pawn = add_player_program(env, "pawn", 1, 2)
    bishop = add_player_program(env, "bishop", 1, 4)

    # Preview prompts before casting Checkmate (note back_enemy is still covered before Rook fires)
    prompts = env.get_checkmate_target_prompts()
    assert [p["source_id"] for p in prompts] == [pawn.instance_id, bishop.instance_id]
    assert prompts[0]["legal_target_ids"] == [side_enemy.instance_id]

    env.state.ability_charge = 5
    before_turn = env.state.turn_index

    obs, res = env.step(
        {"type": "PLAY_CHECKMATE", "params": {"row": 0, "col": 0, "interactive": True}}
    )
    assert res.legal
    assert env.state.turn_index == before_turn  # Turn has NOT ended while awaiting target selection
    assert env.state.ability_charge == 0
    assert blocker.hp == 0  # Rook auto-resolved first and killed front blocker
    assert back_enemy.hp == 4  # Pierced (4) + Rook passive (4) = 8 damage and now EXPOSED!

    # Pending prompt must be Pawn with BOTH newly exposed back_enemy and side_enemy selectable!
    pending = obs["pending_checkmate"]
    assert pending is not None
    assert pending["source_id"] == pawn.instance_id
    assert set(pending["legal_target_ids"]) == {back_enemy.instance_id, side_enemy.instance_id}
    assert all(a["type"] == "SELECT_CHECKMATE_TARGET" for a in env.get_legal_actions())

    # Non-selection actions must be rejected while Checkmate is pending
    _, bad = env.step({"type": "PASS", "params": {}})
    assert not bad.legal

    # Serialization / clone must preserve pending Checkmate state cleanly
    cloned = env.clone()
    assert cloned.get_pending_checkmate() == pending

    # Select newly exposed back_enemy for Pawn (deals 1 * 2 = 2 damage -> 2 HP)
    obs, res = env.select_checkmate_target(back_enemy.instance_id)
    assert res.legal
    assert back_enemy.hp == 2
    assert env.state.turn_index == before_turn  # Still paused on Bishop!

    # Next pending prompt must be Bishop targeting side_enemy
    pending2 = obs["pending_checkmate"]
    assert pending2 is not None
    assert pending2["source_id"] == bishop.instance_id
    assert pending2["legal_target_ids"] == [side_enemy.instance_id]

    # Select side_enemy for Bishop (deals 2 * 2 = 4 damage -> 6 HP) and finish Checkmate!
    obs, res = env.step(
        {
            "type": "SELECT_CHECKMATE_TARGET",
            "params": {
                "source_id": bishop.instance_id,
                "target_id": side_enemy.instance_id,
            },
        }
    )
    assert res.legal
    assert side_enemy.hp == 6
    assert obs["pending_checkmate"] is None
    assert env.get_pending_checkmate() is None
    assert env.state.runtime["inside_checkmate"] is False
    assert env.state.runtime["damage_to_enemy_multiplier"] == 1
    assert env.state.turn_index == before_turn + 1  # Whole Checkmate consumed exactly 1 turn!


def test_checkmate_interactive_config_mode_and_no_pause_without_targeted_pieces(env):
    env.state.config.checkmate_interactive_target_selection = True
    add_player_program(env, "queen", 1, 0)
    add_player_program(env, "rook", 1, 2)
    env.state.ability_charge = 5

    cm_actions = [a for a in env.get_legal_actions() if a["type"] == "PLAY_CHECKMATE"]
    # Exactly 1 action per empty cell (8 empty cells), no combinatorial target expansion!
    assert len(cm_actions) == 8
    assert all(a["params"].get("interactive") is True for a in cm_actions)

    before_turn = env.state.turn_index
    obs, res = env.step(cm_actions[0])
    assert res.legal
    # Neither Queen nor Rook needs manual target selection -> completes in 1 step with no pause!
    assert obs["pending_checkmate"] is None
    assert env.state.turn_index == before_turn + 1


def test_rook_checkmate_covered_lorado_double_hit_95_to_3_vs_direct_95_to_49(env):
    # Exact regression from game_analysis/lorado_checkmate_mechanism.md:
    # - Covered back-row Boss (95 HP behind front minion) + Rook 23 ATK + Checkmate -> 46 + 46 = 92 (95 -> 3)
    # - Direct Boss (95 HP, no front minion) + Rook 23 ATK + Checkmate -> 46 (95 -> 49)
    from pathlib import Path

    from checkmate_sim.checkmate_burst import estimate_checkmate_damage
    from checkmate_sim.enemies import create_enemy
    from checkmate_sim.enemy_data import load_enemy_csv

    csv_path = Path(__file__).resolve().parents[2] / "enemy_data" / "quantum_protocol_enemy_cards_sim.csv"
    catalog = load_enemy_csv(csv_path).runtime_definitions()

    # Case 1: Covered back-row Lorado.dark
    env1 = env.clone()
    env1.state.runtime["enemy_catalog"] = catalog
    env1.state.enemy_board = [[None] * 5 for _ in range(2)]
    lorado1 = create_enemy("e078_Lorado_dark", "boss-lorado-1", 0, 2, 6, catalog)
    lorado1.hp = 95
    lorado1.max_hp = 95
    minion1 = create_enemy("basic_enemy", "front-minion-1", 1, 2, 6)
    minion1.hp = 5
    minion1.max_hp = 5
    env1.state.enemy_board[0][2] = lorado1
    env1.state.enemy_board[1][2] = minion1
    rook1 = add_player_program(env1, "rook", 1, 2)
    rook1.atk = 23
    env1.state.ability_charge = 5

    assert estimate_checkmate_damage(env1.state) == 92
    _, res1 = env1.step(
        {
            "type": "PLAY_CHECKMATE",
            "params": {
                "row": 0,
                "col": 0,
                "manual_targets": {rook1.instance_id: minion1.instance_id},
            },
        }
    )
    assert res1.legal
    assert minion1.hp == 0
    assert lorado1.hp == 3

    # Case 2: Direct Lorado.dark (no front cover)
    env2 = env.clone()
    env2.state.runtime["enemy_catalog"] = catalog
    env2.state.enemy_board = [[None] * 5 for _ in range(2)]
    lorado2 = create_enemy("e078_Lorado_dark", "boss-lorado-2", 0, 2, 6, catalog)
    lorado2.hp = 95
    lorado2.max_hp = 95
    env2.state.enemy_board[0][2] = lorado2
    rook2 = add_player_program(env2, "rook", 1, 2)
    rook2.atk = 23
    env2.state.ability_charge = 5

    assert estimate_checkmate_damage(env2.state) == 46
    _, res2 = env2.step(
        {
            "type": "PLAY_CHECKMATE",
            "params": {
                "row": 0,
                "col": 0,
                "manual_targets": {rook2.instance_id: lorado2.instance_id},
            },
        }
    )
    assert res2.legal
    assert lorado2.hp == 49
