from checkmate_sim import CardInstance
from checkmate_sim.resolver import (
    deal_damage,
    legal_targets_for_pattern,
    process_deaths,
    resolve_init,
    resolve_manual,
)
from tests.conftest import add_hand_card, add_player_program


def test_pawn_quick_does_not_consume_turn_or_tick_alert(env):
    index, _ = add_hand_card(env, "pawn")
    before_turn = env.state.turn_index
    env.step(
        {"type": "PLAY_CARD", "params": {"hand_index": index, "row": 1, "col": 0}}
    )
    assert env.state.turn_index == before_turn
    assert env.state.alert.value == 0


def test_pawn_counter_and_promotion_triggers_queen_init(env):
    pawn = add_player_program(env, "pawn", 0, 2, {"pawn_counter": 6})
    enemy = env.state.enemy_board[0][2]
    enemy.hp = 10
    deal_damage(env.state, pawn, enemy, 1, "PHYSICAL")
    assert pawn.def_id == "queen"
    assert pawn.runtime["pawn_counter"] == 7
    assert enemy.hp == 8


def test_rook_physical_cap_and_attack_gain(env):
    rook = add_player_program(env, "rook", 1, 0)
    deal_damage(env.state, None, rook, 5, "PHYSICAL")
    assert (rook.hp, rook.atk) == (3, 1)


def test_rook_magic_not_capped(env):
    rook = add_player_program(env, "rook", 1, 0)
    deal_damage(env.state, None, rook, 3, "MAGIC")
    assert (rook.hp, rook.atk) == (1, 1)


def test_rook_loses_cap_and_attack_gain_when_effects_removed(env):
    rook = add_player_program(env, "rook", 1, 0)
    rook.runtime["effects_removed"] = True
    deal_damage(env.state, None, rook, 3, "PHYSICAL")
    assert (rook.hp, rook.atk) == (1, 0)


def test_bishop_init_heals_allies(env):
    rook = add_player_program(env, "rook", 1, 0)
    rook.hp = 2
    bishop = add_player_program(env, "bishop", 1, 1)
    resolve_init(env.state, bishop)
    assert rook.hp == 3


def test_knight_manual_uses_chess_l_shape(env):
    knight = add_player_program(env, "knight", 1, 0)
    legal_target = env.state.enemy_board[0][2]
    illegal_target = add_player_program(env, "pawn", 0, 4)
    illegal_target.owner = "ENEMY"
    env.state.player_board[0][4] = None
    env.state.enemy_board[0][4] = illegal_target

    targets = legal_targets_for_pattern(env.state, knight, "KNIGHT_MOVE")

    assert legal_target in targets
    assert illegal_target not in targets
    hp_before = legal_target.hp
    resolve_manual(env.state, knight, legal_target, env._shuffle, env._draw)
    assert legal_target.hp == hp_before - knight.atk


def test_bishop_manual_only_exposes_first_target_on_each_diagonal(env):
    bishop = add_player_program(env, "bishop", 1, 2)
    near_left = env.state.enemy_board[0][2]
    env.state.enemy_board[0][2] = None
    near_left.col = 1
    env.state.enemy_board[0][1] = near_left
    far_left = add_player_program(env, "pawn", 1, 0)
    far_left.owner = "ENEMY"
    env.state.player_board[1][0] = None
    env.state.enemy_board[1][0] = far_left

    targets = legal_targets_for_pattern(
        env.state,
        bishop,
        "DIAGONAL_ANY_DISTANCE",
    )

    assert near_left in targets
    assert far_left not in targets


def test_queen_init_counts_itself(env):
    for col in range(4):
        add_player_program(env, "rook", 1, col)
    queen = add_player_program(env, "queen", 0, 0)
    enemy = env.state.enemy_board[0][2]
    enemy.hp = 10
    resolve_init(env.state, queen)
    assert enemy.hp == 5


def test_king_board_death_loses(env):
    king = add_player_program(env, "king", 1, 0)
    deal_damage(env.state, None, king, 1, "TRUE")
    process_deaths(env.state, env._next_id)
    assert env.state.terminal and env.state.result == "LOSE"


def test_king_init_reloads_trash_and_refills_hand(env):
    for card in env.state.hand:
        card.zone = "DECK"
    env.state.deck.extend(env.state.hand)
    env.state.hand.clear()
    for index in range(4):
        env.state.trash.append(
            CardInstance(f"trash-{index}", "pawn", "TRASH")
        )
    hand_index, _ = add_hand_card(env, "king")
    env.step(
        {
            "type": "PLAY_CARD",
            "params": {"hand_index": hand_index, "row": 1, "col": 0},
        }
    )
    king = env.state.player_board[1][0]
    assert king.atk == 5
    assert not env.state.trash
    assert len(env.state.hand) == 5


def test_king_init_reload_restores_voided_chess_cards_but_keeps_tokens_void(env):
    for card in env.state.hand:
        card.zone = "DECK"
    env.state.deck.extend(env.state.hand)
    env.state.hand.clear()
    # Remove one queen and one bishop from deck so void-q / void-b are genuinely missing.
    for remove_def in ("queen", "bishop"):
        idx = next(i for i, c in enumerate(env.state.deck) if c.def_id == remove_def)
        env.state.deck.pop(idx)
    env.state.trash.append(CardInstance("trash-p0", "pawn", "TRASH"))
    env.state.trash.append(CardInstance("trash-p1", "pawn", "TRASH"))
    # Voided chess cards (e.g. from Persephone.dark / Observer.sc) must return on Reload;
    # volatile non-deck tokens (Checkmate, Black.virus) must stay in VOID.
    env.state.void.append(CardInstance("void-q", "queen", "VOID"))
    env.state.void.append(CardInstance("void-b", "bishop", "VOID"))
    env.state.void.append(CardInstance("void-cm", "checkmate", "VOID"))
    env.state.void.append(CardInstance("void-bv", "e028_Black_virus", "VOID"))

    hand_index, _ = add_hand_card(env, "king")
    _, res = env.step(
        {
            "type": "PLAY_CARD",
            "params": {"hand_index": hand_index, "row": 1, "col": 0},
        }
    )
    assert res.legal
    king = env.state.player_board[1][0]
    # ATK boost comes strictly from original Trash count (+2 -> 3 ATK)
    assert king.atk == 3
    assert not env.state.trash
    in_deck_or_hand = {c.instance_id for c in env.state.deck + env.state.hand}
    assert "void-q" in in_deck_or_hand
    assert "void-b" in in_deck_or_hand
    remaining_void_ids = {c.instance_id for c in env.state.void}
    assert remaining_void_ids == {"void-cm", "void-bv"}


def test_king_trash_manual_is_safe(env):
    king = add_player_program(env, "king", 1, 0)
    env.state.player_board[1][0] = None
    card = king and __import__("checkmate_sim.resolver", fromlist=["get_card_for_program"]).get_card_for_program(king)
    card.zone = "TRASH"
    env.state.trash.append(card)
    _, result = env.step(
        {
            "type": "MANUAL_EFFECT_FROM_TRASH",
            "params": {"card_instance_id": card.instance_id},
        }
    )
    assert result.legal
    assert not env.state.terminal
    assert all(item.instance_id != card.instance_id for item in env.state.trash)


def test_execute_with_king_loses(env):
    add_player_program(env, "king", 1, 0)
    env.step({"type": "EXECUTE_ROW", "params": {"row": 1}})
    assert env.state.terminal and env.state.result == "LOSE"


def test_king_return_reshuffles_deck_after_draw(env):
    king = add_player_program(env, "king", 1, 0)
    calls = []
    orig_shuffle = env._shuffle
    orig_draw = env._draw

    def tracked_shuffle(cards):
        calls.append(("shuffle", len(cards)))
        return orig_shuffle(cards)

    def tracked_draw(count):
        calls.append(("draw", count))
        return orig_draw(count)

    env._shuffle = tracked_shuffle
    env._draw = tracked_draw
    _, res = env.step({"type": "MANUAL_EFFECT", "params": {"source_id": king.instance_id}})
    assert res.legal
    assert [c[0] for c in calls] == ["shuffle", "draw", "shuffle"]

    # Also verify MANUAL_EFFECT_FROM_TRASH reshuffles after draw
    calls.clear()
    king2 = add_player_program(env, "king", 1, 1)
    env.state.player_board[1][1] = None
    card2 = __import__(
        "checkmate_sim.resolver", fromlist=["get_card_for_program"]
    ).get_card_for_program(king2)
    card2.zone = "TRASH"
    env.state.trash.append(card2)
    _, res2 = env.step(
        {
            "type": "MANUAL_EFFECT_FROM_TRASH",
            "params": {"card_instance_id": card2.instance_id},
        }
    )
    assert res2.legal
    assert [c[0] for c in calls] == ["shuffle", "draw", "shuffle"]
