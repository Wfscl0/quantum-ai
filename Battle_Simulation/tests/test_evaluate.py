from search.evaluate import LOSE_SCORE, WIN_SCORE, evaluate

from checkmate_sim import CardInstance, GameState


def test_win_scores_higher_than_normal_state(env):
    normal = evaluate(GameState(env))
    won = env.clone()
    won.state.terminal = True
    won.state.result = "WIN"

    assert evaluate(won) == WIN_SCORE
    assert evaluate(won) > normal


def test_loss_scores_lower_than_normal_state(env):
    normal = evaluate(env)
    lost = env.clone()
    lost.state.terminal = True
    lost.state.result = "LOSE"

    assert evaluate(lost.state) == LOSE_SCORE
    assert evaluate(lost) < normal


def test_higher_player_hp_scores_higher(env):
    lower_hp = env.clone()
    higher_hp = env.clone()
    lower_hp.state.player_hp = 5
    higher_hp.state.player_hp = 15

    assert evaluate(higher_hp) > evaluate(lower_hp)


def test_lower_enemy_countdown_scores_lower(env):
    low_countdown = env.clone()
    high_countdown = env.clone()
    low_enemy = low_countdown.state.enemy_board[0][2]
    high_enemy = high_countdown.state.enemy_board[0][2]
    low_enemy.countdown = 1
    high_enemy.countdown = 5

    assert evaluate(low_countdown) < evaluate(high_countdown)


def test_evaluate_is_read_only(env):
    before = env.get_state_hash()
    first = evaluate(env)
    second = evaluate(GameState(env))

    assert first == second
    assert env.get_state_hash() == before


def test_deck_reserve_does_not_affect_score(env):
    low_reserve = env.clone()
    high_reserve = env.clone()
    low_reserve.state.deck.clear()
    high_reserve.state.deck.extend(
        CardInstance(f"reserve-{index}", "pawn", "DECK")
        for index in range(6)
    )

    assert evaluate(high_reserve) == evaluate(low_reserve)


def test_nearer_turn_draw_improves_sustainability(env):
    far = env.clone()
    near = env.clone()
    far.state.runtime["turn_draw_countdown"] = 5
    near.state.runtime["turn_draw_countdown"] = 1

    assert evaluate(near) > evaluate(far)


def test_accessible_king_and_trash_improve_sustainability(env):
    without_reload = env.clone()
    with_reload = env.clone()
    for branch in (without_reload, with_reload):
        for card in branch.state.hand:
            if card.def_id == "king":
                card.def_id = "pawn"
        branch.state.trash.extend(
            CardInstance(f"trash-{index}", "pawn", "TRASH")
            for index in range(4)
        )
    with_reload.state.hand.append(
        CardInstance("available-king", "king", "HAND")
    )

    # Remove the ordinary hand-size advantage so this isolates reload value.
    without_reload.state.hand.append(
        CardInstance("ordinary-card", "pawn", "HAND")
    )
    assert evaluate(with_reload) > evaluate(without_reload)


def test_more_cards_drawn_during_battle_scores_higher(env):
    lower_throughput = env.clone()
    higher_throughput = env.clone()
    lower_throughput.state.runtime["total_cards_drawn"] = 5
    higher_throughput.state.runtime["total_cards_drawn"] = 11

    assert evaluate(higher_throughput) > evaluate(lower_throughput)
