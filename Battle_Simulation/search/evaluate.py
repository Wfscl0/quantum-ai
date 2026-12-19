from __future__ import annotations

from typing import Any

from checkmate_sim.env import CheckmateBattleEnv
from checkmate_sim.game_state import GameState
from checkmate_sim.models import BattleState


WIN_SCORE = 1_000_000_000.0
LOSE_SCORE = -1_000_000_000.0

# Simple, intentionally explainable weights. Search tuning can change these
# later without changing any battle rule.
PLAYER_HP_WEIGHT = 100.0
ENEMY_HP_WEIGHT = -20.0
ENEMY_COUNTDOWN_WEIGHT = 3.0
IMMINENT_ATTACK_PENALTY = -40.0
IMMINENT_ATTACK_ATK_WEIGHT = -10.0
ALERT_VALUE_WEIGHT = -8.0
ALERT_WARNING_PENALTY = -60.0
HAND_CARD_WEIGHT = 6.0
SUSTAINABILITY_WEIGHT = 12.0
DRAW_READINESS_WEIGHT = 20.0
KING_RELOAD_CARD_WEIGHT = 4.0
TOTAL_CARDS_DRAWN_WEIGHT = 2.0
RAPID_HAND_SPEND = 3


def evaluate(state: GameState | CheckmateBattleEnv | BattleState) -> float:
    """Return a deterministic, read-only heuristic value for ``state``.

    Higher is better for the player. The non-terminal formula is:

    ``player HP * 100``
    ``- enemy HP * 20``
    ``+ enemy countdown * 3``
    ``- imminent attack penalties``
    ``- alert value * 8``
    ``+ hand size * 6``
    ``+ hand-cycle sustainability``

    Deck reserve size is intentionally neutral. Sustainability is based on
    current hand retention, draw timing, accessible King reloads, and the
    number of cards actually drawn during this battle.

    Enemies without a countdown never attack automatically and therefore add
    no countdown or imminent-attack term.
    """
    battle = _unwrap_state(state)

    if battle.terminal:
        if battle.result == "WIN":
            return WIN_SCORE
        if battle.result == "LOSE":
            return LOSE_SCORE

    enemies = [
        program
        for row in battle.enemy_board
        for program in row
        if program is not None
    ]

    score = battle.player_hp * PLAYER_HP_WEIGHT
    score += sum(enemy.hp for enemy in enemies) * ENEMY_HP_WEIGHT

    for enemy in enemies:
        if enemy.countdown is None:
            continue
        countdown = max(0, enemy.countdown)
        score += countdown * ENEMY_COUNTDOWN_WEIGHT
        if countdown <= 1:
            score += IMMINENT_ATTACK_PENALTY
            score += enemy.atk * IMMINENT_ATTACK_ATK_WEIGHT

    score += battle.alert.value * ALERT_VALUE_WEIGHT
    if battle.alert.warning:
        score += ALERT_WARNING_PENALTY

    score += len(battle.hand) * HAND_CARD_WEIGHT
    score += _sustainability_score(battle)
    return float(score)


def _unwrap_state(
    state: GameState | CheckmateBattleEnv | BattleState,
) -> BattleState:
    if isinstance(state, BattleState):
        return state
    if isinstance(state, CheckmateBattleEnv):
        if state.state is None:
            raise ValueError("environment must be initialized")
        return state.state
    if isinstance(state, GameState):
        if state._env.state is None:
            raise ValueError("game state must be initialized")
        return state._env.state
    raise TypeError(
        "evaluate() requires GameState, CheckmateBattleEnv, or BattleState"
    )


def _sustainability_score(battle: BattleState) -> float:
    """Estimate whether rapid hand spending can be replenished.

    The estimate spends up to three cards and values the hand that remains. It
    also rewards proximity to the next turn draw, cards actually drawn during
    this battle, and an accessible King that can reload cards from Trash.
    Deck reserve size does not affect the score.
    """
    hand_size = len(battle.hand)
    spent = min(RAPID_HAND_SPEND, hand_size)
    projected_hand = hand_size - spent

    score = projected_hand * SUSTAINABILITY_WEIGHT
    score += (
        int(battle.runtime.get("total_cards_drawn", 0))
        * TOTAL_CARDS_DRAWN_WEIGHT
    )

    countdown_start = max(1, battle.config.turn_draw_countdown_start)
    countdown = max(
        0,
        min(
            countdown_start,
            int(
                battle.runtime.get(
                    "turn_draw_countdown",
                    countdown_start,
                )
            ),
        ),
    )
    readiness = (countdown_start - countdown) / countdown_start
    score += readiness * DRAW_READINESS_WEIGHT

    if _king_is_accessible(battle) and battle.trash:
        score += (
            min(len(battle.trash), battle.config.starting_hand_size)
            * KING_RELOAD_CARD_WEIGHT
        )
    return score


def _king_is_accessible(battle: BattleState) -> bool:
    if any(card.def_id == "king" for card in battle.hand):
        return True
    if any(card.def_id == "king" for card in battle.trash):
        return True
    return any(
        program is not None and program.def_id == "king"
        for row in battle.player_board
        for program in row
    )
