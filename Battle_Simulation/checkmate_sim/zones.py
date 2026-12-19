from __future__ import annotations

from .models import BattleState, CardInstance, LogEntry


def discard_player_card(state: BattleState, card: CardInstance) -> None:
    """Move a player card to Trash, except abilities which disappear to Void."""
    if card.def_id == "checkmate":
        card.zone = "VOID"
        state.void.append(card)
    else:
        card.zone = "TRASH"
        state.trash.append(card)


def add_card_to_hand(state: BattleState, card: CardInstance) -> None:
    """Add a card to the right side of hand, enforcing the hand limit."""
    limit = state.config.hand_limit
    if limit > 0 and len(state.hand) >= limit:
        discarded = state.hand.pop(0)
        discard_player_card(state, discarded)
        state.log.append(
            LogEntry(
                "HAND_OVERFLOW_DISCARD",
                {
                    "card_instance_id": discarded.instance_id,
                    "def_id": discarded.def_id,
                    "hand_limit": limit,
                },
            )
        )
    card.zone = "HAND"
    state.hand.append(card)


def draw_cards(state: BattleState, count: int) -> int:
    drawn = 0
    for _ in range(max(0, count)):
        if not state.deck:
            break
        add_card_to_hand(state, state.deck.pop())
        drawn += 1
    state.runtime["total_cards_drawn"] = (
        int(state.runtime.get("total_cards_drawn", 0)) + drawn
    )
    return drawn
