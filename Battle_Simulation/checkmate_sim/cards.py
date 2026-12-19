from __future__ import annotations

from .models import CardDef


CARD_DEFS: dict[str, CardDef] = {
    "pawn": CardDef(
        "pawn", "Pawn", 1, 1, 2, frozenset({"CHESS", "PAWN"}),
        quick=True, normal_attack_pattern="FRONT",
        manual_effect="PAWN_DIAGONAL", triggers=("PAWN_COUNTER",),
    ),
    "rook": CardDef(
        "rook", "Rook", 2, 0, 4, frozenset({"CHESS", "ROOK"}),
        normal_attack_pattern="FRONT_PIERCING", manual_effect="ROOK_ATTACK",
        passive_effects=("ROOK_PHYSICAL_CAP", "ROOK_GAIN_ATK_ON_DAMAGE"),
    ),
    "knight": CardDef(
        "knight", "Knight", 2, 3, 2, frozenset({"CHESS", "KNIGHT"}),
        normal_attack_pattern="FRONT", init_effects=("ATTACK_FRONT",),
        manual_effect="KNIGHT_ATTACK",
    ),
    "bishop": CardDef(
        "bishop", "Bishop", 2, 2, 3, frozenset({"CHESS", "BISHOP"}),
        normal_attack_pattern="FRONT", init_effects=("HEAL_ALL_ALLIES_1",),
        manual_effect="BISHOP_ATTACK",
    ),
    "queen": CardDef(
        "queen", "Queen", 3, 3, 4, frozenset({"CHESS", "QUEEN"}),
        normal_attack_pattern="FRONT", init_effects=("QUEEN_INIT",),
        manual_effect="QUEEN_ALL",
    ),
    "king": CardDef(
        "king", "King", 3, 1, 1, frozenset({"CHESS", "KING"}),
        normal_attack_pattern="FRONT", init_effects=("KING_RELOAD",),
        manual_effect="KING_RETURN",
    ),
    "checkmate": CardDef(
        "checkmate", "Checkmate", 0, 0, 1,
        frozenset({"ABILITY", "CHECKMATE"}), volatile=True,
        normal_attack_pattern="NONE",
    ),
}

CHECKMATE_DEFAULT_DECK = (
    ["pawn"] * 8
    + ["rook"] * 2
    + ["knight"] * 2
    + ["bishop"] * 2
    + ["queen", "king"]
)


def get_card_def(def_id: str) -> CardDef:
    try:
        return CARD_DEFS[def_id.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown card definition: {def_id}") from exc
