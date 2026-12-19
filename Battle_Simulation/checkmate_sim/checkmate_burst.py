from __future__ import annotations

from collections import deque
from typing import Any

from .cards import get_card_def
from .env import CheckmateBattleEnv
from .models import BattleState


from .boss_catalog import ALL_BOSS_IDS
from .resolver import is_covered

MAIN_BOSS_IDS = ALL_BOSS_IDS


def estimate_checkmate_damage(
    state: BattleState | CheckmateBattleEnv,
) -> int:
    """Fast static estimate of CHECKMATE damage to the main Boss."""
    battle = _state(state)
    boss = _main_boss(battle)
    if boss is None:
        return 0
    multiplier = int(battle.config.checkmate_damage_multiplier)
    damage = 0
    front_cover = (
        battle.enemy_board[1][boss.col]
        if boss.row == 0 and battle.config.board_rows > 1
        else None
    )
    cover_hp = max(0, int(front_cover.hp)) if front_cover is not None else 0
    for row in battle.player_board:
        for program in row:
            if program is None or program.def_id == "checkmate":
                continue
            try:
                definition = get_card_def(program.def_id)
            except ValueError:
                continue
            if not definition.manual_effect:
                continue
            if program.def_id == "queen":
                damage += multiplier
                if cover_hp > 0:
                    cover_hp = max(0, cover_hp - multiplier)
                continue
            if program.def_id == "king":
                continue
            if _can_manual_target_boss(battle, program, boss):
                hit = max(0, int(program.atk)) * multiplier
                if (
                    program.def_id == "rook"
                    and cover_hp > 0
                    and not program.runtime.get("effects_removed", False)
                ):
                    # Rook attacking a front cover hits the covered back-row Boss twice
                    # (piercing + chessRook_passive = 2 * hit), and damages the front cover.
                    damage += 2 * hit
                    cover_hp = max(0, cover_hp - hit)
                else:
                    damage += hit
    return min(max(0, int(boss.hp)), damage)


def checkmate_lethal_now(
    state: BattleState | CheckmateBattleEnv,
) -> bool:
    if isinstance(state, CheckmateBattleEnv):
        return find_checkmate_lethal_line(state, 1, max_nodes=64) is not None
    battle = _state(state)
    boss = _main_boss(battle)
    if boss is None:
        return False
    if battle.ability_charge < battle.config.checkmate_charge_cost:
        return False
    if not any(cell is None for row in battle.player_board for cell in row):
        return False
    return estimate_checkmate_damage(battle) >= boss.hp


def find_checkmate_lethal_line(
    state: CheckmateBattleEnv,
    depth: int,
    *,
    max_nodes: int = 256,
) -> list[dict[str, Any]] | None:
    """Find an exact CHECKMATE Boss-kill line on disposable search branches."""
    if not isinstance(state, CheckmateBattleEnv):
        raise TypeError("find_checkmate_lethal_line requires CheckmateBattleEnv")
    if depth < 1:
        return None
    if not _can_possibly_pay_checkmate_within_depth(state, depth):
        return None
    queue = deque([(state.clone_for_search(), [])])
    expanded = 0
    while queue and expanded < max_nodes:
        env, line = queue.popleft()
        actions = _burst_actions(env)
        for action in actions:
            if expanded >= max_nodes:
                break
            child = env.clone_for_search()
            _, result = child.search_step(action)
            expanded += 1
            if not result.legal:
                continue
            next_line = line + [action]
            if action["type"] == "PLAY_CHECKMATE" and (
                result.result == "WIN" or _main_boss(child.state) is None
            ):
                return next_line
            if (
                len(next_line) < depth
                and not result.terminal
                and _main_boss(child.state) is not None
            ):
                queue.append((child, next_line))
    return None


def burst_observation(state: BattleState) -> dict[str, Any]:
    ready = state.ability_charge >= state.config.checkmate_charge_cost
    empty_cell = any(
        cell is None for row in state.player_board for cell in row
    )
    pieces = [
        program
        for row in state.player_board
        for program in row
        if program is not None and program.def_id != "checkmate"
    ]
    return {
        "checkmate_in_hand": ready,
        "checkmate_playable": ready and empty_cell,
        "king_location": _king_location(state),
        "estimated_checkmate_damage": estimate_checkmate_damage(state),
        "checkmate_lethal_now": checkmate_lethal_now(state),
        "burst_total_attack": sum(max(0, int(piece.atk)) for piece in pieces),
        "burst_piece_count": len(pieces),
        "turns_until_checkmate_ready": max(
            0,
            int(state.config.checkmate_charge_cost) - int(state.ability_charge),
        ),
    }


def _burst_actions(env: CheckmateBattleEnv) -> list[dict[str, Any]]:
    priority = {
        "PLAY_CHECKMATE": 0,
        "EXECUTE_ROW": 1,
        "PLAY_CARD": 2,
        "NORMAL_ATTACK": 3,
        "MANUAL_EFFECT": 4,
        "MANUAL_EFFECT_FROM_TRASH": 5,
        "TURN_DRAW": 6,
    }
    actions = [
        action
        for action in env.get_legal_actions(include_moves=False)
        if action["type"] in priority
    ]
    actions.sort(
        key=lambda action: (
            priority[action["type"]],
            str(action["params"]),
        )
    )
    return actions[:32]


def _state(value: BattleState | CheckmateBattleEnv) -> BattleState:
    if isinstance(value, BattleState):
        return value
    if isinstance(value, CheckmateBattleEnv) and value.state is not None:
        return value.state
    raise TypeError("state must be BattleState or initialized CheckmateBattleEnv")


def _can_possibly_pay_checkmate_within_depth(
    env: CheckmateBattleEnv,
    depth: int,
) -> bool:
    state = env.state
    if state is None:
        return False
    if _main_boss(state) is None:
        return False
    cost = int(state.config.checkmate_charge_cost)
    if int(state.ability_charge) >= cost:
        return True
    if depth <= 1:
        return False
    # Conservative upper bound: even if every current board unit could be
    # executed before CHECKMATE, insufficient total charge means lethal is
    # impossible. This skips only impossible searches.
    board_level_sum = sum(
        max(0, int(program.level))
        for row in state.player_board
        for program in row
        if program is not None and program.def_id != "checkmate"
    )
    return int(state.ability_charge) + board_level_sum >= cost


def _main_boss(state: BattleState | None):
    if state is None:
        return None
    return next(
        (
            program
            for row in state.enemy_board
            for program in row
            if program is not None and program.def_id in MAIN_BOSS_IDS
        ),
        None,
    )


def _can_manual_target_boss(state, source, boss) -> bool:
    if source.def_id == "rook":
        # Rook MANUAL_EFFECT is FRONT_PIERCING and pierces front-row cover (e.g. DarkPower covering Decima.dark).
        return source.col == boss.col
    if is_covered(state, boss):
        return False
    if source.def_id in {"knight", "bishop"}:
        # Use the same geometry as resolver.legal_targets_for_pattern without
        # allocating a complete action list.
        if source.def_id == "knight":
            return (
                abs(boss.col - source.col),
                abs((boss.row + 2) - source.row),
            ) in {(1, 2), (2, 1)}
        delta_x = boss.col - source.col
        delta_y = (boss.row + 2) - source.row
        return delta_y > 0 and abs(delta_x) == delta_y
    if source.def_id == "pawn":
        return source.row != boss.row and abs(source.col - boss.col) == 1
    return False


def _king_location(state: BattleState) -> str:
    if any(card.def_id == "king" for card in state.hand):
        return "HAND"
    if any(
        program is not None and program.def_id == "king"
        for row in state.player_board
        for program in row
    ):
        return "BOARD"
    if any(card.def_id == "king" for card in state.trash):
        return "TRASH"
    if any(card.def_id == "king" for card in state.deck):
        return "DECK"
    if any(card.def_id == "king" for card in state.void):
        return "VOID"
    return "NONE"
