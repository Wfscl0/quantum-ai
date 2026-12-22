from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from typing import Callable

from .alert import apply_alert_to_enemy_initial_countdown, decrease_alert
from .cards import get_card_def
from .enemies import create_enemy, get_default_countdown
from .models import (
    BattleState,
    CardInstance,
    Event,
    LogEntry,
    Program,
    SpawnDef,
)


def emit(
    state: BattleState,
    event_type: str,
    source_id: str | None = None,
    target_id: str | None = None,
    payload: dict | None = None,
) -> None:
    state.pending_events.append(
        Event(event_type, source_id, target_id, payload or {})
    )


def process_event_queue(state: BattleState) -> list[dict]:
    from .enemy_effects import on_player_effect_triggered

    processed: list[dict] = []
    while state.pending_events:
        event = state.pending_events.pop(0)
        if event.type in {"INIT", "BEFORE_MANUAL"}:
            source = find_program(state, event.source_id or "")
            if source is None and event.type == "BEFORE_MANUAL":
                payload = event.payload or {}
                def_id = payload.get("source_def_id")
                if def_id:
                    source = Program(
                        instance_id=event.source_id or "",
                        def_id=str(def_id),
                        name="",
                        owner="PLAYER",
                        row=-1,
                        col=-1,
                        level=int(payload.get("source_level", 0)),
                        atk=0,
                        hp=0,
                        max_hp=0,
                        tags=set(payload.get("source_tags", [])),
                    )
            on_player_effect_triggered(state, source)
        data = asdict(event)
        processed.append(data)
        state.log.append(LogEntry(event.type, data))
    return processed


def programs(board: list[list[Program | None]]) -> list[Program]:
    return [cell for row in board for cell in row if cell is not None]


def player_programs(state: BattleState) -> list[Program]:
    # Both sides resolve from the row nearest the center (front, sim row 1)
    # toward the back, left-to-right within each row.
    return [
        program
        for row in range(state.config.board_rows - 1, -1, -1)
        for col in range(state.config.board_cols)
        if (program := state.player_board[row][col]) is not None
    ]


def enemy_programs(state: BattleState) -> list[Program]:
    # Both sides resolve from the row nearest the center (front, sim row 1)
    # toward the back, left-to-right within each row.
    return [
        program
        for row in range(state.config.board_rows - 1, -1, -1)
        for col in range(state.config.board_cols)
        if (program := state.enemy_board[row][col]) is not None
    ]


def find_program(state: BattleState, instance_id: str) -> Program | None:
    for program in player_programs(state) + enemy_programs(state):
        if program.instance_id == instance_id:
            return program
    return None


def get_card_for_program(program: Program) -> CardInstance:
    return CardInstance(
        instance_id=program.instance_id,
        def_id=program.def_id,
        zone="",
        runtime=dict(program.runtime),
    )


def create_player_program(
    card: CardInstance,
    row: int,
    col: int,
    enemy_catalog: dict[str, dict] | None = None,
) -> Program:
    try:
        definition = get_card_def(card.def_id)
    except ValueError:
        if not enemy_catalog or card.def_id not in enemy_catalog:
            raise
        enemy = create_enemy(
            card.def_id,
            card.instance_id,
            row,
            col,
            None,
            enemy_catalog,
        )
        enemy.owner = "PLAYER"
        enemy.countdown = None
        enemy.intents = []
        enemy.runtime.update(card.runtime)
        enemy.runtime["player_owned_enemy_card"] = True
        return enemy
    runtime = dict(card.runtime)
    if definition.id == "pawn":
        runtime.setdefault("pawn_counter", 0)
    return Program(
        instance_id=card.instance_id,
        def_id=definition.id,
        name=definition.name,
        owner="PLAYER",
        row=row,
        col=col,
        level=definition.level,
        atk=definition.atk,
        hp=definition.hp,
        max_hp=definition.hp,
        tags=set(definition.tags),
        runtime=runtime,
    )


def front_most_in_column(
    state: BattleState, owner: str, col: int
) -> Program | None:
    """Return the front-most living card for an owner in one column.

    Row 0 is the back row and the highest row index is the front row, for both
    sides. The front card covers every card behind it in the same column.
    """
    board = state.enemy_board if owner == "ENEMY" else state.player_board
    for row in range(state.config.board_rows - 1, -1, -1):
        program = board[row][col]
        if program is not None:
            return program
    return None


def is_covered(state: BattleState, target: Program) -> bool:
    guard = front_most_in_column(state, target.owner, target.col)
    return guard is not None and guard is not target


def legal_targets_for_pattern(
    state: BattleState, source: Program, pattern: str
) -> list[Program]:
    enemies = enemy_programs(state)
    if pattern in {"NONE", "SELF"}:
        return []
    if pattern in {"FRONT", "FRONT_PIERCING"}:
        target = front_most_in_column(state, "ENEMY", source.col)
        return [target] if target else []
    if pattern == "DIAGONAL_FORWARD_ONE":
        return [
            target
            for target in enemies
            if target.row != source.row
            and abs(target.col - source.col) == 1
            and not is_covered(state, target)
        ]
    if pattern == "DIAGONAL_ANY_DISTANCE":
        source_x, source_y = source.col, source.row
        nearest: dict[int, tuple[int, Program]] = {}
        for target in enemies:
            if is_covered(state, target):
                continue
            delta_x = target.col - source_x
            delta_y = (target.row + 2) - source_y
            if delta_y <= 0 or abs(delta_x) != delta_y:
                continue
            direction = -1 if delta_x < 0 else 1
            current = nearest.get(direction)
            if current is None or delta_y < current[0]:
                nearest[direction] = (delta_y, target)
        return [nearest[key][1] for key in sorted(nearest)]
    if pattern == "KNIGHT_MOVE":
        source_x, source_y = source.col, source.row
        return [
            target
            for target in enemies
            if (abs(target.col - source_x), abs((target.row + 2) - source_y))
            in {(1, 2), (2, 1)}
            and not is_covered(state, target)
        ]
    if pattern == "ALL_ENEMIES":
        return enemies
    raise ValueError(f"unknown attack pattern: {pattern}")


def manual_pattern(program: Program) -> str:
    return {
        "pawn": "DIAGONAL_FORWARD_ONE",
        "rook": "FRONT_PIERCING",
        "knight": "KNIGHT_MOVE",
        "bishop": "DIAGONAL_ANY_DISTANCE",
        "queen": "ALL_ENEMIES",
        "king": "NONE",
    }.get(program.def_id, "NONE")


def mark_for_death(state: BattleState, program: Program) -> None:
    if program.instance_id not in state.pending_deaths:
        state.pending_deaths.append(program.instance_id)


def transform_to_queen(state: BattleState, pawn: Program) -> None:
    queen = get_card_def("queen")
    pawn.def_id = queen.id
    pawn.name = queen.name
    pawn.level = queen.level
    pawn.atk = queen.atk
    pawn.max_hp = queen.hp
    pawn.hp = queen.hp
    pawn.tags = set(queen.tags)
    pawn.runtime["transformed_from"] = "pawn"
    emit(state, "INIT", pawn.instance_id, payload={"effect": "QUEEN_INIT"})
    resolve_queen_init(state, pawn)


def on_source_damaged_enemy(
    state: BattleState, source: Program | None, damage_dealt: int
) -> None:
    if source is None or damage_dealt <= 0:
        return
    decrease_alert(state, damage_dealt, "enemy_damage")
    if source.def_id == "pawn" and not source.runtime.get("effects_removed", False):
        source.runtime["pawn_counter"] = source.runtime.get("pawn_counter", 0) + 1
        # Pawn's TRIGGER effect is now activated.
        from .enemy_effects import on_player_effect_triggered
        on_player_effect_triggered(state, source)
        if source.runtime["pawn_counter"] >= 7:
            transform_to_queen(state, source)


def deal_damage(
    state: BattleState,
    source: Program | None,
    target: Program,
    amount: int,
    damage_type: str,
    _out_post_shield: list[int] | None = None,
) -> int:
    from .enemy_effects import after_damage, before_damage

    amount = max(0, int(amount))
    if target.owner == "ENEMY":
        amount *= int(state.runtime.get("damage_to_enemy_multiplier", 1))
    emit(
        state,
        "BEFORE_DAMAGE",
        source.instance_id if source else None,
        target.instance_id,
        {"amount": amount, "damage_type": damage_type},
    )
    final = amount
    if (
        target.def_id == "rook"
        and damage_type == "PHYSICAL"
        and not target.runtime.get("effects_removed", False)
    ):
        final = min(final, 1)
    final = before_damage(state, source, target, final, damage_type)
    if _out_post_shield is not None:
        _out_post_shield.append(final)
    final = min(final, max(0, target.hp))
    target.hp -= final
    emit(
        state,
        "AFTER_DAMAGE",
        source.instance_id if source else None,
        target.instance_id,
        {"amount": final, "damage_type": damage_type},
    )
    if target.owner == "ENEMY":
        on_source_damaged_enemy(state, source, final)
        if final > 0:
            target.runtime["on_damage_counter"] = (
                target.runtime.get("on_damage_counter", 0) + 1
            )
    elif (
        final > 0
        and target.def_id == "rook"
        and not target.runtime.get("effects_removed", False)
    ):
        target.atk += 1
    if target.hp <= 0:
        mark_for_death(state, target)
    after_damage(state, source, target, final, damage_type)
    return final


def damage_player_hp(state: BattleState, amount: int, source_id: str | None) -> int:
    final = min(max(0, amount), max(0, state.player_hp))
    state.player_hp -= final
    decrease_alert(state, final, "player_hp_damage")
    state.log.append(
        LogEntry(
            "PLAYER_HP_DAMAGE",
            {"source_id": source_id, "amount": final, "hp_after": state.player_hp},
        )
    )
    if state.player_hp <= 0:
        state.terminal = True
        state.result = "LOSE"
        state.log.append(LogEntry("BATTLE_LOSE", {"reason": "player_hp_zero"}))
    return final


def attack_target(
    state: BattleState,
    source: Program,
    target: Program,
    pattern: str,
    damage_type: str = "PHYSICAL",
) -> None:
    from .enemy_effects import before_player_attack

    if source.owner == "PLAYER":
        before_player_attack(state, source)
    guard = front_most_in_column(state, target.owner, target.col)
    if guard is not None:
        target = guard
    behind = (
        state.enemy_board[target.row - 1][target.col]
        if target.row - 1 >= 0
        else None
    )
    attack_amount = source.atk
    emit(state, "BEFORE_ATTACK", source.instance_id, target.instance_id)
    post_shield_box: list[int] = []
    dealt = deal_damage(
        state,
        source,
        target,
        attack_amount,
        damage_type,
        _out_post_shield=post_shield_box,
    )
    front_dmg = post_shield_box[0] if post_shield_box else dealt
    if (
        pattern == "FRONT_PIERCING"
        and front_dmg > 0
        and not source.runtime.get("effects_removed", False)
    ):
        # Enemy row 1 is the front row and row 0 is directly behind it.
        # chessRook_passive: "When this card deals attack damage, the card
        # behind the attack target also takes the same amount of damage."
        # Uses front post-shield damage before HP clamping; under Checkmate 2x,
        # deal_damage applies the 2x multiplier again to the passive hit
        # (so 2x front -> 4x back on uncapped front, 1 front -> 2 back on Red.ghst).
        if behind is not None and behind.hp > 0:
            deal_damage(state, source, behind, front_dmg, damage_type)
    emit(
        state,
        "AFTER_ATTACK",
        source.instance_id,
        target.instance_id,
        {"damage": dealt, "pattern": pattern},
    )


def resolve_queen_init(state: BattleState, queen: Program) -> None:
    amount = len(player_programs(state))
    for target in list(enemy_programs(state)):
        deal_damage(state, queen, target, amount, "MAGIC")
    queen.runtime["drop_heal"] = 0


def resolve_init(state: BattleState, program: Program) -> None:
    if program.runtime.get("effects_removed", False):
        return
    definition = get_card_def(program.def_id)
    if definition.init_effects:
        emit(state, "INIT", program.instance_id)
    for effect in definition.init_effects:
        if effect == "ATTACK_FRONT":
            targets = legal_targets_for_pattern(state, program, "FRONT")
            if targets:
                attack_target(state, program, targets[0], "FRONT")
        elif effect == "HEAL_ALL_ALLIES_1":
            for ally in player_programs(state):
                ally.hp = min(ally.max_hp, ally.hp + 1)
        elif effect == "QUEEN_INIT":
            resolve_queen_init(state, program)


def resolve_king_reload(
    state: BattleState,
    king: Program,
    shuffle: Callable[[list], None],
    draw: Callable[[int], None],
    next_id: Callable[[str], str] | None = None,
) -> None:
    if not state.config.king_reload_resets_card_state:
        if not state.trash:
            return
        king.atk += min(len(state.trash), 20)
        for card in state.trash:
            card.zone = "DECK"
        state.deck.extend(state.trash)
        state.trash.clear()
        deck_card_defs = set(state.initial_deck_ids)
        remaining_void = []
        for card in state.void:
            if card.def_id in deck_card_defs:
                card.zone = "DECK"
                state.deck.append(card)
            else:
                remaining_void.append(card)
        state.void = remaining_void
        shuffle(state.deck)
        draw(max(0, state.config.starting_hand_size - len(state.hand)))
        return

    target = Counter(state.initial_deck_ids)
    present: Counter[str] = Counter()
    for card in state.deck:
        present[card.def_id] += 1
    for card in state.hand:
        present[card.def_id] += 1
    for prog in player_programs(state):
        present[prog.def_id] += 1
    missing = {d: max(0, cnt - present[d]) for d, cnt in target.items()}
    if not state.trash and sum(missing.values()) == 0:
        return

    king.atk += min(len(state.trash), 20)
    # Real-game rule: King replenishes missing standard chess cards so that
    # Deck + Hand + Board form the full chess deck, resetting card state.
    # Non-deck volatile tokens (Checkmate, transformed Black.virus) stay VOID.
    recycled: dict[str, list[CardInstance]] = {}
    for card in state.trash:
        recycled.setdefault(card.def_id, []).append(card)
    state.trash.clear()
    remaining_void = []
    for card in state.void:
        if card.def_id in target:
            recycled.setdefault(card.def_id, []).append(card)
        else:
            remaining_void.append(card)
    state.void = remaining_void
    for card in state.deck:
        card.runtime.clear()

    mint_seq = 0

    def _mint_id(prefix: str) -> str:
        nonlocal mint_seq
        if next_id is not None:
            return next_id(prefix)
        mint_seq += 1
        return f"{prefix}-replenish-{len(state.log)}-{mint_seq}"

    for def_id in dict.fromkeys(state.initial_deck_ids):
        need = missing.get(def_id, 0)
        pool = recycled.get(def_id, [])
        for _ in range(need):
            if pool:
                card = pool.pop(0)
                card.zone = "DECK"
                card.runtime.clear()
                state.deck.append(card)
            else:
                state.deck.append(CardInstance(_mint_id("card"), def_id, "DECK", {}))
    shuffle(state.deck)
    draw(max(0, state.config.starting_hand_size - len(state.hand)))


def resolve_manual(
    state: BattleState,
    source: Program,
    target: Program | None,
    shuffle: Callable[[list], None],
    draw: Callable[[int], None],
) -> None:
    emit(
        state,
        "BEFORE_MANUAL",
        source.instance_id,
        target.instance_id if target else None,
        {
            "source_def_id": source.def_id,
            "source_level": source.level,
            "source_tags": sorted(source.tags),
        },
    )
    if source.def_id == "queen":
        for enemy in list(enemy_programs(state)):
            deal_damage(state, source, enemy, 1, "MAGIC")
    elif source.def_id == "king":
        remove_player_program_to_deck(state, source, shuffle, draw)
    else:
        if target is None:
            raise ValueError("manual target is required")
        attack_target(state, source, target, manual_pattern(source))
    emit(
        state,
        "AFTER_MANUAL",
        source.instance_id,
        target.instance_id if target else None,
    )


def remove_player_program_to_deck(
    state: BattleState,
    program: Program,
    shuffle: Callable[[list], None],
    draw: Callable[[int], None],
) -> None:
    if state.player_board[program.row][program.col] is program:
        state.player_board[program.row][program.col] = None
    card = get_card_for_program(program)
    card.zone = "DECK"
    state.deck.append(card)
    shuffle(state.deck)
    draw(1)
    if state.config.king_return_shuffle_after_draw:
        shuffle(state.deck)


def remove_executed_program(state: BattleState, program: Program) -> None:
    if state.player_board[program.row][program.col] is program:
        state.player_board[program.row][program.col] = None
    card = get_card_for_program(program)
    if "ABILITY" in program.tags or "VOLATILE" in program.tags:
        card.zone = "VOID"
        state.void.append(card)
    else:
        card.zone = "TRASH"
        state.trash.append(card)
        if program.def_id == "king":
            state.terminal = True
            state.result = "LOSE"
            state.log.append(LogEntry("BATTLE_LOSE", {"reason": "king_to_trash"}))


def process_deaths(
    state: BattleState,
    next_id: Callable[[str], str] | None = None,
) -> None:
    from .enemy_effects import (
        after_enemy_death,
        before_enemy_death,
        clear_boss_summons,
        effect_types,
        enemy_zones,
        on_player_program_destroyed,
        snapshot_program,
    )

    while state.pending_deaths:
        instance_id = state.pending_deaths.pop(0)
        program = find_program(state, instance_id)
        if program is None or program.hp > 0:
            continue
        if program.owner == "ENEMY" and before_enemy_death(state, program):
            continue
        emit(state, "BEFORE_DEATH", program.instance_id)
        board = state.player_board if program.owner == "PLAYER" else state.enemy_board
        if board[program.row][program.col] is program:
            board[program.row][program.col] = None
        if program.owner == "PLAYER":
            hostile = program.runtime.get("hostile_on_player_board", False)
            if hostile:
                program.runtime["destroyed_turn"] = state.turn_index
                if "volatile" in effect_types(program):
                    enemy_zones(state)["void"].append(snapshot_program(program))
                else:
                    enemy_zones(state)["trash"].append(snapshot_program(program))
                after_enemy_death(state, program, next_id)
                on_player_program_destroyed(state, program)
                emit(state, "AFTER_DEATH", program.instance_id)
                continue
            card = get_card_for_program(program)
            if "ABILITY" in program.tags or "VOLATILE" in program.tags:
                card.zone = "VOID"
                state.void.append(card)
            else:
                card.zone = "TRASH"
                state.trash.append(card)
                if program.def_id == "king":
                    state.terminal = True
                    state.result = "LOSE"
                    state.log.append(
                        LogEntry("BATTLE_LOSE", {"reason": "king_to_trash"})
                    )
                on_player_program_destroyed(state, program)
        else:
            program.runtime["destroyed_turn"] = state.turn_index
            if "volatile" in effect_types(program):
                enemy_zones(state)["void"].append(snapshot_program(program))
            else:
                enemy_zones(state)["trash"].append(snapshot_program(program))
            summon = program.runtime.get("on_death_summon")
            if summon and next_id is not None:
                spawn = SpawnDef(
                    enemy_id=summon.get("enemy_id", "basic_enemy"),
                    row=summon.get("row", program.row),
                    col=summon.get("col", program.col),
                    countdown_override=summon.get("countdown_override"),
                )
                if state.enemy_board[spawn.row][spawn.col] is None:
                    base = (
                        spawn.countdown_override
                        if spawn.countdown_override is not None
                        else get_default_countdown(
                            spawn.enemy_id, state.runtime.get("enemy_catalog")
                        )
                    )
                    base = apply_alert_to_enemy_initial_countdown(state, base)
                    state.enemy_board[spawn.row][spawn.col] = create_enemy(
                        spawn.enemy_id,
                        next_id("enemy"),
                        spawn.row,
                        spawn.col,
                        base,
                        state.runtime.get("enemy_catalog"),
                    )
            after_enemy_death(state, program, next_id)
            clear_boss_summons(state, program)
        emit(state, "AFTER_DEATH", program.instance_id)


def execute_enemy_turn(
    state: BattleState,
    enemy: Program,
    next_id: Callable[[str], str] | None = None,
) -> None:
    from .enemy_effects import (
        attack_front,
        effect_types,
        resolve_boss_countdown_action,
        resolve_corrupted_bit,
        resolve_enemy_manual,
    )

    if enemy not in enemy_programs(state):
        return
    if enemy.runtime.get("suspend_turns", 0) > 0:
        return
    if enemy.def_id == "CorruptedBit":
        resolve_corrupted_bit(state, enemy)
        return
    metadata = enemy.runtime.get("enemy_metadata", {})
    if (
        "manual" in effect_types(enemy)
        and metadata.get("role") == "boss"
        and enemy.countdown is not None
    ):
        resolve_boss_countdown_action(state, enemy, next_id)
    elif "manual" in effect_types(enemy):
        resolve_enemy_manual(state, enemy, next_id)
    else:
        hits = 1
        hits = max(1, int(metadata.get("attack_hits", 1) or 1))
        attack_front(state, enemy, hits=hits)
    if enemy.intents:
        intent = enemy.intents[enemy.intent_index % len(enemy.intents)]
        # Alert only reduces the initial spawn countdown. A countdown reset
        # after an action is not a new spawn and keeps the printed value.
        enemy.countdown = intent.countdown_after_action
        enemy.intent_index = (enemy.intent_index + 1) % len(enemy.intents)
