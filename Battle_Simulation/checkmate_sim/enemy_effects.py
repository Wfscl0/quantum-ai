from __future__ import annotations

import random
from copy import deepcopy
from typing import Any, Callable

from .cards import get_card_def
from .boss_summons import summon_boss_minions
from .enemies import create_enemy, get_default_countdown
from .models import BattleState, CardInstance, LogEntry, Program
from .serialization import tupleize
from .zones import discard_player_card, draw_cards


def effect_types(program: Program) -> set[str]:
    metadata = program.runtime.get("enemy_metadata", {})
    return set(metadata.get("effect_types", []))


def effects_enabled(program: Program | None) -> bool:
    return bool(program) and not program.runtime.get("effects_removed", False)


def consume_unique_trigger(
    state: BattleState, program: Program, key: str = "unique"
) -> bool:
    """Return True once per turn for an enemy effect with the UNIQUE flag."""
    used = program.runtime.setdefault("unique_trigger_turns", {})
    if used.get(key) == state.turn_index:
        return False
    used[key] = state.turn_index
    return True


def has_special_effects(program: Program | None) -> bool:
    if not effects_enabled(program):
        return False
    if program.owner == "PLAYER":
        try:
            definition = get_card_def(program.def_id)
        except ValueError:
            pass
        else:
            return bool(
                definition.init_effects
                or definition.manual_effect
                or definition.passive_effects
                or definition.triggers
                or definition.quick
                or definition.volatile
            )
    return bool(effect_types(program) - {"none"})


def remove_special_effects(program: Program) -> None:
    program.runtime["effects_removed"] = True
    program.runtime["counter"] = 0


def enemy_zones(state: BattleState) -> dict[str, list[dict[str, Any]]]:
    zones = state.runtime.setdefault("enemy_zones", {})
    zones.setdefault("trash", [])
    zones.setdefault("void", [])
    zones.setdefault("deck", [])
    return zones


def clear_enemy_trash(state: BattleState) -> int:
    """Game rule: ENEMY_TRASH is cleared at the start of the enemy turn."""
    trash = enemy_zones(state)["trash"]
    count = len(trash)
    trash.clear()
    if count:
        state.log.append(LogEntry("ENEMY_TRASH_CLEARED", {"count": count}))
    return count


def queue_enemy_reaction(
    state: BattleState,
    reaction_type: str,
    source: Program,
    **payload: Any,
) -> None:
    state.runtime.setdefault("enemy_reactions", []).append(
        {
            "type": reaction_type,
            "source_id": source.instance_id,
            "payload": payload,
        }
    )


def resolve_enemy_reactions(
    state: BattleState,
    next_id: Callable[[str], str],
) -> list[dict[str, Any]]:
    """Resolve reactions only after the player's complete external action."""
    resolved: list[dict[str, Any]] = []
    queue = state.runtime.setdefault("enemy_reactions", [])
    while queue and not state.terminal:
        reaction = queue.pop(0)
        source = next(
            (
                enemy
                for enemy in _enemy_programs(state)
                if enemy.instance_id == reaction["source_id"]
            ),
            None,
        )
        if source is None or not effects_enabled(source):
            continue
        payload = reaction.get("payload", {})
        reaction_type = reaction["type"]
        if reaction_type == "ATTACK_FRONT":
            attack_front(
                state,
                source,
                amount=payload.get("amount"),
                hits=payload.get("hits", 1),
                damage_type=payload.get("damage_type", "PHYSICAL"),
                ignore_suspend=True,
            )
        elif reaction_type == "DAGGERS_ATTACK":
            attack_front(state, source)
            gained = source.runtime.get("daggers_bonus", 0)
            if gained < 2:
                source.runtime["daggers_bonus"] = gained + 1
                source.atk += 1
        elif reaction_type == "PREDATOR_MOVE_ATTACK":
            target = next(
                (
                    program
                    for program in _player_programs(state)
                    if program.instance_id == payload.get("target_id")
                ),
                None,
            )
            if target is not None:
                move_program(state, source, 0, target.col, swap=True)
                attack_front(state, source)
        resolved.append(reaction)
    return resolved


def state_choice(state: BattleState, values: list[Any]) -> Any:
    if not values:
        return None
    rng = random.Random()
    rng.setstate(tupleize(state.rng_state))
    result = rng.choice(values)
    state.rng_state = rng.getstate()
    return result


def state_shuffle(state: BattleState, values: list[Any]) -> None:
    rng = random.Random()
    rng.setstate(tupleize(state.rng_state))
    rng.shuffle(values)
    state.rng_state = rng.getstate()


def empty_enemy_slots(state: BattleState) -> list[tuple[int, int]]:
    return [
        (row, col)
        for row in range(state.config.board_rows)
        for col in range(state.config.board_cols)
        if state.enemy_board[row][col] is None
    ]


def empty_player_slots(state: BattleState) -> list[tuple[int, int]]:
    return [
        (row, col)
        for row in range(state.config.board_rows)
        for col in range(state.config.board_cols)
        if state.player_board[row][col] is None
    ]


def snapshot_program(program: Program) -> dict[str, Any]:
    return {
        "instance_id": program.instance_id,
        "def_id": program.def_id,
        "name": program.name,
        "level": program.level,
        "atk": program.atk,
        "hp": program.hp,
        "max_hp": program.max_hp,
        "tags": sorted(program.tags),
        "runtime": deepcopy(program.runtime),
    }


def move_program(
    state: BattleState,
    program: Program,
    row: int,
    col: int,
    *,
    swap: bool = False,
) -> bool:
    board = state.player_board if program.owner == "PLAYER" else state.enemy_board
    if not (0 <= row < state.config.board_rows and 0 <= col < state.config.board_cols):
        return False
    occupant = board[row][col]
    old_row, old_col = program.row, program.col
    if occupant is not None and not swap:
        return False
    board[old_row][old_col] = occupant if swap else None
    if occupant is not None:
        occupant.row, occupant.col = old_row, old_col
    board[row][col] = program
    program.row, program.col = row, col
    state.log.append(
        LogEntry(
            "CARD_MOVED",
            {
                "program_id": program.instance_id,
                "from": [old_row, old_col],
                "to": [row, col],
                "swapped_id": occupant.instance_id if occupant else None,
            },
        )
    )
    on_card_moved(state, program)
    return True


def random_move(state: BattleState, program: Program) -> bool:
    board = state.player_board if program.owner == "PLAYER" else state.enemy_board
    slots = [
        (row, col)
        for row in range(state.config.board_rows)
        for col in range(state.config.board_cols)
        if board[row][col] is None
    ]
    slot = state_choice(state, slots)
    return bool(slot and move_program(state, program, *slot))


def void_program(state: BattleState, program: Program) -> None:
    board = state.player_board if program.owner == "PLAYER" else state.enemy_board
    if board[program.row][program.col] is program:
        board[program.row][program.col] = None
    if program.owner == "PLAYER":
        state.void.append(
            CardInstance(
                program.instance_id,
                program.def_id,
                "VOID",
                deepcopy(program.runtime),
            )
        )
    else:
        enemy_zones(state)["void"].append(snapshot_program(program))
    state.pending_deaths = [
        item for item in state.pending_deaths if item != program.instance_id
    ]
    state.log.append(LogEntry("PROGRAM_VOIDED", {"program_id": program.instance_id}))


def decompile_program(state: BattleState, program: Program) -> None:
    """Send a field card to trash without destroying it (DECOMPILE)."""
    board = state.player_board if program.owner == "PLAYER" else state.enemy_board
    if board[program.row][program.col] is program:
        board[program.row][program.col] = None
    state.pending_deaths = [
        item for item in state.pending_deaths if item != program.instance_id
    ]

    if program.owner == "PLAYER":
        from .resolver import get_card_for_program

        card = get_card_for_program(program)
        if "ABILITY" in program.tags or "VOLATILE" in program.tags:
            card.zone = "VOID"
            state.void.append(card)
        else:
            card.zone = "TRASH"
            state.trash.append(card)
    else:
        volatile = "VOLATILE" in program.tags or "volatile" in effect_types(program)
        if volatile:
            enemy_zones(state)["void"].append(snapshot_program(program))
        else:
            enemy_zones(state)["trash"].append(snapshot_program(program))
            _enemy_sent_to_trash_effects(state, program)

    state.log.append(
        LogEntry("PROGRAM_DECOMPILED", {"program_id": program.instance_id})
    )


def spawn_enemy(
    state: BattleState,
    enemy_id: str,
    next_id: Callable[[str], str],
    *,
    row: int | None = None,
    col: int | None = None,
    atk: int | None = None,
    hp: int | None = None,
    countdown: int | None | object = ...,
) -> Program | None:
    slots = empty_enemy_slots(state)
    if row is None or col is None:
        slot = state_choice(state, slots)
        if slot is None:
            return None
        row, col = slot
    elif state.enemy_board[row][col] is not None:
        return None
    catalog = state.runtime.get("enemy_catalog")
    base = get_default_countdown(enemy_id, catalog) if countdown is ... else countdown
    enemy = create_enemy(
        enemy_id,
        next_id("enemy"),
        row,
        col,
        base,
        catalog,
    )
    if atk is not None:
        enemy.atk = atk
    if hp is not None:
        enemy.hp = enemy.max_hp = max(1, hp)
    enemy.runtime["summoned_by_effect"] = True
    state.enemy_board[row][col] = enemy
    state.log.append(
        LogEntry(
            "ENEMY_SUMMONED",
            {"enemy_id": enemy_id, "instance_id": enemy.instance_id, "row": row, "col": col},
        )
    )
    on_enemy_spawned(state, enemy, next_id)
    return enemy


def attack_front(
    state: BattleState,
    enemy: Program,
    *,
    amount: int | None = None,
    hits: int = 1,
    damage_type: str = "PHYSICAL",
    ignore_suspend: bool = False,
) -> list[int]:
    from .resolver import damage_player_hp, deal_damage, front_most_in_column

    dealt: list[int] = []
    for _ in range(max(0, hits)):
        if (
            enemy.hp <= 0
            or (
                not ignore_suspend
                and enemy.runtime.get("suspend_turns", 0) > 0
            )
        ):
            break
        target = front_most_in_column(state, "PLAYER", enemy.col)
        attack_amount = enemy.atk if amount is None else amount
        if (
            enemy.def_id == "e016_Red_virus"
            and target is not None
            and not has_special_effects(target)
        ):
            attack_amount += 10
        if target is None:
            dealt.append(damage_player_hp(state, attack_amount, enemy.instance_id))
        else:
            dealt.append(deal_damage(state, enemy, target, attack_amount, damage_type))
        after_enemy_attack(state, enemy, target, dealt[-1])
    return dealt


def before_damage(
    state: BattleState,
    source: Program | None,
    target: Program,
    amount: int,
    damage_type: str,
) -> int:
    if not effects_enabled(target):
        return amount
    enemy_id = target.def_id
    source_has_effects = has_special_effects(source)

    if enemy_id in {
        "e012_Black_tlsm",
        "e029_White_tlsm",
        "e043_ZyriteFragment_z",
        "e056_VoidSpike_z",
        "e073_Lantern_dark",
        "e095_ZyriteFragment_z_",
    }:
        amount = min(amount, 1)
    if enemy_id in {"e021_Red_ghst", "e080_Soldier_"} and damage_type == "PHYSICAL":
        amount = min(amount, 1)
    if enemy_id in {"e016_Red_virus", "e099_Purple_virus"} and not source_has_effects:
        amount = 0
    if enemy_id == "e032_Miasma_ex":
        distinct = len({program.def_id for program in _enemy_programs(state)})
        amount = max(0, amount - distinct)
    if enemy_id in {"e038_Observer_sc", "e050_Zirus_z"}:
        if target.runtime.get("counter", 0) > 0:
            target.runtime["counter"] = 0
            amount = 0
        elif amount > 0:
            target.runtime["counter"] = 1
    if enemy_id == "e057_Zira_z_collision_second" and amount > 0:
        # The loss occurs after confirming this damage did not destroy it.
        target.runtime["lose_if_survives_damage"] = True
    if enemy_id == "e059_Afterimage":
        pass
    elif target.owner == "ENEMY" and any(
        ally.def_id == "e059_Afterimage" and effects_enabled(ally)
        for ally in _enemy_programs(state)
        if ally is not target
    ):
        amount = 0
    remi_active = any(
        ally.def_id == "e065_Remi_dark" and effects_enabled(ally)
        for ally in _enemy_programs(state)
    )
    if remi_active and target.runtime.get("counter", 0) > 0:
        target.runtime["counter"] -= 1
        amount = 0
    if enemy_id == "e069_MasterKobo_dark":
        counter = target.runtime.get("counter", 0)
        absorbed = min(counter, amount)
        target.runtime["counter"] = counter - absorbed
        amount -= absorbed
    demeter = next(
        (
            ally
            for ally in _enemy_programs(state)
            if ally.def_id == "e074_Demeter_dark" and effects_enabled(ally)
        ),
        None,
    )
    if demeter and target.owner == "ENEMY":
        counter = demeter.runtime.get("counter", 0)
        amount = max(0, amount - counter)
        if amount > 0 and counter > 0 and target is demeter:
            demeter.runtime["counter"] = counter - 1
    tsukuyomi = next(
        (
            ally
            for ally in _enemy_programs(state)
            if ally.def_id == "e087_Tsukuyomi_dark" and effects_enabled(ally)
        ),
        None,
    )
    if target.owner == "ENEMY" and tsukuyomi and tsukuyomi.runtime.get("counter", 0) not in {4, 8}:
        amount = max(0, amount - 5)
    if enemy_id == "e082_Griffin_dark":
        counter = target.runtime.get("counter", 0)
        amount = min(amount, counter)
        target.runtime["counter"] = max(0, counter - amount)
    elif target.owner == "ENEMY":
        griffin = next(
            (
                ally
                for ally in _enemy_programs(state)
                if ally.def_id == "e082_Griffin_dark" and effects_enabled(ally)
            ),
            None,
        )
        if griffin:
            griffin.runtime["counter"] = min(
                3, griffin.runtime.get("counter", 0) + amount
            )
            amount = 0
    if enemy_id == "e083_Treasure_dark":
        amount = 0
    if enemy_id == "e098_Zarakuri_z_":
        no_effect_players = sum(
            not has_special_effects(program) for program in _player_programs(state)
        )
        if no_effect_players != 3:
            amount = 0
    return max(0, amount)


def after_damage(
    state: BattleState,
    source: Program | None,
    target: Program,
    damage: int,
    damage_type: str,
) -> None:
    if damage <= 0:
        return
    if source and source.owner == "ENEMY" and effects_enabled(source):
        if source.def_id in {"e015_Blue_virus", "e099_Purple_virus"}:
            remove_special_effects(target)
        if source.def_id == "e022_Blue_ghst":
            random_move(state, target)
        if source.def_id == "e088_Moonlight" and source.hp > 0:
            # Real-game text (bossB9_minion_1): "If this card damages or is damaged by
            # another card, VOID that other card. This card must be on the field to resolve."
            if consume_unique_trigger(state, source, "moonlight"):
                void_program(state, target)
    if target.owner != "ENEMY" or not effects_enabled(target):
        return

    enemy_id = target.def_id
    if enemy_id == "e088_Moonlight" and target.hp > 0 and source is not None and source.owner == "PLAYER":
        if consume_unique_trigger(state, target, "moonlight"):
            void_program(state, source)
    if enemy_id in {"e004_Sentry2_sc", "e036_Predator_sc", "e060_Zira_z_fall_second"}:
        queue_enemy_reaction(state, "ATTACK_FRONT", target)
    if enemy_id == "e018_RailGun_sc":
        target.atk += 3
    if enemy_id in {"e021_Red_ghst", "e047_Zeaper_z", "e100_Zeaper_z_"}:
        random_move(state, target)
    if enemy_id == "e022_Blue_ghst" and source is not None:
        random_move(state, source)
    if enemy_id in {"e015_Blue_virus", "e099_Purple_virus"} and source is not None:
        remove_special_effects(source)
    if (
        enemy_id == "e028_Black_virus"
        and source
        and source.owner == "PLAYER"
        and not state.runtime.get("_suppress_black_virus_transform", False)
        and consume_unique_trigger(state, target, "black_virus")
    ):
        # EXECUTE_ROW removes the attacking card before pending triggers resolve,
        # so Black.virus dies without transforming it (game_analysis
        # mechanic_resolution_order.md §EXECUTE_ROW + card_texts.csv).
        _transform_player_to_black_virus(source)
    if enemy_id in {"e026_Disruptor_sc", "e027_Disruptor_sc__plus"}:
        _trash_player_deck_top(state)
    if enemy_id == "e044_Zlime_z":
        _spawn_variable_minion(state, "e045_Zlob_z", damage)
    if enemy_id == "e096_Zlime_z_":
        _spawn_variable_minion(state, "e097_Zlob_z_", damage)
    if enemy_id == "e056_VoidSpike_z":
        for ally in _enemy_programs(state):
            if ally is not target:
                ally.runtime["suspend_turns"] = max(
                    2, ally.runtime.get("suspend_turns", 0)
                )
    if enemy_id == "e057_Zira_z_collision_second":
        if target.hp > 0 and target.runtime.pop("lose_if_survives_damage", False):
            _lose(state, "zira_collision_second")
    if enemy_id == "e058_Zira_z_fall_first" and target.hp > 0:
        old_slot = (target.row, target.col)
        random_move(state, target)
        _spawn_at_slot(state, "e059_Afterimage", old_slot)
    if enemy_id == "e060_Zira_z_fall_second":
        target.runtime["suspend_turns"] = max(
            3, target.runtime.get("suspend_turns", 0)
        )
        target.runtime["counter"] = target.runtime.get("counter", 0) + 1
        if target.runtime["counter"] >= 12:
            target.runtime["counter"] = 0
            _damage_all_players(state, target, 10, "MAGIC")
            from .resolver import damage_player_hp
            damage_player_hp(state, 10, target.instance_id)

    # Interceptors react to any allied enemy taking effective damage.
    for interceptor in list(_enemy_programs(state)):
        if (
            interceptor.def_id == "e020_Interceptor_sc"
            and effects_enabled(interceptor)
            and consume_unique_trigger(state, interceptor, "interceptor")
        ):
            queue_enemy_reaction(state, "ATTACK_FRONT", interceptor)
    # Mirror shards use the damage value as temporary attack power.
    for shard in list(_enemy_programs(state)):
        if (
            shard is not target
            and target.def_id == "e024_MirrorShard_mw"
            and shard.def_id == "e024_MirrorShard_mw"
            and effects_enabled(shard)
            and consume_unique_trigger(state, shard, "mirror_shard")
        ):
            queue_enemy_reaction(
                state,
                "ATTACK_FRONT",
                shard,
                amount=damage,
            )


def before_player_attack(state: BattleState, source: Program) -> None:
    for enemy in list(_enemy_programs(state)):
        if not effects_enabled(enemy):
            continue
        if enemy.def_id in {"e048_Zcythe_z", "e101_Zcythe_z_"}:
            move_program(state, enemy, source.row, source.col, swap=True)
        elif enemy.def_id == "e102_Zagger_z_":
            step = -1 if enemy.col > source.col else 1
            row = min(state.config.board_rows - 1, enemy.row + 1)
            col = max(0, min(state.config.board_cols - 1, enemy.col + step))
            move_program(state, enemy, row, col, swap=True)


def after_enemy_attack(
    state: BattleState,
    enemy: Program,
    target: Program | None,
    damage: int,
) -> None:
    if not effects_enabled(enemy):
        return
    if (
        enemy.def_id == "e014_Blue_wrm"
        and damage > 0
        and consume_unique_trigger(state, enemy, "blue_worm")
    ):
        from .resolver import deal_damage

        for program in list(_player_programs(state)):
            if program is not target and program.row == enemy.row:
                deal_damage(state, enemy, program, 1, "MAGIC")
    if enemy.def_id == "e023_Chandelier_mw":
        enemy.atk = enemy.runtime.get("base_atk", 1)
    if (
        enemy.def_id == "e066_Note"
        and target is not None
        and target.hp > 0
        and consume_unique_trigger(state, enemy, "note")
    ):
        from .resolver import damage_player_hp

        damage_player_hp(state, 2, enemy.instance_id)
    if (
        enemy.def_id == "e076_Persephone_dark"
        and damage >= 0
        and consume_unique_trigger(state, enemy, "persephone")
    ):
        from .resolver import is_covered

        # Real-game text: "If this card deals 0 or more damage by attacking,
        # VOID all other EXPOSED cards on your opponent's field."
        # Both the attacked target AND covered back-row units survive!
        exposed_others = [
            program
            for program in _player_programs(state)
            if program is not target
            and not is_covered(state, program)
            and not program.runtime.get("guarded", False)
        ]
        for program in exposed_others:
            void_program(state, program)
    if enemy.def_id == "e089_Decima_dark":
        # Real-game text (bossB10_2): "If your opponent has equal or more total cards
        # in their hand and field than you do on your field, after this card attacks,
        # DECOMPILE all other cards on the field." (DECOMPILE = send to TRASH, not VOID.)
        if len(state.hand) + len(_player_programs(state)) >= len(_enemy_programs(state)):
            # [2] DECOMPILE all other cards on the field.  DECOMPILE sends
            # cards to their owner's trash without triggering destruction.
            for program in list(_player_programs(state)) + list(_enemy_programs(state)):
                if program is not enemy:
                    decompile_program(state, program)


def on_player_card_played(
    state: BattleState,
    program: Program,
    next_id: Callable[[str], str],
) -> None:
    for enemy in list(_enemy_programs(state)):
        if not effects_enabled(enemy):
            continue
        if enemy.def_id == "e033_Daggers_ex" and consume_unique_trigger(
            state, enemy, "daggers"
        ):
            queue_enemy_reaction(state, "DAGGERS_ATTACK", enemy)
        elif (
            enemy.def_id == "e074_Demeter_dark"
            and enemy.runtime.get("counter", 0) > 0
            and consume_unique_trigger(state, enemy, "demeter")
        ):
            queue_enemy_reaction(state, "ATTACK_FRONT", enemy)
        elif enemy.def_id == "e085_Amaterasu_dark" and consume_unique_trigger(
            state, enemy, "amaterasu"
        ):
            counter = enemy.runtime.get("counter", 0)
            value = max(1, counter)
            spawn_enemy(
                state,
                "e086_SpiritEmber",
                next_id,
                atk=value,
                hp=value,
            )
            enemy.runtime["counter"] = counter + 1
        elif enemy.def_id == "e087_Tsukuyomi_dark":
            _advance_tsukuyomi(enemy)


def on_player_effect_triggered(state: BattleState, source: Program | None) -> None:
    if source is None or source.owner != "PLAYER":
        return
    for enemy in list(_enemy_programs(state)):
        if not effects_enabled(enemy):
            continue
        if (
            enemy.def_id == "e037_Guillotine_ex"
            and len(_player_programs(state)) >= 5
            and consume_unique_trigger(state, enemy, "guillotine")
        ):
            _damage_all_players(state, enemy, 2, "MAGIC")
        if enemy.def_id == "e038_Observer_sc":
            _void_player_cards_by_def_id(
                state, source.def_id, exclude_instance_id=source.instance_id
            )


def on_cards_drawn(state: BattleState, count: int) -> None:
    if count <= 0:
        return
    for enemy in _enemy_programs(state):
        if enemy.def_id == "e025_Guardian_sc" and effects_enabled(enemy):
            enemy.atk += count


def on_turn_draw(state: BattleState) -> None:
    for enemy in _enemy_programs(state):
        if enemy.def_id == "e087_Tsukuyomi_dark" and effects_enabled(enemy):
            _advance_tsukuyomi(enemy)


def on_card_moved(state: BattleState, program: Program) -> None:
    for enemy in list(_enemy_programs(state)):
        if not effects_enabled(enemy):
            continue
        if enemy.def_id == "e023_Chandelier_mw" and consume_unique_trigger(
            state, enemy, "chandelier"
        ):
            enemy.runtime.setdefault("base_atk", enemy.atk)
            enemy.atk += 1
        if enemy.def_id == "e075_BlackThorns" and program.owner == "PLAYER":
            from .resolver import deal_damage
            deal_damage(state, enemy, program, 1, "MAGIC")
        if (
            enemy.def_id == "e036_Predator_sc"
            and program.owner == "PLAYER"
            and program.hp < program.max_hp
            and consume_unique_trigger(state, enemy, "predator")
        ):
            queue_enemy_reaction(
                state,
                "PREDATOR_MOVE_ATTACK",
                enemy,
                target_id=program.instance_id,
            )
        if (
            enemy.def_id == "e089_Decima_dark"
            and program.owner == "PLAYER"
            and consume_unique_trigger(state, enemy, "decima_move")
        ):
            old_slot = (enemy.row, enemy.col)
            random_move(state, enemy)
            _revive_enemy_trash_top(state, old_slot)
    if program.def_id == "e063_Corruption" and program.owner == "ENEMY":
        board = state.enemy_board
        if board[program.row][program.col] is program:
            board[program.row][program.col] = None
        enemy_zones(state)["deck"].append(snapshot_program(program))
        state_shuffle(state, enemy_zones(state)["deck"])


def on_enemy_spawned(
    state: BattleState,
    enemy: Program,
    next_id: Callable[[str], str],
) -> None:
    enemy.runtime.setdefault("base_atk", enemy.atk)
    module_count = _boss_module_count(enemy)
    if module_count > 0:
        enemy.runtime.setdefault("boss_action_index", 0)
        enemy.runtime["boss_module_count"] = module_count
        enemy.runtime["boss_next_action"] = "MODULE_1"
    if not effects_enabled(enemy):
        return
    if enemy.def_id == "CorruptedBit":
        state.alert.value = 0
        state.alert.level = 0
        state.alert.warning = False
        state.log.append(
            LogEntry(
                "THREAT_CLEARED",
                {"source_id": enemy.instance_id, "def_id": enemy.def_id},
            )
        )
    if enemy.def_id in {"e039_CryptCache", "e040_BitCache", "e040_BitCache_section0", "e041_SourceCache"}:
        count = 5 if enemy.def_id == "e041_SourceCache" else 1
        state.runtime["drop_items"] = state.runtime.get("drop_items", 0) + count
    if enemy.def_id == "e005__":
        _decompile_all_player_cards(state)
    if enemy.def_id in {"e090_Ignis_dark", "e091_Gravitas_dark", "e092_Creo_dark"}:
        amount = sum(
            ally.hp for ally in _enemy_programs(state) if ally.def_id == enemy.def_id
        )
        if enemy.def_id == "e090_Ignis_dark":
            attack_front(state, enemy, amount=amount)
        elif enemy.def_id == "e091_Gravitas_dark":
            _damage_all_players(state, enemy, amount, "MAGIC")
        else:
            removed = 0
            for _ in range(amount):
                if state.deck:
                    card = state.deck.pop()
                    discard_player_card(state, card)
                    removed += 1
            if removed < amount:
                from .resolver import damage_player_hp
                damage_player_hp(state, amount - removed, enemy.instance_id)


def before_enemy_death(state: BattleState, enemy: Program) -> bool:
    """Return True when normal death should be replaced/cancelled."""
    # Boss cleanup is a forced death. Summons cannot revive, transform, or
    # replace this death, otherwise the boss wave could never clear itself.
    if enemy.runtime.get("boss_cleanup_death", False):
        return False
    if not effects_enabled(enemy):
        return False
    if enemy.def_id == "e055_Zira_z_collision_first":
        _transform_enemy(state, enemy, "e057_Zira_z_collision_second")
        return True
    if enemy.def_id in {"e090_Ignis_dark", "e091_Gravitas_dark", "e092_Creo_dark"}:
        if enemy.max_hp < 2:
            enemy.max_hp += 1
            enemy.hp = enemy.max_hp
            return True
        void_program(state, enemy)
        return True
    return False


def clear_boss_summons(
    state: BattleState,
    boss: Program,
) -> list[str]:
    """Remove every enemy boss minion/part after a boss leaves the board.

    Boss-death cleanup is a removal, not a normal destruction: the removed
    summons do not trigger on-death/on-destroyed effects and are not counted
    as destroyed cards.  This matches the C++ engine and the real game.
    Player-side programs are left alone, as in the C++ reference.
    """
    if boss.runtime.get("enemy_metadata", {}).get("role") != "boss":
        return []

    queued: list[str] = []
    for program in list(_enemy_programs(state)):
        role = program.runtime.get("enemy_metadata", {}).get("role")
        if (
            role not in {"boss_minion", "boss_part"}
            and not program.runtime.get("summoned_by_effect", False)
        ):
            continue
        if state.enemy_board[program.row][program.col] is program:
            state.enemy_board[program.row][program.col] = None
        state.pending_deaths = [
            item for item in state.pending_deaths if item != program.instance_id
        ]
        program.hp = 0
        queued.append(program.instance_id)

    if queued:
        state.log.append(
            LogEntry(
                "BOSS_SUMMONS_CLEARED",
                {
                    "boss_id": boss.instance_id,
                    "boss_def_id": boss.def_id,
                    "summon_ids": queued,
                },
            )
        )
    return queued


def after_enemy_death(
    state: BattleState,
    enemy: Program,
    next_id: Callable[[str], str] | None,
) -> None:
    if not effects_enabled(enemy):
        return
    from .resolver import damage_player_hp, deal_damage

    enemy_id = enemy.def_id
    if enemy_id == "e017_Mine_sc":
        for program in list(_player_programs(state)) + list(_enemy_programs(state)):
            deal_damage(state, enemy, program, 1, "MAGIC")
    elif enemy_id == "e019_Artillery_sc":
        for ally in _enemy_programs(state):
            if ally.def_id == enemy_id:
                ally.atk += 1
    elif enemy_id == "e030_Pathogen_mw":
        _discard_and_redraw_hand(state)
    elif enemy_id == "e034_Venom_mw":
        zones = enemy_zones(state)
        zones["trash"] = [
            item for item in zones["trash"] if item["instance_id"] != enemy.instance_id
        ]
        state.deck.append(
            CardInstance(
                enemy.instance_id,
                enemy.def_id,
                "DECK",
                {"captured_enemy_card": True},
            )
        )
    elif enemy_id == "e035_Trance_ex":
        _all_enemy_attack_or_life_damage(state, enemy)
    elif enemy_id == "e049_Zandle_z":
        pass
    elif enemy_id == "e054_Zingularity_z":
        for ally in list(_enemy_programs(state)):
            deal_damage(state, enemy, ally, 2, "MAGIC")
        damage_player_hp(state, 2, enemy.instance_id)
    elif enemy_id == "e063_Corruption":
        damage_player_hp(state, 2, enemy.instance_id)
    if enemy_id in {"e048_Zcythe_z", "e101_Zcythe_z_", "e102_Zagger_z_"}:
        for ally in _enemy_programs(state):
            ally.atk += 10

    for plasma in _enemy_programs(state):
        if plasma.def_id == "e067_Plasma_dark" and effects_enabled(plasma):
            plasma.runtime["counter"] = plasma.runtime.get("counter", 0) + 1
            if plasma.runtime["counter"] >= 8:
                plasma.runtime["counter"] = 0
                _damage_all_players(state, plasma, 1, "MAGIC")
                for ally in list(_enemy_programs(state)):
                    deal_damage(state, plasma, ally, 1, "MAGIC")
    for lorado in _enemy_programs(state):
        if lorado.def_id == "e078_Lorado_dark" and effects_enabled(lorado):
            lorado.runtime["counter"] = lorado.runtime.get("counter", 0) + 1
            if lorado.runtime["counter"] >= 8:
                lorado.runtime["counter"] = 0
                for ally in list(_enemy_programs(state)):
                    attack_front(state, ally)
    for master in _enemy_programs(state):
        if (
            master.def_id == "e069_MasterKobo_dark"
            and effects_enabled(master)
            and consume_unique_trigger(state, master, "masterkobo")
        ):
            for ally in list(_enemy_programs(state)):
                if ally is not master:
                    resolve_enemy_manual(state, ally, next_id)
    _copy_white_talismans_from_death(state, enemy)
    _revive_zombie_from_trash(state, enemy, next_id)
    _notify_any_card_destroyed(state, enemy)


def resolve_corrupted_bit(state: BattleState, enemy: Program) -> None:
    """Clear the threat gauge, then remove the module without a destroy trigger."""
    state.alert.value = 0
    state.alert.level = 0
    state.alert.warning = False
    state.log.append(
        LogEntry(
            "THREAT_CLEARED",
            {"source_id": enemy.instance_id, "def_id": enemy.def_id},
        )
    )
    if state.enemy_board[enemy.row][enemy.col] is enemy:
        state.enemy_board[enemy.row][enemy.col] = None
    enemy_zones(state)["trash"].append(snapshot_program(enemy))
    state.log.append(
        LogEntry(
            "CORRUPTED_BIT_SELF_DESTRUCT",
            {"source_id": enemy.instance_id, "def_id": enemy.def_id},
        )
    )


def resolve_enemy_manual(
    state: BattleState,
    enemy: Program,
    next_id: Callable[[str], str] | None,
) -> None:
    if not effects_enabled(enemy) or enemy.runtime.get("suspend_turns", 0) > 0:
        return
    next_id = next_id or _fallback_next_id(state)
    enemy_id = enemy.def_id

    if enemy_id == "e012_Black_tlsm":
        target = state.player_board[enemy.row][enemy.col]
        if target:
            if has_special_effects(target):
                remove_special_effects(target)
            else:
                target.hp = 0
                from .resolver import mark_for_death
                mark_for_death(state, target)
    elif enemy_id in {"e013_Red_wrm", "e031_Zombie_mw", "e038_Observer_sc", "e050_Zirus_z", "e070_Katana_dark"}:
        attack_front(state, enemy, hits=2)
    elif enemy_id in {"e030_Pathogen_mw", "e032_Miasma_ex"}:
        _damage_all_players(state, enemy, 1, "MAGIC")
    elif enemy_id == "e028_Black_virus":
        from .resolver import damage_player_hp
        damage_player_hp(state, 2, enemy.instance_id)
    elif enemy_id in {"e039_CryptCache", "e040_BitCache", "e040_BitCache_section0", "e041_SourceCache", "e064_Zira_z_fall_final"}:
        void_program(state, enemy)
    elif enemy_id == "e034_Venom_mw":
        from .resolver import damage_player_hp, mark_for_death
        damage_player_hp(state, 3, enemy.instance_id)
        enemy.hp = 0
        mark_for_death(state, enemy)
    elif enemy_id == "e035_Trance_ex":
        _all_enemy_attack_or_life_damage(state, enemy)
    elif enemy_id in {"e042_Zyrite_z", "e094_Zyrite_z_"}:
        mode = enemy.runtime.get("manual_mode", 0)
        enemy.runtime["manual_mode"] = 1 - mode
        if mode == 1:
            _damage_all_players(state, enemy, 1, "MAGIC")
            if enemy_id == "e094_Zyrite_z_":
                for ally in _enemy_programs(state):
                    ally.hp = min(ally.max_hp, ally.hp + 5)
                enemy.runtime["counter"] = enemy.runtime.get("counter", 0) + 1
            return
        minion = "e043_ZyriteFragment_z" if enemy_id == "e042_Zyrite_z" else "e095_ZyriteFragment_z_"
        counter = enemy.runtime.get("counter", 0)
        summon_boss_minions(state, enemy, "manual", next_id)
        if enemy_id == "e094_Zyrite_z_":
            for ally in _enemy_programs(state):
                ally.hp = min(ally.max_hp, ally.hp + 5)
            enemy.runtime["counter"] = counter + 1
    elif enemy_id in {"e044_Zlime_z", "e096_Zlime_z_"}:
        _damage_all_players(state, enemy, 1, "MAGIC")
        if enemy_id == "e096_Zlime_z_":
            slots = empty_enemy_slots(state)
            hp = max(1, len(slots) * 2)
            for _ in range(max(0, len(slots) - 1)):
                spawn_enemy(state, "e097_Zlob_z_", next_id, hp=hp)
    elif enemy_id in {"e046_Zarakuri_z", "e098_Zarakuri_z_"}:
        if enemy_id == "e098_Zarakuri_z_":
            enemy.runtime["counter"] = enemy.runtime.get("counter", 0) + 1
        summon_boss_minions(state, enemy, "manual", next_id)
        enemy_zones(state)["trash"].clear()
        destroyed = 0
        for program in list(_player_programs(state)):
            if not has_special_effects(program):
                program.hp = 0
                from .resolver import mark_for_death
                mark_for_death(state, program)
                destroyed += 1
        if destroyed:
            from .resolver import damage_player_hp
            damage_player_hp(state, destroyed * 2, enemy.instance_id)
        if enemy_id == "e046_Zarakuri_z":
            _capture_player_board(state)
    elif enemy_id in {"e047_Zeaper_z", "e100_Zeaper_z_"}:
        summon_boss_minions(state, enemy, "manual", next_id)
        if enemy_id == "e047_Zeaper_z":
            attack_front(state, enemy, hits=3)
        else:
            attack_front(state, enemy, hits=4)
    elif enemy_id == "e049_Zandle_z":
        _lose(state, "zandle_manual")
    elif enemy_id == "e051_ZightArm_z":
        _damage_all_players(state, enemy, 1, "MAGIC")
        summon_boss_minions(state, enemy, "manual", next_id)
    elif enemy_id == "e052_ZeftArm_z":
        _discard_and_redraw_hand(state)
        summon_boss_minions(state, enemy, "manual", next_id)
    elif enemy_id in {"e055_Zira_z_collision_first", "e057_Zira_z_collision_second", "e060_Zira_z_fall_second"}:
        _lose(state, f"{enemy_id}_manual")
    elif enemy_id == "e058_Zira_z_fall_first":
        attack_front(state, enemy, amount=1, hits=4)
    elif enemy_id == "e061_Zira_z_fall_third":
        corruption_count = sum(
            card.def_id == "e063_Corruption" for card in state.trash
        )
        count = 4 if corruption_count >= 5 else 3
        for _ in range(count):
            atk = state_choice(state, [1, 2, 3, 4])
            hp = state_choice(state, [2, 3, 4, 8 if corruption_count >= 5 else 5])
            spawn_enemy(state, "e062_ShadowSabre", next_id, atk=atk, hp=hp)
        random_move(state, enemy)
        _spawn_enemy_over_player_slot(state, "e063_Corruption", None)
    elif enemy_id == "e065_Remi_dark":
        for _ in range(3):
            spawned = spawn_enemy(state, "e066_Note", next_id)
            if spawned:
                spawned.runtime["counter"] = state_choice(state, [1, 2])
        for program in _player_programs(state) + _enemy_programs(state):
            program.runtime["counter"] = min(
                2, program.runtime.get("counter", 0) + 1
            )
    elif enemy_id == "e067_Plasma_dark":
        mode = enemy.runtime.get("manual_mode", 0)
        enemy.runtime["manual_mode"] = 1 - mode
        if mode == 0:
            summon_boss_minions(state, enemy, "manual", next_id)
            _damage_player_hand(state, 1)
        else:
            amount = max(1, enemy.runtime.get("counter", 0))
            _damage_all_players(state, enemy, amount, "MAGIC")
    elif enemy_id == "e069_MasterKobo_dark":
        count = 3 if enemy.runtime.get("counter", 0) else 2
        minions = ["e070_Katana_dark", "e071_Bow_dark", "e072_Kunai_dark", "e073_Lantern_dark"]
        for _ in range(count):
            spawn_enemy(state, state_choice(state, minions), next_id)
        enemy.runtime["counter"] = min(5, enemy.runtime.get("counter", 0) + 5)
    elif enemy_id == "e071_Bow_dark":
        attack_front(state, enemy, amount=6)
    elif enemy_id == "e072_Kunai_dark":
        _damage_all_players(state, enemy, 1, "PHYSICAL")
    elif enemy_id == "e073_Lantern_dark":
        spawn_enemy(
            state,
            state_choice(state, ["e070_Katana_dark", "e071_Bow_dark", "e072_Kunai_dark"]),
            next_id,
        )
    elif enemy_id == "e074_Demeter_dark":
        hp = max(1, len(empty_player_slots(state)) * 2)
        spawn_enemy(state, "e075_BlackThorns", next_id, hp=hp)
        _damage_all_players(state, enemy, 1, "MAGIC")
        enemy.runtime["counter"] = min(3, enemy.runtime.get("counter", 0) + 3)
    elif enemy_id == "e076_Persephone_dark":
        count = max(1, enemy.atk)
        for _ in range(count):
            spawn_enemy(state, "e077_Thorn", next_id, hp=count)
        enemy.atk += 1
    elif enemy_id == "e078_Lorado_dark":
        count = max(2, len(_player_programs(state)))
        soldiers = ["e079_Soldier_", "e080_Soldier_", "e081_Soldier_"]
        for _ in range(count):
            spawn_enemy(state, state_choice(state, soldiers), next_id)
        for _ in range(max(1, enemy.runtime.get("counter", 0))):
            attack_front(state, enemy)
    elif enemy_id == "e082_Griffin_dark":
        for card in state.trash:
            card.zone = "DECK"
        state.deck.extend(state.trash)
        state.trash.clear()
        state_shuffle(state, state.deck)
        _push_player_board_back(state)
        _draw_to_five(state)
    elif enemy_id == "e083_Treasure_dark":
        count = max(1, enemy.runtime.get("counter", 0))
        for _ in range(count):
            spawn_enemy(state, "e084_Curse", next_id)
        enemy.runtime["counter"] = min(8, enemy.runtime.get("counter", 0) + 1)
    elif enemy_id == "e085_Amaterasu_dark":
        minions = [
            ally
            for ally in list(_enemy_programs(state))
            if ally is not enemy
        ]
        for ally in minions:
            ally.hp = 0
            from .resolver import mark_for_death
            mark_for_death(state, ally)
        if minions:
            from .resolver import damage_player_hp
            damage_player_hp(state, len(minions) * 2, enemy.instance_id)
        for _ in range(3):
            spawn_enemy(state, "e086_SpiritEmber", next_id)
        amount = max(1, enemy.runtime.get("counter", 0))
        _damage_all_players(state, enemy, amount, "MAGIC")
        enemy.runtime["counter"] = 0
    elif enemy_id == "e087_Tsukuyomi_dark":
        count = enemy.runtime.get("counter", 0)
        summon_count = count if count in {4, 8} else 2
        for _ in range(summon_count):
            spawn_enemy(
                state, "e088_Moonlight", next_id, atk=enemy.atk, hp=enemy.atk
            )
    elif enemy_id == "e089_Decima_dark":
        _revive_all_enemy_trash(state, next_id)
        for spell in ("e090_Ignis_dark", "e091_Gravitas_dark", "e092_Creo_dark"):
            enemy_zones(state)["trash"].append({"def_id": spell})


_BOSS_MODULE_COUNTS = {
    "e042_Zyrite_z": 2,
    "e044_Zlime_z": 1,
    "e094_Zyrite_z_": 2,
    "e096_Zlime_z_": 2,
}


def _boss_module_count(boss: Program) -> int:
    explicit = _BOSS_MODULE_COUNTS.get(boss.def_id)
    if explicit is not None:
        return explicit
    metadata = boss.runtime.get("enemy_metadata", {})
    if metadata.get("role") == "boss" and "manual" in effect_types(boss):
        return 1
    return 0


def _boss_has_attack_step(boss: Program) -> bool:
    if boss.atk > 0:
        return True
    metadata = boss.runtime.get("enemy_metadata", {})
    return bool(
        metadata.get("can_increase_attack", False)
        or boss.runtime.get("can_increase_attack", False)
    )


def resolve_boss_countdown_action(
    state: BattleState,
    boss: Program,
    next_id: Callable[[str], str] | None,
) -> str:
    """Advance one timer-zero step: modules in order, then normal attack."""
    next_id = next_id or _fallback_next_id(state)
    module_count = _boss_module_count(boss)
    action_index = int(boss.runtime.get("boss_action_index", 0))
    if action_index < module_count:
        _resolve_boss_module(state, boss, action_index, next_id)
        next_action_index = action_index + 1
        if next_action_index >= module_count and not _boss_has_attack_step(boss):
            boss.runtime["boss_action_index"] = 0
            boss.runtime["boss_next_action"] = "MODULE_1"
        else:
            boss.runtime["boss_action_index"] = next_action_index
            boss.runtime["boss_next_action"] = (
                f"MODULE_{action_index + 2}"
                if next_action_index < module_count
                else "ATTACK"
            )
        state.log.append(
            LogEntry(
                "BOSS_MODULE",
                {
                    "source_id": boss.instance_id,
                    "def_id": boss.def_id,
                    "module_index": action_index + 1,
                    "module_count": module_count,
                },
            )
        )
        return f"MODULE_{action_index + 1}"

    if not _boss_has_attack_step(boss):
        boss.runtime["boss_action_index"] = 0
        boss.runtime["boss_next_action"] = "MODULE_1"
        return resolve_boss_countdown_action(state, boss, next_id)

    attack_front(state, boss)
    boss.runtime["boss_action_index"] = 0
    boss.runtime["boss_next_action"] = "MODULE_1"
    state.log.append(
        LogEntry(
            "BOSS_ATTACK",
            {"source_id": boss.instance_id, "def_id": boss.def_id},
        )
    )
    return "ATTACK"


def _resolve_boss_module(
    state: BattleState,
    boss: Program,
    module_index: int,
    next_id: Callable[[str], str],
) -> None:
    if boss.def_id == "e042_Zyrite_z":
        if module_index == 0:
            for _ in range(2):
                spawn_enemy(state, "e043_ZyriteFragment_z", next_id)
        else:
            _damage_all_players(state, boss, 1, "MAGIC")
        return

    if boss.def_id == "e044_Zlime_z":
        _damage_all_players(state, boss, 1, "MAGIC")
        return

    if boss.def_id == "e094_Zyrite_z_":
        if module_index == 0:
            counter = boss.runtime.get("counter", 0)
            for _ in range(2):
                fragment = spawn_enemy(
                    state, "e095_ZyriteFragment_z_", next_id
                )
                if fragment:
                    fragment.max_hp += counter
                    fragment.hp += counter
        else:
            for ally in _enemy_programs(state):
                ally.hp = min(ally.max_hp, ally.hp + 5)
            boss.runtime["counter"] = boss.runtime.get("counter", 0) + 1
        return

    if boss.def_id == "e096_Zlime_z_":
        if module_index == 0:
            slots = empty_enemy_slots(state)
            hp = max(1, len(slots) * 2)
            for _ in range(max(0, len(slots) - 1)):
                spawn_enemy(state, "e097_Zlob_z_", next_id, hp=hp)
        else:
            _damage_all_players(state, boss, 1, "MAGIC")
        return

    resolve_enemy_manual(state, boss, next_id)


def on_turn_end(state: BattleState) -> None:
    for enemy in list(_enemy_programs(state)):
        suspended = enemy.runtime.get("suspend_turns", 0)
        if suspended > 0:
            enemy.runtime["suspend_turns"] = suspended - 1
        if enemy.def_id == "e055_Zira_z_collision_first" and effects_enabled(enemy):
            enemy.hp = enemy.max_hp


def on_reprogram_used(state: BattleState) -> None:
    """Scenario hook; the simulator still does not implement Reprogram itself."""
    for enemy in _enemy_programs(state):
        if enemy.def_id == "e050_Zirus_z" and effects_enabled(enemy):
            enemy.atk += 1


def resolve_enemy_execute(state: BattleState, enemy: Program) -> None:
    if enemy.def_id == "e034_Venom_mw" and effects_enabled(enemy):
        from .resolver import damage_player_hp
        damage_player_hp(state, 2, enemy.instance_id)


def on_player_program_destroyed(state: BattleState, program: Program) -> None:
    if program.def_id == "e103_Soul":
        _lose(state, "soul_to_trash")
    _notify_any_card_destroyed(state, program)


def _enemy_programs(state: BattleState) -> list[Program]:
    # Player-originated multi-target commands use bottom-to-top, left-to-right.
    return [
        program
        for row in range(state.config.board_rows - 1, -1, -1)
        for col in range(state.config.board_cols)
        if (program := state.enemy_board[row][col]) is not None
    ]


def _player_programs(state: BattleState) -> list[Program]:
    # Both sides resolve from the row nearest the center (front, sim row 1)
    # toward the back, left-to-right within each row.
    return [
        program
        for row in range(state.config.board_rows - 1, -1, -1)
        for col in range(state.config.board_cols)
        if (program := state.player_board[row][col]) is not None
    ]


def _damage_all_players(
    state: BattleState, source: Program, amount: int, damage_type: str
) -> None:
    from .resolver import deal_damage
    for program in list(_player_programs(state)):
        deal_damage(state, source, program, amount, damage_type)


def _trash_player_deck_top(state: BattleState) -> None:
    if state.deck:
        discard_player_card(state, state.deck.pop())


def _transform_player_to_black_virus(program: Program) -> None:
    # Real-game text (Black.virus): "Cards that damage this card transform into this card,
    # but have no level and do not have this effect." + shared.volatile (VOID on leaving field).
    program.def_id = "e028_Black_virus"
    program.name = "Black.virus"
    program.level = 0
    program.atk = 0
    program.hp = program.max_hp = 1
    program.tags = {"TRANSFORMED", "NO_EFFECT", "VOLATILE"}
    program.runtime = {"effects_removed": True, "transformed_from_enemy": True}


def _spawn_variable_minion(state: BattleState, enemy_id: str, hp: int) -> None:
    spawn_enemy(state, enemy_id, _fallback_next_id(state), hp=max(1, hp))


def _spawn_at_slot(
    state: BattleState, enemy_id: str, slot: tuple[int, int]
) -> None:
    spawn_enemy(state, enemy_id, _fallback_next_id(state), row=slot[0], col=slot[1])


def _spawn_enemy_over_player_slot(
    state: BattleState, enemy_id: str, col: int | None
) -> None:
    slots = [(0, col)] if col is not None else empty_player_slots(state)
    slot = state_choice(state, slots)
    if slot is None:
        return
    row, chosen_col = slot
    occupant = state.player_board[row][chosen_col]
    if occupant is not None:
        void_program(state, occupant)
    # Enemy-created hostile cards on the player side are represented as
    # effectless player-owned Programs so existing board serialization works.
    catalog = state.runtime.get("enemy_catalog")
    hostile = create_enemy(
        enemy_id,
        _fallback_next_id(state)("hostile"),
        row,
        chosen_col,
        get_default_countdown(enemy_id, catalog),
        catalog,
    )
    hostile.owner = "PLAYER"
    hostile.runtime["hostile_on_player_board"] = True
    hostile.runtime["summoned_by_effect"] = True
    state.player_board[row][chosen_col] = hostile


def _spawn_soul_on_player_board(state: BattleState, enemy: Program) -> None:
    _spawn_enemy_over_player_slot(state, "e103_Soul", enemy.col)


def _discard_and_redraw_hand(state: BattleState) -> None:
    count = len(state.hand)
    for card in state.hand:
        discard_player_card(state, card)
    state.hand.clear()
    draw_cards(state, count)


def _all_enemy_attack_or_life_damage(state: BattleState, source: Program) -> None:
    attackers = [enemy for enemy in _enemy_programs(state) if enemy.atk > 0]
    if attackers:
        for enemy in attackers:
            attack_front(state, enemy)
    else:
        from .resolver import damage_player_hp
        damage_player_hp(state, 1, source.instance_id)


def _void_player_cards_by_def_id(
    state: BattleState, def_id: str, exclude_instance_id: str | None = None
) -> None:
    for zone in (state.hand, state.deck, state.trash):
        matches = [
            card
            for card in zone
            if card.def_id == def_id and card.instance_id != exclude_instance_id
        ]
        for card in matches:
            zone.remove(card)
            card.zone = "VOID"
            state.void.append(card)
    for program in list(_player_programs(state)):
        if program.def_id == def_id and program.instance_id != exclude_instance_id:
            void_program(state, program)


def _advance_tsukuyomi(enemy: Program) -> None:
    counter = enemy.runtime.get("counter", 0) + 1
    if counter >= 8:
        counter = 0
        enemy.atk += 1
    enemy.runtime["counter"] = counter


def _push_player_board_back(state: BattleState) -> None:
    # Real-game text (bossB6_1): "push all your opponent's cards back one row.
    # Cards that were in the back row are returned to the deck."
    # In checkmate_sim (resolver.py:134), row 1 is FRONT and row 0 is BACK.
    for col in range(state.config.board_cols):
        back = state.player_board[0][col]
        front = state.player_board[1][col]
        if back is not None:
            state.player_board[0][col] = None
            if "VOLATILE" in back.tags or "ABILITY" in back.tags:
                state.void.append(
                    CardInstance(back.instance_id, back.def_id, "VOID", deepcopy(back.runtime))
                )
            else:
                state.deck.append(
                    CardInstance(back.instance_id, back.def_id, "DECK", deepcopy(back.runtime))
                )
        if front is not None:
            state.player_board[1][col] = None
            state.player_board[0][col] = front
            front.row = 0


def _draw_to_five(state: BattleState) -> None:
    count = max(0, 5 - len(state.hand))
    draw_cards(state, count)


def _decompile_all_player_cards(state: BattleState) -> None:
    for zone in (state.hand, state.deck):
        for card in list(zone):
            card.runtime["effects_removed"] = True
            discard_player_card(state, card)
        zone.clear()
    for program in list(_player_programs(state)):
        board = state.player_board
        if board[program.row][program.col] is program:
            board[program.row][program.col] = None
        card = CardInstance(
            program.instance_id,
            program.def_id,
            "VOID" if "ABILITY" in program.tags else "TRASH",
            {"effects_removed": True},
        )
        if "ABILITY" in program.tags:
            state.void.append(card)
        else:
            state.trash.append(card)


def _capture_player_board(state: BattleState) -> None:
    for program in list(_player_programs(state)):
        slots = empty_enemy_slots(state)
        if not slots:
            break
        state.player_board[program.row][program.col] = None
        row, col = slots[0]
        program.owner = "ENEMY"
        program.row, program.col = row, col
        remove_special_effects(program)
        state.enemy_board[row][col] = program


def _damage_player_hand(state: BattleState, amount: int) -> None:
    destroyed: list[CardInstance] = []
    for card in state.hand:
        try:
            max_hp = get_card_def(card.def_id).hp
        except ValueError:
            max_hp = 1
        hp = card.runtime.get("hand_hp", max_hp) - amount
        card.runtime["hand_hp"] = hp
        if hp <= 0:
            destroyed.append(card)
    for card in destroyed:
        state.hand.remove(card)
        discard_player_card(state, card)


def _enemy_sent_to_trash_effects(state: BattleState, program: Program) -> None:
    """Effects triggered by a card being sent from field to enemy trash."""
    if program.def_id in {"e048_Zcythe_z", "e101_Zcythe_z_", "e102_Zagger_z_"}:
        for ally in _enemy_programs(state):
            ally.atk += 10
    _copy_white_talismans_from_death(state, program)


def _copy_white_talismans_from_death(
    state: BattleState, destroyed: Program
) -> None:
    if destroyed.level < 1 or destroyed.def_id == "e029_White_tlsm":
        return
    for talisman in list(_enemy_programs(state)):
        if talisman.def_id == "e029_White_tlsm" and effects_enabled(talisman):
            old_id = talisman.instance_id
            copy_program = deepcopy(destroyed)
            copy_program.instance_id = old_id
            copy_program.row, copy_program.col = talisman.row, talisman.col
            copy_program.hp = max(1, copy_program.hp)
            state.enemy_board[talisman.row][talisman.col] = copy_program


def _revive_zombie_from_trash(
    state: BattleState,
    destroyed: Program,
    next_id: Callable[[str], str] | None,
) -> None:
    if destroyed.def_id == "e031_Zombie_mw" or next_id is None:
        return
    trash = enemy_zones(state)["trash"]
    # Every eligible Zombie.mw copy triggers on the destruction; revive all of
    # them (up to available empty slots), not just one.
    while empty_enemy_slots(state):
        zombie = next(
            (
                item
                for item in trash
                if item.get("def_id") == "e031_Zombie_mw"
                and item.get("runtime", {}).get("destroyed_turn") != state.turn_index
                and item.get("runtime", {}).get("unique_zombie_turn") != state.turn_index
            ),
            None,
        )
        if zombie is None:
            break
        trash.remove(zombie)
        revived = spawn_enemy(state, "e031_Zombie_mw", next_id)
        if revived is not None:
            revived.runtime["unique_zombie_turn"] = state.turn_index


def _notify_any_card_destroyed(
    state: BattleState, destroyed: Program
) -> None:
    for enemy in list(_enemy_programs(state)):
        if (
            enemy.def_id == "e094_Zyrite_z_"
            and effects_enabled(enemy)
            and consume_unique_trigger(state, enemy, "zyrite_plus")
        ):
            _damage_all_players(state, enemy, 1, "MAGIC")


def _revive_enemy_trash_top(
    state: BattleState, slot: tuple[int, int]
) -> None:
    trash = enemy_zones(state)["trash"]
    if not trash or state.enemy_board[slot[0]][slot[1]] is not None:
        return
    item = trash.pop()
    enemy_id = item["def_id"]
    next_id = _fallback_next_id(state)
    spawn_enemy(
        state,
        enemy_id,
        next_id,
        row=slot[0],
        col=slot[1],
    )


def _revive_all_enemy_trash(
    state: BattleState, next_id: Callable[[str], str]
) -> None:
    """Decima [3]: play all trash cards in order into left-to-right/front-to-back slots."""
    trash = enemy_zones(state)["trash"]
    empty_slots = [
        (row, col)
        for row in range(state.config.board_rows - 1, -1, -1)
        for col in range(state.config.board_cols)
        if state.enemy_board[row][col] is None
    ]
    while trash and empty_slots:
        item = trash.pop()
        row, col = empty_slots.pop(0)
        spawn_enemy(state, item["def_id"], next_id, row=row, col=col)


def _transform_enemy(state: BattleState, enemy: Program, new_id: str) -> None:
    catalog = state.runtime.get("enemy_catalog")
    transformed = create_enemy(
        new_id,
        enemy.instance_id,
        enemy.row,
        enemy.col,
        get_default_countdown(new_id, catalog),
        catalog,
    )
    transformed.runtime["transformed_from"] = enemy.def_id
    state.enemy_board[enemy.row][enemy.col] = transformed
    state.pending_deaths = [
        item for item in state.pending_deaths if item != enemy.instance_id
    ]


def _lose(state: BattleState, reason: str) -> None:
    state.player_hp = 0
    state.terminal = True
    state.result = "LOSE"
    state.log.append(LogEntry("BATTLE_LOSE", {"reason": reason}))


def _fallback_next_id(state: BattleState) -> Callable[[str], str]:
    def next_id(prefix: str) -> str:
        state.runtime["id_counter"] = int(state.runtime.get("id_counter", 0)) + 1
        return f"{prefix}-{state.runtime['id_counter']:06d}"

    return next_id
