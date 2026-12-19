from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import BattleState, Program


def capture_action_snapshot(
    state: BattleState,
    action: dict[str, Any],
) -> dict[str, Any]:
    """Capture the complete visible board immediately after an action."""
    return {
        "sequence": len(state.runtime.get("action_log", [])) + 1,
        "action_index": state.action_index,
        "turn_index": state.turn_index,
        "wave_index": state.wave_index,
        "action": action,
        "player": {
            "hp": state.player_hp,
            "max_hp": state.player_max_hp,
        },
        "alert": {
            "value": state.alert.value,
            "level": state.alert.level,
            "warning": state.alert.warning,
        },
        "ability": {
            "charge": state.ability_charge,
            "charge_max": state.ability_charge_max,
        },
        "terminal": state.terminal,
        "result": state.result,
        "player_board": _capture_board(state.player_board),
        "enemy_board": _capture_board(state.enemy_board),
    }


def append_action_snapshot(
    state: BattleState,
    action: dict[str, Any],
) -> dict[str, Any]:
    snapshot = capture_action_snapshot(state, action)
    state.runtime.setdefault("action_log", []).append(snapshot)
    return snapshot


def get_action_log(state: BattleState) -> list[dict[str, Any]]:
    return state.runtime.setdefault("action_log", [])


def render_action_log_markdown(
    entries: list[dict[str, Any]],
    *,
    title: str = "CHECKMATE Battle Action Log",
) -> str:
    lines = [f"# {title}", "", f"Total actions: {len(entries)}", ""]
    if not entries:
        lines.append("_No actions have been recorded._")
        lines.append("")
        return "\n".join(lines)

    for entry in entries:
        lines.extend(
            [
                f"## Action {entry['sequence']}",
                "",
                f"- Action index: `{entry['action_index']}`",
                f"- Turn index: `{entry['turn_index']}`",
                f"- Wave index: `{entry['wave_index']}`",
                f"- Player HP: `{entry['player']['hp']}/{entry['player']['max_hp']}`",
                (
                    f"- Alert: `{entry['alert']['value']}` "
                    f"(level {entry['alert']['level']}, "
                    f"warning={str(entry['alert']['warning']).lower()})"
                ),
                (
                    f"- Ability charge: `{entry['ability']['charge']}/"
                    f"{entry['ability']['charge_max']}`"
                ),
                f"- Terminal: `{str(entry['terminal']).lower()}`",
                f"- Result: `{entry['result']}`",
                "",
                "### Action",
                "",
                "```json",
                json.dumps(entry["action"], ensure_ascii=False, indent=2),
                "```",
                "",
                "### Player board",
                "",
            ]
        )
        lines.extend(_render_board_table(entry["player_board"]))
        lines.extend(["", "### Enemy board", ""])
        lines.extend(_render_board_table(entry["enemy_board"]))
        lines.extend(["", "---", ""])
    return "\n".join(lines)


def export_action_log_markdown(
    entries: list[dict[str, Any]],
    path: str | Path,
    *,
    title: str = "CHECKMATE Battle Action Log",
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        render_action_log_markdown(entries, title=title),
        encoding="utf-8",
    )
    return output


def _capture_board(
    board: list[list[Program | None]],
) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    for row in board:
        for program in row:
            if program is None:
                continue
            cards.append(
                {
                    "instance_id": program.instance_id,
                    "def_id": program.def_id,
                    "name": program.name,
                    "owner": program.owner,
                    "row": program.row,
                    "col": program.col,
                    "hp": program.hp,
                    "max_hp": program.max_hp,
                    "atk": program.atk,
                    "countdown": program.countdown,
                    "active": program.active,
                }
            )
    return cards


def _render_board_table(cards: list[dict[str, Any]]) -> list[str]:
    if not cards:
        return ["_Empty board._"]
    lines = [
        "| Position | Card | Instance | HP | ATK | Countdown | Active |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for card in cards:
        countdown = "-" if card["countdown"] is None else str(card["countdown"])
        lines.append(
            "| "
            f"({card['row']}, {card['col']}) | "
            f"{_escape_table(card['name'])} (`{card['def_id']}`) | "
            f"`{card['instance_id']}` | "
            f"{card['hp']}/{card['max_hp']} | "
            f"{card['atk']} | "
            f"{countdown} | "
            f"{str(card['active']).lower()} |"
        )
    return lines


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|")
