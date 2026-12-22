from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


@dataclass
class BattleConfig:
    board_rows: int = 2
    board_cols: int = 5
    starting_hand_size: int = 5
    hand_limit: int = 7
    turn_draw_countdown_start: int = 5
    checkmate_charge_cost: int = 5
    checkmate_damage_multiplier: int = 2
    pawn_quick_play_consumes_turn: bool = False
    execute_charge_mode: str = "LEVEL_SUM"
    checkmate_forced_manual_changes_active: bool = False
    checkmate_interactive_target_selection: bool = False
    king_return_shuffle_after_draw: bool = True
    king_reload_resets_card_state: bool = True
    max_actions_per_battle: int | None = None
    alert_enabled: bool = True
    alert_min: int = 0
    alert_max: int = 9
    alert_thresholds: list[int] = field(default_factory=lambda: [0, 3, 6, 9])
    alert_enemy_initial_countdown_reduction_per_level: int = 1
    alert_penalty_ratio: float = 0.25
    alert_penalty_rounding: str = "CEIL"
    alert_penalty_min_damage: int = 1


class ActionType(str, Enum):
    PLAY_CARD = "PLAY_CARD"
    NORMAL_ATTACK = "NORMAL_ATTACK"
    MANUAL_EFFECT = "MANUAL_EFFECT"
    MANUAL_EFFECT_FROM_TRASH = "MANUAL_EFFECT_FROM_TRASH"
    MOVE_PROGRAM = "MOVE_PROGRAM"
    EXECUTE_ROW = "EXECUTE_ROW"
    TURN_DRAW = "TURN_DRAW"
    PLAY_CHECKMATE = "PLAY_CHECKMATE"
    SELECT_CHECKMATE_TARGET = "SELECT_CHECKMATE_TARGET"
    END_TURN = "END_TURN"

    @classmethod
    def from_value(cls, value: "ActionType | str") -> "ActionType":
        if isinstance(value, cls):
            return value
        normalized = str(value).upper()
        if normalized == "PASS":
            normalized = cls.END_TURN.value
        return cls(normalized)


@dataclass(frozen=True)
class Action:
    type: ActionType | str
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "type", ActionType.from_value(self.type))
        object.__setattr__(self, "params", dict(self.params))

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type.value, "params": dict(self.params)}

    def to_legacy_dict(self) -> dict[str, Any]:
        action_type = "PASS" if self.type is ActionType.END_TURN else self.type.value
        return {"type": action_type, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Action":
        if not isinstance(data, dict):
            raise TypeError("action must be a dict")
        params = data.get("params", {})
        if not isinstance(params, dict):
            raise ValueError("action.params must be an object")
        return cls(type=data.get("type", ""), params=params)


@dataclass
class StepResult:
    legal: bool
    terminal: bool
    result: str | None
    action: dict[str, Any] | None
    events: list[dict[str, Any]]
    logs: list[dict[str, Any]]
    errors: list[str]
    alert_before: dict[str, Any]
    alert_after: dict[str, Any]
    alert_events: list[dict[str, Any]]
    wave_before: int
    wave_after: int
    state_hash_before: str
    state_hash_after: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CardDef:
    id: str
    name: str
    level: int
    atk: int
    hp: int
    tags: frozenset[str]
    quick: bool = False
    volatile: bool = False
    normal_attack_pattern: str | None = None
    init_effects: tuple[str, ...] = ()
    manual_effect: str | None = None
    passive_effects: tuple[str, ...] = ()
    triggers: tuple[str, ...] = ()


@dataclass
class CardInstance:
    instance_id: str
    def_id: str
    zone: str
    runtime: dict[str, Any] = field(default_factory=dict)


@dataclass
class EnemyIntent:
    id: str
    type: str
    countdown_after_action: int
    commands: list[dict[str, Any]]


@dataclass
class Program:
    instance_id: str
    def_id: str
    name: str
    owner: str
    row: int
    col: int
    level: int
    atk: int
    hp: int
    max_hp: int
    tags: set[str]
    active: bool = True
    manual_used: bool = False
    countdown: int | None = None
    intent_index: int = 0
    intents: list[EnemyIntent] = field(default_factory=list)
    runtime: dict[str, Any] = field(default_factory=dict)


@dataclass
class SpawnDef:
    enemy_id: str
    row: int
    col: int
    countdown_override: int | None = None


@dataclass
class WaveDef:
    id: str
    spawns: list[SpawnDef]


@dataclass
class Event:
    type: str
    source_id: str | None = None
    target_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class LogEntry:
    type: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class AlertState:
    enabled: bool = True
    value: int = 0
    level: int = 0
    min_value: int = 0
    max_value: int = 9
    warning: bool = False
    decreased_this_turn: bool = False
    increased_this_turn: bool = False
    penalty_this_turn: bool = False
    ticks_total: int = 0
    ticks_this_wave: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class BattleState:
    seed: int
    rng_state: Any
    player_hp: int
    player_max_hp: int
    wave_index: int
    action_index: int
    turn_index: int
    player_board: list[list[Program | None]]
    enemy_board: list[list[Program | None]]
    hand: list[CardInstance]
    deck: list[CardInstance]
    trash: list[CardInstance]
    void: list[CardInstance]
    initial_deck_ids: list[str]
    ability_charge: int
    ability_charge_max: int
    pending_events: list[Event]
    pending_deaths: list[str]
    waves: list[WaveDef]
    alert: AlertState
    terminal: bool
    result: str | None
    config: BattleConfig
    runtime: dict[str, Any] = field(default_factory=dict)
    log: list[LogEntry] = field(default_factory=list)
