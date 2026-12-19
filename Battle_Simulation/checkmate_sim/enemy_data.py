from __future__ import annotations

import csv
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class EnemyDataRecord:
    id: str
    name: str
    display_name: str
    source_group: str
    role: str
    variant: str | None
    level: int | None
    attack: int | None
    hp: int | None
    attack_turn: int | None
    attack_hits: int
    effect_types: tuple[str, ...] = ()
    trigger_conditions: tuple[str, ...] = ()
    effect_summary_zh: str = ""
    implementation_notes: str = ""
    source_url: str = ""
    raw: dict[str, str] = field(default_factory=dict, compare=False)

    @property
    def simulation_ready(self) -> bool:
        return self.attack is not None and self.hp is not None

    @property
    def default_countdown(self) -> int | None:
        """Return the initial simulator countdown after family overrides."""
        if self.id == "e078_Lorado_dark":
            return 6
        if self.id == "e085_Amaterasu_dark":
            return 2
        name = (self.display_name or self.name).lower()
        if (
            self.role.lower() == "boss"
            and (".z" in name or ".dark" in name)
        ):
            return 4
        if self.attack_turn is None:
            return None
        if ".z" in name or ".dark" in name:
            return 4
        return self.attack_turn

    @property
    def countdown_after_action(self) -> int | None:
        """Return the countdown used after this enemy completes an action."""
        if self.role.lower() == "boss":
            return 6
        return self.default_countdown

    def to_runtime_definition(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.display_name or self.name,
            "level": self.level or 0,
            "atk": self.attack if self.attack is not None else 0,
            "hp": self.hp if self.hp is not None else 1,
            # Missing attack_turn means this enemy never performs countdown
            # attacks. It is not a request for a fallback countdown.
            "default_countdown": self.default_countdown,
            "countdown_after_action": self.countdown_after_action,
            "attack_hits": max(0, self.attack_hits),
            "tags": ["ENEMY", self.role.upper()],
            "metadata": {
                "source_group": self.source_group,
                "role": self.role,
                "variant": self.variant,
                "effect_types": list(self.effect_types),
                "trigger_conditions": list(self.trigger_conditions),
                "attack_hits": self.attack_hits,
                "effect_summary_zh": self.effect_summary_zh,
                "implementation_notes": self.implementation_notes,
                "source_url": self.source_url,
                "dynamic_attack": self.attack is None,
                "dynamic_hp": self.hp is None,
                "can_increase_attack": self._can_increase_attack(),
            },
        }

    def _can_increase_attack(self) -> bool:
        text = " ".join(
            (
                self.effect_summary_zh,
                self.implementation_notes,
            )
        ).lower()
        return any(
            marker in text
            for marker in (
                "增加攻击力",
                "攻击力增加",
                "攻击力提升",
                "攻击力上升",
                "攻击力 +",
                "攻击力+",
                "increase attack",
                "increase atk",
                "atk +",
                "atk+",
            )
        )


@dataclass
class EnemyCatalog:
    records: dict[str, EnemyDataRecord]
    source_path: str | None = None

    def get(self, enemy_id: str) -> EnemyDataRecord:
        try:
            return self.records[enemy_id]
        except KeyError as exc:
            raise KeyError(f"unknown enemy id: {enemy_id}") from exc

    def list(
        self,
        *,
        roles: Iterable[str] | None = None,
        simulation_ready_only: bool = False,
    ) -> list[EnemyDataRecord]:
        role_set = {role.lower() for role in roles} if roles else None
        result = [
            record
            for record in self.records.values()
            if (role_set is None or record.role.lower() in role_set)
            and (not simulation_ready_only or record.simulation_ready)
        ]
        return sorted(result, key=lambda item: item.id)

    def runtime_definitions(
        self,
        enemy_ids: Iterable[str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        ids = list(enemy_ids) if enemy_ids is not None else sorted(self.records)
        return {
            enemy_id: self.get(enemy_id).to_runtime_definition()
            for enemy_id in ids
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "records": {
                enemy_id: asdict(record)
                for enemy_id, record in sorted(self.records.items())
            },
        }


@dataclass(frozen=True)
class LevelGenerationConfig:
    level_count: int = 3
    waves_per_level: int = 3
    min_enemies_per_wave: int = 1
    max_enemies_per_wave: int = 4
    board_rows: int = 2
    board_cols: int = 5
    player_hp: int = 20
    deck: str = "CHECKMATE_DEFAULT"
    seed: int = 0
    include_roles: tuple[str, ...] = ("enemy",)
    include_boss_final_wave: bool = False


def load_enemy_csv(path: str | Path) -> EnemyCatalog:
    """Load the enemy CSV without mutating the simulator's global registry."""
    source = Path(path)
    records: dict[str, EnemyDataRecord] = {}
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        for row_number, row in enumerate(csv.DictReader(handle), start=2):
            enemy_id = (row.get("id") or "").strip()
            if not enemy_id:
                raise ValueError(f"missing enemy id at CSV row {row_number}")
            if enemy_id in records:
                raise ValueError(f"duplicate enemy id at CSV row {row_number}: {enemy_id}")
            records[enemy_id] = EnemyDataRecord(
                id=enemy_id,
                name=(row.get("name") or enemy_id).strip(),
                display_name=(row.get("display_name") or row.get("name") or enemy_id).strip(),
                source_group=(row.get("source_group") or "").strip(),
                role=(row.get("role") or "enemy").strip(),
                variant=_optional_text(row.get("variant")),
                level=_optional_int(row.get("level")),
                attack=_optional_int(row.get("attack")),
                hp=_optional_int(row.get("hp")),
                attack_turn=_optional_int(row.get("attack_turn")),
                attack_hits=_optional_int(row.get("attack_hits")) or 0,
                effect_types=_split_semicolon(row.get("effect_types")),
                trigger_conditions=_split_semicolon(row.get("trigger_conditions")),
                effect_summary_zh=(row.get("effect_summary_zh") or "").strip(),
                implementation_notes=(row.get("implementation_notes") or "").strip(),
                source_url=(row.get("source_url") or "").strip(),
                raw=dict(row),
            )
    return EnemyCatalog(records=records, source_path=str(source.resolve()))


def generate_levels(
    catalog: EnemyCatalog,
    config: LevelGenerationConfig | dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Generate deterministic simulator-ready battle definitions.

    Each returned item is a complete battle definition with multiple waves and
    an embedded enemy catalog. Existing battle resolution remains responsible
    for applying the generated definitions.
    """
    cfg = (
        LevelGenerationConfig()
        if config is None
        else config
        if isinstance(config, LevelGenerationConfig)
        else LevelGenerationConfig(**config)
    )
    _validate_generation_config(cfg)
    rng = random.Random(cfg.seed)
    normal_pool = catalog.list(
        roles=cfg.include_roles, simulation_ready_only=True
    )
    if not normal_pool:
        raise ValueError("no simulation-ready enemies match include_roles")
    boss_pool = catalog.list(
        roles=("boss",), simulation_ready_only=True
    )
    used_ids: set[str] = set()
    levels: list[dict[str, Any]] = []

    for level_index in range(cfg.level_count):
        waves: list[dict[str, Any]] = []
        for wave_index in range(cfg.waves_per_level):
            is_final = wave_index == cfg.waves_per_level - 1
            count = rng.randint(
                cfg.min_enemies_per_wave,
                cfg.max_enemies_per_wave,
            )
            candidates = _difficulty_pool(normal_pool, level_index + 1)
            selected = [rng.choice(candidates) for _ in range(count)]
            if (
                is_final
                and cfg.include_boss_final_wave
                and boss_pool
            ):
                selected[0] = rng.choice(_difficulty_pool(boss_pool, level_index + 1))
            slots = rng.sample(
                [
                    (row, col)
                    for row in range(cfg.board_rows)
                    for col in range(cfg.board_cols)
                ],
                k=len(selected),
            )
            spawns = []
            for record, (row, col) in zip(selected, slots):
                used_ids.add(record.id)
                spawns.append(
                    {
                        "enemy_id": record.id,
                        "row": row,
                        "col": col,
                        "countdown_override": record.default_countdown,
                    }
                )
            waves.append(
                {
                    "id": f"level_{level_index + 1}_wave_{wave_index + 1}",
                    "spawns": spawns,
                }
            )
        levels.append(
            {
                "id": f"level_{level_index + 1}",
                "player_hp": cfg.player_hp,
                "deck": cfg.deck,
                "waves": waves,
            }
        )

    # Embed the full catalog because spawned enemies may summon minions that
    # were not present in the initial wave.
    definitions = catalog.runtime_definitions()
    for level in levels:
        level["enemy_catalog"] = definitions
    return levels


def load_and_generate_levels(
    path: str | Path,
    config: LevelGenerationConfig | dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    return generate_levels(load_enemy_csv(path), config)


def _optional_text(value: str | None) -> str | None:
    text = (value or "").strip()
    return text or None


def _optional_int(value: str | None) -> int | None:
    text = (value or "").strip().lower()
    if not text or text in {"none", "unknown", "variable", "なし", "null", "n/a"}:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _split_semicolon(value: str | None) -> tuple[str, ...]:
    return tuple(item.strip() for item in (value or "").split(";") if item.strip())


def _difficulty_pool(
    records: list[EnemyDataRecord], target_level: int
) -> list[EnemyDataRecord]:
    eligible = [
        record
        for record in records
        if record.level is None or record.level <= target_level
    ]
    return eligible or records


def _validate_generation_config(config: LevelGenerationConfig) -> None:
    if config.level_count <= 0 or config.waves_per_level <= 0:
        raise ValueError("level_count and waves_per_level must be positive")
    if config.min_enemies_per_wave <= 0:
        raise ValueError("min_enemies_per_wave must be positive")
    if config.max_enemies_per_wave < config.min_enemies_per_wave:
        raise ValueError("max_enemies_per_wave must be >= min_enemies_per_wave")
    capacity = config.board_rows * config.board_cols
    if config.max_enemies_per_wave > capacity:
        raise ValueError("max_enemies_per_wave exceeds enemy board capacity")
