from __future__ import annotations

import copy
from typing import Any

from .env import CheckmateBattleEnv
from .models import Action, BattleConfig, StepResult


class GameState:
    """Minimal mutable state interface for external search algorithms.

    This class is intentionally only an adapter. All validation and battle
    resolution remain in :class:`CheckmateBattleEnv`.
    """

    def __init__(self, env: CheckmateBattleEnv) -> None:
        if not isinstance(env, CheckmateBattleEnv):
            raise TypeError("env must be a CheckmateBattleEnv")
        if env.state is None:
            raise ValueError("env must be initialized with reset() or deserialize()")
        self._env = env

    @classmethod
    def from_battle(
        cls,
        battle_def: dict[str, Any],
        seed: int = 0,
        config: BattleConfig | dict[str, Any] | None = None,
    ) -> "GameState":
        env = CheckmateBattleEnv()
        env.reset(battle_def, seed=seed, config=config)
        return cls(env)

    def clone(self) -> "GameState":
        """Return a fully independent branch with identical simulator state."""
        return GameState(self._env.clone())

    def legal_actions(self) -> list[Action]:
        """Return all currently legal strongly typed player actions."""
        return copy.deepcopy(self._env.legal_actions())

    def apply_action(self, action: Action | dict[str, Any]) -> StepResult:
        """Apply one action; legacy dicts are converted to Action internally."""
        typed = action if isinstance(action, Action) else Action.from_dict(action)
        _, step_result = self._env.apply_action(typed)
        return step_result

    def is_terminal(self) -> bool:
        return bool(self._env.state.terminal)

    def result(self) -> str | None:
        return self._env.state.result

    def observe(self) -> dict[str, Any]:
        return self._env.get_external_state()
