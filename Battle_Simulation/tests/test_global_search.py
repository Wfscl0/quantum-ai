from __future__ import annotations

from pathlib import Path

from checkmate_sim.global_search import (
    GlobalSearchConfig,
    search_global_clears,
    search_global_clears_by_wave,
)


def _write_scenario(tmp_path: Path) -> Path:
    scenario = tmp_path / "tiny.yaml"
    scenario.write_text(
        """
scenario_id: TINY_GLOBAL
name: Tiny Global
deck: CHECKMATE
player_start:
  hp: 20
  max_hp: 20
  rng_seed: 7
grid:
  columns: 5
enemy_catalog:
  Compile:
    display_name: Compile
    atk: 0
    hp: 1
    default_countdown: null
    category: special_object
waves:
  - wave: 1
    enemies:
      - {id: e1, type: Compile, row: enemy_front, col: 2}
strategic_stall:
  enabled: false
""".strip(),
        encoding="utf-8",
    )
    return scenario


def test_global_search_finds_tiny_scenario_clear(tmp_path):
    scenario = _write_scenario(tmp_path)
    result = search_global_clears(
        scenario,
        GlobalSearchConfig(
            beam_width=8,
            max_depth=12,
            max_nodes=3000,
            max_solutions=3,
            time_limit_seconds=30,
        ),
    )

    assert result.clears
    assert result.best_wave >= 1
    clear = result.clears[0]
    assert clear.action_count >= 1
    assert clear.player_hp == 20
    assert "player_board" in clear.post_state
    assert len(clear.readables) == clear.action_count


def test_global_wave_strategy_finds_tiny_scenario_clear(tmp_path):
    scenario = _write_scenario(tmp_path)
    result = search_global_clears_by_wave(
        scenario,
        GlobalSearchConfig(
            wave_beam_width=2,
            wave_solutions=3,
            wave_node_budget=2000,
            max_solutions=2,
            time_limit_seconds=30,
        ),
    )

    assert result.clears
    assert result.best_wave >= 1
    assert result.clears[0].action_count >= 1
