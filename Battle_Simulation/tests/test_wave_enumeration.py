from __future__ import annotations

from checkmate_sim import CheckmateBattleEnv
from checkmate_sim.wave_enumeration import (
    WaveEnumerationConfig,
    build_wave_battle,
    enumerate_from_state,
    enumerate_wave_clears,
)


def _wave_env() -> CheckmateBattleEnv:
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 20,
            "deck": ["pawn"] * 5,
            "enemy_catalog": {
                "Compile": {
                    "id": "Compile",
                    "name": "Compile",
                    "level": 1,
                    "atk": 0,
                    "hp": 1,
                    "default_countdown": None,
                    "countdown_after_action": None,
                    "attack_hits": 0,
                    "tags": ["ENEMY"],
                    "metadata": {"role": "special_object"},
                }
            },
            "waves": [
                {
                    "id": "wave_1",
                    "spawns": [
                        {
                            "enemy_id": "Compile",
                            "row": 1,
                            "col": 1,
                            "countdown_override": None,
                        }
                    ],
                }
            ],
        },
        seed=5,
    )
    return env


def test_build_wave_battle_truncates_prior_waves():
    battle = {
        "waves": [
            {"id": "w1", "spawns": []},
            {"id": "w2", "spawns": []},
            {"id": "w3", "spawns": []},
        ]
    }
    truncated = build_wave_battle(battle, 1)
    assert [wave["id"] for wave in truncated["waves"]] == ["w2", "w3"]
    assert len(battle["waves"]) == 3


def test_enumerate_wave_clears_finds_a_short_sequence():
    env = _wave_env()
    before = env.get_state_hash()

    result = enumerate_wave_clears(
        env,
        WaveEnumerationConfig(
            max_actions=6,
            max_nodes=5000,
            max_solutions=10,
        ),
    )

    assert result.solutions
    assert result.wave_id == "wave_1"
    solution = result.solutions[0]
    assert solution.action_count >= 2
    assert solution.wave_index == 0
    assert solution.wave_id == "wave_1"
    assert solution.turns >= 1
    assert solution.player_hp == 20
    assert solution.post_state["player_hp"] == 20
    assert "player_board" in solution.post_state
    assert solution.next_wave_id is None
    assert solution.next_wave_enemy_positions == []
    assert len(solution.readables) == solution.action_count
    assert any("PLAY" in text for text in solution.readables)
    assert any(
        text.startswith(("NORMAL_ATTACK", "MANUAL_EFFECT"))
        for text in solution.readables
    )
    # Enumeration must not mutate the caller's env.
    assert env.get_state_hash() == before


def test_solution_includes_next_wave_preview():
    env = CheckmateBattleEnv()
    compile_def = {
        "id": "Compile",
        "name": "Compile",
        "level": 1,
        "atk": 0,
        "hp": 1,
        "default_countdown": None,
        "countdown_after_action": None,
        "attack_hits": 0,
        "tags": ["ENEMY"],
        "metadata": {"role": "special_object"},
    }
    env.reset(
        {
            "player_hp": 20,
            "deck": ["pawn"] * 5,
            "enemy_catalog": {"Compile": compile_def},
            "waves": [
                {
                    "id": "wave_1",
                    "spawns": [
                        {"enemy_id": "Compile", "row": 1, "col": 1}
                    ],
                },
                {
                    "id": "wave_2",
                    "spawns": [
                        {"enemy_id": "Compile", "row": 1, "col": 3}
                    ],
                },
            ],
        },
        seed=5,
    )

    result = enumerate_wave_clears(
        env,
        WaveEnumerationConfig(max_actions=5, max_nodes=3000, max_solutions=2),
    )

    assert result.solutions
    solution = result.solutions[0]
    assert solution.next_wave_id == "wave_2"
    assert solution.next_wave_enemy_positions == [
        {"row": 1, "col": 3}
    ]
    assert solution.post_state["enemy_board"][1][3]["def_id"] == "Compile"


def test_include_moves_off_keeps_search_small():
    env = _wave_env()
    result = enumerate_wave_clears(
        env,
        WaveEnumerationConfig(
            max_actions=4,
            max_nodes=2000,
            max_solutions=3,
        ),
    )
    assert result.solutions
    for solution in result.solutions:
        assert all(action["type"] != "MOVE_PROGRAM" for action in solution.actions)


def test_enumerate_from_serialized_state():
    env = _wave_env()
    result = enumerate_from_state(
        env.serialize(),
        WaveEnumerationConfig(max_actions=5, max_nodes=3000, max_solutions=2),
    )
    assert result.solutions
    assert result.wave_id == "wave_1"
