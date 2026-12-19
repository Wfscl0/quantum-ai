from __future__ import annotations

from checkmate_sim.checkmate_burst import (
    burst_observation,
    estimate_checkmate_damage,
)
from tests.conftest import add_player_program


def test_burst_observation_exposes_required_fields(env):
    data = burst_observation(env.state)

    assert set(data) == {
        "checkmate_in_hand",
        "checkmate_playable",
        "king_location",
        "estimated_checkmate_damage",
        "checkmate_lethal_now",
        "burst_total_attack",
        "burst_piece_count",
        "turns_until_checkmate_ready",
    }


def test_estimate_checkmate_damage_counts_queen_all_damage(env):
    add_player_program(env, "queen", 1, 0)
    env.state.ability_charge = env.state.config.checkmate_charge_cost
    boss = env.state.enemy_board[0][2]
    boss.def_id = "e042_Zyrite_z"
    boss.hp = boss.max_hp = 35

    assert estimate_checkmate_damage(env) >= 2
