from pathlib import Path

from checkmate_sim import CheckmateBattleEnv, load_enemy_csv
from checkmate_sim.resolver import deal_damage, process_deaths
from checkmate_sim.enemy_effects import resolve_enemy_manual
from tests.conftest import add_player_program


CSV_PATH = (
    Path(__file__).resolve().parents[2]
    / "enemy_data"
    / "quantum_protocol_enemy_cards_sim.csv"
)


def catalog():
    return load_enemy_csv(CSV_PATH).runtime_definitions()


def make_env(spawns, waves=None):
    battle_waves = [{"id": "boss_wave", "spawns": spawns}]
    if waves:
        battle_waves.extend(waves)
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 100,
            "deck": "CHECKMATE_DEFAULT",
            "enemy_catalog": catalog(),
            "waves": battle_waves,
        },
        seed=9,
        config={"alert_enabled": False},
    )
    return env


def test_killing_boss_removes_all_minions_without_death_effects_and_wins():
    env = make_env(
        [
            {
                "enemy_id": "e042_Zyrite_z",
                "row": 0,
                "col": 0,
                "countdown_override": 99,
            },
            {
                "enemy_id": "e043_ZyriteFragment_z",
                "row": 0,
                "col": 1,
                "countdown_override": 99,
            },
            {
                "enemy_id": "e043_ZyriteFragment_z",
                "row": 1,
                "col": 1,
                "countdown_override": 99,
            },
        ]
    )
    attacker = add_player_program(env, "queen", 0, 0)
    attacker.atk = 99
    boss = env.state.enemy_board[0][0]

    _, result = env.step(
        {
            "type": "NORMAL_ATTACK",
            "params": {
                "source_id": attacker.instance_id,
                "target_id": boss.instance_id,
            },
        }
    )

    assert result.legal
    assert env.state.terminal
    assert env.state.result == "WIN"
    assert not any(card for row in env.state.enemy_board for card in row)
    void_defs = {
        item["def_id"] for item in env.state.runtime["enemy_zones"]["void"]
    }
    trash_defs = {
        item["def_id"] for item in env.state.runtime["enemy_zones"]["trash"]
    }
    assert "e043_ZyriteFragment_z" not in void_defs
    assert "e043_ZyriteFragment_z" not in trash_defs
    cleanup = [
        log for log in env.state.log if log.type == "BOSS_SUMMONS_CLEARED"
    ]
    assert len(cleanup) == 1
    assert len(cleanup[0].payload["summon_ids"]) == 2


def test_boss_death_cleanup_starts_next_wave_without_manual_minion_cleanup():
    env = make_env(
        [
            {
                "enemy_id": "e042_Zyrite_z",
                "row": 0,
                "col": 0,
                "countdown_override": 99,
            },
            {
                "enemy_id": "e043_ZyriteFragment_z",
                "row": 1,
                "col": 1,
                "countdown_override": 99,
            },
        ],
        waves=[
            {
                "id": "wave_2",
                "spawns": [
                    {
                        "enemy_id": "e001_Firewall_sc",
                        "row": 1,
                        "col": 4,
                        "countdown_override": None,
                    }
                ],
            }
        ],
    )
    attacker = add_player_program(env, "queen", 0, 0)
    attacker.atk = 99
    boss = env.state.enemy_board[0][0]

    env.step(
        {
            "type": "NORMAL_ATTACK",
            "params": {
                "source_id": attacker.instance_id,
                "target_id": boss.instance_id,
            },
        }
    )

    assert env.state.wave_index == 1
    assert not env.state.terminal
    assert env.state.enemy_board[1][4].def_id == "e001_Firewall_sc"
    assert all(
        card is None or card.def_id != "e043_ZyriteFragment_z"
        for row in env.state.enemy_board
        for card in row
    )


def test_forced_cleanup_removes_minion_without_adding_to_trash():
    env = make_env(
        [
            {
                "enemy_id": "e089_Decima_dark",
                "row": 0,
                "col": 0,
                "countdown_override": None,
            },
            {
                "enemy_id": "e090_Ignis_dark",
                "row": 1,
                "col": 1,
                "countdown_override": None,
            },
        ]
    )
    boss = env.state.enemy_board[0][0]
    boss.hp = 0
    env.state.pending_deaths.append(boss.instance_id)
    process_deaths(env.state, env._next_id)

    assert not any(card for row in env.state.enemy_board for card in row)
    trash_defs = {
        item["def_id"] for item in env.state.runtime["enemy_zones"]["trash"]
    }
    assert "e090_Ignis_dark" not in trash_defs


def test_phase_transformation_is_not_a_boss_death_cleanup():
    env = make_env(
        [
            {
                "enemy_id": "e055_Zira_z_collision_first",
                "row": 0,
                "col": 0,
                "countdown_override": None,
            },
            {
                "enemy_id": "e056_VoidSpike_z",
                "row": 1,
                "col": 1,
                "countdown_override": 99,
            },
        ]
    )
    boss = env.state.enemy_board[0][0]
    deal_damage(env.state, None, boss, 999, "TRUE")
    process_deaths(env.state, env._next_id)

    assert env.state.enemy_board[0][0].def_id == "e057_Zira_z_collision_second"
    assert env.state.enemy_board[1][1].def_id == "e056_VoidSpike_z"
    assert not any(
        log.type == "BOSS_SUMMONS_CLEARED" for log in env.state.log
    )


def test_forced_cleanup_does_not_trigger_destroy_effects():
    env = make_env(
        [
            {
                "enemy_id": "e050_Zirus_z",
                "row": 0,
                "col": 0,
                "countdown_override": None,
            },
            {
                "enemy_id": "e054_Zingularity_z",
                "row": 1,
                "col": 1,
                "countdown_override": None,
            },
        ]
    )
    boss = env.state.enemy_board[0][0]
    hp_before = env.state.player_hp
    boss.hp = 0
    env.state.pending_deaths.append(boss.instance_id)
    process_deaths(env.state, env._next_id)

    assert env.state.player_hp == hp_before
    assert not any(card for row in env.state.enemy_board for card in row)


def test_boss_cleanup_also_removes_effect_summoned_regular_enemies():
    env = make_env(
        [
            {
                "enemy_id": "e046_Zarakuri_z",
                "row": 0,
                "col": 0,
                "countdown_override": None,
            }
        ]
    )
    boss = env.state.enemy_board[0][0]
    resolve_enemy_manual(env.state, boss, env._next_id)
    viruses = [
        card
        for row in env.state.enemy_board
        for card in row
        if card is not None and card.def_id == "e015_Blue_virus"
    ]
    assert len(viruses) == 3
    assert all(card.runtime["summoned_by_effect"] for card in viruses)

    boss.hp = 0
    env.state.pending_deaths.append(boss.instance_id)
    process_deaths(env.state, env._next_id)

    assert not any(card for row in env.state.enemy_board for card in row)
