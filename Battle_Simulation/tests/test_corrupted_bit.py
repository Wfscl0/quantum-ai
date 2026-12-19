from __future__ import annotations

from checkmate_sim import CheckmateBattleEnv


def _corrupted_bit_env() -> CheckmateBattleEnv:
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 20,
            "deck": ["pawn", "pawn"],
            "enemy_catalog": {
                "CorruptedBit": {
                    "id": "CorruptedBit",
                    "name": "CorruptedBit",
                    "level": 1,
                    "atk": 0,
                    "hp": 1,
                    "default_countdown": 3,
                    "countdown_after_action": 3,
                    "attack_hits": 0,
                    "tags": ["ENEMY"],
                    "metadata": {"role": "special_object"},
                }
            },
            "waves": [
                {
                    "id": "pre_boss",
                    "spawns": [
                        {
                            "enemy_id": "CorruptedBit",
                            "row": 1,
                            "col": 2,
                            "countdown_override": 3,
                        }
                    ],
                }
            ],
        },
        seed=11,
    )
    return env


def test_corrupted_bit_spawns_at_three_and_clears_alert():
    env = _corrupted_bit_env()
    env.state.enemy_board[1][2] = None
    env.set_alert(5)
    enemy_trash = env.state.runtime.setdefault("enemy_zones", {}).setdefault("trash", [])
    enemy_trash.append({"def_id": "e039_CryptCache", "runtime": {}})
    env._start_wave(0)
    module = env.state.enemy_board[1][2]

    assert module.countdown == 3
    assert env.state.alert.value == 0
    assert env.state.alert.level == 0
    assert not env.state.alert.warning
    assert enemy_trash  # ENEMY_TRASH is only cleared at wave end, not on appearance
    assert any(entry.type == "THREAT_CLEARED" for entry in env.state.log)


def test_corrupted_bit_self_destructs():
    env = _corrupted_bit_env()
    env.set_alert(5)
    enemy_trash = env.state.runtime.setdefault("enemy_zones", {}).setdefault("trash", [])
    enemy_trash.append({"def_id": "e039_CryptCache", "runtime": {}})

    for _ in range(3):
        env.step({"type": "PASS", "params": {}})

    assert env.state.enemy_board[1][2] is None
    assert env.state.alert.value == 0
    assert env.state.alert.level == 0
    assert not env.state.alert.warning
    assert any(item.get("def_id") == "CorruptedBit" for item in enemy_trash)
    log_types = [entry.type for entry in env.state.log]
    assert "THREAT_CLEARED" in log_types
    assert "CORRUPTED_BIT_SELF_DESTRUCT" in log_types
