import json

from checkmate_sim import CheckmateBattleEnv
from tests.conftest import add_player_program


def test_each_legal_action_records_action_and_full_board_stats(env):
    ally = add_player_program(env, "rook", 1, 0)
    enemy = env.state.enemy_board[0][2]

    env.step({"type": "PASS", "params": {}})
    entries = env.get_action_log()

    assert len(entries) == 1
    entry = entries[0]
    assert entry["action"] == {"type": "PASS", "params": {}}
    assert entry["action_index"] == 1
    assert entry["turn_index"] == 1
    assert entry["player_board"] == [
        {
            "instance_id": ally.instance_id,
            "def_id": "rook",
            "name": "Rook",
            "owner": "PLAYER",
            "row": 1,
            "col": 0,
            "hp": 4,
            "max_hp": 4,
            "atk": 0,
            "countdown": None,
            "active": True,
        }
    ]
    assert entry["enemy_board"][0]["instance_id"] == enemy.instance_id
    assert entry["enemy_board"][0]["hp"] == enemy.hp
    assert entry["enemy_board"][0]["atk"] == enemy.atk
    assert entry["enemy_board"][0]["countdown"] == enemy.countdown
    json.dumps(entries, ensure_ascii=False)


def test_invalid_action_does_not_change_action_log(env):
    before_hash = env.get_state_hash()
    _, result = env.step(
        {
            "type": "PLAY_CARD",
            "params": {"hand_index": 999, "row": 0, "col": 0},
        }
    )

    assert not result.legal
    assert env.get_action_log() == []
    assert env.get_state_hash() == before_hash


def test_action_log_survives_clone_and_serialization(env):
    env.step({"type": "PASS", "params": {}})
    clone = env.clone()
    restored = CheckmateBattleEnv()
    restored.deserialize(env.serialize())

    assert clone.get_action_log() == env.get_action_log()
    assert restored.get_action_log() == env.get_action_log()

    clone.step({"type": "PASS", "params": {}})
    assert len(clone.get_action_log()) == 2
    assert len(env.get_action_log()) == 1


def test_render_and_export_one_markdown_document(env, tmp_path):
    add_player_program(env, "pawn", 1, 1)
    env.step({"type": "PASS", "params": {}})
    env.state.runtime["turn_draw_countdown"] = 0
    env.step({"type": "TURN_DRAW", "params": {}})

    markdown = env.render_action_log(title="Battle Test Log")
    output = tmp_path / "battle_action_log.md"
    returned = env.export_action_log(str(output), title="Battle Test Log")

    assert returned == str(output)
    assert output.read_text(encoding="utf-8") == markdown
    assert markdown.count("## Action ") == 2
    assert '"type": "PASS"' in markdown
    assert '"type": "TURN_DRAW"' in markdown
    assert "### Player board" in markdown
    assert "### Enemy board" in markdown
    assert "| Position | Card | Instance | HP | ATK | Countdown | Active |" in markdown
