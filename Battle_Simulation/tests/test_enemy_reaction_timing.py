from pathlib import Path

from checkmate_sim import CardInstance, CheckmateBattleEnv, load_enemy_csv
from checkmate_sim.resolver import create_player_program


CSV_PATH = (
    Path(__file__).resolve().parents[2]
    / "enemy_data"
    / "quantum_protocol_enemy_cards_sim.csv"
)


def test_enemy_counterattacks_wait_until_full_player_action_finishes():
    catalog = load_enemy_csv(CSV_PATH).runtime_definitions()
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 20,
            "deck": ["rook"],
            "enemy_catalog": catalog,
            "waves": [
                {
                    "id": "reaction_timing",
                    "spawns": [
                        {
                            "enemy_id": "e015_Blue_virus",
                            "row": 0,
                            "col": 2,
                            "countdown_override": 99,
                        },
                        {
                            "enemy_id": "e020_Interceptor_sc",
                            "row": 1,
                            "col": 2,
                            "countdown_override": None,
                        },
                    ],
                }
            ],
        },
        seed=0,
        config={"starting_hand_size": 1, "alert_enabled": False},
    )
    env.step(
        {
            "type": "PLAY_CARD",
            "params": {"hand_index": 0, "row": 1, "col": 2},
        }
    )
    rook = env.state.player_board[1][2]
    rook.atk = 2
    interceptor = env.state.enemy_board[1][2]

    _, result = env.step(
        {
            "type": "NORMAL_ATTACK",
            "params": {
                "source_id": rook.instance_id,
                "target_id": interceptor.instance_id,
            },
        }
    )

    assert result.legal
    assert env.state.enemy_board[0][2] is None
    assert interceptor.hp == 2
    assert rook.runtime["effects_removed"]
    assert rook.hp == 3
    assert rook.atk == 2
    assert env.state.runtime["enemy_reactions"] == []


def test_lethal_queen_init_kills_three_interceptors_without_reactions():
    catalog = load_enemy_csv(CSV_PATH).runtime_definitions()
    env = CheckmateBattleEnv()
    env.reset(
        {
            "player_hp": 20,
            "deck": "CHECKMATE_DEFAULT",
            "enemy_catalog": catalog,
            "waves": [
                {
                    "id": "three_interceptors",
                    "spawns": [
                        {
                            "enemy_id": "e020_Interceptor_sc",
                            "row": row,
                            "col": col,
                            "countdown_override": None,
                        }
                        for row, col in ((1, 3), (0, 0), (0, 4))
                    ],
                }
            ],
        },
        seed=2,
        config={"alert_enabled": False},
    )
    assert any(card.def_id == "queen" for card in env.state.hand)
    for index, col in enumerate((0, 1, 2)):
        card = CardInstance(f"queen-filler-{index}", "pawn", "BOARD")
        program = create_player_program(card, 1, col)
        env.state.player_board[1][col] = program

    queen_index = next(
        index
        for index, card in enumerate(env.state.hand)
        if card.def_id == "queen"
    )
    hp_before = env.state.player_hp
    expected_order = [
        env.state.enemy_board[1][3].instance_id,
        env.state.enemy_board[0][0].instance_id,
        env.state.enemy_board[0][4].instance_id,
    ]
    _, result = env.step(
        {
            "type": "PLAY_CARD",
            "params": {"hand_index": queen_index, "row": 1, "col": 4},
        }
    )

    assert result.legal
    assert all(program is None for row in env.state.enemy_board for program in row)
    assert env.state.player_hp == hp_before
    assert env.state.runtime["enemy_reactions"] == []
    damage_order = [
        event["target_id"]
        for event in result.events
        if event["type"] == "AFTER_DAMAGE"
        and event["target_id"] in expected_order
    ]
    death_order = [
        event["source_id"]
        for event in result.events
        if event["type"] == "BEFORE_DEATH"
        and event["source_id"] in expected_order
    ]
    assert damage_order == expected_order
    assert death_order == expected_order
