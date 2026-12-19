from __future__ import annotations

from pathlib import Path

from checkmate_sim import CheckmateBattleEnv
from checkmate_sim.cpp_engine import (
    ENEMY_ID_TO_KIND,
    EVAL_FEATURE_NAMES,
    _FFI,
    build_scenario_context,
    dict_to_eval_weights,
    extract_public_features_cpp,
    get_default_weights_dict,
    load_cpp_lib,
    sync_state_from_python,
)
from checkmate_sim.enemies import create_enemy
from checkmate_sim.models import CardInstance
from checkmate_sim.resolver import create_player_program
from checkmate_sim.scenario_yaml import load_training_scenario

WORKSPACE = Path(__file__).resolve().parents[2]
ENEMY_CSV = WORKSPACE / "enemy_data/quantum_protocol_enemy_cards_sim.csv"
ASC4_PATH = WORKSPACE / "wave_data/scenarios/ascension_4.yaml"


def _make_asc4_env(seed: int = 777001):
    b_def, meta = load_training_scenario(ASC4_PATH, enemy_csv=ENEMY_CSV)
    env = CheckmateBattleEnv()
    env.reset(b_def, seed=seed, config=meta["battle_config"])
    bundle = build_scenario_context(b_def, meta["battle_config"])
    return env, bundle


def _clear_boards(env) -> None:
    for r in range(2):
        for c in range(5):
            env.state.player_board[r][c] = None
            env.state.enemy_board[r][c] = None


def _add_player(env, def_id: str, r: int, c: int):
    card = CardInstance(env._next_id("test"), def_id, "BOARD", {})
    p = create_player_program(card, r, c, env.state.runtime.get("enemy_catalog"))
    env.state.player_board[r][c] = p
    return p


def _add_enemy(env, enemy_id: str, r: int, c: int, hp: int = 99, cd: int = 99):
    e = create_enemy(
        enemy_id,
        env._next_id("enemy"),
        r,
        c,
        cd,
        env.state.runtime.get("enemy_catalog"),
    )
    e.hp = hp
    e.max_hp = hp
    e.countdown = cd
    env.state.enemy_board[r][c] = e
    return e


def test_cpp_amaterasu_unique_and_turn_start_trash_clear_parity():
    env, bundle = _make_asc4_env()
    _clear_boards(env)
    env.state.hand = []
    env.state.deck = []
    env.state.hand.append(CardInstance("test-p1", "pawn", "HAND"))
    env.state.hand.append(CardInstance("test-p2", "pawn", "HAND"))
    env.state.turn_index = 7
    env.state.runtime["turn_draw_countdown"] = 3
    _add_enemy(env, "e085_Amaterasu_dark", 1, 2, hp=60, cd=99)

    st = sync_state_from_python(env, bundle, seed=3)
    lib = load_cpp_lib()
    cpp_plays = _FFI.new("Action[2]")
    for i in range(2):
        cpp_plays[i].type = 1
        cpp_plays[i].a = 0
        cpp_plays[i].b = 1
        cpp_plays[i].c = i
        assert lib.qp_step_action(st, bundle.ctx, _FFI.addressof(cpp_plays, i)) == 1
    for i in range(2):
        _, result = env.step(
            {"type": "PLAY_CARD", "params": {"hand_index": 0, "row": 1, "col": i}}
        )
        assert result.legal

    ember_kind = ENEMY_ID_TO_KIND["e086_SpiritEmber"]
    cpp_embers = sum(
        st.enemy[r][c].id != 0 and st.enemy[r][c].kind == ember_kind
        for r in range(2)
        for c in range(5)
    )
    py_embers = sum(
        unit is not None and unit.def_id == "e086_SpiritEmber"
        for row in env.state.enemy_board
        for unit in row
    )
    assert cpp_embers == py_embers == 1

    # The same enemy-trash item is cleared at the next enemy-turn start in
    # both engines.
    trash = env.state.runtime.setdefault("enemy_zones", {}).setdefault("trash", [])
    trash.append({"def_id": "e003_Sentry_sc", "runtime": {}})
    _add_enemy(env, "e003_Sentry_sc", 0, 0, hp=99, cd=99)
    st = sync_state_from_python(env, bundle, seed=4)
    assert st.enemy_trash_n == 1
    py_pass = {"type": "PASS", "params": {}}
    _, result = env.step(py_pass)
    assert result.legal
    cpp_pass = _FFI.new("Action *")
    cpp_pass.type = 9
    assert lib.qp_step_action(st, bundle.ctx, cpp_pass) == 1
    assert st.enemy_trash_n == 0
    assert env.state.runtime["enemy_zones"]["trash"] == []


def test_cpp_pawn_trigger_observer_parity():
    env, bundle = _make_asc4_env()
    _clear_boards(env)
    env.state.hand = [CardInstance("test-h1", "pawn", "HAND")]
    env.state.deck = [CardInstance("test-d1", "pawn", "DECK")]
    env.state.turn_index = 7
    env.state.runtime["turn_draw_countdown"] = 3
    pawn = _add_player(env, "pawn", 1, 1)
    target = _add_enemy(env, "e003_Sentry_sc", 1, 1, hp=99, cd=99)
    _add_enemy(env, "e038_Observer_sc", 0, 2, hp=99, cd=99)

    st = sync_state_from_python(env, bundle, seed=5)
    lib = load_cpp_lib()
    action = _FFI.new("Action *")
    action.type = 2
    action.a = 1 * 5 + 1
    action.b = 1 * 5 + 1
    assert lib.qp_step_action(st, bundle.ctx, action) == 1
    _, result = env.step(
        {
            "type": "NORMAL_ATTACK",
            "params": {"source_id": pawn.instance_id, "target_id": target.instance_id},
        }
    )
    assert result.legal
    assert sum(st.hand[i].id == 1 for i in range(st.hand_n)) == 0
    assert sum(st.deck[i].id == 1 for i in range(st.deck_n)) == 0
    assert sum(card.def_id == "pawn" for card in env.state.hand) == 0
    assert sum(card.def_id == "pawn" for card in env.state.deck) == 0
    assert target.hp == st.enemy[1][1].hp == 98


def test_strict_no_future_map_context_flag():
    b_def, meta = load_training_scenario(ASC4_PATH, enemy_csv=ENEMY_CSV)
    strict = build_scenario_context(
        b_def, meta["battle_config"], strict_no_future_map=True
    )
    normal = build_scenario_context(b_def, meta["battle_config"])
    assert strict.ctx.strict_no_future_map == 1
    assert normal.ctx.strict_no_future_map == 0


def test_value_bias_custom_weight():
    defaults = get_default_weights_dict()
    assert defaults["value_bias"] == 0.0
    weights = dict_to_eval_weights({"value_bias": 123.5})
    assert float(weights.value_bias) == 123.5


def test_cpp_guillotine_and_front_rook_features():
    env, bundle = _make_asc4_env()
    _clear_boards(env)
    front = _add_player(env, "rook", 1, 0)
    front.atk = 7
    back = _add_player(env, "rook", 0, 0)
    back.atk = 5
    _add_enemy(env, "e037_Guillotine_ex", 0, 2, hp=5, cd=99)

    phi = extract_public_features_cpp(env, bundle, seed=6)
    idx = {name: i for i, name in enumerate(EVAL_FEATURE_NAMES)}
    assert phi[idx["guillotine_cnt"]] == 1.0
    assert phi[idx["rook_front_atk"]] == 7.0
    assert phi[idx["rook_all_atk"]] == 12.0
