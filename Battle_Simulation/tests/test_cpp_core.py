from __future__ import annotations

from pathlib import Path

from checkmate_sim.cpp_engine import (
    EVAL_FEATURE_NAMES,
    build_scenario_context,
    cpp_action_to_python,
    dict_to_eval_weights,
    extract_public_features_cpp,
    get_default_weights_dict,
    load_cpp_lib,
    make_search_config,
    run_bfs_ablation_cpp,
    run_episode_cpp,
    search_best_action_cpp,
    sync_state_from_python,
)
from checkmate_sim.env import CheckmateBattleEnv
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


def test_cpp_dll_loads_and_matches_abi():
    lib = load_cpp_lib()
    assert lib.qp_sizeof_state() > 0
    assert lib.qp_sizeof_context() > 0


def test_cpp_python_step_equivalence_on_deterministic_actions():
    env, bundle = _make_asc4_env(seed=777001)
    lib = load_cpp_lib()

    # Step through 8 non-draw deterministic actions in both Python and C++ and compare public board/HP/Alert/Charge
    for step_idx in range(8):
        if env.state.terminal:
            break
        py_st = env.state
        cpp_st = sync_state_from_python(env, bundle, seed=100 + step_idx)

        # Pick a deterministic PLAY_CARD (non-King) or NORMAL_ATTACK or PASS
        legal = env.get_legal_actions(include_moves=False)
        chosen = None
        for la in legal:
            if la["type"] == "PLAY_CARD":
                hi = la["params"]["hand_index"]
                if py_st.hand[hi].def_id != "king":
                    chosen = la
                    break
        if chosen is None:
            chosen = next((la for la in legal if la["type"] == "NORMAL_ATTACK"), legal[-1])

        # Translate to C++ Action and step both
        from checkmate_sim.cpp_engine import _FFI

        c_act = _FFI.new("Action *")
        if chosen["type"] == "PLAY_CARD":
            c_act.type = 1
            c_act.a = chosen["params"]["hand_index"]
            c_act.b = chosen["params"]["row"]
            c_act.c = chosen["params"]["col"]
        elif chosen["type"] == "NORMAL_ATTACK":
            src = next(u for row in py_st.player_board for u in row if u is not None and u.instance_id == chosen["params"]["source_id"])
            tgt = next(u for row in py_st.enemy_board for u in row if u is not None and u.instance_id == chosen["params"]["target_id"])
            c_act.type = 2
            c_act.a = src.row * 5 + src.col
            c_act.b = tgt.row * 5 + tgt.col
        else:
            c_act.type = 9

        ok = lib.qp_step_action(cpp_st, bundle.ctx, c_act)
        assert ok == 1
        _, py_res = env.step(chosen)
        assert py_res.legal

        # Compare core public state fields
        assert int(cpp_st.player_hp) == int(env.state.player_hp)
        assert int(cpp_st.alert_val) == int(env.state.alert.value)
        assert int(cpp_st.ability_charge) == int(env.state.ability_charge)
        assert int(cpp_st.wave_idx) == int(env.state.wave_index)
        assert int(cpp_st.hand_n) == len(env.state.hand)
        for r in range(2):
            for c in range(5):
                pu = env.state.player_board[r][c]
                cu = cpp_st.player[r][c]
                if pu is None:
                    assert int(cu.id) == 0
                else:
                    assert int(cu.id) != 0
                    assert int(cu.hp) == int(pu.hp)
                    assert int(cu.atk) == int(pu.atk)


def test_cpp_search_zero_leakage_invariance_to_hidden_deck_order():
    """Shuffling the hidden deck order must NOT change C++ search decision or score!"""
    env1, bundle = _make_asc4_env(seed=777001)
    env2, _ = _make_asc4_env(seed=777001)
    # Reverse hidden deck order in env2 (same public multiset, completely different hidden order!)
    env2.state.deck.reverse()

    cfg = make_search_config(
        max_depth=4,
        node_cap=8000,
        layer_beam=48,
        num_crisis_worlds=6,
        num_threads=4,
        enable_crisis_cvar=True,
    )
    act1, info1 = search_best_action_cpp(env1, bundle, cfg, step_seed=12345)
    act2, info2 = search_best_action_cpp(env2, bundle, cfg, step_seed=12345)
    assert act1 == act2
    assert info1["nodes_expanded"] == info2["nodes_expanded"]
    assert abs(info1["best_score"] - info2["best_score"]) < 1e-9


def test_cpp_pass_action_is_removed_when_turn_draw_is_due():
    """C++ search must not generate PASS when TURN_DRAW is forced (countdown 0)."""
    from checkmate_sim.cpp_engine import _FFI

    env, bundle = _make_asc4_env(seed=777001)
    env.state.runtime["turn_draw_countdown"] = 0
    lib = load_cpp_lib()
    st = sync_state_from_python(env, bundle, seed=777001)
    acts = _FFI.new("Action[512]")
    n = lib.qp_gen_legal(st, bundle.ctx, acts)
    types = [int(acts[i].type) for i in range(n)]
    assert 7 in types  # ACT_TURN_DRAW
    assert 9 not in types  # ACT_PASS


def test_cpp_tree_search_mode_zero_leakage_invariance():
    """The pure-DFS tree mode must also be invariant to hidden deck order."""
    env1, bundle = _make_asc4_env(seed=777001)
    env2, _ = _make_asc4_env(seed=777001)
    env2.state.deck.reverse()
    cfg = make_search_config(
        max_depth=4,
        node_cap=3000,
        layer_beam=48,
        num_crisis_worlds=6,
        num_threads=2,
        enable_crisis_cvar=True,
        use_tree_search=True,
        tree_branch_width=2,
        tree_depth_limit=4,
        use_nogoods=True,
        use_backjump=True,
    )
    act1, info1 = search_best_action_cpp(env1, bundle, cfg, step_seed=12345)
    act2, info2 = search_best_action_cpp(env2, bundle, cfg, step_seed=12345)
    assert act1 == act2
    assert info1["nodes_expanded"] > 0
    assert info1["nodes_expanded"] == info2["nodes_expanded"]
    assert abs(info1["best_score"] - info2["best_score"]) < 1e-9


def test_cpp_bfs_ablation_high_speed_and_pareto_reduction():
    env, bundle = _make_asc4_env(seed=777001)
    cfg = make_search_config(max_depth=6, node_cap=50000, layer_beam=0, pareto_exact_enemy=False)
    res = run_bfs_ablation_cpp(env, bundle, cfg)
    assert res["expanded_total"] > 100
    assert res["pareto_pruned"] > 0
    assert res["nodes_per_sec"] > 50_000.0  # orders of magnitude faster than Python ~1.5k n/s


def test_cpp_native_episode_runner():
    _, bundle = _make_asc4_env(seed=777001)
    cfg = make_search_config(max_depth=4, node_cap=4000, layer_beam=32, num_crisis_worlds=4, num_threads=4)
    ep = run_episode_cpp(bundle, cfg, seed=777001, max_steps=120)
    assert ep["steps"] > 0
    assert ep["wave"] >= 1
    assert ep["nodes_per_sec"] > 50_000.0


def test_cpp_public_value_never_rewards_alert_penalty():
    from checkmate_sim.cpp_engine import _FFI

    lib = load_cpp_lib()
    _, bundle = _make_asc4_env(seed=777001)
    st_pre = _FFI.new("BattleState *")
    lib.qp_reset_battle(st_pre, bundle.ctx, 123, 2)
    st_pre.alert_val = 9
    st_pre.alert_level = 3
    st_pre.alert_warning = 1

    st_post = _FFI.new("BattleState *")
    _FFI.memmove(st_post, st_pre, _FFI.sizeof("BattleState"))
    st_post.player_hp = 1
    st_post.alert_val = 0
    st_post.alert_level = 0
    st_post.alert_warning = 0
    st_post.alert_penalties_taken = 1

    assert lib.qp_public_value(st_pre) > lib.qp_public_value(st_post)

    # Also verify hp=4 -> hp=3 with alert reset
    st_pre.player_hp = 4
    st_post.player_hp = 3
    assert lib.qp_public_value(st_pre) > lib.qp_public_value(st_post)


def test_cpp_white_talisman_copies_dead_enemy():
    from checkmate_sim.cpp_engine import ENEMY_ID_TO_KIND, _FFI

    lib = load_cpp_lib()
    _, bundle = _make_asc4_env(seed=777001)
    st = _FFI.new("BattleState *")
    lib.qp_reset_battle(st, bundle.ctx, 777001, 20)
    # Clear enemy board and place White.tlsm + a 1-HP Pathogen, then kill Pathogen via Pawn front attack
    for r in range(2):
        for c in range(5):
            st.enemy[r][c].id = 0
    wt_tid = bundle.enemy_id_to_tid["e029_White_tlsm"]
    pg_tid = bundle.enemy_id_to_tid["e030_Pathogen_mw"]
    st.enemy[0][2].id = wt_tid
    st.enemy[0][2].kind = ENEMY_ID_TO_KIND["e029_White_tlsm"]
    st.enemy[0][2].hp = 1
    st.enemy[0][2].max_hp = 1
    st.enemy[0][2].level = 1

    st.enemy[1][0].id = pg_tid
    st.enemy[1][0].kind = ENEMY_ID_TO_KIND["e030_Pathogen_mw"]
    st.enemy[1][0].hp = 1
    st.enemy[1][0].max_hp = 5
    st.enemy[1][0].atk = 3
    st.enemy[1][0].level = 2

    # Place an active Pawn(atk=1) at player (1,0) and attack Pathogen(1,0)
    st.player[1][0].id = 1
    st.player[1][0].hp = 2
    st.player[1][0].max_hp = 2
    st.player[1][0].atk = 1
    st.player[1][0].level = 1
    st.player[1][0].flags = 1  # UF_ACTIVE

    c_act = _FFI.new("Action *")
    c_act.type = 2  # NORMAL_ATTACK
    c_act.a = 1 * 5 + 0
    c_act.b = 1 * 5 + 0
    assert lib.qp_step_action(st, bundle.ctx, c_act) == 1
    assert st.enemy[0][2].kind == ENEMY_ID_TO_KIND["e030_Pathogen_mw"]
    assert st.enemy[0][2].hp >= 1


def test_cpp_eval_weights_feature_dot_parity():
    lib = load_cpp_lib()
    env, bundle = _make_asc4_env(seed=777001)
    defaults = get_default_weights_dict()
    assert len(EVAL_FEATURE_NAMES) == int(lib.qp_num_eval_features())

    st = sync_state_from_python(env, bundle, seed=1)
    phi = extract_public_features_cpp(env, bundle, seed=1)
    dot_val = sum(phi[i] * defaults[name] for i, name in enumerate(EVAL_FEATURE_NAMES))
    direct_val = float(lib.qp_public_value(st))
    assert abs(dot_val - direct_val) < 1e-9

    # Custom weight override changes value linearly
    custom = dict_to_eval_weights({"player_hp": defaults["player_hp"] + 10.0})
    custom_val = float(lib.qp_public_value_w(st, custom))
    assert abs((custom_val - direct_val) - 10.0 * int(st.player_hp)) < 1e-9

    # Search with explicit default weights matches search with weights=None bit-for-bit
    cfg_none = make_search_config(max_depth=4, node_cap=4000, layer_beam=32, num_crisis_worlds=4, num_threads=2)
    cfg_def = make_search_config(
        max_depth=4, node_cap=4000, layer_beam=32, num_crisis_worlds=4, num_threads=2, weights=defaults
    )
    act1, info1 = search_best_action_cpp(env, bundle, cfg_none, step_seed=999)
    act2, info2 = search_best_action_cpp(env, bundle, cfg_def, step_seed=999)
    assert act1 == act2
    assert abs(info1["best_score"] - info2["best_score"]) < 1e-9
    assert info1["nodes_expanded"] == info2["nodes_expanded"]


def test_cpp_multithreaded_bfs_and_unbounded_depth():
    """Verify OpenMP parallel main BFS is deterministic, zero-leakage, and supports max_depth=0 (unlimited)."""
    env1, bundle = _make_asc4_env(seed=777001)
    env2, _ = _make_asc4_env(seed=777001)
    env2.state.deck.reverse()  # completely different hidden deck order

    cfg_unbounded_mt = make_search_config(
        max_depth=0,  # unlimited depth, bounded only by node_cap / wave clear
        node_cap=80000,
        layer_beam=64,
        num_crisis_worlds=8,
        num_threads=8,
        enable_crisis_cvar=True,
        stop_at_wave_clear=True,
        enable_enemy_chance_tree=True,
    )
    act1, info1 = search_best_action_cpp(env1, bundle, cfg_unbounded_mt, step_seed=54321)
    act2, info2 = search_best_action_cpp(env2, bundle, cfg_unbounded_mt, step_seed=54321)
    assert act1 == act2
    assert info1["nodes_expanded"] == info2["nodes_expanded"]
    assert abs(info1["best_score"] - info2["best_score"]) < 1e-9
    assert info1["reached_depth"] >= 10

    # Also verify repeated runs with 8 threads are strictly deterministic
    act3, info3 = search_best_action_cpp(env1, bundle, cfg_unbounded_mt, step_seed=54321)
    assert act1 == act3
    assert info1["nodes_expanded"] == info3["nodes_expanded"]
    assert abs(info1["best_score"] - info3["best_score"]) < 1e-9


def test_cpp_play_checkmate_target_avoids_trance_and_matches_python():
    """cpp_action_to_python must align PLAY_CHECKMATE manual_targets with C++ (avoiding Trance when RailGun exists)."""
    from checkmate_sim.cpp_engine import _FFI

    env, _ = _make_asc4_env(seed=777001)
    pst = env.state
    pst.ability_charge = 5
    # Clear boards and place Pawn(0,0) + RailGun(0,0) + Trance(1,3)
    for r in range(2):
        for c in range(5):
            pst.player_board[r][c] = None
            pst.enemy_board[r][c] = None

    from checkmate_sim.models import Program

    pawn = Program(
        instance_id="card-pawn",
        def_id="pawn",
        name="Pawn",
        owner="PLAYER",
        row=0,
        col=1,
        atk=1,
        hp=2,
        max_hp=2,
        level=1,
        tags=frozenset({"CHESS", "PAWN"}),
        active=True,
        manual_used=False,
    )
    railgun = Program(
        instance_id="enemy-rail",
        def_id="e018_RailGun_sc",
        name="RailGun.sc",
        owner="ENEMY",
        row=1,
        col=0,
        atk=5,
        hp=1,
        max_hp=4,
        level=2,
        tags=frozenset(),
        countdown=4,
    )
    trance = Program(
        instance_id="enemy-trance",
        def_id="e035_Trance_ex",
        name="Trance.ex",
        owner="ENEMY",
        row=1,
        col=2,
        atk=0,
        hp=1,
        max_hp=1,
        level=2,
        tags=frozenset(),
        countdown=None,
    )
    pst.player_board[0][1] = pawn
    pst.enemy_board[1][0] = railgun
    pst.enemy_board[1][2] = trance

    c_act = _FFI.new("Action *")
    c_act.type = 8  # PLAY_CHECKMATE
    c_act.b = 0
    c_act.c = 4
    py_act = cpp_action_to_python(env, c_act)
    assert py_act["type"] == "PLAY_CHECKMATE"
    mt = py_act["params"].get("manual_targets") or {}
    assert mt.get("card-pawn") == "enemy-rail"
