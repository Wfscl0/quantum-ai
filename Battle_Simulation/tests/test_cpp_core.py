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


def test_cpp_navigation_route_selector_sets_alert_one_and_countdown_five():
    """C++ mirrors the native A4 route-selector post-choice state."""
    battle_def = {
        "player_hp": 20,
        "deck": "CHECKMATE_DEFAULT",
        "board": {"rows": 2, "cols": 5},
        "enemy_catalog": {
            "Navigation": {
                "id": "Navigation",
                "name": "Navigation",
                "level": 1,
                "atk": 0,
                "hp": 1,
                "default_countdown": 6,
                "countdown_after_action": 6,
                "attack_hits": 1,
                "tags": ["ENEMY", "SPECIAL_OBJECT", "ROUTE_SELECTOR"],
                "metadata": {"role": "route_selector"},
            }
        },
        "waves": [
            {
                "id": "nav",
                "spawns": [
                    {
                        "enemy_id": "Navigation",
                        "row": 0,
                        "col": 2,
                        "countdown_override": 6,
                    }
                ],
            }
        ],
    }
    bundle = build_scenario_context(battle_def)
    lib = load_cpp_lib()
    from checkmate_sim.cpp_engine import _FFI

    st = _FFI.new("BattleState *")
    lib.qp_reset_battle(st, bundle.ctx, 123, 20)
    assert int(st.alert_val) == 1
    assert int(st.enemy[0][2].cd) == 5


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


def test_cpp_safe_draw_dominance_whitelist_blocks_zero_atk_threats():
    """Zero-ATK threats like Miasma.ex must NEVER trigger safe_draw_dominance attack pruning."""
    from checkmate_sim.models import Program

    env, bundle = _make_asc4_env(seed=777001)
    pst = env.state
    for r in range(2):
        for c in range(5):
            pst.player_board[r][c] = None
            pst.enemy_board[r][c] = None

    pst.player_board[1][2] = Program(
        instance_id="card-rook",
        def_id="rook",
        name="Rook",
        owner="PLAYER",
        row=1,
        col=2,
        atk=5,
        hp=4,
        max_hp=4,
        level=1,
        tags=frozenset({"CHESS", "ROOK"}),
        active=True,
        manual_used=False,
    )
    pst.enemy_board[1][2] = Program(
        instance_id="enemy-miasma",
        def_id="e032_Miasma_ex",
        name="Miasma.ex",
        owner="ENEMY",
        row=1,
        col=2,
        atk=0,
        hp=1,
        max_hp=3,
        level=2,
        tags=frozenset(),
        countdown=2,
    )
    pst.hand.clear()
    pst.runtime["turn_draw_countdown"] = 0
    pst.alert.value = 1

    cfg_on = make_search_config(
        max_depth=6,
        node_cap=20000,
        layer_beam=48,
        num_threads=2,
        safe_draw_dominance=True,
        safe_draw_min_cd=2,
        safe_draw_max_enemy_atk=0,
        safe_draw_time_scale=0.0,
        safe_draw_prune_attack=True,
    )
    cfg_off = make_search_config(
        max_depth=6,
        node_cap=20000,
        layer_beam=48,
        num_threads=2,
        safe_draw_dominance=False,
    )
    act_on, info_on = search_best_action_cpp(env, bundle, cfg_on, step_seed=1234)
    act_off, info_off = search_best_action_cpp(env, bundle, cfg_off, step_seed=1234)
    # safe_draw_dominance must be a complete no-op on zero-ATK threats (Miasma.ex),
    # and NORMAL_ATTACK must remain unpruned in root_actions!
    assert "NORMAL_ATTACK" in {r["action"]["type"] for r in info_on["root_actions"]}
    assert act_on == act_off
    assert info_on["nodes_expanded"] == info_off["nodes_expanded"]
    assert abs(info_on["best_score"] - info_off["best_score"]) < 1e-9


def test_cpp_safe_draw_dominance_allows_chip_and_develops_on_section0():
    """On section0 BitCache(cd=7), safe_draw_dominance must not kill BitCache while draw/setup remain."""
    from checkmate_sim.a4_generation import A4GenerationConfig
    from checkmate_sim.a4_route_options import generate_a4_route_options, materialize_a4_level
    from checkmate_sim.enemy_data import load_enemy_csv

    cat = load_enemy_csv(str(ENEMY_CSV))
    opts = generate_a4_route_options(cat, A4GenerationConfig(seed=447011051))
    level = materialize_a4_level(cat, opts, [0, 0, 0])
    env = CheckmateBattleEnv()
    env.reset(level, seed=447011051, config=None)
    bundle = build_scenario_context(level, strict_no_future_map=False)

    # Place a Pawn(atk=1) facing the 3-HP section0 BitCache(cd=7): chipping is allowed.
    from checkmate_sim.models import Program
    env.state.player_board[1][2] = Program(
        instance_id="card-pawn-s0",
        def_id="pawn",
        name="Pawn",
        owner="PLAYER",
        row=1,
        col=2,
        atk=1,
        hp=2,
        max_hp=2,
        level=1,
        tags=frozenset({"CHESS", "PAWN"}),
        active=True,
        manual_used=False,
    )
    env.state.runtime["turn_draw_countdown"] = 0

    cfg = make_search_config(
        max_depth=8,
        node_cap=40000,
        layer_beam=64,
        num_threads=2,
        safe_draw_dominance=True,
        safe_draw_min_cd=2,
        safe_draw_max_enemy_atk=0,
        safe_draw_time_scale=0.0,
        safe_draw_prune_attack=True,
        dominance_prune=True,  # even if legacy flag is passed, must not short-circuit
    )
    act_chip, info_chip = search_best_action_cpp(env, bundle, cfg, step_seed=777)
    # Non-lethal chip attack against 3-HP BitCache remains legal in root_actions
    assert "NORMAL_ATTACK" in {r["action"]["type"] for r in info_chip["root_actions"]}
    assert act_chip["type"] in {"TURN_DRAW", "PLAY_CARD"}

    # Now make the Pawn lethal (atk=3) vs BitCache(hp=3): premature clear must be pruned!
    env.state.player_board[1][2].atk = 3
    act_lethal, info_lethal = search_best_action_cpp(env, bundle, cfg, step_seed=777)
    assert "NORMAL_ATTACK" not in {r["action"]["type"] for r in info_lethal["root_actions"]}
    assert act_lethal["type"] in {"TURN_DRAW", "PLAY_CARD"}


def _make_simple_enemy_env(enemy_spawns: list[dict], *, player_hp: int = 20, turn_index: int = 0):
    from checkmate_sim.enemy_data import load_enemy_csv

    cat = load_enemy_csv(str(ENEMY_CSV)).runtime_definitions()
    level = {
        "player_hp": player_hp,
        "deck": "CHECKMATE_DEFAULT",
        "board": {"rows": 2, "cols": 5},
        "enemy_catalog": cat,
        "waves": [{"id": "test_w", "spawns": enemy_spawns}],
    }
    env = CheckmateBattleEnv()
    env.reset(level, seed=12345, config=None)
    env.state.turn_index = turn_index
    bundle = build_scenario_context(level, strict_no_future_map=False)
    return env, bundle


def test_cpp_public_value_does_not_saturate_on_w25():
    """On native 25-wave A4 (wave_idx=24), non-terminal values must exceed 5000 without clamping."""
    from checkmate_sim.a4_generation import A4GenerationConfig
    from checkmate_sim.a4_route_options import generate_a4_route_options, materialize_a4_level
    from checkmate_sim.cpp_engine import _FFI
    from checkmate_sim.enemy_data import load_enemy_csv

    cat = load_enemy_csv(str(ENEMY_CSV))
    opts = generate_a4_route_options(cat, A4GenerationConfig(seed=447011051))
    level = materialize_a4_level(cat, opts, [0, 0, 0])
    assert len(level["waves"]) == 25
    bundle = build_scenario_context(level, strict_no_future_map=False)
    lib = load_cpp_lib()

    st_hi = _FFI.new("BattleState *")
    lib.qp_reset_battle(st_hi, bundle.ctx, 1, 20)
    st_hi.wave_idx = 24
    st_hi.player_hp = 20
    st_hi.enemy[0][2].hp = 20

    st_lo = _FFI.new("BattleState *")
    lib.qp_reset_battle(st_lo, bundle.ctx, 1, 20)
    st_lo.wave_idx = 24
    st_lo.player_hp = 10
    st_lo.enemy[0][2].hp = 20

    v_hi = float(lib.qp_public_value(st_hi))
    v_lo = float(lib.qp_public_value(st_lo))
    assert 5000.0 < v_hi < 50000.0
    assert v_hi > v_lo + 100.0


def test_cpp_python_silenced_knight_init_parity():
    """A hand Knight with effects_removed=True must not deal INIT damage in Python or C++."""
    from checkmate_sim.cpp_engine import _FFI, CARD_NAME_TO_ID
    from checkmate_sim.models import CardInstance

    env, bundle = _make_simple_enemy_env(
        [{"enemy_id": "e003_Sentry_sc", "row": 0, "col": 2, "countdown_override": 9}],
    )
    knight = CardInstance(
        instance_id="silenced-knight-1",
        def_id="knight",
        zone="HAND",
        runtime={"effects_removed": True},
    )
    env.state.hand = [knight]
    env.state.runtime["turn_draw_countdown"] = 5
    sentry_hp0 = env.state.enemy_board[0][2].hp

    lib = load_cpp_lib()
    st = sync_state_from_python(env, bundle, seed=1)

    py_act = {"type": "PLAY_CARD", "params": {"hand_index": 0, "row": 0, "col": 2}}
    _, py_res = env.step(py_act)
    assert py_res.legal
    py_hp1 = env.state.enemy_board[0][2].hp

    act = _FFI.new("Action *")
    act.type = 1  # ACT_PLAY_CARD
    act.a = 0
    act.b = 0
    act.c = 2
    assert lib.qp_step_action(st, bundle.ctx, act)
    cpp_hp1 = int(st.enemy[0][2].hp)

    assert py_hp1 == sentry_hp0
    assert cpp_hp1 == sentry_hp0


def test_tsukuyomi_and_afterimage_only_protect_enemy_targets():
    """Tsukuyomi(-5) and Afterimage(0 dmg) must not reduce damage dealt to player units."""
    from checkmate_sim.cpp_engine import _FFI
    from checkmate_sim.models import Program
    from checkmate_sim.resolver import deal_damage

    # Tsukuyomi(counter=0) + Moonlight(4 ATK, cd=1) facing a 5-HP Rook
    env, bundle = _make_simple_enemy_env(
        [
            {"enemy_id": "e087_Tsukuyomi_dark", "row": 0, "col": 4, "countdown_override": 9},
            {"enemy_id": "e088_Moonlight", "row": 0, "col": 2, "countdown_override": 1},
        ],
    )
    rook = Program(
        instance_id="rook-tsuk",
        def_id="rook",
        name="Rook",
        owner="PLAYER",
        row=0,
        col=2,
        atk=3,
        hp=5,
        max_hp=5,
        level=2,
        tags=frozenset({"CHESS", "ROOK"}),
        active=True,
        manual_used=False,
    )
    env.state.player_board[0][2] = rook
    env.state.runtime["turn_draw_countdown"] = 5

    # Enemy-side damage still gets -5 reduction
    moon = env.state.enemy_board[0][2]
    moon.hp = 10
    moon.max_hp = 10
    deal_damage(env.state, None, moon, 4, "TRUE")
    assert moon.hp == 10

    # Moonlight (4 ATK) hits player Rook (5 HP) -> must deal full 4 damage in Python and C++
    moon.atk = 4
    lib = load_cpp_lib()
    st = sync_state_from_python(env, bundle, seed=1)

    py_void0 = len(env.state.void)
    cpp_void0 = int(st.void_n)

    env.step({"type": "PASS"})
    assert env.state.player_board[0][2] is None
    assert len(env.state.void) == py_void0 + 1

    act = _FFI.new("Action *")
    act.type = 9  # ACT_PASS
    assert lib.qp_step_action(st, bundle.ctx, act)
    assert int(st.player[0][2].id) == 0
    assert int(st.void_n) == cpp_void0 + 1

    # Afterimage must not block damage to a player unit
    ai_env, _ = _make_simple_enemy_env(
        [{"enemy_id": "e059_Afterimage", "row": 0, "col": 4, "countdown_override": 9}],
    )
    p_rook = Program(
        instance_id="rook-ai",
        def_id="rook",
        name="Rook",
        owner="PLAYER",
        row=0,
        col=2,
        atk=3,
        hp=5,
        max_hp=5,
        level=2,
        tags=frozenset({"CHESS", "ROOK"}),
        active=True,
        manual_used=False,
    )
    ai_env.state.player_board[0][2] = p_rook
    deal_damage(ai_env.state, None, p_rook, 3, "TRUE")
    assert p_rook.hp == 2


def test_cpp_python_treasure_manual_summons_curse():
    """e083_Treasure_dark manual action spawns e084_Curse and increments counter in both Python and C++."""
    from checkmate_sim.cpp_engine import _FFI

    env, bundle = _make_simple_enemy_env(
        [{"enemy_id": "e083_Treasure_dark", "row": 0, "col": 2, "countdown_override": 1}],
    )
    env.state.runtime["turn_draw_countdown"] = 5

    lib = load_cpp_lib()
    st = sync_state_from_python(env, bundle, seed=1)

    env.step({"type": "PASS"})
    py_enemies = [e for r in env.state.enemy_board for e in r if e is not None]
    assert sum(1 for e in py_enemies if e.def_id == "e084_Curse") == 1
    assert env.state.enemy_board[0][2].runtime.get("counter", 0) == 1

    act = _FFI.new("Action *")
    act.type = 9  # ACT_PASS
    assert lib.qp_step_action(st, bundle.ctx, act)
    cpp_enemy_count = sum(1 for r in range(2) for c in range(5) if int(st.enemy[r][c].id) != 0)
    assert cpp_enemy_count == 2
    assert int(st.enemy[0][2].counter) == 1


def test_cpp_unique_turn_allows_trigger_on_turn_zero():
    """Unset unique_turn (-1) must not suppress UNIQUE triggers on turn_index == 0."""
    from checkmate_sim.cpp_engine import ENEMY_ID_TO_KIND

    env, bundle = _make_simple_enemy_env(
        [{"enemy_id": "e023_Chandelier_mw", "row": 0, "col": 2, "countdown_override": 9}],
        turn_index=0,
    )
    st = sync_state_from_python(env, bundle, seed=1)
    assert int(st.enemy[0][2].unique_turn) == -1
    assert int(st.enemy[0][2].kind) == ENEMY_ID_TO_KIND["e023_Chandelier_mw"]
    assert int(st.turn_idx) == 0


def test_cpp_python_king_reload_resets_card_state_but_griffin_keeps_it():
    """King reload clears runtime/flags/hand_hp on reloaded deck cards; Griffin leaves them intact."""
    from checkmate_sim.cpp_engine import _FFI
    from checkmate_sim.models import CardInstance

    # Part 1: King reload resets silenced/damaged cards in trash and void -> deck/hand
    env, bundle = _make_simple_enemy_env(
        [{"enemy_id": "e003_Sentry_sc", "row": 0, "col": 2, "countdown_override": 9}],
    )
    king_card = CardInstance(instance_id="king-reset-test", def_id="king", zone="HAND", runtime={})
    t_knight = CardInstance(
        instance_id="t-knight-sil",
        def_id="knight",
        zone="TRASH",
        runtime={"effects_removed": True, "hand_hp": 1},
    )
    v_rook = CardInstance(
        instance_id="v-rook-sil",
        def_id="rook",
        zone="VOID",
        runtime={"effects_removed": True, "hand_hp": 1},
    )
    env.state.hand = [king_card]
    env.state.deck = []
    env.state.trash = [t_knight]
    env.state.void = [v_rook]
    env.state.runtime["turn_draw_countdown"] = 5

    lib = load_cpp_lib()
    st = sync_state_from_python(env, bundle, seed=1)

    _, py_res = env.step({"type": "PLAY_CARD", "params": {"hand_index": 0, "row": 0, "col": 0}})
    assert py_res.legal
    assert len(env.state.trash) == 0
    assert len(env.state.void) == 0
    for c in list(env.state.deck) + list(env.state.hand):
        assert not c.runtime.get("effects_removed")
        assert c.runtime == {}

    act = _FFI.new("Action *")
    act.type = 1  # ACT_PLAY_CARD
    act.a = 0
    act.b = 0
    act.c = 0
    assert lib.qp_step_action(st, bundle.ctx, act)
    assert int(st.trash_n) == 0
    assert int(st.void_n) == 0
    for i in range(int(st.deck_n)):
        assert int(st.deck[i].flags) == 0
        assert int(st.deck[i].hand_hp) == 0
    for i in range(int(st.hand_n)):
        assert int(st.hand[i].flags) == 0
        assert int(st.hand[i].hand_hp) == 0

    # Part 2: Griffin manual reload preserves effects_removed / flags
    g_env, g_bundle = _make_simple_enemy_env(
        [{"enemy_id": "e082_Griffin_dark", "row": 0, "col": 2, "countdown_override": 1}],
    )
    g_knight = CardInstance(
        instance_id="g-knight-sil",
        def_id="knight",
        zone="TRASH",
        runtime={"effects_removed": True},
    )
    g_env.state.hand = []
    g_env.state.deck = []
    g_env.state.trash = [g_knight]
    g_env.state.runtime["turn_draw_countdown"] = 5

    g_st = sync_state_from_python(g_env, g_bundle, seed=1)
    g_env.step({"type": "PASS"})
    g_all_cards = list(g_env.state.deck) + list(g_env.state.hand)
    assert any(c.instance_id == "g-knight-sil" and c.runtime.get("effects_removed") for c in g_all_cards)

    g_act = _FFI.new("Action *")
    g_act.type = 9  # ACT_PASS
    assert lib.qp_step_action(g_st, g_bundle.ctx, g_act)
    assert int(g_st.trash_n) == 0
    cpp_flags = [int(g_st.deck[i].flags) for i in range(int(g_st.deck_n))] + [
        int(g_st.hand[i].flags) for i in range(int(g_st.hand_n))
    ]
    assert any(f & 1 for f in cpp_flags)


def test_cpp_python_blue_wrm_splashes_back_row_same_col():
    """Blue.wrm attacking (1, col) must still splash (0, col) in both Python and C++."""
    from checkmate_sim.cpp_engine import _FFI
    from checkmate_sim.models import Program

    env, bundle = _make_simple_enemy_env(
        [{"enemy_id": "e014_Blue_wrm", "row": 0, "col": 3, "countdown_override": 1}],
    )
    env.state.player_board[1][3] = Program(
        instance_id="front-rook",
        def_id="rook",
        name="Rook",
        owner="PLAYER",
        row=1,
        col=3,
        atk=0,
        hp=4,
        max_hp=4,
        level=2,
        tags=frozenset({"CHESS", "ROOK"}),
        active=True,
        manual_used=False,
    )
    env.state.player_board[0][3] = Program(
        instance_id="back-king",
        def_id="king",
        name="King",
        owner="PLAYER",
        row=0,
        col=3,
        atk=1,
        hp=1,
        max_hp=1,
        level=3,
        tags=frozenset({"CHESS", "KING"}),
        active=True,
        manual_used=False,
    )
    env.state.runtime["turn_draw_countdown"] = 5

    lib = load_cpp_lib()
    st = sync_state_from_python(env, bundle, seed=1)

    env.step({"type": "PASS"})
    assert env.state.terminal and env.state.result == "LOSE"

    act = _FFI.new("Action *")
    act.type = 9  # ACT_PASS
    assert lib.qp_step_action(st, bundle.ctx, act)
    assert int(st.terminal) == 1 and int(st.result) == 2


def test_cpp_python_griffin_pushes_volatile_black_virus_to_void():
    """Griffin.dark pushing back-row units sends VOLATILE Black.virus to VOID, not DECK."""
    from checkmate_sim.cpp_engine import _FFI
    from checkmate_sim.models import Program

    env, bundle = _make_simple_enemy_env(
        [{"enemy_id": "e082_Griffin_dark", "row": 0, "col": 2, "countdown_override": 1}],
    )
    env.state.hand = []
    env.state.deck = []
    env.state.trash = []
    env.state.void = []
    env.state.player_board[0][1] = Program(
        instance_id="bv-unit",
        def_id="e028_Black_virus",
        name="Black.virus",
        owner="PLAYER",
        row=0,
        col=1,
        atk=0,
        hp=1,
        max_hp=1,
        level=0,
        tags=frozenset({"TRANSFORMED", "NO_EFFECT", "VOLATILE"}),
        active=True,
        manual_used=False,
        runtime={"effects_removed": True, "transformed_from_enemy": True},
    )
    env.state.player_board[0][2] = Program(
        instance_id="norm-pawn",
        def_id="pawn",
        name="Pawn",
        owner="PLAYER",
        row=0,
        col=2,
        atk=1,
        hp=2,
        max_hp=2,
        level=1,
        tags=frozenset({"CHESS", "PAWN"}),
        active=True,
        manual_used=False,
    )
    env.state.runtime["turn_draw_countdown"] = 5

    lib = load_cpp_lib()
    st = sync_state_from_python(env, bundle, seed=1)

    env.step({"type": "PASS"})
    py_dh = [c.def_id for c in env.state.deck + env.state.hand]
    py_v = [c.def_id for c in env.state.void]
    assert py_v == ["e028_Black_virus"]
    assert py_dh == ["pawn"]

    act = _FFI.new("Action *")
    act.type = 9  # ACT_PASS
    assert lib.qp_step_action(st, bundle.ctx, act)
    assert int(st.void_n) == 1
    assert int(st.void_zone[0].id) >= 100
    cpp_dh_ids = [int(st.deck[i].id) for i in range(int(st.deck_n))] + [
        int(st.hand[i].id) for i in range(int(st.hand_n))
    ]
    assert cpp_dh_ids == [1]  # CARD_PAWN


def test_cpp_python_king_replenishes_full_chess_deck_from_empty_trash_and_black_virus():
    """Playing King with empty trash replenishes missing standard chess pieces across deck+hand+board."""
    from collections import Counter
    from checkmate_sim.cpp_engine import _FFI, CARD_NAME_TO_ID
    from checkmate_sim.models import CardInstance, Program

    env, bundle = _make_simple_enemy_env(
        [{"enemy_id": "e003_Sentry_sc", "row": 0, "col": 2, "countdown_override": 9}],
    )
    for c_idx in (0, 1):
        env.state.player_board[0][c_idx] = Program(
            instance_id=f"rk-{c_idx}",
            def_id="rook",
            name="Rook",
            owner="PLAYER",
            row=0,
            col=c_idx,
            atk=5,
            hp=4,
            max_hp=4,
            level=2,
            tags=frozenset({"CHESS", "ROOK"}),
            active=True,
            manual_used=False,
        )
    env.state.hand = [CardInstance("king-rep", "king", "HAND", {})]
    env.state.deck = []
    env.state.trash = []
    env.state.void = [
        CardInstance("bv-v1", "e028_Black_virus", "VOID", {"effects_removed": True}),
        CardInstance("bv-v2", "e028_Black_virus", "VOID", {"effects_removed": True}),
    ]
    env.state.runtime["turn_draw_countdown"] = 5

    lib = load_cpp_lib()
    st = sync_state_from_python(env, bundle, seed=1)

    _, res = env.step({"type": "PLAY_CARD", "params": {"hand_index": 0, "row": 0, "col": 2}})
    assert res.legal
    expected = {"pawn": 8, "rook": 2, "knight": 2, "bishop": 2, "queen": 1, "king": 1}
    py_counts = Counter(
        [c.def_id for c in env.state.deck + env.state.hand]
        + [p.def_id for r in env.state.player_board for p in r if p is not None]
    )
    assert dict(py_counts) == expected
    assert len(env.state.hand) == 5
    assert [c.def_id for c in env.state.void] == ["e028_Black_virus", "e028_Black_virus"]

    act = _FFI.new("Action *")
    act.type = 1  # ACT_PLAY_CARD
    act.a = 0
    act.b = 0
    act.c = 2
    assert lib.qp_step_action(st, bundle.ctx, act)
    cpp_counts = Counter(
        [int(st.deck[i].id) for i in range(int(st.deck_n))]
        + [int(st.hand[i].id) for i in range(int(st.hand_n))]
        + [
            int(st.player[r][c].id)
            for r in range(2)
            for c in range(5)
            if int(st.player[r][c].id) != 0
        ]
    )
    expected_cpp = {CARD_NAME_TO_ID[k]: v for k, v in expected.items()}
    assert dict(cpp_counts) == expected_cpp
    assert int(st.hand_n) == 5
    assert int(st.void_n) == 2


def test_cpp_virus_deadlock_escape_allows_rook_when_no_other_clearer():
    """When only a Rook remains with no deck/hand clearers, Black.virus attack must not be pruned."""
    from checkmate_sim.models import Program

    env, bundle = _make_simple_enemy_env(
        [{"enemy_id": "e028_Black_virus", "row": 0, "col": 2, "countdown_override": 9}],
    )
    env.state.hand = []
    env.state.deck = []
    env.state.trash = []
    env.state.player_board[0][2] = Program(
        instance_id="lone-rook",
        def_id="rook",
        name="Rook",
        owner="PLAYER",
        row=0,
        col=2,
        atk=5,
        hp=4,
        max_hp=4,
        level=2,
        tags=frozenset({"CHESS", "ROOK"}),
        active=True,
        manual_used=False,
    )
    env.state.runtime["turn_draw_countdown"] = 5

    cfg = make_search_config(
        max_depth=4,
        node_cap=20000,
        layer_beam=32,
        num_threads=2,
        stop_at_wave_clear=True,
    )
    act, info = search_best_action_cpp(env, bundle, cfg, step_seed=99)
    root_types = {r["action"]["type"] for r in info["root_actions"]}
    assert act["type"] in {"NORMAL_ATTACK", "MANUAL_EFFECT"} or bool(
        root_types & {"NORMAL_ATTACK", "MANUAL_EFFECT"}
    )


def test_cpp_prunes_empty_checkmate_and_useless_checkmate_token_moves():
    """PLAY_CHECKMATE must be pruned with no manual attacker; 0/1 Checkmate moves only to block cd<=1 atk>0."""
    from checkmate_sim.models import Program

    # 1) Empty player board + Charge=5 + active enemy -> PLAY_CHECKMATE pruned
    env, bundle = _make_simple_enemy_env(
        [{"enemy_id": "e003_Sentry_sc", "row": 0, "col": 2, "countdown_override": 6}],
    )
    env.state.enemy_board[0][2].hp = 99
    env.state.enemy_board[0][2].max_hp = 99
    env.state.ability_charge = 5
    env.state.hand = []
    env.state.runtime["turn_draw_countdown"] = 5
    cfg = make_search_config(max_depth=4, node_cap=20000, layer_beam=32, num_threads=2)
    act, info = search_best_action_cpp(env, bundle, cfg, step_seed=11)
    assert act["type"] != "PLAY_CHECKMATE"
    assert "PLAY_CHECKMATE" not in {r["action"]["type"] for r in info["root_actions"]}

    # 2) Only a Checkmate token on board + enemy cd=5 -> MOVE_PROGRAM of token pruned
    env.state.ability_charge = 0
    env.state.player_board[0][0] = Program(
        instance_id="cm-tok-1",
        def_id="checkmate",
        name="Checkmate",
        owner="PLAYER",
        row=0,
        col=0,
        atk=0,
        hp=1,
        max_hp=1,
        level=0,
        tags=frozenset({"ABILITY", "CHECKMATE", "VOLATILE"}),
        active=True,
        manual_used=False,
    )
    act_idle, info_idle = search_best_action_cpp(env, bundle, cfg, step_seed=12)
    assert act_idle["type"] != "MOVE_PROGRAM"
    assert "MOVE_PROGRAM" not in {r["action"]["type"] for r in info_idle["root_actions"]}

    # 3) Enemy with atk>0 and cd=1 in col 2 -> moving Checkmate token to col 2 IS allowed
    env.state.enemy_board[0][2].countdown = 1
    env.state.enemy_board[0][2].atk = 2
    act_blk, info_blk = search_best_action_cpp(env, bundle, cfg, step_seed=13)
    move_cols = {
        r["action"]["params"]["col"]
        for r in info_blk["root_actions"]
        if r["action"]["type"] == "MOVE_PROGRAM"
    }
    if act_blk["type"] == "MOVE_PROGRAM":
        move_cols.add(act_blk["params"]["col"])
    assert 2 in move_cols


def test_cpp_python_move_program_swaps_units_and_triggers_once():
    """Swapping two player units via MOVE_PROGRAM triggers on_card_moved only once on the active mover."""
    from checkmate_sim.cpp_engine import _FFI, CARD_NAME_TO_ID
    from checkmate_sim.models import Program

    env, bundle = _make_simple_enemy_env(
        [{"enemy_id": "e075_BlackThorns", "row": 0, "col": 4, "countdown_override": 9}],
    )
    rook = Program(
        instance_id="swap-rook",
        def_id="rook",
        name="Rook",
        owner="PLAYER",
        row=1,
        col=0,
        atk=3,
        hp=4,
        max_hp=4,
        level=2,
        tags=frozenset({"CHESS", "ROOK"}),
        active=True,
        manual_used=False,
    )
    bishop = Program(
        instance_id="swap-bishop",
        def_id="bishop",
        name="Bishop",
        owner="PLAYER",
        row=0,
        col=2,
        atk=2,
        hp=3,
        max_hp=3,
        level=2,
        tags=frozenset({"CHESS", "BISHOP"}),
        active=True,
        manual_used=False,
    )
    env.state.player_board[1][0] = rook
    env.state.player_board[0][2] = bishop
    env.state.runtime["turn_draw_countdown"] = 5

    lib = load_cpp_lib()
    st = sync_state_from_python(env, bundle, seed=1)

    _, res = env.step(
        {"type": "MOVE_PROGRAM", "params": {"source_id": "swap-rook", "row": 0, "col": 2}}
    )
    assert res.legal
    assert env.state.player_board[0][2] is rook
    assert env.state.player_board[1][0] is bishop
    assert rook.hp == 3  # BlackThorns hit active mover once
    assert bishop.hp == 3  # Passive swapped unit untouched

    act = _FFI.new("Action *")
    act.type = 5  # ACT_MOVE_PROGRAM
    act.a = 1 * 5 + 0
    act.b = 0
    act.c = 2
    assert lib.qp_step_action(st, bundle.ctx, act)
    assert int(st.player[0][2].id) == CARD_NAME_TO_ID["rook"]
    assert int(st.player[1][0].id) == CARD_NAME_TO_ID["bishop"]
    assert int(st.player[0][2].hp) == 3
    assert int(st.player[1][0].hp) == 3


def test_cpp_swap_pruning_keeps_rook_swap_and_prunes_idle_minor_swap():
    """Search-layer swap pruning keeps Rook swaps while pruning idle minor-piece swaps."""
    from checkmate_sim.models import Program

    env, bundle = _make_simple_enemy_env(
        [{"enemy_id": "e003_Sentry_sc", "row": 0, "col": 2, "countdown_override": 6}],
    )
    env.state.enemy_board[0][2].hp = 99
    env.state.enemy_board[0][2].max_hp = 99
    env.state.hand = []
    env.state.runtime["turn_draw_countdown"] = 5
    env.state.player_board[0][0] = Program(
        instance_id="swp-b", def_id="bishop", name="Bishop", owner="PLAYER",
        row=0, col=0, atk=2, hp=3, max_hp=3, level=2, tags=frozenset({"CHESS", "BISHOP"}),
        active=True, manual_used=False,
    )
    env.state.player_board[0][1] = Program(
        instance_id="swp-n", def_id="knight", name="Knight", owner="PLAYER",
        row=0, col=1, atk=3, hp=2, max_hp=2, level=2, tags=frozenset({"CHESS", "KNIGHT"}),
        active=True, manual_used=False,
    )
    env.state.player_board[1][0] = Program(
        instance_id="swp-r", def_id="rook", name="Rook", owner="PLAYER",
        row=1, col=0, atk=5, hp=4, max_hp=4, level=2, tags=frozenset({"CHESS", "ROOK"}),
        active=True, manual_used=False,
    )
    env.state.player_board[1][2] = Program(
        instance_id="swp-p", def_id="pawn", name="Pawn", owner="PLAYER",
        row=1, col=2, atk=1, hp=2, max_hp=2, level=1, tags=frozenset({"CHESS", "PAWN"}),
        active=True, manual_used=False,
    )
    cfg = make_search_config(max_depth=3, node_cap=20000, layer_beam=32, num_threads=2)
    act, info = search_best_action_cpp(env, bundle, cfg, step_seed=21)
    moves = {
        (r["action"]["params"]["source_id"], r["action"]["params"]["row"], r["action"]["params"]["col"])
        for r in info["root_actions"]
        if r["action"]["type"] == "MOVE_PROGRAM"
    }
    if act["type"] == "MOVE_PROGRAM":
        moves.add((act["params"]["source_id"], act["params"]["row"], act["params"]["col"]))
    assert ("swp-r", 1, 2) in moves
    assert ("swp-b", 0, 1) not in moves
    assert ("swp-n", 0, 0) not in moves


def test_cpp_python_checkmate_dynamically_targets_uncovered_back_row():
    """Python PLAY_CHECKMATE must dynamically retarget a back-row enemy uncovered mid-Checkmate, matching C++."""
    from checkmate_sim.cpp_engine import _FFI
    from checkmate_sim.models import Program

    env, bundle = _make_simple_enemy_env(
        [
            {"enemy_id": "e085_Amaterasu_dark", "row": 1, "col": 2, "countdown_override": 5},
            {"enemy_id": "e086_SpiritEmber", "row": 1, "col": 3, "countdown_override": 5},
            {"enemy_id": "e086_SpiritEmber", "row": 0, "col": 3, "countdown_override": 5},
        ],
        player_hp=2,
    )
    env.state.enemy_board[1][3].hp = 2
    env.state.enemy_board[0][3].hp = 1
    env.state.ability_charge = 5
    env.state.hand = []
    env.state.runtime["turn_draw_countdown"] = 5
    # Bishop(1,1) hits (1,3) killing SpiritEmber(1,3); Pawn(1,4) then acquires newly uncovered SpiritEmber(0,3)!
    env.state.player_board[1][1] = Program(
        instance_id="cm-b", def_id="bishop", name="Bishop", owner="PLAYER",
        row=1, col=1, atk=2, hp=3, max_hp=3, level=2, tags=frozenset({"CHESS", "BISHOP"}),
        active=True, manual_used=False,
    )
    env.state.player_board[1][4] = Program(
        instance_id="cm-p", def_id="pawn", name="Pawn", owner="PLAYER",
        row=1, col=4, atk=1, hp=2, max_hp=2, level=1, tags=frozenset({"CHESS", "PAWN"}),
        active=True, manual_used=False,
    )

    lib = load_cpp_lib()
    st = sync_state_from_python(env, bundle, seed=1)

    act = _FFI.new("Action *")
    act.type = 8  # ACT_PLAY_CHECKMATE
    act.a = 0
    act.b = 0
    act.c = 0
    py_act = cpp_action_to_python(env, act)
    _, res = env.step(py_act)
    assert res.legal
    assert env.state.enemy_board[0][3] is None  # newly uncovered ember was hit & killed!
    assert env.state.player_hp == 2 and not env.state.terminal

    assert lib.qp_step_action(st, bundle.ctx, act)
    assert int(st.enemy[0][3].id) == 0
    assert int(st.player_hp) == 2 and int(st.terminal) == 0


def test_cpp_prunes_checkmate_when_pawns_have_zero_legal_manual_targets():
    """PLAY_CHECKMATE must be pruned when non-King units have zero legal manual targets (Guillotine trap)."""
    from checkmate_sim.models import Program

    env, bundle = _make_simple_enemy_env(
        [
            {"enemy_id": "e037_Guillotine_ex", "row": 1, "col": 2, "countdown_override": 2},
            {"enemy_id": "e030_Pathogen_mw", "row": 0, "col": 2, "countdown_override": 2},
            {"enemy_id": "e030_Pathogen_mw", "row": 1, "col": 4, "countdown_override": 2},
            {"enemy_id": "e030_Pathogen_mw", "row": 0, "col": 4, "countdown_override": 2},
        ],
        player_hp=5,
    )
    env.state.ability_charge = 5
    env.state.hand = []
    env.state.runtime["turn_draw_countdown"] = 5
    env.state.player_board[0][2] = Program(
        instance_id="gt-k", def_id="king", name="King", owner="PLAYER",
        row=0, col=2, atk=1, hp=1, max_hp=1, level=3, tags=frozenset({"CHESS", "KING"}),
        active=True, manual_used=False,
    )
    env.state.player_board[0][0] = Program(
        instance_id="gt-p0", def_id="pawn", name="Pawn", owner="PLAYER",
        row=0, col=0, atk=1, hp=2, max_hp=2, level=1, tags=frozenset({"CHESS", "PAWN"}),
        active=True, manual_used=False,
    )
    env.state.player_board[1][3] = Program(
        instance_id="gt-p1", def_id="pawn", name="Pawn", owner="PLAYER",
        row=1, col=3, atk=1, hp=2, max_hp=2, level=1, tags=frozenset({"CHESS", "PAWN"}),
        active=True, manual_used=False,
    )
    cfg = make_search_config(max_depth=4, node_cap=20000, layer_beam=32, num_threads=2)
    act, info = search_best_action_cpp(env, bundle, cfg, step_seed=31)
    assert act["type"] != "PLAY_CHECKMATE"
    assert "PLAY_CHECKMATE" not in {r["action"]["type"] for r in info["root_actions"]}


def test_cpp_python_rook_piercing_red_ghst_hits_back_row_normally():
    """Rook chessRook_passive hits the originally covered back-row enemy once with front post-shield dmg."""
    from checkmate_sim.cpp_engine import _FFI
    from checkmate_sim.models import Program

    lib = load_cpp_lib()

    # Case 1: normal attack vs Red.ghst(1,1,hp=5) covering Pathogen(0,1,hp=6), Rook(1,1,atk=2).
    # Red.ghst caps physical dmg to 1 and teleports away; Pathogen takes 1 (single hit).
    env, bundle = _make_simple_enemy_env(
        [
            {"enemy_id": "e021_Red_ghst", "row": 1, "col": 1, "countdown_override": 5},
            {"enemy_id": "e030_Pathogen_mw", "row": 0, "col": 1, "countdown_override": 5},
        ],
        player_hp=10,
    )
    env.state.enemy_board[1][1].hp = 5
    env.state.enemy_board[1][1].max_hp = 5
    env.state.enemy_board[0][1].hp = 6
    env.state.enemy_board[0][1].max_hp = 6
    env.state.player_board[1][1] = Program(
        instance_id="rp-r", def_id="rook", name="Rook", owner="PLAYER",
        row=1, col=1, atk=2, hp=4, max_hp=4, level=2, tags=frozenset({"CHESS", "ROOK"}),
        active=True, manual_used=False,
    )
    st = sync_state_from_python(env, bundle, seed=1)
    c_act = _FFI.new("Action *")
    c_act.type = 2  # NORMAL_ATTACK
    c_act.a = 1 * 5 + 1
    c_act.b = 1 * 5 + 1
    py_act = cpp_action_to_python(env, c_act)
    _, res = env.step(py_act)
    assert res.legal
    assert env.state.enemy_board[1][1] is None
    assert env.state.enemy_board[0][1] is not None
    assert env.state.enemy_board[0][1].hp == 5  # 6 - 1
    red_py = [
        u for row in env.state.enemy_board for u in row
        if u is not None and u.def_id == "e021_Red_ghst"
    ]
    assert len(red_py) == 1 and red_py[0].hp == 4

    assert lib.qp_step_action(st, bundle.ctx, c_act) == 1
    assert int(st.enemy[1][1].id) == 0
    assert int(st.enemy[0][1].id) != 0
    assert int(st.enemy[0][1].hp) == 5  # 6 - 1
    red_cpp_hp = [
        int(st.enemy[r][c].hp)
        for r in range(2) for c in range(5)
        if int(st.enemy[r][c].id) == bundle.enemy_id_to_tid["e021_Red_ghst"]
    ]
    assert red_cpp_hp == [4]

    # Case 2: normal attack vs normal Pathogen(1,1,hp=5) covering Pathogen(0,1,hp=6), Rook(1,1,atk=2).
    # Front takes 2; back takes 2 (single hit, NOT 4).
    env_n, bundle_n = _make_simple_enemy_env(
        [
            {"enemy_id": "e030_Pathogen_mw", "row": 1, "col": 1, "countdown_override": 5},
            {"enemy_id": "e030_Pathogen_mw", "row": 0, "col": 1, "countdown_override": 5},
        ],
        player_hp=10,
    )
    env_n.state.enemy_board[1][1].hp = 5
    env_n.state.enemy_board[1][1].max_hp = 5
    env_n.state.enemy_board[0][1].hp = 6
    env_n.state.enemy_board[0][1].max_hp = 6
    env_n.state.player_board[1][1] = Program(
        instance_id="rp-rn", def_id="rook", name="Rook", owner="PLAYER",
        row=1, col=1, atk=2, hp=4, max_hp=4, level=2, tags=frozenset({"CHESS", "ROOK"}),
        active=True, manual_used=False,
    )
    st_n = sync_state_from_python(env_n, bundle_n, seed=1)
    _, res_n = env_n.step(cpp_action_to_python(env_n, c_act))
    assert res_n.legal
    assert env_n.state.enemy_board[1][1].hp == 3  # 5 - 2
    assert env_n.state.enemy_board[0][1].hp == 4  # 6 - 2 (single passive hit)
    assert lib.qp_step_action(st_n, bundle_n.ctx, c_act) == 1
    assert int(st_n.enemy[1][1].hp) == 3
    assert int(st_n.enemy[0][1].hp) == 4

    # Case 3: empty back row (0,1); Red.ghst forced to teleport into (0,1) must NOT self-pierce.
    spawns = [{"enemy_id": "e021_Red_ghst", "row": 1, "col": 1, "countdown_override": 5}]
    for r in range(2):
        for c in range(5):
            if (r, c) not in ((1, 1), (0, 1)):
                spawns.append({"enemy_id": "e030_Pathogen_mw", "row": r, "col": c, "countdown_override": 5})
    env2, bundle2 = _make_simple_enemy_env(spawns, player_hp=10)
    env2.state.enemy_board[1][1].hp = 5
    env2.state.enemy_board[1][1].max_hp = 5
    env2.state.player_board[1][1] = Program(
        instance_id="rp-r2", def_id="rook", name="Rook", owner="PLAYER",
        row=1, col=1, atk=2, hp=4, max_hp=4, level=2, tags=frozenset({"CHESS", "ROOK"}),
        active=True, manual_used=False,
    )
    st2 = sync_state_from_python(env2, bundle2, seed=2)
    _, res2 = env2.step(cpp_action_to_python(env2, c_act))
    assert res2.legal
    assert env2.state.enemy_board[1][1] is None
    assert env2.state.enemy_board[0][1] is not None
    assert env2.state.enemy_board[0][1].def_id == "e021_Red_ghst"
    assert env2.state.enemy_board[0][1].hp == 4  # took only 1, no self-piercing

    assert lib.qp_step_action(st2, bundle2.ctx, c_act) == 1
    assert int(st2.enemy[1][1].id) == 0
    assert int(st2.enemy[0][1].id) == bundle2.enemy_id_to_tid["e021_Red_ghst"]
    assert int(st2.enemy[0][1].hp) == 4  # took only 1, no self-piercing

    # Case 4a: Checkmate (x2) vs Red.ghst(1,1,hp=5) covering Pathogen(0,1,hp=6), Rook(1,1,atk=2).
    # Red.ghst takes 1 (cap); passive hits Pathogen with 1 * 2 = 2 -> hp=4.
    env_c1, bundle_c1 = _make_simple_enemy_env(
        [
            {"enemy_id": "e021_Red_ghst", "row": 1, "col": 1, "countdown_override": 5},
            {"enemy_id": "e030_Pathogen_mw", "row": 0, "col": 1, "countdown_override": 5},
        ],
        player_hp=10,
    )
    env_c1.state.enemy_board[1][1].hp = 5
    env_c1.state.enemy_board[1][1].max_hp = 5
    env_c1.state.enemy_board[0][1].hp = 6
    env_c1.state.enemy_board[0][1].max_hp = 6
    env_c1.state.ability_charge = 5
    env_c1.state.hand = []
    env_c1.state.player_board[1][1] = Program(
        instance_id="rp-rc1", def_id="rook", name="Rook", owner="PLAYER",
        row=1, col=1, atk=2, hp=4, max_hp=4, level=2, tags=frozenset({"CHESS", "ROOK"}),
        active=True, manual_used=False,
    )
    st_c1 = sync_state_from_python(env_c1, bundle_c1, seed=3)
    cm_act = _FFI.new("Action *")
    cm_act.type = 8  # ACT_PLAY_CHECKMATE
    cm_act.a = 0
    cm_act.b = 0
    cm_act.c = 0
    _, res_c1 = env_c1.step(cpp_action_to_python(env_c1, cm_act))
    assert res_c1.legal
    red_c1_py = [
        u for row in env_c1.state.enemy_board for u in row
        if u is not None and u.def_id == "e021_Red_ghst"
    ]
    assert len(red_c1_py) == 1 and red_c1_py[0].hp == 4
    assert env_c1.state.enemy_board[0][1].hp == 4  # 6 - (1 * 2)
    assert lib.qp_step_action(st_c1, bundle_c1.ctx, cm_act) == 1
    red_c1_cpp = [
        int(st_c1.enemy[r][c].hp)
        for r in range(2) for c in range(5)
        if int(st_c1.enemy[r][c].id) == bundle_c1.enemy_id_to_tid["e021_Red_ghst"]
    ]
    assert red_c1_cpp == [4]
    assert int(st_c1.enemy[0][1].hp) == 4  # 6 - (1 * 2)

    # Case 4b: Checkmate (x2) vs 1-HP Pathogen(1,1) covering Pathogen(0,1,hp=10), Rook(1,1,atk=2).
    # Front dies (post_shield = 4); passive hits back with 4 * 2 = 8 -> hp=2.
    env_c2, bundle_c2 = _make_simple_enemy_env(
        [
            {"enemy_id": "e030_Pathogen_mw", "row": 1, "col": 1, "countdown_override": 5},
            {"enemy_id": "e030_Pathogen_mw", "row": 0, "col": 1, "countdown_override": 5},
        ],
        player_hp=10,
    )
    env_c2.state.enemy_board[1][1].hp = 1
    env_c2.state.enemy_board[1][1].max_hp = 1
    env_c2.state.enemy_board[0][1].hp = 10
    env_c2.state.enemy_board[0][1].max_hp = 10
    env_c2.state.ability_charge = 5
    env_c2.state.hand = []
    env_c2.state.player_board[1][1] = Program(
        instance_id="rp-rc2", def_id="rook", name="Rook", owner="PLAYER",
        row=1, col=1, atk=2, hp=4, max_hp=4, level=2, tags=frozenset({"CHESS", "ROOK"}),
        active=True, manual_used=False,
    )
    st_c2 = sync_state_from_python(env_c2, bundle_c2, seed=4)
    _, res_c2 = env_c2.step(cpp_action_to_python(env_c2, cm_act))
    assert res_c2.legal
    assert env_c2.state.enemy_board[1][1] is None
    assert env_c2.state.enemy_board[0][1].hp == 2  # 10 - (4 * 2)
    assert lib.qp_step_action(st_c2, bundle_c2.ctx, cm_act) == 1
    assert int(st_c2.enemy[1][1].id) == 0
    assert int(st_c2.enemy[0][1].hp) == 2  # 10 - (4 * 2)


def test_cpp_python_soldier_b_physical_cap_only():
    """e080_Soldier_ (shared.damageshield_attack_1) caps physical dmg to 1 but takes full magic dmg."""
    from checkmate_sim.cpp_engine import _FFI
    from checkmate_sim.models import CardInstance, Program

    lib = load_cpp_lib()
    env, bundle = _make_simple_enemy_env(
        [{"enemy_id": "e080_Soldier_", "row": 1, "col": 1, "countdown_override": 5}],
        player_hp=10,
    )
    env.state.enemy_board[1][1].hp = 5
    env.state.enemy_board[1][1].max_hp = 5
    env.state.player_board[1][1] = Program(
        instance_id="sb-r", def_id="rook", name="Rook", owner="PLAYER",
        row=1, col=1, atk=3, hp=4, max_hp=4, level=2, tags=frozenset({"CHESS", "ROOK"}),
        active=True, manual_used=False,
    )
    env.state.player_board[0][0] = Program(
        instance_id="sb-p", def_id="pawn", name="Pawn", owner="PLAYER",
        row=0, col=0, atk=1, hp=2, max_hp=2, level=1, tags=frozenset({"CHESS", "PAWN"}),
        active=True, manual_used=False,
    )
    env.state.hand = [CardInstance(instance_id="sb-q", def_id="queen", zone="HAND")]
    st = sync_state_from_python(env, bundle, seed=1)

    # Physical attack from Rook(atk=3) -> capped to 1 (5 -> 4)
    atk_act = _FFI.new("Action *")
    atk_act.type = 2  # NORMAL_ATTACK
    atk_act.a = 1 * 5 + 1
    atk_act.b = 1 * 5 + 1
    _, res1 = env.step(cpp_action_to_python(env, atk_act))
    assert res1.legal and env.state.enemy_board[1][1].hp == 4
    assert lib.qp_step_action(st, bundle.ctx, atk_act) == 1
    assert int(st.enemy[1][1].hp) == 4

    # Play Queen at (0,2): 3 player units on board -> deals 3 magic dmg (4 -> 1)
    play_act = _FFI.new("Action *")
    play_act.type = 1  # PLAY_CARD
    play_act.a = 0
    play_act.b = 0
    play_act.c = 2
    _, res2 = env.step(cpp_action_to_python(env, play_act))
    assert res2.legal and env.state.enemy_board[1][1].hp == 1
    assert lib.qp_step_action(st, bundle.ctx, play_act) == 1
    assert int(st.enemy[1][1].hp) == 1
