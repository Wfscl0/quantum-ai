"""Python cffi bridge for the native C++17 Checkmate simulator & POR/Pareto/CVaR search engine.

Auto-compiles ``Battle_Simulation/cpp_core/c_api.cpp`` into
``Battle_Simulation/cpp_core/build/checkmate_cpp.{dll,so,dylib}`` (ignored by git)
using g++ -O3 -fopenmp, verifies exact struct ABI sizes, and provides:
  - Zero-leakage C++ deep search (POR + Symmetry + Unreachability + Same-Layer Pareto + Star1 + OpenMP CVaR)
  - Direct Python CheckmateBattleEnv <-> C++ BattleState synchronization
  - Full-episode native C++ runner for ultra-fast d=4..12 benchmarking
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cffi import FFI

from .boss_catalog import ALL_BOSS_IDS
from .enemies import get_default_countdown
from .env import CheckmateBattleEnv
from .models import BattleConfig, BattleState as PyBattleState

CPP_CORE_DIR = Path(__file__).resolve().parents[1] / "cpp_core"
CPP_BUILD_DIR = CPP_CORE_DIR / "build"
if sys.platform == "win32":
    CPP_LIB_SUFFIX = ".dll"
elif sys.platform == "darwin":
    CPP_LIB_SUFFIX = ".dylib"
else:
    CPP_LIB_SUFFIX = ".so"
CPP_DLL_PATH = Path(
    os.environ.get("QP_CPP_DLL", str(CPP_BUILD_DIR / f"checkmate_cpp{CPP_LIB_SUFFIX}"))
)

# Must stay in lockstep with cpp_core/sim_types.hpp
CARD_NAME_TO_ID: dict[str, int] = {
    "pawn": 1,
    "rook": 2,
    "knight": 3,
    "bishop": 4,
    "queen": 5,
    "king": 6,
    "checkmate": 7,
}
CARD_ID_TO_NAME: dict[int, str] = {v: k for k, v in CARD_NAME_TO_ID.items()}

ENEMY_ID_TO_KIND: dict[str, int] = {
    "CorruptedBit": 1,
    "e004_Sentry2_sc": 2,
    "e012_Black_tlsm": 3,
    "e013_Red_wrm": 4,
    "e014_Blue_wrm": 5,
    "e015_Blue_virus": 6,
    "e016_Red_virus": 7,
    "e017_Mine_sc": 8,
    "e018_RailGun_sc": 9,
    "e019_Artillery_sc": 10,
    "e020_Interceptor_sc": 11,
    "e021_Red_ghst": 12,
    "e022_Blue_ghst": 13,
    "e023_Chandelier_mw": 14,
    "e024_MirrorShard_mw": 15,
    "e025_Guardian_sc": 16,
    "e026_Disruptor_sc": 17,
    "e027_Disruptor_sc__plus": 17,
    "e028_Black_virus": 18,
    "e029_White_tlsm": 19,
    "e030_Pathogen_mw": 20,
    "e031_Zombie_mw": 21,
    "e032_Miasma_ex": 22,
    "e033_Daggers_ex": 23,
    "e034_Venom_mw": 24,
    "e035_Trance_ex": 25,
    "e036_Predator_sc": 26,
    "e037_Guillotine_ex": 27,
    "e038_Observer_sc": 28,
    "e039_CryptCache": 29,
    "e040_BitCache": 29,
    "e040_BitCache_section0": 29,
    "e041_SourceCache": 29,
    "Navigation": 31,
    "e099_Purple_virus": 30,
    # Bosses & summons
    "e076_Persephone_dark": 40,
    "e077_Thorn": 41,
    "e078_Lorado_dark": 42,
    "e079_Soldier_": 43,
    "e080_Soldier_": 44,
    "e081_Soldier_": 45,
    "e082_Griffin_dark": 46,
    "e085_Amaterasu_dark": 47,
    "e086_SpiritEmber": 48,
    "e087_Tsukuyomi_dark": 49,
    "e088_Moonlight": 50,
    "e089_Decima_dark": 51,
    "e090_Ignis_dark": 52,
    "e091_Gravitas_dark": 53,
    "e092_Creo_dark": 54,
    "e074_Demeter_dark": 55,
    "e075_BlackThorns": 56,
    "e067_Plasma_dark": 57,
    "e069_MasterKobo_dark": 58,
    "e070_Katana_dark": 59,
    "e071_Bow_dark": 60,
    "e072_Kunai_dark": 61,
    "e073_Lantern_dark": 62,
    "e065_Remi_dark": 63,
    "e066_Note": 64,
    "e098_Zarakuri_z_": 65,
    "e055_Zira_z_collision_first": 66,
    "e059_Afterimage": 67,
    "e083_Treasure_dark": 68,
    "e084_Curse": 69,
    "e050_Zirus_z": 70,
    "e042_Zyrite_z": 71,
    "e094_Zyrite_z_": 71,
    "e043_ZyriteFragment_z": 72,
    "e095_ZyriteFragment_z_": 72,
    "e044_Zlime_z": 73,
    "e096_Zlime_z_": 73,
    "e045_Zlob_z": 74,
    "e097_Zlob_z_": 74,
    "e047_Zeaper_z": 75,
    "e100_Zeaper_z_": 75,
    "e048_Zcythe_z": 76,
    "e101_Zcythe_z_": 76,
    "e102_Zagger_z_": 77,
    "e103_Soul": 78,
}

UF_ACTIVE = 1 << 0
UF_MANUAL_USED = 1 << 1
UF_EFFECTS_REMOVED = 1 << 2
UF_VOLATILE = 1 << 3
UF_ABILITY = 1 << 4
UF_IS_BOSS = 1 << 5
UF_BOSS_SUMMON = 1 << 6
UF_HAS_MANUAL = 1 << 7
UF_HOSTILE_ON_PLAYER = 1 << 8
UF_PLAYER_ENEMY_CARD = 1 << 9
UF_CAN_INC_ATK = 1 << 10

EVAL_FEATURE_NAMES: tuple[str, ...] = (
    "player_hp",
    "low_hp_deficit",
    "late_player_hp",
    "wave_idx",
    "ability_charge",
    "alert_val",
    "alert_warning",
    "alert_penalties_taken",
    "alert_lowhp_excess",
    "alert_empty_warn",
    "hand_n",
    "total_cards_drawn",
    "empty_hand",
    "draw_ready",
    "rook_all_cnt",
    "rook_all_atk",
    "rook_all_hp",
    "rook_silenced_cnt",
    "bishop_on_board",
    "queen_on_board",
    "knight_on_board",
    "pawn_on_board",
    "dual_rook",
    "dual_rook_samerow",
    "enemy_cnt",
    "enemy_hp",
    "enemy_cd_sum",
    "cd1_cnt",
    "cd1_atk_raw",
    "boss_hp",
    "decima_hp",
    "observer_cnt",
    "preboss_charge",
    "preboss_charge5",
    "preboss_rook_atk",
    "preboss_col2_atk",
    "preboss_col2_cnt",
    "preboss_col13_atk",
    "dead_rooks_early",
    "dead_rooks_late",
    "king_front_danger",
    "king_imminent_aoe",
    "king_uncovered_danger",
    "king_covered_trance",
    "king_decima_decompile",
    "king_in_trash",
    "king_in_void",
    "queen_in_hand_safe",
    "king_in_hand_reload",
    "fragile_rook_atk",
    "king_crowded_board",
    "guillotine_cnt",
    "rook_front_atk",
    "no_king_board_value",
)

EVAL_SEARCH_PARAM_NAMES: tuple[str, ...] = (
    "dead_leaf_penalty",
    "cvar_alpha",
    "cvar_weight",
    "cvar_std_weight",
    "enemy_chance_blend",
    "crisis_cvar_blend",
    "value_bias",
)

_CDEF = """
typedef struct {
    uint8_t type;
    uint8_t a;
    uint8_t b;
    uint8_t c;
} Action;

typedef struct {
    uint16_t template_id;
    uint16_t kind;
    int16_t base_atk;
    int16_t base_hp;
    int16_t default_cd;
    int16_t cd_after;
    int8_t attack_hits;
    int8_t level;
    uint16_t flags;
    int8_t module_count;
} EnemyTemplate;

typedef struct {
    uint16_t template_id;
    int8_t row;
    int8_t col;
    int16_t cd_override;
} SpawnSpec;

typedef struct {
    uint8_t spawn_count;
    SpawnSpec spawns[10];
} WaveSpec;

typedef struct {
    EnemyTemplate templates[128];
    uint16_t template_count;
    uint16_t kind_to_template[128];
    WaveSpec waves[32];
    int16_t wave_count;
    int16_t starting_hand_size;
    int16_t hand_limit;
    int16_t turn_draw_cd_start;
    int16_t checkmate_cost;
    int16_t checkmate_dmg_mult;
    int16_t alert_max;
    int16_t alert_penalty_min_dmg;
    int16_t alert_cd_red_per_level;
    float alert_penalty_ratio;
    uint8_t alert_enabled;
    uint8_t pawn_quick_consumes_turn;
    uint8_t checkmate_changes_active;
    uint8_t king_shuffle_after_draw;
    uint8_t strict_no_future_map;
    uint8_t use_next_wave_positions;
    uint8_t future_pool_n[3];
    uint16_t future_pool_kinds[3][16];
} ScenarioContext;

typedef struct {
    uint16_t id;
    uint16_t kind;
    int16_t hp;
    int16_t max_hp;
    int16_t atk;
    int16_t base_atk;
    int16_t level;
    int16_t cd;
    int16_t cd_after;
    int16_t counter;
    uint16_t flags;
    int8_t attack_hits;
    int8_t suspend_turns;
    int8_t boss_act_idx;
    int8_t manual_mode;
    int8_t daggers_bonus;
    int8_t module_count;
    int16_t unique_turn;
} Unit;

typedef struct {
    uint16_t id;
    int8_t hand_hp;
    uint8_t flags;
} CardSlot;

typedef struct {
    uint16_t template_id;
    int16_t destroyed_turn;
} EnemyTrashItem;

typedef struct {
    uint8_t type;
    uint8_t src_cell;
    uint8_t tgt_cell;
    int16_t amount;
} Reaction;

typedef struct {
    Unit player[2][5];
    Unit enemy[2][5];
    CardSlot hand[16];
    CardSlot deck[32];
    CardSlot trash[32];
    CardSlot void_zone[32];
    uint8_t hand_n;
    uint8_t deck_n;
    uint8_t trash_n;
    uint8_t void_n;
    EnemyTrashItem enemy_trash[128];
    uint8_t enemy_trash_n;
    Reaction reactions[16];
    uint8_t reactions_n;
    int16_t player_hp;
    int16_t player_max_hp;
    int16_t alert_val;
    int16_t alert_level;
    int16_t ability_charge;
    int16_t ability_charge_max;
    int16_t wave_idx;
    int16_t turn_idx;
    int16_t action_idx;
    int16_t draw_cd;
    int16_t dmg_mult;
    int16_t total_cards_drawn;
    int16_t alert_penalties_taken;
    uint8_t alert_warning;
    uint8_t alert_dec_this_turn;
    uint8_t inside_checkmate;
    uint8_t terminal;
    uint8_t result;
    uint64_t rng_state;
} BattleState;

typedef struct {
    double feat[54];
    double dead_leaf_penalty;
    double cvar_alpha;
    double cvar_weight;
    double cvar_std_weight;
    double enemy_chance_blend;
    double crisis_cvar_blend;
    double value_bias;
} EvalWeights;

typedef struct {
    int max_depth;
    int node_cap;
    int layer_beam;
    int num_crisis_worlds;
    int crisis_post_depth;
    int num_threads;
    uint8_t use_symmetry;
    uint8_t use_por;
    uint8_t use_unreach;
    uint8_t use_pareto;
    uint8_t pareto_exact_enemy;
    uint8_t enable_crisis_cvar;
    uint8_t enable_star1;
    uint8_t stop_at_wave_clear;
    uint8_t enable_enemy_chance_tree;
    uint8_t use_custom_weights;
    EvalWeights weights;
    uint8_t use_bitstate_hash;
    uint8_t use_sleep_sets;
    uint8_t use_general_symmetry;
    uint8_t use_nogoods;
    uint8_t use_backjump;
    int bitstate_bits_log;
    uint8_t use_tree_search;
    int tree_branch_width;
    int tree_depth_limit;
    int future_chance_depth;
    uint8_t always_cvar;
    uint8_t safe_draw_dominance;
    int safe_draw_min_cd;
    int safe_draw_max_enemy_atk;
    double safe_draw_time_scale;
    uint8_t safe_draw_prune_attack;
    int safe_draw_alert_margin;
    int s1horizon_wave_limit;
    uint8_t crisis_draw_verify;
    uint8_t draw_enemy_chance;
    uint8_t draw_time_penalty;
} SearchConfig;

typedef struct {
    Action best_action;
    double best_score;
    int nodes_expanded;
    int pareto_pruned;
    int reached_depth;
    int frontier_size;
    int used_crisis_cvar;
    int root_count;
    Action root_actions[192];
    double root_scores[192];
} SearchOutcome;

typedef struct {
    int result;
    int wave_1idx;
    int hp;
    int peak_rook_atk;
    int steps;
    int crisis_steps;
    int total_nodes;
    int pareto_pruned;
    double elapsed_ms;
} EpisodeResult;

typedef struct {
    int depth;
    int expanded;
    int survivors;
    int pareto_pruned;
} AblationLayer;

int qp_sizeof_state(void);
int qp_sizeof_context(void);
int qp_sizeof_weights(void);
int qp_sizeof_search_config(void);
int qp_num_eval_features(void);
void qp_default_weights(EvalWeights* out_w);
int qp_extract_features(const BattleState* st, double* out_feats);
double qp_public_value_w(const BattleState* st, const EvalWeights* w);
void qp_reset_battle(BattleState* st, const ScenarioContext* ctx, uint64_t seed, int16_t start_hp);
int qp_step_action(BattleState* st, const ScenarioContext* ctx, const Action* act);
int qp_gen_legal(const BattleState* st, const ScenarioContext* ctx, Action* out_acts);
double qp_public_value(const BattleState* st);
void qp_search_best(const BattleState* st, const ScenarioContext* ctx, const SearchConfig* cfg, uint64_t step_seed, SearchOutcome* out);
int qp_expand_frontier(const BattleState* st, const ScenarioContext* ctx, const SearchConfig* cfg, uint64_t step_seed,
                       BattleState* out_states, int* out_root_idxs, Action* out_root_acts, int* out_root_act_count,
                       int max_out_states, SearchOutcome* out_meta);
double qp_run_bfs_ablation(const BattleState* root, const ScenarioContext* ctx, const SearchConfig* cfg,
                           AblationLayer* out_layers, int* out_layer_count);
void qp_run_episode(const ScenarioContext* ctx, const SearchConfig* cfg, uint64_t seed, int16_t start_hp,
                    int max_steps, EpisodeResult* out);
"""

_FFI = FFI()
_FFI.cdef(_CDEF)
_LOADED_LIB: Any = None


def _find_gpp() -> str | None:
    p = shutil.which("g++")
    if p:
        return p
    for cand in (
        Path(r"D:\Program Files\c\mingw64\bin\g++.exe"),
        Path(r"C:\mingw64\bin\g++.exe"),
        Path(r"C:\msys64\mingw64\bin\g++.exe"),
    ):
        if cand.exists():
            return str(cand)
    return None


def ensure_cpp_dll(force_rebuild: bool = False) -> Path:
    """Compile the native library if missing or older than C++ sources.

    The output path is platform-specific (.dll/.so/.dylib).  Compilation goes
    to a PID-scoped temporary file and is atomically renamed into place so
    concurrent evaluators never observe a partially-written library.
    """
    sources = [
        CPP_CORE_DIR / "sim_types.hpp",
        CPP_CORE_DIR / "sim_engine.hpp",
        CPP_CORE_DIR / "por_search.hpp",
        CPP_CORE_DIR / "tree_search.hpp",
        CPP_CORE_DIR / "c_api.cpp",
    ]
    newest_src = max(s.stat().st_mtime for s in sources if s.exists())
    if not force_rebuild and CPP_DLL_PATH.exists() and CPP_DLL_PATH.stat().st_mtime >= newest_src:
        return CPP_DLL_PATH

    gpp = _find_gpp()
    if gpp is None:
        raise RuntimeError(f"g++ not found; cannot build {CPP_DLL_PATH.name}")
    CPP_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [gpp, "-O3", "-march=native", "-fopenmp", "-shared", "-std=c++17", "-Wall", "-Wextra"]
    if sys.platform == "win32":
        # Keep the previous MinGW static runtime/OpenMP link flags.
        cmd += ["-static-libgcc", "-static-libstdc++", "-Wl,-Bstatic", "-lgomp", "-lpthread", "-Wl,-Bdynamic"]
    else:
        cmd += ["-fPIC"]
    tmp = CPP_DLL_PATH.with_name(
        f"{CPP_DLL_PATH.stem}.{os.getpid()}.tmp{CPP_DLL_PATH.suffix}"
    )
    cmd += [str(CPP_CORE_DIR / "c_api.cpp"), "-o", str(tmp)]
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp, CPP_DLL_PATH)
    finally:
        if tmp.exists():
            tmp.unlink()
    return CPP_DLL_PATH


def load_cpp_lib(force_rebuild: bool = False) -> Any:
    global _LOADED_LIB
    if _LOADED_LIB is not None and not force_rebuild:
        return _LOADED_LIB
    dll = ensure_cpp_dll(force_rebuild=force_rebuild)
    gpp = _find_gpp()
    if gpp is not None and hasattr(os, "add_dll_directory"):
        gpp_dir = Path(gpp).parent
        if gpp_dir.exists():
            os.add_dll_directory(str(gpp_dir))
    lib = _FFI.dlopen(str(dll))
    sz_st = int(lib.qp_sizeof_state())
    sz_ctx = int(lib.qp_sizeof_context())
    sz_w = int(lib.qp_sizeof_weights())
    sz_cfg = int(lib.qp_sizeof_search_config())
    n_feat = int(lib.qp_num_eval_features())
    if (
        sz_st != _FFI.sizeof("BattleState")
        or sz_ctx != _FFI.sizeof("ScenarioContext")
        or sz_w != _FFI.sizeof("EvalWeights")
        or sz_cfg != _FFI.sizeof("SearchConfig")
        or n_feat != len(EVAL_FEATURE_NAMES)
    ):
        raise RuntimeError(
            f"C++/cffi ABI mismatch: state={sz_st}/{_FFI.sizeof('BattleState')}, "
            f"ctx={sz_ctx}/{_FFI.sizeof('ScenarioContext')}, "
            f"weights={sz_w}/{_FFI.sizeof('EvalWeights')}, "
            f"cfg={sz_cfg}/{_FFI.sizeof('SearchConfig')}, "
            f"features={n_feat}/{len(EVAL_FEATURE_NAMES)}"
        )
    _LOADED_LIB = lib
    return lib


@dataclass
class CppScenarioBundle:
    ctx: Any  # cffi ScenarioContext*
    enemy_id_to_tid: dict[str, int]
    tid_to_enemy_id: dict[int, str]
    start_hp: int


def build_scenario_context(
    battle_def: dict[str, Any],
    battle_config: BattleConfig | dict[str, Any] | None = None,
    strict_no_future_map: bool = False,
    stage_pools: list[list[str]] | None = None,
    use_next_wave_positions: bool = False,
) -> CppScenarioBundle:
    """Translate a Python scenario dict + BattleConfig into a read-only C++ ScenarioContext.

    ``strict_no_future_map=True`` makes the C++ search use only a generic
    sector prior for future waves; it must not read the actual future wave or
    boss composition from the scenario context.
    """
    cfg = battle_config if isinstance(battle_config, BattleConfig) else BattleConfig(**(battle_config or {}))
    ctx = _FFI.new("ScenarioContext *")
    ctx.strict_no_future_map = 1 if strict_no_future_map else 0
    ctx.use_next_wave_positions = 1 if use_next_wave_positions else 0
    if stage_pools:
        for tier, pool in enumerate(stage_pools[:3]):
            n = 0
            for eid in pool:
                kind = ENEMY_ID_TO_KIND.get(str(eid), 0)
                if kind > 0 and n < 16:
                    ctx.future_pool_kinds[tier][n] = kind
                    n += 1
            ctx.future_pool_n[tier] = n
    ctx.starting_hand_size = int(cfg.starting_hand_size)
    ctx.hand_limit = int(cfg.hand_limit)
    ctx.turn_draw_cd_start = int(cfg.turn_draw_countdown_start)
    ctx.checkmate_cost = int(cfg.checkmate_charge_cost)
    ctx.checkmate_dmg_mult = int(cfg.checkmate_damage_multiplier)
    ctx.alert_max = int(getattr(cfg, "alert_max_value", getattr(cfg, "alert_max", 9)))
    ctx.alert_penalty_min_dmg = int(cfg.alert_penalty_min_damage)
    ctx.alert_cd_red_per_level = int(cfg.alert_enemy_initial_countdown_reduction_per_level)
    ctx.alert_penalty_ratio = float(cfg.alert_penalty_ratio)
    ctx.alert_enabled = 1 if cfg.alert_enabled else 0
    ctx.pawn_quick_consumes_turn = 1 if cfg.pawn_quick_play_consumes_turn else 0
    ctx.checkmate_changes_active = 1 if cfg.checkmate_forced_manual_changes_active else 0
    ctx.king_shuffle_after_draw = 1 if cfg.king_return_shuffle_after_draw else 0

    catalog = battle_def.get("enemy_catalog") or {}
    # Collect all enemy IDs needed by waves + summons in catalog
    needed_ids: list[str] = []
    seen: set[str] = set()
    for w in battle_def.get("waves") or []:
        for sp in w.get("spawns") or []:
            eid = str(sp["enemy_id"])
            if eid not in seen:
                seen.add(eid)
                needed_ids.append(eid)
    # Also register all known summon / boss / A4 IDs present in catalog
    for eid in ENEMY_ID_TO_KIND:
        if eid in catalog and eid not in seen:
            seen.add(eid)
            needed_ids.append(eid)
    for eid in sorted(catalog.keys()):
        if eid not in seen and len(needed_ids) < 126:
            seen.add(eid)
            needed_ids.append(eid)

    eid_to_tid: dict[str, int] = {}
    tid_to_eid: dict[int, str] = {}
    tid = 1
    for eid in needed_ids:
        if tid >= 128:
            break
        rec = catalog.get(eid) or {}
        meta = rec.get("metadata") or {}
        effs = set(meta.get("effect_types") or [])
        role = str(meta.get("role") or "").lower()
        kind = ENEMY_ID_TO_KIND.get(eid, 0)
        t = ctx.templates[tid]
        t.template_id = tid
        t.kind = kind
        t.base_atk = int(rec.get("atk", 1) or 0)
        t.base_hp = max(1, int(rec.get("hp", 1) or 1))
        dcd = get_default_countdown(eid, catalog)
        t.default_cd = -1 if dcd is None else int(dcd)
        cda = rec.get("countdown_after_action")
        t.cd_after = t.default_cd if cda is None else int(cda)
        t.attack_hits = max(1, int(rec.get("attack_hits", 1) or 1))
        t.level = int(rec.get("level", 1) or 1)
        flags = 0
        if eid in ALL_BOSS_IDS or role == "boss":
            flags |= UF_IS_BOSS
        if role in {"boss_minion", "boss_part"}:
            flags |= UF_BOSS_SUMMON
        if "manual" in effs:
            flags |= UF_HAS_MANUAL
        if "volatile" in effs:
            flags |= UF_VOLATILE
        if meta.get("can_increase_attack"):
            flags |= UF_CAN_INC_ATK
        t.flags = flags
        t.module_count = 2 if eid in {"e042_Zyrite_z", "e094_Zyrite_z_", "e096_Zlime_z_"} else (1 if (flags & UF_IS_BOSS and flags & UF_HAS_MANUAL) else 0)
        eid_to_tid[eid] = tid
        tid_to_eid[tid] = eid
        if kind > 0 and ctx.kind_to_template[kind] == 0:
            ctx.kind_to_template[kind] = tid
        tid += 1
    ctx.template_count = tid

    waves = battle_def.get("waves") or []
    ctx.wave_count = min(len(waves), 32)
    for wi in range(ctx.wave_count):
        spawns = waves[wi].get("spawns") or []
        ctx.waves[wi].spawn_count = min(len(spawns), 10)
        for si in range(ctx.waves[wi].spawn_count):
            sp = spawns[si]
            eid = str(sp["enemy_id"])
            ctx.waves[wi].spawns[si].template_id = eid_to_tid.get(eid, 1)
            ctx.waves[wi].spawns[si].row = int(sp["row"])
            ctx.waves[wi].spawns[si].col = int(sp["col"])
            cdo = sp.get("countdown_override")
            ctx.waves[wi].spawns[si].cd_override = -2 if cdo is None else int(cdo)

    return CppScenarioBundle(
        ctx=ctx,
        enemy_id_to_tid=eid_to_tid,
        tid_to_enemy_id=tid_to_eid,
        start_hp=int(battle_def.get("player_hp", 20)),
    )


def sync_state_from_python(env: CheckmateBattleEnv, bundle: CppScenarioBundle, seed: int = 1) -> Any:
    """Copy a live Python CheckmateBattleEnv state into a flat C++ BattleState (preserving public state)."""
    pst: PyBattleState | None = env.state
    if pst is None:
        raise RuntimeError("Python env.state is None")
    st = _FFI.new("BattleState *")
    st.player_hp = int(pst.player_hp)
    st.player_max_hp = int(pst.player_max_hp)
    st.alert_val = int(pst.alert.value)
    st.alert_level = int(pst.alert.level)
    st.alert_warning = 1 if pst.alert.warning else 0
    st.alert_dec_this_turn = 1 if pst.alert.decreased_this_turn else 0
    st.ability_charge = int(pst.ability_charge)
    st.ability_charge_max = int(pst.ability_charge_max)
    st.wave_idx = int(pst.wave_index)
    st.turn_idx = int(pst.turn_index)
    st.action_idx = int(pst.action_index)
    st.draw_cd = int(pst.runtime.get("turn_draw_countdown", pst.config.turn_draw_countdown_start))
    st.dmg_mult = int(pst.runtime.get("damage_to_enemy_multiplier", 1))
    st.total_cards_drawn = int(pst.runtime.get("total_cards_drawn", 0))
    st.alert_penalties_taken = sum(1 for h in pst.alert.history if isinstance(h, dict) and h.get("type") == "ALERT_PENALTY")
    st.inside_checkmate = 1 if pst.runtime.get("inside_checkmate") else 0
    st.terminal = 1 if pst.terminal else 0
    st.result = 1 if pst.result == "WIN" else (2 if pst.result == "LOSE" else 0)
    st.rng_state = int(seed) if seed else 1

    # Player board
    for r in range(2):
        for c in range(5):
            u = pst.player_board[r][c]
            if u is None:
                continue
            dst = st.player[r][c]
            cid = CARD_NAME_TO_ID.get(u.def_id.lower())
            if cid is not None:
                dst.id = cid
                dst.kind = 0
            else:
                tid = bundle.enemy_id_to_tid.get(u.def_id, 1)
                dst.id = 100 + tid
                dst.kind = ENEMY_ID_TO_KIND.get(u.def_id, 0)
            dst.hp = int(u.hp)
            dst.max_hp = int(u.max_hp)
            dst.atk = int(u.atk)
            dst.base_atk = int(u.runtime.get("base_atk", u.atk))
            dst.level = int(u.level)
            dst.cd = -1
            dst.counter = int(u.runtime.get("pawn_counter", u.runtime.get("counter", 0)) or 0)
            flags = 0
            if u.active:
                flags |= UF_ACTIVE
            if u.manual_used:
                flags |= UF_MANUAL_USED
            if u.runtime.get("effects_removed"):
                flags |= UF_EFFECTS_REMOVED
            if "VOLATILE" in u.tags:
                flags |= UF_VOLATILE
            if "ABILITY" in u.tags:
                flags |= UF_ABILITY
            if cid is not None and 1 <= cid <= 6:
                flags |= UF_HAS_MANUAL
            dst.flags = flags
            dst.unique_turn = -1

    # Enemy board
    for r in range(2):
        for c in range(5):
            e = pst.enemy_board[r][c]
            if e is None:
                continue
            dst = st.enemy[r][c]
            tid = bundle.enemy_id_to_tid.get(e.def_id, 1)
            t = bundle.ctx.templates[tid]
            dst.id = tid
            dst.kind = t.kind
            dst.hp = int(e.hp)
            dst.max_hp = int(e.max_hp)
            dst.atk = int(e.atk)
            dst.base_atk = int(e.runtime.get("base_atk", e.atk))
            dst.level = int(e.level)
            dst.cd = -1 if e.countdown is None else int(e.countdown)
            dst.cd_after = int(t.cd_after)
            dst.counter = int(e.runtime.get("counter", 0) or 0)
            flags = int(t.flags)
            if e.runtime.get("effects_removed"):
                flags |= UF_EFFECTS_REMOVED
            if e.runtime.get("summoned_by_effect"):
                flags |= UF_BOSS_SUMMON
            dst.flags = flags
            dst.attack_hits = int(t.attack_hits)
            dst.suspend_turns = int(e.runtime.get("suspend_turns", 0) or 0)
            dst.boss_act_idx = int(e.runtime.get("boss_action_index", 0) or 0)
            dst.manual_mode = int(e.runtime.get("manual_mode", 0) or 0)
            dst.daggers_bonus = int(e.runtime.get("daggers_bonus", 0) or 0)
            dst.module_count = int(t.module_count)
            used_unique = -1
            for used_turn in (e.runtime.get("unique_trigger_turns") or {}).values():
                if int(used_turn) == int(pst.turn_index):
                    used_unique = int(pst.turn_index)
                    break
            if (
                used_unique < 0
                and int(e.runtime.get("unique_zombie_turn", -1) or -1)
                == int(pst.turn_index)
            ):
                used_unique = int(pst.turn_index)
            dst.unique_turn = used_unique

    # Zones (hand, deck, trash, void)
    def _fill_zone(src_list: list[Any], dst_arr: Any, cap: int) -> int:
        n = min(len(src_list), cap)
        for i in range(n):
            card = src_list[i]
            cid = CARD_NAME_TO_ID.get(card.def_id.lower())
            dst_arr[i].id = cid if cid is not None else (100 + bundle.enemy_id_to_tid.get(card.def_id, 1))
            dst_arr[i].hand_hp = int(card.runtime.get("hand_hp", 0) or 0)
            dst_arr[i].flags = 1 if card.runtime.get("effects_removed") else 0
        return n

    st.hand_n = _fill_zone(pst.hand, st.hand, 16)
    st.deck_n = _fill_zone(pst.deck, st.deck, 32)
    st.trash_n = _fill_zone(pst.trash, st.trash, 32)
    st.void_n = _fill_zone(pst.void, st.void_zone, 32)

    ez = (pst.runtime.get("enemy_zones") or {}).get("trash") or []
    etn = min(len(ez), 128)
    for i in range(etn):
        item = ez[i]
        eid = str(item.get("def_id", ""))
        st.enemy_trash[i].template_id = bundle.enemy_id_to_tid.get(eid, 1)
        st.enemy_trash[i].destroyed_turn = int((item.get("runtime") or {}).get("destroyed_turn", -1))
    st.enemy_trash_n = etn
    return st


def cpp_action_to_python(env: CheckmateBattleEnv, act: Any) -> dict[str, Any]:
    """Convert a C++ Action struct back into a legal Python CheckmateBattleEnv action dict."""
    pst = env.state
    assert pst is not None
    t = int(act.type)
    if t == 1:  # PLAY_CARD
        return {"type": "PLAY_CARD", "params": {"hand_index": int(act.a), "row": int(act.b), "col": int(act.c)}}
    if t == 2:  # NORMAL_ATTACK
        sr, sc = divmod(int(act.a), 5)
        tr, tc = divmod(int(act.b), 5)
        src = pst.player_board[sr][sc]
        tgt = pst.enemy_board[tr][tc]
        if src is not None and tgt is not None:
            return {"type": "NORMAL_ATTACK", "params": {"source_id": src.instance_id, "target_id": tgt.instance_id}}
    if t == 3:  # MANUAL_EFFECT
        sr, sc = divmod(int(act.a), 5)
        src = pst.player_board[sr][sc]
        if src is not None:
            if int(act.b) == 255:
                return {"type": "MANUAL_EFFECT", "params": {"source_id": src.instance_id}}
            tr, tc = divmod(int(act.b), 5)
            tgt = pst.enemy_board[tr][tc]
            if tgt is not None:
                return {"type": "MANUAL_EFFECT", "params": {"source_id": src.instance_id, "target_id": tgt.instance_id}}
    if t == 4:  # MANUAL_EFFECT_FROM_TRASH
        ti = int(act.a)
        if 0 <= ti < len(pst.trash):
            return {"type": "MANUAL_EFFECT_FROM_TRASH", "params": {"card_instance_id": pst.trash[ti].instance_id}}
    if t == 5:  # MOVE_PROGRAM
        sr, sc = divmod(int(act.a), 5)
        src = pst.player_board[sr][sc]
        if src is not None:
            return {"type": "MOVE_PROGRAM", "params": {"source_id": src.instance_id, "row": int(act.b), "col": int(act.c)}}
    if t == 6:  # EXECUTE_ROW
        return {"type": "EXECUTE_ROW", "params": {"row": int(act.a)}}
    if t == 7:  # TURN_DRAW
        return {"type": "TURN_DRAW", "params": {}}
    if t == 8:  # PLAY_CHECKMATE
        # Match C++ sim_engine.hpp target priority (Boss first, lowest CD / highest HP; avoid Trance & Viruses!)
        e_by_id = {
            e.instance_id: e
            for row in pst.enemy_board
            for e in row
            if e is not None
        }
        best_la = None
        best_score = -10**9
        for la in env.get_legal_actions(include_moves=False):
            if la["type"] != "PLAY_CHECKMATE":
                continue
            if la["params"].get("row") != int(act.b) or la["params"].get("col") != int(act.c):
                continue
            mt = la["params"].get("manual_targets") or {}
            scv = 0
            for tid in mt.values():
                en = e_by_id.get(tid)
                if en is None:
                    continue
                is_boss = en.def_id in ALL_BOSS_IDS
                cd_term = (int(en.countdown) * 10) if en.countdown is not None else 0
                scv += (1000 if is_boss else 0) + int(en.hp) * 5 - cd_term
                if not en.runtime.get("effects_removed"):
                    if en.def_id == "e035_Trance_ex":
                        scv -= 600
                    elif en.def_id in {"e028_Black_virus", "e015_Blue_virus", "e099_Purple_virus"}:
                        scv -= 400
            if scv > best_score:
                best_score = scv
                best_la = la
        if best_la is not None:
            return best_la
    return {"type": "PASS", "params": {}}


def get_default_weights_dict() -> dict[str, float]:
    """Return a dict mapping every EvalWeights feature/search parameter name to its C++ default."""
    lib = load_cpp_lib()
    w = _FFI.new("EvalWeights *")
    lib.qp_default_weights(w)
    out: dict[str, float] = {name: float(w.feat[i]) for i, name in enumerate(EVAL_FEATURE_NAMES)}
    for pname in EVAL_SEARCH_PARAM_NAMES:
        out[pname] = float(getattr(w, pname))
    return out


def dict_to_eval_weights(weights: dict[str, float] | None = None) -> Any:
    """Build a cffi EvalWeights* starting from C++ defaults and applying any overrides in ``weights``."""
    lib = load_cpp_lib()
    w = _FFI.new("EvalWeights *")
    lib.qp_default_weights(w)
    if weights:
        name_to_idx = {name: i for i, name in enumerate(EVAL_FEATURE_NAMES)}
        for k, v in weights.items():
            if k in name_to_idx:
                w.feat[name_to_idx[k]] = float(v)
            elif k in EVAL_SEARCH_PARAM_NAMES:
                setattr(w, k, float(v))
            else:
                raise KeyError(f"Unknown EvalWeights parameter: {k!r}")
    return w


def extract_public_features_cpp(env: CheckmateBattleEnv, bundle: CppScenarioBundle, seed: int = 1) -> list[float]:
    """Extract the exact C++ public evaluation feature vector phi(st) from a Python env state."""
    lib = load_cpp_lib()
    st = sync_state_from_python(env, bundle, seed=seed)
    buf = _FFI.new(f"double[{len(EVAL_FEATURE_NAMES)}]")
    n = int(lib.qp_extract_features(st, buf))
    return [float(buf[i]) for i in range(n)]


def make_search_config(
    *,
    max_depth: int = 6,
    node_cap: int = 30000,
    layer_beam: int = 64,
    num_crisis_worlds: int = 8,
    crisis_post_depth: int = 2,
    num_threads: int = 8,
    use_symmetry: bool = True,
    use_por: bool = True,
    use_unreach: bool = True,
    use_pareto: bool = True,
    pareto_exact_enemy: bool = False,
    enable_crisis_cvar: bool = True,
    enable_star1: bool = True,
    stop_at_wave_clear: bool = True,
    enable_enemy_chance_tree: bool = True,
    use_bitstate_hash: bool = False,
    use_sleep_sets: bool = False,
    use_general_symmetry: bool = False,
    use_nogoods: bool = True,
    use_backjump: bool = True,
    bitstate_bits_log: int = 26,
    use_tree_search: bool = False,
    tree_branch_width: int = 4,
    tree_depth_limit: int = 256,
    future_chance_depth: int = 0,
    always_cvar: bool = False,
    safe_draw_dominance: bool = False,
    safe_draw_min_cd: int = 2,
    safe_draw_max_enemy_atk: int = 0,
    safe_draw_time_scale: float = 0.0,
    safe_draw_prune_attack: bool = True,
    safe_draw_alert_margin: int = 1,
    s1horizon_wave_limit: int = 0,
    crisis_draw_verify: bool = False,
    draw_enemy_chance: bool = False,
    draw_time_penalty: bool = False,
    weights: dict[str, float] | None = None,
) -> Any:
    cfg = _FFI.new("SearchConfig *")
    cfg.max_depth = int(max_depth)
    cfg.node_cap = int(node_cap)
    cfg.layer_beam = int(layer_beam)
    cfg.num_crisis_worlds = int(num_crisis_worlds)
    cfg.crisis_post_depth = int(crisis_post_depth)
    cfg.num_threads = int(num_threads)
    cfg.use_symmetry = 1 if use_symmetry else 0
    cfg.use_por = 1 if use_por else 0
    cfg.use_unreach = 1 if use_unreach else 0
    cfg.use_pareto = 1 if use_pareto else 0
    cfg.pareto_exact_enemy = 1 if pareto_exact_enemy else 0
    cfg.enable_crisis_cvar = 1 if enable_crisis_cvar else 0
    cfg.enable_star1 = 1 if enable_star1 else 0
    cfg.stop_at_wave_clear = 1 if stop_at_wave_clear else 0
    cfg.enable_enemy_chance_tree = 1 if enable_enemy_chance_tree else 0
    cfg.use_bitstate_hash = 1 if use_bitstate_hash else 0
    cfg.use_sleep_sets = 1 if use_sleep_sets else 0
    cfg.use_general_symmetry = 1 if use_general_symmetry else 0
    cfg.use_nogoods = 1 if use_nogoods else 0
    cfg.use_backjump = 1 if use_backjump else 0
    cfg.bitstate_bits_log = int(bitstate_bits_log)
    cfg.use_tree_search = 1 if use_tree_search else 0
    cfg.tree_branch_width = int(tree_branch_width)
    cfg.tree_depth_limit = int(tree_depth_limit)
    cfg.future_chance_depth = int(future_chance_depth)
    cfg.always_cvar = 1 if always_cvar else 0
    cfg.safe_draw_dominance = 1 if safe_draw_dominance else 0
    cfg.safe_draw_min_cd = int(safe_draw_min_cd)
    cfg.safe_draw_max_enemy_atk = int(safe_draw_max_enemy_atk)
    cfg.safe_draw_time_scale = float(safe_draw_time_scale)
    cfg.safe_draw_prune_attack = 1 if safe_draw_prune_attack else 0
    cfg.safe_draw_alert_margin = int(safe_draw_alert_margin)
    cfg.s1horizon_wave_limit = int(s1horizon_wave_limit)
    cfg.crisis_draw_verify = 1 if crisis_draw_verify else 0
    cfg.draw_enemy_chance = 1 if draw_enemy_chance else 0
    cfg.draw_time_penalty = 1 if draw_time_penalty else 0
    if weights is not None:
        w = dict_to_eval_weights(weights)
        cfg.use_custom_weights = 1
        cfg.weights = w[0]
    else:
        cfg.use_custom_weights = 0
    return cfg


def search_best_action_cpp(
    env: CheckmateBattleEnv,
    bundle: CppScenarioBundle,
    cfg: Any,
    *,
    step_seed: int = 1,
) -> tuple[dict[str, Any], dict[str, Any]]:
    lib = load_cpp_lib()
    st = sync_state_from_python(env, bundle, seed=step_seed)
    out = _FFI.new("SearchOutcome *")
    lib.qp_search_best(st, bundle.ctx, cfg, int(step_seed), out)
    py_act = cpp_action_to_python(env, out.best_action)
    roots = []
    for i in range(min(int(out.root_count), 192)):
        try:
            roots.append(
                {
                    "action": cpp_action_to_python(env, out.root_actions[i]),
                    "score": float(out.root_scores[i]),
                }
            )
        except Exception:
            continue
    return py_act, {
        "best_score": float(out.best_score),
        "nodes_expanded": int(out.nodes_expanded),
        "pareto_pruned": int(out.pareto_pruned),
        "reached_depth": int(out.reached_depth),
        "frontier_size": int(out.frontier_size),
        "used_crisis_cvar": bool(out.used_crisis_cvar),
        "root_actions": roots,
    }


def run_bfs_ablation_cpp(
    env: CheckmateBattleEnv,
    bundle: CppScenarioBundle,
    cfg: Any,
) -> dict[str, Any]:
    lib = load_cpp_lib()
    st = sync_state_from_python(env, bundle, seed=1)
    layers_buf = _FFI.new("AblationLayer[32]")
    lc = _FFI.new("int *")
    ms = float(lib.qp_run_bfs_ablation(st, bundle.ctx, cfg, layers_buf, lc))
    layers = []
    tot_exp = 0
    tot_pp = 0
    for i in range(int(lc[0])):
        row = {
            "depth": int(layers_buf[i].depth),
            "expanded": int(layers_buf[i].expanded),
            "survivors": int(layers_buf[i].survivors),
            "pareto_pruned": int(layers_buf[i].pareto_pruned),
        }
        tot_exp += row["expanded"]
        tot_pp += row["pareto_pruned"]
        layers.append(row)
    return {
        "elapsed_ms": round(ms, 3),
        "expanded_total": tot_exp,
        "pareto_pruned": tot_pp,
        "nodes_per_sec": round(tot_exp / max(1e-9, ms / 1000.0), 1),
        "layers": layers,
    }


def run_episode_cpp(
    bundle: CppScenarioBundle,
    cfg: Any,
    *,
    seed: int = 777001,
    max_steps: int = 500,
) -> dict[str, Any]:
    lib = load_cpp_lib()
    out = _FFI.new("EpisodeResult *")
    lib.qp_run_episode(bundle.ctx, cfg, int(seed), int(bundle.start_hp), int(max_steps), out)
    res_map = {0: "TRUNC", 1: "WIN", 2: "LOSE"}
    steps = max(1, int(out.steps))
    ms = float(out.elapsed_ms)
    return {
        "result": res_map.get(int(out.result), "UNKNOWN"),
        "wave": int(out.wave_1idx),
        "hp": int(out.hp),
        "peak_rook_atk": int(out.peak_rook_atk),
        "steps": int(out.steps),
        "crisis_steps": int(out.crisis_steps),
        "total_nodes": int(out.total_nodes),
        "pareto_pruned": int(out.pareto_pruned),
        "nodes_per_step": round(int(out.total_nodes) / steps, 1),
        "ms_per_step": round(ms / steps, 2),
        "nodes_per_sec": round(int(out.total_nodes) / max(1e-9, ms / 1000.0), 1),
        "wall_ms": round(ms, 1),
    }
