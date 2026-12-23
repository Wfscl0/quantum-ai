#pragma once

#include "sim_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace qp {

static constexpr double VAL_MIN = -50000.0;
static constexpr double VAL_MAX = 50000.0;
static constexpr double NONTERM_VAL_MIN = -25000.0;
static constexpr double NONTERM_VAL_MAX = 25000.0;

static inline bool is_virus_kind(uint16_t k) {
    return k == EK_BLACK_VIRUS || k == EK_BLUE_VIRUS || k == EK_PURPLE_VIRUS;
}

static inline bool is_king_killer_kind(uint16_t k) {
    return k == EK_PERSEPHONE || k == EK_PATHOGEN || k == EK_RED_GHST ||
           k == EK_AMATERASU || k == EK_MIASMA || k == EK_DEMETER;
}

static inline bool is_order_sensitive_kind(uint16_t k) {
    return k == EK_AMATERASU || k == EK_OBSERVER || k == EK_PERSEPHONE ||
           k == EK_DECIMA || k == EK_GRIFFIN || k == EK_ZARAKURI_PLUS ||
           k == EK_ZIRA_FIRST || k == EK_PATHOGEN || k == EK_DAGGERS || k == EK_GUILLOTINE;
}

static inline bool is_capped_boss_burst_wasted(const BattleState& st) {
    bool has_afterimage = false;
    bool has_griffin_zero = false;
    bool has_zarakuri_immune = false;
    for (int r = 0; r < BOARD_ROWS; ++r) {
        for (int c = 0; c < BOARD_COLS; ++c) {
            const Unit& e = st.enemy[r][c];
            if (e.id == 0 || !effects_enabled(e)) continue;
            if (e.kind == EK_AFTERIMAGE) has_afterimage = true;
            if (e.kind == EK_GRIFFIN && e.counter == 0) has_griffin_zero = true;
            if (e.kind == EK_ZARAKURI_PLUS) {
                int no_eff = 0;
                for (int pr = 0; pr < BOARD_ROWS; ++pr)
                    for (int pc = 0; pc < BOARD_COLS; ++pc)
                        if (st.player[pr][pc].id != 0 && !has_special_effects_player(st.player[pr][pc])) no_eff++;
                if (no_eff != 3) has_zarakuri_immune = true;
            }
        }
    }
    return has_afterimage || has_griffin_zero || has_zarakuri_immune;
}

static inline bool is_draw_action(const BattleState& st, const Action& act) {
    if (act.type == ACT_TURN_DRAW || act.type == ACT_MANUAL_FROM_TRASH) return true;
    if (act.type == ACT_PLAY_CARD && act.a < st.hand_n) {
        if (st.hand[act.a].id == CARD_KING && (st.trash_n > 0 || count_missing_chess_cards(st) > 0)) return true;
    } else if (act.type == ACT_MANUAL_EFFECT) {
        int sr = act.a / BOARD_COLS, sc = act.a % BOARD_COLS;
        if (st.player[sr][sc].id == CARD_KING) return true;
    } else if (act.type == ACT_PLAY_CHECKMATE) {
        for (int r = 0; r < BOARD_ROWS; ++r)
            for (int c = 0; c < BOARD_COLS; ++c)
                if (st.player[r][c].id == CARD_KING) return true;
    }
    return false;
}

static inline bool is_king_reload_action(const BattleState& st, const Action& act) {
    return act.type == ACT_PLAY_CARD && act.a < st.hand_n && st.hand[act.a].id == CARD_KING &&
           (st.trash_n > 0 || count_missing_chess_cards(st) > 0);
}

// ---------------------------------------------------------------------------
// 1. Zero-Leakage Public Canonical State Hash (deck order completely erased!)
// ---------------------------------------------------------------------------
static inline uint64_t fnv_mix(uint64_t h, uint64_t v) {
    return (h ^ v) * 1099511628211ULL;
}

static inline uint64_t hash_board_side(const BattleState& st, bool mirror) {
    uint64_t h = 1469598103934665603ULL;
    for (int r = 0; r < BOARD_ROWS; ++r) {
        for (int c = 0; c < BOARD_COLS; ++c) {
            int cc = mirror ? (BOARD_COLS - 1 - c) : c;
            const Unit& p = st.player[r][cc];
            const Unit& e = st.enemy[r][cc];
            uint64_t vp = (uint64_t(p.id) << 48) ^ (uint64_t(uint16_t(p.hp)) << 32) ^
                          (uint64_t(uint16_t(p.atk)) << 16) ^ (p.flags & 0xFFu) ^ (uint64_t(uint8_t(p.counter)) << 8);
            uint64_t ve = (uint64_t(e.id) << 48) ^ (uint64_t(uint16_t(e.hp)) << 32) ^
                          (uint64_t(uint16_t(e.atk)) << 16) ^ (uint64_t(uint8_t(e.cd)) << 8) ^ uint8_t(e.counter);
            uint64_t vu = (uint64_t(uint16_t(e.unique_turn)) * 0x9e3779b97f4a7c15ULL);
            h = fnv_mix(h, vp ^ (uint64_t(r * 5 + c) * 0x9e3779b97f4a7c15ULL));
            h = fnv_mix(h, ve ^ vu ^ (uint64_t(r * 5 + c + 16) * 0xbf58476d1ce4e5b9ULL));
        }
    }
    return h;
}

static inline bool mirror_equal_units(const Unit& a, const Unit& b) {
    return a.id == b.id && a.kind == b.kind && a.hp == b.hp && a.max_hp == b.max_hp &&
           a.atk == b.atk && a.base_atk == b.base_atk && a.level == b.level &&
           a.cd == b.cd && a.cd_after == b.cd_after && a.counter == b.counter &&
           a.flags == b.flags && a.attack_hits == b.attack_hits &&
           a.suspend_turns == b.suspend_turns && a.boss_act_idx == b.boss_act_idx &&
           a.manual_mode == b.manual_mode && a.daggers_bonus == b.daggers_bonus &&
           a.module_count == b.module_count && a.unique_turn == b.unique_turn;
}

static inline bool is_board_mirror_symmetric_strict(const BattleState& st) {
    for (int r = 0; r < BOARD_ROWS; ++r) {
        for (int c = 0; c < BOARD_COLS / 2; ++c) {
            int mc = BOARD_COLS - 1 - c;
            if (!mirror_equal_units(st.player[r][c], st.player[r][mc])) return false;
            if (!mirror_equal_units(st.enemy[r][c], st.enemy[r][mc])) return false;
        }
    }
    return true;
}

static inline bool is_board_mirror_symmetric(const BattleState& st) {
    for (int r = 0; r < BOARD_ROWS; ++r) {
        for (int c = 0; c < BOARD_COLS / 2; ++c) {
            int mc = BOARD_COLS - 1 - c;
            const Unit& p0 = st.player[r][c];
            const Unit& p1 = st.player[r][mc];
            if (p0.id != p1.id || p0.hp != p1.hp || p0.atk != p1.atk || p0.flags != p1.flags) return false;
            const Unit& e0 = st.enemy[r][c];
            const Unit& e1 = st.enemy[r][mc];
            if (e0.id != e1.id || e0.hp != e1.hp || e0.atk != e1.atk || e0.cd != e1.cd || e0.counter != e1.counter)
                return false;
        }
    }
    return true;
}

static inline uint64_t enemy_board_hash(const BattleState& st) {
    uint64_t h = 1469598103934665603ULL;
    for (int r = 0; r < BOARD_ROWS; ++r)
        for (int c = 0; c < BOARD_COLS; ++c) {
            const Unit& e = st.enemy[r][c];
            uint64_t ve = (uint64_t(e.id) << 48) ^ (uint64_t(uint16_t(e.hp)) << 32) ^
                          (uint64_t(uint16_t(e.atk)) << 16) ^ (uint64_t(uint8_t(e.cd)) << 8) ^ uint8_t(e.counter);
            ve ^= uint64_t(uint16_t(e.unique_turn)) * 0x9e3779b97f4a7c15ULL;
            h = fnv_mix(h, ve ^ uint64_t(r * 5 + c));
        }
    return h;
}

static inline uint64_t public_canonical_hash(const BattleState& st, bool use_mirror = true) {
    uint64_t hb0 = hash_board_side(st, false);
    uint64_t hb = use_mirror ? std::min(hb0, hash_board_side(st, true)) : hb0;
    uint64_t h = hb;
    h = fnv_mix(h, (uint64_t(uint16_t(st.wave_idx)) << 48) ^ (uint64_t(uint16_t(st.player_hp)) << 32) ^
                   (uint64_t(uint16_t(st.alert_val)) << 16) ^ uint16_t(st.ability_charge));
    h = fnv_mix(h, uint64_t(uint16_t(st.draw_cd)));

    // Multiset counts only (hand, deck, trash, void) -> ZERO hidden deck-order information!
    uint8_t hc[8] = {}, dc[8] = {}, tc[8] = {}, vc[8] = {};
    for (int i = 0; i < st.hand_n; ++i) hc[st.hand[i].id < 8 ? st.hand[i].id : 7]++;
    for (int i = 0; i < st.deck_n; ++i) dc[st.deck[i].id < 8 ? st.deck[i].id : 7]++;
    for (int i = 0; i < st.trash_n; ++i) tc[st.trash[i].id < 8 ? st.trash[i].id : 7]++;
    for (int i = 0; i < st.void_n; ++i) vc[st.void_zone[i].id < 8 ? st.void_zone[i].id : 7]++;
    uint64_t ph = 0, pd = 0, pt = 0, pv = 0;
    for (int i = 0; i < 8; ++i) {
        ph |= (uint64_t(hc[i]) << (i * 8));
        pd |= (uint64_t(dc[i]) << (i * 8));
        pt |= (uint64_t(tc[i]) << (i * 8));
        pv |= (uint64_t(vc[i]) << (i * 8));
    }
    h = fnv_mix(h, ph);
    h = fnv_mix(h, pd);
    h = fnv_mix(h, pt);
    h = fnv_mix(h, pv);
    return h;
}

// Fast fixed-size bit-state visited filter (optionally exact fallback).
// Three bit positions per state; false positives only, never false negatives.
static inline uint64_t bitstate_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct VisitedTable {
    bool bitstate = false;
    uint64_t bit_mask = 0;
    std::vector<uint64_t> bits;
    std::unordered_set<uint64_t> exact;

    void init(bool use_bitstate, int log2_bits, int reserve_n) {
        bitstate = use_bitstate;
        if (bitstate) {
            int lg = log2_bits < 16 ? 16 : (log2_bits > 30 ? 30 : log2_bits);
            uint64_t nbits = 1ULL << lg;
            bit_mask = nbits - 1;
            bits.assign(static_cast<size_t>(nbits >> 6), 0ULL);
        } else {
            exact.clear();
            exact.reserve(static_cast<size_t>(std::min(std::max(reserve_n, 256), 131072)));
        }
    }

    void clear() {
        if (bitstate) {
            std::fill(bits.begin(), bits.end(), 0ULL);
        } else {
            exact.clear();
        }
    }

    inline void bit_positions(uint64_t h, uint64_t& a, uint64_t& b, uint64_t& c) const {
        a = bitstate_mix64(h) & bit_mask;
        b = bitstate_mix64(h ^ 0x9e3779b97f4a7c15ULL) & bit_mask;
        c = bitstate_mix64(h ^ 0xd1b54a32d192ed03ULL) & bit_mask;
    }

    inline bool contains(uint64_t h) const {
        if (!bitstate) return exact.find(h) != exact.end();
        uint64_t a, b, c;
        bit_positions(h, a, b, c);
        return ((bits[a >> 6] >> (a & 63)) & 1ULL) &&
               ((bits[b >> 6] >> (b & 63)) & 1ULL) &&
               ((bits[c >> 6] >> (c & 63)) & 1ULL);
    }

    // Returns true iff this state was not previously inserted.
    inline bool insert(uint64_t h) {
        if (!bitstate) return exact.insert(h).second;
        uint64_t a, b, c;
        bit_positions(h, a, b, c);
        uint64_t& wa = bits[a >> 6];
        uint64_t& wb = bits[b >> 6];
        uint64_t& wc = bits[c >> 6];
        bool existed = ((wa >> (a & 63)) & 1ULL) &&
                       ((wb >> (b & 63)) & 1ULL) &&
                       ((wc >> (c & 63)) & 1ULL);
        wa |= 1ULL << (a & 63);
        wb |= 1ULL << (b & 63);
        wc |= 1ULL << (c & 63);
        return !existed;
    }
};

// ---------------------------------------------------------------------------
// 2. Parameterized Public Tactical Evaluation + Crisis Detection + Pareto Vector
// ---------------------------------------------------------------------------
static constexpr int NUM_EVAL_FEATURES = 54;

struct EvalWeights {
    double feat[NUM_EVAL_FEATURES];
    double dead_leaf_penalty;   // default -350.0
    double cvar_alpha;          // default 0.35
    double cvar_weight;         // default 0.50
    double cvar_std_weight;     // default 0.30
    double enemy_chance_blend;  // default 0.55
    double crisis_cvar_blend;   // default 0.55
    double value_bias;          // additive value-model bias; default 0.0
};

static inline const EvalWeights& default_eval_weights() {
    // Texel + Same-(map,seed,wave) Contrastive fitted champion weights + surgical low-HP / fragile-Rook / Guillotine-King guards
    static const EvalWeights w = {{
        23.8736,   //  0: player_hp
        -6.0,      //  1: low_hp_deficit (max(0, 7 - hp)^2 quadratic survival cliff for HP <= 6)
        0.0,       //  2: late_player_hp (wave_idx >= 14 ? hp : 0)
        200.0,     //  3: wave_idx
        19.7866,   //  4: ability_charge
        -4.2090,   //  5: alert_val
        -40.1364,  //  6: alert_warning
        -115.0,    //  7: alert_penalties_taken
        -10.1782,  //  8: alert_lowhp_excess (alert>=6 && hp<=5 ? alert-5 : 0)
        -180.0858, //  9: alert_empty_warn (alert_warning && hand_n==0)
        5.2134,    // 10: hand_n
        0.5,       // 11: total_cards_drawn
        -28.7744,  // 12: empty_hand
        8.0242,    // 13: draw_ready
        66.5488,   // 14: rook_all_cnt
        29.2056,   // 15: rook_all_atk
        14.6488,   // 16: rook_all_hp
        -120.3586, // 17: rook_silenced_cnt
        18.0328,   // 18: bishop_on_board
        18.0308,   // 19: queen_on_board
        11.9780,   // 20: knight_on_board
        6.6226,    // 21: pawn_on_board
        70.5522,   // 22: dual_rook
        28.3102,   // 23: dual_rook_samerow
        -0.8470,   // 24: enemy_cnt
        -5.7212,   // 25: enemy_hp
        0.9580,    // 26: enemy_cd_sum
        -14.1892,  // 27: cd1_cnt
        -4.0990,   // 28: cd1_atk_raw
        -8.8430,   // 29: boss_hp
        -0.7876,   // 30: decima_hp
        -0.3146,   // 31: observer_cnt
        21.8548,   // 32: preboss_charge
        148.3082,  // 33: preboss_charge5
        10.9812,   // 34: preboss_rook_atk
        17.6478,   // 35: preboss_col2_atk
        35.7832,   // 36: preboss_col2_cnt
        4.5490,    // 37: preboss_col13_atk
        -159.5226, // 38: dead_rooks_early (wave_idx < 14)
        -162.3408, // 39: dead_rooks_late (wave_idx >= 14)
        -239.4940, // 40: king_front_danger
        -339.8482, // 41: king_imminent_aoe
        -261.1352, // 42: king_uncovered_danger
        0.0,       // 43: king_covered_trance
        -349.8812, // 44: king_decima_decompile
        -101.1154, // 45: king_in_trash
        -241.2100, // 46: king_in_void
        13.6436,   // 47: queen_in_hand_safe
        20.3432,   // 48: king_in_hand_reload
        -10.0,     // 49: fragile_rook_atk (unsilenced Rook with atk>=4 and hp<=1)
        -140.0,    // 50: king_crowded_board (King on board + ally_cnt>=5 in Sector 2/3 -> Guillotine trap!)
        0.0,       // 51: guillotine_cnt (mechanics-derived counter source, default weight fitted later)
        0.0,       // 52: rook_front_atk (unsilenced Rooks in the front row; front Rooks get the physical damage cap and take the hits that grow ATK)
        0.0,       // 53: no_king_board_value (default positive player-board value when King is not in hand)
    }, -350.0, 0.35, 0.50, 0.30, 0.55, 0.55, 0.0};
    return w;
}

static inline void extract_public_features(const BattleState& st, double* phi) {
    for (int i = 0; i < NUM_EVAL_FEATURES; ++i) phi[i] = 0.0;

    phi[0] = static_cast<double>(st.player_hp);
    int hp_def = std::max<int>(0, 7 - st.player_hp);
    phi[1] = static_cast<double>(hp_def * hp_def);
    phi[2] = (st.wave_idx >= 14) ? static_cast<double>(st.player_hp) : 0.0;
    phi[3] = static_cast<double>(st.wave_idx);
    phi[4] = static_cast<double>(st.ability_charge);
    phi[5] = static_cast<double>(st.alert_val);
    phi[6] = st.alert_warning ? 1.0 : 0.0;
    phi[7] = static_cast<double>(st.alert_penalties_taken);
    if (st.alert_val >= 6 && st.player_hp <= 5) {
        phi[8] = static_cast<double>(st.alert_val - 5);
    }
    if (st.alert_warning && st.hand_n == 0) {
        phi[9] = 1.0;
    }
    phi[10] = static_cast<double>(st.hand_n);
    phi[11] = static_cast<double>(st.total_cards_drawn);
    if (st.hand_n == 0) phi[12] = 1.0;
    if (st.draw_cd <= 0) phi[13] = 1.0;

    int rook_cnt = 0, rook_rows[4] = {}, rook_atk = 0;
    int king_r = -1, king_c = -1;
    int ally_cnt = 0;
    for (int r = 0; r < BOARD_ROWS; ++r) {
        for (int c = 0; c < BOARD_COLS; ++c) {
            const Unit& u = st.player[r][c];
            if (u.id == 0) continue;
            ally_cnt++;
            if (u.id == CARD_ROOK) {
                bool sil = (u.flags & UF_EFFECTS_REMOVED) != 0;
                phi[14] += 1.0;
                phi[15] += static_cast<double>(u.atk);
                phi[16] += static_cast<double>(u.hp);
                if (r == 1 && !sil) phi[52] += static_cast<double>(u.atk);
                if (sil) {
                    phi[17] += 1.0;
                } else {
                    if (rook_cnt < 4) rook_rows[rook_cnt] = r;
                    rook_cnt++;
                    rook_atk += u.atk;
                    if (u.atk >= 4 && u.hp <= 1) phi[49] += static_cast<double>(u.atk);
                }
            } else if (u.id == CARD_KING) {
                king_r = r; king_c = c;
            } else if (u.id == CARD_BISHOP) {
                phi[18] += 1.0;
            } else if (u.id == CARD_QUEEN) {
                phi[19] += 1.0;
            } else if (u.id == CARD_KNIGHT) {
                phi[20] += 1.0;
            } else if (u.id == CARD_PAWN) {
                phi[21] += 1.0;
            }
        }
    }

    if (rook_cnt >= 2) {
        phi[22] = 1.0;
        if (rook_rows[0] == rook_rows[1]) phi[23] = 1.0;
    }

    int enemy_hp = 0, cd1_atk = 0;
    bool has_king_killer = false;
    bool has_imminent_aoe = false;
    bool has_trance = false;
    bool boss_alive = false;
    bool decima_alive = false;
    bool has_corrupted_bit = false;
    int decima_cd = 99;
    int boss_hp = 0;
    int decima_hp = 0;
    int observer_cnt = 0;
    int enemy_cnt = 0;
    int enemy_cd_sum = 0;
    int cd1_cnt = 0;
    int cd1_atk_raw = 0;
    for (int r = 0; r < BOARD_ROWS; ++r) {
        for (int c = 0; c < BOARD_COLS; ++c) {
            const Unit& e = st.enemy[r][c];
            if (e.id == 0) continue;
            enemy_cnt++;
            enemy_hp += e.hp;
            if (e.kind == EK_CORRUPTED_BIT) has_corrupted_bit = true;
            if (e.kind == EK_TRANCE && effects_enabled(e)) has_trance = true;
            if (e.kind == EK_OBSERVER && effects_enabled(e)) observer_cnt++;
            if (e.kind == EK_GUILLOTINE && effects_enabled(e)) phi[51] += 1.0;
            if (e.flags & UF_IS_BOSS) {
                boss_alive = true;
                boss_hp += e.hp;
                if (e.kind == EK_DECIMA) {
                    decima_alive = true;
                    decima_hp += e.hp;
                    decima_cd = (e.cd >= 0 ? e.cd : 99);
                }
            }
            if (is_king_killer_kind(e.kind)) {
                has_king_killer = true;
                if (e.cd >= 0 && e.cd <= 2) has_imminent_aoe = true;
            }
            if (e.kind == EK_MINE || e.kind == EK_KUNAI) has_imminent_aoe = true;
            if (e.cd >= 0) {
                enemy_cd_sum += e.cd;
                if (e.cd <= 1) {
                    cd1_cnt++;
                    cd1_atk_raw += e.atk;
                    cd1_atk += std::max<int>(0, e.atk);
                }
            }
        }
    }
    phi[24] = static_cast<double>(enemy_cnt);
    phi[25] = static_cast<double>(enemy_hp);
    phi[26] = static_cast<double>(enemy_cd_sum);
    phi[27] = static_cast<double>(cd1_cnt);
    phi[28] = static_cast<double>(cd1_atk_raw);
    if (boss_alive) phi[29] = static_cast<double>(boss_hp);
    if (decima_alive) phi[30] = static_cast<double>(decima_hp);
    phi[31] = static_cast<double>(observer_cnt);

    if (has_corrupted_bit) {
        phi[32] = static_cast<double>(st.ability_charge);
        if (st.ability_charge >= 5) phi[33] = 1.0;
        phi[34] = static_cast<double>(rook_atk);
        for (int r = 0; r < BOARD_ROWS; ++r) {
            for (int c = 0; c < BOARD_COLS; ++c) {
                const Unit& u = st.player[r][c];
                if (u.id == CARD_ROOK && !(u.flags & UF_EFFECTS_REMOVED)) {
                    if (c == 2) {
                        phi[35] += static_cast<double>(u.atk);
                        phi[36] += 1.0;
                    } else if (c == 1 || c == 3) {
                        phi[37] += static_cast<double>(u.atk);
                    }
                }
            }
        }
    }

    int dead_rooks = 0;
    for (int i = 0; i < st.trash_n; ++i) if (st.trash[i].id == CARD_ROOK) dead_rooks++;
    for (int i = 0; i < st.void_n; ++i) if (st.void_zone[i].id == CARD_ROOK) dead_rooks++;
    if (st.wave_idx < 14) phi[38] = static_cast<double>(dead_rooks);
    else phi[39] = static_cast<double>(dead_rooks);

    if (king_r >= 0) {
        bool covered = (king_r == 0 && st.player[1][king_c].id != 0);
        if (king_r == 1 && (cd1_atk > 0 || has_king_killer)) phi[40] = 1.0;
        else if (has_imminent_aoe) phi[41] = 1.0;
        else if (!covered && (has_king_killer || has_trance)) phi[42] = 1.0;
        else if (covered && has_trance) phi[43] = 1.0;
        if (decima_alive && decima_cd <= 2 && (st.hand_n + ally_cnt >= enemy_cnt)) phi[44] = 1.0;
        if (ally_cnt >= 5 && st.wave_idx >= 7) phi[50] = 1.0;
    } else {
        for (int i = 0; i < st.trash_n; ++i) if (st.trash[i].id == CARD_KING) phi[45] += 1.0;
        for (int i = 0; i < st.void_n; ++i) if (st.void_zone[i].id == CARD_KING) phi[46] += 1.0;
    }
    if (!boss_alive && cd1_atk < 6) {
        for (int i = 0; i < st.hand_n; ++i) if (st.hand[i].id == CARD_QUEEN) phi[47] += 1.0;
    }
    if (st.trash_n >= 4 && st.deck_n <= 3) {
        for (int i = 0; i < st.hand_n; ++i) if (st.hand[i].id == CARD_KING) phi[48] += 1.0;
    }
    // No-King-in-hand board value: the default piece-value contribution of the
    // player's board.  The new feature's weight is 0 by default; a positive
    // weight increases board value only when the King is not in hand.
    bool king_in_hand = false;
    for (int i = 0; i < st.hand_n; ++i) {
        if (st.hand[i].id == CARD_KING) { king_in_hand = true; break; }
    }
    if (!king_in_hand) {
        const EvalWeights& dw = default_eval_weights();
        double bv = 0.0;
        bv += phi[14] * dw.feat[14] + phi[15] * dw.feat[15] + phi[16] * dw.feat[16];
        bv += phi[18] * dw.feat[18] + phi[19] * dw.feat[19] + phi[20] * dw.feat[20] + phi[21] * dw.feat[21];
        bv += phi[22] * dw.feat[22] + phi[23] * dw.feat[23] + phi[52] * dw.feat[52];
        phi[53] = bv;
    }
}

static inline double public_value(const BattleState& st, const EvalWeights& w = default_eval_weights()) {
    if (st.terminal) return (st.result == 1) ? VAL_MAX : VAL_MIN;
    double phi[NUM_EVAL_FEATURES];
    extract_public_features(st, phi);
    double score = w.value_bias;
    for (int i = 0; i < NUM_EVAL_FEATURES; ++i) {
        score += phi[i] * w.feat[i];
    }
    return std::max(NONTERM_VAL_MIN, std::min(NONTERM_VAL_MAX, score));
}

// Non-threat value helper: EvalWeights minus instantaneous Alert features (5, 6, 8, 9),
// preserving feature 7 (alert_penalties_taken) so taking an alert penalty is never rewarded.
static inline double non_threat_value(const BattleState& st, const EvalWeights& w) {
    if (st.terminal) return (st.result == 1) ? VAL_MAX : VAL_MIN;
    double phi[NUM_EVAL_FEATURES];
    extract_public_features(st, phi);
    double score = w.value_bias;
    for (int i = 0; i < NUM_EVAL_FEATURES; ++i) {
        if (i == 5 || i == 6 || i == 8 || i == 9) continue;
        score += phi[i] * w.feat[i];
    }
    return std::max(NONTERM_VAL_MIN, std::min(NONTERM_VAL_MAX, score));
}

static inline bool is_safe_passive_cache_or_nav(uint16_t k) {
    return k == EK_CRYPT_CACHE || k == EK_NAVIGATION || k == EK_CORRUPTED_BIT;
}

// Returns 1 if wave wi is a Navigation route selector (resets Alert to 1),
// 2 if wave wi is a CorruptedBit waystone (clears Alert to 0), 0 otherwise.
static inline int wave_clears_alert_on_entry(const ScenarioContext& ctx, int wi) {
    if (wi < 0 || wi >= ctx.wave_count) return 0;
    const WaveSpec& ws = ctx.waves[wi];
    if (ws.spawn_count <= 0) return 0;
    bool all_nav = true;
    bool all_bit = true;
    for (int si = 0; si < ws.spawn_count; ++si) {
        const uint16_t tid = ws.spawns[si].template_id;
        if (tid >= ctx.template_count) return 0;
        const uint16_t k = ctx.templates[tid].kind;
        if (k != EK_NAVIGATION) all_nav = false;
        if (k != EK_CORRUPTED_BIT) all_bit = false;
    }
    if (all_nav) return 1;
    if (all_bit) return 2;
    return 0;
}

static inline bool wave_is_special_no_next(const ScenarioContext& ctx, int wi) {
    if (wi < 0 || wi >= ctx.wave_count) return false;
    const WaveSpec& ws = ctx.waves[wi];
    if (ws.spawn_count <= 0) return false;
    for (int si = 0; si < ws.spawn_count; ++si) {
        const uint16_t tid = ws.spawns[si].template_id;
        if (tid >= ctx.template_count) return false;
        const uint16_t k = ctx.templates[tid].kind;
        if (k != EK_NAVIGATION && k != EK_CORRUPTED_BIT && k != EK_CRYPT_CACHE) return false;
    }
    return true;
}

static inline bool is_crisis_state(const BattleState& st) {
    if (st.player_hp <= 9 || st.alert_val >= 5 || st.alert_warning) return true;
    if (st.draw_cd <= 0 && st.hand_n <= 1) return true;
    int cd1_atk = 0;
    bool boss_alive = false, king_killer = false, has_random_threat = false;
    for (int r = 0; r < BOARD_ROWS; ++r)
        for (int c = 0; c < BOARD_COLS; ++c) {
            const Unit& e = st.enemy[r][c];
            if (e.id == 0) continue;
            if (e.cd >= 0 && e.cd <= 1) cd1_atk += std::max<int>(0, e.atk);
            if (e.flags & UF_IS_BOSS) boss_alive = true;
            if (is_king_killer_kind(e.kind)) king_killer = true;
            if (e.kind == EK_ZOMBIE || e.kind == EK_TRANCE || e.kind == EK_RED_GHST || e.kind == EK_BLUE_GHST) has_random_threat = true;
        }
    if (cd1_atk >= 6) return true;
    if (boss_alive) return true; // Always use OpenMP Multi-World CVaR on Boss waves (random summons/teleports/draws)
    for (int i = 0; i < st.trash_n; ++i) if (st.trash[i].id == CARD_KING) return true;
    if ((king_killer && cd1_atk > 0) || has_random_threat) {
        for (int r = 0; r < BOARD_ROWS; ++r)
            for (int c = 0; c < BOARD_COLS; ++c)
                if (st.player[r][c].id == CARD_KING) return true;
    }
    return false;
}

struct ParetoVec {
    int16_t v[11];
};

static inline ParetoVec compute_pareto_vec(const BattleState& st, bool ignore_safe_alert = false) {
    int16_t rook_cnt = 0, rook_atk = 0, rook_hp = 0;
    int16_t king_safe = 0;
    for (int r = 0; r < BOARD_ROWS; ++r) {
        for (int c = 0; c < BOARD_COLS; ++c) {
            const Unit& u = st.player[r][c];
            if (u.id == 0) continue;
            if (u.id == CARD_ROOK && !(u.flags & UF_EFFECTS_REMOVED)) {
                rook_cnt++;
                rook_atk = static_cast<int16_t>(rook_atk + u.atk);
                rook_hp = static_cast<int16_t>(rook_hp + u.hp);
            } else if (u.id == CARD_KING) {
                king_safe = (r == 0 && st.player[1][c].id != 0) ? 2 : (r == 0 ? 1 : -2);
            }
        }
    }
    for (int i = 0; i < st.hand_n; ++i) if (st.hand[i].id == CARD_KING) king_safe = std::max<int16_t>(king_safe, 2);
    for (int i = 0; i < st.trash_n; ++i) if (st.trash[i].id == CARD_KING) king_safe = -3;
    for (int i = 0; i < st.void_n; ++i) if (st.void_zone[i].id == CARD_KING) king_safe = -5;

    int16_t e_hp = 0, cd1 = 0;
    for (int r = 0; r < BOARD_ROWS; ++r)
        for (int c = 0; c < BOARD_COLS; ++c) {
            const Unit& e = st.enemy[r][c];
            if (e.id == 0) continue;
            e_hp = static_cast<int16_t>(e_hp + e.hp);
            if (e.cd >= 0 && e.cd <= 1) cd1 = static_cast<int16_t>(cd1 + std::max<int16_t>(0, e.atk));
        }

    int16_t alert_dim = (ignore_safe_alert && !st.alert_warning && st.alert_penalties_taken == 0)
                            ? static_cast<int16_t>(0)
                            : static_cast<int16_t>(-st.alert_val);

    return {{
        st.wave_idx,
        st.player_hp,
        alert_dim,
        st.ability_charge,
        rook_cnt,
        rook_atk,
        rook_hp,
        king_safe,
        static_cast<int16_t>(-e_hp),
        static_cast<int16_t>(-cd1),
        static_cast<int16_t>(st.hand_n)
    }};
}

static inline bool pareto_dominates(const ParetoVec& a, const ParetoVec& b) {
    bool strictly = false;
    for (int i = 0; i < 11; ++i) {
        if (a.v[i] < b.v[i]) return false;
        if (a.v[i] > b.v[i]) strictly = true;
    }
    return strictly;
}

// ---------------------------------------------------------------------------
// 3. Action Filtering: Symmetry + POR + Mechanism Unreachability
// ---------------------------------------------------------------------------
struct FilteredAction {
    Action act;
    uint32_t next_por_key; // 0 = non-commuting barrier
};

static inline uint32_t action_por_key(const BattleState& st, const Action& act, bool has_order_sens) {
    if (has_order_sens) return 0;
    if (act.type == ACT_PLAY_CARD && act.a < st.hand_n) {
        uint16_t cid = st.hand[act.a].id;
        if (cid == CARD_PAWN || cid == CARD_ROOK || cid == CARD_KNIGHT || cid == CARD_BISHOP) {
            return (1u << 24) | (uint32_t(cid) << 16) | (uint32_t(act.b) << 8) | uint32_t(act.c);
        }
    } else if (act.type == ACT_NORMAL_ATTACK) {
        int sr = act.a / BOARD_COLS, sc = act.a % BOARD_COLS;
        int tr = act.b / BOARD_COLS, tc = act.b % BOARD_COLS;
        const Unit& s = st.player[sr][sc];
        const Unit& t = st.enemy[tr][tc];
        if ((s.id == CARD_PAWN || s.id == CARD_KNIGHT || s.id == CARD_BISHOP) && t.hp > s.atk) {
            return (2u << 24) | (uint32_t(act.a) << 8) | uint32_t(act.b);
        }
    }
    return 0;
}

static inline bool col_has_live_virus(const BattleState& st, int col) {
    for (int r = 0; r < BOARD_ROWS; ++r) {
        const Unit& e = st.enemy[r][col];
        if (e.id != 0 && is_virus_kind(e.kind) && effects_enabled(e)) return true;
    }
    return false;
}

static inline bool col_has_boss(const BattleState& st, int col) {
    for (int r = 0; r < BOARD_ROWS; ++r) {
        if (st.enemy[r][col].id != 0 && (st.enemy[r][col].flags & UF_IS_BOSS)) return true;
    }
    return false;
}

static inline bool has_safe_virus_clearer(const BattleState& st) {
    if (st.deck_n > 0) return true;
    for (int i = 0; i < st.hand_n; ++i) {
        if (is_chess_card(st.hand[i].id) && st.hand[i].id != CARD_ROOK) return true;
    }
    for (int r = 0; r < BOARD_ROWS; ++r) {
        for (int c = 0; c < BOARD_COLS; ++c) {
            const Unit& u = st.player[r][c];
            if (u.id != 0 && u.id != CARD_ROOK && u.id != CARD_KING && (u.atk > 0 || u.id == CARD_QUEEN)) {
                return true;
            }
        }
    }
    return false;
}

static inline bool mechanism_unreach_prune(const BattleState& st, const Action& act, int last_move_src) {
    if (act.type == ACT_NORMAL_ATTACK) {
        int sr = act.a / BOARD_COLS, sc = act.a % BOARD_COLS;
        int tr = act.b / BOARD_COLS, tc = act.b % BOARD_COLS;
        const Unit& s = st.player[sr][sc];
        const Unit& t = st.enemy[tr][tc];
        if (s.atk <= 0) return true;
        if (s.id == CARD_KING && is_virus_kind(t.kind)) return true;
        if (s.id == CARD_ROOK && is_virus_kind(t.kind) && has_safe_virus_clearer(st)) return true;
        // Rook pierces the entire column: never pierce through a front enemy into a back-row Virus!
        if (s.id == CARD_ROOK && !(s.flags & UF_EFFECTS_REMOVED) && col_has_live_virus(st, tc) && !col_has_boss(st, tc) && has_safe_virus_clearer(st)) return true;
        if (t.kind == EK_GRIFFIN && t.counter == 0 && effects_enabled(t)) return true;
    } else if (act.type == ACT_PLAY_CHECKMATE) {
        if (is_capped_boss_burst_wasted(st)) return true;
        bool only_passive = true, any_e = false;
        for (int r = 0; r < BOARD_ROWS; ++r)
            for (int c = 0; c < BOARD_COLS; ++c)
                if (st.enemy[r][c].id != 0) {
                    any_e = true;
                    if (!is_safe_passive_cache_or_nav(st.enemy[r][c].kind)) only_passive = false;
                }
        if (any_e && only_passive) return true;
        bool has_manual_attacker = false;
        for (int r = 0; r < BOARD_ROWS && !has_manual_attacker; ++r) {
            for (int c = 0; c < BOARD_COLS; ++c) {
                const Unit& u = st.player[r][c];
                if (u.id != 0 && effects_enabled(u) && (u.flags & UF_HAS_MANUAL) &&
                    u.id != CARD_KING && (u.id == CARD_QUEEN || u.atk > 0)) {
                    Pattern pat = manual_pattern_of(u.id);
                    if (pat == PAT_ALL_ENEMIES) {
                        has_manual_attacker = true;
                        break;
                    }
                    uint8_t ts[10];
                    if (legal_targets_for_pattern(st, r, c, pat, ts) > 0) {
                        has_manual_attacker = true;
                        break;
                    }
                }
            }
        }
        if (!has_manual_attacker) return true;
        // Never fire PLAY_CHECKMATE if an unsilenced high-ATK Rook would pierce a live Virus in its column (unless killing a Boss or no safer clearer exists)!
        if (has_safe_virus_clearer(st)) {
            for (int r = 0; r < BOARD_ROWS; ++r)
                for (int c = 0; c < BOARD_COLS; ++c) {
                    const Unit& u = st.player[r][c];
                    if (u.id == CARD_ROOK && !(u.flags & UF_EFFECTS_REMOVED) && u.atk >= 5 && col_has_live_virus(st, c) && !col_has_boss(st, c)) {
                        return true;
                    }
                }
        }
    } else if (act.type == ACT_EXECUTE_ROW) {
        int r = act.a;
        for (int c = 0; c < BOARD_COLS; ++c) {
            const Unit& u = st.player[r][c];
            if (u.id == CARD_KING) return true;
            if (u.id == CARD_ROOK && u.atk >= 3) return true;
        }
    } else if (act.type == ACT_MOVE_PROGRAM) {
        if (last_move_src >= 0 && static_cast<int>(act.a) == last_move_src) return true;
        int sr = act.a / BOARD_COLS, sc = act.a % BOARD_COLS;
        int dcell = static_cast<int>(act.b) * BOARD_COLS + static_cast<int>(act.c);
        const Unit& s = st.player[sr][sc];
        const Unit& dst = st.player[act.b][act.c];
        if (((s.id == CARD_KING && act.b == 1) || (dst.id == CARD_KING && sr == 1)) && count_enemy_units(st) > 0) return true;
        if (dst.id != 0 &&
            dst.id == s.id && dst.kind == s.kind && dst.atk == s.atk &&
            dst.hp == s.hp && dst.max_hp == s.max_hp && dst.counter == s.counter && dst.flags == s.flags) {
            return true;
        }
        if (dst.id != 0) {
            bool key_piece = (s.id == CARD_ROOK || dst.id == CARD_ROOK ||
                              s.id == CARD_KING || dst.id == CARD_KING ||
                              s.id == CARD_QUEEN || dst.id == CARD_QUEEN);
            if (!key_piece) {
                bool imminent_col = false;
                for (int er = 0; er < BOARD_ROWS; ++er) {
                    const Unit& e1 = st.enemy[er][sc];
                    const Unit& e2 = st.enemy[er][act.c];
                    if ((e1.id != 0 && e1.atk > 0 && e1.cd >= 0 && e1.cd <= 1) ||
                        (e2.id != 0 && e2.atk > 0 && e2.cd >= 0 && e2.cd <= 1)) {
                        imminent_col = true;
                        break;
                    }
                }
                if (!imminent_col) return true;
            }
        }
        if (s.id == CARD_PAWN && s.atk <= 1) return true;
        if (s.id == CARD_CHECKMATE) {
            bool blocks_imminent = false;
            for (int er = 0; er < BOARD_ROWS; ++er) {
                const Unit& e = st.enemy[er][act.c];
                if (e.id != 0 && e.atk > 0 && e.cd >= 0 && e.cd <= 1) {
                    blocks_imminent = true;
                    break;
                }
            }
            if (!blocks_imminent) return true;
        }
        // Against Decima.dark, every player move teleports Decima & revives enemy trash!
        // Only allow moving a high-ATK Rook directly into Decima's column for burst alignment.
        int dec_col = -1;
        for (int er = 0; er < BOARD_ROWS; ++er)
            for (int ec = 0; ec < BOARD_COLS; ++ec)
                if (st.enemy[er][ec].kind == EK_DECIMA && effects_enabled(st.enemy[er][ec])) dec_col = ec;
        if (dec_col >= 0) {
            bool is_aligning_rook = (s.id == CARD_ROOK && s.atk >= 6 && sc != dec_col && static_cast<int>(act.c) == dec_col);
            if (!is_aligning_rook) return true;
        } else if (dst.id != 0 &&
                   !(dst.id == CARD_PAWN && dst.atk <= 1) &&
                   dst.id != CARD_CHECKMATE &&
                   last_move_src != dcell) {
            bool has_move_target_effect = false;
            for (int er = 0; er < BOARD_ROWS && !has_move_target_effect; ++er)
                for (int ec = 0; ec < BOARD_COLS; ++ec) {
                    const Unit& e = st.enemy[er][ec];
                    if (e.id != 0 && effects_enabled(e) && (e.kind == EK_BLACK_THORNS || e.kind == EK_PREDATOR)) {
                        has_move_target_effect = true;
                        break;
                    }
                }
            if (!has_move_target_effect && static_cast<int>(act.a) > dcell) return true;
        }
    } else if (act.type == ACT_PLAY_CARD && act.a < st.hand_n) {
        if (st.hand[act.a].id == CARD_KING && act.b == 1) {
            for (int r = 0; r < BOARD_ROWS; ++r)
                for (int c = 0; c < BOARD_COLS; ++c) {
                    const Unit& e = st.enemy[r][c];
                    if (e.id != 0 && (is_king_killer_kind(e.kind) || (e.cd >= 0 && e.cd <= 1))) return true;
                }
        }
    } else if (act.type == ACT_MANUAL_EFFECT && act.b != 255) {
        int sr = act.a / BOARD_COLS, sc = act.a % BOARD_COLS;
        int tr = act.b / BOARD_COLS, tc = act.b % BOARD_COLS;
        const Unit& s = st.player[sr][sc];
        const Unit& t = st.enemy[tr][tc];
        if (s.id == CARD_KING && is_virus_kind(t.kind)) return true;
        if (s.id == CARD_ROOK && is_virus_kind(t.kind) && has_safe_virus_clearer(st)) return true;
        if (s.id == CARD_ROOK && !(s.flags & UF_EFFECTS_REMOVED) && col_has_live_virus(st, tc) && !col_has_boss(st, tc) && has_safe_virus_clearer(st)) return true;
        if (t.kind == EK_GRIFFIN && t.counter == 0 && effects_enabled(t)) return true;
    }
    return false;
}

static int filter_actions(const BattleState& st, const ScenarioContext& ctx, FilteredAction* out,
                          bool use_symmetry, bool use_por, bool use_unreach,
                          uint32_t last_por_key, int last_move_src,
                          bool allow_draw, bool allow_pass,
                          bool use_general_symmetry = false) {
    Action raw[MAX_LEGAL_ACTIONS];
    int rn = gen_legal_actions(st, ctx, raw, true);
    bool sym_mirror = use_symmetry && is_board_mirror_symmetric(st);
    bool strict_mirror = use_symmetry && use_general_symmetry && is_board_mirror_symmetric_strict(st);
    bool has_order_sens = false;
    if (use_por || (use_symmetry && use_general_symmetry)) {
        for (int r = 0; r < BOARD_ROWS; ++r)
            for (int c = 0; c < BOARD_COLS; ++c)
                if (st.enemy[r][c].id != 0 && is_order_sensitive_kind(st.enemy[r][c].kind)) has_order_sens = true;
    }
    // Generalized lexicographic mirror symmetry breaking: in a truly mirror
    // symmetric, order-insensitive state, only operate on the left half and the
    // center column.  Also collapse identical hand cards to their leftmost copy.
    bool mirror_lex = strict_mirror &&
                      !has_order_sens && st.reactions_n == 0 && st.enemy_trash_n == 0;
    auto col_left_or_center = [](int col) { return col <= BOARD_COLS / 2; };
    auto duplicate_hand_card = [&](int hand_idx) -> bool {
        if (!(use_symmetry && use_general_symmetry) || hand_idx <= 0 || hand_idx >= st.hand_n) return false;
        const CardSlot& cur = st.hand[hand_idx];
        for (int j = 0; j < hand_idx; ++j) {
            const CardSlot& prev = st.hand[j];
            if (prev.id == cur.id && prev.flags == cur.flags && prev.hand_hp == cur.hand_hp) return true;
        }
        return false;
    };

    // Bitmask for deduping (card_id 0..15, row 0..1, canon_col 0..4)
    uint64_t seen_play[4] = {};
    uint32_t seen_cm = 0;
    int kn = 0;

    for (int i = 0; i < rn; ++i) {
        const Action& act = raw[i];
        if (!allow_pass && act.type == ACT_PASS) continue;
        (void)allow_draw; // All draw actions allowed across all search depths (zero-leakage scrubbed)

        if (use_symmetry && act.type == ACT_PLAY_CARD && act.a < st.hand_n) {
            if (duplicate_hand_card(act.a)) continue;
            if (mirror_lex && !col_left_or_center(act.c)) continue;
            uint16_t cid = st.hand[act.a].id;
            int cc = sym_mirror ? std::min<int>(act.c, 4 - act.c) : act.c;
            if (cid < 16) {
                int bit = cid * 10 + act.b * 5 + cc;
                if (seen_play[bit / 64] & (1ULL << (bit % 64))) continue;
                seen_play[bit / 64] |= (1ULL << (bit % 64));
            }
        }
        if (use_symmetry && act.type == ACT_PLAY_CHECKMATE && sym_mirror) {
            if (mirror_lex && !col_left_or_center(act.c)) continue;
            int cc = std::min<int>(act.c, 4 - act.c);
            int bit = act.b * 5 + cc;
            if (seen_cm & (1u << bit)) continue;
            seen_cm |= (1u << bit);
        }
        if (mirror_lex) {
            switch (act.type) {
                case ACT_NORMAL_ATTACK: {
                    int sc = act.a % BOARD_COLS;
                    int tc = act.b % BOARD_COLS;
                    if (!col_left_or_center(sc)) continue;
                    if (sc == BOARD_COLS / 2 && !col_left_or_center(tc)) continue;
                    break;
                }
                case ACT_MANUAL_EFFECT: {
                    int sc = act.a % BOARD_COLS;
                    if (!col_left_or_center(sc)) continue;
                    if (act.b != 255) {
                        int tc = act.b % BOARD_COLS;
                        if (sc == BOARD_COLS / 2 && !col_left_or_center(tc)) continue;
                    }
                    break;
                }
                case ACT_MOVE_PROGRAM: {
                    int sc = act.a % BOARD_COLS;
                    if (!col_left_or_center(sc)) continue;
                    if (sc == BOARD_COLS / 2 && !col_left_or_center(act.c)) continue;
                    break;
                }
                default:
                    break;
            }
        }

        if (use_unreach && mechanism_unreach_prune(st, act, last_move_src)) continue;

        uint32_t next_por = 0;
        if (use_por) {
            uint32_t pk = action_por_key(st, act, has_order_sens);
            if (pk != 0) {
                if (last_por_key != 0 && pk < last_por_key) continue;
                next_por = pk;
            }
        }
        out[kn++] = {act, next_por};
    }
    return kn;
}

// ---------------------------------------------------------------------------
// 4. Risk-Averse Aggregation (Weighted Mean + CVaR_alpha - Downside Semi-Dev)
// ---------------------------------------------------------------------------
static inline double aggregate_risk_averse_cpp(const double* scores, const double* weights, int n,
                                               double alpha = 0.35, double cvar_w = 0.50, double std_w = 0.30) {
    if (n <= 0) return VAL_MIN;
    double wsum = 0.0;
    for (int i = 0; i < n; ++i) wsum += weights[i];
    if (wsum <= 0.0) wsum = 1.0;

    int idx[32];
    int m = std::min(n, 32);
    for (int i = 0; i < m; ++i) idx[i] = i;
    std::sort(idx, idx + m, [&](int a, int b) { return scores[a] < scores[b]; });

    double mean = 0.0;
    for (int i = 0; i < m; ++i) mean += (weights[idx[i]] / wsum) * scores[idx[i]];

    // CVaR_alpha on worst tail
    double rem = alpha;
    double cvar_num = 0.0;
    for (int i = 0; i < m && rem > 1e-12; ++i) {
        double wp = weights[idx[i]] / wsum;
        double take = std::min(rem, wp);
        cvar_num += take * scores[idx[i]];
        rem -= take;
    }
    double cvar = (alpha > 1e-9) ? (cvar_num / alpha) : scores[idx[0]];

    double down_var = 0.0;
    for (int i = 0; i < m; ++i) {
        double d = std::max(0.0, mean - scores[idx[i]]);
        down_var += (weights[idx[i]] / wsum) * d * d;
    }
    double down_std = std::sqrt(down_var);
    return (1.0 - cvar_w) * mean + cvar_w * cvar - std_w * down_std;
}

// Zero-leakage world scrub: sort deck by card id FIRST, then shuffle with fresh world_seed!
static inline BattleState clone_and_scrub(const BattleState& src, uint64_t world_seed, uint16_t force_top_card = 0) {
    BattleState dst = src; // POD memcpy (~25 ns!)
    dst.rng_state = world_seed;
    // Erase hidden deck order completely
    std::sort(dst.deck, dst.deck + dst.deck_n, [](const CardSlot& a, const CardSlot& b) {
        return a.id < b.id;
    });
    if (force_top_card != 0 && dst.deck_n > 0) {
        int found = -1;
        for (int i = 0; i < dst.deck_n; ++i) {
            if (dst.deck[i].id == force_top_card) { found = i; break; }
        }
        if (found >= 0) {
            CardSlot chosen = dst.deck[found];
            for (int i = found; i + 1 < dst.deck_n; ++i) dst.deck[i] = dst.deck[i + 1];
            dst.deck_n--;
            shuffle_deck(dst);
            dst.deck[dst.deck_n++] = chosen;
            return dst;
        }
    }
    shuffle_deck(dst);
    return dst;
}

// ---------------------------------------------------------------------------
// 5. Deep C++ POR + Symmetry + Unreach + Same-Layer Pareto + Star1 + OpenMP CVaR Search
// ---------------------------------------------------------------------------
struct SearchConfig {
    int max_depth;             // e.g. 4, 6, 8, 10
    int node_cap;              // e.g. 50000
    int layer_beam;            // e.g. 64 (0 = unlimited)
    int num_crisis_worlds;     // e.g. 8 or 12
    int crisis_post_depth;     // e.g. 2 or 3
    int num_threads;           // e.g. 1..16 (OpenMP)
    uint8_t use_symmetry;
    uint8_t use_por;
    uint8_t use_unreach;
    uint8_t use_pareto;
    uint8_t pareto_exact_enemy; // 1 = bucket by enemy board, 0 = global layer Pareto
    uint8_t enable_crisis_cvar;
    uint8_t enable_star1;
    uint8_t stop_at_wave_clear;      // 1 = never peek next wave spawns during search
    uint8_t enable_enemy_chance_tree; // 1 = evaluate anonymous next-wave enemy/boss archetypes via CVaR
    uint8_t use_custom_weights;      // 1 = use cfg.weights instead of default_eval_weights()
    EvalWeights weights;
    // Tree-search / POR acceleration flags (defaults live in make_search_config()).
    uint8_t use_bitstate_hash;
    uint8_t use_sleep_sets;
    uint8_t use_general_symmetry;
    uint8_t use_nogoods;
    uint8_t use_backjump;
    int bitstate_bits_log;
    uint8_t use_tree_search;
    int tree_branch_width;
    int tree_depth_limit;
    int future_chance_depth;   // >0 = extend next-wave chance rollouts to value future stages
    uint8_t always_cvar;       // 1 = run crisis multi-world CVaR even outside crisis states
    // Conditional safe-draw dominance: while the enemy is not attacking and a
    // direct attack is available, draw-then-attack strictly dominates the
    // direct attack.  The normal time suppression is restored everywhere else.
    uint8_t safe_draw_dominance;
    int safe_draw_min_cd;
    int safe_draw_max_enemy_atk;
    double safe_draw_time_scale;
    uint8_t safe_draw_prune_attack;
    int safe_draw_alert_margin;
    // Future-state dominance: if the operation to a wave-clear state T makes
    // non-threat (original weights minus Alert features) >= current, and the
    // next route-selector clears Alert, the operation is strictly dominant.
    uint8_t dominance_prune;
    // Effective-threat protection in the cross-layer Pareto table is disabled
    // above this Alert value (default 7; tunable for later sweeps).
    int effective_threat_alert_threshold;
    // Do not settle/commit dominance until this many BFS layers have elapsed.
    int dominance_shallow_window;
};

struct SearchOutcome {
    Action best_action;
    double best_score;
    int nodes_expanded;
    int pareto_pruned;
    int reached_depth;
    int frontier_size;
    int used_crisis_cvar;
    // Per-root-action values for multi-world cross-stage valuation.
    int root_count;
    Action root_actions[MAX_LEGAL_ACTIONS];
    double root_scores[MAX_LEGAL_ACTIONS];
};

static constexpr int TREE_SLEEP_CAP = 32;

struct TreeSleepSet {
    uint32_t keys[TREE_SLEEP_CAP];
    int n;
};

static inline bool tree_sleep_has(const TreeSleepSet& s, uint32_t k) {
    if (k == 0) return false;
    for (int i = 0; i < s.n; ++i) if (s.keys[i] == k) return true;
    return false;
}

static inline void tree_sleep_push(TreeSleepSet& s, uint32_t k) {
    if (k == 0 || tree_sleep_has(s, k) || s.n >= TREE_SLEEP_CAP) return;
    s.keys[s.n++] = k;
}

struct SearchTreeNode {
    Action action;
    int parent;
    int root_idx;
    int depth;
    uint64_t hk;
    uint64_t sleep_set;
    double val;
};

struct FrontierNode {
    BattleState st;
    int root_idx;
    uint32_t last_por;
    int last_move_src;
    uint8_t draws_crossed;
    ParetoVec pvec;
    uint64_t enemy_hash;
    double val;
    int tree_id;
    TreeSleepSet sleep;
};

static inline int pareto_prune_vec(std::vector<FrontierNode>& nodes, bool bucket_by_enemy,
                                   bool ignore_safe_alert = false) {
    if (nodes.size() <= 1) return 0;
    for (auto& nd : nodes) {
        nd.pvec = compute_pareto_vec(nd.st, ignore_safe_alert);
        nd.enemy_hash = bucket_by_enemy ? enemy_board_hash(nd.st) : static_cast<uint64_t>(nd.st.wave_idx);
    }
    std::sort(nodes.begin(), nodes.end(), [](const FrontierNode& a, const FrontierNode& b) {
        if (a.enemy_hash != b.enemy_hash) return a.enemy_hash < b.enemy_hash;
        for (int i = 0; i < 11; ++i)
            if (a.pvec.v[i] != b.pvec.v[i]) return a.pvec.v[i] > b.pvec.v[i];
        return false;
    });

    std::vector<FrontierNode> kept;
    kept.reserve(nodes.size());
    int pruned = 0;
    size_t i = 0;
    while (i < nodes.size()) {
        size_t j = i + 1;
        while (j < nodes.size() && nodes[j].enemy_hash == nodes[i].enemy_hash) j++;
        size_t bucket_start = kept.size();
        for (size_t k = i; k < j; ++k) {
            bool dom = false;
            for (size_t f = bucket_start; f < kept.size(); ++f) {
                if (pareto_dominates(kept[f].pvec, nodes[k].pvec)) { dom = true; break; }
            }
            if (dom) pruned++;
            else kept.push_back(nodes[k]);
        }
        i = j;
    }
    nodes.swap(kept);
    return pruned;
}

// Zero-leakage action step: non-draw actions step directly; draw actions scrub hidden deck order
// across 2 independent deterministic shuffles and take the conservative (lower-value) outcome so
// deep search can plan multi-turn draw/King-reload cycles without lucky-draw optimism or deck/wave leakage!
static inline bool step_action_zero_leak(const BattleState& src, const ScenarioContext& ctx,
                                         const Action& act, uint64_t seed, const EvalWeights& ew,
                                         BattleState& out_ch, int& nodes_acc, int wave_stop = -1) {
    if (!is_draw_action(src, act)) {
        out_ch = src;
        if (!step_action(out_ch, ctx, act)) return false;
        nodes_acc++;
        return true;
    }
    BattleState w0 = clone_and_scrub(src, seed, 0);
    if (!step_action(w0, ctx, act)) return false;
    nodes_acc++;

    BattleState w1 = clone_and_scrub(src, seed ^ 0x9e3779b97f4a7c15ULL, 0);
    if (!step_action(w1, ctx, act)) {
        out_ch = w0;
        return true;
    }
    nodes_acc++;

    auto eval_clean = [&](const BattleState& s) -> double {
        if (wave_stop >= 0 && !s.terminal && s.wave_idx > wave_stop) {
            BattleState cl = s;
            std::memset(cl.enemy, 0, sizeof(cl.enemy));
            return public_value(cl, ew);
        }
        return public_value(s, ew);
    };
    out_ch = (eval_clean(w0) <= eval_clean(w1)) ? w0 : w1;
    return true;
}

// Danger ordering for selecting the high-risk tail from the CURRENT stage's
// selected route-option pools (A4-valid only).  No generic/old-Sector units.
static inline int high_risk_priority(uint16_t kind) {
    switch (kind) {
        case EK_GUILLOTINE: return 100;
        case EK_MINE: return 95;
        case EK_PATHOGEN: return 90;
        case EK_VENOM: return 88;
        case EK_RED_GHST: return 85;
        case EK_PREDATOR: return 83;
        case EK_RAILGUN: return 80;
        case EK_OBSERVER: return 78;
        case EK_TRANCE: return 75;
        case EK_MIASMA: return 72;
        case EK_DISRUPTOR: return 70;
        case EK_INTERCEPTOR: return 68;
        case EK_ARTILLERY: return 66;
        case EK_CHANDELIER: return 62;
        case EK_GUARDIAN: return 60;
        case EK_BLUE_VIRUS: case EK_BLACK_VIRUS: return 55;
        case EK_DAGGERS: return 50;
        case EK_ZOMBIE: return 45;
        case EK_WHITE_TLSM: return 40;
        case EK_RED_WRM: case EK_BLUE_WRM: return 32;
        case EK_RED_VIRUS: case EK_PURPLE_VIRUS: return 30;
        default: return 20;
    }
}

// Forward declaration for cross-wave anonymous enemy-archetype chance node
static double eval_anonymous_next_wave_chance(const BattleState& post_clear_clean, const ScenarioContext& ctx,
                                              int& nodes_acc, const EvalWeights& ew,
                                              int rollout_depth = 1, int rollout_beam = 4, int num_threads = 1);

// Fast bounded deterministic continuation value inside one determinized world
static double rollout_world_pareto(const BattleState& root, const ScenarioContext& ctx,
                                   int depth, int beam, int& nodes_acc,
                                   const EvalWeights& ew,
                                   int root_wave_idx = -1, bool use_enemy_chance = false) {
    if (root.terminal || depth <= 0) return public_value(root, ew);
    if (root_wave_idx >= 0 && root.wave_idx > root_wave_idx) {
        BattleState clean = root;
        std::memset(clean.enemy, 0, sizeof(clean.enemy));
        return use_enemy_chance ? eval_anonymous_next_wave_chance(clean, ctx, nodes_acc, ew) : public_value(clean, ew);
    }
    std::vector<FrontierNode> frontier;
    frontier.reserve(beam);
    FrontierNode fn{};
    fn.st = root;
    fn.root_idx = 0;
    fn.last_por = 0;
    fn.last_move_src = -1;
    fn.val = public_value(root, ew);
    frontier.push_back(fn);

    const bool use_horizon = (root.wave_idx < 10);
    double best_v = fn.val;
    bool has_clear = false;
    double best_clear = VAL_MIN;
    std::unordered_set<uint64_t> visited;
    visited.reserve(256);
    visited.insert(public_canonical_hash(root, true));

    for (int d = 0; d < depth && !frontier.empty(); ++d) {
        std::vector<FrontierNode> nxt;
        nxt.reserve(frontier.size() * 6);
        bool any_dead_layer = false;
        bool any_dup_layer = false;
        for (size_t fi = 0; fi < frontier.size(); ++fi) {
            const auto& cur = frontier[fi];
            FilteredAction acts[MAX_LEGAL_ACTIONS];
            int an = filter_actions(cur.st, ctx, acts, true, true, true, cur.last_por, cur.last_move_src, true, true);
            for (int i = 0; i < an; ++i) {
                BattleState ch;
                uint64_t dseed = cur.st.rng_state + 4099ULL * static_cast<uint64_t>(d + 1) + 1009ULL * static_cast<uint64_t>(fi) + 131ULL * static_cast<uint64_t>(i);
                if (!step_action_zero_leak(cur.st, ctx, acts[i].act, dseed, ew, ch, nodes_acc, root_wave_idx)) continue;
                if (ch.terminal) {
                    if (use_horizon) {
                        if (ch.result == 1) return VAL_MAX;
                        any_dead_layer = true;
                    } else {
                        double tv = public_value(ch, ew);
                        if (tv > best_v) best_v = tv;
                    }
                    continue;
                }
                if (root_wave_idx >= 0 && ch.wave_idx > root_wave_idx) {
                    // Wave cleared: score purely from public post-wave player state (erase next-wave enemy board!)
                    BattleState clean = ch;
                    std::memset(clean.enemy, 0, sizeof(clean.enemy));
                    double wv = use_enemy_chance ? eval_anonymous_next_wave_chance(clean, ctx, nodes_acc, ew) : public_value(clean, ew);
                    if (use_horizon) {
                        if (!has_clear || wv > best_clear) { best_clear = wv; has_clear = true; }
                    } else if (wv > best_v) {
                        best_v = wv;
                    }
                    continue;
                }
                uint64_t hk = public_canonical_hash(ch, true);
                if (!visited.insert(hk).second) {
                    any_dup_layer = true;
                    continue;
                }
                FrontierNode child{};
                child.st = ch;
                child.last_por = acts[i].next_por_key;
                child.last_move_src = (acts[i].act.type == ACT_MOVE_PROGRAM) ? static_cast<int>(acts[i].act.b * BOARD_COLS + acts[i].act.c) : -1;
                child.val = public_value(ch, ew);
                if (!use_horizon && child.val > best_v) best_v = child.val;
                nxt.push_back(child);
            }
        }
        if (use_horizon && nxt.empty()) {
            if (has_clear) return best_clear;
            double best_f = VAL_MIN;
            for (const auto& n : frontier) {
                if (n.val > best_f) best_f = n.val;
            }
            if (any_dup_layer) return best_f;
            if (any_dead_layer) {
                return (d == 0) ? VAL_MIN : std::max(NONTERM_VAL_MIN, best_f + ew.dead_leaf_penalty);
            }
            return best_f;
        }
        if (nxt.size() > 1) {
            pareto_prune_vec(nxt, false);
            if (static_cast<int>(nxt.size()) > beam) {
                std::partial_sort(nxt.begin(), nxt.begin() + beam, nxt.end(),
                                  [](const FrontierNode& a, const FrontierNode& b) { return a.val > b.val; });
                nxt.resize(beam);
            }
        }
        frontier.swap(nxt);
    }
    if (use_horizon) {
        double best_f = VAL_MIN;
        for (const auto& n : frontier) {
            if (n.val > best_f) best_f = n.val;
        }
        return has_clear ? std::max(best_clear, best_f) : best_f;
    }
    return best_v;
}

// Compliant zero-leakage cross-wave anonymous enemy/boss archetype chance node:
// NEVER reads ctx.waves[wave_idx + 1]! Instead expands BOTH:
//   - Average / typical A4 compositions (3 archetypes, weighted mean)
//   - CVaR tail-risk A4 compositions (3 lethal high-risk archetypes, risk-averse CVaR)
//   - Or public Sector Bosses (2 branches on W8/W15/W21)
// Scales rollout depth dynamically with spare compute and runs OpenMP-parallel when rollout_depth >= 2!
static double eval_anonymous_next_wave_chance(const BattleState& post_clear_clean, const ScenarioContext& ctx,
                                              int& nodes_acc, const EvalWeights& ew,
                                              int rollout_depth, int rollout_beam, int num_threads) {
    int next_w = static_cast<int>(post_clear_clean.wave_idx);
    // Boss waves: legacy 21-wave layout W8/W15/W21 (idx 7/14/20) and native
    // 25-wave layout (section0 + 3 Navigation selectors + 3 stages):
    // stage Boss indices 9 / 17 / 24.
    bool is_boss_next = (ctx.wave_count == 21 && (next_w == 7 || next_w == 14 || next_w == 20)) ||
                        (ctx.wave_count == 25 && (next_w == 9 || next_w == 17 || next_w == 24));
    const uint64_t base_h = public_canonical_hash(post_clear_clean, false);
    const int r_depth = std::max(1, rollout_depth);
    const int r_beam = std::max(4, rollout_beam);

    auto spawn_anon = [&](BattleState& s, uint16_t kind, int r, int c, int16_t fb_atk, int16_t fb_hp, int16_t fb_cd, bool is_boss) {
        uint16_t tid = (kind < 128) ? ctx.kind_to_template[kind] : 0;
        if (tid != 0 && tid < ctx.template_count) {
            const EnemyTemplate& t = ctx.templates[tid];
            int16_t cd = t.default_cd;
            if (cd >= 0) cd = static_cast<int16_t>(std::max(0, static_cast<int>(cd) - static_cast<int>(s.alert_level) * ctx.alert_cd_red_per_level));
            s.enemy[r][c] = make_enemy_unit(ctx, tid, cd);
        } else {
            Unit u{};
            u.id = 1;
            u.kind = kind;
            u.atk = u.base_atk = fb_atk;
            u.hp = u.max_hp = fb_hp;
            u.cd = u.cd_after = static_cast<int16_t>(std::max(0, static_cast<int>(fb_cd) - static_cast<int>(s.alert_level) * ctx.alert_cd_red_per_level));
            u.attack_hits = 1;
            if (is_boss) u.flags |= UF_IS_BOSS | UF_HAS_MANUAL;
            s.enemy[r][c] = u;
        }
    };

    double e_blend = ew.enemy_chance_blend;
    // Detect the current stage's end Boss from public boss-flag metadata.  The
    // Boss room's positions and types are public in-game, including when the
    // immediately following public wave is the CorruptedBit waystone (the
    // "second wave before the Boss" must still see the public Boss room).
    auto wave_has_public_boss = [&](int wi) -> bool {
        if (wi < 0 || wi >= ctx.wave_count) return false;
        const WaveSpec& ws = ctx.waves[wi];
        for (int si = 0; si < ws.spawn_count; ++si) {
            uint16_t tid = ws.spawns[si].template_id;
            if (tid < ctx.template_count && (ctx.templates[tid].flags & UF_IS_BOSS)) return true;
        }
        return false;
    };
    auto wave_is_waystone = [&](int wi) -> bool {
        if (wi < 0 || wi >= ctx.wave_count) return false;
        const WaveSpec& ws = ctx.waves[wi];
        if (ws.spawn_count <= 0) return false;
        for (int si = 0; si < ws.spawn_count; ++si) {
            uint16_t tid = ws.spawns[si].template_id;
            if (tid >= ctx.template_count || ctx.templates[tid].kind != EK_CORRUPTED_BIT) return false;
        }
        return true;
    };
    bool has_public_boss_wave = false;
    bool boss_after_waystone = false;
    int public_boss_w = next_w;
    if (!ctx.strict_no_future_map && next_w >= 0 && next_w < ctx.wave_count) {
        if (wave_has_public_boss(next_w)) {
            has_public_boss_wave = true;
        } else if (wave_is_waystone(next_w) && wave_has_public_boss(next_w + 1)) {
            has_public_boss_wave = true;
            public_boss_w = next_w + 1;
            boss_after_waystone = true;
        }
    }
    auto wave_is_navigation = [&](int wi) -> bool {
        if (wi < 0 || wi >= ctx.wave_count) return false;
        const WaveSpec& ws = ctx.waves[wi];
        if (ws.spawn_count <= 0) return false;
        for (int si = 0; si < ws.spawn_count; ++si) {
            uint16_t tid = ws.spawns[si].template_id;
            if (tid >= ctx.template_count || ctx.templates[tid].kind != EK_NAVIGATION) return false;
        }
        return true;
    };
    if (!ctx.strict_no_future_map && next_w >= 0 && next_w < ctx.wave_count &&
        wave_is_navigation(next_w)) {
        // Public route-selector wave: its appearance clears Alert; selecting a
        // route is one action (Alert 1, Navigation countdown 6 -> 5).  The
        // route options for a future stage remain hidden (placeholder).
        const int bm = (r_depth >= 2 && num_threads > 1) ? std::min(4, num_threads) : 2;
        const int bd = std::max(4, r_depth + 2);
        double scores[4] = {VAL_MIN, VAL_MIN, VAL_MIN, VAL_MIN};
        double weights[4] = {};
        int par_nodes = 0;
        #pragma omp parallel for num_threads(bm) reduction(+:par_nodes) if(num_threads > 1 && r_depth >= 2)
        for (int i = 0; i < bm; ++i) {
            BattleState w = clone_and_scrub(post_clear_clean, base_h ^ (0x6A09e667f3bcc909ULL + 1019ULL * static_cast<uint64_t>(i)), 0);
            std::memset(w.enemy, 0, sizeof(w.enemy));
            w.wave_idx = static_cast<int16_t>(next_w);
            start_wave(w, ctx, next_w);
            int sn = 0;
            // The route-selector Navigation card is not the end of the
            // future: continue into the (hidden-route, placeholder) stage so
            // section0 can value hand/card draw before the stage.
            scores[i] = rollout_world_pareto(w, ctx, bd, std::max(6, r_beam), sn, ew, -1, false);
            weights[i] = 1.0 / static_cast<double>(bm);
            par_nodes += sn;
        }
        nodes_acc += par_nodes;
        double avg_sc = 0.0;
        for (int i = 0; i < bm; ++i) avg_sc += weights[i] * scores[i];
        double cvar_sc = aggregate_risk_averse_cpp(scores, weights, bm, ew.cvar_alpha, ew.cvar_weight, std::max(0.0, ew.cvar_std_weight - 0.05));
        // The route selector clears Alert on appearance.
        BattleState post_alert_clear = post_clear_clean;
        post_alert_clear.alert_val = 0;
        post_alert_clear.alert_level = 0;
        post_alert_clear.alert_warning = 0;
        post_alert_clear.alert_penalties_taken = 0;
        return (1.0 - e_blend) * public_value(post_alert_clear, ew) + e_blend * (0.45 * avg_sc + 0.55 * cvar_sc);
    }
    if (has_public_boss_wave && boss_after_waystone) {
        // The current stage's public Boss sits one wave behind the public
        // CorruptedBit waystone.  Play the public waystone wave (which clears
        // Alert) and allow the rollout to reach the exact public Boss wave.
        const int bm = (r_depth >= 2 && num_threads > 1) ? std::min(4, num_threads) : 2;
        const int bd = std::max(3, r_depth + 1);
        double scores[4] = {VAL_MIN, VAL_MIN, VAL_MIN, VAL_MIN};
        double weights[4] = {};
        int par_nodes = 0;
        #pragma omp parallel for num_threads(bm) reduction(+:par_nodes) if(num_threads > 1 && r_depth >= 2)
        for (int i = 0; i < bm; ++i) {
            BattleState w = clone_and_scrub(post_clear_clean, base_h ^ (0x5A17c0de9e3779b9ULL + 1013ULL * static_cast<uint64_t>(i)), 0);
            std::memset(w.enemy, 0, sizeof(w.enemy));
            w.wave_idx = static_cast<int16_t>(next_w);
            start_wave(w, ctx, next_w);
            int sn = 0;
            scores[i] = rollout_world_pareto(w, ctx, bd, std::max(6, r_beam), sn, ew, public_boss_w, false);
            weights[i] = 1.0 / static_cast<double>(bm);
            par_nodes += sn;
        }
        nodes_acc += par_nodes;
        double avg_sc = 0.0;
        for (int i = 0; i < bm; ++i) avg_sc += weights[i] * scores[i];
        double cvar_sc = aggregate_risk_averse_cpp(scores, weights, bm, ew.cvar_alpha, ew.cvar_weight, std::max(0.0, ew.cvar_std_weight - 0.05));
        return (1.0 - e_blend) * public_value(post_clear_clean, ew) + e_blend * (0.45 * avg_sc + 0.55 * cvar_sc);
    }
    if (is_boss_next || has_public_boss_wave) {
        if (has_public_boss_wave) {
            // Exact public Boss wave: simulate M scrubbed worlds against the exact public Boss!
            const int bm = (r_depth >= 2 && num_threads > 1) ? std::min(4, num_threads) : 2;
            const int bd = std::max(2, r_depth);
            double scores[4] = {VAL_MIN, VAL_MIN, VAL_MIN, VAL_MIN};
            double weights[4] = {};
            int par_nodes = 0;
            #pragma omp parallel for num_threads(bm) reduction(+:par_nodes) if(num_threads > 1 && r_depth >= 2)
            for (int i = 0; i < bm; ++i) {
                BattleState w = clone_and_scrub(post_clear_clean, base_h ^ (0x517cc1b727220a95ULL + 1009ULL * static_cast<uint64_t>(i)), 0);
                const WaveSpec& ws = ctx.waves[next_w];
                for (int si = 0; si < ws.spawn_count; ++si) {
                    const SpawnSpec& sp = ws.spawns[si];
                    if (sp.row >= 0 && sp.row < BOARD_ROWS && sp.col >= 0 && sp.col < BOARD_COLS && sp.template_id < ctx.template_count) {
                        int16_t cd = (sp.cd_override != -2) ? sp.cd_override : ctx.templates[sp.template_id].default_cd;
                        if (cd >= 0) cd = static_cast<int16_t>(std::max(0, static_cast<int>(cd) - static_cast<int>(w.alert_level) * ctx.alert_cd_red_per_level));
                        w.enemy[sp.row][sp.col] = make_enemy_unit(ctx, sp.template_id, cd);
                    }
                }
                int sn = 0;
                scores[i] = rollout_world_pareto(w, ctx, bd, std::max(6, r_beam), sn, ew, next_w, false);
                weights[i] = 1.0 / static_cast<double>(bm);
                par_nodes += sn;
            }
            nodes_acc += par_nodes;
            double avg_sc = 0.0;
            for (int i = 0; i < bm; ++i) avg_sc += weights[i] * scores[i];
            double cvar_sc = aggregate_risk_averse_cpp(scores, weights, bm, ew.cvar_alpha, ew.cvar_weight, std::max(0.0, ew.cvar_std_weight - 0.05));
            return (1.0 - e_blend) * public_value(post_clear_clean, ew) + e_blend * (0.45 * avg_sc + 0.55 * cvar_sc);
        }
        uint16_t b0 = EK_PERSEPHONE, b1 = EK_LORADO;
        if (next_w == 14 || next_w == 17) { b0 = EK_GRIFFIN; b1 = EK_AMATERASU; }
        else if (next_w >= 20) { b0 = EK_TSUKUYOMI; b1 = EK_DECIMA; }
        uint16_t bosses[2] = {b0, b1};
        // Hidden Boss multi-world: every possible Boss is simulated across
        // several independently scrubbed draw/deck worlds, then combined with
        // the same average+CVaR rule as the exact public-Boss branch.
        const int hbm = (r_depth >= 2 && num_threads > 1) ? std::min(4, num_threads) : 2;
        const int hn = 2 * hbm;
        double scores[8] = {VAL_MIN, VAL_MIN, VAL_MIN, VAL_MIN, VAL_MIN, VAL_MIN, VAL_MIN, VAL_MIN};
        double weights[8] = {};
        int par_nodes = 0;
        #pragma omp parallel for num_threads(std::min(hn, std::max(1, num_threads))) reduction(+:par_nodes) if(num_threads > 1 && r_depth >= 2)
        for (int i = 0; i < hn; ++i) {
            int bi = i % 2;
            BattleState w = clone_and_scrub(post_clear_clean, base_h ^ (0x517cc1b727220a95ULL + 1009ULL * static_cast<uint64_t>(i)), 0);
            spawn_anon(w, bosses[bi], 0, 2, 4, 24, 3, true);
            int sn = 0;
            scores[i] = rollout_world_pareto(w, ctx, r_depth, r_beam, sn, ew, -1, false);
            weights[i] = 0.5 / static_cast<double>(hbm);
            par_nodes += sn;
        }
        nodes_acc += par_nodes;
        double avg_sc = 0.0;
        for (int i = 0; i < hn; ++i) avg_sc += weights[i] * scores[i];
        double cvar_sc = aggregate_risk_averse_cpp(scores, weights, hn, ew.cvar_alpha, ew.cvar_weight, std::max(0.0, ew.cvar_std_weight - 0.05));
        return (1.0 - e_blend) * public_value(post_clear_clean, ew) + e_blend * (0.45 * avg_sc + 0.55 * cvar_sc);
    }

    // Public next-wave positions + visible route-pool sampling.  The positions
    // and the chosen route option's enemy pools are public; the normal enemy
    // identities are not.  All random numbers here use fixed constants and are
    // independent of the map seed / step seed / state hash.
    {
        const bool native25 = (ctx.wave_count == 25);
        auto stage_of = [native25](int w) {
            if (native25) {
                if (w <= 0) return -1;
                if (w <= 9) return 0;
                if (w <= 17) return 1;
                return 2;
            }
            return w < 8 ? 0 : (w < 15 ? 1 : 2);
        };
        int stage_start =
            (ctx.wave_count == 25) ? (next_w <= 9 ? 2 : (next_w <= 17 ? 11 : 19))
                                   : (next_w < 8 ? 0 : (next_w < 15 ? 8 : 15));
        bool same_stage = next_w > 0 && stage_of(next_w - 1) == stage_of(next_w);
        bool has_pools = ctx.future_pool_n[0] || ctx.future_pool_n[1] || ctx.future_pool_n[2];
        if (ctx.use_next_wave_positions && !ctx.strict_no_future_map && same_stage &&
            has_pools && next_w < ctx.wave_count && ctx.waves[next_w].spawn_count > 0) {
            static const double tier_weights[3][3] = {
                {0.65, 0.27, 0.08}, {0.50, 0.30, 0.20}, {0.48, 0.22, 0.30}
            };
            int cycle = (next_w - stage_start) % 3;
            const double* tw = tier_weights[cycle];
            auto next_u64 = [](uint64_t& s) -> uint64_t {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
            };
            uint64_t type_rng = 0x9E3779B97F4A7C15ULL;  // fixed, seed-independent
            double scores[6];
            int par_nodes = 0;
            const int spawn_n = ctx.waves[next_w].spawn_count;
            auto sample_route_kind = [&]() -> uint16_t {
                double u = static_cast<double>(next_u64(type_rng) & 0xFFFFFFULL) / 16777216.0;
                int tier = (u < tw[0]) ? 0 : ((u < tw[0] + tw[1]) ? 1 : 2);
                if (ctx.future_pool_n[tier] == 0) {
                    for (int t = 0; t < 3; ++t) if (ctx.future_pool_n[t] > 0) { tier = t; break; }
                }
                int n = ctx.future_pool_n[tier];
                if (n <= 0) return uint16_t(0);
                return ctx.future_pool_kinds[tier][next_u64(type_rng) % static_cast<uint64_t>(n)];
            };
            // Worlds 0..2: random route-pool draws, full public next-wave positions.
            for (int a = 0; a < 3; ++a) {
                uint64_t ws = 0xD1B54A32D192ED03ULL ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(a + 1));
                BattleState w = clone_and_scrub(post_clear_clean, ws, 0);
                for (int si = 0; si < spawn_n; ++si) {
                    const SpawnSpec& sp = ctx.waves[next_w].spawns[si];
                    if (sp.row < 0 || sp.row >= BOARD_ROWS || sp.col < 0 || sp.col >= BOARD_COLS) continue;
                    uint16_t kind = sample_route_kind();
                    if (kind == 0) continue;
                    spawn_anon(w, kind, sp.row, sp.col, 2, 3, 2, false);
                }
                int sn = 0;
                scores[a] = rollout_world_pareto(w, ctx, r_depth, r_beam, sn, ew, -1, false);
                par_nodes += sn;
            }
            // Worlds 3..5: high-risk tail rebuilt from the CURRENT stage's
            // selected route-option pools only (A4-valid).  Unique pool kinds
            // are ordered by danger; the three tail worlds use the top 2/3/4
            // dangerous targets.  Fewer positions => keep the top-danger units.
            uint16_t hr_kinds[48];
            int hr_n = 0;
            for (int tier = 0; tier < 3; ++tier) {
                for (int i = 0; i < ctx.future_pool_n[tier]; ++i) {
                    uint16_t k = ctx.future_pool_kinds[tier][i];
                    bool seen = false;
                    for (int j = 0; j < hr_n; ++j) if (hr_kinds[j] == k) { seen = true; break; }
                    if (!seen && hr_n < 48) hr_kinds[hr_n++] = k;
                }
            }
            for (int i = 1; i < hr_n; ++i) {
                uint16_t key = hr_kinds[i];
                int key_p = high_risk_priority(key);
                int j = i - 1;
                while (j >= 0 && high_risk_priority(hr_kinds[j]) < key_p) {
                    hr_kinds[j + 1] = hr_kinds[j];
                    --j;
                }
                hr_kinds[j + 1] = key;
            }
            for (int a = 0; a < 3; ++a) {
                uint64_t ws = 0xD1B54A32D192ED03ULL ^ (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(a + 4));
                BattleState w = clone_and_scrub(post_clear_clean, ws, 0);
                const int want = 2 + a;
                const int take = std::min(spawn_n, std::min(want, hr_n));
                for (int i = 0; i < take; ++i) {
                    const SpawnSpec& sp = ctx.waves[next_w].spawns[i];
                    if (sp.row < 0 || sp.row >= BOARD_ROWS || sp.col < 0 || sp.col >= BOARD_COLS) continue;
                    spawn_anon(w, hr_kinds[i], sp.row, sp.col, 2, 3, 2, false);
                }
                int sn = 0;
                scores[a + 3] = rollout_world_pareto(w, ctx, r_depth, r_beam, sn, ew, -1, false);
                par_nodes += sn;
            }
            nodes_acc += par_nodes;
            const double avg_w[3] = {0.40, 0.35, 0.25};
            const double cvar_w[3] = {0.40, 0.30, 0.30};
            const double all_w[6] = {0.20, 0.175, 0.125, 0.20, 0.15, 0.15};
            double avg_sc = avg_w[0] * scores[0] + avg_w[1] * scores[1] + avg_w[2] * scores[2];
            double tail_cvar = aggregate_risk_averse_cpp(scores + 3, cvar_w, 3, ew.cvar_alpha, ew.cvar_weight, std::max(0.0, ew.cvar_std_weight - 0.05));
            double all_cvar = aggregate_risk_averse_cpp(scores, all_w, 6, ew.cvar_alpha, ew.cvar_weight, std::max(0.0, ew.cvar_std_weight - 0.05));
            double comb_next = 0.45 * avg_sc + 0.30 * all_cvar + 0.25 * tail_cvar;
            return (1.0 - e_blend) * public_value(post_clear_clean, ew) + e_blend * comb_next;
        }
    }

    // Normal next wave: Sector-scaled 6 anonymous A4 compositions = 3 Average/Typical + 3 CVaR Tail-Risk
    // (100% public Sector structure — NEVER reads ctx.waves[wave_idx + 1]!)
    const int sector = (ctx.wave_count == 25)
        ? (next_w <= 9 ? 1 : (next_w <= 17 ? 2 : 3))
        : ((next_w < 7) ? 1 : ((next_w < 14) ? 2 : 3));
    double scores[6] = {};
    const double avg_w[3] = {0.40, 0.35, 0.25};
    const double cvar_w[3] = {0.40, 0.30, 0.30};
    const double all_w[6] = {0.20, 0.175, 0.125, 0.20, 0.15, 0.15};
    int par_nodes = 0;
    #pragma omp parallel for num_threads(std::min(6, std::max(1, num_threads))) reduction(+:par_nodes) if(num_threads > 1 && r_depth >= 2)
    for (int a = 0; a < 6; ++a) {
        BattleState w = clone_and_scrub(post_clear_clean, base_h ^ (0x9e3779b97f4a7c15ULL + 7919ULL * static_cast<uint64_t>(a)), 0);
        if (sector == 1) {  // A4 group 4 only
            if (a == 0) {  // A4 AVG 1: early worm pair
                spawn_anon(w, EK_BLUE_WRM, 1, 1, 2, 3, 2, false);
                spawn_anon(w, EK_RED_WRM, 1, 3, 2, 3, 2, false);
            } else if (a == 1) {  // A4 AVG 2: early virus pair
                spawn_anon(w, EK_BLUE_VIRUS, 1, 1, 2, 3, 2, false);
                spawn_anon(w, EK_BLACK_VIRUS, 1, 3, 2, 3, 2, false);
            } else if (a == 2) {  // A4 AVG 3: guardian + virus spread
                spawn_anon(w, EK_GUARDIAN, 0, 2, 2, 5, 3, false);
                spawn_anon(w, EK_BLUE_VIRUS, 1, 1, 2, 3, 2, false);
                spawn_anon(w, EK_BLACK_VIRUS, 1, 3, 2, 3, 2, false);
            } else if (a == 3) {  // A4 CVaR 1: ghost + pathogen
                spawn_anon(w, EK_RED_GHST, 0, 2, 2, 3, 2, false);
                spawn_anon(w, EK_PATHOGEN, 1, 2, 2, 5, 2, false);
            } else if (a == 4) {  // A4 CVaR 2: railgun + blue virus
                spawn_anon(w, EK_RAILGUN, 1, 1, 3, 4, 2, false);
                spawn_anon(w, EK_BLUE_VIRUS, 1, 3, 2, 3, 2, false);
            } else {  // A4 CVaR 3: disruption pressure
                spawn_anon(w, EK_DISRUPTOR, 1, 1, 2, 4, 2, false);
                spawn_anon(w, EK_BLACK_VIRUS, 1, 2, 2, 3, 2, false);
                spawn_anon(w, EK_DAGGERS, 1, 3, 2, 3, 2, false);
            }
        } else if (sector == 2) {  // A4 group 5 only
            if (a == 0) {  // A4 AVG 1: balanced front+back
                spawn_anon(w, EK_PREDATOR, 1, 1, 3, 5, 2, false);
                spawn_anon(w, EK_BLUE_VIRUS, 1, 3, 2, 3, 2, false);
                spawn_anon(w, EK_BLACK_VIRUS, 0, 2, 2, 3, 2, false);
            } else if (a == 1) {  // A4 AVG 2: mid virus mix
                spawn_anon(w, EK_BLUE_VIRUS, 1, 1, 2, 3, 2, false);
                spawn_anon(w, EK_BLACK_VIRUS, 1, 3, 2, 3, 2, false);
                spawn_anon(w, EK_DISRUPTOR, 0, 2, 2, 4, 2, false);
            } else if (a == 2) {  // A4 AVG 3: mid strike pair
                spawn_anon(w, EK_PREDATOR, 1, 0, 3, 5, 2, false);
                spawn_anon(w, EK_INTERCEPTOR, 1, 4, 2, 3, 2, false);
            } else if (a == 3) {  // A4 CVaR 1: pathogen + guillotine
                spawn_anon(w, EK_PATHOGEN, 1, 2, 2, 5, 2, false);
                spawn_anon(w, EK_GUILLOTINE, 0, 1, 5, 8, 5, false);
            } else if (a == 4) {  // A4 CVaR 2: disruption + virus
                spawn_anon(w, EK_BLACK_VIRUS, 1, 1, 2, 3, 2, false);
                spawn_anon(w, EK_DISRUPTOR, 1, 2, 2, 4, 2, false);
                spawn_anon(w, EK_PREDATOR, 0, 2, 3, 5, 2, false);
            } else {  // A4 CVaR 3: strike + trance + guillotine
                spawn_anon(w, EK_PREDATOR, 1, 1, 3, 5, 2, false);
                spawn_anon(w, EK_INTERCEPTOR, 1, 2, 2, 3, 2, false);
                spawn_anon(w, EK_TRANCE, 0, 2, 3, 5, 2, false);
                spawn_anon(w, EK_GUILLOTINE, 0, 3, 5, 8, 5, false);
            }
        } else {  // A4 group 6 only
            if (a == 0) {  // A4 AVG 1: heavy front+back
                spawn_anon(w, EK_PREDATOR, 1, 1, 3, 5, 2, false);
                spawn_anon(w, EK_INTERCEPTOR, 1, 3, 2, 3, 2, false);
                spawn_anon(w, EK_ZOMBIE, 0, 2, 2, 3, 2, false);
            } else if (a == 1) {  // A4 AVG 2: late virus + observer
                spawn_anon(w, EK_BLACK_VIRUS, 1, 1, 2, 3, 2, false);
                spawn_anon(w, EK_VENOM, 1, 2, 2, 4, 2, false);
                spawn_anon(w, EK_OBSERVER, 0, 3, 2, 5, 2, false);
            } else if (a == 2) {  // A4 AVG 3: late AoE + burst
                spawn_anon(w, EK_PATHOGEN, 1, 2, 2, 5, 2, false);
                spawn_anon(w, EK_TRANCE, 1, 0, 3, 5, 2, false);
                spawn_anon(w, EK_VENOM, 0, 4, 2, 4, 2, false);
            } else if (a == 3) {  // A4 CVaR 1: king-killer AoE storm
                spawn_anon(w, EK_PATHOGEN, 1, 2, 2, 5, 2, false);
                spawn_anon(w, EK_VENOM, 0, 1, 2, 4, 2, false);
                spawn_anon(w, EK_OBSERVER, 0, 3, 2, 5, 2, false);
            } else if (a == 4) {  // A4 CVaR 2: silence + disruption swarm
                spawn_anon(w, EK_BLACK_VIRUS, 1, 1, 2, 3, 2, false);
                spawn_anon(w, EK_OBSERVER, 0, 2, 2, 5, 2, false);
                spawn_anon(w, EK_DISRUPTOR, 1, 3, 2, 4, 2, false);
                spawn_anon(w, EK_VENOM, 0, 4, 2, 4, 2, false);
            } else {  // A4 CVaR 3: heavy strike + trance/observer
                spawn_anon(w, EK_PREDATOR, 1, 1, 3, 5, 2, false);
                spawn_anon(w, EK_INTERCEPTOR, 1, 2, 2, 3, 2, false);
                spawn_anon(w, EK_TRANCE, 0, 2, 3, 5, 2, false);
                spawn_anon(w, EK_OBSERVER, 0, 3, 2, 5, 2, false);
            }
        }
        int sn = 0;
        scores[a] = rollout_world_pareto(w, ctx, r_depth, r_beam, sn, ew, -1, false);
        par_nodes += sn;
    }
    nodes_acc += par_nodes;

    double avg_sc = avg_w[0] * scores[0] + avg_w[1] * scores[1] + avg_w[2] * scores[2];
    double tail_cvar = aggregate_risk_averse_cpp(scores + 3, cvar_w, 3, ew.cvar_alpha, ew.cvar_weight, std::max(0.0, ew.cvar_std_weight - 0.05));
    double all_cvar = aggregate_risk_averse_cpp(scores, all_w, 6, ew.cvar_alpha, ew.cvar_weight, std::max(0.0, ew.cvar_std_weight - 0.05));
    double comb_next = 0.45 * avg_sc + 0.30 * all_cvar + 0.25 * tail_cvar;
    return (1.0 - e_blend) * public_value(post_clear_clean, ew) + e_blend * comb_next;
}

static SearchOutcome search_best_action(const BattleState& root, const ScenarioContext& ctx,
                                        const SearchConfig& cfg, uint64_t step_seed,
                                        std::vector<FrontierNode>* out_frontier = nullptr) {
    SearchOutcome out{};
    out.best_score = VAL_MIN;
    const EvalWeights& ew = cfg.use_custom_weights ? cfg.weights : default_eval_weights();

    FilteredAction root_acts[MAX_LEGAL_ACTIONS];
    int ran = filter_actions(root, ctx, root_acts, cfg.use_symmetry != 0, cfg.use_por != 0, cfg.use_unreach != 0,
                             0, -1, true, true, cfg.use_general_symmetry != 0);
    if (ran == 0) {
        Action raw[MAX_LEGAL_ACTIONS];
        int rn = gen_legal_actions(root, ctx, raw, true);
        if (rn > 0) out.best_action = raw[0];
        return out;
    }

    // Strict whitelist safe-draw dominance (native A4):
    //   Only triggers when ALL live enemies are passive caches/navigation/waystones
    //   (EK_CRYPT_CACHE / EK_NAVIGATION / EK_CORRUPTED_BIT — NEVER Miasma, Amaterasu, or Black.virus!),
    //   countdown >= min_cd, and Alert has safe margin.
    //   In that window, time suppression (and Alert accumulation if next wave clears Alert)
    //   is relaxed, and ONLY attacks that would prematurely end the wave while draws/setup remain
    //   are pruned.
    int root_safe_turns = 0;
    bool root_safe_draw = false;
    int root_safe_alert_clear_type = 0; // 1 = Navigation (Alert->1), 2 = CorruptedBit (Alert->0)
    double root_safe_time_scale = 1.0;
    const int next_wave_clear_type = wave_clears_alert_on_entry(ctx, static_cast<int>(root.wave_idx) + 1);
    if (cfg.safe_draw_dominance != 0) {
        int enemy_n = 0;
        bool all_passive_safe = true;
        int max_enemy_atk = 0;
        int min_enemy_cd = 999;
        for (int r = 0; r < BOARD_ROWS; ++r) {
            for (int c = 0; c < BOARD_COLS; ++c) {
                const Unit& e = root.enemy[r][c];
                if (e.id == 0) continue;
                enemy_n++;
                if (!is_safe_passive_cache_or_nav(e.kind)) all_passive_safe = false;
                if (e.atk > max_enemy_atk) max_enemy_atk = e.atk;
                if (e.cd >= 0 && e.cd < min_enemy_cd) min_enemy_cd = e.cd;
            }
        }
        const bool enemy_not_attacking =
            enemy_n > 0 && all_passive_safe &&
            max_enemy_atk <= cfg.safe_draw_max_enemy_atk &&
            min_enemy_cd >= cfg.safe_draw_min_cd;
        const int safe_turns = (enemy_n > 0 ? std::max(0, min_enemy_cd - 1) : 0);
        const bool alert_safe =
            (!root.alert_warning) &&
            (root.alert_val + safe_turns + cfg.safe_draw_alert_margin < ctx.alert_max);
        const bool draw_due =
            root.draw_cd <= safe_turns && root.hand_n < ctx.hand_limit && root.deck_n > 0;

        if (safe_turns > 0 && alert_safe && draw_due && enemy_not_attacking && next_wave_clear_type > 0) {
            root_safe_draw = true;
            root_safe_turns = safe_turns;
            root_safe_alert_clear_type = next_wave_clear_type;
            root_safe_time_scale = cfg.safe_draw_time_scale;

            if (cfg.safe_draw_prune_attack != 0) {
                bool can_draw_now = (root.draw_cd <= 0 && root.hand_n < ctx.hand_limit && root.deck_n > 0);
                bool can_play_card = false;
                for (int i = 0; i < ran; ++i) {
                    if (root_acts[i].act.type == ACT_PLAY_CARD) { can_play_card = true; break; }
                }
                if (can_draw_now || can_play_card) {
                    FilteredAction kept[MAX_LEGAL_ACTIONS];
                    int kn = 0;
                    for (int i = 0; i < ran; ++i) {
                        const uint8_t t = root_acts[i].act.type;
                        bool direct_attack =
                            t == ACT_NORMAL_ATTACK || t == ACT_EXECUTE_ROW ||
                            t == ACT_PLAY_CHECKMATE ||
                            (t == ACT_MANUAL_EFFECT && root_acts[i].act.b != 255);
                        bool premature_clear = false;
                        if (direct_attack) {
                            BattleState probe = root;
                            if (step_action(probe, ctx, root_acts[i].act, true) &&
                                (probe.wave_idx > root.wave_idx || count_enemy_units(probe) == 0)) {
                                premature_clear = true;
                            }
                        }
                        if (!premature_clear) kept[kn++] = root_acts[i];
                    }
                    if (kn > 0) {
                        for (int i = 0; i < kn; ++i) root_acts[i] = kept[i];
                        ran = kn;
                    }
                }
            }
        }
    }

    bool crisis = (cfg.enable_crisis_cvar != 0) && (cfg.always_cvar != 0 || is_crisis_state(root));
    out.used_crisis_cvar = crisis ? 1 : 0;
    const bool use_sleep = cfg.use_sleep_sets != 0 && cfg.use_por != 0;
    uint32_t root_keys[MAX_LEGAL_ACTIONS];
    int root_key_n = 0;
    if (use_sleep) {
        for (int i = 0; i < ran; ++i) {
            uint32_t k = root_acts[i].next_por_key;
            if (k != 0 && root_key_n < MAX_LEGAL_ACTIONS) root_keys[root_key_n++] = k;
        }
    }

    std::vector<FrontierNode> frontier;
    frontier.reserve(128);
    VisitedTable visited;
    visited.init(cfg.use_bitstate_hash != 0, cfg.bitstate_bits_log, cfg.node_cap * 2);
    const uint64_t root_hk = cfg.use_symmetry ? public_canonical_hash(root, true) : 0;
    if (cfg.use_symmetry) visited.insert(root_hk);
    // Explicit search tree.  Nodes are kept compact (no BattleState copy); the
    // frontier owns the state of nodes that can still be expanded.  Parent links
    // let later POR/nogood/backjump logic walk a failure path without resimulating.
    std::vector<SearchTreeNode> tree;
    tree.reserve(static_cast<size_t>(std::min(cfg.node_cap + 64, 262144)));
    SearchTreeNode root_node{};
    root_node.action = Action{ACT_NONE, 0, 0, 0};
    root_node.parent = -1;
    root_node.root_idx = -1;
    root_node.depth = 0;
    root_node.hk = root_hk;
    root_node.sleep_set = 0;
    root_node.val = public_value(root, ew);
    tree.push_back(root_node);

    int root_draw_idxs[8];
    int rdn = 0;
    double root_best[MAX_LEGAL_ACTIONS];
    uint8_t root_has[MAX_LEGAL_ACTIONS] = {};
    int root_total_leaves[MAX_LEGAL_ACTIONS] = {};
    int root_dead_leaves[MAX_LEGAL_ACTIONS] = {};
    double root_clear_raw[MAX_LEGAL_ACTIONS];
    uint8_t root_has_clear[MAX_LEGAL_ACTIONS] = {};
    BattleState root_best_clear[MAX_LEGAL_ACTIONS];
    for (int i = 0; i < ran; ++i) {
        root_best[i] = VAL_MIN;
        root_clear_raw[i] = VAL_MIN;
    }
    auto fill_root_values = [&]() {
        out.root_count = ran;
        for (int i = 0; i < ran; ++i) {
            out.root_actions[i] = root_acts[i].act;
            out.root_scores[i] = root_has[i] ? root_best[i] : VAL_MIN;
        }
    };
    int wave_stop = cfg.stop_at_wave_clear ? static_cast<int>(root.wave_idx) : -1;
    bool use_ech = (cfg.enable_enemy_chance_tree != 0);
    // Reserve 25% of node_cap for deep Average+CVaR / Public-Boss next-wave simulation when cross-wave is enabled
    const int bfs_node_cap = (use_ech && wave_stop >= 0 && cfg.node_cap >= 40000)
                                 ? (cfg.node_cap * 3 / 4)
                                 : cfg.node_cap;
    // Base time suppression is retained.  A safe lethal/draw window can be
    // exempted below (the "draw-then-attack strictly dominates direct attack"
    // case); everything else keeps the original suppression.
    auto time_penalty = [&](const BattleState& s, int depth_ply) -> double {
        int dt = std::max<int>(0, static_cast<int>(s.turn_idx) - static_cast<int>(root.turn_idx));
        double turn_part = 12.0 * static_cast<double>(dt);
        double depth_part = 1.5 * static_cast<double>(depth_ply);
        if (root_safe_draw && dt <= root_safe_turns) {
            // Safe window: only passive caches/navigation on field; relax time suppression.
            turn_part *= root_safe_time_scale;
            depth_part *= root_safe_time_scale;
            if (root_safe_alert_clear_type > 0 &&
                s.alert_penalties_taken == root.alert_penalties_taken) {
                // Alert will be reset by upcoming Navigation (to 1) or CorruptedBit (to 0).
                // Exempt instantaneous Alert penalty ONLY when no alert_penalty was taken!
                BattleState cleared = s;
                cleared.alert_val = (root_safe_alert_clear_type == 1) ? 1 : 0;
                cleared.alert_level = compute_alert_level(cleared.alert_val);
                cleared.alert_warning = 0;
                turn_part -= std::max(0.0, public_value(cleared, ew) - public_value(s, ew));
            }
        }
        return turn_part + depth_part;
    };

    // Layer 1 expansion: ALL root actions (including draw actions via zero-leakage conservative scrub)
    // enter the SAME deep BFS frontier so root draws NEVER suffer shorter horizon than PASS!
    // Root draws retain their exact stratified chance node; inside the safe
    // draw-dominance window we bypass Star1/merge-lowering (draw more is
    // strictly dominant), but the normal draw suppression is restored outside.
    for (int i = 0; i < ran; ++i) {
        if (is_draw_action(root, root_acts[i].act)) {
            if (rdn < 8) root_draw_idxs[rdn++] = i;
        }
        BattleState ch;
        uint64_t rseed = step_seed + 4099ULL + 131ULL * static_cast<uint64_t>(i);
        if (!step_action_zero_leak(root, ctx, root_acts[i].act, rseed, ew, ch, out.nodes_expanded, wave_stop)) continue;
        if (ch.terminal) {
            if (ch.result == 1) {
                out.best_action = root_acts[i].act;
                out.best_score = VAL_MAX;
                out.reached_depth = 1;
                return out;
            }
            root_dead_leaves[i]++;
            root_total_leaves[i]++;
            continue;
        }
        if (wave_stop >= 0 && ch.wave_idx > wave_stop) {
            BattleState clean = ch;
            std::memset(clean.enemy, 0, sizeof(clean.enemy));
            double raw_v = public_value(clean, ew) - time_penalty(clean, 1);
            if (!root_has_clear[i] || raw_v > root_clear_raw[i]) {
                root_clear_raw[i] = raw_v;
                root_best_clear[i] = clean;
                root_has_clear[i] = 1;
            }
            if (!use_ech && (!root_has[i] || raw_v > root_best[i])) { root_best[i] = raw_v; root_has[i] = 1; }
            root_total_leaves[i]++;
            continue;
        }
        uint64_t hk = 0;
        if (cfg.use_symmetry) {
            hk = public_canonical_hash(ch, true);
            if (!visited.insert(hk)) continue;
        }
        FrontierNode fn{};
        fn.st = ch;
        fn.root_idx = i;
        fn.last_por = use_sleep ? 0 : root_acts[i].next_por_key;
        fn.last_move_src = (root_acts[i].act.type == ACT_MOVE_PROGRAM) ? static_cast<int>(root_acts[i].act.b * BOARD_COLS + root_acts[i].act.c) : -1;
        fn.draws_crossed = 0;
        fn.val = public_value(ch, ew) - time_penalty(ch, 1);
        fn.sleep.n = 0;
        if (use_sleep) {
            uint32_t ak = root_acts[i].next_por_key;
            if (ak != 0) {
                for (int ki = 0; ki < root_key_n; ++ki) {
                    if (root_keys[ki] > ak) tree_sleep_push(fn.sleep, root_keys[ki]);
                }
            }
        }
        SearchTreeNode tn{};
        tn.action = root_acts[i].act;
        tn.parent = 0;
        tn.root_idx = i;
        tn.depth = 1;
        tn.hk = hk;
        tn.sleep_set = 0;
        tn.val = fn.val;
        fn.tree_id = static_cast<int>(tree.size());
        tree.push_back(tn);
        frontier.push_back(fn);
    }

    out.reached_depth = 1;
    const int depth_limit = (cfg.max_depth <= 0) ? 1000000 : cfg.max_depth;
    const int bfs_threads = std::max(1, std::min(cfg.num_threads, 16));

    struct PendingNode {
        FrontierNode fn;
        uint64_t hk;
        SearchTreeNode meta;
    };
    struct ClearCand {
        int root_idx;
        double raw_v;
        BattleState clean;
    };
    struct BfsThreadBuf {
        std::vector<PendingNode> nodes;
        std::vector<ClearCand> clears;
        double r_clear_raw[MAX_LEGAL_ACTIONS];
        uint8_t r_has_clear[MAX_LEGAL_ACTIONS];
        int r_dead[MAX_LEGAL_ACTIONS];
        int r_total[MAX_LEGAL_ACTIONS];
        int expanded;
        int win_root_idx;
        int win_fi;
    };
    std::vector<BfsThreadBuf> tbufs(static_cast<size_t>(bfs_threads));
    for (auto& tb : tbufs) {
        tb.nodes.reserve(256);
        tb.clears.reserve(16);
    }

    // Layers 2..depth_limit (0 = unlimited depth, bounded by bfs_node_cap / wave-clear / terminal)
    // All draw actions allowed (zero-leakage conservative 2-world scrub); OpenMP lock-free parallel!
    for (int d = 2; d <= depth_limit && !frontier.empty() && out.nodes_expanded < bfs_node_cap; ++d) {
        std::vector<FrontierNode> nxt;
        nxt.reserve(frontier.size() * 6);
        const int n_front = static_cast<int>(frontier.size());
        const int use_thr = (bfs_threads > 1 && n_front >= 12) ? std::min(bfs_threads, n_front) : 1;

        if (use_thr == 1) {
            for (int fi = 0; fi < n_front; ++fi) {
                if (out.nodes_expanded >= bfs_node_cap) break;
                const FrontierNode& cur = frontier[static_cast<size_t>(fi)];
                FilteredAction acts[MAX_LEGAL_ACTIONS];
                int an = filter_actions(cur.st, ctx, acts, cfg.use_symmetry != 0, cfg.use_por != 0, cfg.use_unreach != 0,
                                        use_sleep ? 0 : cur.last_por, cur.last_move_src, true, true,
                                        cfg.use_general_symmetry != 0);
                uint32_t all_keys[MAX_LEGAL_ACTIONS];
                int all_key_n = 0;
                if (use_sleep) {
                    for (int ki = 0; ki < an; ++ki) {
                        uint32_t k = acts[ki].next_por_key;
                        if (k != 0 && all_key_n < MAX_LEGAL_ACTIONS) all_keys[all_key_n++] = k;
                    }
                }
                for (int i = 0; i < an && out.nodes_expanded < bfs_node_cap; ++i) {
                    uint32_t ak = acts[i].next_por_key;
                    if (use_sleep && tree_sleep_has(cur.sleep, ak)) continue;
                    BattleState ch;
                    uint64_t dseed = step_seed + 4099ULL * static_cast<uint64_t>(d) + 1009ULL * static_cast<uint64_t>(fi) + 131ULL * static_cast<uint64_t>(i);
                    if (!step_action_zero_leak(cur.st, ctx, acts[i].act, dseed, ew, ch, out.nodes_expanded, wave_stop)) continue;
                    if (ch.terminal) {
                        if (ch.result == 1) {
                            out.best_action = root_acts[cur.root_idx].act;
                            out.best_score = VAL_MAX;
                            out.reached_depth = d;
                            return out;
                        }
                        root_dead_leaves[cur.root_idx]++;
                        root_total_leaves[cur.root_idx]++;
                        continue;
                    }
                    if (wave_stop >= 0 && ch.wave_idx > wave_stop) {
                        BattleState clean = ch;
                        std::memset(clean.enemy, 0, sizeof(clean.enemy));
                        double raw_v = public_value(clean, ew) - time_penalty(clean, d);
                        if (!root_has_clear[cur.root_idx] || raw_v > root_clear_raw[cur.root_idx]) {
                            root_clear_raw[cur.root_idx] = raw_v;
                            root_best_clear[cur.root_idx] = clean;
                            root_has_clear[cur.root_idx] = 1;
                        }
                        if (!use_ech && (!root_has[cur.root_idx] || raw_v > root_best[cur.root_idx])) {
                            root_best[cur.root_idx] = raw_v;
                            root_has[cur.root_idx] = 1;
                        }
                        root_total_leaves[cur.root_idx]++;
                        continue;
                    }
                    uint64_t hk = 0;
                    if (cfg.use_symmetry) {
                        hk = public_canonical_hash(ch, true);
                        if (!visited.insert(hk)) continue;
                    }
                    FrontierNode fn{};
                    fn.st = ch;
                    fn.root_idx = cur.root_idx;
                    fn.last_por = use_sleep ? 0 : ak;
                    fn.last_move_src = (acts[i].act.type == ACT_MOVE_PROGRAM) ? static_cast<int>(acts[i].act.b * BOARD_COLS + acts[i].act.c) : -1;
                    fn.val = public_value(ch, ew) - time_penalty(ch, d);
                    fn.sleep.n = 0;
                    if (use_sleep && ak != 0) {
                        fn.sleep = cur.sleep;
                        for (int ki = 0; ki < all_key_n; ++ki) {
                            if (all_keys[ki] > ak) tree_sleep_push(fn.sleep, all_keys[ki]);
                        }
                    }
                    SearchTreeNode tn{};
                    tn.action = acts[i].act;
                    tn.parent = cur.tree_id;
                    tn.root_idx = cur.root_idx;
                    tn.depth = d;
                    tn.hk = hk;
                    tn.sleep_set = 0;
                    tn.val = fn.val;
                    fn.tree_id = static_cast<int>(tree.size());
                    tree.push_back(tn);
                    nxt.push_back(fn);
                }
            }
        } else {
            const int rem_cap = std::max(1, bfs_node_cap - out.nodes_expanded);
            const int per_thr_cap = std::max(1, (rem_cap + use_thr - 1) / use_thr);

            for (int t = 0; t < use_thr; ++t) {
                auto& tb = tbufs[static_cast<size_t>(t)];
                tb.nodes.clear();
                tb.clears.clear();
                tb.expanded = 0;
                tb.win_root_idx = -1;
                tb.win_fi = n_front + 1;
                for (int r = 0; r < ran; ++r) {
                    tb.r_clear_raw[r] = VAL_MIN;
                    tb.r_has_clear[r] = 0;
                    tb.r_dead[r] = 0;
                    tb.r_total[r] = 0;
                }
            }

            #pragma omp parallel num_threads(use_thr)
            {
                #ifdef _OPENMP
                const int tid = omp_get_thread_num();
                #else
                const int tid = 0;
                #endif
                auto& tb = tbufs[static_cast<size_t>(tid)];
                const int fi_lo = (tid * n_front) / use_thr;
                const int fi_hi = ((tid + 1) * n_front) / use_thr;

                for (int fi = fi_lo; fi < fi_hi && tb.expanded < per_thr_cap && tb.win_root_idx < 0; ++fi) {
                    const FrontierNode& cur = frontier[static_cast<size_t>(fi)];
                    FilteredAction acts[MAX_LEGAL_ACTIONS];
                    int an = filter_actions(cur.st, ctx, acts, cfg.use_symmetry != 0, cfg.use_por != 0, cfg.use_unreach != 0,
                                            use_sleep ? 0 : cur.last_por, cur.last_move_src, true, true,
                                            cfg.use_general_symmetry != 0);
                    uint32_t all_keys[MAX_LEGAL_ACTIONS];
                    int all_key_n = 0;
                    if (use_sleep) {
                        for (int ki = 0; ki < an; ++ki) {
                            uint32_t k = acts[ki].next_por_key;
                            if (k != 0 && all_key_n < MAX_LEGAL_ACTIONS) all_keys[all_key_n++] = k;
                        }
                    }
                    for (int i = 0; i < an && tb.expanded < per_thr_cap; ++i) {
                        uint32_t ak = acts[i].next_por_key;
                        if (use_sleep && tree_sleep_has(cur.sleep, ak)) continue;
                        BattleState ch;
                        uint64_t dseed = step_seed + 4099ULL * static_cast<uint64_t>(d) + 1009ULL * static_cast<uint64_t>(fi) + 131ULL * static_cast<uint64_t>(i);
                        if (!step_action_zero_leak(cur.st, ctx, acts[i].act, dseed, ew, ch, tb.expanded, wave_stop)) continue;
                        if (ch.terminal) {
                            if (ch.result == 1) {
                                tb.win_root_idx = cur.root_idx;
                                tb.win_fi = fi;
                                break;
                            }
                            tb.r_dead[cur.root_idx]++;
                            tb.r_total[cur.root_idx]++;
                            continue;
                        }
                        if (wave_stop >= 0 && ch.wave_idx > wave_stop) {
                            BattleState clean = ch;
                            std::memset(clean.enemy, 0, sizeof(clean.enemy));
                            double raw_v = public_value(clean, ew) - time_penalty(clean, d);
                            if (!tb.r_has_clear[cur.root_idx] || raw_v > tb.r_clear_raw[cur.root_idx]) {
                                tb.r_clear_raw[cur.root_idx] = raw_v;
                                tb.r_has_clear[cur.root_idx] = 1;
                                tb.clears.push_back({cur.root_idx, raw_v, clean});
                            }
                            tb.r_total[cur.root_idx]++;
                            continue;
                        }
                        uint64_t hk = 0;
                        if (cfg.use_symmetry) {
                            hk = public_canonical_hash(ch, true);
                            if (visited.contains(hk)) continue;
                        }
                        FrontierNode fn{};
                        fn.st = ch;
                        fn.root_idx = cur.root_idx;
                        fn.last_por = use_sleep ? 0 : ak;
                        fn.last_move_src = (acts[i].act.type == ACT_MOVE_PROGRAM) ? static_cast<int>(acts[i].act.b * BOARD_COLS + acts[i].act.c) : -1;
                        fn.val = public_value(ch, ew) - time_penalty(ch, d);
                        fn.sleep.n = 0;
                        if (use_sleep && ak != 0) {
                            fn.sleep = cur.sleep;
                            for (int ki = 0; ki < all_key_n; ++ki) {
                                if (all_keys[ki] > ak) tree_sleep_push(fn.sleep, all_keys[ki]);
                            }
                        }
                        SearchTreeNode tn{};
                        tn.action = acts[i].act;
                        tn.parent = cur.tree_id;
                        tn.root_idx = cur.root_idx;
                        tn.depth = d;
                        tn.hk = hk;
                        tn.sleep_set = 0;
                        tn.val = fn.val;
                        tb.nodes.push_back({fn, hk, tn});
                    }
                }
            }

            // Deterministic merge across threads in strict order t = 0..use_thr-1
            int best_win_root = -1;
            int best_win_fi = n_front + 1;
            for (int t = 0; t < use_thr; ++t) {
                const auto& tb = tbufs[static_cast<size_t>(t)];
                out.nodes_expanded += tb.expanded;
                if (tb.win_root_idx >= 0 && tb.win_fi < best_win_fi) {
                    best_win_fi = tb.win_fi;
                    best_win_root = tb.win_root_idx;
                }
                for (int r = 0; r < ran; ++r) {
                    root_dead_leaves[r] += tb.r_dead[r];
                    root_total_leaves[r] += tb.r_total[r];
                }
                for (const auto& cc : tb.clears) {
                    if (!root_has_clear[cc.root_idx] || cc.raw_v > root_clear_raw[cc.root_idx]) {
                        root_clear_raw[cc.root_idx] = cc.raw_v;
                        root_best_clear[cc.root_idx] = cc.clean;
                        root_has_clear[cc.root_idx] = 1;
                    }
                    if (!use_ech && (!root_has[cc.root_idx] || cc.raw_v > root_best[cc.root_idx])) {
                        root_best[cc.root_idx] = cc.raw_v;
                        root_has[cc.root_idx] = 1;
                    }
                }
            }
            if (best_win_root >= 0) {
                out.best_action = root_acts[best_win_root].act;
                out.best_score = VAL_MAX;
                out.reached_depth = d;
                return out;
            }
            for (int t = 0; t < use_thr; ++t) {
                for (const auto& pn : tbufs[static_cast<size_t>(t)].nodes) {
                    if (cfg.use_symmetry && !visited.insert(pn.hk)) continue;
                    FrontierNode fn = pn.fn;
                    fn.tree_id = static_cast<int>(tree.size());
                    tree.push_back(pn.meta);
                    nxt.push_back(fn);
                }
            }
        }
        if (nxt.empty()) break;

        if (cfg.use_pareto) {
            out.pareto_pruned += pareto_prune_vec(nxt, cfg.pareto_exact_enemy != 0, root_safe_draw && (root_safe_alert_clear_type > 0));
        }
        if (cfg.layer_beam > 0 && static_cast<int>(nxt.size()) > cfg.layer_beam) {
            std::partial_sort(nxt.begin(), nxt.begin() + cfg.layer_beam, nxt.end(),
                              [](const FrontierNode& a, const FrontierNode& b) { return a.val > b.val; });
            nxt.resize(cfg.layer_beam);
        }
        frontier.swap(nxt);
        out.reached_depth = d;
    }

    out.frontier_size = static_cast<int>(frontier.size());
    if (out_frontier != nullptr) *out_frontier = frontier;

    // Spare-Compute Adaptive Next-Wave Simulation (Average + CVaR monster compositions in parallel!)
    if (use_ech && wave_stop >= 0) {
        int clr_idxs[MAX_LEGAL_ACTIONS];
        int cln = 0;
        for (int i = 0; i < ran; ++i) if (root_has_clear[i]) clr_idxs[cln++] = i;
        if (cln > 0) {
            std::sort(clr_idxs, clr_idxs + cln, [&](int a, int b) { return root_clear_raw[a] > root_clear_raw[b]; });
            int spare = std::max(0, cfg.node_cap - out.nodes_expanded);
            int nw_depth = 1, nw_beam = 4, max_deep = 0;
            if (cfg.future_chance_depth > 0) {
                // Cross-stage multi-world continuation: scan past the next wave
                // so hidden future-stage Bosses are reached by the chance
                // rollout.  Deliberately no cap on max_deep.
                nw_depth = cfg.future_chance_depth;
                nw_beam = 4;
                max_deep = cln;
            } else if (spare >= 140000) { nw_depth = 4; nw_beam = 8; max_deep = 4; }
            else if (spare >= 60000) { nw_depth = 3; nw_beam = 6; max_deep = 4; }
            else if (spare >= 15000) { nw_depth = 2; nw_beam = 6; max_deep = 3; }

            for (int ci = 0; ci < cln; ++ci) {
                int r_idx = clr_idxs[ci];
                bool deep = (ci < max_deep) && (out.nodes_expanded < cfg.node_cap);
                int rd = deep ? nw_depth : 1;
                int rb = deep ? nw_beam : 4;
                double wv = eval_anonymous_next_wave_chance(root_best_clear[r_idx], ctx, out.nodes_expanded, ew, rd, rb, deep ? bfs_threads : 1);
                // Restore the normal wave-clear turn suppression; exempt only
                // the extra turns inside the safe draw-dominance window.
                int dt_clr = std::max<int>(0, static_cast<int>(root_best_clear[r_idx].turn_idx) - static_cast<int>(root.turn_idx));
                if (root_safe_draw && dt_clr <= root_safe_turns) {
                    dt_clr = 0;
                } else if (root_safe_draw) {
                    dt_clr -= root_safe_turns;
                }
                wv -= 12.0 * static_cast<double>(dt_clr);
                if (!root_has[r_idx] || wv > root_best[r_idx]) {
                    root_best[r_idx] = wv;
                    root_has[r_idx] = 1;
                }
            }
        }
    }

    // Best deterministic score per root action + survival risk penalty (no optimistic max hiding dead lines!)
    double cur_alpha = VAL_MIN;
    for (const auto& fn : frontier) {
        root_total_leaves[fn.root_idx]++;
        if (!root_has[fn.root_idx] || fn.val > root_best[fn.root_idx]) {
            root_best[fn.root_idx] = fn.val;
            root_has[fn.root_idx] = 1;
        }
    }
    for (int i = 0; i < ran; ++i) {
        if (root_has[i] && root_dead_leaves[i] > 0 && root_total_leaves[i] > 0) {
            double dead_frac = static_cast<double>(root_dead_leaves[i]) / static_cast<double>(root_total_leaves[i]);
            root_best[i] += ew.dead_leaf_penalty * dead_frac;
        } else if (!root_has[i] && root_dead_leaves[i] > 0) {
            root_best[i] = VAL_MIN;
            root_has[i] = 1;
        }
        if (root_has[i] && root_best[i] > cur_alpha) cur_alpha = root_best[i];
    }

    // Evaluate root draw actions with Exact Zero-Leakage Stratified Draw Chance Node (<=6 types) + Star1 Pruning
    if (rdn > 0) {
        int deck_cnt[7] = {};
        int total_deck = 0;
        for (int i = 0; i < root.deck_n; ++i) {
            if (is_chess_card(root.deck[i].id)) { deck_cnt[root.deck[i].id]++; total_deck++; }
        }
        const uint16_t worst_first[6] = {CARD_PAWN, CARD_KNIGHT, CARD_BISHOP, CARD_ROOK, CARD_QUEEN, CARD_KING};
        double v_here = public_value(root, ew);
        double star1_ub = std::min(VAL_MAX, v_here + 320.0);

        // Prioritize KING_RETURN & TURN_DRAW first in root_draw_idxs so King escape is never skipped
        std::stable_sort(root_draw_idxs, root_draw_idxs + rdn, [&](int a, int b) {
            int pa = (root_acts[a].act.type == ACT_MANUAL_EFFECT) ? 0 : (root_acts[a].act.type == ACT_TURN_DRAW ? 1 : 2);
            int pb = (root_acts[b].act.type == ACT_MANUAL_EFFECT) ? 0 : (root_acts[b].act.type == ACT_TURN_DRAW ? 1 : 2);
            return pa < pb;
        });

        const int draw_roll_d = std::min(3, std::max(2, cfg.crisis_post_depth));
        const int draw_roll_b = 5;
        for (int di = 0; di < std::min(rdn, 6); ++di) {
            int r_idx = root_draw_idxs[di];
            const Action& d_act = root_acts[r_idx].act;
            double scores[12], weights[12];
            int wn = 0;

            if (total_deck > 0 && !is_king_reload_action(root, d_act)) {
                double acc_ev = 0.0, rem_p = 1.0;
                bool pruned = false;
                for (int ci = 0; ci < 6; ++ci) {
                    uint16_t cid = worst_first[ci];
                    if (deck_cnt[cid] == 0) continue;
                    double prob = static_cast<double>(deck_cnt[cid]) / static_cast<double>(total_deck);
                    if (cfg.enable_star1 && !crisis && !root_safe_draw && wn > 0 && cur_alpha > VAL_MIN) {
                        if (acc_ev + rem_p * star1_ub <= cur_alpha) { pruned = true; break; }
                    }
                    BattleState w = clone_and_scrub(root, step_seed + 997ULL * r_idx + 131ULL * ci, cid);
                    if (step_action(w, ctx, d_act)) {
                        out.nodes_expanded++;
                        int sub_nodes = 0;
                        double wv = rollout_world_pareto(w, ctx, draw_roll_d, draw_roll_b, sub_nodes, ew, wave_stop, false);
                        out.nodes_expanded += sub_nodes;
                        scores[wn] = wv;
                        weights[wn] = prob;
                        wn++;
                        acc_ev += prob * wv;
                        rem_p -= prob;
                    }
                }
                if (wn > 0) {
                    double dsc = pruned ? (acc_ev + rem_p * star1_ub)
                                        : (crisis ? aggregate_risk_averse_cpp(scores, weights, wn, ew.cvar_alpha, ew.cvar_weight, ew.cvar_std_weight) : acc_ev);
                    if (root_safe_draw) {
                        root_best[r_idx] = root_has[r_idx] ? std::max(root_best[r_idx], dsc) : dsc;
                    } else {
                        double merged = root_has[r_idx] ? (0.65 * root_best[r_idx] + 0.35 * dsc) : dsc;
                        root_best[r_idx] = std::max(merged, dsc);
                    }
                    root_has[r_idx] = 1;
                    if (root_best[r_idx] > cur_alpha) cur_alpha = root_best[r_idx];
                }
            } else {
                // King multi-card reload -> parallel determinized worlds
                int m = std::max(4, std::min(cfg.num_crisis_worlds, 12));
                int par_nodes = 0;
                #pragma omp parallel for num_threads(std::max(1, cfg.num_threads)) reduction(+:par_nodes) if(cfg.num_threads > 1 && m >= 4)
                for (int k = 0; k < m; ++k) {
                    BattleState w = clone_and_scrub(root, step_seed + 1009ULL * r_idx + 7919ULL * k, 0);
                    if (step_action(w, ctx, d_act)) {
                        int sn = 1;
                        scores[k] = rollout_world_pareto(w, ctx, draw_roll_d, draw_roll_b, sn, ew, wave_stop, false);
                        par_nodes += sn;
                    } else {
                        scores[k] = VAL_MIN;
                    }
                    weights[k] = 1.0 / static_cast<double>(m);
                }
                out.nodes_expanded += par_nodes;
                double dsc = aggregate_risk_averse_cpp(scores, weights, m, ew.cvar_alpha, ew.cvar_weight, ew.cvar_std_weight);
                if (root_safe_draw) {
                    root_best[r_idx] = root_has[r_idx] ? std::max(root_best[r_idx], dsc) : dsc;
                } else {
                    double merged = root_has[r_idx] ? (0.65 * root_best[r_idx] + 0.35 * dsc) : dsc;
                    root_best[r_idx] = std::max(merged, dsc);
                }
                root_has[r_idx] = 1;
                if (root_best[r_idx] > cur_alpha) cur_alpha = root_best[r_idx];
            }
        }
    }

    // Collect ranked root candidates
    int cands[MAX_LEGAL_ACTIONS];
    int cn = 0;
    for (int i = 0; i < ran; ++i) {
        if (root_has[i]) cands[cn++] = i;
    }
    if (cn == 0) {
        out.best_action = root_acts[0].act;
        out.best_score = public_value(root, ew);
        fill_root_values();
        return out;
    }
    std::sort(cands, cands + cn, [&](int a, int b) { return root_best[a] > root_best[b]; });

    // Crisis Multi-World Risk-Averse CVaR Verification (OpenMP parallel across Top-4 candidates x M worlds!)
    if (crisis && cn >= 2 && cfg.num_crisis_worlds >= 2) {
        int top_c = std::min(cn, 4);
        int m = std::max(4, std::min(cfg.num_crisis_worlds, 12));
        double best_u = -1e18;
        int best_r = cands[0];

        for (int ci = 0; ci < top_c; ++ci) {
            int r_idx = cands[ci];
            const Action& act = root_acts[r_idx].act;
            // Restore the normal draw suppression; the safe-draw dominance
            // window above already bypasses it where drawing is strictly better.
            if (is_draw_action(root, act)) {
                if (root_best[r_idx] > best_u) { best_u = root_best[r_idx]; best_r = r_idx; }
                continue;
            }
            double scores[12], weights[12];
            int par_nodes = 0;
            #pragma omp parallel for num_threads(std::max(1, cfg.num_threads)) reduction(+:par_nodes) if(cfg.num_threads > 1 && m >= 4)
            for (int k = 0; k < m; ++k) {
                BattleState w = clone_and_scrub(root, step_seed + 503ULL * r_idx + 2903ULL * k, 0);
                int sn = 0;
                if (step_action(w, ctx, act)) {
                    sn++;
                    scores[k] = rollout_world_pareto(w, ctx, std::max(1, cfg.crisis_post_depth), 6, sn, ew, wave_stop, use_ech);
                } else {
                    scores[k] = VAL_MIN;
                }
                weights[k] = 1.0 / static_cast<double>(m);
                par_nodes += sn;
            }
            out.nodes_expanded += par_nodes;
            double ra_u = aggregate_risk_averse_cpp(scores, weights, m, ew.cvar_alpha, ew.cvar_weight, ew.cvar_std_weight);
            double c_blend = ew.crisis_cvar_blend;
            double comb = (1.0 - c_blend) * root_best[r_idx] + c_blend * ra_u;
            if (comb > best_u) { best_u = comb; best_r = r_idx; }
        }
        out.best_action = root_acts[best_r].act;
        out.best_score = best_u;
        fill_root_values();
        return out;
    }

    out.best_action = root_acts[cands[0]].act;
    out.best_score = root_best[cands[0]];
    fill_root_values();
    return out;
}

} // namespace qp
