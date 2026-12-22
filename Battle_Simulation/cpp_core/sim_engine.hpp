#pragma once

#include "sim_types.hpp"

#include <algorithm>
#include <cmath>

namespace qp {

// Card base definitions (match checkmate_sim/cards.py)
struct CardBase {
    int16_t level;
    int16_t atk;
    int16_t hp;
    uint8_t quick;
    uint8_t has_manual;
};

static inline CardBase get_card_base(uint16_t id) {
    switch (id) {
        case CARD_PAWN:      return {1, 1, 2, 1, 1};
        case CARD_ROOK:      return {2, 0, 4, 0, 1};
        case CARD_KNIGHT:    return {2, 3, 2, 0, 1};
        case CARD_BISHOP:    return {2, 2, 3, 0, 1};
        case CARD_QUEEN:     return {3, 3, 4, 0, 1};
        case CARD_KING:      return {3, 1, 1, 0, 1};
        case CARD_CHECKMATE: return {0, 0, 1, 0, 0};
        default:             return {0, 0, 1, 0, 0};
    }
}

static inline bool is_chess_card(uint16_t id) {
    return id >= CARD_PAWN && id <= CARD_KING;
}

static inline int count_missing_chess_cards(const BattleState& st, int out_missing[7] = nullptr) {
    static constexpr int TARGET_CHESS[7] = {0, 8, 2, 2, 2, 1, 1};
    int present[7] = {};
    for (int i = 0; i < st.deck_n; ++i) {
        if (is_chess_card(st.deck[i].id)) present[st.deck[i].id]++;
    }
    for (int i = 0; i < st.hand_n; ++i) {
        if (is_chess_card(st.hand[i].id)) present[st.hand[i].id]++;
    }
    for (int r = 0; r < BOARD_ROWS; ++r) {
        for (int c = 0; c < BOARD_COLS; ++c) {
            if (is_chess_card(st.player[r][c].id)) present[st.player[r][c].id]++;
        }
    }
    int total = 0;
    for (int id = CARD_PAWN; id <= CARD_KING; ++id) {
        int m = std::max(0, TARGET_CHESS[id] - present[id]);
        if (out_missing) out_missing[id] = m;
        total += m;
    }
    return total;
}

static inline int16_t compute_alert_level(int16_t v) {
    if (v <= 2) return 0;
    if (v <= 5) return 1;
    if (v <= 8) return 2;
    return 3;
}

static inline bool effects_enabled(const Unit& u) {
    return u.id != 0 && !(u.flags & UF_EFFECTS_REMOVED);
}

static inline bool has_special_effects_player(const Unit& u) {
    if (!effects_enabled(u)) return false;
    return is_chess_card(u.id) || u.id == CARD_CHECKMATE;
}

static inline bool has_special_effects_enemy(const Unit& u) {
    if (!effects_enabled(u)) return false;
    return u.kind != EK_GENERIC;
}

// Forward declarations
static int deal_damage(BattleState& st, const ScenarioContext& ctx, bool src_is_player, int src_r, int src_c,
                       bool tgt_is_player, int tgt_r, int tgt_c, int amount, bool is_magic,
                       bool suppress_black_virus_transform = false, int* out_post_shield = nullptr);
static void process_deaths(BattleState& st, const ScenarioContext& ctx);
static void resolve_enemy_reactions(BattleState& st, const ScenarioContext& ctx);
static void on_enemy_spawned(BattleState& st, const ScenarioContext& ctx, int r, int c);
static void attack_front_enemy(BattleState& st, const ScenarioContext& ctx, int er, int ec, int amount_override,
                               int hits, bool is_magic, bool ignore_suspend);
static void trigger_player_effect_activation(BattleState& st, const ScenarioContext& ctx,
                                             uint16_t source_card_id, int src_r, int src_c);

static inline bool consume_unique_unit(Unit& u, int16_t turn) {
    if (u.unique_turn == turn) return false;
    u.unique_turn = turn;
    return true;
}

static inline void decrease_alert(BattleState& st, const ScenarioContext& ctx, int amount) {
    if (!ctx.alert_enabled || amount <= 0) return;
    int16_t old_v = st.alert_val;
    int16_t nv = static_cast<int16_t>(std::max(0, static_cast<int>(old_v) - amount));
    if (nv >= old_v) return;
    st.alert_val = nv;
    st.alert_level = compute_alert_level(nv);
    st.alert_dec_this_turn = 1;
    if (nv < ctx.alert_max) st.alert_warning = 0;
}

static inline void damage_player_hp(BattleState& st, const ScenarioContext& ctx, int amount) {
    if (st.terminal) return;
    int fin = std::min(std::max(0, amount), std::max(0, static_cast<int>(st.player_hp)));
    st.player_hp = static_cast<int16_t>(st.player_hp - fin);
    decrease_alert(st, ctx, fin);
    if (st.player_hp <= 0) {
        st.player_hp = 0;
        st.terminal = 1;
        st.result = 2; // LOSE
    }
}

static inline void discard_player_card(BattleState& st, CardSlot card) {
    if (card.id == CARD_CHECKMATE || (card.flags & 2)) { // bit 1 = volatile
        if (st.void_n < MAX_ZONE) st.void_zone[st.void_n++] = card;
    } else {
        if (st.trash_n < MAX_ZONE) st.trash[st.trash_n++] = card;
    }
}

static inline void add_card_to_hand(BattleState& st, const ScenarioContext& ctx, CardSlot card) {
    if (ctx.hand_limit > 0 && st.hand_n >= ctx.hand_limit) {
        CardSlot dropped = st.hand[0];
        for (int i = 0; i + 1 < st.hand_n; ++i) st.hand[i] = st.hand[i + 1];
        st.hand_n--;
        discard_player_card(st, dropped);
    }
    if (st.hand_n < MAX_HAND) st.hand[st.hand_n++] = card;
}

static inline void shuffle_deck(BattleState& st) {
    for (int i = static_cast<int>(st.deck_n) - 1; i > 0; --i) {
        int j = rng_randint(st.rng_state, i + 1);
        std::swap(st.deck[i], st.deck[j]);
    }
}

static inline void on_cards_drawn(BattleState& st, int count) {
    if (count <= 0) return;
    for (int r = BOARD_ROWS - 1; r >= 0; --r) {
        for (int c = 0; c < BOARD_COLS; ++c) {
            Unit& e = st.enemy[r][c];
            if (e.id != 0 && e.kind == EK_GUARDIAN && effects_enabled(e)) {
                e.atk = static_cast<int16_t>(e.atk + count);
            }
        }
    }
}

static inline int draw_cards(BattleState& st, const ScenarioContext& ctx, int count) {
    int drawn = 0;
    for (int i = 0; i < count; ++i) {
        if (st.deck_n == 0) break;
        CardSlot c = st.deck[--st.deck_n];
        add_card_to_hand(st, ctx, c);
        drawn++;
    }
    st.total_cards_drawn = static_cast<int16_t>(st.total_cards_drawn + drawn);
    on_cards_drawn(st, drawn);
    return drawn;
}

static inline int front_most_row(const Unit board[BOARD_ROWS][BOARD_COLS], int col) {
    for (int r = BOARD_ROWS - 1; r >= 0; --r) {
        if (board[r][col].id != 0) return r;
    }
    return -1;
}

static inline bool is_covered(const Unit board[BOARD_ROWS][BOARD_COLS], int row, int col) {
    int fg = front_most_row(board, col);
    return fg >= 0 && fg != row;
}

static inline int count_player_units(const BattleState& st) {
    int n = 0;
    for (int r = 0; r < BOARD_ROWS; ++r)
        for (int c = 0; c < BOARD_COLS; ++c)
            if (st.player[r][c].id != 0) n++;
    return n;
}

static inline int count_enemy_units(const BattleState& st) {
    int n = 0;
    for (int r = 0; r < BOARD_ROWS; ++r)
        for (int c = 0; c < BOARD_COLS; ++c)
            if (st.enemy[r][c].id != 0) n++;
    return n;
}

static inline void clear_unit(Unit& u) {
    std::memset(&u, 0, sizeof(Unit));
}

static inline Unit make_player_unit(CardSlot card, const ScenarioContext& ctx) {
    Unit u{};
    u.unique_turn = -1;
    if (card.id >= CARD_ENEMY_BASE) {
        uint16_t tid = static_cast<uint16_t>(card.id - CARD_ENEMY_BASE);
        if (tid < ctx.template_count) {
            const EnemyTemplate& t = ctx.templates[tid];
            u.id = card.id;
            u.kind = t.kind;
            u.hp = u.max_hp = std::max<int16_t>(1, t.base_hp);
            u.atk = u.base_atk = t.base_atk;
            u.level = t.level;
            u.cd = -1;
            u.flags = UF_ACTIVE | UF_PLAYER_ENEMY_CARD | (t.flags & UF_VOLATILE);
            if (card.flags & 1) u.flags |= UF_EFFECTS_REMOVED;
            return u;
        }
    }
    CardBase cb = get_card_base(card.id);
    u.id = card.id;
    u.kind = 0;
    u.hp = u.max_hp = cb.hp;
    u.atk = u.base_atk = cb.atk;
    u.level = cb.level;
    u.cd = -1;
    u.flags = UF_ACTIVE;
    if (cb.has_manual) u.flags |= UF_HAS_MANUAL;
    if (card.id == CARD_CHECKMATE) u.flags |= UF_ABILITY | UF_VOLATILE;
    if (card.flags & 1) u.flags |= UF_EFFECTS_REMOVED;
    return u;
}

static inline Unit make_enemy_unit(const ScenarioContext& ctx, uint16_t tid, int16_t cd_val) {
    Unit u{};
    u.unique_turn = -1;
    if (tid == 0 || tid >= ctx.template_count) return u;
    const EnemyTemplate& t = ctx.templates[tid];
    u.id = tid;
    u.kind = t.kind;
    u.hp = u.max_hp = std::max<int16_t>(1, t.base_hp);
    u.atk = u.base_atk = t.base_atk;
    u.level = t.level;
    u.cd = cd_val;
    u.cd_after = t.cd_after;
    u.flags = t.flags;
    u.attack_hits = std::max<int8_t>(1, t.attack_hits);
    u.module_count = t.module_count;
    return u;
}

static inline void void_player_unit(BattleState& st, int r, int c) {
    Unit& u = st.player[r][c];
    if (u.id == 0) return;
    if (st.void_n < MAX_ZONE) {
        CardSlot cs{};
        cs.id = u.id;
        cs.flags = (u.flags & UF_EFFECTS_REMOVED) ? 1 : 0;
        st.void_zone[st.void_n++] = cs;
    }
    clear_unit(u);
}

static inline void void_enemy_unit(BattleState& st, int r, int c) {
    Unit& u = st.enemy[r][c];
    if (u.id == 0) return;
    clear_unit(u);
}

static inline void queue_reaction(BattleState& st, uint8_t type, int src_r, int src_c, int tgt_r, int tgt_c, int16_t amt) {
    if (st.reactions_n < MAX_REACTIONS) {
        Reaction& rx = st.reactions[st.reactions_n++];
        rx.type = type;
        rx.src_cell = static_cast<uint8_t>(src_r * BOARD_COLS + src_c);
        rx.tgt_cell = static_cast<uint8_t>(tgt_r * BOARD_COLS + tgt_c);
        rx.amount = amt;
    }
}

static inline int spawn_enemy_at(BattleState& st, const ScenarioContext& ctx, uint16_t tid,
                                 int row, int col, int16_t atk_ovr, int16_t hp_ovr, int16_t cd_ovr) {
    if (tid == 0 || tid >= ctx.template_count) return -1;
    if (row < 0 || col < 0) {
        int slots[10][2];
        int sn = 0;
        for (int r = 0; r < BOARD_ROWS; ++r)
            for (int c = 0; c < BOARD_COLS; ++c)
                if (st.enemy[r][c].id == 0) { slots[sn][0] = r; slots[sn][1] = c; sn++; }
        if (sn == 0) return -1;
        int pick = rng_randint(st.rng_state, sn);
        row = slots[pick][0];
        col = slots[pick][1];
    } else if (st.enemy[row][col].id != 0) {
        return -1;
    }
    const EnemyTemplate& t = ctx.templates[tid];
    int16_t cd = (cd_ovr == -2) ? t.default_cd : cd_ovr;
    Unit u = make_enemy_unit(ctx, tid, cd);
    u.flags |= UF_BOSS_SUMMON;
    if (atk_ovr >= 0) { u.atk = u.base_atk = atk_ovr; }
    if (hp_ovr > 0) { u.hp = u.max_hp = hp_ovr; }
    st.enemy[row][col] = u;
    on_enemy_spawned(st, ctx, row, col);
    return row * BOARD_COLS + col;
}

static inline int spawn_enemy_by_kind(BattleState& st, const ScenarioContext& ctx, uint16_t kind,
                                      int row = -1, int col = -1, int16_t atk_ovr = -1, int16_t hp_ovr = -1) {
    if (kind >= 128) return -1;
    uint16_t tid = ctx.kind_to_template[kind];
    if (tid == 0) return -1;
    return spawn_enemy_at(st, ctx, tid, row, col, atk_ovr, hp_ovr, -2);
}

static inline void random_move_unit(BattleState& st, bool is_player, int& r, int& c) {
    Unit (*board)[BOARD_COLS] = is_player ? st.player : st.enemy;
    int slots[10][2];
    int sn = 0;
    for (int rr = 0; rr < BOARD_ROWS; ++rr)
        for (int cc = 0; cc < BOARD_COLS; ++cc)
            if (board[rr][cc].id == 0) { slots[sn][0] = rr; slots[sn][1] = cc; sn++; }
    if (sn == 0) return;
    int pick = rng_randint(st.rng_state, sn);
    int nr = slots[pick][0], nc = slots[pick][1];
    board[nr][nc] = board[r][c];
    clear_unit(board[r][c]);
    r = nr; c = nc;
}

static inline void damage_all_players(BattleState& st, const ScenarioContext& ctx, int src_r, int src_c, int amt, bool is_magic) {
    int cells[10][2];
    int cn = 0;
    for (int r = BOARD_ROWS - 1; r >= 0; --r)
        for (int c = 0; c < BOARD_COLS; ++c)
            if (st.player[r][c].id != 0) { cells[cn][0] = r; cells[cn][1] = c; cn++; }
    for (int i = 0; i < cn; ++i) {
        if (st.player[cells[i][0]][cells[i][1]].id != 0) {
            deal_damage(st, ctx, false, src_r, src_c, true, cells[i][0], cells[i][1], amt, is_magic);
        }
    }
}

static inline void advance_tsukuyomi(Unit& e) {
    int16_t cnt = static_cast<int16_t>(e.counter + 1);
    if (cnt >= 8) {
        cnt = 0;
        e.atk = static_cast<int16_t>(e.atk + 1);
    }
    e.counter = cnt;
}

// Compute legal targets for a player piece's attack/manual pattern.
// Returns count and fills out_cells[i] = r*5+c (in enemy_programs order: row 1->0, col 0->4).
enum Pattern : uint8_t {
    PAT_NONE = 0,
    PAT_FRONT = 1,
    PAT_FRONT_PIERCING = 2,
    PAT_DIAG_FWD_1 = 3,
    PAT_DIAG_ANY = 4,
    PAT_KNIGHT = 5,
    PAT_ALL_ENEMIES = 6
};

static inline Pattern normal_pattern_of(uint16_t card_id) {
    if (card_id == CARD_ROOK) return PAT_FRONT_PIERCING;
    if (is_chess_card(card_id)) return PAT_FRONT;
    return PAT_NONE;
}

static inline Pattern manual_pattern_of(uint16_t card_id) {
    switch (card_id) {
        case CARD_PAWN:   return PAT_DIAG_FWD_1;
        case CARD_ROOK:   return PAT_FRONT_PIERCING;
        case CARD_KNIGHT: return PAT_KNIGHT;
        case CARD_BISHOP: return PAT_DIAG_ANY;
        case CARD_QUEEN:  return PAT_ALL_ENEMIES;
        default:          return PAT_NONE;
    }
}

static inline int legal_targets_for_pattern(const BattleState& st, int sr, int sc, Pattern pat, uint8_t* out_cells) {
    int n = 0;
    if (pat == PAT_NONE) return 0;
    if (pat == PAT_FRONT || pat == PAT_FRONT_PIERCING) {
        int er = front_most_row(st.enemy, sc);
        if (er >= 0) out_cells[n++] = static_cast<uint8_t>(er * BOARD_COLS + sc);
        return n;
    }
    if (pat == PAT_DIAG_FWD_1) {
        for (int er = BOARD_ROWS - 1; er >= 0; --er) {
            for (int ec = 0; ec < BOARD_COLS; ++ec) {
                if (st.enemy[er][ec].id == 0) continue;
                if (er != sr && std::abs(ec - sc) == 1 && !is_covered(st.enemy, er, ec)) {
                    out_cells[n++] = static_cast<uint8_t>(er * BOARD_COLS + ec);
                }
            }
        }
        return n;
    }
    if (pat == PAT_DIAG_ANY) {
        int best_dist[2] = {99, 99};
        int best_cell[2] = {-1, -1};
        for (int er = BOARD_ROWS - 1; er >= 0; --er) {
            for (int ec = 0; ec < BOARD_COLS; ++ec) {
                if (st.enemy[er][ec].id == 0 || is_covered(st.enemy, er, ec)) continue;
                int dx = ec - sc;
                int dy = (er + 2) - sr;
                if (dy <= 0 || std::abs(dx) != dy) continue;
                int dir = (dx < 0) ? 0 : 1;
                if (dy < best_dist[dir]) {
                    best_dist[dir] = dy;
                    best_cell[dir] = er * BOARD_COLS + ec;
                }
            }
        }
        if (best_cell[0] >= 0) out_cells[n++] = static_cast<uint8_t>(best_cell[0]);
        if (best_cell[1] >= 0) out_cells[n++] = static_cast<uint8_t>(best_cell[1]);
        return n;
    }
    if (pat == PAT_KNIGHT) {
        for (int er = BOARD_ROWS - 1; er >= 0; --er) {
            for (int ec = 0; ec < BOARD_COLS; ++ec) {
                if (st.enemy[er][ec].id == 0 || is_covered(st.enemy, er, ec)) continue;
                int adx = std::abs(ec - sc);
                int ady = std::abs((er + 2) - sr);
                if ((adx == 1 && ady == 2) || (adx == 2 && ady == 1)) {
                    out_cells[n++] = static_cast<uint8_t>(er * BOARD_COLS + ec);
                }
            }
        }
        return n;
    }
    if (pat == PAT_ALL_ENEMIES) {
        for (int er = BOARD_ROWS - 1; er >= 0; --er)
            for (int ec = 0; ec < BOARD_COLS; ++ec)
                if (st.enemy[er][ec].id != 0)
                    out_cells[n++] = static_cast<uint8_t>(er * BOARD_COLS + ec);
        return n;
    }
    return 0;
}

static void resolve_queen_init(BattleState& st, const ScenarioContext& ctx, int qr, int qc) {
    int amt = count_player_units(st);
    uint8_t targets[10];
    int tn = legal_targets_for_pattern(st, qr, qc, PAT_ALL_ENEMIES, targets);
    for (int i = 0; i < tn; ++i) {
        int er = targets[i] / BOARD_COLS, ec = targets[i] % BOARD_COLS;
        if (st.enemy[er][ec].id != 0) {
            deal_damage(st, ctx, true, qr, qc, false, er, ec, amt, true);
        }
    }
}

static int before_damage_enemy_mods(BattleState& st, bool src_is_player, int src_r, int src_c,
                                    bool tgt_is_player, int tgt_r, int tgt_c, int amount, bool is_magic) {
    Unit& target = tgt_is_player ? st.player[tgt_r][tgt_c] : st.enemy[tgt_r][tgt_c];
    if (!effects_enabled(target)) return amount;

    bool src_has_eff = false;
    if (src_r >= 0 && src_c >= 0) {
        const Unit& su = src_is_player ? st.player[src_r][src_c] : st.enemy[src_r][src_c];
        src_has_eff = src_is_player ? has_special_effects_player(su) : has_special_effects_enemy(su);
    }

    if (!tgt_is_player) {
        uint16_t k = target.kind;
        if (k == EK_BLACK_TLSM || k == EK_WHITE_TLSM || k == EK_ZYRITE_FRAG ||
            k == EK_LANTERN) {
            amount = std::min(amount, 1);
        }
        if ((k == EK_RED_GHST || k == EK_SOLDIER_B) && !is_magic) {
            amount = std::min(amount, 1);
        }
        if ((k == EK_RED_VIRUS || k == EK_PURPLE_VIRUS) && !src_has_eff) {
            amount = 0;
        }
        if (k == EK_MIASMA) {
            uint16_t seen[10];
            int dn = 0;
            for (int r = 0; r < BOARD_ROWS; ++r)
                for (int c = 0; c < BOARD_COLS; ++c)
                    if (st.enemy[r][c].id != 0) {
                        bool dup = false;
                        for (int j = 0; j < dn; ++j) if (seen[j] == st.enemy[r][c].id) { dup = true; break; }
                        if (!dup) seen[dn++] = st.enemy[r][c].id;
                    }
            amount = std::max(0, amount - dn);
        }
        if (k == EK_OBSERVER || k == EK_ZIRUS) {
            if (target.counter > 0) { target.counter = 0; amount = 0; }
            else if (amount > 0) { target.counter = 1; }
        }
        // Afterimage shields all other enemies
        if (k != EK_AFTERIMAGE) {
            for (int r = 0; r < BOARD_ROWS; ++r)
                for (int c = 0; c < BOARD_COLS; ++c)
                    if ((r != tgt_r || c != tgt_c) && st.enemy[r][c].kind == EK_AFTERIMAGE && effects_enabled(st.enemy[r][c])) {
                        amount = 0;
                    }
        }
        // Remi counter shield
        bool remi_on = false;
        for (int r = 0; r < BOARD_ROWS; ++r)
            for (int c = 0; c < BOARD_COLS; ++c)
                if (st.enemy[r][c].kind == EK_REMI && effects_enabled(st.enemy[r][c])) remi_on = true;
        if (remi_on && target.counter > 0) { target.counter--; amount = 0; }
        if (k == EK_MASTER_KOBO && target.counter > 0) {
            int ab = std::min<int>(target.counter, amount);
            target.counter = static_cast<int16_t>(target.counter - ab);
            amount -= ab;
        }
        // Demeter flat reduction across enemies
        for (int r = BOARD_ROWS - 1; r >= 0; --r) {
            for (int c = 0; c < BOARD_COLS; ++c) {
                Unit& al = st.enemy[r][c];
                if (al.kind == EK_DEMETER && effects_enabled(al)) {
                    int cnt = al.counter;
                    amount = std::max(0, amount - cnt);
                    if (amount > 0 && cnt > 0 && r == tgt_r && c == tgt_c) al.counter = static_cast<int16_t>(cnt - 1);
                    goto done_demeter;
                }
            }
        }
    done_demeter:;
        // Tsukuyomi -5 flat reduction when counter not in {4, 8}
        for (int r = BOARD_ROWS - 1; r >= 0; --r) {
            for (int c = 0; c < BOARD_COLS; ++c) {
                Unit& al = st.enemy[r][c];
                if (al.kind == EK_TSUKUYOMI && effects_enabled(al)) {
                    if (al.counter != 4 && al.counter != 8) amount = std::max(0, amount - 5);
                    goto done_tsuk;
                }
            }
        }
    done_tsuk:;
        // Griffin.dark counter cap & ally damage redirection
        if (k == EK_GRIFFIN) {
            int cnt = target.counter;
            amount = std::min(amount, cnt);
            target.counter = static_cast<int16_t>(std::max(0, cnt - amount));
        } else {
            for (int r = BOARD_ROWS - 1; r >= 0; --r) {
                for (int c = 0; c < BOARD_COLS; ++c) {
                    Unit& gr = st.enemy[r][c];
                    if (gr.kind == EK_GRIFFIN && effects_enabled(gr)) {
                        gr.counter = static_cast<int16_t>(std::min(3, static_cast<int>(gr.counter) + amount));
                        amount = 0;
                        goto done_grif;
                    }
                }
            }
        }
    done_grif:;
        if (k == EK_TREASURE) amount = 0;
        if (k == EK_ZARAKURI_PLUS) {
            int no_eff = 0;
            for (int r = 0; r < BOARD_ROWS; ++r)
                for (int c = 0; c < BOARD_COLS; ++c)
                    if (st.player[r][c].id != 0 && !has_special_effects_player(st.player[r][c])) no_eff++;
            if (no_eff != 3) amount = 0;
        }
    } else if (target.counter > 0) {
        bool remi_on = false;
        for (int r = 0; r < BOARD_ROWS; ++r)
            for (int c = 0; c < BOARD_COLS; ++c)
                if (st.enemy[r][c].kind == EK_REMI && effects_enabled(st.enemy[r][c])) remi_on = true;
        if (remi_on) { target.counter--; amount = 0; }
    }
    return std::max(0, amount);
}

static int deal_damage(BattleState& st, const ScenarioContext& ctx, bool src_is_player, int src_r, int src_c,
                       bool tgt_is_player, int tgt_r, int tgt_c, int amount, bool is_magic,
                       bool suppress_black_virus_transform, int* out_post_shield) {
    Unit& target = tgt_is_player ? st.player[tgt_r][tgt_c] : st.enemy[tgt_r][tgt_c];
    if (target.id == 0 || target.hp <= 0) return 0;

    int dmg = std::max(0, amount);
    if (!tgt_is_player) dmg *= st.dmg_mult;

    // Rook physical cap = 1
    if (tgt_is_player && target.id == CARD_ROOK && !is_magic && effects_enabled(target)) {
        dmg = std::min(dmg, 1);
    }
    dmg = before_damage_enemy_mods(st, src_is_player, src_r, src_c, tgt_is_player, tgt_r, tgt_c, dmg, is_magic);
    if (out_post_shield) *out_post_shield = dmg;
    dmg = std::min(dmg, std::max(0, static_cast<int>(target.hp)));
    target.hp = static_cast<int16_t>(target.hp - dmg);

    if (!tgt_is_player) {
        if (dmg > 0) {
            decrease_alert(st, ctx, dmg);
            if (src_is_player && src_r >= 0 && src_c >= 0) {
                Unit& su = st.player[src_r][src_c];
                if (su.id == CARD_PAWN && effects_enabled(su)) {
                    su.counter++;
                    // Pawn's TRIGGER effect is now activated.
                    trigger_player_effect_activation(st, ctx, CARD_PAWN, src_r, src_c);
                    if (su.counter >= 7) {
                        CardBase qb = get_card_base(CARD_QUEEN);
                        su.id = CARD_QUEEN;
                        su.level = qb.level;
                        su.atk = su.base_atk = qb.atk;
                        su.hp = su.max_hp = qb.hp;
                        su.counter = 0;
                        // Transforming into Queen activates an INITIALIZE effect.
                        trigger_player_effect_activation(st, ctx, CARD_QUEEN, src_r, src_c);
                        process_deaths(st, ctx);
                        if (!st.terminal && st.player[src_r][src_c].id == CARD_QUEEN && st.player[src_r][src_c].hp > 0) {
                            resolve_queen_init(st, ctx, src_r, src_c);
                        }
                    }
                }
            }
        }
    } else if (dmg > 0 && target.id == CARD_ROOK && effects_enabled(target)) {
        target.atk = static_cast<int16_t>(target.atk + 1);
    }

    // after_damage hooks
    if (dmg > 0) {
        if (!src_is_player && src_r >= 0 && src_c >= 0 && tgt_is_player) {
            Unit& su = st.enemy[src_r][src_c];
            if (effects_enabled(su)) {
                if (su.kind == EK_BLUE_VIRUS || su.kind == EK_PURPLE_VIRUS) {
                    target.flags |= UF_EFFECTS_REMOVED;
                    target.counter = 0;
                } else if (su.kind == EK_BLUE_GHST) {
                    int mr = tgt_r, mc = tgt_c;
                    random_move_unit(st, true, mr, mc);
                } else if (su.kind == EK_MOONLIGHT && su.hp > 0 &&
                           consume_unique_unit(su, st.turn_idx)) {
                    void_player_unit(st, tgt_r, tgt_c);
                }
            }
        }
        if (!tgt_is_player && effects_enabled(target)) {
            uint16_t k = target.kind;
            if (k == EK_MOONLIGHT && target.hp > 0 && src_is_player && src_r >= 0 && src_c >= 0 &&
                consume_unique_unit(target, st.turn_idx)) {
                // Matches enemy_effects.py after_damage (bossB9_minion_1):
                // "If this card damages or is damaged by another card, VOID that
                // other card. This card must be on the field to resolve this effect."
                void_player_unit(st, src_r, src_c);
            }
            if (k == EK_SENTRY2 || k == EK_PREDATOR) {
                queue_reaction(st, 1, tgt_r, tgt_c, 0, 0, -1);
            }
            if (k == EK_RAILGUN) {
                target.atk = static_cast<int16_t>(target.atk + 3);
            }
            if (k == EK_RED_GHST || k == EK_ZEAPER) {
                int mr = tgt_r, mc = tgt_c;
                random_move_unit(st, false, mr, mc);
            }
            if (k == EK_BLUE_GHST && src_is_player && src_r >= 0) {
                int mr = src_r, mc = src_c;
                random_move_unit(st, true, mr, mc);
            }
            if ((k == EK_BLUE_VIRUS || k == EK_PURPLE_VIRUS) && src_is_player && src_r >= 0) {
                st.player[src_r][src_c].flags |= UF_EFFECTS_REMOVED;
                st.player[src_r][src_c].counter = 0;
            }
            if (k == EK_BLACK_VIRUS && src_is_player && src_r >= 0 && !suppress_black_virus_transform &&
                consume_unique_unit(target, st.turn_idx)) {
                Unit& su = st.player[src_r][src_c];
                if (su.id != 0) {
                    su.id = CARD_ENEMY_BASE + target.id;
                    su.kind = EK_BLACK_VIRUS;
                    su.level = 0;
                    su.atk = su.base_atk = 0;
                    su.hp = su.max_hp = 1;
                    su.flags = UF_EFFECTS_REMOVED | UF_VOLATILE;
                }
            }
            if (k == EK_DISRUPTOR && st.deck_n > 0) {
                discard_player_card(st, st.deck[--st.deck_n]);
            }
            // Interceptors & MirrorShards react
            for (int r = BOARD_ROWS - 1; r >= 0; --r) {
                for (int c = 0; c < BOARD_COLS; ++c) {
                    Unit& al = st.enemy[r][c];
                    if (al.id == 0 || !effects_enabled(al)) continue;
                    if (al.kind == EK_INTERCEPTOR &&
                        consume_unique_unit(al, st.turn_idx)) {
                        queue_reaction(st, 1, r, c, 0, 0, -1);
                    } else if (k == EK_MIRROR_SHARD && al.kind == EK_MIRROR_SHARD &&
                               (r != tgt_r || c != tgt_c) &&
                               consume_unique_unit(al, st.turn_idx)) {
                        queue_reaction(st, 1, r, c, 0, 0, static_cast<int16_t>(dmg));
                    }
                }
            }
        }
    }
    return dmg;
}

static void attack_target_player(BattleState& st, const ScenarioContext& ctx, int sr, int sc, int tr, int tc, Pattern pat,
                                 bool suppress_black_virus_transform = false) {
    Unit& src = st.player[sr][sc];
    if (src.id == 0) return;
    int guard_r = front_most_row(st.enemy, tc);
    if (guard_r >= 0) tr = guard_r;
    if (st.enemy[tr][tc].id == 0) return;

    int atk_amt = src.atk;
    int behind_r = tr - 1;
    bool had_behind = (behind_r >= 0 && st.enemy[behind_r][tc].id != 0);
    int front_dmg = 0;
    deal_damage(st, ctx, true, sr, sc, false, tr, tc, atk_amt, false, suppress_black_virus_transform, &front_dmg);

    // chessRook_passive: single hit to originally covered back-row enemy using front post-shield damage
    // (before HP clamping). Under Checkmate 2x, deal_damage multiplies the passive hit again (4x uncapped,
    // 2 vs Red.ghst physical cap 1).
    if (pat == PAT_FRONT_PIERCING && front_dmg > 0 && effects_enabled(src) && had_behind) {
        if (st.enemy[behind_r][tc].id != 0 && st.enemy[behind_r][tc].hp > 0) {
            deal_damage(st, ctx, true, sr, sc, false, behind_r, tc, front_dmg, false, suppress_black_virus_transform);
        }
    }
}

static void on_enemy_spawned(BattleState& st, const ScenarioContext& ctx, int r, int c) {
    Unit& e = st.enemy[r][c];
    if (!effects_enabled(e)) return;
    if (e.kind == EK_CORRUPTED_BIT) {
        st.alert_val = 0;
        st.alert_level = 0;
        st.alert_warning = 0;
    } else if (e.kind == EK_IGNIS || e.kind == EK_GRAVITAS || e.kind == EK_CREO) {
        int amt = 0;
        for (int rr = 0; rr < BOARD_ROWS; ++rr)
            for (int cc = 0; cc < BOARD_COLS; ++cc)
                if (st.enemy[rr][cc].kind == e.kind) amt += st.enemy[rr][cc].hp;
        if (e.kind == EK_IGNIS) {
            attack_front_enemy(st, ctx, r, c, amt, 1, false, false);
        } else if (e.kind == EK_GRAVITAS) {
            damage_all_players(st, ctx, r, c, amt, true);
        } else {
            int rem = 0;
            for (int i = 0; i < amt; ++i) {
                if (st.deck_n > 0) { discard_player_card(st, st.deck[--st.deck_n]); rem++; }
            }
            if (rem < amt) damage_player_hp(st, ctx, amt - rem);
        }
    }
}

static inline void remove_executed_player_unit(BattleState& st, int r, int c) {
    Unit& u = st.player[r][c];
    if (u.id == 0) return;
    CardSlot cs{};
    cs.id = u.id;
    cs.flags = (u.flags & UF_EFFECTS_REMOVED) ? 1 : 0;
    if (u.flags & (UF_ABILITY | UF_VOLATILE)) {
        if (st.void_n < MAX_ZONE) st.void_zone[st.void_n++] = cs;
    } else {
        if (st.trash_n < MAX_ZONE) st.trash[st.trash_n++] = cs;
        if (u.id == CARD_KING) {
            st.terminal = 1;
            st.result = 2; // king_to_trash -> LOSE
        }
    }
    clear_unit(u);
}

static void process_deaths(BattleState& st, const ScenarioContext& ctx) {
    // Repeat until no dead units remain (handles chain deaths like Mine / Boss cleanup)
    for (int iter = 0; iter < 16 && !st.terminal; ++iter) {
        bool any = false;
        // Player deaths
        for (int r = 0; r < BOARD_ROWS && !st.terminal; ++r) {
            for (int c = 0; c < BOARD_COLS && !st.terminal; ++c) {
                Unit& u = st.player[r][c];
                if (u.id != 0 && u.hp <= 0) {
                    any = true;
                    bool is_soul = (u.kind == EK_SOUL);
                    remove_executed_player_unit(st, r, c);
                    if (is_soul) { st.terminal = 1; st.result = 2; }
                }
            }
        }
        // Enemy deaths (bottom-to-top, left-to-right)
        for (int r = BOARD_ROWS - 1; r >= 0 && !st.terminal; --r) {
            for (int c = 0; c < BOARD_COLS && !st.terminal; ++c) {
                Unit& e = st.enemy[r][c];
                if (e.id != 0 && e.hp <= 0) {
                    any = true;
                    uint16_t ek = e.kind;
                    uint16_t tid = e.id;
                    bool eff = effects_enabled(e);
                    bool is_boss = (e.flags & UF_IS_BOSS) != 0;
                    bool is_vol = (e.flags & UF_VOLATILE) != 0;

                    // Ignis/Gravitas/Creo revive once if max_hp < 2
                    if (eff && (ek == EK_IGNIS || ek == EK_GRAVITAS || ek == EK_CREO)) {
                        if (e.max_hp < 2) {
                            e.max_hp++;
                            e.hp = e.max_hp;
                            continue;
                        }
                        void_enemy_unit(st, r, c);
                        continue;
                    }

                    Unit dead_snap = e;
                    clear_unit(e);
                    if (!is_vol && st.enemy_trash_n < MAX_ENEMY_TRASH) {
                        st.enemy_trash[st.enemy_trash_n++] = {tid, st.turn_idx};
                    }

                    // _copy_white_talismans_from_death (matches enemy_effects.py:1439)
                    if (dead_snap.level >= 1 && ek != EK_WHITE_TLSM) {
                        for (int tr = BOARD_ROWS - 1; tr >= 0; --tr) {
                            for (int tc = 0; tc < BOARD_COLS; ++tc) {
                                Unit& tl = st.enemy[tr][tc];
                                if (tl.kind == EK_WHITE_TLSM && effects_enabled(tl)) {
                                    tl = dead_snap;
                                    tl.hp = std::max<int16_t>(1, dead_snap.hp);
                                }
                            }
                        }
                    }

                    if (eff) {
                        if (ek == EK_MINE) {
                            damage_all_players(st, ctx, r, c, 1, true);
                            for (int er = BOARD_ROWS - 1; er >= 0; --er)
                                for (int ec = 0; ec < BOARD_COLS; ++ec)
                                    if (st.enemy[er][ec].id != 0)
                                        deal_damage(st, ctx, false, r, c, false, er, ec, 1, true);
                        } else if (ek == EK_ARTILLERY) {
                            for (int er = 0; er < BOARD_ROWS; ++er)
                                for (int ec = 0; ec < BOARD_COLS; ++ec)
                                    if (st.enemy[er][ec].kind == EK_ARTILLERY) st.enemy[er][ec].atk++;
                        } else if (ek == EK_PATHOGEN) {
                            int hc = st.hand_n;
                            for (int i = 0; i < hc; ++i) discard_player_card(st, st.hand[i]);
                            st.hand_n = 0;
                            draw_cards(st, ctx, hc);
                        } else if (ek == EK_TRANCE) {
                            bool any_atk = false;
                            for (int er = BOARD_ROWS - 1; er >= 0; --er)
                                for (int ec = 0; ec < BOARD_COLS; ++ec)
                                    if (st.enemy[er][ec].id != 0 && st.enemy[er][ec].atk > 0) {
                                        any_atk = true;
                                        attack_front_enemy(st, ctx, er, ec, -1, 1, false, false);
                                    }
                            if (!any_atk) damage_player_hp(st, ctx, 1);
                        }
                        // Boss counters on enemy death (Plasma / Lorado)
                        for (int er = BOARD_ROWS - 1; er >= 0; --er) {
                            for (int ec = 0; ec < BOARD_COLS; ++ec) {
                                Unit& al = st.enemy[er][ec];
                                if (al.id == 0 || !effects_enabled(al)) continue;
                                if (al.kind == EK_PLASMA) {
                                    al.counter++;
                                    if (al.counter >= 8) {
                                        al.counter = 0;
                                        damage_all_players(st, ctx, er, ec, 1, true);
                                    }
                                } else if (al.kind == EK_LORADO) {
                                    al.counter++;
                                    if (al.counter >= 8) {
                                        al.counter = 0;
                                        for (int ar = BOARD_ROWS - 1; ar >= 0; --ar)
                                            for (int ac = 0; ac < BOARD_COLS; ++ac)
                                                if (st.enemy[ar][ac].id != 0)
                                                    attack_front_enemy(st, ctx, ar, ac, -1, 1, false, false);
                                    }
                                }
                            }
                        }
                        // Every eligible Zombie.mw copy triggers on this destruction;
                        // revive all of them up to the available empty slots.
                        if (ek != EK_ZOMBIE) {
                            for (;;) {
                                int empty_slots = 0;
                                for (int rr = 0; rr < BOARD_ROWS; ++rr)
                                    for (int cc = 0; cc < BOARD_COLS; ++cc)
                                        if (st.enemy[rr][cc].id == 0) empty_slots++;
                                if (empty_slots == 0) break;
                                int zi = -1;
                                for (int i = 0; i < st.enemy_trash_n; ++i) {
                                    uint16_t zt = st.enemy_trash[i].template_id;
                                    if (zt < ctx.template_count && ctx.templates[zt].kind == EK_ZOMBIE &&
                                        st.enemy_trash[i].destroyed_turn != st.turn_idx) {
                                        zi = i;
                                        break;
                                    }
                                }
                                if (zi < 0) break;
                                uint16_t zt = st.enemy_trash[zi].template_id;
                                for (int k = zi; k + 1 < st.enemy_trash_n; ++k)
                                    st.enemy_trash[k] = st.enemy_trash[k + 1];
                                st.enemy_trash_n--;
                                spawn_enemy_at(st, ctx, zt, -1, -1, -1, -1, -2);
                            }
                        }
                    }

                    // Boss death clears all boss summons immediately
                    if (is_boss) {
                        for (int rr = 0; rr < BOARD_ROWS; ++rr)
                            for (int cc = 0; cc < BOARD_COLS; ++cc)
                                if (st.enemy[rr][cc].id != 0 && (st.enemy[rr][cc].flags & UF_BOSS_SUMMON))
                                    clear_unit(st.enemy[rr][cc]);
                    }
                }
            }
        }
        if (!any) break;
    }
}

static void attack_front_enemy(BattleState& st, const ScenarioContext& ctx, int er, int ec, int amount_override,
                               int hits, bool is_magic, bool ignore_suspend) {
    for (int h = 0; h < hits && !st.terminal; ++h) {
        Unit& enemy = st.enemy[er][ec];
        if (enemy.id == 0 || enemy.hp <= 0) break;
        if (!ignore_suspend && enemy.suspend_turns > 0) break;

        int pr = front_most_row(st.player, ec);
        int amt = (amount_override >= 0) ? amount_override : static_cast<int>(enemy.atk);
        if (enemy.kind == EK_RED_VIRUS && pr >= 0 && !has_special_effects_player(st.player[pr][ec])) {
            amt += 10;
        }
        int dealt = 0;
        if (pr < 0) {
            int hp0 = st.player_hp;
            damage_player_hp(st, ctx, amt);
            dealt = hp0 - st.player_hp;
        } else {
            int hp0 = st.player[pr][ec].hp;
            deal_damage(st, ctx, false, er, ec, true, pr, ec, amt, is_magic);
            dealt = hp0 - st.player[pr][ec].hp;
        }

        // after_enemy_attack hooks
        if (effects_enabled(enemy)) {
            if (enemy.kind == EK_BLUE_WRM && dealt > 0 &&
                consume_unique_unit(enemy, st.turn_idx)) {
                for (int pc = 0; pc < BOARD_COLS; ++pc)
                    if ((er != pr || pc != ec) && st.player[er][pc].id != 0)
                        deal_damage(st, ctx, false, er, ec, true, er, pc, 1, true);
            } else if (enemy.kind == EK_CHANDELIER) {
                enemy.atk = enemy.base_atk;
            } else if (enemy.kind == EK_NOTE && pr >= 0 && st.player[pr][ec].hp > 0 &&
                       consume_unique_unit(enemy, st.turn_idx)) {
                damage_player_hp(st, ctx, 2);
            } else if (enemy.kind == EK_PERSEPHONE &&
                       consume_unique_unit(enemy, st.turn_idx)) {
                // Real-game rule: VOID all other EXPOSED player cards (attacked target & covered back-row survive!)
                int to_void[10][2];
                int vn = 0;
                for (int rr = BOARD_ROWS - 1; rr >= 0; --rr)
                    for (int cc = 0; cc < BOARD_COLS; ++cc) {
                        if (st.player[rr][cc].id == 0) continue;
                        if (rr == pr && cc == ec) continue;
                        if (!is_covered(st.player, rr, cc)) {
                            to_void[vn][0] = rr; to_void[vn][1] = cc; vn++;
                        }
                    }
                for (int i = 0; i < vn; ++i) void_player_unit(st, to_void[i][0], to_void[i][1]);
            } else if (enemy.kind == EK_DECIMA) {
                if (st.hand_n + count_player_units(st) >= count_enemy_units(st)) {
                    // [2] DECOMPILE all other cards on the field: send to the
                    // owner's trash without triggering destruction.  In
                    // particular, a decompiled player King does not lose.
                    for (int rr = BOARD_ROWS - 1; rr >= 0; --rr)
                        for (int cc = 0; cc < BOARD_COLS; ++cc) {
                            Unit& pu = st.player[rr][cc];
                            if (pu.id == 0) continue;
                            CardSlot cs{pu.id, 0, static_cast<uint8_t>((pu.flags & UF_EFFECTS_REMOVED) ? 1 : 0)};
                            if (pu.flags & (UF_ABILITY | UF_VOLATILE)) {
                                if (st.void_n < MAX_ZONE) st.void_zone[st.void_n++] = cs;
                            } else {
                                if (st.trash_n < MAX_ZONE) st.trash[st.trash_n++] = cs;
                            }
                            clear_unit(pu);
                        }
                    for (int rr = BOARD_ROWS - 1; rr >= 0; --rr)
                        for (int cc = 0; cc < BOARD_COLS; ++cc) {
                            if (rr == er && cc == ec) continue;
                            Unit& al = st.enemy[rr][cc];
                            if (al.id != 0) {
                                if (!(al.flags & UF_VOLATILE) && st.enemy_trash_n < MAX_ENEMY_TRASH)
                                    st.enemy_trash[st.enemy_trash_n++] = {al.id, -1};
                                clear_unit(al);
                            }
                        }
                }
            }
        }
    }
}

static void resolve_enemy_reactions(BattleState& st, const ScenarioContext& ctx) {
    int guard = 0;
    while (st.reactions_n > 0 && !st.terminal && guard++ < 16) {
        Reaction rx = st.reactions[0];
        for (int i = 0; i + 1 < st.reactions_n; ++i) st.reactions[i] = st.reactions[i + 1];
        st.reactions_n--;

        int sr = rx.src_cell / BOARD_COLS, sc = rx.src_cell % BOARD_COLS;
        Unit& src = st.enemy[sr][sc];
        if (src.id == 0 || !effects_enabled(src)) continue;

        if (rx.type == 1) {
            attack_front_enemy(st, ctx, sr, sc, rx.amount, 1, false, true);
        } else if (rx.type == 2) { // DAGGERS_ATTACK
            attack_front_enemy(st, ctx, sr, sc, -1, 1, false, false);
            if (src.daggers_bonus < 2) {
                src.daggers_bonus++;
                src.atk++;
            }
        } else if (rx.type == 3) { // PREDATOR_MOVE_ATTACK
            int tc = rx.tgt_cell % BOARD_COLS;
            if (st.enemy[0][tc].id != 0 && (sr != 0 || sc != tc)) {
                std::swap(st.enemy[0][tc], st.enemy[sr][sc]);
            } else if (sr != 0 || sc != tc) {
                st.enemy[0][tc] = st.enemy[sr][sc];
                clear_unit(st.enemy[sr][sc]);
            }
            attack_front_enemy(st, ctx, 0, tc, -1, 1, false, false);
        }
        process_deaths(st, ctx);
    }
}

static void resolve_enemy_manual(BattleState& st, const ScenarioContext& ctx, int er, int ec) {
    Unit& e = st.enemy[er][ec];
    if (e.id == 0 || !effects_enabled(e) || e.suspend_turns > 0) return;
    uint16_t k = e.kind;
    if (k == EK_RED_WRM || k == EK_ZOMBIE || k == EK_OBSERVER || k == EK_ZIRUS || k == EK_KATANA) {
        attack_front_enemy(st, ctx, er, ec, -1, 2, false, false);
    } else if (k == EK_PATHOGEN || k == EK_MIASMA) {
        damage_all_players(st, ctx, er, ec, 1, true);
    } else if (k == EK_BLACK_VIRUS) {
        damage_player_hp(st, ctx, 2);
    } else if (k == EK_CRYPT_CACHE) {
        void_enemy_unit(st, er, ec);
    } else if (k == EK_VENOM) {
        damage_player_hp(st, ctx, 3);
        e.hp = 0;
    } else if (k == EK_TRANCE) {
        bool any = false;
        for (int rr = BOARD_ROWS - 1; rr >= 0; --rr)
            for (int cc = 0; cc < BOARD_COLS; ++cc)
                if (st.enemy[rr][cc].id != 0 && st.enemy[rr][cc].atk > 0) {
                    any = true;
                    attack_front_enemy(st, ctx, rr, cc, -1, 1, false, false);
                }
        if (!any) damage_player_hp(st, ctx, 1);
    } else if (k == EK_PERSEPHONE) {
        int cnt = std::max<int>(1, e.atk);
        for (int i = 0; i < cnt; ++i) spawn_enemy_by_kind(st, ctx, EK_THORN, -1, -1, -1, static_cast<int16_t>(cnt));
        e.atk++;
    } else if (k == EK_LORADO) {
        int cnt = std::max(2, count_player_units(st));
        uint16_t sols[3] = {EK_SOLDIER_A, EK_SOLDIER_B, EK_SOLDIER_C};
        for (int i = 0; i < cnt; ++i) spawn_enemy_by_kind(st, ctx, sols[rng_randint(st.rng_state, 3)]);
        int hits = std::max<int>(1, e.counter);
        for (int i = 0; i < hits; ++i) attack_front_enemy(st, ctx, er, ec, -1, 1, false, false);
    } else if (k == EK_GRIFFIN) {
        // Trash -> deck -> shuffle -> push player board back (row 0 -> deck, row 1 -> row 0) -> draw to 5
        for (int i = 0; i < st.trash_n && st.deck_n < MAX_ZONE; ++i) st.deck[st.deck_n++] = st.trash[i];
        st.trash_n = 0;
        shuffle_deck(st);
        for (int c = 0; c < BOARD_COLS; ++c) {
            if (st.player[0][c].id != 0) {
                CardSlot cs{st.player[0][c].id, 0, static_cast<uint8_t>((st.player[0][c].flags & UF_EFFECTS_REMOVED) ? 1 : 0)};
                if (st.player[0][c].flags & (UF_VOLATILE | UF_ABILITY)) {
                    if (st.void_n < MAX_ZONE) st.void_zone[st.void_n++] = cs;
                } else {
                    if (st.deck_n < MAX_ZONE) st.deck[st.deck_n++] = cs;
                }
                clear_unit(st.player[0][c]);
            }
            if (st.player[1][c].id != 0) {
                st.player[0][c] = st.player[1][c];
                clear_unit(st.player[1][c]);
            }
        }
        if (st.hand_n < 5) draw_cards(st, ctx, 5 - st.hand_n);
    } else if (k == EK_AMATERASU) {
        int killed = 0;
        for (int rr = 0; rr < BOARD_ROWS; ++rr)
            for (int cc = 0; cc < BOARD_COLS; ++cc)
                if ((rr != er || cc != ec) && st.enemy[rr][cc].id != 0) {
                    st.enemy[rr][cc].hp = 0;
                    killed++;
                }
        if (killed > 0) damage_player_hp(st, ctx, killed * 2);
        for (int i = 0; i < 3; ++i) spawn_enemy_by_kind(st, ctx, EK_SPIRIT_EMBER);
        int amt = std::max<int>(1, e.counter);
        damage_all_players(st, ctx, er, ec, amt, true);
        e.counter = 0;
    } else if (k == EK_TSUKUYOMI) {
        int cnt = (e.counter == 4 || e.counter == 8) ? e.counter : 2;
        for (int i = 0; i < cnt; ++i) spawn_enemy_by_kind(st, ctx, EK_MOONLIGHT, -1, -1, e.atk, e.atk);
    } else if (k == EK_DECIMA) {
        // [3] Play all trash cards from top, filling slots front-row first,
        // left-to-right.  Leave remaining cards in trash if no slot is free.
        while (st.enemy_trash_n > 0) {
            int empty_r = -1, empty_c = -1;
            for (int rr = BOARD_ROWS - 1; rr >= 0 && empty_r < 0; --rr)
                for (int cc = 0; cc < BOARD_COLS; ++cc)
                    if (st.enemy[rr][cc].id == 0) { empty_r = rr; empty_c = cc; break; }
            if (empty_r < 0) break;
            uint16_t tid = st.enemy_trash[--st.enemy_trash_n].template_id;
            spawn_enemy_at(st, ctx, tid, empty_r, empty_c, -1, -1, -2);
        }
        uint16_t sp[3] = {EK_IGNIS, EK_GRAVITAS, EK_CREO};
        for (int i = 0; i < 3; ++i) {
            uint16_t tid = ctx.kind_to_template[sp[i]];
            if (tid != 0 && st.enemy_trash_n < MAX_ENEMY_TRASH) st.enemy_trash[st.enemy_trash_n++] = {tid, st.turn_idx};
        }
    } else if (k == EK_DEMETER) {
        int empty_p = 10 - count_player_units(st);
        spawn_enemy_by_kind(st, ctx, EK_BLACK_THORNS, -1, -1, -1, static_cast<int16_t>(std::max(1, empty_p * 2)));
        damage_all_players(st, ctx, er, ec, 1, true);
        e.counter = 3;
    } else if (k == EK_PLASMA) {
        if (e.manual_mode == 0) {
            e.manual_mode = 1;
            // Damage hand by 1
            int write = 0;
            for (int i = 0; i < st.hand_n; ++i) {
                CardSlot cs = st.hand[i];
                int hhp = (cs.hand_hp > 0) ? cs.hand_hp : get_card_base(cs.id).hp;
                hhp -= 1;
                if (hhp <= 0) discard_player_card(st, cs);
                else { cs.hand_hp = static_cast<int8_t>(hhp); st.hand[write++] = cs; }
            }
            st.hand_n = static_cast<uint8_t>(write);
        } else {
            e.manual_mode = 0;
            damage_all_players(st, ctx, er, ec, std::max<int>(1, e.counter), true);
        }
    } else if (k == EK_BOW) {
        attack_front_enemy(st, ctx, er, ec, 6, 1, false, false);
    } else if (k == EK_KUNAI) {
        damage_all_players(st, ctx, er, ec, 1, false);
    } else if (k == EK_REMI) {
        for (int i = 0; i < 3; ++i) {
            int pos = spawn_enemy_by_kind(st, ctx, EK_NOTE);
            if (pos >= 0) st.enemy[pos / BOARD_COLS][pos % BOARD_COLS].counter = static_cast<int16_t>(1 + rng_randint(st.rng_state, 2));
        }
        for (int rr = 0; rr < BOARD_ROWS; ++rr)
            for (int cc = 0; cc < BOARD_COLS; ++cc) {
                if (st.player[rr][cc].id != 0) st.player[rr][cc].counter = std::min<int16_t>(2, st.player[rr][cc].counter + 1);
                if (st.enemy[rr][cc].id != 0) st.enemy[rr][cc].counter = std::min<int16_t>(2, st.enemy[rr][cc].counter + 1);
            }
    } else if (k == EK_MASTER_KOBO) {
        int cnt = e.counter > 0 ? 3 : 2;
        uint16_t ms[4] = {EK_KATANA, EK_BOW, EK_KUNAI, EK_LANTERN};
        for (int i = 0; i < cnt; ++i) spawn_enemy_by_kind(st, ctx, ms[rng_randint(st.rng_state, 4)]);
        e.counter = 5;
    } else if (k == EK_BLACK_TLSM) {
        Unit& pu = st.player[er][ec];
        if (pu.id != 0) {
            if (has_special_effects_player(pu)) { pu.flags |= UF_EFFECTS_REMOVED; pu.counter = 0; }
            else { pu.hp = 0; }
        }
    } else if (k == EK_TREASURE) {
        int cnt = std::max<int>(1, e.counter);
        for (int i = 0; i < cnt; ++i) spawn_enemy_by_kind(st, ctx, EK_CURSE);
        e.counter = static_cast<int16_t>(std::min<int>(8, e.counter + 1));
    } else {
        attack_front_enemy(st, ctx, er, ec, -1, std::max<int>(1, e.attack_hits), false, false);
    }
}

static inline void start_wave(BattleState& st, const ScenarioContext& ctx, int w_idx) {
    if (w_idx < 0 || w_idx >= ctx.wave_count) return;
    const WaveSpec& w = ctx.waves[w_idx];
    bool nav_wave = false;
    for (int i = 0; i < w.spawn_count; ++i) {
        const SpawnSpec& sp = w.spawns[i];
        if (sp.template_id < ctx.template_count && ctx.templates[sp.template_id].kind == EK_NAVIGATION) {
            nav_wave = true;
            break;
        }
    }
    if (nav_wave) {
        // Route selector appears: Alert is cleared first; choosing the route
        // is one action, so the post-choice state starts at Alert 1.
        st.alert_val = 0;
        st.alert_level = 0;
        st.alert_warning = 0;
    }
    for (int i = 0; i < w.spawn_count; ++i) {
        const SpawnSpec& sp = w.spawns[i];
        int r = sp.row, c = sp.col;
        if (st.enemy[r][c].id != 0) {
            // Find nearest empty slot
            int best_d = 999, br = -1, bc = -1;
            for (int rr = 0; rr < BOARD_ROWS; ++rr)
                for (int cc = 0; cc < BOARD_COLS; ++cc)
                    if (st.enemy[rr][cc].id == 0) {
                        int d = std::abs(rr - r) + std::abs(cc - c);
                        if (d < best_d) { best_d = d; br = rr; bc = cc; }
                    }
            if (br < 0) continue;
            r = br; c = bc;
        }
        const EnemyTemplate& t = ctx.templates[sp.template_id];
        int16_t base_cd = (sp.cd_override == -2) ? t.default_cd : sp.cd_override;
        int16_t cd = base_cd;
        if (base_cd >= 0) {
            cd = static_cast<int16_t>(std::max(0, static_cast<int>(base_cd) - static_cast<int>(st.alert_level) * ctx.alert_cd_red_per_level));
        }
        if (t.kind == EK_CORRUPTED_BIT) cd = 3;
        if (t.kind == EK_NAVIGATION) {
            // Born at 6; the route-choice action ticks it to 5.
            cd = 5;
        }
        st.enemy[r][c] = make_enemy_unit(ctx, sp.template_id, cd);
        on_enemy_spawned(st, ctx, r, c);
    }
    if (nav_wave) {
        st.alert_val = 1;
        st.alert_level = compute_alert_level(1);
        st.alert_warning = 0;
    }
}

static inline void check_wave_clear(BattleState& st, const ScenarioContext& ctx) {
    if (st.terminal || count_enemy_units(st) > 0) return;
    st.wave_idx++;
    if (st.wave_idx < ctx.wave_count) {
        start_wave(st, ctx, st.wave_idx);
    } else {
        st.terminal = 1;
        st.result = 1; // WIN
    }
}

static inline void void_player_cards_by_id(BattleState& st, uint16_t card_id, int keep_r = -1, int keep_c = -1) {
    // Matches enemy_effects.py:_void_player_cards_by_def_id (Observer.sc):
    // all same-name cards except the card that triggered the effect.
    int w = 0;
    for (int i = 0; i < st.hand_n; ++i) {
        if (st.hand[i].id == card_id) {
            if (st.void_n < MAX_ZONE) st.void_zone[st.void_n++] = st.hand[i];
        } else st.hand[w++] = st.hand[i];
    }
    st.hand_n = static_cast<uint8_t>(w);
    w = 0;
    for (int i = 0; i < st.deck_n; ++i) {
        if (st.deck[i].id == card_id) {
            if (st.void_n < MAX_ZONE) st.void_zone[st.void_n++] = st.deck[i];
        } else st.deck[w++] = st.deck[i];
    }
    st.deck_n = static_cast<uint8_t>(w);
    w = 0;
    for (int i = 0; i < st.trash_n; ++i) {
        if (st.trash[i].id == card_id) {
            if (st.void_n < MAX_ZONE) st.void_zone[st.void_n++] = st.trash[i];
        } else st.trash[w++] = st.trash[i];
    }
    st.trash_n = static_cast<uint8_t>(w);
    for (int r = BOARD_ROWS - 1; r >= 0; --r)
        for (int c = 0; c < BOARD_COLS; ++c)
            if (st.player[r][c].id == card_id && !(r == keep_r && c == keep_c)) void_player_unit(st, r, c);
}

static void trigger_player_effect_activation(BattleState& st, const ScenarioContext& ctx,
                                             uint16_t source_card_id, int src_r, int src_c) {
    // Mirrors enemy_effects.py:on_player_effect_triggered.  Both enemy types
    // are visited front-row first; Guillotine is UNIQUE once per turn.
    for (int r = BOARD_ROWS - 1; r >= 0; --r) {
        for (int c = 0; c < BOARD_COLS; ++c) {
            Unit& e = st.enemy[r][c];
            if (e.id == 0 || !effects_enabled(e)) continue;
            if (e.kind == EK_GUILLOTINE && count_player_units(st) >= 5 &&
                consume_unique_unit(e, st.turn_idx)) {
                damage_all_players(st, ctx, r, c, 2, true);
            }
            if (e.kind == EK_OBSERVER) {
                void_player_cards_by_id(st, source_card_id, src_r, src_c);
            }
        }
    }
}

static void resolve_player_manual(BattleState& st, const ScenarioContext& ctx, int sr, int sc, int tr, int tc) {
    Unit& src = st.player[sr][sc];
    if (src.id == 0) return;
    uint16_t src_card_id = src.id;
    // Observer / Guillotine trigger on player effect activation (BEFORE_MANUAL)
    trigger_player_effect_activation(st, ctx, src_card_id, sr, sc);
    process_deaths(st, ctx);
    if (st.terminal || st.player[sr][sc].id == 0 || st.player[sr][sc].hp <= 0) return;
    if (src.id == CARD_QUEEN) {
        uint8_t ts[10];
        int tn = legal_targets_for_pattern(st, sr, sc, PAT_ALL_ENEMIES, ts);
        for (int i = 0; i < tn; ++i) {
            int er = ts[i] / BOARD_COLS, ec = ts[i] % BOARD_COLS;
            if (st.enemy[er][ec].id != 0) deal_damage(st, ctx, true, sr, sc, false, er, ec, 1, true);
        }
    } else if (src.id == CARD_KING) {
        CardSlot cs{src.id, 0, static_cast<uint8_t>((src.flags & UF_EFFECTS_REMOVED) ? 1 : 0)};
        clear_unit(src);
        if (st.deck_n < MAX_ZONE) st.deck[st.deck_n++] = cs;
        shuffle_deck(st);
        draw_cards(st, ctx, 1);
        if (ctx.king_shuffle_after_draw) shuffle_deck(st);
    } else if (tr >= 0 && tc >= 0 && st.enemy[tr][tc].id != 0) {
        attack_target_player(st, ctx, sr, sc, tr, tc, manual_pattern_of(src.id));
    }
}

// Execute one legal action in-place (mirrors env.py:search_step)
static bool step_action(BattleState& st, const ScenarioContext& ctx, const Action& act,
                        bool stop_after_player = false) {
    if (st.terminal) return false;
    bool consumes_turn = true;

    switch (act.type) {
        case ACT_PLAY_CARD: {
            if (act.a >= st.hand_n || act.b >= BOARD_ROWS || act.c >= BOARD_COLS) return false;
            if (st.player[act.b][act.c].id != 0) return false;
            CardSlot card = st.hand[act.a];
            for (int i = act.a; i + 1 < st.hand_n; ++i) st.hand[i] = st.hand[i + 1];
            st.hand_n--;
            st.player[act.b][act.c] = make_player_unit(card, ctx);

            // on_player_card_played hooks
            for (int r = BOARD_ROWS - 1; r >= 0; --r) {
                for (int c = 0; c < BOARD_COLS; ++c) {
                    Unit& e = st.enemy[r][c];
                    if (e.id == 0 || !effects_enabled(e)) continue;
                    if (e.kind == EK_DAGGERS &&
                        consume_unique_unit(e, st.turn_idx)) {
                        queue_reaction(st, 2, r, c, 0, 0, -1);
                    } else if (e.kind == EK_DEMETER && e.counter > 0 &&
                               consume_unique_unit(e, st.turn_idx)) {
                        queue_reaction(st, 1, r, c, 0, 0, -1);
                    } else if (e.kind == EK_AMATERASU &&
                               consume_unique_unit(e, st.turn_idx)) {
                        int16_t v = std::max<int16_t>(1, e.counter);
                        spawn_enemy_by_kind(st, ctx, EK_SPIRIT_EMBER, -1, -1, v, v);
                        e.counter++;
                    } else if (e.kind == EK_TSUKUYOMI) {
                        advance_tsukuyomi(e);
                    }
                }
            }
            process_deaths(st, ctx);
            if (st.terminal || st.player[act.b][act.c].id == 0 || st.player[act.b][act.c].hp <= 0) break;

            // INITIALIZE effects activate observer/guillotine triggers.  Only
            // cards with an actual INITIALIZE effect do so.
            Unit& pu = st.player[act.b][act.c];
            if ((pu.flags & UF_EFFECTS_REMOVED) == 0 &&
                (pu.id == CARD_KING || pu.id == CARD_KNIGHT ||
                 pu.id == CARD_BISHOP || pu.id == CARD_QUEEN)) {
                trigger_player_effect_activation(st, ctx, pu.id, act.b, act.c);
                process_deaths(st, ctx);
                if (st.terminal || st.player[act.b][act.c].id == 0 ||
                    st.player[act.b][act.c].hp <= 0) {
                    break;
                }
            }
            // INIT effects
            pu = st.player[act.b][act.c];
            if ((pu.flags & UF_EFFECTS_REMOVED) == 0) {
                if (pu.id == CARD_KING) {
                    int missing[7] = {};
                    int miss_total = count_missing_chess_cards(st, missing);
                    if (st.trash_n > 0 || miss_total > 0) {
                        pu.atk = static_cast<int16_t>(pu.atk + std::min<int>(st.trash_n, 20));
                        st.trash_n = 0;
                        // Remove restored chess cards from void; keep non-deck tokens (Checkmate, Black.virus)
                        int wv = 0;
                        for (int i = 0; i < st.void_n; ++i) {
                            if (!is_chess_card(st.void_zone[i].id))
                                st.void_zone[wv++] = st.void_zone[i];
                        }
                        st.void_n = static_cast<uint8_t>(wv);
                        for (int i = 0; i < st.deck_n; ++i) {
                            st.deck[i].hand_hp = 0;
                            st.deck[i].flags = 0;
                        }
                        for (int id = CARD_PAWN; id <= CARD_KING; ++id) {
                            for (int k = 0; k < missing[id] && st.deck_n < MAX_ZONE; ++k) {
                                st.deck[st.deck_n++] = CardSlot{static_cast<uint16_t>(id), 0, 0};
                            }
                        }
                        shuffle_deck(st);
                        int to_draw = std::max(0, static_cast<int>(ctx.starting_hand_size) - static_cast<int>(st.hand_n));
                        draw_cards(st, ctx, to_draw);
                    }
                } else if (pu.id == CARD_KNIGHT) {
                    uint8_t ts[4];
                    if (legal_targets_for_pattern(st, act.b, act.c, PAT_FRONT, ts) > 0) {
                        attack_target_player(st, ctx, act.b, act.c, ts[0] / BOARD_COLS, ts[0] % BOARD_COLS, PAT_FRONT);
                    }
                } else if (pu.id == CARD_BISHOP) {
                    for (int rr = 0; rr < BOARD_ROWS; ++rr)
                        for (int cc = 0; cc < BOARD_COLS; ++cc)
                            if (st.player[rr][cc].id != 0)
                                st.player[rr][cc].hp = std::min(st.player[rr][cc].max_hp, static_cast<int16_t>(st.player[rr][cc].hp + 1));
                } else if (pu.id == CARD_QUEEN) {
                    resolve_queen_init(st, ctx, act.b, act.c);
                }
            }

            CardBase cb = get_card_base(card.id);
            if (cb.quick && !ctx.pawn_quick_consumes_turn) consumes_turn = false;
            break;
        }
        case ACT_NORMAL_ATTACK: {
            int sr = act.a / BOARD_COLS, sc = act.a % BOARD_COLS;
            int tr = act.b / BOARD_COLS, tc = act.b % BOARD_COLS;
            Unit& src = st.player[sr][sc];
            if (src.id == 0 || !(src.flags & UF_ACTIVE) || src.atk <= 0) return false;
            attack_target_player(st, ctx, sr, sc, tr, tc, normal_pattern_of(src.id));
            if (st.player[sr][sc].id != 0) st.player[sr][sc].flags &= ~UF_ACTIVE;
            break;
        }
        case ACT_MANUAL_EFFECT: {
            int sr = act.a / BOARD_COLS, sc = act.a % BOARD_COLS;
            Unit& src = st.player[sr][sc];
            if (src.id == 0 || !(src.flags & UF_ACTIVE) || !(src.flags & UF_HAS_MANUAL)) return false;
            int tr = (act.b == 255) ? -1 : (act.b / BOARD_COLS);
            int tc = (act.b == 255) ? -1 : (act.b % BOARD_COLS);
            resolve_player_manual(st, ctx, sr, sc, tr, tc);
            if (st.player[sr][sc].id != 0) {
                st.player[sr][sc].flags &= ~UF_ACTIVE;
                st.player[sr][sc].flags |= UF_MANUAL_USED;
            }
            break;
        }
        case ACT_MANUAL_FROM_TRASH: {
            if (act.a >= st.trash_n || st.trash[act.a].id != CARD_KING) return false;
            CardSlot cs = st.trash[act.a];
            for (int i = act.a; i + 1 < st.trash_n; ++i) st.trash[i] = st.trash[i + 1];
            st.trash_n--;
            // The King card is already removed from trash so Observer will
            // void only the other copies when this BEFORE_MANUAL activates.
            trigger_player_effect_activation(st, ctx, CARD_KING, -1, -1);
            process_deaths(st, ctx);
            if (st.deck_n < MAX_ZONE) st.deck[st.deck_n++] = cs;
            shuffle_deck(st);
            draw_cards(st, ctx, 1);
            if (ctx.king_shuffle_after_draw) shuffle_deck(st);
            break;
        }
        case ACT_MOVE_PROGRAM: {
            int sr = act.a / BOARD_COLS, sc = act.a % BOARD_COLS;
            if (st.player[sr][sc].id == 0 || act.b >= BOARD_ROWS || act.c >= BOARD_COLS) return false;
            if (sr == static_cast<int>(act.b) && sc == static_cast<int>(act.c)) return false;
            Unit moved_copy = st.player[sr][sc];
            st.player[sr][sc] = st.player[act.b][act.c];
            st.player[act.b][act.c] = moved_copy;
            // on_card_moved hooks
            Unit& moved = st.player[act.b][act.c];
            for (int r = BOARD_ROWS - 1; r >= 0; --r) {
                for (int c = 0; c < BOARD_COLS; ++c) {
                    Unit& e = st.enemy[r][c];
                    if (e.id == 0 || !effects_enabled(e)) continue;
                    if (e.kind == EK_CHANDELIER && consume_unique_unit(e, st.turn_idx)) {
                        e.atk++;
                    } else if (e.kind == EK_BLACK_THORNS) {
                        deal_damage(st, ctx, false, r, c, true, act.b, act.c, 1, true);
                    } else if (e.kind == EK_PREDATOR && moved.hp < moved.max_hp &&
                               consume_unique_unit(e, st.turn_idx)) {
                        queue_reaction(st, 3, r, c, act.b, act.c, -1);
                    } else if (e.kind == EK_DECIMA &&
                               consume_unique_unit(e, st.turn_idx)) {
                        int orr = r, occ = c;
                        int nr = r, nc = c;
                        random_move_unit(st, false, nr, nc);
                        if (st.enemy_trash_n > 0 && st.enemy[orr][occ].id == 0) {
                            uint16_t tid = st.enemy_trash[--st.enemy_trash_n].template_id;
                            spawn_enemy_at(st, ctx, tid, orr, occ, -1, -1, -2);
                        }
                    }
                }
            }
            break;
        }
        case ACT_EXECUTE_ROW: {
            int row = act.a;
            if (row < 0 || row >= BOARD_ROWS) return false;
            bool any = false;
            for (int c = 0; c < BOARD_COLS; ++c) if (st.player[row][c].id != 0) any = true;
            if (!any) return false;
            // Phase 1: attacks left-to-right
            for (int c = 0; c < BOARD_COLS && !st.terminal; ++c) {
                if (st.player[row][c].id != 0 && st.enemy[row][c].id != 0) {
                    attack_target_player(st, ctx, row, c, row, c, PAT_FRONT, true);
                }
            }
            // Phase 2: resolve deaths & reactions while row still on board
            if (!st.terminal) {
                for (int c = 0; c < BOARD_COLS && !st.terminal; ++c) {
                    if (st.player[row][c].kind == EK_VENOM && effects_enabled(st.player[row][c])) {
                        damage_player_hp(st, ctx, 2);
                    }
                }
                process_deaths(st, ctx);
                resolve_enemy_reactions(st, ctx);
            }
            // Phase 3: clear remaining cards & grant charge
            if (!st.terminal) {
                for (int c = 0; c < BOARD_COLS && !st.terminal; ++c) {
                    if (st.player[row][c].id != 0) {
                        int16_t lv = st.player[row][c].level;
                        remove_executed_player_unit(st, row, c);
                        st.ability_charge = std::min(st.ability_charge_max, static_cast<int16_t>(st.ability_charge + lv));
                        process_deaths(st, ctx);
                    }
                }
            }
            break;
        }
        case ACT_TURN_DRAW: {
            if (st.draw_cd > 0) return false;
            draw_cards(st, ctx, 1);
            for (int r = 0; r < BOARD_ROWS; ++r)
                for (int c = 0; c < BOARD_COLS; ++c)
                    if (st.enemy[r][c].kind == EK_TSUKUYOMI && effects_enabled(st.enemy[r][c]))
                        advance_tsukuyomi(st.enemy[r][c]);
            for (int r = 0; r < BOARD_ROWS; ++r)
                for (int c = 0; c < BOARD_COLS; ++c)
                    if (st.player[r][c].id != 0) {
                        st.player[r][c].flags |= UF_ACTIVE;
                        st.player[r][c].flags &= ~UF_MANUAL_USED;
                    }
            st.draw_cd = ctx.turn_draw_cd_start;
            break;
        }
        case ACT_PLAY_CHECKMATE: {
            if (st.ability_charge < ctx.checkmate_cost) return false;
            if (act.b >= BOARD_ROWS || act.c >= BOARD_COLS || st.player[act.b][act.c].id != 0) return false;
            st.ability_charge = static_cast<int16_t>(st.ability_charge - ctx.checkmate_cost);
            CardSlot cm{CARD_CHECKMATE, 0, 2};
            st.player[act.b][act.c] = make_player_unit(cm, ctx);
            st.inside_checkmate = 1;
            st.dmg_mult = ctx.checkmate_dmg_mult;
            // Checkmate's ability is an INITIALIZE effect and activates
            // Observer/Guillotine triggers.
            trigger_player_effect_activation(st, ctx, CARD_CHECKMATE, act.b, act.c);
            process_deaths(st, ctx);
            if (st.terminal) break;
            // Snapshot board manual sources in front-to-back, left-to-right order.
            int srcs[10][2];
            int sn = 0;
            for (int r = BOARD_ROWS - 1; r >= 0; --r)
                for (int c = 0; c < BOARD_COLS; ++c)
                    if (st.player[r][c].id != 0 && (st.player[r][c].flags & UF_HAS_MANUAL)) {
                        srcs[sn][0] = r; srcs[sn][1] = c; sn++;
                    }
            for (int i = 0; i < sn && !st.terminal; ++i) {
                int sr = srcs[i][0], sc = srcs[i][1];
                Unit& su = st.player[sr][sc];
                if (su.id == 0 || !(su.flags & UF_HAS_MANUAL)) continue;
                Pattern pat = manual_pattern_of(su.id);
                int tr = -1, tc = -1;
                if (pat != PAT_ALL_ENEMIES && pat != PAT_NONE) {
                    uint8_t ts[10];
                    int tn = legal_targets_for_pattern(st, sr, sc, pat, ts);
                    if (tn == 0) continue;
                    // Pick highest-priority target (Boss first, else lowest CD / highest HP; avoid Trance/Viruses)
                    int best_t = ts[0];
                    int best_sc = -99999;
                    for (int j = 0; j < tn; ++j) {
                        int er = ts[j] / BOARD_COLS, ec = ts[j] % BOARD_COLS;
                        const Unit& en = st.enemy[er][ec];
                        int scv = ((en.flags & UF_IS_BOSS) ? 1000 : 0) + en.hp * 5 - (en.cd >= 0 ? en.cd * 10 : 0);
                        if (effects_enabled(en)) {
                            if (en.kind == EK_TRANCE) scv -= 600;
                            else if (en.kind == EK_BLACK_VIRUS || en.kind == EK_BLUE_VIRUS || en.kind == EK_PURPLE_VIRUS) scv -= 400;
                        }
                        if (scv > best_sc) { best_sc = scv; best_t = ts[j]; }
                    }
                    tr = best_t / BOARD_COLS; tc = best_t % BOARD_COLS;
                }
                resolve_player_manual(st, ctx, sr, sc, tr, tc);
                if (ctx.checkmate_changes_active && st.player[sr][sc].id != 0) {
                    st.player[sr][sc].flags &= ~UF_ACTIVE;
                    st.player[sr][sc].flags |= UF_MANUAL_USED;
                }
                process_deaths(st, ctx);
            }
            st.dmg_mult = 1;
            st.inside_checkmate = 0;
            break;
        }
        case ACT_PASS:
            if (st.draw_cd <= 0) return false;
            break;
        default:
            return false;
    }

    process_deaths(st, ctx);
    resolve_enemy_reactions(st, ctx);

    // Damage-measurement mode: stop after the player's action and immediate
    // reactions, before decrementing Alert/countdowns or running the enemy turn.
    if (stop_after_player) return true;

    // End player turn
    if (consumes_turn && !st.terminal) {
        // Alert end-of-turn
        if (ctx.alert_enabled) {
            if (st.alert_dec_this_turn) {
                st.alert_dec_this_turn = 0;
            } else if (st.alert_warning && st.alert_val >= ctx.alert_max) {
                int dmg = std::max<int>(ctx.alert_penalty_min_dmg, static_cast<int>(std::ceil(st.player_hp * ctx.alert_penalty_ratio)));
                st.player_hp = static_cast<int16_t>(st.player_hp - dmg);
                st.alert_val = 0;
                st.alert_level = 0;
                st.alert_warning = 0;
                st.alert_penalties_taken++;
                if (st.player_hp <= 0) { st.player_hp = 0; st.terminal = 1; st.result = 2; }
            } else {
                st.alert_val = std::min(ctx.alert_max, static_cast<int16_t>(st.alert_val + 1));
                st.alert_level = compute_alert_level(st.alert_val);
                if (st.alert_val >= ctx.alert_max) st.alert_warning = 1;
            }
        }
        if (!st.terminal) {
            // Enemy turn starts here: the game clears ENEMY_TRASH before
            // decrementing/executing enemy countdowns.
            st.enemy_trash_n = 0;
            // Tick enemy countdowns (bottom-to-top, left-to-right)
            int ready[10][2];
            int rn = 0;
            for (int r = BOARD_ROWS - 1; r >= 0; --r) {
                for (int c = 0; c < BOARD_COLS; ++c) {
                    Unit& e = st.enemy[r][c];
                    if (e.id != 0 && e.cd >= 0) {
                        e.cd--;
                        if (e.cd <= 0) { ready[rn][0] = r; ready[rn][1] = c; rn++; }
                    }
                }
            }
            for (int i = 0; i < rn && !st.terminal; ++i) {
                int er = ready[i][0], ec = ready[i][1];
                Unit& e = st.enemy[er][ec];
                if (e.id == 0 || e.suspend_turns > 0) continue;
                if (e.kind == EK_CORRUPTED_BIT) {
                    st.alert_val = 0; st.alert_level = 0; st.alert_warning = 0;
                    clear_unit(e);
                    continue;
                }
                if ((e.flags & UF_HAS_MANUAL) && (e.flags & UF_IS_BOSS)) {
                    int mc = std::max<int>(1, e.module_count);
                    if (e.boss_act_idx < mc) {
                        resolve_enemy_manual(st, ctx, er, ec);
                        bool has_atk = (e.atk > 0 || (e.flags & UF_CAN_INC_ATK));
                        e.boss_act_idx = (e.boss_act_idx + 1 >= mc && !has_atk) ? 0 : static_cast<int8_t>(e.boss_act_idx + 1);
                    } else {
                        attack_front_enemy(st, ctx, er, ec, -1, 1, false, false);
                        e.boss_act_idx = 0;
                    }
                } else if (e.flags & UF_HAS_MANUAL) {
                    resolve_enemy_manual(st, ctx, er, ec);
                } else {
                    attack_front_enemy(st, ctx, er, ec, -1, std::max<int>(1, e.attack_hits), false, false);
                }
                if (st.enemy[er][ec].id != 0 && st.enemy[er][ec].cd_after >= 0) {
                    st.enemy[er][ec].cd = st.enemy[er][ec].cd_after;
                }
                process_deaths(st, ctx);
            }
            st.alert_dec_this_turn = 0;
            // on_turn_end
            for (int r = 0; r < BOARD_ROWS; ++r)
                for (int c = 0; c < BOARD_COLS; ++c) {
                    Unit& e = st.enemy[r][c];
                    if (e.id == 0) continue;
                    if (e.suspend_turns > 0) e.suspend_turns--;
                    if (e.kind == EK_ZIRA_FIRST && effects_enabled(e)) e.hp = e.max_hp;
                }
            check_wave_clear(st, ctx);
        }
    } else if (!st.terminal) {
        check_wave_clear(st, ctx);
    }

    st.action_idx++;
    if (consumes_turn) {
        st.turn_idx++;
        if (act.type != ACT_TURN_DRAW && st.draw_cd > 0) st.draw_cd--;
    }
    return true;
}

// Generate all legal actions (mirrors env.py:get_legal_actions)
static int gen_legal_actions(const BattleState& st, const ScenarioContext& ctx, Action* out, bool include_moves = true) {
    if (st.terminal) return 0;
    int n = 0;
    uint8_t empty[10][2];
    int en = 0;
    for (int r = 0; r < BOARD_ROWS; ++r)
        for (int c = 0; c < BOARD_COLS; ++c)
            if (st.player[r][c].id == 0) { empty[en][0] = static_cast<uint8_t>(r); empty[en][1] = static_cast<uint8_t>(c); en++; }

    for (uint8_t hi = 0; hi < st.hand_n; ++hi) {
        for (int e = 0; e < en && n < MAX_LEGAL_ACTIONS; ++e) {
            out[n++] = {ACT_PLAY_CARD, hi, empty[e][0], empty[e][1]};
        }
    }
    for (int r = 0; r < BOARD_ROWS; ++r) {
        for (int c = 0; c < BOARD_COLS; ++c) {
            const Unit& u = st.player[r][c];
            if (u.id == 0 || !(u.flags & UF_ACTIVE)) continue;
            uint8_t scell = static_cast<uint8_t>(r * BOARD_COLS + c);
            if (u.atk > 0 && is_chess_card(u.id)) {
                uint8_t ts[10];
                int tn = legal_targets_for_pattern(st, r, c, normal_pattern_of(u.id), ts);
                for (int i = 0; i < tn && n < MAX_LEGAL_ACTIONS; ++i)
                    out[n++] = {ACT_NORMAL_ATTACK, scell, ts[i], 0};
            }
            if (u.flags & UF_HAS_MANUAL) {
                Pattern mp = manual_pattern_of(u.id);
                if (mp == PAT_ALL_ENEMIES || mp == PAT_NONE) {
                    if (n < MAX_LEGAL_ACTIONS) out[n++] = {ACT_MANUAL_EFFECT, scell, 255, 0};
                } else {
                    uint8_t ts[10];
                    int tn = legal_targets_for_pattern(st, r, c, mp, ts);
                    for (int i = 0; i < tn && n < MAX_LEGAL_ACTIONS; ++i)
                        out[n++] = {ACT_MANUAL_EFFECT, scell, ts[i], 0};
                }
            }
        }
    }
    for (uint8_t ti = 0; ti < st.trash_n && n < MAX_LEGAL_ACTIONS; ++ti) {
        if (st.trash[ti].id == CARD_KING) out[n++] = {ACT_MANUAL_FROM_TRASH, ti, 0, 0};
    }
    if (include_moves) {
        for (int r = 0; r < BOARD_ROWS; ++r) {
            for (int c = 0; c < BOARD_COLS; ++c) {
                if (st.player[r][c].id == 0) continue;
                uint8_t scell = static_cast<uint8_t>(r * BOARD_COLS + c);
                for (uint8_t dr = 0; dr < BOARD_ROWS && n < MAX_LEGAL_ACTIONS; ++dr) {
                    for (uint8_t dc = 0; dc < BOARD_COLS && n < MAX_LEGAL_ACTIONS; ++dc) {
                        if (dr == r && dc == c) continue;
                        out[n++] = {ACT_MOVE_PROGRAM, scell, dr, dc};
                    }
                }
            }
        }
    }
    for (uint8_t r = 0; r < BOARD_ROWS && n < MAX_LEGAL_ACTIONS; ++r) {
        bool has_any = false;
        for (int c = 0; c < BOARD_COLS; ++c) if (st.player[r][c].id != 0) { has_any = true; break; }
        if (has_any) out[n++] = {ACT_EXECUTE_ROW, r, 0, 0};
    }
    if (st.draw_cd <= 0 && n < MAX_LEGAL_ACTIONS) {
        out[n++] = {ACT_TURN_DRAW, 0, 0, 0};
    }
    if (st.ability_charge >= ctx.checkmate_cost) {
        for (int e = 0; e < en && n < MAX_LEGAL_ACTIONS; ++e)
            out[n++] = {ACT_PLAY_CHECKMATE, 0, empty[e][0], empty[e][1]};
    }
    // PASS means "end the turn".  When Turn Draw is due (countdown 0), the
    // actual game forces TURN_DRAW and does not offer PASS.
    if (st.draw_cd > 0 && n < MAX_LEGAL_ACTIONS) out[n++] = {ACT_PASS, 0, 0, 0};
    return n;
}

} // namespace qp
