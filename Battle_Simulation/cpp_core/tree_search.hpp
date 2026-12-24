#pragma once

// Pure DFS tree-search mode (A/B experiment).
//
// The main engine keeps a global layer beam (see por_search.hpp).  This file
// adds a second, genuinely depth-first tree search with:
//   * explicit DFS path frames (action, state, depth),
//   * bit-state hashing for cycle / transposition filtering,
//   * generalized lexicographic symmetry breaking (shared filter_actions),
//   * path-carried sleep sets based on the existing action POR keys,
//   * proven-dead outcome propagation (used by the nogood layer in v2).
//
// Root-action scoring is deliberately simple in this first version: no exact
// root-draw chance node and no crisis CVaR tail yet.  It is an A/B baseline.

#include "por_search.hpp"

#include <cstring>

namespace qp {

static constexpr int TREE_MAX_BRANCH = 16;

struct TreeFeatureVec {
    uint64_t static_sig;
    int hp;
    int alert;
    int charge;
    int draw_cd;
};

struct TreeNogood {
    uint64_t static_sig;
    int hp;
    int alert;
    int charge;
    int draw_cd;
    bool use_charge;
    bool use_draw_cd;
};

static inline uint64_t tree_zone_sig(const CardSlot* cards, int n) {
    uint8_t cnt[8] = {};
    for (int i = 0; i < n; ++i) {
        uint16_t id = cards[i].id;
        cnt[id < 8 ? id : 7]++;
    }
    uint64_t h = 0;
    for (int i = 0; i < 8; ++i) h |= (uint64_t(cnt[i]) << (i * 8));
    return h;
}

// Public state fingerprint used by nogoods.  It intentionally excludes global
// HP/alert/charge/draw_cd (those become threshold features) but includes wave,
// both boards and the four public zone multisets.  No deck order is included.
static inline uint64_t tree_static_sig(const BattleState& st, bool use_mirror) {
    uint64_t hb0 = hash_board_side(st, false);
    uint64_t hb = use_mirror ? std::min(hb0, hash_board_side(st, true)) : hb0;
    uint64_t h = hb;
    h = fnv_mix(h, uint64_t(uint8_t(st.wave_idx)));
    h = fnv_mix(h, tree_zone_sig(st.hand, st.hand_n));
    h = fnv_mix(h, tree_zone_sig(st.deck, st.deck_n));
    h = fnv_mix(h, tree_zone_sig(st.trash, st.trash_n));
    h = fnv_mix(h, tree_zone_sig(st.void_zone, st.void_n));
    return h;
}

static inline TreeFeatureVec tree_feature_vec(const BattleState& st, bool use_mirror) {
    TreeFeatureVec f{};
    f.static_sig = tree_static_sig(st, use_mirror);
    f.hp = st.player_hp;
    f.alert = st.alert_val;
    f.charge = st.ability_charge;
    f.draw_cd = st.draw_cd;
    return f;
}

static inline bool tree_nogood_match(const TreeNogood& ng, const TreeFeatureVec& f) {
    if (f.static_sig != ng.static_sig) return false;
    if (f.hp > ng.hp) return false;
    if (f.alert < ng.alert) return false;
    if (ng.use_charge && f.charge > ng.charge) return false;
    if (ng.use_draw_cd && f.draw_cd < ng.draw_cd) return false;
    return true;
}



struct TreeChildSlot {
    BattleState st;
    Action act;
    uint32_t next_por;
    int last_move_src;
    uint64_t seed;
    double static_val;
};

struct TreeChildBuf {
    TreeChildSlot slots[TREE_MAX_BRANCH];
    int n;
};

struct TreeDfsOutcome {
    double value;
    double nonclear_value; // max over leaves that are not raw wave-clear leaves
    int dead_leaves;
    int total_leaves;
    bool win;
    bool dead_proven;
    bool complete;
    bool used_draw;
    int jump_to; // >=0: propagate conflict-directed backjump to this depth
};

class TreeDfsSearcher {
public:
    const BattleState& root;
    const ScenarioContext& ctx;
    const SearchConfig& cfg;
    const EvalWeights& ew;
    uint64_t step_seed;
    int wave_stop;
    int depth_limit;
    int branch_width;
    int node_limit;
    int main_budget;
    int used;
    int max_depth_reached;
    int root_idx;
    int passed_dead_nodes;
    VisitedTable visited;
    std::vector<TreeChildBuf> bufs;
    BattleState root_clear_state[MAX_LEGAL_ACTIONS];
    double root_clear_raw[MAX_LEGAL_ACTIONS];
    uint8_t root_has_clear[MAX_LEGAL_ACTIONS];
    std::vector<TreeFeatureVec> path_feat;
    std::vector<TreeNogood> nogoods;
    std::vector<TreeFeatureVec> live_samples;

    TreeDfsSearcher(const BattleState& root_, const ScenarioContext& ctx_, const SearchConfig& cfg_,
                    const EvalWeights& ew_, uint64_t seed_, int wave_stop_, int depth_limit_,
                    int branch_width_, int main_budget_)
        : root(root_), ctx(ctx_), cfg(cfg_), ew(ew_), step_seed(seed_), wave_stop(wave_stop_),
          depth_limit(depth_limit_), branch_width(branch_width_), node_limit(main_budget_),
          main_budget(main_budget_), used(0), max_depth_reached(0), root_idx(0), passed_dead_nodes(0) {
        bufs.resize(static_cast<size_t>(depth_limit + 2));
        int lg = cfg.bitstate_bits_log < 16 ? 16 : (cfg.bitstate_bits_log > 22 ? 22 : cfg.bitstate_bits_log);
        visited.init(cfg.use_bitstate_hash != 0, lg, 8192);
        path_feat.resize(static_cast<size_t>(depth_limit + 2));
    }

    inline bool use_ng() const { return cfg.use_nogoods != 0; }

    inline void add_live_sample(const TreeFeatureVec& f) {
        if (!use_ng()) return;
        if (live_samples.size() < 128) live_samples.push_back(f);
    }

    inline TreeNogood make_nogood(const TreeFeatureVec& f) const {
        TreeNogood ng{};
        ng.static_sig = f.static_sig;
        ng.hp = f.hp;
        ng.alert = f.alert;
        ng.charge = f.charge;
        ng.draw_cd = f.draw_cd;
        ng.use_charge = true;
        ng.use_draw_cd = true;
        // Greedy feature minimization against the live states seen so far in
        // this root-action subtree.  The public static signature + HP + alert
        // are the core critical features; tempo resources may be dropped.
        for (int opt = 0; opt < 2; ++opt) {
            TreeNogood trial = ng;
            if (opt == 0) trial.use_charge = false;
            else trial.use_draw_cd = false;
            bool hits_live = false;
            for (const auto& lv : live_samples) {
                if (tree_nogood_match(trial, lv)) {
                    hits_live = true;
                    break;
                }
            }
            if (!hits_live) ng = trial;
        }
        return ng;
    }

    // v0: the current node/child state already satisfies ng.  Walk the current
    // DFS path upward while ancestors still satisfy it; the first depth of the
    // matching suffix is where the unsolvable clause became unavoidable.
    inline int find_jump_target(const TreeNogood& ng, int child_depth, int current_depth) const {
        int k = child_depth;
        for (int i = current_depth; i >= 0; --i) {
            if (i >= static_cast<int>(path_feat.size())) break;
            if (tree_nogood_match(ng, path_feat[static_cast<size_t>(i)])) k = i;
            else break;
        }
        return k > 0 ? k - 1 : 0;
    }

    inline double time_penalty(const BattleState& s, int depth) const {
        int dt = std::max<int>(0, static_cast<int>(s.turn_idx) - static_cast<int>(root.turn_idx));
        return 12.0 * static_cast<double>(dt) + 1.5 * static_cast<double>(depth);
    }

    inline double static_value(const BattleState& s, int depth) const {
        return public_value(s, ew) - time_penalty(s, depth);
    }

    inline void insert_child(TreeChildBuf& buf, const BattleState& st, const Action& act,
                             uint32_t next_por, int last_move_src, uint64_t seed, double sv) {
        int limit = branch_width < 1 ? 1 : (branch_width > TREE_MAX_BRANCH ? TREE_MAX_BRANCH : branch_width);
        int n = buf.n;
        if (n < limit) {
            int pos = n;
            while (pos > 0 && buf.slots[pos - 1].static_val < sv) {
                buf.slots[pos] = buf.slots[pos - 1];
                --pos;
            }
            TreeChildSlot& dst = buf.slots[pos];
            dst.st = st;
            dst.act = act;
            dst.next_por = next_por;
            dst.last_move_src = last_move_src;
            dst.seed = seed;
            dst.static_val = sv;
            buf.n = n + 1;
        } else if (limit > 0 && sv > buf.slots[limit - 1].static_val) {
            int pos = limit - 1;
            while (pos > 0 && buf.slots[pos - 1].static_val < sv) {
                buf.slots[pos] = buf.slots[pos - 1];
                --pos;
            }
            TreeChildSlot& dst = buf.slots[pos];
            dst.st = st;
            dst.act = act;
            dst.next_por = next_por;
            dst.last_move_src = last_move_src;
            dst.seed = seed;
            dst.static_val = sv;
        }
    }

    TreeDfsOutcome dfs(const BattleState& st, int depth, uint32_t last_por, int last_move_src,
                       const TreeSleepSet& sleep, uint64_t path_seed) {
        TreeDfsOutcome out{};
        out.value = VAL_MIN;
        out.nonclear_value = -1e18;
        out.dead_leaves = 0;
        out.total_leaves = 0;
        out.win = false;
        out.dead_proven = false;
        out.complete = true;
        out.used_draw = false;
        out.jump_to = -1;
        if (depth > max_depth_reached) max_depth_reached = depth;

        if (st.terminal) {
            if (st.result == 1) {
                out.value = VAL_MAX;
                out.nonclear_value = VAL_MAX;
                out.win = true;
                return out;
            }
            out.value = VAL_MIN;
            out.nonclear_value = VAL_MIN;
            out.dead_leaves = 1;
            out.total_leaves = 1;
            out.dead_proven = true;
            return out;
        }
        if (depth >= depth_limit) {
            out.value = static_value(st, depth);
            out.nonclear_value = out.value;
            out.total_leaves = 1;
            out.complete = false;
            return out;
        }
        if (used >= node_limit) {
            out.value = static_value(st, depth);
            out.nonclear_value = out.value;
            out.total_leaves = 1;
            out.complete = false;
            return out;
        }

        TreeFeatureVec self_feat{};
        if (use_ng()) {
            self_feat = tree_feature_vec(st, cfg.use_symmetry != 0);
            path_feat[static_cast<size_t>(depth)] = self_feat;
        }

        FilteredAction acts[MAX_LEGAL_ACTIONS];
        const bool use_sleep = cfg.use_sleep_sets != 0 && cfg.use_por != 0;
        int an = filter_actions(st, ctx, acts, cfg.use_symmetry != 0, cfg.use_por != 0,
                                cfg.use_unreach != 0, use_sleep ? 0 : last_por, last_move_src,
                                true, true, cfg.use_general_symmetry != 0);

        // Collect all enabled non-barrier POR keys at this node for sleep-set updates.
        uint32_t all_keys[MAX_LEGAL_ACTIONS];
        int all_key_n = 0;
        if (use_sleep) {
            for (int i = 0; i < an; ++i) {
                uint32_t k = acts[i].next_por_key;
                if (k != 0 && all_key_n < MAX_LEGAL_ACTIONS) all_keys[all_key_n++] = k;
            }
        }

        TreeChildBuf& buf = bufs[static_cast<size_t>(depth)];
        buf.n = 0;
        bool any_outcome = false;
        bool all_dead = true;
        bool complete = true;
        bool sleep_skipped = false;
        bool any_draw = false;
        int candidate_count = 0;
        double best = -1e18;

        for (int i = 0; i < an; ++i) {
            if (used >= node_limit) {
                complete = false;
                all_dead = false;
                break;
            }
            const Action& act = acts[i].act;
            uint32_t ak = acts[i].next_por_key;
            if (use_sleep && tree_sleep_has(sleep, ak)) {
                sleep_skipped = true;
                continue;
            }
            uint64_t aseed = path_seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(i + 1)) ^
                             (4099ULL * static_cast<uint64_t>(depth + 1));
            BattleState ch;
            if (!step_action_zero_leak(st, ctx, act, aseed, ew, ch, used, wave_stop)) continue;
            any_outcome = true;
            const bool action_draw = is_draw_action(st, act);
            if (action_draw) any_draw = true;
            if (ch.terminal) {
                if (ch.result == 1) {
                    if (use_ng()) add_live_sample(tree_feature_vec(ch, cfg.use_symmetry != 0));
                    out.value = VAL_MAX;
                    out.nonclear_value = VAL_MAX;
                    out.win = true;
                    out.dead_leaves = 0;
                    out.total_leaves = 0;
                    out.used_draw = any_draw;
                    return out;
                }
                out.dead_leaves++;
                out.total_leaves++;
                if (best < VAL_MIN) best = VAL_MIN;
                if (out.nonclear_value < VAL_MIN) out.nonclear_value = VAL_MIN;
                continue;
            }
            if (wave_stop >= 0 && ch.wave_idx > wave_stop) {
                BattleState clean = ch;
                std::memset(clean.enemy, 0, sizeof(clean.enemy));
                double v = static_value(clean, depth + 1);
                if (use_ng()) add_live_sample(tree_feature_vec(clean, cfg.use_symmetry != 0));
                if (v > best) best = v;
                out.total_leaves++;
                all_dead = false;
                if (!root_has_clear[root_idx] || v > root_clear_raw[root_idx]) {
                    root_clear_raw[root_idx] = v;
                    root_clear_state[root_idx] = clean;
                    root_has_clear[root_idx] = 1;
                }
                continue;
            }
            if (depth + 1 >= depth_limit) {
                double v = static_value(ch, depth + 1);
                if (use_ng()) add_live_sample(tree_feature_vec(ch, cfg.use_symmetry != 0));
                if (v > best) best = v;
                if (v > out.nonclear_value) out.nonclear_value = v;
                out.total_leaves++;
                all_dead = false;
                complete = false;
                continue;
            }
            if (use_ng() && !nogoods.empty()) {
                TreeFeatureVec cf = tree_feature_vec(ch, cfg.use_symmetry != 0);
                bool matched = false;
                int best_target = -1;
                for (const auto& ng : nogoods) {
                    if (!tree_nogood_match(ng, cf)) continue;
                    int t = find_jump_target(ng, depth + 1, depth);
                    if (!matched || t > best_target) {
                        matched = true;
                        best_target = t;
                    }
                }
                if (matched) {
                    if (best_target < depth) {
                        TreeDfsOutcome jr{};
                        jr.value = VAL_MIN;
                        jr.nonclear_value = VAL_MIN;
                        jr.dead_leaves = 1;
                        jr.total_leaves = 1;
                        jr.complete = false;
                        jr.used_draw = any_draw;
                        jr.jump_to = best_target;
                        return jr;
                    }
                    out.dead_leaves++;
                    out.total_leaves++;
                    if (out.nonclear_value < VAL_MIN) out.nonclear_value = VAL_MIN;
                    if (best < VAL_MIN) best = VAL_MIN;
                    continue;
                }
            }
            uint64_t hk = public_canonical_hash(ch, cfg.use_symmetry != 0);
            if (visited.contains(hk)) {
                // Transposition / cycle.  Do not expand again, and do not claim a proof.
                all_dead = false;
                complete = false;
                continue;
            }
            visited.insert(hk);
            double sv = static_value(ch, depth + 1);
            candidate_count++;
            insert_child(buf, ch, act, ak,
                         (act.type == ACT_MOVE_PROGRAM) ? static_cast<int>(act.b * BOARD_COLS + act.c) : -1,
                         aseed, sv);
        }

        if (!any_outcome) {
            out.value = static_value(st, depth);
            out.nonclear_value = out.value;
            out.total_leaves = 1;
            out.complete = false;
            out.used_draw = any_draw;
            return out;
        }

        // Recurse into the kept (top-K by static heuristic) children.
        for (int ci = 0; ci < buf.n; ++ci) {
            if (used >= node_limit) {
                complete = false;
                all_dead = false;
                break;
            }
            TreeChildSlot& slot = buf.slots[ci];
            TreeSleepSet child_sleep{};
            child_sleep.n = 0;
            if (use_sleep) {
                if (slot.next_por == 0) {
                    child_sleep.n = 0;
                } else {
                    child_sleep = sleep;
                    for (int ki = 0; ki < all_key_n; ++ki) {
                        if (all_keys[ki] > slot.next_por) tree_sleep_push(child_sleep, all_keys[ki]);
                    }
                }
            }
            TreeDfsOutcome cr = dfs(slot.st, depth + 1, slot.next_por, slot.last_move_src,
                                    child_sleep, slot.seed);
            if (cr.win) return cr;
            if (cr.jump_to >= 0) {
                out.used_draw = out.used_draw || cr.used_draw;
                if (cr.jump_to < depth) {
                    TreeDfsOutcome jr{};
                    jr.value = VAL_MIN;
                    jr.nonclear_value = VAL_MIN;
                    jr.dead_leaves = 1;
                    jr.total_leaves = 1;
                    jr.complete = false;
                    jr.used_draw = out.used_draw || any_draw;
                    jr.jump_to = cr.jump_to;
                    return jr;
                }
                // Conflict conditions first appeared at this child state.  Treat
                // this child as a dead leaf and keep trying siblings.
                out.dead_leaves++;
                out.total_leaves++;
                if (out.nonclear_value < VAL_MIN) out.nonclear_value = VAL_MIN;
                if (best < VAL_MIN) best = VAL_MIN;
                continue;
            }
            if (cr.value > best) best = cr.value;
            if (cr.nonclear_value > out.nonclear_value) out.nonclear_value = cr.nonclear_value;
            out.dead_leaves += cr.dead_leaves;
            out.total_leaves += cr.total_leaves;
            out.used_draw = out.used_draw || cr.used_draw;
            if (!(cr.complete && cr.dead_proven)) {
                all_dead = false;
                complete = complete && cr.complete;
            }
        }
        // Discarding a non-terminal child, or skipping one via a sleep-set, means
        // this subtree is not a complete proof of loss.
        if (candidate_count > buf.n || sleep_skipped) {
            complete = false;
            all_dead = false;
        }

        if (best <= -1e17) {
            out.value = static_value(st, depth);
            out.nonclear_value = out.value;
            out.total_leaves = 1;
            out.complete = false;
            out.used_draw = any_draw || out.used_draw;
            return out;
        }
        out.value = best;
        out.complete = complete;
        out.used_draw = any_draw || out.used_draw;
        out.dead_proven = complete && all_dead && out.total_leaves > 0;
        if (out.dead_proven) {
            passed_dead_nodes++;
            if (use_ng() && !out.used_draw) {
                TreeNogood ng = make_nogood(self_feat);
                if (nogoods.size() < 128) nogoods.push_back(ng);
                if (cfg.use_backjump) {
                    out.jump_to = find_jump_target(ng, depth, depth);
                }
            }
        }
        return out;
    }

    SearchOutcome run() {
        SearchOutcome out{};
        out.best_score = VAL_MIN;
        FilteredAction root_acts[MAX_LEGAL_ACTIONS];
        const bool use_sleep = cfg.use_sleep_sets != 0 && cfg.use_por != 0;
        int ran = filter_actions(root, ctx, root_acts, cfg.use_symmetry != 0, cfg.use_por != 0,
                                 cfg.use_unreach != 0, 0, -1, true, true,
                                 cfg.use_general_symmetry != 0);
        if (ran == 0) {
            Action raw[MAX_LEGAL_ACTIONS];
            int rn = gen_legal_actions(root, ctx, raw, true);
            if (rn > 0) out.best_action = raw[0];
            return out;
        }
        uint32_t root_keys[MAX_LEGAL_ACTIONS];
        int root_key_n = 0;
        if (use_sleep) {
            for (int i = 0; i < ran; ++i) {
                uint32_t k = root_acts[i].next_por_key;
                if (k != 0 && root_key_n < MAX_LEGAL_ACTIONS) root_keys[root_key_n++] = k;
            }
        }
        const uint64_t root_hk = public_canonical_hash(root, cfg.use_symmetry != 0);
        double root_val[MAX_LEGAL_ACTIONS];
        int root_dead[MAX_LEGAL_ACTIONS] = {};
        int root_total[MAX_LEGAL_ACTIONS] = {};
        uint8_t root_has[MAX_LEGAL_ACTIONS] = {};
        int root_draw_idxs[8];
        int rdn = 0;
        int budgets = std::max(1, main_budget);
        const bool crisis = (cfg.enable_crisis_cvar != 0) && (cfg.always_cvar != 0 || is_crisis_state(root));
        const bool use_ech = (cfg.enable_enemy_chance_tree != 0);
        out.used_crisis_cvar = crisis ? 1 : 0;
        TreeFeatureVec root_feat{};
        if (use_ng()) {
            root_feat = tree_feature_vec(root, cfg.use_symmetry != 0);
            path_feat[0] = root_feat;
        }
        for (int i = 0; i < ran; ++i) {
            root_val[i] = VAL_MIN;
            root_has_clear[i] = 0;
            root_clear_raw[i] = VAL_MIN;
        }

        for (int i = 0; i < ran; ++i) {
            int roots_left = ran - i;
            int remaining = budgets - used;
            if (remaining <= 0) break;
            int share = std::max(1, remaining / roots_left);
            node_limit = std::min(budgets, used + share);
            root_idx = i;
            if (is_draw_action(root, root_acts[i].act) && rdn < 8) root_draw_idxs[rdn++] = i;
            if (use_ng()) {
                nogoods.clear();
                live_samples.clear();
                add_live_sample(root_feat);
            }
            visited.clear();
            visited.insert(root_hk);

            uint64_t rseed = step_seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(i + 1));
            BattleState ch;
            if (!step_action_zero_leak(root, ctx, root_acts[i].act, rseed, ew, ch, used, wave_stop)) continue;
            if (ch.terminal) {
                if (ch.result == 1) {
                    out.best_action = root_acts[i].act;
                    out.best_score = VAL_MAX;
                    out.reached_depth = 1;
                    return out;
                }
                root_val[i] = VAL_MIN;
                root_dead[i] = 1;
                root_total[i] = 1;
                root_has[i] = 1;
                continue;
            }
            if (wave_stop >= 0 && ch.wave_idx > wave_stop) {
                BattleState clean = ch;
                std::memset(clean.enemy, 0, sizeof(clean.enemy));
                double raw_v = static_value(clean, 1);
                root_clear_raw[i] = raw_v;
                root_clear_state[i] = clean;
                root_has_clear[i] = 1;
                if (!use_ech) {
                    root_val[i] = raw_v;
                    root_has[i] = 1;
                }
                root_total[i] = 1;
                continue;
            }
            if (use_ng()) add_live_sample(tree_feature_vec(ch, cfg.use_symmetry != 0));
            uint64_t hk = public_canonical_hash(ch, cfg.use_symmetry != 0);
            if (visited.contains(hk)) {
                root_val[i] = static_value(ch, 1);
                root_total[i] = 1;
                root_has[i] = 1;
                continue;
            }
            visited.insert(hk);
            TreeSleepSet rs{};
            rs.n = 0;
            if (use_sleep) {
                uint32_t ak = root_acts[i].next_por_key;
                if (ak != 0) {
                    for (int ki = 0; ki < root_key_n; ++ki) {
                        if (root_keys[ki] > ak) tree_sleep_push(rs, root_keys[ki]);
                    }
                }
            }
            TreeDfsOutcome r = dfs(ch, 1, use_sleep ? 0 : root_acts[i].next_por_key,
                                   (root_acts[i].act.type == ACT_MOVE_PROGRAM)
                                       ? static_cast<int>(root_acts[i].act.b * BOARD_COLS + root_acts[i].act.c)
                                       : -1,
                                   rs, rseed);
            if (r.win) {
                out.best_action = root_acts[i].act;
                out.best_score = VAL_MAX;
                out.reached_depth = std::max(1, max_depth_reached);
                return out;
            }
            if (r.jump_to >= 0) {
                root_val[i] = VAL_MIN;
                root_dead[i] = 1;
                root_total[i] = 1;
                root_has[i] = 1;
                continue;
            }
            if (use_ech) {
                root_val[i] = r.nonclear_value;
                if (r.nonclear_value > -1e17) root_has[i] = 1;
            } else {
                root_val[i] = r.value;
                root_has[i] = 1;
            }
            root_dead[i] = r.dead_leaves;
            root_total[i] = r.total_leaves;
        }

        // Deferred next-wave chance evaluation for the best wave-clear state of
        // each root action (same spare-budget schedule as the layer engine).
        if (use_ech && wave_stop >= 0) {
            int clr_idxs[MAX_LEGAL_ACTIONS];
            int cln = 0;
            for (int i = 0; i < ran; ++i) if (root_has_clear[i]) clr_idxs[cln++] = i;
            if (cln > 0) {
                std::sort(clr_idxs, clr_idxs + cln, [&](int a, int b) { return root_clear_raw[a] > root_clear_raw[b]; });
                // The DFS main tree uses the full node_cap; add a separate
                // 25% next-wave reserve (the layer engine's spare budget) so the
                // original evaluation tails stay intact while DFS goes deeper.
                const int tail_cap = cfg.node_cap + cfg.node_cap / 4;
                int spare = std::max(0, tail_cap - used);
                int nw_depth = 1, nw_beam = 4, max_deep = 0;
                if (spare >= 140000) { nw_depth = 4; nw_beam = 8; max_deep = 4; }
                else if (spare >= 60000) { nw_depth = 3; nw_beam = 6; max_deep = 4; }
                else if (spare >= 15000) { nw_depth = 2; nw_beam = 6; max_deep = 3; }
                int nw_threads = std::max(1, std::min(cfg.num_threads, 16));
                for (int ci = 0; ci < cln; ++ci) {
                    int r_idx = clr_idxs[ci];
                    bool deep = (ci < max_deep) && (used < tail_cap);
                    int rd = deep ? nw_depth : 1;
                    int rb = deep ? nw_beam : 4;
                    double wv = eval_anonymous_next_wave_chance(root_clear_state[r_idx], ctx, used, ew, rd, rb,
                                                                deep ? nw_threads : 1, cfg.s1horizon_wave_limit);
                    int dt_clr = std::max<int>(0, static_cast<int>(root_clear_state[r_idx].turn_idx) -
                                                  static_cast<int>(root.turn_idx));
                    wv -= 12.0 * static_cast<double>(dt_clr);
                    if (!root_has[r_idx] || wv > root_val[r_idx]) {
                        root_val[r_idx] = wv;
                        root_has[r_idx] = 1;
                    }
                }
            }
        }

        double cur_alpha = VAL_MIN;
        for (int i = 0; i < ran; ++i) {
            if (root_has[i] && root_dead[i] > 0 && root_total[i] > 0) {
                root_val[i] += ew.dead_leaf_penalty * static_cast<double>(root_dead[i]) /
                               static_cast<double>(root_total[i]);
            }
            if (root_has[i] && root_val[i] > cur_alpha) cur_alpha = root_val[i];
        }

        // Exact zero-leakage stratified root-draw chance node (same scoring as
        // the layer-beam engine so the A/B comparison isolates the traversal).
        if (rdn > 0) {
            int deck_cnt[7] = {};
            int total_deck = 0;
            for (int i = 0; i < root.deck_n; ++i) {
                if (is_chess_card(root.deck[i].id)) {
                    deck_cnt[root.deck[i].id]++;
                    total_deck++;
                }
            }
            const uint16_t worst_first[6] = {CARD_PAWN, CARD_KNIGHT, CARD_BISHOP, CARD_ROOK, CARD_QUEEN, CARD_KING};
            double v_here = public_value(root, ew);
            double star1_ub = std::min(VAL_MAX, v_here + 320.0);
            std::stable_sort(root_draw_idxs, root_draw_idxs + rdn, [&](int a, int b) {
                int pa = (root_acts[a].act.type == ACT_MANUAL_EFFECT) ? 0 : (root_acts[a].act.type == ACT_TURN_DRAW ? 1 : 2);
                int pb = (root_acts[b].act.type == ACT_MANUAL_EFFECT) ? 0 : (root_acts[b].act.type == ACT_TURN_DRAW ? 1 : 2);
                return pa < pb;
            });
            const int draw_roll_d = std::min(3, std::max(2, cfg.crisis_post_depth));
            const int draw_roll_b = 5;
            const bool draw_use_ech = (cfg.draw_enemy_chance != 0) && use_ech;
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
                        if (cfg.enable_star1 && !crisis && wn > 0 && cur_alpha > VAL_MIN) {
                            if (acc_ev + rem_p * star1_ub <= cur_alpha) {
                                pruned = true;
                                break;
                            }
                        }
                        BattleState w = clone_and_scrub(root, step_seed + 997ULL * r_idx + 131ULL * ci, cid);
                        if (step_action(w, ctx, d_act)) {
                            used++;
                            int sub_nodes = 0;
                            double wv = rollout_world_pareto(w, ctx, draw_roll_d, draw_roll_b, sub_nodes, ew, wave_stop, draw_use_ech, cfg.s1horizon_wave_limit);
                            if (cfg.draw_time_penalty != 0) wv -= time_penalty(w, 1);
                            used += sub_nodes;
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
                        double merged = root_has[r_idx] ? (0.65 * root_val[r_idx] + 0.35 * dsc) : dsc;
                        root_val[r_idx] = std::max(merged, dsc);
                        root_has[r_idx] = 1;
                        if (root_val[r_idx] > cur_alpha) cur_alpha = root_val[r_idx];
                    }
                } else {
                    int m = std::max(4, std::min(cfg.num_crisis_worlds, 12));
                    int par_nodes = 0;
                    #pragma omp parallel for num_threads(std::max(1, cfg.num_threads)) reduction(+:par_nodes) if(cfg.num_threads > 1 && m >= 4)
                    for (int k = 0; k < m; ++k) {
                        BattleState w = clone_and_scrub(root, step_seed + 1009ULL * r_idx + 7919ULL * k, 0);
                        if (step_action(w, ctx, d_act)) {
                            int sn = 1;
                            scores[k] = rollout_world_pareto(w, ctx, draw_roll_d, draw_roll_b, sn, ew, wave_stop, draw_use_ech, cfg.s1horizon_wave_limit);
                            if (cfg.draw_time_penalty != 0) scores[k] -= time_penalty(w, 1);
                            par_nodes += sn;
                        } else {
                            scores[k] = VAL_MIN;
                        }
                        weights[k] = 1.0 / static_cast<double>(m);
                    }
                    used += par_nodes;
                    double dsc = aggregate_risk_averse_cpp(scores, weights, m, ew.cvar_alpha, ew.cvar_weight, ew.cvar_std_weight);
                    double merged = root_has[r_idx] ? (0.65 * root_val[r_idx] + 0.35 * dsc) : dsc;
                    root_val[r_idx] = std::max(merged, dsc);
                    root_has[r_idx] = 1;
                    if (root_val[r_idx] > cur_alpha) cur_alpha = root_val[r_idx];
                }
            }
        }

        int cands[MAX_LEGAL_ACTIONS];
        int cn = 0;
        for (int i = 0; i < ran; ++i) if (root_has[i]) cands[cn++] = i;
        if (cn == 0) {
            out.best_action = root_acts[0].act;
            out.best_score = public_value(root, ew);
            out.nodes_expanded = used;
            out.reached_depth = max_depth_reached;
            out.frontier_size = 0;
            out.pareto_pruned = 0;
            return out;
        }
        std::sort(cands, cands + cn, [&](int a, int b) { return root_val[a] > root_val[b]; });

        if (crisis && cn >= 2 && cfg.num_crisis_worlds >= 2) {
            int top_c = std::min(cn, 4);
            int m = std::max(4, std::min(cfg.num_crisis_worlds, 12));
            double best_u = -1e18;
            int best_r = cands[0];
            for (int ci = 0; ci < top_c; ++ci) {
                int r_idx = cands[ci];
                const Action& act = root_acts[r_idx].act;
                if (cfg.crisis_draw_verify == 0 && is_draw_action(root, act)) {
                    if (root_val[r_idx] > best_u) {
                        best_u = root_val[r_idx];
                        best_r = r_idx;
                    }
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
                        scores[k] = rollout_world_pareto(w, ctx, std::max(1, cfg.crisis_post_depth), 6, sn, ew, wave_stop, use_ech, cfg.s1horizon_wave_limit);
                    } else {
                        scores[k] = VAL_MIN;
                    }
                    weights[k] = 1.0 / static_cast<double>(m);
                    par_nodes += sn;
                }
                used += par_nodes;
                double ra_u = aggregate_risk_averse_cpp(scores, weights, m, ew.cvar_alpha, ew.cvar_weight, ew.cvar_std_weight);
                double c_blend = ew.crisis_cvar_blend;
                double comb = (1.0 - c_blend) * root_val[r_idx] + c_blend * ra_u;
                if (comb > best_u) {
                    best_u = comb;
                    best_r = r_idx;
                }
            }
            out.best_action = root_acts[best_r].act;
            out.best_score = best_u;
            out.nodes_expanded = used;
            out.reached_depth = max_depth_reached;
            out.frontier_size = 0;
            out.pareto_pruned = 0;
            return out;
        }

        out.best_action = root_acts[cands[0]].act;
        out.best_score = root_val[cands[0]];
        out.nodes_expanded = used;
        out.reached_depth = max_depth_reached;
        out.frontier_size = 0;
        out.pareto_pruned = 0;
        return out;
    }
};

static SearchOutcome search_best_action_tree(const BattleState& root, const ScenarioContext& ctx,
                                              const SearchConfig& cfg, uint64_t step_seed) {
    const EvalWeights& ew = cfg.use_custom_weights ? cfg.weights : default_eval_weights();
    int depth_limit = cfg.tree_depth_limit;
    if (depth_limit <= 0) depth_limit = (cfg.max_depth > 0 ? cfg.max_depth : 256);
    if (depth_limit > 512) depth_limit = 512;
    int branch = cfg.tree_branch_width;
    if (branch <= 0) branch = 4;
    if (branch > TREE_MAX_BRANCH) branch = TREE_MAX_BRANCH;
    // The layer engine leaves ~25% of node_cap as a next-wave reserve that is
    // often unused.  The DFS main tree uses the full node_cap and keeps the
    // same next-wave reserve as an additional tail budget.
    int main_budget = std::max(1, cfg.node_cap - 64);
    int wave_stop = cfg.stop_at_wave_clear ? static_cast<int>(root.wave_idx) : -1;
    TreeDfsSearcher s(root, ctx, cfg, ew, step_seed, wave_stop, depth_limit, branch, main_budget);
    return s.run();
}

} // namespace qp
