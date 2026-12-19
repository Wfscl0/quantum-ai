#include "por_search.hpp"
#include "tree_search.hpp"

#include <chrono>
#include <cstring>

#ifdef _WIN32
#define QP_EXPORT extern "C" __declspec(dllexport)
#else
#define QP_EXPORT extern "C"
#endif

namespace {
struct EpisodeResult {
    int result;          // 0=TRUNC, 1=WIN, 2=LOSE
    int wave_1idx;
    int hp;
    int peak_rook_atk;
    int steps;
    int crisis_steps;
    int total_nodes;
    int pareto_pruned;
    double elapsed_ms;
};

struct AblationLayer {
    int depth;
    int expanded;
    int survivors;
    int pareto_pruned;
};
} // namespace

QP_EXPORT int qp_sizeof_state() { return static_cast<int>(sizeof(qp::BattleState)); }
QP_EXPORT int qp_sizeof_context() { return static_cast<int>(sizeof(qp::ScenarioContext)); }
QP_EXPORT int qp_sizeof_weights() { return static_cast<int>(sizeof(qp::EvalWeights)); }
QP_EXPORT int qp_sizeof_search_config() { return static_cast<int>(sizeof(qp::SearchConfig)); }
QP_EXPORT int qp_num_eval_features() { return qp::NUM_EVAL_FEATURES; }

QP_EXPORT void qp_default_weights(qp::EvalWeights* out_w) {
    *out_w = qp::default_eval_weights();
}

QP_EXPORT int qp_extract_features(const qp::BattleState* st, double* out_feats) {
    qp::extract_public_features(*st, out_feats);
    return qp::NUM_EVAL_FEATURES;
}

QP_EXPORT double qp_public_value_w(const qp::BattleState* st, const qp::EvalWeights* w) {
    return qp::public_value(*st, *w);
}

QP_EXPORT void qp_reset_battle(qp::BattleState* st, const qp::ScenarioContext* ctx, uint64_t seed, int16_t start_hp) {
    std::memset(st, 0, sizeof(qp::BattleState));
    st->player_hp = start_hp;
    st->player_max_hp = start_hp;
    st->ability_charge_max = 5;
    st->draw_cd = ctx->turn_draw_cd_start;
    st->dmg_mult = 1;
    st->rng_state = seed ? seed : 1ULL;

    // Default Checkmate 16-card deck: 8 pawn, 2 rook, 2 knight, 2 bishop, 1 queen, 1 king
    const uint16_t def_deck[16] = {
        qp::CARD_PAWN, qp::CARD_PAWN, qp::CARD_PAWN, qp::CARD_PAWN,
        qp::CARD_PAWN, qp::CARD_PAWN, qp::CARD_PAWN, qp::CARD_PAWN,
        qp::CARD_ROOK, qp::CARD_ROOK,
        qp::CARD_KNIGHT, qp::CARD_KNIGHT,
        qp::CARD_BISHOP, qp::CARD_BISHOP,
        qp::CARD_QUEEN, qp::CARD_KING
    };
    st->deck_n = 16;
    for (int i = 0; i < 16; ++i) st->deck[i] = {def_deck[i], 0, 0};
    qp::shuffle_deck(*st);
    qp::draw_cards(*st, *ctx, ctx->starting_hand_size);
    qp::start_wave(*st, *ctx, 0);
}

QP_EXPORT int qp_step_action(qp::BattleState* st, const qp::ScenarioContext* ctx, const qp::Action* act) {
    return qp::step_action(*st, *ctx, *act) ? 1 : 0;
}

QP_EXPORT int qp_gen_legal(const qp::BattleState* st, const qp::ScenarioContext* ctx, qp::Action* out_acts) {
    return qp::gen_legal_actions(*st, *ctx, out_acts, true);
}

QP_EXPORT double qp_public_value(const qp::BattleState* st) {
    return qp::public_value(*st);
}

QP_EXPORT void qp_search_best(const qp::BattleState* st, const qp::ScenarioContext* ctx,
                              const qp::SearchConfig* cfg, uint64_t step_seed,
                              qp::SearchOutcome* out) {
    if (cfg->use_tree_search) {
        *out = qp::search_best_action_tree(*st, *ctx, *cfg, step_seed);
    } else {
        *out = qp::search_best_action(*st, *ctx, *cfg, step_seed, nullptr);
    }
}

// Export d-ply Pareto frontier states + root actions so Python can batch-score them on GPU RL Value!
QP_EXPORT int qp_expand_frontier(const qp::BattleState* st, const qp::ScenarioContext* ctx,
                                 const qp::SearchConfig* cfg, uint64_t step_seed,
                                 qp::BattleState* out_states, int* out_root_idxs,
                                 qp::Action* out_root_acts, int* out_root_act_count,
                                 int max_out_states, qp::SearchOutcome* out_meta) {
    qp::FilteredAction root_acts[qp::MAX_LEGAL_ACTIONS];
    int ran = qp::filter_actions(*st, *ctx, root_acts, cfg->use_symmetry != 0, cfg->use_por != 0, cfg->use_unreach != 0,
                                 0, -1, true, true, cfg->use_general_symmetry != 0);
    for (int i = 0; i < ran; ++i) out_root_acts[i] = root_acts[i].act;
    *out_root_act_count = ran;

    std::vector<qp::FrontierNode> frontier;
    *out_meta = qp::search_best_action(*st, *ctx, *cfg, step_seed, &frontier);
    int n = std::min<int>(static_cast<int>(frontier.size()), max_out_states);
    for (int i = 0; i < n; ++i) {
        out_states[i] = frontier[i].st;
        out_root_idxs[i] = frontier[i].root_idx;
    }
    return n;
}

// Run BFS ablation up to max_depth purely in C++ and return per-layer exact counts & timing!
QP_EXPORT double qp_run_bfs_ablation(const qp::BattleState* root, const qp::ScenarioContext* ctx,
                                     const qp::SearchConfig* cfg, AblationLayer* out_layers, int* out_layer_count) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<qp::FrontierNode> frontier;
    qp::FrontierNode r0{};
    r0.st = *root;
    r0.last_por = 0;
    r0.last_move_src = -1;
    frontier.push_back(r0);

    std::unordered_set<uint64_t> visited;
    visited.reserve(std::min(cfg->node_cap * 2, 131072));
    if (cfg->use_symmetry) visited.insert(qp::public_canonical_hash(*root, true));

    int expanded_total = 0;
    int lc = 0;
    const int depth_limit = (cfg->max_depth <= 0) ? 32 : std::min(cfg->max_depth, 32);
    for (int d = 1; d <= depth_limit && !frontier.empty() && expanded_total < cfg->node_cap; ++d) {
        std::vector<qp::FrontierNode> nxt;
        nxt.reserve(frontier.size() * 6);
        int lexp = 0;
        for (const auto& cur : frontier) {
            if (expanded_total >= cfg->node_cap) break;
            qp::FilteredAction acts[qp::MAX_LEGAL_ACTIONS];
            int an = qp::filter_actions(cur.st, *ctx, acts, cfg->use_symmetry != 0, cfg->use_por != 0,
                                        cfg->use_unreach != 0, cur.last_por, cur.last_move_src, true, false,
                                        cfg->use_general_symmetry != 0);
            const qp::EvalWeights& ew = cfg->use_custom_weights ? cfg->weights : qp::default_eval_weights();
            for (int i = 0; i < an && expanded_total < cfg->node_cap; ++i) {
                qp::BattleState ch;
                int step_nodes = 0;
                uint64_t dseed = 1337ULL + 4099ULL * static_cast<uint64_t>(d) + 131ULL * static_cast<uint64_t>(i);
                if (!qp::step_action_zero_leak(cur.st, *ctx, acts[i].act, dseed, ew, ch, step_nodes, -1)) continue;
                expanded_total += step_nodes;
                lexp += step_nodes;
                if (ch.terminal && ch.result != 1) continue;
                if (cfg->use_symmetry) {
                    uint64_t hk = qp::public_canonical_hash(ch, true);
                    if (!visited.insert(hk).second) continue;
                }
                qp::FrontierNode fn{};
                fn.st = ch;
                fn.last_por = acts[i].next_por_key;
                fn.last_move_src = (acts[i].act.type == qp::ACT_MOVE_PROGRAM) ? static_cast<int>(acts[i].act.b * qp::BOARD_COLS + acts[i].act.c) : -1;
                nxt.push_back(fn);
            }
        }
        int pp = 0;
        if (cfg->use_pareto && !nxt.empty()) {
            pp = qp::pareto_prune_vec(nxt, cfg->pareto_exact_enemy != 0);
        }
        if (cfg->layer_beam > 0 && static_cast<int>(nxt.size()) > cfg->layer_beam) {
            const qp::EvalWeights& ew = cfg->use_custom_weights ? cfg->weights : qp::default_eval_weights();
            for (auto& x : nxt) x.val = qp::public_value(x.st, ew);
            std::partial_sort(nxt.begin(), nxt.begin() + cfg->layer_beam, nxt.end(),
                              [](const qp::FrontierNode& a, const qp::FrontierNode& b) { return a.val > b.val; });
            nxt.resize(cfg->layer_beam);
        }
        out_layers[lc++] = {d, lexp, static_cast<int>(nxt.size()), pp};
        frontier.swap(nxt);
    }
    *out_layer_count = lc;
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Run a complete end-to-end episode inside C++ (zero Python overhead!)
QP_EXPORT void qp_run_episode(const qp::ScenarioContext* ctx, const qp::SearchConfig* cfg,
                              uint64_t seed, int16_t start_hp, int max_steps, EpisodeResult* out) {
    auto t0 = std::chrono::steady_clock::now();
    qp::BattleState st{};
    qp_reset_battle(&st, ctx, seed, start_hp);

    int steps = 0, crisis_steps = 0, total_nodes = 0, total_pp = 0, peak_r = 0;
    while (!st.terminal && steps < max_steps) {
        qp::SearchOutcome res;
        if (cfg->use_tree_search) {
            res = qp::search_best_action_tree(st, *ctx, *cfg, seed * 1009ULL + steps * 37ULL + 7ULL);
        } else {
            res = qp::search_best_action(st, *ctx, *cfg, seed * 1009ULL + steps * 37ULL + 7ULL, nullptr);
        }
        if (!qp::step_action(st, *ctx, res.best_action)) {
            qp::Action raw[qp::MAX_LEGAL_ACTIONS];
            int rn = qp::gen_legal_actions(st, *ctx, raw, true);
            if (rn == 0) break;
            qp::step_action(st, *ctx, raw[0]);
        }
        steps++;
        total_nodes += res.nodes_expanded;
        total_pp += res.pareto_pruned;
        if (res.used_crisis_cvar) crisis_steps++;
        int ratk = 0;
        for (int r = 0; r < qp::BOARD_ROWS; ++r)
            for (int c = 0; c < qp::BOARD_COLS; ++c)
                if (st.player[r][c].id == qp::CARD_ROOK) ratk += st.player[r][c].atk;
        if (ratk > peak_r) peak_r = ratk;
    }
    auto t1 = std::chrono::steady_clock::now();
    out->result = st.result;
    out->wave_1idx = st.wave_idx + 1;
    out->hp = st.player_hp;
    out->peak_rook_atk = peak_r;
    out->steps = steps;
    out->crisis_steps = crisis_steps;
    out->total_nodes = total_nodes;
    out->pareto_pruned = total_pp;
    out->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
}
