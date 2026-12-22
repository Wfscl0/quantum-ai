#pragma once

#include <cstdint>
#include <cstring>

namespace qp {

// Board dimensions (Quantum Protocol fixed 2x5 per side; row 0 = BACK, row 1 = FRONT)
static constexpr int BOARD_ROWS = 2;
static constexpr int BOARD_COLS = 5;
static constexpr int MAX_HAND = 16;
static constexpr int MAX_ZONE = 32;
// Enemy trash keeps growing across late waves; Decima/Zombie effects read it.
static constexpr int MAX_ENEMY_TRASH = 128;
static constexpr int MAX_REACTIONS = 16;
static constexpr int MAX_WAVES = 32;
static constexpr int MAX_SPAWNS_PER_WAVE = 10;
static constexpr int MAX_ENEMY_TEMPLATES = 128;
static constexpr int MAX_LEGAL_ACTIONS = 192;

// Player chess card IDs (match checkmate_sim/cards.py)
enum CardId : uint16_t {
    CARD_NONE = 0,
    CARD_PAWN = 1,
    CARD_ROOK = 2,
    CARD_KNIGHT = 3,
    CARD_BISHOP = 4,
    CARD_QUEEN = 5,
    CARD_KING = 6,
    CARD_CHECKMATE = 7,
    // Transformed / captured enemy cards start at 100
    CARD_ENEMY_BASE = 100
};

// Enemy behavior kinds (covers all A4 normal enemies, bosses, summons, and story enemies)
enum EnemyKind : uint16_t {
    EK_GENERIC = 0,
    EK_CORRUPTED_BIT = 1,
    EK_SENTRY2 = 2,
    EK_BLACK_TLSM = 3,
    EK_RED_WRM = 4,
    EK_BLUE_WRM = 5,
    EK_BLUE_VIRUS = 6,
    EK_RED_VIRUS = 7,
    EK_MINE = 8,
    EK_RAILGUN = 9,
    EK_ARTILLERY = 10,
    EK_INTERCEPTOR = 11,
    EK_RED_GHST = 12,
    EK_BLUE_GHST = 13,
    EK_CHANDELIER = 14,
    EK_MIRROR_SHARD = 15,
    EK_GUARDIAN = 16,
    EK_DISRUPTOR = 17,
    EK_BLACK_VIRUS = 18,
    EK_WHITE_TLSM = 19,
    EK_PATHOGEN = 20,
    EK_ZOMBIE = 21,
    EK_MIASMA = 22,
    EK_DAGGERS = 23,
    EK_VENOM = 24,
    EK_TRANCE = 25,
    EK_PREDATOR = 26,
    EK_GUILLOTINE = 27,
    EK_OBSERVER = 28,
    EK_CRYPT_CACHE = 29,
    EK_PURPLE_VIRUS = 30,
    EK_NAVIGATION = 31,
    // Bosses & summons
    EK_PERSEPHONE = 40,
    EK_THORN = 41,
    EK_LORADO = 42,
    EK_SOLDIER_A = 43,
    EK_SOLDIER_B = 44, // e080_Soldier_ (1-cap)
    EK_SOLDIER_C = 45,
    EK_GRIFFIN = 46,
    EK_AMATERASU = 47,
    EK_SPIRIT_EMBER = 48,
    EK_TSUKUYOMI = 49,
    EK_MOONLIGHT = 50,
    EK_DECIMA = 51,
    EK_IGNIS = 52,
    EK_GRAVITAS = 53,
    EK_CREO = 54,
    EK_DEMETER = 55,
    EK_BLACK_THORNS = 56,
    EK_PLASMA = 57,
    EK_MASTER_KOBO = 58,
    EK_KATANA = 59,
    EK_BOW = 60,
    EK_KUNAI = 61,
    EK_LANTERN = 62,
    EK_REMI = 63,
    EK_NOTE = 64,
    EK_ZARAKURI_PLUS = 65,
    EK_ZIRA_FIRST = 66,
    EK_AFTERIMAGE = 67,
    EK_TREASURE = 68,
    EK_CURSE = 69,
    EK_ZIRUS = 70,
    EK_ZYRITE = 71,
    EK_ZYRITE_FRAG = 72,
    EK_ZLIME = 73,
    EK_ZLOB = 74,
    EK_ZEAPER = 75,
    EK_ZCYTHE = 76,
    EK_ZAGGER = 77,
    EK_SOUL = 78
};

// Unit bitflags
static constexpr uint16_t UF_ACTIVE = 1u << 0;
static constexpr uint16_t UF_MANUAL_USED = 1u << 1;
static constexpr uint16_t UF_EFFECTS_REMOVED = 1u << 2;
static constexpr uint16_t UF_VOLATILE = 1u << 3;
static constexpr uint16_t UF_ABILITY = 1u << 4;
static constexpr uint16_t UF_IS_BOSS = 1u << 5;
static constexpr uint16_t UF_BOSS_SUMMON = 1u << 6;
static constexpr uint16_t UF_HAS_MANUAL = 1u << 7;
static constexpr uint16_t UF_HOSTILE_ON_PLAYER = 1u << 8;
static constexpr uint16_t UF_PLAYER_ENEMY_CARD = 1u << 9;
static constexpr uint16_t UF_CAN_INC_ATK = 1u << 10;

// Action types (match checkmate_sim/env.py SUPPORTED_ACTIONS)
enum ActionType : uint8_t {
    ACT_NONE = 0,
    ACT_PLAY_CARD = 1,
    ACT_NORMAL_ATTACK = 2,
    ACT_MANUAL_EFFECT = 3,
    ACT_MANUAL_FROM_TRASH = 4,
    ACT_MOVE_PROGRAM = 5,
    ACT_EXECUTE_ROW = 6,
    ACT_TURN_DRAW = 7,
    ACT_PLAY_CHECKMATE = 8,
    ACT_PASS = 9
};

struct Action {
    uint8_t type;
    uint8_t a; // hand_index | src_cell (r*5+c) | row | trash_idx
    uint8_t b; // dst_row | tgt_cell (r*5+c) | checkmate_row
    uint8_t c; // dst_col | checkmate_col | extra
};

// Read-only enemy template loaded once per scenario
struct EnemyTemplate {
    uint16_t template_id; // 1..MAX_ENEMY_TEMPLATES-1
    uint16_t kind;        // EnemyKind
    int16_t base_atk;
    int16_t base_hp;
    int16_t default_cd;   // -1 if None
    int16_t cd_after;     // countdown reset after action
    int8_t attack_hits;
    int8_t level;
    uint16_t flags;       // UF_IS_BOSS, UF_BOSS_SUMMON, UF_HAS_MANUAL, UF_VOLATILE, UF_CAN_INC_ATK
    int8_t module_count;
};

struct SpawnSpec {
    uint16_t template_id;
    int8_t row;
    int8_t col;
    int16_t cd_override; // -2 = use template default, -1 = None, >=0 = explicit
};

struct WaveSpec {
    uint8_t spawn_count;
    SpawnSpec spawns[MAX_SPAWNS_PER_WAVE];
};

// Shared immutable scenario context (never copied during search!)
struct ScenarioContext {
    EnemyTemplate templates[MAX_ENEMY_TEMPLATES];
    uint16_t template_count;
    // Fast lookup from EnemyKind -> template_id (for summons)
    uint16_t kind_to_template[128];
    WaveSpec waves[MAX_WAVES];
    int16_t wave_count;
    // BattleConfig parameters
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
    // 1 = never read the actual future wave/boss composition (generic-sector prior only)
    uint8_t strict_no_future_map;
    // 1 = sample future normal waves at the public next-wave positions using
    // the selected route option's visible enemy pools (independent RNG).
    uint8_t use_next_wave_positions;
    uint8_t future_pool_n[3];
    uint16_t future_pool_kinds[3][16];
};

struct Unit {
    uint16_t id;          // CardId (player) or template_id (enemy)
    uint16_t kind;        // 0 for chess cards, EnemyKind for enemies
    int16_t hp;
    int16_t max_hp;
    int16_t atk;
    int16_t base_atk;
    int16_t level;
    int16_t cd;           // -1 = no countdown
    int16_t cd_after;
    int16_t counter;      // enemy counter / pawn_counter
    uint16_t flags;       // UF_* bitmask
    int8_t attack_hits;
    int8_t suspend_turns;
    int8_t boss_act_idx;
    int8_t manual_mode;
    int8_t daggers_bonus;
    int8_t module_count;
    int16_t unique_turn;  // last turn_idx an UNIQUE effect activated on this card
};

struct CardSlot {
    uint16_t id;        // CardId (or CARD_ENEMY_BASE + template_id)
    int8_t hand_hp;     // 0 = default card max hp
    uint8_t flags;      // 1 = effects_removed
};

struct EnemyTrashItem {
    uint16_t template_id;
    int16_t destroyed_turn;
};

struct Reaction {
    uint8_t type;       // 1=ATTACK_FRONT, 2=DAGGERS_ATTACK, 3=PREDATOR_MOVE_ATTACK
    uint8_t src_cell;   // r*5+c
    uint8_t tgt_cell;   // for predator
    int16_t amount;     // -1 = use source atk
};

// Trivially-copyable flat POD BattleState (~1.1 KB -> memcpy in ~25 ns!)
struct BattleState {
    Unit player[BOARD_ROWS][BOARD_COLS];
    Unit enemy[BOARD_ROWS][BOARD_COLS];

    CardSlot hand[MAX_HAND];
    CardSlot deck[MAX_ZONE];
    CardSlot trash[MAX_ZONE];
    CardSlot void_zone[MAX_ZONE];
    uint8_t hand_n;
    uint8_t deck_n;
    uint8_t trash_n;
    uint8_t void_n;

    EnemyTrashItem enemy_trash[MAX_ENEMY_TRASH];
    uint8_t enemy_trash_n;

    Reaction reactions[MAX_REACTIONS];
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
    uint8_t result; // 0 = ongoing, 1 = WIN, 2 = LOSE

    uint64_t rng_state; // SplitMix64 fast deterministic PRNG for search rollouts
};

// Fast SplitMix64 PRNG
static inline uint64_t rng_next(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline int rng_randint(uint64_t& s, int n) {
    if (n <= 1) return 0;
    return static_cast<int>(rng_next(s) % static_cast<uint64_t>(n));
}

} // namespace qp
