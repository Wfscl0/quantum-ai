"""Per-wave public state + history features for dynamic CVaR gating.

At each wave start this vector is computed from the current public state and
the previous wave records (start HP, steps, CVaR action).  It is used both to
log the per-wave training trajectories and by the runtime per-wave policy.
Only the current stage's visible route option is used; future stage options are
never included.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from route_features import BOSS_IDS, POOL_VOCAB, PROFILES

HAND_TYPES = ["pawn", "rook", "bishop", "knight", "queen", "king"]
PIECE_TYPES = ["pawn", "rook", "bishop", "knight", "queen", "king"]
HISTORY_LEN = 8


def _onehot(value, values):
    v = np.zeros(len(values), dtype=np.float32)
    if value in values:
        v[values.index(value)] = 1.0
    return v


def extract_wave_features(env, history, stage, option_level, choices, selected_config):
    st = env.state
    f = []
    f += [
        float(st.wave_index) / 20.0,
        float(stage) / 2.0,
        float(st.player_hp) / 20.0,
        float(st.player_max_hp) / 20.0,
        float(st.player_max_hp - st.player_hp) / 20.0,
    ]
    hand = Counter(card.def_id for card in st.hand)
    f.append(float(len(st.hand)) / 10.0)
    f += [float(hand.get(t, 0)) for t in HAND_TYPES]
    king_in_hand = hand.get("king", 0) > 0
    f += [1.0 if king_in_hand else 0.0, 1.0 if len(st.hand) == 0 else 0.0]

    pcount = Counter()
    patk = php = 0.0
    rook_atk = rook_hp = 0.0
    for row in st.player_board:
        for u in row:
            if u is None:
                continue
            pcount[u.def_id] += 1
            patk += float(u.atk)
            php += float(u.hp)
            if u.def_id == "rook":
                rook_atk += float(u.atk)
                rook_hp += float(u.hp)
    f.append(float(sum(pcount.values())) / 10.0)
    f += [float(pcount.get(t, 0)) for t in PIECE_TYPES]
    f += [patk / 50.0, php / 50.0, rook_atk / 30.0, rook_hp / 30.0]

    ecount = 0
    eatk = ehp = 0.0
    cd1 = 0
    cds = []
    boss_n = 0
    boss_hp = 0.0
    for row in st.enemy_board:
        for u in row:
            if u is None:
                continue
            ecount += 1
            eatk += float(u.atk)
            ehp += float(u.hp)
            cd = getattr(u, "countdown", None)
            if cd is not None:
                cds.append(float(cd))
                if cd <= 1:
                    cd1 += 1
            if u.def_id in BOSS_IDS or (getattr(u, "flags", 0) & 64):
                boss_n += 1
                boss_hp += float(u.hp)
    f += [
        float(ecount) / 10.0, eatk / 40.0, ehp / 60.0,
        float(min(cds)) / 10.0 if cds else 0.0,
        float(cd1) / 10.0, float(boss_n), boss_hp / 100.0,
    ]
    alert = getattr(st, "alert", None)
    f += [
        float(getattr(alert, "value", 0)) / 9.0 if alert is not None else 0.0,
        1.0 if alert is not None and getattr(alert, "warning", False) else 0.0,
        float(len(st.deck)) / 20.0,
        float(len(st.trash)) / 20.0,
        float(len(st.void)) / 20.0,
        float(st.ability_charge) / 5.0,
        float(st.runtime.get("total_cards_drawn", 0)) / 40.0,
    ]

    option = option_level["route_options"][stage][int(choices[stage])]
    route = option["route"]
    pools = option["pools"]
    f += _onehot(stage, [0, 1, 2]).tolist()
    f += _onehot(int(choices[stage]), [0, 1, 2]).tolist()
    f += _onehot(route.get("boss_id"), BOSS_IDS).tolist()
    f += _onehot(route.get("route_profile"), PROFILES).tolist()
    pool_vec = np.zeros(3 * len(POOL_VOCAB), dtype=np.float32)
    for tier, key in enumerate(("enemies0", "enemies1", "enemies2")):
        for eid in set(pools.get(key, ())):
            if eid in POOL_VOCAB:
                pool_vec[tier * len(POOL_VOCAB) + POOL_VOCAB.index(eid)] = 1.0
    f += pool_vec.tolist()
    f += [float(pools.get("difficulty", 0)) / 6.0, float(option.get("num_waves", 0)) / 10.0]
    f += [1.0 if selected_config == "v5on" else 0.0, 1.0 if selected_config == "v5off" else 0.0]

    prev = list(history[-HISTORY_LEN:])
    pad = HISTORY_LEN - len(prev)
    hps = [float(r["start_hp"]) / 20.0 for r in prev] + [0.0] * pad
    steps = [float(r["steps"]) / 50.0 for r in prev] + [0.0] * pad
    actions = [float(r["action"]) for r in prev] + [-1.0] * pad
    f += hps + steps + actions
    hp_curve = [int(r["start_hp"]) for r in history]
    f += [
        float(len(history)) / 21.0,
        float(20 - st.player_hp) / 20.0,
        float(min(hp_curve)) / 20.0 if hp_curve else float(st.player_hp) / 20.0,
        float(history[-1]["start_hp"] - st.player_hp) / 20.0 if history else 0.0,
        float(history[-1]["steps"]) / 50.0 if history else 0.0,
        float(history[-1]["action"]) if history else 0.0,
        float(sum(int(r["action"]) for r in history)) / 21.0,
        float(sum(int(r["steps"]) for r in history)) / 300.0,
    ]
    return np.asarray(f, dtype=np.float32)
