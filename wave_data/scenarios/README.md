# Canonical scenarios

This directory contains the 12 canonical CHECKMATE scenarios used by the
simulator and the C++ solver:

| File | Waves | Boss(es) |
|---|---:|---|
| `academy_dungeon_1.yaml` | 15 | Zyrite.z |
| `aegis_dungeon_1.yaml` | 15 | Zlime.z |
| `neskara_dungeon_1.yaml` | 17 | Zarakuri.z |
| `mirror_dungeon_1.yaml` | 16 | Zeaper.z |
| `anchor_dungeon_1.yaml` | 18 | Zirus.z |
| `comet_dungeon_1.yaml` | 29 | Zira.z (multiple phases) |
| `ascension_0.yaml` | 21 | Zlime / Zirus / Plasma.dark |
| `ascension_1.yaml` | 21 | Zirus / Remi / Demeter |
| `ascension_2.yaml` | 21 | Plasma / Demeter / Persephone |
| `ascension_3.yaml` | 21 | Demeter / Lorado / Amaterasu |
| `ascension_4.yaml` | 21 | Persephone / Griffin / Tsukuyomi |
| `academy_short_easy_001.yaml` | 10 | Zyrite.z + 2 fragments |

`ascension_pools.csv` records the A4 sector/route pools; `mapping_internal_to_official.csv`
maps internal card names to official enemy IDs. The 2026-12-20 native extraction of
the game's exact A0-A4 group candidate pools, Mine mapping and Boss card list is in
[docs/A4_CANDIDATE_POOLS.md](../../docs/A4_CANDIDATE_POOLS.md); it is reference data,
not an input to the canonical YAML files or the frozen 43/50 checkpoint.

Format notes:

- Game rows use `FRONT=0, BACK=1`; this simulator uses
  `row 0 = back`, `row 1 = front`. Imported enemy rows are flipped accordingly.
- `duration` is the game's `turnCountDuration` (wave timer), not a card's per-unit
  countdown.
- Normal enemies often omit `countdown`; their runtime countdown is generated from
  the catalog and modified by Alert.
- `player_start.hp` in these canonical files is 20, except the hand-made short
  scenario. Real run HP may vary in the original game.

Loading example:

```python
from checkmate_sim.scenario_yaml import load_training_scenario

battle, metadata = load_training_scenario(
    "wave_data/scenarios/ascension_4.yaml",
    enemy_csv="enemy_data/quantum_protocol_enemy_cards_sim.csv",
)
print(len(battle["waves"]), metadata["seed"])
```

Raw wave capture and reverse-engineering artifacts are intentionally not part of
this public snapshot. See the repository `NOTICE.md` for game-data attribution.
