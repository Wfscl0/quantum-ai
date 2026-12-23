# Native A4 50-map reference checkpoint

This directory contains the minimal runner needed to replay frozen native-A4
checkpoints:

```text
reference_2026121905.json            suite 2026121905 reference, 45/50
reference_blind50_2026122301.json    blind suite 2026122301 reference, 46/50
reference_blind50_2026122401.json    blind suite 2026122401 reference, 44/50
reference_blind50_2026122501.json    blind suite 2026122501 reference, 42/50
run_true_a4_eval.py                  action-level C++ search around fixed routes
route_features.py                    route-model feature helper
wave_features.py                     per-wave feature helper
true_a4_utils.py                     deterministic suite seeds / hidden-future helpers
```

The reference files contain 50 map seeds each, the route choices used for each
map, and the original outcomes: **45/50 = 90%** on suite `2026121905`,
**46/50 = 92%** on blind suite `2026122301`, **44/50 = 88%** on blind suite
`2026122401`, and **42/50 = 84%** on blind suite `2026122501` (combined
**177/200 = 88.5%**).

The checkpoint uses the native A4 layout:

- 25 waves;
- initial player HP 16;
- section0 BitCache, then a Navigation route selector before each stage;
- current-stage public Boss, future stages hidden.

See the top-level [REPRODUCTION.md](../../../REPRODUCTION.md) for the full
command and flags.

Limits:

- the route-value model weights that generated the choices are not included;
- these are frozen search checkpoints, not a new independent blind acceptance;
- fixed route choices plus C++ search are reproducible, but the full route-model
  training pipeline is not part of this repository.
