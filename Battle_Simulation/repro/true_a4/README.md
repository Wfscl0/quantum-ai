# Native A4 50-map reference checkpoint

This directory contains the minimal runner needed to replay frozen native-A4
checkpoints:

```text
reference_s1horizon_2026121905.json   suite 2026121905 reference, 46/50
reference_s1horizon_2026122301.json   suite 2026122301 reference, 46/50
reference_s1horizon_2026122701.json   blind suite 2026122701 reference, 45/50
run_true_a4_eval.py                   action-level C++ search around fixed routes
route_features.py                     route-model feature helper
wave_features.py                      per-wave feature helper
true_a4_utils.py                      deterministic suite seeds / hidden-future helpers
```

The reference files contain 50 map seeds each, the route choices used for each
map, and the original outcomes: **46/50 = 92%** on suite `2026121905`,
**46/50 = 92%** on suite `2026122301`, and **45/50 = 90%** on blind suite
`2026122701` (combined **137/150 = 91.3%**). The last suite uses the new
LogReg350 route choices; the other two use the previous frozen route choices.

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
