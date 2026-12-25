# Native A4 150-map acceptance checkpoint

This directory contains the minimal runner needed to replay the frozen native-A4
acceptance result:

```text
reference_acceptance150_2026122801.json   suite 2026122801 acceptance, 137/150
run_true_a4_eval.py                        action-level C++ search around fixed routes
route_features.py                          route-model feature helper
wave_features.py                           per-wave feature helper
true_a4_utils.py                           deterministic suite seeds / hidden-future helpers
```

The reference file contains 150 map seeds, the route choices used for each map,
and the original outcome: **137/150 = 91.33%** on suite `2026122801`, with
`crisis_post_depth=5`, `always_cvar`, `s1horizon`, and `next_wave_positions`.
The d=3 baseline is 136/150. The route choices come from the LogReg350 model.

The checkpoint uses the native A4 layout:

- 25 waves;
- initial player HP 16;
- section0 BitCache, then a Navigation route selector before each stage;
- current-stage public Boss, future stages hidden.

See the top-level [REPRODUCTION.md](../../../REPRODUCTION.md) for the full
command and flags.

Limits:

- the route-value model weights that generated the choices are not included;
- this is a frozen search acceptance checkpoint, not a route-model training
  reproduction;
- fixed route choices plus C++ search are reproducible, but the full route-model
  training pipeline is not part of this repository.
