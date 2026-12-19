# True-A4 50-map reference checkpoint

This directory contains the minimal runner needed to replay one frozen
true-Ascension-4 checkpoint:

```text
reference_acceptance50_2026121902.json   frozen route choices + reference outcome
run_true_a4_eval.py                      action-level C++ search around fixed routes
route_features.py                        route-model feature helper (kept for the runner)
true_a4_utils.py                         deterministic suite seeds / hidden-future helpers
```

The reference file contains 50 map seeds, the three route choices used for each
map, and the original outcome: **43/50 = 86%**. See the top-level
[REPRODUCTION.md](../../../REPRODUCTION.md) for the full command.

Important limits:

- This is an observed suite, not a clean final holdout.
- The route-value model that generated the choices is **not** included.
- The run uses the C++ action-level solver with fixed route choices; it is not a
  reproduction of the route-model training or of an end-to-end 90% agent.
- `route_v5off_160` is the route model that produced the frozen choices. The
  choice file is the reproducible artifact for this checkpoint.
