# Milestones & Phases

This table is mirrored by `hack/acceptance/phases.json` and enforced bidirectionally by `sh hack/ci.sh`.

| Phase | Title | Status | Acceptance Gate | Summary |
|---|---|---|---|---|
| `M0` | Exact Compilers & Scalar Gate | `done` | `hack/acceptance/m0.sh` | Zero-dep Rust JSON/scalar parser rejecting raw floats + `compile-tree` and `compile-rubric` validated by `graphula validate` |
| `M1` | Reward Audit, Boundary Mining, Calibration & SDKs | `done` | `hack/acceptance/m1.sh` | Live `audit-reward`, `mine-boundary`, `calibrate` CLI commands + `CGO_ENABLED=0` Go SDK + stdlib Python wrapper (`export_sklearn_tree`) |
| `M2` | Multi-Tree Ensemble Compiler | `planned` | `hack/acceptance/m2.sh` | Additive GBDT/XGBoost/LightGBM ensemble schema (`graphula.ml.ensemble/v1`) and pairwise interaction audit (honest unmet skeleton) |

## Verification Record

- `M0`: Verified locally via `sh hack/acceptance/m0.sh` (`compile-tree` & `compile-rubric` emit `graphula/v1` passing `graphula validate --json`; raw IEEE-754 floats rejected fail-closed).
- `M1`: Verified locally via `sh hack/acceptance/m1.sh` (`audit-reward` finds 2 discontinuous cliffs + 8 label flips on clean RLVR rubric and prunes all 7 axes under `policy_violation`; `mine-boundary` extracts exact rational boundary `170/3` and decision-tree boundary `50`; `calibrate` proves optimal interval `[60, 480/7)` with `F1=1`, `margin=3/70`, 2-fold consensus, `unresolved=1`, `outsideScope=1`; `uncertainty` computes exact rational flip probabilities `1/4` on 1D box, `19/50` on 1D histogram, and `331/768` on 2D noise box; `trial-gate` proves `PROMOTE` at exact `p=3/512`, `HOLD` on insufficient early trials, and `REJECT` on capital-cap breach; Go & Python tests pass).
- `M2`: Unimplemented; `hack/acceptance/m2.sh` exits non-zero with `GRAPHULA-ML-SKELETON`.
