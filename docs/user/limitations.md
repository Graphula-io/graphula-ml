# Limitations

Graphula-ML is pre-release (`v0.1.0-alpha.0`, milestones `M0`–`M1`). Keep these boundaries in mind:

1. **Axis-aligned trees and piecewise-linear/rational rubrics only:** Graphula-ML compiles axis-aligned decision trees (`MAX_TREE_DEPTH = 32`) and piecewise-linear/rational rubrics into public `graphula/v1`. It does **not** verify non-linear neural network layers (transformers, convolutions, softmax attention) directly; it audits and calibrates the verifiable reward, judge, tree, and guardrail layer around them.
2. **Single decision trees today (ensembles planned in M2):** `graphula.ml.tree/v1` compiles one decision tree per graph. Multi-tree additive GBDT / XGBoost / LightGBM ensembles are scoped for `M2` (`hack/acceptance/m2.sh` intentionally fails until implemented).
3. **1D axis sweeps in `mine-boundary` and `calibrate`:** `mine-boundary` solves exact minimal perturbations along one declared axis at a time (delegating to `graphula flip`), and `calibrate` sweeps one tunable parameter continuously over labeled JSONL (`graphula tune`). Multi-axis simultaneous calibration is out of scope for `v0.1.0-alpha.0`.
4. **Process-per-row overhead in `mine-boundary`:** Each JSONL row invokes `graphula flip` as a subprocess. This runs in `< 100 ms` on dozens of rows, but very large datasets (10k+ rows) should filter to failure/borderline slices first until a batch-flip protocol lands.
5. **External `graphula` binary required at runtime:** `compile-tree` and `compile-rubric` run standalone offline, while `audit-reward`, `mine-boundary`, and `calibrate` require a `graphula` binary (`v0.1.0+`) via `--graphula-bin`, `GRAPHULA_BIN`, sibling checkout, or `PATH`.
