# Changelog

All notable changes to Graphula-ML are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased] — `v0.1.0-alpha.0`

### Added
- **M0 (Compilers & exact scalar gate):**
  - Zero-dependency Rust workspace (`graphula-ml-core`, `graphula-ml-cli`) under Apache-2.0.
  - Canonical JSON parser and exact rational/decimal validator failing closed on raw IEEE-754 floats, zero denominators, and scientific notation.
  - Axis-aligned decision tree compiler (`graphula.ml.tree/v1` → `graphula/v1`) with `MAX_TREE_DEPTH = 32`, `prediction` + `leaf_id` outputs, and missing-feature `unresolved` guards.
  - RLVR / LLM-judge reward rubric compiler (`graphula.ml.rubric/v1` → `graphula/v1`) with tunable weighted blends, linear penalties, discontinuous reward cliffs, `outside_scope` + hard safety overrides, and ordered verdict cuts.
- **M1 (Auditing, boundary mining, calibration & SDKs):**
  - `graphula-ml audit-reward` integrating `graphula validate`, `rank-axes`, and `cliffs` with exact discontinuous cliff counts, label-flip counts, and zero-influence axis pruning.
  - `graphula-ml mine-boundary` integrating `graphula flip` across JSONL datasets (including exact rational boundary solutions, grid-snapped actionable points, missing-axis skips, and unreachable target reporting).
  - `graphula-ml calibrate` integrating `graphula tune` for continuous, grid-free threshold/weight optimization with exact F1/precision/recall/FPR metrics and explicit `unresolved` / `outsideScope` accounting.
  - Primary zero-dependency `CGO_ENABLED=0` Go SDK (`bindings/go`) and thin stdlib Python wrapper (`bindings/python/graphula_ml.py`) with duck-typed `export_sklearn_tree`.
  - Synthetic fixtures (`fixtures/rlvr_code_reward.json`, `fixtures/rlvr_scores_labeled.jsonl`, `fixtures/risk_decision_tree.json`, `fixtures/tree_eval_rows.jsonl`) and unified local gate (`hack/ci.sh`).
