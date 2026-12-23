# Graphula-ML — Design Document

Status: `v0.1.0-alpha.0` (M0–M3 implemented and verified locally; see also [docs/design/m2-m3-ensemble-conformal-viz.md](design/m2-m3-ensemble-conformal-viz.md)).

## 1. Problem Statement

Production ML and LLM systems rarely make decisions with a raw neural forward pass alone. Between model outputs and real-world actions sits a **scoring and policy layer**:

1. **RLVR / LLM-as-a-Judge reward rubrics** combining correctness scores, style signals, latency penalties, hallucination deductions, and hard safety overrides.
2. **Axis-aligned decision trees** exported from tabular models (`scikit-learn`, GBDT single trees) used for risk routing or guardrails.
3. **Post-model thresholds and signal weights** tuned over labeled evaluation sets.

Today, teams debug and tune this layer with ad-hoc Python scripts, floating-point grid searches, and silent `NaN -> 0` imputations. That misses discontinuous reward cliffs between grid points, hides exact minimal-perturbation counterfactual boundaries, and conflates missing/ungraded records with negative examples.

## 2. Goals and Non-Goals

### Goals
- **Compile** decision trees (`graphula.ml.tree/v1`) and ML/RLVR scoring rubrics (`graphula.ml.rubric/v1`) into canonical, zero-float `graphula/v1` graphs.
- **Audit** reward rubrics across all declared bounded axes to enumerate exact discontinuous cliffs, label flips, and mathematically pruned zero-influence axes (`audit-reward`).
- **Mine** exact minimal-perturbation boundary counterfactuals and grid-snapped actionable hard negatives across JSONL datasets (`mine-boundary`).
- **Calibrate** post-model weights and cutoffs continuously over the entire parameter domain without grid sampling (`calibrate`), preserving `unresolved` and `outsideScope` counts explicitly.
- **Ship** a zero-dependency Rust core & CLI, primary stdlib `CGO_ENABLED=0` Go SDK, and thin stdlib Python wrapper with duck-typed sklearn tree export.

### Non-Goals
- Training neural models, replacing PyTorch/JAX/scikit-learn, or running gradient descent.
- Forking or re-implementing Graphula's rational discretization engine.
- Supporting arbitrary non-linear neural activations directly inside `graphula/v1`.

## 3. Architecture & Contract Decoupling

Graphula-ML treats public [Graphula](https://github.com/Graphula-io/graphula) as a strict process boundary speaking `graphula/v1` JSON:

```text
graphula.ml.tree/v1 ──┐
graphula.ml.rubric/v1 ├─► graphula-ml-core (compile + exact) ─► graphula/v1 JSON
graphula.ml.dist/v1 ──┘                                                 │
                                                                        ▼
                                                     graphula CLI (validate / rank-axes /
                                                       cliffs / flip / tune / atlas / atlas2d /
                                                       transition / batch)
                                                                        │
                                                                        ▼
                         graphula.ml.{audit,boundary,calibrate,uncertainty,trial_gate}/v1
```

Why a process boundary instead of a Cargo workspace dependency?
1. **Independent release cadence:** `graphula-ml` can track any `graphula` binary implementing `graphula/v1` (Rust CLI today, or a future pure-Go `graphula-go` evaluator) via `GRAPHULA_BIN` without rebuilding crates.
2. **Zero external Cargo dependencies:** Both `graphula-ml-core` and `graphula-ml-cli` compile completely offline using only the Rust standard library.
3. **Verifiable intermediate artifact:** `compile-tree` and `compile-rubric` emit inspectable `graphula/v1` files that any external verifier can pass directly to `graphula validate`.

## 4. Exact Scalar Contract

Floating-point rounding in thresholds (`0.1 + 0.2 != 0.3`) causes silent boundary disagreement between training scripts and production evaluators. `crates/graphula-ml-core/src/json.rs` distinguishes JSON integers (`JsonValue::Int(i128)`) from JSON floating-point literals (`JsonValue::RawFloat(String)`), failing closed on every `RawFloat` in exact scalar fields. `bindings/python/graphula_ml.py` converts fitted `sklearn` float thresholds into exact decimal or bounded rational strings before serialization.

## 5. Compiler Semantics & Epistemic Precedence

- **Decision trees (`tree.rs`):** Enforces `MAX_TREE_DEPTH = 32`, unique leaf IDs, declared features, and valid inequality comparators (`<`, `<=`, `>`, `>=`). Emits two synchronized nodes (`prediction` and `leaf_id`) wrapped in an `or(param_missing(...))` guard so any missing feature evaluates to `unresolved`.
- **Reward rubrics (`rubric.rs`):** Evaluates `outside_scope` circumstance overrides at the outermost layer on both `reward_score` and `verdict`, followed by missing-required-signal `unresolved` guards, clamped rational score arithmetic (`signal_blend + linear_terms + cliffs`), hard circumstance overrides, and ordered `first_match` verdict cuts.

## 6. Subprocess Driver & Exit-Code Semantics

`crates/graphula-ml-core/src/driver.rs` resolves the `graphula` binary via `--graphula-bin` → `GRAPHULA_BIN` → sibling checkout → `PATH`. Compiled temporary graphs use RAII `Drop` guards to delete temp files on every exit path.

- `audit-reward` runs `graphula validate`, `graphula rank-axes`, and per-axis `graphula cliffs`. Zero-influence pruning is read directly from `rank-axes` (`pruned_zero_influence == true`) rather than inferred from empty cliff arrays, avoiding false pruning of smooth linear axes.
- `mine-boundary` invokes `graphula flip` per JSONL row. Because `graphula flip` exits with code `2` (while still emitting valid JSON with `"best": null`) when no boundary is reachable on the requested axis, `mine-boundary` accepts exit codes `{0, 2}` only when stdout parses as canonical JSON, mapping `"best": null` to `status: "unreachable_on_axis"`.
- `calibrate` delegates directly to `graphula tune`, forwards optional M8 stability flags (`--min-margin`, `--held-out`, `--folds`, `--max-fpr`, `--min-precision`, `--min-recall`, `--strict-missing`), preserves exact rational intervals and `unresolved`/`outside_scope` tallies, and attaches a deterministic plateau fragility verdict (`fragile_spike` vs. `moderate_plateau` vs. `stable_plateau`).
- `uncertainty` (`crates/graphula-ml-core/src/uncertainty.rs`) propagates 1D uniform noise boxes, 1D piecewise-constant confidence histograms (`graphula.ml.dist/v1`), and 2D uniform noise boxes through `graphula atlas` / `atlas2d`, integrating exact interval lengths and polygon `area_fraction`s in arbitrary-precision exact rationals (`crates/graphula-ml-core/src/exact.rs`) with zero Monte Carlo sampling and verifying total probability mass equals `1` fail-closed.
- `trial-gate` (`crates/graphula-ml-core/src/trial_gate.rs`) separates deterministic pre-flight checks (1D per-axis zero-influence override invariance across all declared parameters around default non-target state via `audit-reward` + `eval`, failing closed on any unbounded parameter; informational cliff delta; exact `transition`/`batch --compare` blast radius) from live statistical promotion (bounded paired live trials with hard `--max-capital` enforcement and exact arbitrary-precision binomial sign-test combinatorics, capped at `MAX_BINOMIAL_TRIALS = 4096`), emitting a deterministic `PROMOTE`, `HOLD`, or `REJECT` record.

## 7. Language & SDK Hierarchy

1. **Core & CLI (`crates/`):** Zero-dependency Rust (`graphula-ml`).
2. **Primary SDK (`bindings/go/`):** Stdlib-only `CGO_ENABLED=0` Go package (`github.com/graphula-io/graphula-ml/bindings/go`) with deterministic sorted CLI flags and typed JSON/JSONL decoders.
3. **Secondary helper (`bindings/python/`):** Thin stdlib-only wrapper + duck-typed `export_sklearn_tree` (zero `scikit-learn`/`numpy` runtime requirement).

## 8. Challenged Assumptions

| ID | Assumption | Challenge / Mitigation | Status |
|---|---|---|---|
| **A1** | Calling `graphula` per row in `mine-boundary` is fast enough for evaluation datasets | Verified on 12-row RLVR fixture (`< 0.1s` total in Rust & Go tests). For 10k+ row batch mining, a future `graphula` batch-flip mode or streaming stdin protocol will avoid per-row process spawn overhead. | Open (tracked for M2) |
| **A2** | Single-tree compilation covers tabular classifiers | Implemented in M2 (`graphula.ml.ensemble/v1`, `import-xgboost`, `import-lightgbm`, `compile-ensemble`, `audit-ensemble`): balanced binary-tree `add` folding keeps DAG depth `O(log T)`, uniform `10^-d` quantization bounds rational denominators and records exact worst-case error `(1 + rounds) / (2 * 10^d)`, and 2D pairwise auditing uses per-tree active-split pruning + exact 2D difference arrays. | Verified (`M2`) |
| **A3** | Duck-typed `export_sklearn_tree` matches real `scikit-learn` `tree_` layouts | Tested against sklearn's `children_left`, `children_right`, `feature`, `threshold`, and `(1, n_classes)` `value` arrays; rational rounding uses shortest repr first, falling back to `limit_denominator(1_000_000)` only for scientific notation. | Verified on mock layout; real-sklearn CI optional |
| **A4** | `pruned_zero_influence` from `rank-axes` is sound under overrides | Verified live on `rlvr_code_reward.json`: under `safety_status=policy_violation`, all 7 numeric parameters are reported `pruned_zero_influence`. | Verified (`M1`) |

## 9. Security & Trust Boundaries

Untrusted inputs are JSON specs and JSONL datasets. Mitigations:
- Bounded tree recursion (`MAX_TREE_DEPTH = 32`) prevents stack exhaustion.
- Explicit argv arrays via `Command::new` (no shell interpolation) prevent command injection.
- Fail-closed exact scalar validation rejects malformed strings and raw floats before passing files to `graphula`.

## 10. M2 & M3 Architecture

M2 (`ensemble.rs`) and M3 (`overlap.rs`, `conformal.rs`, `report.rs`, `mcp.rs`, plus `calibrate_multi` in `driver.rs`) extend the exact process-boundary design without adding any external Rust, Go, or Python dependencies. Full design details, quantization bounds, difference-array complexity, and MCP tool schemas are documented in [docs/design/m2-m3-ensemble-conformal-viz.md](design/m2-m3-ensemble-conformal-viz.md).
