# M2 & M3 Subsystem Design — Ensembles, Zero-Dep GBDT Importers, Conformal Guarantees, Leakage Guard, Multi-Param Descent, `why`/`viz`, Policy Verification & MCP

- **Status:** Active implementation design (`2026-12-23`)
- **Targets:** Milestones `M2` (Multi-Tree Ensemble Compiler, Zero-Dep XGBoost/LightGBM Importers & Pairwise Audit) and `M3` (Exact Mondrian Conformal Prediction, Leakage Guard, M9 Multi-Parameter Calibration, `why`/`viz` Reports, Author-Time Policy Sign-Off & MCP Stdio Server)
- **Constraints:** Zero external Cargo dependencies (`std` only), strict exact-scalar invariant on all `graphula.ml.*` specs, primary `CGO_ENABLED=0` Go SDK, thin stdlib Python wrapper, local gate `sh hack/ci.sh` as proof of record.

---

## 1. Strategic Scope

`Graphula-io/graphula-ml` does **not** train GBDTs or neural models; it is the **exact rational post-model, RLVR rubric, and policy-governance layer** sitting cleanly above XGBoost, LightGBM, scikit-learn, and LLM judges:

1. **M2 consumes standard GBDT JSON exports directly** via explicit zero-dependency float-to-exact import boundaries (`import-xgboost` and `import-lightgbm`), compiles bounded ensembles (optionally wrapped in hard circumstance overrides and training-range `outside_scope` guards) into `graphula/v1`, and audits exact 2D pairwise feature interactions without exponential blowup.
2. **M3 provides exact statistical & governance guarantees** across *all* `graphula-ml` artifacts (rubrics, trees, ensembles, raw `graphula/v1`): exact arbitrary-precision Mondrian conformal prediction, canonical row-hash leakage detection, Graphula M9 multi-parameter directional descent, unified `why` + zero-JS `viz` HTML/SVG reports, compiler-verified policy sign-off (`verify-policy`), and a zero-dep JSON-RPC 2.0 MCP stdio server.

---

## 2. Milestone M2 — Multi-Tree Ensembles & Zero-Dep GBDT Importers

### 2.1 Input Schema: `graphula.ml.ensemble/v1`

Strict zero-float JSON schema representing an additive tree ensemble (`base + Σ trees`) with optional hard safety/business overrides and training-range `outside_scope` enforcement:

- `schema`: `"graphula.ml.ensemble/v1"`
- `id`, `title?`, `description?`
- `objective`: `"binary"` | `"regression"` | `"multiclass"`
- `classes`: `string[]` (2 labels `[neg, pos]` for `binary`, `>= 2` labels for `multiclass`, optional/empty for `regression`)
- `base`: exact scalar array (length `1` for `binary`/`regression`, length `classes.len()` for `multiclass`)
- `margin`: optional exact scalar binary cut (default `"0"`, i.e., `raw_score >= decision_margin` maps to `classes[1]`)
- `margin_min`, `margin_max`: optional exact bounds for the compiled `decision_margin` tunable parameter (defaults `"-20"`, `"20"` widened to cover `margin` and leaf sums)
- `enforce_training_ranges`: optional bool (default `false`); when `true`, any input feature `< min` or `> max` evaluates to `outsideScope`
- `features`: non-empty `{name, unit?, min, max, default, monotone? (-1|0|1)}`
- `circumstances`: optional discrete enums `{name, values, default}`
- `overrides`: optional hard circumstance overrides `{name, circumstance, value, outside_scope?: bool, verdict?}` (highest precedence, identical to `graphula.ml.rubric/v1`)
- `trees`: non-empty array of indexed additive trees `{id?, class_index? (default 0), nodes: [...]}` where each node is either:
  - Leaf: `{leaf: true, value: <exact scalar>}`
  - Split: `{feature: <name>, cmp?: "<"|"<="|">"|">=" (default "<="), threshold: <exact scalar>, left: <usize>, right: <usize>, default_left?: bool}`
- `provenance`: optional object (`source_format`, `source_hash`, `scale_decimals`, `max_score_error_bound`, `tree_count`, `node_count`).

### 2.2 Safety Bounds & Validation (Fail-Closed)
- `MAX_ENSEMBLE_TREES = 256`, `MAX_ENSEMBLE_NODES = 16384`, `MAX_TREE_DEPTH = 32`.
- Reject raw IEEE-754 JSON floats in every exact scalar field.
- Forward-linked tree DAG verification (`left > idx`, `right > idx`, `left != right`, no node has two parents so exponential shared-child traversals are impossible).
- Monotone constraint verification (when `monotone` is `-1` or `+1` on a feature in `binary`/`regression`, every split on that feature must satisfy `max(left_leaves) <= min(right_leaves)` for `+1`, or `min(left_leaves) >= max(right_leaves)` for `-1`, verified via bottom-up exact rational pass).

### 2.3 Explicit Float-Ingestion Boundaries: `import-xgboost` & `import-lightgbm`

Standard XGBoost (`save_model("model.json")`) and LightGBM (`booster.dump_model()`) JSON exports store IEEE-754 `float64` numbers.

`import-xgboost` and `import-lightgbm` are the **only** places raw JSON floats are accepted:
1. Parse and validate model invariants (`objective`, `num_class`, `num_feature`, `base_score`, tree topology, forward-linked non-shared trees, monotone constraints).
2. **Uniform-denominator exact quantization:** Quantize `base` and every leaf weight onto a single power-of-10 grid `10^d` (default `d = 6`, configurable `1..=9` via `--scale-decimals`) using exact IEEE-754 bit decoding and single integer round-half-away-from-zero (`ExactUint`).
   - **Why uniform scale matters for `graphula`'s `i128` engine:** Summing `T` arbitrary 17-digit decimals causes `lcm` of denominators to explode past `i128::MAX` by tree 3. With a uniform denominator `10^d`, every partial sum across `T = 256` trees keeps denominator dividing `10^d` (zero `i128` overflow).
   - **Provable rounding receipt:** Each of the `1 + T_c` summands (base + `T_c` trees per class) moves by at most `1 / (2 * 10^d)`, so the exact worst-case raw-score error bound is `(1 + T_c) / (2 * 10^d)` stored as an exact rational string in `provenance.max_score_error_bound`.
3. Auto-populate `features[i].min`/`max` from explicit `feature_ranges` (or padded split extent if absent), set `default` to the midpoint `(min + max) / 2`, preserve `classes` and `monotone`, and optionally attach hard circumstance `--overrides` and `--enforce-ranges`.

### 2.4 Compilation to `graphula/v1` (`compile-ensemble`)
- Emits `domain: "ml-tree-ensemble"` with balanced binary `add` folding (`O(log T)` DAG depth), `outside_scope` overrides, hard circumstance overrides (`first_match`), `param_missing -> unresolved`, and optional training-range `outside_scope` guards.
- `resolve_to_graphula_v1` in `driver.rs` transparently resolves `graphula.ml.ensemble/v1`, so `audit-reward`, `mine-boundary`, `calibrate`, `uncertainty`, `trial-gate`, and `verify-policy` work seamlessly on compiled ensembles.

### 2.5 Exact Pairwise Interaction Audit (`audit-ensemble`)
Addressing Challenged Assumption A2 (`docs/DESIGN.md` §8): for axis-aligned ensembles, `audit-ensemble` runs an **in-process exact rational 2D grid sweep** using per-tree active-split pruning + 2D rectangle difference arrays + 2D prefix sums in exact `ExactRat`, reporting `joint_only_verdicts` and the exact cheapest 2D flip witness.

---

## 3. Milestone M3 — Conformal Guarantees, Leakage Guard, M9 Descent, `why`/`viz`, Policy Verification & MCP

### 3.1 Exact Arbitrary-Precision Mondrian Conformal Calibration (`conformal.rs`)
- Exact integer/rational rank `k = ceil((n + 1) * (1 - alpha))` (zero float nudges), exact closed-form `conformal_min_rows(alpha) = ceil(1/alpha) - 1`, explicit `unresolved`/`outside_scope` counts, and built-in `leakage_check`.

### 3.2 Canonical Row-Hash Leakage Guard (`overlap.rs`)
- Pure-Rust canonical JSON row normalizer + 128-bit dual FNV-1a/SplitMix64 row fingerprint comparing train/calib vs held-out/test sets (`--fail-on-overlap`).

### 3.3 Multi-Parameter Calibration via Graphula M9 (`calibrate-multi`)
- Delegates to `graphula descent` preserving `DESCENT_SCOPE_LABEL` and `leakage_check`.

### 3.4 Unified `why` & Zero-JS Self-Contained HTML `viz` (`report.rs`)
- `why` (`graphula.ml.why/v1`) combines `explain`, `rank-axes`, nearest 1D `flip`, and optional 1D `uncertainty`.
- `viz` renders a zero-JS, zero-CDN CSP-locked (`default-src 'none'`) HTML/SVG report with light/dark theme support.

### 3.5 Author-Time Compiler-Verified Policy Sign-Off (`verify-policy` / `policy_verify.rs`)
- Turns NL-to-policy drafting into a closed-loop compile-verify-repair-signoff cycle (`graphula.ml.policy_signoff/v1`):
  1. Compiles and validates any candidate `graphula/v1`, rubric, tree, or ensemble spec (`graphula validate`), emitting machine-actionable `repair_diagnostics[]` on failure.
  2. Runs `graphula omissions` to surface unguarded missing parameters/circumstances.
  3. Audits `cite` provenance coverage across rule nodes and runs `audit-reward` to extract every discontinuous cliff, `outsideScope`/`unresolved` coverage gap, and zero-influence dead axis.
  4. Synthesizes concrete human-readable **cliff sign-off cards** (`signoff_cards[]`) with exact rational tipping points, before/after verdicts, and node citations for human approval before freezing `graphula/v1`.

### 3.6 Zero-Dependency MCP Stdio Server (`mcp.rs`)
- Command: `graphula-ml mcp [--graphula-bin path]`, protocol `2025-11-25`, 2 MiB line cap, zero external deps.
- Exposes 9 read-only tools: `ml.audit_reward`, `ml.why`, `ml.calibrate`, `ml.calibrate_multi`, `ml.uncertainty`, `ml.conformal`, `ml.audit_ensemble`, `ml.trial_gate`, and `ml.verify_policy` (accepting `spec_path` or inline `spec_json` for zero-disk LLM repair loops).
