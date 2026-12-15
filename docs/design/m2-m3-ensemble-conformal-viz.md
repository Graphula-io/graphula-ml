# M2 & M3 Subsystem Design — Ensembles, Native `grove` Bridge, Conformal Guarantees, Leakage Guard, Multi-Param Descent, `why`/`viz`, and MCP

- **Status:** Active implementation design (`2026-12-14`)
- **Targets:** Milestones `M2` (Multi-Tree Ensemble Compiler, Native `grove` Bridge & Pairwise Audit) and `M3` (Exact Mondrian Conformal Prediction, Leakage Guard, M9 Multi-Parameter Calibration, `why`/`viz` Reports & MCP Stdio Server)
- **Constraints:** Zero external Cargo dependencies (`std` only), strict exact-scalar invariant on all `graphula.ml.*` specs, primary `CGO_ENABLED=0` Go SDK, thin stdlib Python wrapper, local gate `sh hack/ci.sh` as proof of record.

---

## 1. Strategic Split vs. `netstar-labs/grove`

`netstar-labs/grove` (Apache-2.0, pure Go stdlib GBDT) excels at **training and inline scoring of axis-aligned tree ensembles**. `Graphula-io/graphula-ml` does **not** duplicate GBDT training; it is the **exact rational post-model, RLVR rubric, and policy-governance layer** sitting cleanly above `grove`, XGBoost/LightGBM, scikit-learn, and LLM judges:

1. **M2 consumes `grove` models directly** via an explicit float-to-exact import boundary (`import-grove`), compiles bounded ensembles (optionally wrapped in hard circumstance overrides and training-range `outside_scope` guards) into `graphula/v1`, and audits exact 2D pairwise feature interactions without exponential blowup.
2. **M3 adopts the highest-leverage ergonomics learned from `grove`** across *all* `graphula-ml` artifacts (rubrics, trees, ensembles, raw `graphula/v1`): exact arbitrary-precision Mondrian conformal prediction, canonical row-hash leakage detection, Graphula M9 multi-parameter directional descent, unified `why` + zero-JS `viz` HTML/SVG reports, and a zero-dep JSON-RPC 2.0 MCP stdio server.

---

## 2. Milestone M2 — Multi-Tree Ensembles & Native `grove` Bridge

### 2.1 Input Schema: `graphula.ml.ensemble/v1`

Strict zero-float JSON schema representing an additive tree ensemble (`base + Σ trees`) with optional hard safety/business overrides and training-range `outside_scope` enforcement:

- `schema`: `"graphula.ml.ensemble/v1"`
- `id`, `title?`, `description?`
- `objective`: `"binary"` | `"regression"` | `"multiclass"`
- `classes`: `string[]` (2 labels `[neg, pos]` for `binary`, `>= 2` labels for `multiclass`, optional/empty for `regression`)
- `base`: exact scalar array (length `1` for `binary`/`regression`, length `classes.len()` for `multiclass`)
- `margin`: optional exact scalar binary cut (default `"0"`, i.e., `raw_score >= decision_margin` maps to `classes[1]`)
- `margin_min`, `margin_max`: optional exact bounds for the compiled `decision_margin` tunable parameter (defaults `"-20"`, `"20"` widened to cover `margin` and leaf sums)
- `enforce_training_ranges`: optional bool (default `false`); when `true`, any input feature `< min` or `> max` evaluates to `outsideScope` (mirroring `grove` `Assess`)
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
- Forward-linked tree DAG verification (`left > idx`, `right > idx`, `left != right`, no node has two parents — matching `grove` `validateTree` so exponential shared-child traversals are impossible).
- Monotone constraint verification (when `monotone` is `-1` or `+1` on a feature in `binary`/`regression`, every split on that feature must satisfy `max(left_leaves) <= min(right_leaves)` for `+1`, or `min(left_leaves) >= max(right_leaves)` for `-1`, verified via bottom-up exact rational pass).

### 2.3 Explicit Float-Ingestion Boundary: `import-grove`

Raw `netstar-labs/grove` `model.json` files (schema `version: 1 | 2`) contain IEEE-754 `float64` numbers and Go `omitempty` zero-value omissions (`f`, `t`, `v`, `leaf`, `dl` omitted when zero/false).

`import-grove <grove_model.json>` is the **only** place raw JSON floats are accepted:
1. Parses and validates `grove` model invariants (`version in {1, 2}`, `objective`, `num_class`, `num_feature`, `base`, `rounds`, forward-linked non-shared trees, monotone constraints).
2. **Uniform-denominator exact quantization:** Quantizes `base` and every leaf weight onto a single power-of-10 grid `10^d` (default `d = 6`, configurable `1..=9` via `--scale-decimals`).
   - **Why uniform scale matters for `graphula`'s `i128` engine:** Summing `T` arbitrary 17-digit decimals causes `lcm` of denominators to explode past `i128::MAX` by tree 3. With a uniform denominator `10^d`, every partial sum across `T = 256` trees keeps denominator dividing `10^d` (zero `i128` overflow!).
   - **Provable rounding receipt:** Each of the `1 + T_c` summands (base + `T_c` trees per class) moves by at most `1 / (2 * 10^d)`, so the exact worst-case raw-score error bound is `(1 + T_c) / (2 * 10^d)` stored as an exact rational string in `provenance.max_score_error_bound`.
   - Thresholds and training ranges are similarly quantized cleanly (exact decimal if already within `d` digits, else rounded to `10^d`).
3. Auto-populates `features[i].min`/`max` from `grove`'s `ranges` (or padded split extent if `ranges` is absent), sets `default` to the midpoint `(min + max) / 2`, preserves `classes`, `monotone`, and `hash` (`provenance.source_hash`), and optionally attaches hard circumstance `--overrides` and `--enforce-ranges`.

### 2.4 Compilation to `graphula/v1` (`compile-ensemble`)
- Emits `domain: "ml-tree-ensemble"` with:
  - `raw_score` (`binary`/`regression`) or `raw_score_<channel_index>` (`multiclass`): guarded by `outside_scope` overrides, then `param_missing` -> `unresolved`, then optional training-range checks -> `outside_scope`, then balanced binary `add` over `[base, tree_0, tree_1, ...]`.
  - `verdict` (`binary`/`multiclass`): guarded by `outside_scope` overrides, then hard non-`outside_scope` circumstance overrides (`first_match`), then `param_missing` -> `unresolved`, then optional training-range checks -> `outside_scope`, then `raw_score >= decision_margin` (`binary`) or exact lowest-index tie-breaking `argmax` (`multiclass`). Non-`outside_scope` overrides are rejected on `regression` ensembles fail-closed.
- `resolve_to_graphula_v1` in `driver.rs` transparently resolves `graphula.ml.ensemble/v1`, so `audit-reward`, `mine-boundary`, `calibrate`, `uncertainty`, and `trial-gate` work seamlessly on compiled ensembles.

### 2.5 Exact Pairwise Interaction Audit (`audit-ensemble`)
Addressing Challenged Assumption A2 (`docs/DESIGN.md` §8): compiling a large multi-tree ensemble and naively running full 2D polytope splits can grow fast. For axis-aligned ensembles, `audit-ensemble` implements an **in-process exact rational 2D grid sweep** using `grove`'s rectangle difference-array + 2D prefix-sum algorithm in exact `ExactRat`:
1. Hold all features except `(axis_x, axis_y)` fixed at base/default values (`--param k=v`).
2. Per-tree active-split pruning: walk each tree along fixed features so only splits on `axis_x` or `axis_y` actually reachable under the fixed context survive, extracting exact sorted unique thresholds `xs` and `ys`.
3. Map each surviving leaf to its rectangle `[ix0, ix1) × [iy0, iy1)` on the `(nx × ny)` cell grid and add `leaf_value` to 4 corners of an exact 2D difference array (`ExactRat`), then run one 2D prefix sum (`O(T * active_leaves + nx * ny)`).
4. Report exact `cell_count`, `x_thresholds`, `y_thresholds`, `verdict_counts`, `single_axis_x_flips`, `single_axis_y_flips`, `joint_only_verdicts` (verdicts reachable in 2D that neither 1D slice reaches — proving genuine pairwise feature interaction!), and the exact cheapest 2D flip witness from the nominal point.

---

## 3. Milestone M3 — Conformal Guarantees, Leakage Guard, M9 Descent, `why`/`viz`, & MCP

### 3.1 Exact Arbitrary-Precision Mondrian Conformal Calibration (`conformal.rs`)
- Command: `graphula-ml conformal <spec.json> --calib <calib.jsonl> --score-node <node> --negative <label> --positive <label> [--label-node verdict] [--mode class|marginal] [--alpha 1/10] [--test <test.jsonl>] [--strict-missing] [--fail-on-overlap]`
- Uses `graphula batch` on `--calib` (and optional `--test`), computes exact rational nonconformity scores via `ExactRat` (zero floats!), computes exact rank `k = ceil((n + 1) * (1 - alpha))` purely in integer/rational arithmetic (eliminating `grove`'s `1e-12` float nudge!), enforces exact closed-form `conformal_min_rows(alpha) = ceil(1/alpha) - 1` per class (`all_included = true` when insufficient rows), and reports:
  - Exact per-class thresholds `q_nonconformity_exact`, `score_cutoff_exact` / `score_cutoff_decimal`
  - Built-in `leakage_check` between `--calib` and `--test`
  - On `--test`: exact per-class coverage ratios, singleton auto-clear counts & purity ratios, multi-class uncertain counts, empty-set counts, `other_labels`, and epistemic `unresolved` / `outside_scope` counts (never coerced into covered sets!).

### 3.2 Canonical Row-Hash Leakage Guard (`overlap.rs`)
- Pure-Rust canonical JSON row normalizer (stripping `"id"` and `"expected"`, omitting empty `"params"`/`"circumstances"`, and normalizing equivalent exact scalar encodings via `ExactRat`) + 128-bit dual FNV-1a/SplitMix64 row fingerprint.
- Automatically compares `--input` vs `--held-out` in `calibrate` and `calibrate-multi`, and `--calib` vs `--test` in `conformal`.
- Emits `"leakage_check": {"schema", "status", "reference_rows", "candidate_rows", "exact_overlap_count", "same_dataset", "reference_fingerprint", "candidate_fingerprint", "sample_overlapping_ids"}` (non-breaking warning by default so M1 fixtures remain valid; `--fail-on-overlap` turns any overlap or stdin `'-'` input into a hard error).

### 3.3 Multi-Parameter Calibration via Graphula M9 (`calibrate-multi`)
- Command: `graphula-ml calibrate-multi <spec.json> --input <labeled.jsonl> --params <p1,p2,...> --output <node> --positive <label> [--restarts 3] [--seed 0] [--max-iters 50] [--min-margin q] [--held-out file.jsonl] [--fail-on-overlap] [--json]`
- Delegates to `graphula descent` (Graphula v0.2.0 M9), preserves `DESCENT_SCOPE_LABEL`, attaches `leakage_check`, and returns canonical `graphula.ml.calibrate_multi/v1`.

### 3.4 Unified `why` & Zero-JS Self-Contained HTML `viz` (`report.rs`)
- **`graphula-ml why <spec.json> --output <node> [--param k=v]... [--circumstance k=v]... [--target <expr>] [--radius <r>] [--json]`**
  - Runs `graphula eval` + `graphula explain` + `graphula rank-axes` (+ optional nearest exact 1D flip along the top active axis and optional 1D noise-box `uncertainty`) and returns a single unified verdict card (`graphula.ml.why/v1`) showing epistemic status, active branches/citations, axis sensitivity ranking, nearest flip, and flip probability.
- **`graphula-ml viz <spec.json> --output <node> --out <report.html> [--param k=v]... [--circumstance k=v]... [--axis <p>] [--axis-x <px> --axis-y <py>]`**
  - Emits one standalone, **zero-JS, zero-CDN** HTML/SVG report (`Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; img-src data:`) supporting light & dark mode via `@media (prefers-color-scheme: dark)`:
    - Spec/model header card (schema, graph ID, provenance/rounding bound if ensemble, pruned zero-influence axes)
    - Exact SVG axis sensitivity & cliff chart + matching numeric table
    - Exact 1D sweep regime step SVG along the primary/requested axis + table
    - For ensembles with `--axis-x/--axis-y`: exact 2D pairwise interaction grid SVG + table

### 3.5 Zero-Dependency MCP Stdio Server (`mcp.rs`)
- Command: `graphula-ml mcp [--graphula-bin path]`
- Protocol `2025-11-25`, 2 MiB line cap, zero external deps (matching `graphula-security mcp`).
- Tools exposed (8 read-only tools): `ml.audit_reward`, `ml.why`, `ml.calibrate`, `ml.calibrate_multi`, `ml.uncertainty`, `ml.conformal`, `ml.audit_ensemble`, `ml.trial_gate`.

---

## 4. Acceptance Criteria
- `hack/acceptance/m2.sh`: proves `import-grove` on a synthetic multi-tree `grove` model with `--overrides` and `--enforce-ranges` (validating quantization error bound, monotone preservation, positive-control + fail-closed monotone rejection, and float rejection on raw ensemble JSON), `compile-ensemble` validated by `graphula validate`, hard safety override holding under OOB features and pruning all numeric axes (`pruned_zero_influence`), and `audit-ensemble` exact 2D pairwise interaction detection (`joint_only_verdicts: ["block"]`, exact infimum L1 cost `11/20`).
- `hack/acceptance/m3.sh`: proves exact Mondrian conformal per-class coverage & `Overlap` leakage detection (`--fail-on-overlap` fail-closed rejection with `data leakage detected`), M9 `calibrate-multi` directional optimality over multi-parameter rubric, `why` unified card, zero-JS `viz` HTML/SVG output (verifying CSP & no `<script>`), and `graphula-ml mcp` JSON-RPC 2.0 `initialize` + `tools/list` (8 tools) + `tools/call` round-trip.
- Full Go (`CGO_ENABLED=0`) & Python SDK parity + `sh hack/ci.sh` 100% green.
