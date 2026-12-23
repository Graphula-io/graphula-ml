# Graphula-ML v1 Specification

Status: `v0.1.0-alpha.0` (verified locally across `M0`–`M3`).

Graphula-ML defines four exact input schemas (`graphula.ml.tree/v1`, `graphula.ml.rubric/v1`, `graphula.ml.ensemble/v1`, and `graphula.ml.dist/v1`), explicit zero-dependency float-to-exact quantization importers for standard XGBoost JSON (`import-xgboost`) and LightGBM `dump_model()` JSON (`import-lightgbm`), paired trial JSONL records targeting public [Graphula](https://github.com/Graphula-io/graphula) `graphula/v1`, and canonical JSON output schemas produced by its auditing, boundary-mining, calibration, multi-parameter descent, uncertainty, conformal, explanation, author-time policy verification (`verify-policy`), and trial-gating commands (plus standalone zero-JS CSP HTML/SVG `viz` reports and a zero-dependency JSON-RPC 2.0 `mcp` server).

## 1. Exact Scalar Rule (Global Invariant)

Every numeric threshold, bound, factor, default, cliff delta, or JSONL input parameter **must** be encoded as either:

- a JSON integer (`-42`, `0`, `100`) representable in checked `i128`, or
- a JSON string matching `[-+]?[0-9]+(/[1-9][0-9]*)?` (no internal spaces, positive denominator) or `[-+]?[0-9]+(\.[0-9]+)?` (at most 38 fractional digits) within checked `i128` bounds (`"3/4"`, `"-1/5"`, `"50.5"`, `"2000"`).

Raw JSON floating-point literals (`0.5`, `50.5`, `1e-3`), zero or negative denominators (`"1/0"`, `"1/-2"`), `NaN`/`Infinity`, overflow values, and scientific notation are **rejected fail-closed** at parse time.

## 1.1 Explicit-`null` Missingness Contract

Compiled `graphula/v1` graphs declare a fallback `"default"` on every parameter so interactive single-axis sweeps work without specifying every parameter on the CLI. Consequently, in JSONL datasets passed to `mine-boundary` and `calibrate`:

- Passing an **explicit `null`** (`"correctness_score": null` or `"safety_status": null`) forwards `<name>=missing` to `graphula`, triggering the `unresolved` guard (or `skipped_missing_axis` when the swept `--axis` itself is `null` or omitted).
- **Omitting** a non-swept key falls back to its declared `"default"` value. Always emit explicit `null` for missing signals or circumstances in evaluation datasets.

---

## 2. Input Schema: `graphula.ml.tree/v1`

Represents an axis-aligned decision tree (classification or regression) with bounded numeric features.

| Field | Type | Required | Description |
|---|---|---|---|
| `schema` | string | yes | Must equal `"graphula.ml.tree/v1"` |
| `id` | string | yes | Stable graph identifier |
| `title` | string | no | Human-readable title (defaults to `id`) |
| `description` | string | no | Description of the tree |
| `output_type` | `"sym"` \| `"num"` | no | Leaf output kind (default `"sym"`) |
| `features` | array | yes | Non-empty list of `{name, unit?, min, max, default}` |
| `root` | node | yes | Recursive decision tree node (max depth `32`) |

### Node structure

- **Split node:** `{label?, feature, cmp? ("<"|"<="|">"|">=", default "<="), threshold, left, right}` where `left` is the `then` branch when `feature <cmp> threshold` holds and `right` is the `else` branch.
- **Leaf node:** `{id?, leaf}` where `id` is unique across the tree and `leaf` is a string (`sym`) or exact scalar (`num`).

### Compilation target (`graphula/v1`)

Emits `domain: "ml-decision-tree"` with two nodes:
- `prediction`: guarded by `param_missing` over all declared features (`unresolved` if any feature is missing), otherwise nested `when` expressions returning `sym` or `const`.
- `leaf_id`: identical guard and split tree returning the active leaf identifier (`sym`) for exact provenance.

---

## 3. Input Schema: `graphula.ml.rubric/v1`

Represents an RLVR, LLM-as-a-judge, or post-model classifier scoring rubric.

| Field | Type | Required | Description |
|---|---|---|---|
| `schema` | string | yes | Must equal `"graphula.ml.rubric/v1"` |
| `id` | string | yes | Stable rubric identifier |
| `score_min`, `score_max` | exact scalar | no | Output clamp range (defaults `"0"`, `"100"`) |
| `signals` | array | yes | Non-empty model/judge input signals `{name, unit?, min, max, default, required? (default true)}` |
| `tunables` | array | no | Calibratable weights/cutoffs `{name, unit?, min, max, default, required? (default false)}` |
| `circumstances` | array | no | Discrete context enums `{name, values, default}` |
| `blend` | object | no | Tunable weighted convex blend `{weight_param, signal_a, signal_b, scale?}` computing `scale * (w * a + (100 - w) * b) / 100` |
| `linear_terms` | array | no | Additive linear terms `{signal, factor}` |
| `cliffs` | array | no | Discontinuous bonus/penalty rules `{id, signal, cmp, threshold, delta, description?}` |
| `overrides` | array | no | Circumstance overrides `{name, circumstance, value, outside_scope?: bool, verdict?}` |
| `verdict_cuts` | array | yes | Ordered `reward_score >= threshold_param` cuts `{name, threshold_param, verdict}` |
| `default_verdict` | string | no | Fallback verdict symbol (default `"fail"`) |

### Epistemic Precedence

1. `outside_scope` overrides wrap both `reward_score` and `verdict` first (highest precedence).
2. Missing required signals trigger `unresolved` on `reward_score` rather than silently substituting `0`.
3. Hard non-`outside_scope` circumstance overrides precede `verdict_cuts` inside `first_match`.

---

## 4. Output Schemas

### `graphula.ml.audit/v1` (`audit-reward --json`)

```json
{
  "schema": "graphula.ml.audit/v1",
  "graph_id": "rlvr-code-reward",
  "source_schema": "graphula.ml.rubric/v1",
  "total_discontinuous_cliffs": 2,
  "total_label_flips": 8,
  "pruned_zero_influence_axes": ["review_threshold"],
  "axis_cliffs": [...],
  "axis_ranking": {...}
}
```

### `graphula.ml.boundary/v1` (`mine-boundary --json`, JSONL)

One canonical JSON object per input JSONL row:

- Common fields on every row: `schema` (`"graphula.ml.boundary/v1"`), `id` (row identifier, defaulting to `"row-<1-based-line>"`), `axis`, and `status`.
- `status`: `"already_satisfied"`, `"mined_boundary"`, `"unreachable_on_axis"`, or `"skipped_missing_axis"`.
- When `status != "skipped_missing_axis"`, the row also includes `start_at` (exact scalar string), `target` (target constraint expression), and `best` (the exact `graphula flip` best candidate object containing `target_at`, `delta`, `distance`, optional grid-snapped `actionable`, `active_branches`, and `citations`, or `null` when unreachable).
- When `status == "skipped_missing_axis"` (the swept `--axis` key is `null` or absent in `params`), `start_at`, `target`, and `best` are omitted.

### `graphula.ml.calibrate/v1` (`calibrate --json`)

Top-level JSON envelope:

```json
{
  "schema": "graphula.ml.calibrate/v1",
  "graph_id": "rlvr-code-reward",
  "source_schema": "graphula.ml.rubric/v1",
  "stability": {
    "has_feasible_interval": true,
    "margin_exact": "3/70",
    "margin_decimal": "0.042857",
    "consensus_non_empty": true,
    "held_out_f1": "1",
    "verdict": "moderate_plateau"
  },
  "tune": {
    "axis": "weight_correctness",
    "objective": "f1",
    "best": {
      "interval": "[60, 480/7)",
      "witness": "450/7",
      "margin": "3/70",
      "f1": "1",
      "precision": "1",
      "recall": "1",
      "fpr": "0",
      "unresolved": 1,
      "outside_scope": 1
    }
  }
}
```

Supports optional M8 stability flags (`--min-margin`, `--held-out`, `--folds`, `--max-fpr`, `--min-precision`, `--min-recall`, `--strict-missing`). `stability.verdict` classifies the optimal region as `"infeasible"`, `"unstable_no_fold_consensus"`, `"fragile_spike"` (`margin < 1/50`), `"moderate_plateau"` (`1/50 <= margin < 1/20`), or `"stable_plateau"` (`margin >= 1/20`).

When `graphula tune` finds no feasible interval (for example, all rows are `unresolved` or `outside_scope` under constraints, exiting with code `2`), `calibrate` succeeds and preserves `"best": null` inside `tune`. Undefined rate metrics (zero denominator) appear as `null` in JSON.

---

## 5. Exact Uncertainty Propagation

### Input Schema: `graphula.ml.dist/v1`

Represents a 1D piecewise-constant rational confidence distribution over one declared bounded parameter:

```json
{
  "schema": "graphula.ml.dist/v1",
  "axis": "correctness_score",
  "buckets": [
    { "lo": "65", "hi": "72", "weight": "1/5" },
    { "lo": "72", "hi": "82", "weight": "3/5" },
    { "lo": "82", "hi": "88", "weight": "1/5" }
  ]
}
```

Invariants (fail-closed): non-empty `buckets` (max `1024`), exact scalar strings/integers (zero raw floats), `lo < hi` inside declared parameter bounds, `weight > 0`, and non-overlapping buckets.

### Output Schema: `graphula.ml.uncertainty/v1` (`uncertainty --json`)

Produced by 1D uniform noise boxes (`--axis`, `--at`, `--radius`), 1D histograms (`--dist`), or 2D uniform noise boxes (`--axis-x/--at-x/--radius-x --axis-y/--at-y/--radius-y`) over `graphula atlas` / `atlas2d`:

- `mode`: `"1d_box"`, `"1d_histogram"`, or `"2d_box"`.
- `nominal_outcome`: exact `graphula eval` outcome at the nominal point (or weighted mean for histograms), preserving `"<unresolved>"` and `"<outside_scope>"`.
- `verdict_probabilities`: exact reduced rational probabilities (`probability_exact`, `probability_decimal`, `regime_count`) summing to exactly `1` (verified fail-closed).
- `flip_probability_exact` / `flip_probability_decimal`: exact rational `1 - P(nominal_outcome)`.
- `reachable_outcomes`: sorted list of every outcome reachable inside the uncertainty domain (including zero-measure boundary regimes).
- `robustness`: `"CERTAIN"` (`flip == 0` and single reachable outcome), `"ROBUST"` (`flip <= 1/20`), `"UNCERTAIN"` (`1/20 < flip <= 1/4`), or `"FRAGILE"` (`flip > 1/4`).

---

## 6. Pre-Trial Safety & Paired Live-Trial Gate

### Paired Trial JSONL Input (`--trials <paired.jsonl>`)

Each line represents one paired live trial where incumbent and candidate ran side-by-side under bounded risk:

```json
{"id":"trial-01","incumbent_win":false,"candidate_win":true,"incumbent_outcome":"-12.5","candidate_outcome":"18.25","capital_used":"1500"}
```

- Exact scalar rule applies to `incumbent_outcome`, `candidate_outcome`, and `capital_used` (raw IEEE-754 floats rejected fail-closed).
- Discordant wins use explicit `(incumbent_win, candidate_win)` booleans if present, otherwise exact `candidate_outcome > incumbent_outcome` comparison.
- When `--max-capital <q>` is set, every row must supply non-negative `capital_used`; any row exceeding `q` is recorded in `capital_cap_breaches` and forces verdict `"REJECT"`.

### Output Schema: `graphula.ml.trial_gate/v1` (`trial-gate --json`)

- `verdict`: `"PROMOTE"`, `"HOLD"`, or `"REJECT"`.
- `pre_trial`: 1D per-axis safety invariant checks across all declared parameters around default non-target state (`safety_passed`, per-invariant actual verdict, `skipped_unbounded_axes` rejected fail-closed, and zero-influence axis pruning; joint multi-axis or multi-circumstance interactions in arbitrary `graphula/v1` require explicit structural/2D checks), informational cliff delta (`new_discontinuous_cliffs`), and exact blast radius (`transition` and/or `replay` drift fractions checked against `--max-blast-radius`).
- `live_trials`: discordant head-to-head counts (`candidate_wins_discordant`, `incumbent_wins_discordant`, `ties`), exact arbitrary-precision one-sided binomial sign-test p-values (`exact_p_value_candidate_better`, `exact_p_value_incumbent_better`, max `4096` discordant pairs), exact `net_outcome_delta_exact`, `max_capital_observed`, and `capital_cap_breaches`.

---

## 7. Multi-Tree Additive Ensembles & Zero-Dep GBDT Importers (M2)

### Input Schema: `graphula.ml.ensemble/v1`

Represents a bounded additive axis-aligned decision-tree ensemble (binary, multiclass argmax, or regression) with optional hard circumstance overrides and optional training-range `outside_scope` guards. Raw IEEE-754 JSON floats are rejected fail-closed.

| Field | Type | Required | Description |
|---|---|---|---|
| `schema` | string | yes | Must equal `"graphula.ml.ensemble/v1"` |
| `id` | string | yes | Stable graph identifier |
| `objective` | `"binary"` \| `"multiclass"` \| `"regression"` | yes | Scoring & verdict head |
| `classes` | array of string | binary/multiclass | Ordered class labels (2 for `binary`, `>= 2` for `multiclass`) |
| `base` | array of exact scalar | yes | Per-class base margins (`1` for binary/regression, `C` for multiclass) |
| `margin` | exact scalar | no | Tunable binary decision cutoff `decision_margin` (default `"0"`) |
| `enforce_training_ranges` | bool | no | Emit outermost `outside_scope` guards when any feature leaves `[min, max]` |
| `features` | array | yes | Non-empty list `{name, unit?, min, max, default, monotone? (-1|0|+1)}` |
| `circumstances` | array | no | Discrete context enums `{name, values, default}` |
| `overrides` | array | no | Hard policy overrides `{name, circumstance, value, outside_scope?: bool, verdict?}` |
| `trees` | array | yes | `1..=256` flat indexed trees (`<= 16384` total nodes, depth `<= 32`), each `{id, class_index, nodes}` |
| `provenance` | object | no | Optional quantization audit record (`source_format`, `source_hash`, `scale_decimals`, `max_score_error_bound`, `tree_count`, `node_count`) |

Compilation (`compile-ensemble`) emits each tree as its own `graphula/v1` DAG node (`tree_0`, …) and folds sums via a balanced binary `add` tree (`O(log T)` AST depth), exposing `raw_score` (or `raw_score_<channel_index>` for multiclass) and `verdict`. Epistemic precedence on `verdict` is strictly unified across compilation, direct evaluation, and pairwise auditing: (1) `outside_scope` circumstance overrides, (2) hard non-`outside_scope` circumstance overrides (non-regression; regression rejects non-`outside_scope` overrides fail-closed), (3) missing required feature (`unresolved`), (4) `enforce_training_ranges` (`outside_scope`), (5) margin cut / argmax.

### Explicit Quantization Boundaries: `import-xgboost` & `import-lightgbm`

`import-xgboost` (standard XGBoost `save_model("model.json")` `gbtree`/`dart` JSON) and `import-lightgbm` (standard LightGBM `booster.dump_model()` JSON) convert float-based tree ensembles into exact `graphula.ml.ensemble/v1` by uniformly quantizing thresholds and leaf values onto `10^-d` (`--scale-decimals`, default `6`) via exact IEEE-754 bit decoding and single integer round-half-away-from-zero (`ExactUint`, zero `f64` scaling/double-rounding). Both enforce DAG single-parent topology and exact monotone constraints (`monotone: [-1|0|+1]`) fail-closed, preserve `default_left` metadata (while evaluating missing features to `unresolved` per §1.1), and record the exact worst-case raw-score error bound `(1 + rounds) / (2 * 10^d)` (for inputs following the same split path) in `provenance.max_score_error_bound`.

### Output Schema: `graphula.ml.ensemble_audit/v1` (`audit-ensemble --json`)

Exact 2D pairwise interaction audit using per-tree active-split pruning and exact `ExactRat` 2D rectangle difference arrays + prefix sums (`MAX_PAIRWISE_GRID_CELLS = 250000`):

- Validates nominal coordinates lie within `[min, max]` and rejects unknown parameter/circumstance keys fail-closed.
- Reports `nx_cells`, `ny_cells`, `cell_count`, `flip_edges`, `verdict_counts`, `slice_x_verdicts`, `slice_y_verdicts`, `joint_only_verdicts` (verdicts reachable in 2D that neither 1D nominal slice can reach), and `cheapest_2d_flip` (exact interval-infimum normalized L1 cost, `x_boundary_at`, `y_boundary_at`, `boundary_open`, plus interior cell witness `x_witness`/`y_witness`).

---

## 8. Conformal Prediction, Leakage Guard, Multi-Param Descent, `why`/`viz`, & MCP (M3)

### Canonical Leakage Guard (`leakage_check`)

Attached automatically to `calibrate --held-out`, `calibrate-multi --held-out`, and `conformal --test`: computes order-independent canonical feature+circumstance JSONL row hashes (ignoring row `id` and `expected`, omitting empty `params`/`circumstances` objects, and normalizing equivalent exact scalar encodings such as `50`, `"50"`, `"50.0"`, `"100/2"`) and flags exact overlaps (`status: "clean"` or `"overlap_detected"`). Passing `--fail-on-overlap` exits non-zero whenever `exact_overlap_count > 0` or when either input is stdin (`-`).

### Output Schema: `graphula.ml.conformal/v1` (`conformal --json`)

Exact arbitrary-precision split conformal prediction (`--mode class` Mondrian per-class or `--mode marginal`) over any numeric `--score-node`:

- Computes exact integer rank `ceil((n + 1) * (1 - alpha))` via `ExactRat::ceil_usize()` with zero float nudge.
- Preserves `calibration_unresolved` and `calibration_outside_scope` explicitly.
- Emits per-class finite `score_cutoff` (`all_included` when `n < min_rows_for_finite_threshold`), `leakage_check`, and optional `test_evaluation` (`overall_coverage`, `per_class_coverage`, `singletons`, `ambiguous_multi_class`, `empty_sets`).

### Output Schema: `graphula.ml.calibrate_multi/v1` (`calibrate-multi --json`)

Wraps Graphula M9 `graphula descent` over `>= 2` coupled parameters, preserving `scope_label` verbatim (explicitly marking directional search as not a global optimum over `> 2` parameters) and attaching `leakage_check`.

### Output Schema: `graphula.ml.why/v1` (`why --json`) & Standalone `viz` HTML/SVG

- `why` unifies exact `graphula explain`, `rank-axes` (including `pruned_zero_influence_axes`), optional nearest 1D `flip`, and optional 1D noise-box `uncertainty` into one verdict card.
- `viz` renders a single-file, zero-JavaScript, zero-CDN HTML/SVG report with `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">`, automatic light/dark theming, SVG axis sensitivity bars, SVG 1D regime sweep, optional SVG 2D pairwise interaction grid, and accessible HTML tables.

### Output Schema: `graphula.ml.policy_signoff/v1` (`verify-policy --json` & MCP `ml.verify_policy`)

Author-time compiler-verified NL-to-policy check and sign-off generator:
- Compiles and validates any candidate `graphula/v1`, rubric, tree, or ensemble draft (from file or inline `spec_json` over MCP), returning structured `repair_diagnostics[]` (`code`, `severity`, `message`, `hint`) whenever parsing, exact-scalar enforcement, or `graphula validate` fails.
- Audits node-level `cite` provenance (`--require-citations`), probes structural missing-input handling across every declared bounded axis (`--strict-missing-guards`), flags `dead_or_shadowed_axes`, and emits concrete human `signoff_cards[]` (each carrying `cliff_at_exact`, `cliff_at_decimal`, `from_value`, `to_value`, `concrete_pair`, `citations`, and a plain-English confirmation `question`).

### Zero-Dependency MCP Server (`graphula-ml mcp`)

Newline-delimited JSON-RPC 2.0 over stdio implementing MCP protocol `2025-11-25` with a strict `2 MiB` frame limit and 9 read-only tools: `ml.audit_reward`, `ml.why`, `ml.calibrate`, `ml.calibrate_multi`, `ml.uncertainty`, `ml.conformal`, `ml.audit_ensemble`, `ml.trial_gate`, and `ml.verify_policy`.
