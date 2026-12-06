# Graphula-ML v1 Specification

Status: `v0.1.0-alpha.0` (verified locally across `M0`–`M1`).

Graphula-ML defines two input schemas that compile deterministically into public [Graphula](https://github.com/Graphula-io/graphula) `graphula/v1` graphs, plus three canonical JSON output schemas produced by its auditing, boundary-mining, and calibration commands.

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
  "tune": {
    "axis": "weight_correctness",
    "objective": "f1",
    "best": {
      "interval": "[60, 480/7)",
      "witness": "450/7",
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

When `graphula tune` finds no feasible interval (for example, all rows are `unresolved` or `outside_scope`, exiting with code `2`), `calibrate` succeeds and preserves `"best": null` inside `tune`. Undefined rate metrics (zero denominator) appear as `null` in JSON.
