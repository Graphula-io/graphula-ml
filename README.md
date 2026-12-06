<!-- markframe:start -->
<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="./assets/hero.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/hero-light.svg"/><img src="./assets/hero.svg" width="100%" alt="Exact auditing &amp; calibration for ML rubrics and trees."/></picture>
</p>

<p align="center">
  <a href="#architecture"><picture><source media="(prefers-color-scheme: dark)" srcset="./assets/nav-architecture.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/nav-architecture-light.svg"/><img src="./assets/nav-architecture.svg" alt="Architecture"/></picture></a>&nbsp;
  <a href="#60-second-tour"><picture><source media="(prefers-color-scheme: dark)" srcset="./assets/nav-60-second-tour.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/nav-60-second-tour-light.svg"/><img src="./assets/nav-60-second-tour.svg" alt="60-Second Tour"/></picture></a>&nbsp;
  <a href="#sdks"><picture><source media="(prefers-color-scheme: dark)" srcset="./assets/nav-sdks.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/nav-sdks-light.svg"/><img src="./assets/nav-sdks.svg" alt="SDKs"/></picture></a>&nbsp;
  <a href="#roadmap"><picture><source media="(prefers-color-scheme: dark)" srcset="./assets/nav-roadmap.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/nav-roadmap-light.svg"/><img src="./assets/nav-roadmap.svg" alt="Roadmap"/></picture></a>&nbsp;
  <a href="docs/DESIGN.md"><picture><source media="(prefers-color-scheme: dark)" srcset="./assets/nav-design-doc.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/nav-design-doc-light.svg"/><img src="./assets/nav-design-doc.svg" alt="Design Doc"/></picture></a>
</p>

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="./assets/stats.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/stats-light.svg"/><img src="./assets/stats.svg" width="100%" alt="VERIFIED ON SYNTHETIC RLVR &amp; TREE FIXTURES · sh hack/ci.sh -- RUNTIME DEPS: 0, RLVR AUDIT: 2 + 8, EXACT CALIBRATE: [60, 480/7), SAFETY PRUNE: 7 / 7"/></picture>
</p>

---
<!-- markframe:end -->

**Graphula-ML** is an Apache-2.0 ML/LLM evaluation, RLVR reward-auditing, decision-tree compilation, boundary-mining, and continuous calibration layer built strictly on top of public [Graphula](https://github.com/Graphula-io/graphula) (`graphula/v1`).

Instead of tuning post-model weights on a coarse grid or silently coercing missing judge signals to `0`, Graphula-ML compiles your scoring rubrics and axis-aligned decision trees into exact, zero-float `graphula/v1` graphs and invokes public `graphula` to prove:

- **Where every discontinuous reward cliff and label flip sits** across all declared bounded signals and tunables (`audit-reward`).
- **Whether hard safety overrides genuinely neutralize numeric signals** (proving zero-influence axis pruning mathematically).
- **The exact minimal-perturbation counterfactual boundary** for every failing or borderline evaluation record, plus integer/grid-snapped actionable hard negatives (`mine-boundary`).
- **The exact continuous rational interval maximizing F1, precision, recall, accuracy, or cost**, without grid search and with explicit `unresolved` and `outsideScope` accounting (`calibrate`).

<!-- markframe:block:prerelease-notice:start -->
<p align="center">
  <a href="docs/user/limitations.md">
    <picture><source media="(prefers-color-scheme: dark)" srcset="./assets/callout-prerelease-notice.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/callout-prerelease-notice-light.svg"/><img src="./assets/callout-prerelease-notice.svg" width="100%" alt="WARNING: Pre-release v0.1.0-alpha.0: M0 and M1 verified locally; M2 planned"/></picture>
  </a>
</p>
<!-- markframe:block:prerelease-notice:end -->

## Architecture

<!-- markframe:block:pipeline-flow:start -->
<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="./assets/diagram-pipeline-flow.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/diagram-pipeline-flow-light.svg"/><img src="./assets/diagram-pipeline-flow.svg" width="100%" alt="graphula-ml · exact ML/RLVR pipeline -- ML SPECS → GRAPHULA-ML → GRAPHULA CLI → ARTIFACTS"/></picture>
</p>
<!-- markframe:block:pipeline-flow:end -->

Graphula-ML enforces a strict process and schema boundary against public `Graphula-io/graphula`:

- **Zero external runtime dependencies:** `graphula-ml-core`, `graphula-ml-cli`, `bindings/go` (`CGO_ENABLED=0`), and `bindings/python` use standard libraries only.
- **Fail-closed exact scalars:** Raw IEEE-754 JSON floats (`0.5`, `50.5`, `1e-3`), zero denominators, and scientific notation are rejected at parse time so rounding drift cannot enter compiled `graphula/v1` graphs.
- **Explicit epistemic states:** Missing required signals (`null` in JSONL) evaluate to `unresolved` and ungraded/out-of-domain records evaluate to `outside_scope`, never coerced to `0` or `"fail"`.

See [spec/graphula-ml-v1.md](spec/graphula-ml-v1.md) for wire schemas and [docs/DESIGN.md](docs/DESIGN.md) for architecture and challenged assumptions.

## 60-Second Tour

<!-- markframe:block:tour-terminal:start -->
<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="./assets/code-tour-terminal.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/code-tour-terminal-light.svg"/><img src="./assets/code-tour-terminal.svg" width="100%" alt="SESSION 1: EXACT CLIFF AUDIT, RATIONAL BOUNDARY MINING &amp; CONTINUOUS CALIBRATION"/></picture>
</p>
<!-- markframe:block:tour-terminal:end -->

Expand any drawer below for exact commands and verbatim verified outputs on the clean-room synthetic fixtures in [`fixtures/`](fixtures/):

<details>
<summary><strong>1. Audit an RLVR reward rubric for discontinuous cliffs &amp; safety-override pruning</strong></summary>

```sh
./target/release/graphula-ml audit-reward fixtures/rlvr_code_reward.json
```

```text
Graphula-ML Reward Audit — rlvr-code-reward (cliffs: 2, label_flips: 8)
  axis=correctness_score    kind=label_flip at=100/3      jumps={} flips={"verdict":{"from":"fail","to":"review"}}
  axis=correctness_score    kind=label_flip at=75         jumps={} flips={"verdict":{"from":"review","to":"pass"}}
  axis=correctness_score    kind=cliff      at=80         jumps={"reward_score":"10"} flips={}
  axis=style_score          kind=label_flip at=7.5        jumps={} flips={"verdict":{"from":"fail","to":"review"}}
  axis=style_score          kind=label_flip at=70         jumps={} flips={"verdict":{"from":"review","to":"pass"}}
  axis=latency_ms           kind=cliff      at=2000       jumps={"reward_score":"-25"} flips={"verdict":{"from":"pass","to":"review"}}
  axis=hallucination_risk   kind=label_flip at=15         jumps={} flips={"verdict":{"from":"pass","to":"review"}}
  axis=weight_correctness   kind=label_flip at=60         jumps={} flips={"verdict":{"from":"review","to":"pass"}}
  axis=pass_threshold       kind=label_flip at=70         jumps={} flips={"verdict":{"from":"pass","to":"review"}}
  pruned_zero_influence_axes: review_threshold
```

Prove that `safety_status=policy_violation` overrides every numeric signal and tunable on `verdict`:

```sh
./target/release/graphula-ml audit-reward fixtures/rlvr_code_reward.json \
  --circumstance safety_status=policy_violation \
  --output verdict
```

```text
Graphula-ML Reward Audit — rlvr-code-reward (cliffs: 0, label_flips: 0)
  pruned_zero_influence_axes: correctness_score, hallucination_risk, latency_ms, pass_threshold, review_threshold, style_score, weight_correctness
```

</details>

<details>
<summary><strong>2. Mine exact minimal-perturbation boundary examples (RLVR rubric &amp; decision tree)</strong></summary>

```sh
./target/release/graphula-ml mine-boundary fixtures/rlvr_code_reward.json \
  --input fixtures/rlvr_scores_labeled.jsonl \
  --axis correctness_score \
  --output verdict \
  --target "verdict == pass" \
  --step 1
```

```text
  rlvr-01    [already_satisfied] correctness_score=92
  rlvr-02    [already_satisfied] correctness_score=88
  rlvr-03    [already_satisfied] correctness_score=85
  rlvr-04    [already_satisfied] correctness_score=84
  rlvr-05    [already_satisfied] correctness_score=82
  rlvr-06    [already_satisfied] correctness_score=78
  rlvr-07    [mined_boundary] correctness_score=45 -> boundary=170/3 (delta=35/3, snapped=57)
  rlvr-08    [mined_boundary] correctness_score=86 -> boundary=96 (delta=10, snapped=96)
  rlvr-09    [mined_boundary] correctness_score=82 -> boundary=280/3 (delta=34/3, snapped=94)
  rlvr-10    [unreachable_on_axis] correctness_score=98
  rlvr-11    [skipped_missing_axis] correctness_score=-
  rlvr-12    [unreachable_on_axis] correctness_score=85
```

And on a compiled axis-aligned decision tree (`fixtures/risk_decision_tree.json`):

```sh
./target/release/graphula-ml mine-boundary fixtures/risk_decision_tree.json \
  --input fixtures/tree_eval_rows.jsonl \
  --axis anomaly_score \
  --output prediction \
  --target "prediction == allow" \
  --step 1
```

```text
  tree-01    [already_satisfied] anomaly_score=30
  tree-02    [unreachable_on_axis] anomaly_score=72
  tree-03    [mined_boundary] anomaly_score=64 -> boundary=50 (delta=-14, snapped=50)
  tree-04    [skipped_missing_axis] anomaly_score=-
```

</details>

<details>
<summary><strong>3. Calibrate a tunable signal weight continuously without grid search</strong></summary>

```sh
./target/release/graphula-ml calibrate fixtures/rlvr_code_reward.json \
  --input fixtures/rlvr_scores_labeled.jsonl \
  --param weight_correctness \
  --output verdict \
  --positive pass \
  --objective f1
```

```text
Graphula-ML Exact Calibration — rlvr-code-reward (param=weight_correctness, objective=f1)
  optimal interval: [60, 480/7)  witness: 450/7
  metrics: F1=1  Precision=1  Recall=1  FPR=0  (unresolved=1, outsideScope=1)
```

</details>

<details>
<summary><strong>4. Compile a decision tree or rubric to canonical <code>graphula/v1</code></strong></summary>

```sh
./target/release/graphula-ml compile-tree fixtures/risk_decision_tree.json --out /tmp/risk_tree.json
graphula validate /tmp/risk_tree.json --json
```

```json
{
  "circumstances": 0,
  "id": "risk-decision-tree",
  "nodes": 2,
  "params": 2,
  "schema": "graphula/v1",
  "valid": true
}
```

</details>

## SDKs

### Primary SDK: Go (`bindings/go`, stdlib-only, `CGO_ENABLED=0`)

```go
client := graphulaml.NewClient("") // uses GRAPHULA_ML_BIN or "graphula-ml" on PATH

audit, err := client.AuditReward(ctx, "fixtures/rlvr_code_reward.json", graphulaml.AuditOptions{})
cal, err := client.Calibrate(
    ctx,
    "fixtures/rlvr_code_reward.json",
    "fixtures/rlvr_scores_labeled.jsonl",
    "weight_correctness", "verdict", "pass", "f1",
)
// cal.Tune.Best.Interval == "[60, 480/7)", cal.Tune.Best.F1 == "1"
```

### Secondary Helper: Python (`bindings/python`, stdlib-only + sklearn tree export)

```python
from graphula_ml import GraphulaMLClient, export_sklearn_tree

# Duck-typed over estimator.tree_ (zero scikit-learn runtime dependency):
spec = export_sklearn_tree(
    fitted_tree,
    feature_names=["anomaly_score", "trust_score"],
    feature_bounds={"anomaly_score": (0, 100, 40), "trust_score": (0, 100, 60)},
    class_names=["allow", "review", "block"],
)
```

## Roadmap

<!-- markframe:block:milestones-table:start -->
<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="./assets/table-milestones-table.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/table-milestones-table-light.svg"/><img src="./assets/table-milestones-table.svg" width="100%" alt="TABLE 1: MILESTONE STATUS MIRRORED BY HACK/ACCEPTANCE/PHASES.JSON"/></picture>
</p>
<!-- markframe:block:milestones-table:end -->

### Quick Start & Local Gate

Requires Rust, Go 1.21+, Python 3.10+, and a compiled [Graphula](https://github.com/Graphula-io/graphula) CLI (`v0.1.0+` via `GRAPHULA_BIN`, sibling `../graphula/target/release/graphula`, or `PATH`):

```sh
sh hack/ci.sh
```

See [docs/user/quickstart.md](docs/user/quickstart.md), [docs/user/limitations.md](docs/user/limitations.md), [docs/PHASES.md](docs/PHASES.md), [ROADMAP.md](ROADMAP.md), and [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
