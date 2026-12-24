<!-- markframe:start -->
<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="./assets/hero.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/hero-light.svg"/><img src="./assets/hero.svg" width="100%" alt="Graphula ML -- Exact auditing &amp; calibration for ML rubrics and trees."/></picture>
</p>

<p align="center">
  <a href="#architecture"><picture><source media="(prefers-color-scheme: dark)" srcset="./assets/nav-architecture.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/nav-architecture-light.svg"/><img src="./assets/nav-architecture.svg" alt="Architecture"/></picture></a>&nbsp;
  <a href="#60-second-tour"><picture><source media="(prefers-color-scheme: dark)" srcset="./assets/nav-60-second-tour.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/nav-60-second-tour-light.svg"/><img src="./assets/nav-60-second-tour.svg" alt="60-Second Tour"/></picture></a>&nbsp;
  <a href="#sdks"><picture><source media="(prefers-color-scheme: dark)" srcset="./assets/nav-sdks.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/nav-sdks-light.svg"/><img src="./assets/nav-sdks.svg" alt="SDKs"/></picture></a>&nbsp;
  <a href="#roadmap"><picture><source media="(prefers-color-scheme: dark)" srcset="./assets/nav-roadmap.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/nav-roadmap-light.svg"/><img src="./assets/nav-roadmap.svg" alt="Roadmap"/></picture></a>&nbsp;
  <a href="docs/DESIGN.md"><picture><source media="(prefers-color-scheme: dark)" srcset="./assets/nav-design-doc.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/nav-design-doc-light.svg"/><img src="./assets/nav-design-doc.svg" alt="Design Doc"/></picture></a>
</p>

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="./assets/stats.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/stats-light.svg"/><img src="./assets/stats.svg" width="100%" alt="VERIFIED ON SYNTHETIC RLVR, UNCERTAINTY &amp; TRIAL FIXTURES · sh hack/ci.sh -- RUNTIME DEPS: 0, EXACT CALIBRATE: [60, 480/7), 2D FLIP PROB: 331/768, TRIAL GATE: PROMOTE"/></picture>
</p>

---
<!-- markframe:end -->

**Graphula-ML** is an Apache-2.0 ML/LLM evaluation, RLVR reward-auditing, decision-tree compilation, boundary-mining, and continuous calibration layer built strictly on top of public [Graphula](https://github.com/Graphula-io/graphula) (`graphula/v1`).

> **Looking for when to use ML vs. Graphula, how messy data fits, or which command to run?** Explore the **[Graphula Platform & 3D Showcase](https://graphula-io.github.io/graphula/)** or jump to the Open Source **[Use Cases](https://graphula-io.github.io/graphula/open-source.html#use-cases)**, **[Two Kinds of Messy Data](https://graphula-io.github.io/graphula/open-source.html#messy-data)**, and **[Problem → Command Cookbook](https://graphula-io.github.io/graphula/open-source.html#cookbook)**.

Instead of tuning post-model weights on a coarse grid or silently coercing missing judge signals to `0`, Graphula-ML compiles your scoring rubrics and axis-aligned decision trees into exact, zero-float `graphula/v1` graphs and invokes public `graphula` to prove:

- **Where every discontinuous reward cliff and label flip sits** across all declared bounded signals and tunables (`audit-reward`).
- **Whether hard safety overrides genuinely neutralize numeric signals** (proving zero-influence axis pruning mathematically).
- **The exact minimal-perturbation counterfactual boundary** for every failing or borderline evaluation record, plus integer/grid-snapped actionable hard negatives (`mine-boundary`).
- **The exact continuous rational interval maximizing F1, precision, recall, accuracy, or cost**, rejecting fragile single-point spikes via `--min-margin`, `--folds` consensus, and `--held-out` validation (`calibrate`).
- **Exact verdict and flip probabilities under noisy inputs or confidence distributions** over 1D histograms and 2D noise boxes, with zero Monte Carlo sampling (`uncertainty`).
- **Pre-trial safety checks and exact paired live-trial promotion verdicts** (`PROMOTE` / `HOLD` / `REJECT`) combining 1D per-axis safety-override invariance checks (rejecting unbounded parameters), blast-radius diffs, hard capital-cap enforcement, and exact binomial sign-test combinatorics (`trial-gate`).
- **Exact multi-tree GBDT ensemble compilation, zero-dependency XGBoost JSON and LightGBM `dump_model()` import, and 2D pairwise interaction auditing** (`import-xgboost`, `import-lightgbm`, `compile-ensemble`, `audit-ensemble`), detecting joint-only verdicts invisible to 1D slices and recording provable worst-case quantization error bounds.
- **Exact arbitrary-precision Mondrian/marginal conformal prediction, canonical row-hash leakage guards, M9 multi-parameter descent, unified `why` cards, zero-JS CSP HTML/SVG `viz` reports, compiler-verified policy sign-off (`verify-policy`), and a zero-dependency JSON-RPC 2.0 `mcp` server** (`conformal`, `--fail-on-overlap`, `calibrate-multi`, `why`, `viz`, `verify-policy`, `mcp`).

<!-- markframe:block:prerelease-notice:start -->
<p align="center">
  <a href="docs/user/limitations.md">
    <picture><source media="(prefers-color-scheme: dark)" srcset="./assets/callout-prerelease-notice.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/callout-prerelease-notice-light.svg"/><img src="./assets/callout-prerelease-notice.svg" width="100%" alt="WARNING: Pre-release v0.1.0-alpha.0: M0–M3 verified locally via sh hack/ci.sh"/></picture>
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
  <picture><source media="(prefers-color-scheme: dark)" srcset="./assets/code-tour-terminal.svg"/><source media="(prefers-color-scheme: light)" srcset="./assets/code-tour-terminal-light.svg"/><img src="./assets/code-tour-terminal.svg" width="100%" alt="SESSION 1: CLIFF AUDIT, M8 CALIBRATION, 2D UNCERTAINTY &amp; PAIRED TRIAL GATE"/></picture>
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
<summary><strong>3. Calibrate continuously with M8 stability margin, 2-fold consensus &amp; held-out check</strong></summary>

```sh
./target/release/graphula-ml calibrate fixtures/rlvr_code_reward.json \
  --input fixtures/rlvr_conformal_calib.jsonl \
  --param weight_correctness \
  --output verdict \
  --positive pass \
  --objective f1 \
  --min-margin 1/50 \
  --folds 2 \
  --held-out fixtures/rlvr_conformal_test.jsonl \
  --fail-on-overlap
```

```text
Graphula-ML Exact Calibration — rlvr-code-reward (param=weight_correctness, objective=f1)
  optimal interval: [220/3, 100]  witness: 260/3
  metrics: F1=22/23  Precision=1  Recall=11/12  FPR=0  (unresolved=1, outsideScope=1)
  stability: stable_plateau  margin=2/15  held_out_f1=18/19
```

`--fail-on-overlap` verifies zero canonical feature overlap between the tuning split (`rlvr_conformal_calib.jsonl`) and the disjoint held-out test split (`rlvr_conformal_test.jsonl`).

</details>

<details>
<summary><strong>4. Propagate noisy inputs &amp; confidence histograms without Monte Carlo sampling</strong></summary>

```sh
./target/release/graphula-ml uncertainty fixtures/rlvr_code_reward.json \
  --output verdict \
  --dist fixtures/rlvr_correctness_dist.json
```

```text
Graphula-ML Exact Uncertainty — rlvr-code-reward (mode=1d_histogram, nominal=pass, robustness=FRAGILE)
  flip_probability: 19/50 (0.38)
  P(pass) = 31/50 (0.62)
  P(review) = 19/50 (0.38)
```

Exact 2D noise box over two simultaneous noisy signals (`graphula atlas2d` polygon area integration):

```sh
./target/release/graphula-ml uncertainty fixtures/rlvr_code_reward.json \
  --output verdict \
  --axis-x correctness_score --at-x 76 --radius-x 8 \
  --axis-y style_score --at-y 70 --radius-y 10
```

```text
Graphula-ML Exact Uncertainty — rlvr-code-reward (mode=2d_box, nominal=pass, robustness=FRAGILE)
  flip_probability: 331/768 (0.43099)
  P(pass) = 437/768 (0.56901)
  P(review) = 331/768 (0.43099)
```

</details>

<details>
<summary><strong>5. Gate a candidate rule with pre-trial safety proofs &amp; paired live-trial combinatorics</strong></summary>

```sh
./target/release/graphula-ml trial-gate \
  fixtures/rlvr_code_reward.json \
  fixtures/rlvr_code_reward_candidate.json \
  --output verdict \
  --safety-invariant "safety_status=policy_violation=>fail" \
  --axis correctness_score \
  --replay fixtures/rlvr_scores_labeled.jsonl \
  --max-blast-radius 1/4 \
  --trials fixtures/rlvr_paired_trials.jsonl \
  --max-capital 5000 \
  --min-discordant 5 \
  --alpha 1/20
```

```text
Graphula-ML Trial Gate — rlvr-code-reward -> rlvr-code-reward-v2  VERDICT: PROMOTE
  pre_trial: safety_passed=true  blast_radius_ok=true  new_cliffs=0
  live_trials: cand_wins=10  inc_wins=1  exact_p=3/512 (0.005859)  net_delta=319/2
  reason: live paired evidence statistically significant (10/11 discordant wins, exact p=3/512 <= alpha 1/20)
```

</details>

<details>
<summary><strong>6. Compile a decision tree or rubric to canonical <code>graphula/v1</code></strong></summary>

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

<details>
<summary><strong>7. Import an XGBoost or LightGBM GBDT ensemble &amp; audit 2D pairwise synergy (M2)</strong></summary>

```sh
./target/release/graphula-ml import-xgboost fixtures/xgb_risk_model.json \
  --overrides fixtures/gbdt_policy_overrides.json \
  --out /tmp/xgb_ensemble.json
./target/release/graphula-ml import-lightgbm fixtures/lgbm_risk_model.json \
  --overrides fixtures/gbdt_policy_overrides.json \
  --out /tmp/lgbm_ensemble.json
./target/release/graphula-ml audit-ensemble fixtures/risk_ensemble.json \
  --axis-x anomaly_score \
  --axis-y burst_count
```

```text
Graphula-ML Pairwise Ensemble Audit — risk-and-ensemble (anomaly_score x burst_count, cells=25, flip_edges=4, override_pruned=false)
  joint_only_verdicts: block
```

</details>

<details>
<summary><strong>8. Exact Mondrian conformal sets, unified <code>why</code> card, zero-JS <code>viz</code>, &amp; MCP server (M3)</strong></summary>

```sh
./target/release/graphula-ml conformal fixtures/rlvr_code_reward.json \
  --calib fixtures/rlvr_conformal_calib.jsonl \
  --test fixtures/rlvr_conformal_test.jsonl \
  --score-node reward_score \
  --negative fail \
  --positive pass \
  --alpha 1/10 \
  --mode class \
  --fail-on-overlap
```

```text
Graphula-ML Exact Conformal — rlvr-code-reward (mode=class, alpha=1/10, promised>=0.9)
  class=fail           n=12    cutoff=247/5
  class=pass           n=12    cutoff=67
  leakage_check: clean (overlap=0)
```

```sh
./target/release/graphula-ml why fixtures/rlvr_code_reward.json \
  --output verdict \
  --target "verdict == fail" \
  --radius 10
```

```text
Graphula-ML Why — rlvr-code-reward (verdict=pass, status=determined)
  focus_axis: correctness_score
  pruned_zero_influence_axes: review_threshold
```

Generate a standalone zero-JS, zero-CDN HTML/SVG visual report or start the read-only MCP stdio server:

```sh
./target/release/graphula-ml viz fixtures/risk_ensemble.json \
  --output verdict --axis-x anomaly_score --axis-y burst_count --out /tmp/viz.html
./target/release/graphula-ml mcp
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

Requires Rust, Go 1.21+, Python 3.10+, and a compiled [Graphula](https://github.com/Graphula-io/graphula) CLI (`v0.1.0+` for core commands; Graphula M8 / `v0.2.0+` for `--min-margin`/`--folds`/`--held-out` exercised by `sh hack/ci.sh`, via `GRAPHULA_BIN`, sibling `../graphula/target/release/graphula`, or `PATH`):

```sh
sh hack/ci.sh
```

See [docs/user/quickstart.md](docs/user/quickstart.md), [docs/user/limitations.md](docs/user/limitations.md), [docs/PHASES.md](docs/PHASES.md), [ROADMAP.md](ROADMAP.md), and [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
