# Quickstart

## 1. Prerequisites

Install Rust (`cargo`), Go 1.21+ (for the Go SDK), Python 3.10+ (for the Python helper), and a compiled public [Graphula](https://github.com/Graphula-io/graphula) CLI binary (`v0.1.0+` for base commands; Graphula M8 / `v0.2.0+` for `--min-margin`, `--folds`, and `--held-out`):

```sh
export GRAPHULA_BIN=/path/to/graphula
```

(If you have a sibling checkout at `../graphula/target/release/graphula`, `graphula-ml` finds it automatically.)

## 2. Build `graphula-ml`

```sh
cargo build --release -p graphula-ml-cli
./target/release/graphula-ml version
```

## 3. Audit an RLVR / LLM-Judge Reward Rubric

```sh
./target/release/graphula-ml audit-reward fixtures/rlvr_code_reward.json
```

Verify that a hard safety override (`safety_status=policy_violation`) mathematically prunes all 7 numeric parameters to zero influence on `verdict`:

```sh
./target/release/graphula-ml audit-reward fixtures/rlvr_code_reward.json \
  --circumstance safety_status=policy_violation \
  --output verdict
```

## 4. Mine Exact Boundary Counterfactuals

On the RLVR rubric (`correctness_score` axis):

```sh
./target/release/graphula-ml mine-boundary fixtures/rlvr_code_reward.json \
  --input fixtures/rlvr_scores_labeled.jsonl \
  --axis correctness_score \
  --output verdict \
  --target "verdict == pass" \
  --step 1
```

On the compiled decision tree (`anomaly_score` axis):

```sh
./target/release/graphula-ml mine-boundary fixtures/risk_decision_tree.json \
  --input fixtures/tree_eval_rows.jsonl \
  --axis anomaly_score \
  --output prediction \
  --target "prediction == allow" \
  --step 1
```

## 5. Calibrate Continuously with Stability Margin & Cross-Fold Consensus

```sh
./target/release/graphula-ml calibrate fixtures/rlvr_code_reward.json \
  --input fixtures/rlvr_scores_labeled.jsonl \
  --param weight_correctness \
  --output verdict \
  --positive pass \
  --objective f1 \
  --min-margin 1/50 \
  --folds 2 \
  --held-out fixtures/rlvr_scores_labeled.jsonl
```

This command passes the tuning file to `--held-out` as well, so the `held_out_f1` it prints repeats the in-sample fit. Pass a separate labelled file to measure held-out `F1`.

## 6. Propagate Input Uncertainty (1D Histogram & 2D Noise Box)

```sh
./target/release/graphula-ml uncertainty fixtures/rlvr_code_reward.json \
  --output verdict \
  --dist fixtures/rlvr_correctness_dist.json

./target/release/graphula-ml uncertainty fixtures/rlvr_code_reward.json \
  --output verdict \
  --axis-x correctness_score --at-x 76 --radius-x 8 \
  --axis-y style_score --at-y 70 --radius-y 10
```

## 7. Run the Pre-Trial Safety & Paired Live-Trial Promotion Gate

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

## 8. Run the Full Local Gate

```sh
sh hack/ci.sh
```
