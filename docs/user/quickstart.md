# Quickstart

## 1. Prerequisites

Install Rust (`cargo`), Go 1.21+ (for the Go SDK), Python 3.10+ (for the Python helper), and a compiled public [Graphula](https://github.com/Graphula-io/graphula) CLI binary (`v0.1.0+`):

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

## 5. Calibrate a Weight Continuously (Zero Grid Sampling)

```sh
./target/release/graphula-ml calibrate fixtures/rlvr_code_reward.json \
  --input fixtures/rlvr_scores_labeled.jsonl \
  --param weight_correctness \
  --output verdict \
  --positive pass \
  --objective f1
```

## 6. Run the Full Local Gate

```sh
sh hack/ci.sh
```
