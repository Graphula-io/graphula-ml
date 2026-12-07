#!/bin/sh
set -eu

ROOT="$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)"
ML_BIN="${GRAPHULA_ML_BIN:-$ROOT/target/release/graphula-ml}"
G_BIN="${GRAPHULA_BIN:-}"

if [ -z "$G_BIN" ]; then
  if [ -x "$ROOT/../graphula/target/release/graphula" ]; then
    G_BIN="$ROOT/../graphula/target/release/graphula"
  elif [ -x "$ROOT/../graphula/target/debug/graphula" ]; then
    G_BIN="$ROOT/../graphula/target/debug/graphula"
  else
    G_BIN="graphula"
  fi
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[M1] Auditing RLVR rubric (clean default)..."
"$ML_BIN" audit-reward "$ROOT/fixtures/rlvr_code_reward.json" --graphula-bin "$G_BIN" --json > "$TMP_DIR/audit_clean.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/audit_clean.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d.get("schema") != "graphula.ml.audit/v1":
    raise SystemExit(f"unexpected schema: {d}")
if d.get("total_discontinuous_cliffs") != 2 or d.get("total_label_flips") != 8:
    raise SystemExit(f"unexpected counts: {d}")
PY

echo "[M1] Auditing RLVR rubric under policy_violation safety override..."
"$ML_BIN" audit-reward "$ROOT/fixtures/rlvr_code_reward.json" \
  --circumstance safety_status=policy_violation \
  --output verdict \
  --graphula-bin "$G_BIN" \
  --json > "$TMP_DIR/audit_safety.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/audit_safety.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
pruned = d.get("pruned_zero_influence_axes", [])
if d.get("total_discontinuous_cliffs") != 0 or len(pruned) != 7:
    raise SystemExit(f"expected 0 cliffs and 7 pruned axes: {d}")
PY

echo "[M1] Mining exact boundary counterfactuals on RLVR rows..."
"$ML_BIN" mine-boundary "$ROOT/fixtures/rlvr_code_reward.json" \
  --input "$ROOT/fixtures/rlvr_scores_labeled.jsonl" \
  --axis correctness_score \
  --output verdict \
  --target "verdict == pass" \
  --step 1 \
  --graphula-bin "$G_BIN" \
  --json > "$TMP_DIR/mined_rlvr.jsonl"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/mined_rlvr.jsonl" <<'PY'
import json, pathlib, sys
lines = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
rows = [json.loads(line) for line in lines if line.strip()]
if len(rows) != 12:
    raise SystemExit(f"expected 12 rows, got {len(rows)}")
by_id = {r["id"]: r for r in rows}
r07 = by_id["rlvr-07"]
r10 = by_id["rlvr-10"]
r11 = by_id["rlvr-11"]
if r07["status"] != "mined_boundary" or r07["best"]["target_at"] != "170/3":
    raise SystemExit(f"unexpected rlvr-07: {r07}")
if r10["status"] != "unreachable_on_axis":
    raise SystemExit(f"unexpected rlvr-10: {r10}")
if r11["status"] != "skipped_missing_axis":
    raise SystemExit(f"unexpected rlvr-11: {r11}")
PY

echo "[M1] Mining exact boundary counterfactuals on compiled decision tree..."
"$ML_BIN" mine-boundary "$ROOT/fixtures/risk_decision_tree.json" \
  --input "$ROOT/fixtures/tree_eval_rows.jsonl" \
  --axis anomaly_score \
  --output prediction \
  --target "prediction == allow" \
  --step 1 \
  --graphula-bin "$G_BIN" \
  --json > "$TMP_DIR/mined_tree.jsonl"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/mined_tree.jsonl" <<'PY'
import json, pathlib, sys
lines = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
rows = [json.loads(line) for line in lines if line.strip()]
if len(rows) != 4:
    raise SystemExit(f"expected 4 tree rows, got {len(rows)}")
by_id = {r["id"]: r for r in rows}
if by_id["tree-01"]["status"] != "already_satisfied":
    raise SystemExit(f"unexpected tree-01: {by_id['tree-01']}")
if by_id["tree-02"]["status"] != "unreachable_on_axis":
    raise SystemExit(f"unexpected tree-02: {by_id['tree-02']}")
t03 = by_id["tree-03"]
if t03["status"] != "mined_boundary" or t03["best"]["target_at"] != "50":
    raise SystemExit(f"unexpected tree-03: {t03}")
if by_id["tree-04"]["status"] != "skipped_missing_axis":
    raise SystemExit(f"unexpected tree-04: {by_id['tree-04']}")
PY

echo "[M1] Running continuous calibration over weight_correctness (with M8 stability margin, folds, held-out)..."
"$ML_BIN" calibrate "$ROOT/fixtures/rlvr_code_reward.json" \
  --input "$ROOT/fixtures/rlvr_scores_labeled.jsonl" \
  --param weight_correctness \
  --output verdict \
  --positive pass \
  --objective f1 \
  --min-margin 1/50 \
  --folds 2 \
  --held-out "$ROOT/fixtures/rlvr_scores_labeled.jsonl" \
  --graphula-bin "$G_BIN" \
  --json > "$TMP_DIR/calibrate.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/calibrate.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
best = d["tune"]["best"]
if best["interval"] != "[60, 480/7)" or best["f1"] != "1":
    raise SystemExit(f"unexpected calibration interval: {best}")
if best["unresolved"] != 1 or best["outside_scope"] != 1:
    raise SystemExit(f"unexpected epistemic counts: {best}")
stab = d["stability"]
if stab["margin_exact"] != "3/70" or stab["verdict"] != "moderate_plateau" or stab["consensus_non_empty"] is not True:
    raise SystemExit(f"unexpected stability block: {stab}")
PY

echo "[M1] Running exact uncertainty propagation (1D histogram and 2D noise box)..."
"$ML_BIN" uncertainty "$ROOT/fixtures/rlvr_code_reward.json" \
  --output verdict \
  --dist "$ROOT/fixtures/rlvr_correctness_dist.json" \
  --graphula-bin "$G_BIN" \
  --json > "$TMP_DIR/u_hist.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/u_hist.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d["schema"] != "graphula.ml.uncertainty/v1" or d["flip_probability_exact"] != "19/50":
    raise SystemExit(f"unexpected histogram uncertainty: {d}")
PY

"$ML_BIN" uncertainty "$ROOT/fixtures/rlvr_code_reward.json" \
  --output verdict \
  --axis-x correctness_score --at-x 76 --radius-x 8 \
  --axis-y style_score --at-y 70 --radius-y 10 \
  --graphula-bin "$G_BIN" \
  --json > "$TMP_DIR/u_2d.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/u_2d.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d["flip_probability_exact"] != "331/768" or d["mode"] != "2d_box":
    raise SystemExit(f"unexpected 2D uncertainty: {d}")
PY

echo "[M1] Running pre-trial safety and paired live-trial gate (PROMOTE, HOLD, REJECT)..."
"$ML_BIN" trial-gate "$ROOT/fixtures/rlvr_code_reward.json" "$ROOT/fixtures/rlvr_code_reward_candidate.json" \
  --output verdict \
  --safety-invariant "safety_status=policy_violation=>fail" \
  --axis correctness_score \
  --replay "$ROOT/fixtures/rlvr_scores_labeled.jsonl" \
  --max-blast-radius 1/4 \
  --trials "$ROOT/fixtures/rlvr_paired_trials.jsonl" \
  --max-capital 5000 \
  --min-discordant 5 \
  --alpha 1/20 \
  --graphula-bin "$G_BIN" \
  --json > "$TMP_DIR/tg_promote.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/tg_promote.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d["verdict"] != "PROMOTE" or d["live_trials"]["exact_p_value_candidate_better"] != "3/512":
    raise SystemExit(f"unexpected PROMOTE trial-gate: {d}")
PY

"$ML_BIN" trial-gate "$ROOT/fixtures/rlvr_code_reward.json" "$ROOT/fixtures/rlvr_code_reward_candidate.json" \
  --output verdict \
  --safety-invariant "safety_status=policy_violation=>fail" \
  --trials "$ROOT/fixtures/rlvr_paired_trials_early.jsonl" \
  --max-capital 5000 \
  --min-discordant 5 \
  --alpha 1/20 \
  --graphula-bin "$G_BIN" \
  --json > "$TMP_DIR/tg_hold.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/tg_hold.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d["verdict"] != "HOLD":
    raise SystemExit(f"unexpected HOLD trial-gate: {d}")
PY

"$ML_BIN" trial-gate "$ROOT/fixtures/rlvr_code_reward.json" "$ROOT/fixtures/rlvr_code_reward_candidate.json" \
  --output verdict \
  --safety-invariant "safety_status=policy_violation=>fail" \
  --trials "$ROOT/fixtures/rlvr_paired_trials.jsonl" \
  --max-capital 3000 \
  --graphula-bin "$G_BIN" \
  --json > "$TMP_DIR/tg_reject.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/tg_reject.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d["verdict"] != "REJECT" or len(d["live_trials"]["capital_cap_breaches"]) != 7:
    raise SystemExit(f"unexpected REJECT trial-gate: {d}")
PY

echo "[M1] PASS"
