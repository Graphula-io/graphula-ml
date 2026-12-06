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

echo "[M1] Running continuous calibration over weight_correctness..."
"$ML_BIN" calibrate "$ROOT/fixtures/rlvr_code_reward.json" \
  --input "$ROOT/fixtures/rlvr_scores_labeled.jsonl" \
  --param weight_correctness \
  --output verdict \
  --positive pass \
  --objective f1 \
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
PY

echo "[M1] PASS"
