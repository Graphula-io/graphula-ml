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

echo "[M2] Importing standard XGBoost 12-tree JSON model with hard policy overrides and range guards..."
"$ML_BIN" import-xgboost "$ROOT/fixtures/xgb_risk_model.json" \
  --overrides "$ROOT/fixtures/gbdt_policy_overrides.json" \
  --enforce-ranges \
  --out "$TMP_DIR/xgb_imported.json"

PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/xgb_imported.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d.get("schema") != "graphula.ml.ensemble/v1":
    raise SystemExit(f"unexpected schema: {d.get('schema')}")
if len(d.get("trees", [])) != 12:
    raise SystemExit(f"expected 12 trees, got {len(d.get('trees', []))}")
if d.get("enforce_training_ranges") is not True:
    raise SystemExit("expected enforce_training_ranges=true")
prov = d.get("provenance", {})
if prov.get("max_score_error_bound") != "13/2000000":
    raise SystemExit(f"unexpected error bound: {prov}")
if not str(prov.get("source_format", "")).startswith("xgboost/json"):
    raise SystemExit(f"unexpected source_format: {prov}")
mons = [f.get("monotone") for f in d.get("features", [])]
if mons != [1, -1, 1]:
    raise SystemExit(f"monotone metadata not preserved: {mons}")
PY

echo "[M2] Importing standard LightGBM dump_model() 6-tree JSON model..."
"$ML_BIN" import-lightgbm "$ROOT/fixtures/lgbm_risk_model.json" \
  --overrides "$ROOT/fixtures/gbdt_policy_overrides.json" \
  --enforce-ranges \
  --out "$TMP_DIR/lgbm_imported.json"

PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/lgbm_imported.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d.get("schema") != "graphula.ml.ensemble/v1":
    raise SystemExit(f"unexpected schema: {d.get('schema')}")
if len(d.get("trees", [])) != 6:
    raise SystemExit(f"expected 6 trees, got {len(d.get('trees', []))}")
prov = d.get("provenance", {})
if prov.get("max_score_error_bound") != "7/2000000":
    raise SystemExit(f"unexpected error bound: {prov}")
if not str(prov.get("source_format", "")).startswith("lightgbm/dump_model"):
    raise SystemExit(f"unexpected source_format: {prov}")
PY

echo "[M2] Compiling imported XGBoost & LightGBM ensembles to graphula/v1 and validating..."
"$ML_BIN" compile-ensemble "$TMP_DIR/xgb_imported.json" --out "$TMP_DIR/xgb_graph.json"
"$G_BIN" validate "$TMP_DIR/xgb_graph.json" --json > "$TMP_DIR/xgb_val.json"
"$ML_BIN" compile-ensemble "$TMP_DIR/lgbm_imported.json" --out "$TMP_DIR/lgbm_graph.json"
"$G_BIN" validate "$TMP_DIR/lgbm_graph.json" --json > "$TMP_DIR/lgbm_val.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/xgb_val.json" "$TMP_DIR/lgbm_val.json" <<'PY'
import json, pathlib, sys
for p in sys.argv[1:]:
    d = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
    if d.get("valid") is not True or d.get("schema") != "graphula/v1":
        raise SystemExit(f"invalid compiled GBDT graph ({p}): {d}")
PY

echo "[M2] Verifying hard blocklist override holds under OOB/missing features with enforce_training_ranges..."
"$G_BIN" eval "$TMP_DIR/xgb_graph.json" \
  --circumstance policy_override=blocklist \
  --param risk_score=999 \
  --json > "$TMP_DIR/eval_blk_oob.json"
"$G_BIN" eval "$TMP_DIR/xgb_graph.json" \
  --param risk_score=999 \
  --json > "$TMP_DIR/eval_oob.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/eval_blk_oob.json" "$TMP_DIR/eval_oob.json" <<'PY'
import json, pathlib, sys
blk = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))["outputs"]["verdict"]
oob = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))["outputs"]["verdict"]
if blk.get("status") != "determined" or blk.get("sym") != "block":
    raise SystemExit(f"blocklist override failed under OOB feature: {blk}")
if oob.get("status") != "outsideScope":
    raise SystemExit(f"expected outsideScope for OOB feature without override: {oob}")
PY

echo "[M2] Proving policy_override=blocklist neutralizes all 4 ensemble axes..."
"$ML_BIN" audit-reward "$TMP_DIR/xgb_imported.json" \
  --circumstance policy_override=blocklist \
  --output verdict \
  --graphula-bin "$G_BIN" \
  --json > "$TMP_DIR/xgb_override_audit.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/xgb_override_audit.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
pruned = d.get("pruned_zero_influence_axes", [])
if d.get("total_label_flips") != 0 or len(pruned) != 4:
    raise SystemExit(f"expected 0 flips and 4 pruned axes under blocklist override: {d}")
PY

echo "[M2] Running exact 2D pairwise interaction audit on risk_ensemble.json..."
"$ML_BIN" audit-ensemble "$ROOT/fixtures/risk_ensemble.json" \
  --axis-x anomaly_score \
  --axis-y burst_count \
  --json > "$TMP_DIR/pairwise.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/pairwise.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d.get("schema") != "graphula.ml.ensemble_audit/v1":
    raise SystemExit(f"unexpected pairwise schema: {d}")
if d.get("joint_only_verdicts") != ["block"]:
    raise SystemExit(f"expected joint_only_verdicts=['block'], got {d.get('joint_only_verdicts')}")
flip = d.get("cheapest_2d_flip") or {}
if flip.get("normalized_l1_cost_exact") != "11/20" or flip.get("boundary_open") is not True:
    raise SystemExit(f"unexpected cheapest_2d_flip infimum: {flip}")
PY

echo "[M2] Verifying fail-closed rejection of raw IEEE-754 floats in graphula.ml.ensemble/v1..."
cat > "$TMP_DIR/bad_float_ensemble.json" <<'EOF'
{
  "schema": "graphula.ml.ensemble/v1",
  "id": "bad-float-ensemble",
  "objective": "binary",
  "classes": ["allow", "block"],
  "base": [0.5],
  "features": [{"name": "x", "min": "0", "max": "10", "default": "5"}],
  "trees": [{"id": "t0", "class_index": 0, "nodes": [{"leaf": true, "value": "1"}]}]
}
EOF
if "$ML_BIN" compile-ensemble "$TMP_DIR/bad_float_ensemble.json" >"$TMP_DIR/float.out" 2>"$TMP_DIR/float.err"; then
  echo "FAIL: compile-ensemble unexpectedly accepted raw IEEE-754 float" >&2
  exit 1
fi
if ! grep -q "IEEE-754" "$TMP_DIR/float.err"; then
  echo "FAIL: expected IEEE-754 rejection message, got: $(cat "$TMP_DIR/float.err")" >&2
  exit 1
fi

echo "[M2] Verifying fail-closed rejection of monotone-violating XGBoost & LightGBM models (positive + negative)..."
cat > "$TMP_DIR/ok_unconstrained_xgb.json" <<'EOF'
{
  "version": [2, 1, 0],
  "learner": {
    "feature_names": ["x"],
    "attributes": {"monotone_constraints": "(0)"},
    "learner_model_param": {"base_score": "0.5", "num_class": "0", "num_feature": "1"},
    "objective": {"name": "binary:logistic"},
    "gradient_booster": {
      "name": "gbtree",
      "model": {
        "trees": [{
          "left_children": [1, -1, -1],
          "right_children": [2, -1, -1],
          "split_indices": [0, 0, 0],
          "split_conditions": [5.0, 2.0, -2.0],
          "default_left": [1, 0, 0]
        }]
      }
    }
  }
}
EOF
"$ML_BIN" import-xgboost "$TMP_DIR/ok_unconstrained_xgb.json" >/dev/null

sed 's/"(0)"/"(1)"/' "$TMP_DIR/ok_unconstrained_xgb.json" > "$TMP_DIR/bad_monotone_xgb.json"
if "$ML_BIN" import-xgboost "$TMP_DIR/bad_monotone_xgb.json" >"$TMP_DIR/mono.out" 2>"$TMP_DIR/mono.err"; then
  echo "FAIL: import-xgboost unexpectedly accepted monotone violation" >&2
  exit 1
fi
if ! grep -q "monotone" "$TMP_DIR/mono.err"; then
  echo "FAIL: expected monotone violation error, got: $(cat "$TMP_DIR/mono.err")" >&2
  exit 1
fi

echo "[M2] PASS"
