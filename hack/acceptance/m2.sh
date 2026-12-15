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

echo "[M2] Importing netstar-labs/grove v2 model with hard policy overrides..."
"$ML_BIN" import-grove "$ROOT/fixtures/grove_risk_model.json" \
  --overrides "$ROOT/fixtures/grove_policy_overrides.json" \
  --out "$TMP_DIR/grove_imported.json"

PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/grove_imported.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d.get("schema") != "graphula.ml.ensemble/v1":
    raise SystemExit(f"unexpected schema: {d.get('schema')}")
if len(d.get("trees", [])) != 12:
    raise SystemExit(f"expected 12 trees, got {len(d.get('trees', []))}")
prov = d.get("provenance", {})
if prov.get("max_score_error_bound") != "13/2000000":
    raise SystemExit(f"unexpected error bound: {prov}")
mons = [f.get("monotone") for f in d.get("features", [])]
if mons != [1, -1, 1]:
    raise SystemExit(f"monotone metadata not preserved: {mons}")
PY

echo "[M2] Compiling imported grove ensemble to graphula/v1 and validating..."
"$ML_BIN" compile-ensemble "$TMP_DIR/grove_imported.json" --out "$TMP_DIR/grove_graph.json"
"$G_BIN" validate "$TMP_DIR/grove_graph.json" --json > "$TMP_DIR/grove_val.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/grove_val.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d.get("valid") is not True or d.get("schema") != "graphula/v1":
    raise SystemExit(f"invalid compiled grove graph: {d}")
PY

echo "[M2] Proving policy_override=blocklist neutralizes all 4 ensemble axes..."
"$ML_BIN" audit-reward "$TMP_DIR/grove_imported.json" \
  --circumstance policy_override=blocklist \
  --output verdict \
  --graphula-bin "$G_BIN" \
  --json > "$TMP_DIR/grove_override_audit.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/grove_override_audit.json" <<'PY'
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
if d.get("cheapest_2d_flip") is None:
    raise SystemExit(f"expected non-null cheapest_2d_flip: {d}")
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
if "$ML_BIN" compile-ensemble "$TMP_DIR/bad_float_ensemble.json" >/dev/null 2>&1; then
  echo "FAIL: compile-ensemble unexpectedly accepted raw IEEE-754 float" >&2
  exit 1
fi

echo "[M2] Verifying fail-closed rejection of monotone-violating grove model..."
cat > "$TMP_DIR/bad_monotone_grove.json" <<'EOF'
{
  "version": 2,
  "objective": "binary",
  "num_class": 1,
  "num_feature": 1,
  "feature_names": ["x"],
  "monotone": [1],
  "base": [0.0],
  "trees": [
    {
      "nodes": [
        {"f": 0, "t": 5.0, "l": 1, "r": 2},
        {"leaf": true, "v": 2.0},
        {"leaf": true, "v": -2.0}
      ]
    }
  ]
}
EOF
if "$ML_BIN" import-grove "$TMP_DIR/bad_monotone_grove.json" >/dev/null 2>&1; then
  echo "FAIL: import-grove unexpectedly accepted monotone violation" >&2
  exit 1
fi

echo "[M2] PASS"
