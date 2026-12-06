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

echo "[M0] Checking version..."
"$ML_BIN" version > "$TMP_DIR/version.txt"
grep -q "graphula.ml.tree/v1" "$TMP_DIR/version.txt"

echo "[M0] Compiling decision tree and validating with graphula..."
"$ML_BIN" compile-tree "$ROOT/fixtures/risk_decision_tree.json" --out "$TMP_DIR/tree.json"
"$G_BIN" validate "$TMP_DIR/tree.json" --json > "$TMP_DIR/tree_val.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/tree_val.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d.get("valid") is not True or d.get("schema") != "graphula/v1":
    raise SystemExit(f"unexpected validate result: {d}")
PY

echo "[M0] Compiling RLVR rubric and validating with graphula..."
"$ML_BIN" compile-rubric "$ROOT/fixtures/rlvr_code_reward.json" --out "$TMP_DIR/rubric.json"
"$G_BIN" validate "$TMP_DIR/rubric.json" --json > "$TMP_DIR/rubric_val.json"
PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/rubric_val.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d.get("valid") is not True or d.get("schema") != "graphula/v1":
    raise SystemExit(f"unexpected validate result: {d}")
PY

echo "[M0] Verifying fail-closed rejection of raw IEEE-754 floats (tree & rubric)..."
cat > "$TMP_DIR/bad_float_tree.json" <<'EOF'
{
  "schema": "graphula.ml.tree/v1",
  "id": "bad-float",
  "features": [{"name": "x", "min": "0", "max": "10", "default": "5"}],
  "root": {"feature": "x", "cmp": "<=", "threshold": 5.5, "left": {"leaf": "a"}, "right": {"leaf": "b"}}
}
EOF
if "$ML_BIN" compile-tree "$TMP_DIR/bad_float_tree.json" >"$TMP_DIR/bad_tree.out" 2>"$TMP_DIR/bad_tree.err"; then
  echo "FAIL: raw IEEE-754 float in tree was unexpectedly accepted" >&2
  exit 1
fi
grep -q "IEEE-754" "$TMP_DIR/bad_tree.err"

cat > "$TMP_DIR/bad_float_rubric.json" <<'EOF'
{
  "schema": "graphula.ml.rubric/v1",
  "id": "bad-float-rubric",
  "signals": [{"name": "s", "min": "0", "max": "100", "default": "50"}],
  "tunables": [{"name": "t", "min": "0", "max": "100", "default": "50"}],
  "linear_terms": [{"signal": "s", "factor": 0.25}],
  "verdict_cuts": [{"name": "pass", "threshold_param": "t", "verdict": "pass"}]
}
EOF
if "$ML_BIN" compile-rubric "$TMP_DIR/bad_float_rubric.json" >"$TMP_DIR/bad_rubric.out" 2>"$TMP_DIR/bad_rubric.err"; then
  echo "FAIL: raw IEEE-754 float in rubric was unexpectedly accepted" >&2
  exit 1
fi
grep -q "IEEE-754" "$TMP_DIR/bad_rubric.err"

echo "[M0] PASS"
