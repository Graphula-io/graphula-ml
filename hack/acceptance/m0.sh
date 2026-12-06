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
"$ML_BIN" version | grep -q "graphula.ml.tree/v1"

echo "[M0] Compiling decision tree and validating with graphula..."
"$ML_BIN" compile-tree "$ROOT/fixtures/risk_decision_tree.json" --out "$TMP_DIR/tree.json"
"$G_BIN" validate "$TMP_DIR/tree.json" --json | python3 -c '
import json, sys
d = json.load(sys.stdin)
if d.get("valid") is not True or d.get("schema") != "graphula/v1":
    raise SystemExit(f"unexpected validate result: {d}")
'

echo "[M0] Compiling RLVR rubric and validating with graphula..."
"$ML_BIN" compile-rubric "$ROOT/fixtures/rlvr_code_reward.json" --out "$TMP_DIR/rubric.json"
"$G_BIN" validate "$TMP_DIR/rubric.json" --json | python3 -c '
import json, sys
d = json.load(sys.stdin)
if d.get("valid") is not True or d.get("schema") != "graphula/v1":
    raise SystemExit(f"unexpected validate result: {d}")
'

echo "[M0] Verifying fail-closed rejection of raw IEEE-754 floats..."
cat > "$TMP_DIR/bad_float_tree.json" <<'EOF'
{
  "schema": "graphula.ml.tree/v1",
  "id": "bad-float",
  "features": [{"name": "x", "min": "0", "max": "10", "default": "5"}],
  "root": {"feature": "x", "cmp": "<=", "threshold": 5.5, "left": {"leaf": "a"}, "right": {"leaf": "b"}}
}
EOF

if "$ML_BIN" compile-tree "$TMP_DIR/bad_float_tree.json" >"$TMP_DIR/bad.out" 2>"$TMP_DIR/bad.err"; then
  echo "FAIL: raw IEEE-754 float was unexpectedly accepted" >&2
  exit 1
fi
grep -q "IEEE-754" "$TMP_DIR/bad.err"

echo "[M0] PASS"
