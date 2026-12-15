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

echo "[M3] Running exact Mondrian per-class split conformal prediction with overlap guard..."
"$ML_BIN" conformal "$ROOT/fixtures/rlvr_code_reward.json" \
  --calib "$ROOT/fixtures/rlvr_conformal_calib.jsonl" \
  --test "$ROOT/fixtures/rlvr_conformal_test.jsonl" \
  --score-node reward_score \
  --label-node verdict \
  --negative fail \
  --positive pass \
  --alpha 1/10 \
  --mode class \
  --fail-on-overlap \
  --graphula-bin "$G_BIN" \
  --json > "$TMP_DIR/conformal.json"

PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/conformal.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d.get("schema") != "graphula.ml.conformal/v1":
    raise SystemExit(f"unexpected conformal schema: {d}")
if d.get("leakage_check", {}).get("status") != "clean":
    raise SystemExit(f"expected clean leakage_check: {d.get('leakage_check')}")
if d.get("calibration_unresolved") != 1 or d.get("calibration_outside_scope") != 1:
    raise SystemExit(f"expected explicit epistemic counts (1, 1): {d}")
cov = d.get("test_evaluation", {}).get("overall_coverage", {})
if cov.get("covered") != 20 or cov.get("total") != 20 or cov.get("exact") != "1":
    raise SystemExit(f"unexpected conformal test coverage: {cov}")
PY

echo "[M3] Verifying fail-closed leakage guard rejects overlapping calib/test..."
if "$ML_BIN" conformal "$ROOT/fixtures/rlvr_code_reward.json" \
  --calib "$ROOT/fixtures/rlvr_conformal_calib.jsonl" \
  --test "$ROOT/fixtures/rlvr_conformal_calib.jsonl" \
  --score-node reward_score \
  --negative fail \
  --positive pass \
  --fail-on-overlap \
  --graphula-bin "$G_BIN" \
  --json >"$TMP_DIR/leak.out" 2>"$TMP_DIR/leak.err"; then
  echo "FAIL: conformal --fail-on-overlap unexpectedly succeeded on overlapping sets" >&2
  exit 1
fi
if ! grep -q "data leakage detected" "$TMP_DIR/leak.err"; then
  echo "FAIL: expected 'data leakage detected' error, got: $(cat "$TMP_DIR/leak.err")" >&2
  exit 1
fi

echo "[M3] Running M9 multi-parameter calibration (calibrate-multi)..."
"$ML_BIN" calibrate-multi "$ROOT/fixtures/rlvr_code_reward.json" \
  --input "$ROOT/fixtures/rlvr_conformal_calib.jsonl" \
  --params weight_correctness,pass_threshold \
  --output verdict \
  --positive pass \
  --objective f1 \
  --restarts 2 \
  --max-iters 20 \
  --held-out "$ROOT/fixtures/rlvr_conformal_test.jsonl" \
  --fail-on-overlap \
  --graphula-bin "$G_BIN" \
  --json > "$TMP_DIR/cal_multi.json"

PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/cal_multi.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d.get("schema") != "graphula.ml.calibrate_multi/v1":
    raise SystemExit(f"unexpected calibrate-multi schema: {d}")
if "not a global optimum" not in d.get("scope_label", ""):
    raise SystemExit(f"missing scope_label disclaimer: {d.get('scope_label')}")
if d.get("leakage_check", {}).get("status") != "clean":
    raise SystemExit(f"expected clean leakage_check: {d.get('leakage_check')}")
PY

echo "[M3] Running unified why card and zero-JS/CSP HTML/SVG viz report..."
"$ML_BIN" why "$ROOT/fixtures/rlvr_code_reward.json" \
  --output verdict \
  --target "verdict == fail" \
  --radius 10 \
  --graphula-bin "$G_BIN" \
  --json > "$TMP_DIR/why.json"

PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/why.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
if d.get("schema") != "graphula.ml.why/v1" or d.get("epistemic_status") != "determined":
    raise SystemExit(f"unexpected why payload: {d}")
PY

"$ML_BIN" viz "$ROOT/fixtures/risk_ensemble.json" \
  --output verdict \
  --axis-x anomaly_score \
  --axis-y burst_count \
  --graphula-bin "$G_BIN" \
  --out "$TMP_DIR/viz.html"

PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/viz.html" <<'PY'
import pathlib, sys
html = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
if "default-src 'none'" not in html:
    raise SystemExit("viz HTML missing strict CSP meta tag")
if "<script" in html.lower():
    raise SystemExit("viz HTML must not contain <script> tags")
if "<svg " not in html or "Joint-Only Verdicts" not in html:
    raise SystemExit("viz HTML missing expected SVG or 2D joint-only section")
PY

echo "[M3] Verifying zero-dependency MCP stdio JSON-RPC 2.0 round-trip..."
printf '%s\n%s\n%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}' \
  "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"ml.audit_ensemble\",\"arguments\":{\"spec_path\":\"$ROOT/fixtures/risk_ensemble.json\",\"axis_x\":\"anomaly_score\",\"axis_y\":\"burst_count\"}}}" \
  | "$ML_BIN" mcp --graphula-bin "$G_BIN" > "$TMP_DIR/mcp_out.jsonl"

PYTHONDONTWRITEBYTECODE=1 python3 - "$TMP_DIR/mcp_out.jsonl" <<'PY'
import json, pathlib, sys
lines = [json.loads(ln) for ln in pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if ln.strip()]
if len(lines) != 3:
    raise SystemExit(f"expected 3 JSON-RPC responses, got {len(lines)}")
if lines[0]["result"]["protocolVersion"] != "2025-11-25":
    raise SystemExit(f"unexpected MCP protocolVersion: {lines[0]}")
if len(lines[1]["result"]["tools"]) != 8:
    raise SystemExit(f"expected 8 MCP tools, got {len(lines[1]['result']['tools'])}")
if lines[2]["result"]["structuredContent"]["joint_only_verdicts"] != ["block"]:
    raise SystemExit(f"unexpected MCP tool result: {lines[2]}")
PY

echo "[M3] PASS"
