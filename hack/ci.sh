#!/bin/sh
set -eu

ROOT="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== Graphula-ML Local Gate ==="

# 1. Enforce zero GitHub Actions workflows policy
if [ -d "$ROOT/.github/workflows" ] && [ -n "$(ls -A "$ROOT/.github/workflows" 2>/dev/null || true)" ]; then
  echo "FAIL: .github/workflows must not exist (local gate policy)" >&2
  exit 1
fi

# Resolve tool binaries
CARGO_BIN="${CARGO_BIN:-$(command -v cargo || true)}"
if [ -z "$CARGO_BIN" ] && [ -x "$HOME/.cargo/bin/cargo" ]; then
  CARGO_BIN="$HOME/.cargo/bin/cargo"
fi
if [ -z "$CARGO_BIN" ]; then
  echo "FAIL: cargo not found" >&2
  exit 1
fi
PATH="$(dirname "$CARGO_BIN"):$PATH"
export PATH

GO_BIN="${GO_BIN:-$(command -v go || true)}"
if [ -z "$GO_BIN" ] && [ -x "/usr/local/go/bin/go" ]; then
  GO_BIN="/usr/local/go/bin/go"
fi
if [ -z "$GO_BIN" ]; then
  echo "FAIL: go not found" >&2
  exit 1
fi
GOFMT_BIN="$(dirname "$GO_BIN")/gofmt"

# 2. Rust format, clippy, test, and release build
echo "[gate] Rust fmt, clippy, tests, release build..."
"$CARGO_BIN" fmt --all -- --check
"$CARGO_BIN" clippy --workspace --all-targets -- -D warnings
"$CARGO_BIN" test --workspace
"$CARGO_BIN" build --release -p graphula-ml-cli

# 3. Go SDK format, vet, and CGO_ENABLED=0 tests
echo "[gate] Go SDK gofmt, vet, CGO_ENABLED=0 tests..."
(
  cd "$ROOT/bindings/go"
  UNFMT="$("$GOFMT_BIN" -l .)"
  if [ -n "$UNFMT" ]; then
    echo "FAIL: unformatted Go files: $UNFMT" >&2
    exit 1
  fi
  "$GO_BIN" vet ./...
  CGO_ENABLED=0 "$GO_BIN" test -count=1 ./...
)

# 4. Python wrapper syntax + unittest
echo "[gate] Python wrapper syntax and unit tests..."
python3 -m py_compile "$ROOT/bindings/python/graphula_ml.py" "$ROOT/bindings/python/test_graphula_ml.py"
(
  cd "$ROOT/bindings/python"
  python3 -m unittest test_graphula_ml.py
)

# 5. Bidirectional phases.json <-> docs/PHASES.md parity check
echo "[gate] Checking phases.json <-> docs/PHASES.md parity..."
python3 - "$ROOT" <<'PY'
import json, pathlib, re, sys

root = pathlib.Path(sys.argv[1])
phases = json.loads((root / "hack/acceptance/phases.json").read_text(encoding="utf-8"))["phases"]
md = (root / "docs/PHASES.md").read_text(encoding="utf-8")

json_map = {}
for p in phases:
    pid = p["id"]
    status = p["status"]
    gate = p["gate"]
    if not (root / gate).is_file():
        raise SystemExit(f"FAIL: missing gate script {gate} for {pid}")
    json_map[pid] = (status, gate)

md_map = {}
for line in md.splitlines():
    m = re.match(r"^\|\s*`(M\d+)`\s*\|\s*[^|]+\|\s*`([^`]+)`\s*\|\s*`([^`]+)`\s*\|", line)
    if m:
        md_map[m.group(1)] = (m.group(2), m.group(3))

if json_map != md_map:
    raise SystemExit(f"FAIL: phases mismatch!\n  phases.json: {json_map}\n  docs/PHASES.md: {md_map}")
print(f"OK: bidirectional phase parity verified ({len(json_map)} phases)")
PY

# 6. Execute acceptance gates
echo "[gate] Running M0 and M1 acceptance gates..."
sh "$ROOT/hack/acceptance/m0.sh"
sh "$ROOT/hack/acceptance/m1.sh"

echo "[gate] Verifying M2 planned skeleton gate honestly fails..."
M2_TMP="$(mktemp)"
trap 'rm -f "$M2_TMP"' EXIT
if sh "$ROOT/hack/acceptance/m2.sh" >"$M2_TMP" 2>&1; then
  echo "FAIL: M2 is marked planned but hack/acceptance/m2.sh exited 0" >&2
  exit 1
fi
if ! grep -q "GRAPHULA-ML-SKELETON" "$M2_TMP"; then
  echo "FAIL: M2 skeleton gate missing GRAPHULA-ML-SKELETON marker" >&2
  cat "$M2_TMP" >&2
  exit 1
fi

# 7. Verify commit DCO sign-off and zero Co-Authored-By trailers (when inside git repo)
if [ -d "$ROOT/.git" ]; then
  echo "[gate] Checking DCO sign-offs and commit hygiene..."
  GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null python3 - "$ROOT" <<'PY'
import subprocess, sys

root = sys.argv[1]
revs = subprocess.check_output(
    ["git", "-C", root, "rev-list", "HEAD"], text=True
).splitlines()
for sha in revs:
    author = subprocess.check_output(
        ["git", "-C", root, "show", "-s", "--format=%an <%ae>", sha], text=True
    ).strip()
    body = subprocess.check_output(
        ["git", "-C", root, "show", "-s", "--format=%B", sha], text=True
    )
    expected = f"Signed-off-by: {author}"
    if expected not in body:
        raise SystemExit(f"FAIL: commit {sha[:8]} missing exact '{expected}'")
    if "Co-Authored-By:" in body or "co-authored-by:" in body.lower():
        raise SystemExit(f"FAIL: commit {sha[:8]} contains forbidden Co-Authored-By trailer")
print(f"OK: {len(revs)} commits passed DCO & trailer checks")
PY
fi

echo "=== ALL GATES GREEN ==="
