#!/bin/sh
set -eu

ROOT="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PYTHONDONTWRITEBYTECODE=1

echo "=== Graphula-ML Local Gate ==="

# 1. Enforce zero GitHub Actions workflows policy (rejects even an empty directory)
if [ -e "$ROOT/.github/workflows" ]; then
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

# 4. Python wrapper syntax + unittest (without writing __pycache__)
echo "[gate] Python wrapper syntax and unit tests..."
python3 - "$ROOT" <<'PY'
import ast, pathlib, sys
root = pathlib.Path(sys.argv[1])
for rel in ("bindings/python/graphula_ml.py", "bindings/python/test_graphula_ml.py"):
    src = (root / rel).read_text(encoding="utf-8")
    ast.parse(src, filename=rel)
PY
(
  cd "$ROOT/bindings/python"
  python3 -B -m unittest test_graphula_ml.py
)

# 5. Bidirectional phases.json <-> docs/PHASES.md parity + dynamic phase gate runner
echo "[gate] Checking phases.json <-> docs/PHASES.md parity and executing phase gates..."
python3 - "$ROOT" <<'PY'
import json, pathlib, re, subprocess, sys

root = pathlib.Path(sys.argv[1])
phases = json.loads((root / "hack/acceptance/phases.json").read_text(encoding="utf-8"))["phases"]
md = (root / "docs/PHASES.md").read_text(encoding="utf-8")

json_map = {}
for p in phases:
    pid = p["id"]
    status = p["status"]
    gate = p["gate"]
    if pid in json_map:
        raise SystemExit(f"FAIL: duplicate phase id '{pid}' in phases.json")
    if status not in ("done", "planned"):
        raise SystemExit(f"FAIL: unsupported phase status '{status}' for {pid}")
    if not (root / gate).is_file():
        raise SystemExit(f"FAIL: missing gate script {gate} for {pid}")
    json_map[pid] = (status, gate)

md_map = {}
for line in md.splitlines():
    m = re.match(r"^\|\s*`(M\d+)`\s*\|\s*[^|]+\|\s*`([^`]+)`\s*\|\s*`([^`]+)`\s*\|", line)
    if m:
        pid = m.group(1)
        if pid in md_map:
            raise SystemExit(f"FAIL: duplicate phase id '{pid}' in docs/PHASES.md")
        md_map[pid] = (m.group(2), m.group(3))

if json_map != md_map:
    raise SystemExit(f"FAIL: phases mismatch!\n  phases.json: {json_map}\n  docs/PHASES.md: {md_map}")
print(f"OK: bidirectional phase parity verified ({len(json_map)} phases)")

for p in phases:
    pid = p["id"]
    status = p["status"]
    gate_path = root / p["gate"]
    proc = subprocess.run(["sh", str(gate_path)], capture_output=True, text=True)
    if status == "done":
        if proc.stdout:
            sys.stdout.write(proc.stdout)
        if proc.returncode != 0:
            if proc.stderr:
                sys.stderr.write(proc.stderr)
            raise SystemExit(f"FAIL: done phase {pid} gate {p['gate']} exited {proc.returncode}")
    else:
        combined = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode == 0:
            raise SystemExit(f"FAIL: planned phase {pid} gate {p['gate']} unexpectedly exited 0")
        if "GRAPHULA-ML-SKELETON" not in combined:
            raise SystemExit(f"FAIL: planned phase {pid} missing GRAPHULA-ML-SKELETON marker")
        print(f"[{pid}] planned skeleton gate honestly failed (exit {proc.returncode})")
PY

# 6. Verify commit DCO sign-off, Conventional Commits, and zero attribution trailers (supports worktrees)
if [ -e "$ROOT/.git" ]; then
  echo "[gate] Checking DCO sign-offs, Conventional Commits, and trailer hygiene..."
  GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null python3 - "$ROOT" <<'PY'
import re, subprocess, sys

root = sys.argv[1]
revs = subprocess.check_output(
    ["git", "-C", root, "rev-list", "HEAD"], text=True
).splitlines()
cc_re = re.compile(r"^(feat|fix|docs|test|refactor|perf|build|ci|chore)(\([a-z0-9_./-]+\))?: [a-z0-9].*$")
forbidden_prefixes = ("co-authored-by:", "generated-by:", "authored-by:")

for sha in revs:
    author = subprocess.check_output(
        ["git", "-C", root, "show", "-s", "--format=%an <%ae>", sha], text=True
    ).strip()
    author_name = subprocess.check_output(
        ["git", "-C", root, "show", "-s", "--format=%an", sha], text=True
    ).strip()
    subject = subprocess.check_output(
        ["git", "-C", root, "show", "-s", "--format=%s", sha], text=True
    ).strip()
    body = subprocess.check_output(
        ["git", "-C", root, "show", "-s", "--format=%B", sha], text=True
    )
    if len(subject) > 72:
        raise SystemExit(f"FAIL: commit {sha[:8]} subject exceeds 72 chars ({len(subject)}): {subject}")
    if not cc_re.match(subject):
        raise SystemExit(f"FAIL: commit {sha[:8]} violates Conventional Commits: {subject}")
    if " and " in subject.lower():
        raise SystemExit(f"FAIL: commit {sha[:8]} subject contains 'and' (split commit): {subject}")

    lines = [ln.strip() for ln in body.splitlines()]
    allowed = {
        f"Signed-off-by: {author}",
        f"Signed-off-by: {author_name} <{author_name}@users.noreply.github.com>",
    }
    if not any(ln in allowed for ln in lines):
        raise SystemExit(f"FAIL: commit {sha[:8]} missing exact trailer line 'Signed-off-by: {author}'")
    for ln in lines:
        low = ln.lower()
        if any(low.startswith(pref) for pref in forbidden_prefixes):
            raise SystemExit(f"FAIL: commit {sha[:8]} contains forbidden attribution trailer: {ln}")

print(f"OK: {len(revs)} commits passed DCO, Conventional Commits, and trailer checks")
PY
fi

echo "=== ALL GATES GREEN ==="
