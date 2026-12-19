#!/usr/bin/env bash
# Prism lab benchmark entry point: build the release binary, then run the
# stdlib-only harness (lab/bench.py). Extra arguments pass through to bench.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# Respect a caller-provided CARGO_TARGET_DIR; default to the cargo default.
if [[ -n "${PRISM_BIN:-}" ]]; then
  BIN="$PRISM_BIN"
elif [[ -n "${CARGO_TARGET_DIR:-}" ]]; then
  BIN="$CARGO_TARGET_DIR/release/prism"
else
  BIN="$REPO_ROOT/target/release/prism"
fi

if [[ ! -x "$BIN" ]]; then
  echo "bench.sh: building prism release binary..." >&2
  cargo build --release --offline -p prism-cli
fi

exec python3 "$SCRIPT_DIR/bench.py" --prism "$BIN" "$@"
