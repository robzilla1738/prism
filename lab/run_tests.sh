#!/usr/bin/env bash
# Run the never-skip lab conformance tests, scale_stream smoke check, then the
# benchmark suite.
# Usage: lab/run_tests.sh [--skip-bench] [bench.py args...]
# CARGO_TARGET_DIR is honored when set (e.g. /tmp/prism-lab-target in shared VMs).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

SKIP_BENCH=0
if [[ "${1:-}" == "--skip-bench" ]]; then
  SKIP_BENCH=1
  shift
fi

echo "== lab conformance tests =="
cargo test --release --offline --test lab_conformance

echo "== scale_stream.py smoke check (2 MiB mixed roundtrip) =="
python3 "$SCRIPT_DIR/scale_stream.py" --size-mb 2 --pattern mixed --seed 42 \
  | python3 "$SCRIPT_DIR/scale_stream.py" --size-mb 2 --pattern mixed --seed 42 --verify-stdin

if [[ "$SKIP_BENCH" -eq 0 ]]; then
  echo "== lab benchmark (lab/bench.py) =="
  "$SCRIPT_DIR/bench.sh" "$@"
fi
