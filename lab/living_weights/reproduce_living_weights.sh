#!/usr/bin/env bash
# One-command reproduction script for Prism Living Weights (frozen state).
# Default mode is 100% offline and CPU-only (zero downloads, zero GPU work):
#   1. Rust PLW\x01 unit & adversarial tests (pure safe Rust, --offline --locked)
#   2. download_guard.py offline loopback mock tests (pytest)
#   3. SmolLM2-135M (269 MB, Apache-2.0) encode, ARM64 CRC32C verify,
#      exact SHA-256 restore, random-access slice check, and corruption rejection
#
# Opt-in Gate 4 Qwen2.5-7B-Instruct benchmark (--with-7b):
#   Requires Apple Silicon Metal GPU and pinned weights totaling
#   15,238,339,496 B (~15.24 GB decimal, Apache-2.0, ungated).
#   Downloads are refused unless --allow-download is also passed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE_ROOT="$(cd "$REPO_ROOT/.." && pwd)"

SMOLLM_PATH="$REPO_ROOT/target/holdout-v3-data/hf_smollm2_135m.safetensors"
SMOLLM_REPO="HuggingFaceTB/SmolLM2-135M"
SMOLLM_REV="93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
SMOLLM_BYTES="269060552"
SMOLLM_SHA256="80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"

QWEN7B_TOTAL_BYTES="15238339496"
WORK_DIR="$REPO_ROOT/target/lw-models"
STATE_DIR="$WORKSPACE_ROOT/.living-weights-state"
PYTHON_BIN=""
WITH_7B=0
ALLOW_DOWNLOAD=0
SKIP_SMOLLM=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: reproduce_living_weights.sh [OPTIONS]
  --smollm PATH     Path to hf_smollm2_135m.safetensors
                    (default: <repo>/target/holdout-v3-data/hf_smollm2_135m.safetensors)
  --work-dir PATH   Model/PLW dir for --with-7b (default: <repo>/target/lw-models)
  --state-dir PATH  download_guard ledger dir (default: <workspace>/.living-weights-state)
  --python PATH     Python binary with pytest (and mlx/numpy for --with-7b)
  --skip-smollm     Run only Rust tests and download_guard.py mock tests
  --with-7b         Also invoke repro_physical_capacity.sh for Qwen/Qwen2.5-7B-Instruct
                    (15,238,339,496 B / 15.24 GB decimal, Apache-2.0, ungated; uses Metal GPU)
  --allow-download  Permit metered download_guard.py downloads of missing pinned files:
                    SmolLM2-135M (269.06 MB) if missing; Qwen2.5-7B-Instruct (15.24 GB)
                    only when --with-7b is also specified
  --dry-run         Print plan and check tools/files without building, downloading, or GPU work
  -h, --help        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smollm) SMOLLM_PATH="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --state-dir) STATE_DIR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --skip-smollm) SKIP_SMOLLM=1; shift ;;
    --with-7b) WITH_7B=1; shift ;;
    --allow-download) ALLOW_DOWNLOAD=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# Locate Python.
if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "$WORKSPACE_ROOT/.venv-lw/bin/python" ]]; then
    PYTHON_BIN="$WORKSPACE_ROOT/.venv-lw/bin/python"
  else
    PYTHON_BIN="$(command -v python3 || true)"
  fi
fi
if [[ -z "$PYTHON_BIN" || ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: python3 not found (pass --python PATH)." >&2
  exit 1
fi

# Locate Rust toolchain (prefer PATH, then ~/.cargo/bin, then pinned 1.100.0).
if ! command -v cargo >/dev/null 2>&1; then
  for cand in \
    "$HOME/.cargo/bin" \
    "$HOME/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin"; do
    if [[ -x "$cand/cargo" ]]; then
      export PATH="$cand:$PATH"
      break
    fi
  done
fi
if ! command -v cargo >/dev/null 2>&1; then
  echo "ERROR: cargo not found on PATH or in ~/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin." >&2
  exit 1
fi

# Dedicated target dir avoids contention with target/release/prism.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target/lw-rust}"
export CARGO_PROFILE_RELEASE_STRIP="${CARGO_PROFILE_RELEASE_STRIP:-none}"
export HF_HUB_OFFLINE=1

PLW_MANIFEST="$SCRIPT_DIR/rust_stream/plw-cli/Cargo.toml"
PLW_CLI="$CARGO_TARGET_DIR/release/plw-cli"
GUARD_PY="$SCRIPT_DIR/download_guard.py"
GUARD_TEST="$SCRIPT_DIR/tests/test_download_guard.py"
REPRO_7B="$SCRIPT_DIR/repro_physical_capacity.sh"

sha256_file() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

file_size() {
  "$PYTHON_BIN" -c 'import os,sys; print(os.path.getsize(sys.argv[1]))' "$1"
}

echo "=== Living Weights Reproduction Preflight ==="
echo "Repo:       $REPO_ROOT"
echo "Cargo:      $(cargo --version)"
echo "Target dir: $CARGO_TARGET_DIR"
echo "Python:     $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"
echo "Mode:       offline CPU-only default | with_7b=$WITH_7B | allow_download=$ALLOW_DOWNLOAD | dry_run=$DRY_RUN"

if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY-RUN Step 1: cargo test -p prism-lzx --test v7_living --offline --locked --release"
  echo "DRY-RUN Step 2: cargo build --release --offline --locked --manifest-path $PLW_MANIFEST"
  echo "DRY-RUN Step 3: HF_HUB_OFFLINE=1 $PYTHON_BIN -m pytest -q $GUARD_TEST"
  if [[ "$SKIP_SMOLLM" == "1" ]]; then
    echo "DRY-RUN Step 4: skipped (--skip-smollm)"
  elif [[ -f "$SMOLLM_PATH" ]]; then
    echo "DRY-RUN Step 4: SmolLM2-135M present ($SMOLLM_PATH, $(file_size "$SMOLLM_PATH") B); would run dense/rex4/rex3 encode/verify/restore/slice + 7 corruption mutants"
  else
    echo "DRY-RUN Step 4: SmolLM2-135M MISSING ($SMOLLM_PATH); requires $SMOLLM_BYTES B (Apache-2.0, ungated) via --allow-download"
  fi
  if [[ "$WITH_7B" == "1" ]]; then
    echo "DRY-RUN Step 5: Qwen2.5-7B-Instruct (max $QWEN7B_TOTAL_BYTES B = 15.24 GB decimal, Apache-2.0, ungated; Metal GPU, ~40 GB free disk for raw+rex4+rex3)"
    EXTRA=(--work-dir "$WORK_DIR" --state-dir "$STATE_DIR" --python "$PYTHON_BIN" --plw-cli "$PLW_CLI" --dry-run)
    [[ "$ALLOW_DOWNLOAD" == "1" ]] || EXTRA+=(--skip-download)
    bash "$REPRO_7B" "${EXTRA[@]}"
  else
    echo "DRY-RUN Step 5: --with-7b not set (pass --with-7b for Qwen2.5-7B-Instruct, 15.24 GB decimal)"
  fi
  echo "DRY-RUN complete (0 builds, 0 downloads, 0 GPU work)."
  exit 0
fi

echo "=== Step 1: Rust PLW\\x01 Unit & Adversarial Tests (CPU-only, --offline --locked) ==="
(cd "$REPO_ROOT" && cargo test -p prism-lzx --test v7_living --offline --locked --release)

echo "=== Step 2: Build plw-cli (CPU-only, --offline --locked) ==="
cargo build --release --offline --locked --manifest-path "$PLW_MANIFEST" --target-dir "$CARGO_TARGET_DIR"

echo "=== Step 3: download_guard.py Offline Loopback Mock Tests ==="
if ! "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
  echo "ERROR: pytest not installed in $PYTHON_BIN (pass --python PATH with pytest)." >&2
  exit 1
fi
HF_HUB_OFFLINE=1 "$PYTHON_BIN" -m pytest -q "$GUARD_TEST"

if [[ "$SKIP_SMOLLM" == "0" ]]; then
  echo "=== Step 4: SmolLM2-135M Offline Exactness & Corruption Verification (CPU-only) ==="
  if [[ ! -f "$SMOLLM_PATH" ]]; then
    if [[ "$ALLOW_DOWNLOAD" != "1" ]]; then
      echo "ERROR: missing $SMOLLM_PATH ($SMOLLM_BYTES B, $SMOLLM_REPO@$SMOLLM_REV, Apache-2.0, ungated)." >&2
      echo "       Pass --allow-download (downloads via download_guard.py), --smollm PATH, or --skip-smollm." >&2
      exit 1
    fi
    mkdir -p "$(dirname "$SMOLLM_PATH")"
    if [[ ! -f "$STATE_DIR/download_ledger.initialized" ]]; then
      "$PYTHON_BIN" "$GUARD_PY" --state-dir "$STATE_DIR" init --ceiling-bytes 20000000000
    fi
    HF_HUB_OFFLINE=0 "$PYTHON_BIN" - "$GUARD_PY" "$STATE_DIR" "$SMOLLM_PATH" "$SMOLLM_REPO" "$SMOLLM_REV" "$SMOLLM_BYTES" "$SMOLLM_SHA256" <<'PY'
import sys
from pathlib import Path
guard_py, state_dir, dest_s, repo, rev, size_s, sha = sys.argv[1:8]
sys.path.insert(0, str(Path(guard_py).parent))
import download_guard as dg
url = f"https://huggingface.co/{repo}/resolve/{rev}/model.safetensors"
res_id = "repro-smollm2-135m"
dg.reserve("smollm2_135m/model.safetensors", int(size_s), reservation_id=res_id, state_dir=Path(state_dir))
res = dg.download(res_id, url, Path(dest_s), auto_reconcile=True, allow_head_fallback=False, state_dir=Path(state_dir))
if res.bytes_received != int(size_s) or res.sha256 != sha:
    raise RuntimeError(f"verification failed: bytes={res.bytes_received} sha={res.sha256}")
print(f"Downloaded & verified SmolLM2-135M ({res.bytes_received:,} B)")
PY
  fi

  ACTUAL_BYTES="$(file_size "$SMOLLM_PATH")"
  ACTUAL_SHA="$(sha256_file "$SMOLLM_PATH")"
  if [[ "$ACTUAL_BYTES" != "$SMOLLM_BYTES" || "$ACTUAL_SHA" != "$SMOLLM_SHA256" ]]; then
    echo "ERROR: SmolLM2-135M integrity mismatch: bytes=$ACTUAL_BYTES (expected $SMOLLM_BYTES), sha256=$ACTUAL_SHA (expected $SMOLLM_SHA256)" >&2
    exit 1
  fi
  echo "  Source OK: $SMOLLM_PATH ($ACTUAL_BYTES B, sha256 exact)"

  TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/plw_repro.XXXXXX")"
  trap 'rm -rf "$TMP_DIR"' EXIT

  for prof in dense rex4 rex3; do
    plw="$TMP_DIR/smollm_${prof}.plw"
    rest="$TMP_DIR/smollm_${prof}.safetensors"
    enc_json="$("$PLW_CLI" encode "$SMOLLM_PATH" "$plw" "$prof")"
    ver_json="$("$PLW_CLI" verify "$plw")"
    dec_json="$("$PLW_CLI" restore "$plw" "$rest")"
    rest_sha="$(sha256_file "$rest")"
    if [[ "$rest_sha" != "$SMOLLM_SHA256" ]]; then
      echo "ERROR: SHA-256 mismatch after restoring $prof ($rest_sha != $SMOLLM_SHA256)" >&2
      exit 1
    fi
    rm -f "$rest"
    echo "  [$prof] encode:  $enc_json"
    echo "  [$prof] verify:  $ver_json"
    echo "  [$prof] restore: $dec_json | sha256_exact=true"
  done

  # Random-access single-tensor slice check vs raw .safetensors bytes.
  # plw-cli list prints absolute file offset (8 + hdr_len + data_off); raw-slice expects data_off.
  FIRST_ROW="$("$PLW_CLI" list "$TMP_DIR/smollm_dense.plw" | head -n 1)"
  IFS=$'\t' read -r _idx T_NAME _dtype T_ABS_OFF T_LEN _tiles <<< "$FIRST_ROW"
  T_REL_OFF="$("$PYTHON_BIN" - "$SMOLLM_PATH" "$T_ABS_OFF" <<'PY'
import struct, sys
with open(sys.argv[1], "rb") as f:
    hdr_len = struct.unpack("<Q", f.read(8))[0]
rel = int(sys.argv[2]) - (8 + hdr_len)
assert rel >= 0, (sys.argv[2], hdr_len)
print(rel)
PY
)"
  SLICE_JSON="$("$PLW_CLI" slice "$TMP_DIR/smollm_dense.plw" "$T_NAME")"
  RAW_JSON="$("$PLW_CLI" raw-slice "$SMOLLM_PATH" "$T_REL_OFF" "$T_LEN")"
  "$PYTHON_BIN" - "$T_NAME" "$SLICE_JSON" "$RAW_JSON" <<'PY'
import json, sys
name, s, r = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
assert s["bytes"] == r["bytes"] and s["crc32c"] == r["crc32c"], (s, r)
print(f"  [slice] {name}: {s['bytes']} B, crc32c={s['crc32c']} exact vs raw-slice")
PY

  # Corruption & truncation rejection checks (both verify and restore must fail cleanly).
  "$PYTHON_BIN" - "$PLW_CLI" "$TMP_DIR" <<'PY'
import subprocess, sys
from pathlib import Path

cli, tmp = sys.argv[1], Path(sys.argv[2])
dense = (tmp / "smollm_dense.plw").read_bytes()
rex4 = (tmp / "smollm_rex4.plw").read_bytes()

def flip(buf: bytes, off: int) -> bytes:
    b = bytearray(buf)
    b[off] ^= 0x01
    return bytes(b)

cases = [
    ("dense_magic_flip", flip(dense, 0)),
    ("dense_header_flip", flip(dense, 64 + 16)),
    ("dense_payload_flip", flip(dense, len(dense) // 2)),
    ("dense_dir_flip", flip(dense, len(dense) - 64)),
    ("dense_footer_flip", flip(dense, len(dense) - 16)),
    ("dense_truncated_17B", dense[:-17]),
    ("rex4_payload_flip", flip(rex4, len(rex4) // 2)),
]
out_rest = tmp / "mut_restore.safetensors"
for name, data in cases:
    mut = tmp / f"{name}.plw"
    mut.write_bytes(data)
    for op, args in [("verify", [cli, "verify", str(mut)]), ("restore", [cli, "restore", str(mut), str(out_rest)])]:
        p = subprocess.run(args, capture_output=True, text=True)
        if p.returncode == 0:
            raise RuntimeError(f"SECURITY FAILURE: {name} unexpectedly passed {op}")
    out_rest.unlink(missing_ok=True)
    mut.unlink()
print(f"  [corrupt] {len(cases)}/{len(cases)} mutants rejected by both verify and restore")
PY
fi

if [[ "$WITH_7B" == "1" ]]; then
  echo "=== Step 5: Optional Gate 4 Qwen2.5-7B-Instruct (Metal GPU) ==="
  echo "  Download size (if missing): $QWEN7B_TOTAL_BYTES B (15.24 GB decimal), Apache-2.0, ungated."
  echo "  Recommended free disk: ~40 GB (raw + rex4 + rex3 simultaneously)."
  EXTRA=(--work-dir "$WORK_DIR" --state-dir "$STATE_DIR" --python "$PYTHON_BIN" --plw-cli "$PLW_CLI")
  if [[ "$ALLOW_DOWNLOAD" != "1" ]]; then
    echo "  --allow-download not set: passing --skip-download (0 bytes will be downloaded)."
    EXTRA+=(--skip-download)
  fi
  HF_HUB_OFFLINE="$([ "$ALLOW_DOWNLOAD" == "1" ] && echo 0 || echo 1)" bash "$REPRO_7B" "${EXTRA[@]}"
else
  echo "=== Step 5: Skipped (--with-7b not passed) ==="
  echo "  To run Gate 4 Qwen2.5-7B-Instruct (15,238,339,496 B / 15.24 GB decimal, Apache-2.0, ungated,"
  echo "  requires Metal GPU + ~40 GB free disk for raw+rex4+rex3):"
  echo "    bash lab/living_weights/reproduce_living_weights.sh --with-7b                 # reuse local shards only"
  echo "    bash lab/living_weights/reproduce_living_weights.sh --with-7b --allow-download # metered download_guard.py"
fi

echo "=== Reproduction complete ==="
