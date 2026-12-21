#!/usr/bin/env bash
# Self-contained reproduction script for Gate 4 physical 16 GB Apple Silicon capacity:
# Qwen/Qwen2.5-7B-Instruct (15.231 GB raw BF16) vs PLW\x01 REX-3 (10.732 GB) / REX-4 (11.473 GB).
# All downloads (when needed) are strictly metered by download_guard.py and SHA-256 verified.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE_ROOT="$(cd "$REPO_ROOT/.." && pwd)"

MODEL_REPO="Qwen/Qwen2.5-7B-Instruct"
MODEL_REV="a09a35458c702b33eeacc393d103063234e8bc28"
WORK_DIR="$REPO_ROOT/target/lw-models"
STATE_DIR="$WORKSPACE_ROOT/.living-weights-state"
PLW_CLI="$REPO_ROOT/target/lw-rust/release/plw-cli"
PYTHON_BIN=""
ARMS="prism_rex3,prism_rex4,mlx_bf16"
CAP_GIB="12.5"
GEN_TOKENS="32"
LONG_PROMPT="128"
PREFILL="slab-exact"
OUT_JSON="$REPO_ROOT/lab/living_weights/evidence/physical_16gb_repro.json"
SKIP_DOWNLOAD=0
FORCE_MLX_SMALL_RAM=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: repro_physical_capacity.sh [OPTIONS]
  --work-dir PATH            Model/PLW directory (default: <repo>/target/lw-models)
  --state-dir PATH           download_guard ledger dir (default: <workspace>/.living-weights-state)
  --python PATH              Python binary with mlx/numpy (default: ../.venv-lw/bin/python or python3)
  --plw-cli PATH             Path to plw-cli binary (built --offline --locked if absent)
  --arms LIST                Comma list of: mlx_bf16,prism_rex4,prism_rex3,mlx_q8,mlx_q4
                             (default: prism_rex3,prism_rex4,mlx_bf16)
  --cap-gib FLOAT            Soft MLX working-set cap in GiB (default: 12.5)
  --gen-tokens INT           Decode tokens per arm (default: 32)
  --long-prompt INT          Long prefill length (default: 128)
  --prefill MODE             slab-exact | level-b-sgm | fused-scalar (default: slab-exact)
  --out PATH                 Output JSON path
  --skip-download            Fail instead of downloading missing Qwen2.5-7B-Instruct shards
  --force-mlx-on-small-ram   Allow mlx_bf16 on Macs with < 24 GiB physical RAM (may swap/OOM)
  --dry-run                  Print plan & verify local paths/manifest without I/O load or GPU work
  -h, --help                 Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --state-dir) STATE_DIR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --plw-cli) PLW_CLI="$2"; shift 2 ;;
    --arms) ARMS="$2"; shift 2 ;;
    --cap-gib) CAP_GIB="$2"; shift 2 ;;
    --gen-tokens) GEN_TOKENS="$2"; shift 2 ;;
    --long-prompt) LONG_PROMPT="$2"; shift 2 ;;
    --prefill) PREFILL="$2"; shift 2 ;;
    --out) OUT_JSON="$2"; shift 2 ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --force-mlx-on-small-ram) FORCE_MLX_SMALL_RAM=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$PYTHON_BIN" ]]; then
  if [[ -x "$WORKSPACE_ROOT/.venv-lw/bin/python" ]]; then
    PYTHON_BIN="$WORKSPACE_ROOT/.venv-lw/bin/python"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi

RAW_DIR="$WORK_DIR/Qwen2.5-7B-Instruct"
REX4_DIR="$WORK_DIR/Qwen2.5-7B-Instruct-plw-rex4"
REX3_DIR="$WORK_DIR/Qwen2.5-7B-Instruct-plw-rex3"
GUARD_PY="$SCRIPT_DIR/download_guard.py"
GATE4_PY="$SCRIPT_DIR/metal/gate4_capacity.py"
PLW_MANIFEST="$SCRIPT_DIR/rust_stream/plw-cli/Cargo.toml"

# Pinned files from lab/living_weights/evidence/dev_large_manifest.json (total: 15,238,339,496 B).
FILES=(
  "model-00001-of-00004.safetensors:3945441440:a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7"
  "model-00002-of-00004.safetensors:3864726352:f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185"
  "model-00003-of-00004.safetensors:3864726424:8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5"
  "model-00004-of-00004.safetensors:3556377672:1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd"
  "config.json:663:7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c"
  "generation_config.json:243:3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f"
  "model.safetensors.index.json:27752:624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028"
  "tokenizer.json:7031645:c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
  "tokenizer_config.json:7305:5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583"
)
SHARDS=(
  "model-00001-of-00004"
  "model-00002-of-00004"
  "model-00003-of-00004"
  "model-00004-of-00004"
)

echo "=== Host Environment ==="
OS_VER="$(sw_vers -productVersion 2>/dev/null || uname -r)"
MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
MEM_GIB="$("$PYTHON_BIN" -c "print(f'{int(\"$MEM_BYTES\") / (1024**3):.2f}')")"
CPU_BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"
echo "OS: $OS_VER | CPU: $CPU_BRAND | RAM: ${MEM_GIB} GiB ($MEM_BYTES B)"
echo "Python: $PYTHON_BIN | MLX: $("$PYTHON_BIN" -c 'import mlx.core as mx; print(mx.__version__, mx.metal.device_info().get("device_name", "unknown"))' 2>/dev/null || echo 'unavailable')"
echo "Work dir: $WORK_DIR | State dir: $STATE_DIR"
df -h "$WORK_DIR" 2>/dev/null || df -h "$REPO_ROOT"
echo "vm_stat baseline:"
vm_stat | grep -E "page size|Pages occupied by compressor|Swapins|Swapouts|Pageouts" || true

# Safety check for raw 15.23 GB BF16 on physical <= 24 GiB Macs.
IS_SMALL_RAM="$("$PYTHON_BIN" -c "print(1 if int(\"$MEM_BYTES\") > 0 and int(\"$MEM_BYTES\") < 24 * (1024**3) else 0)")"
if [[ "$IS_SMALL_RAM" == "1" && "$ARMS" == *"mlx_bf16"* && "$FORCE_MLX_SMALL_RAM" != "1" ]]; then
  echo "WARNING: Physical RAM (${MEM_GIB} GiB) < 24 GiB; removing mlx_bf16 to avoid heavy swap/OOM."
  echo "         Re-run with --force-mlx-on-small-ram to explicitly test raw BF16 thrash/swap."
  ARMS="$("$PYTHON_BIN" -c "print(','.join(a for a in '$ARMS'.split(',') if a and a != 'mlx_bf16'))")"
elif [[ "$IS_SMALL_RAM" == "0" && "$ARMS" == *"mlx_bf16"* && "$ARMS" != "mlx_bf16"* ]]; then
  # On >= 24 GiB Macs, run mlx_bf16 first so gate4_capacity.py saves reference logits for exactness checks.
  ARMS="$("$PYTHON_BIN" -c "xs=[a for a in '$ARMS'.split(',') if a]; print(','.join(['mlx_bf16']+[a for a in xs if a!='mlx_bf16']))")"
fi
if [[ -z "$ARMS" ]]; then
  echo "ERROR: no arms selected to run." >&2
  exit 2
fi
echo "Selected arms: $ARMS | cap: ${CAP_GIB} GiB | prefill: $PREFILL | gen_tokens: $GEN_TOKENS | long_prompt: $LONG_PROMPT"

echo "=== Step 1: Verify / Download Pinned $MODEL_REPO ($MODEL_REV) ==="
MISSING=0
for entry in "${FILES[@]}"; do
  IFS=':' read -r fname expected_bytes expected_sha <<< "$entry"
  fpath="$RAW_DIR/$fname"
  if [[ ! -f "$fpath" ]]; then
    echo "  MISSING: $fname ($expected_bytes B)"
    MISSING=1
    continue
  fi
  actual_bytes="$(stat -f%z "$fpath")"
  if [[ "$actual_bytes" != "$expected_bytes" ]]; then
    echo "  SIZE MISMATCH: $fname ($actual_bytes != $expected_bytes)"
    MISSING=1
    continue
  fi
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "  PRESENT: $fname ($actual_bytes B; sha check skipped in --dry-run)"
  else
    actual_sha="$(shasum -a 256 "$fpath" | awk '{print $1}')"
    if [[ "$actual_sha" != "$expected_sha" ]]; then
      echo "ERROR: SHA-256 mismatch for $fpath ($actual_sha != $expected_sha)" >&2
      exit 1
    fi
    echo "  OK: $fname ($actual_bytes B, sha256 exact)"
  fi
done

if [[ -f "$STATE_DIR/download_ledger.initialized" ]]; then
  echo "Ledger status:"
  HF_HUB_OFFLINE=1 "$PYTHON_BIN" "$GUARD_PY" --state-dir "$STATE_DIR" report
else
  echo "Ledger not yet initialized at $STATE_DIR."
fi

if [[ "$MISSING" == "1" ]]; then
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY-RUN: would initialize ledger (if absent) and download missing files via download_guard.py (max 15,238,339,496 B)."
  elif [[ "$SKIP_DOWNLOAD" == "1" ]]; then
    echo "ERROR: missing model files and --skip-download set." >&2
    exit 1
  else
    mkdir -p "$RAW_DIR"
    if [[ ! -f "$STATE_DIR/download_ledger.initialized" ]]; then
      "$PYTHON_BIN" "$GUARD_PY" --state-dir "$STATE_DIR" init --ceiling-bytes 20000000000
    fi
    "$PYTHON_BIN" - "$GUARD_PY" "$STATE_DIR" "$RAW_DIR" "$MODEL_REPO" "$MODEL_REV" "${FILES[@]}" <<'PY'
import sys
from pathlib import Path

guard_py, state_dir, raw_dir, repo, rev = sys.argv[1:6]
entries = sys.argv[6:]
sys.path.insert(0, str(Path(guard_py).parent))
import download_guard as dg

sdir = Path(state_dir)
rdir = Path(raw_dir)
for idx, entry in enumerate(entries):
    fname, size_s, expected_sha = entry.split(":")
    expected_size = int(size_s)
    dest = rdir / fname
    if dest.is_file() and dest.stat().st_size == expected_size:
        continue
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"
    res_id = f"repro-qwen7b-{idx}"
    dg.reserve(f"qwen25_7b/{fname}", expected_size, reservation_id=res_id, state_dir=sdir)
    res = dg.download(res_id, url, dest, auto_reconcile=True, allow_head_fallback=False, state_dir=sdir)
    if res.bytes_received != expected_size:
        raise RuntimeError(f"{fname}: byte mismatch {res.bytes_received} != {expected_size}")
    if res.sha256 != expected_sha:
        raise RuntimeError(f"{fname}: SHA-256 mismatch {res.sha256} != {expected_sha}")
    print(f"Downloaded & verified {fname} ({res.bytes_received:,} B)")
PY
  fi
fi

echo "=== Step 2: Check / Build plw-cli & Encode/Verify PLW\\x01 Shards ==="
if [[ ! -x "$PLW_CLI" ]]; then
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY-RUN: plw-cli missing at $PLW_CLI (would build --offline --locked)."
  else
    cargo build --release --offline --locked --manifest-path "$PLW_MANIFEST" --target-dir "$REPO_ROOT/target/lw-rust"
    PLW_CLI="$REPO_ROOT/target/lw-rust/release/plw-cli"
  fi
else
  echo "  plw-cli: $PLW_CLI"
fi

for profile in rex3 rex4; do
  if [[ "$ARMS" != *"prism_${profile}"* ]]; then
    continue
  fi
  pdir="$REX4_DIR"
  [[ "$profile" == "rex3" ]] && pdir="$REX3_DIR"
  if [[ "$DRY_RUN" == "1" ]]; then
    for s in "${SHARDS[@]}"; do
      pf="$pdir/${s}.plw"
      if [[ -f "$pf" ]]; then
        echo "  PRESENT: $pf ($(stat -f%z "$pf") B)"
      else
        echo "  MISSING: $pf (would encode --mode $profile)"
      fi
    done
    continue
  fi
  mkdir -p "$pdir"
  for s in "${SHARDS[@]}"; do
    src="$RAW_DIR/${s}.safetensors"
    dst="$pdir/${s}.plw"
    if [[ ! -f "$dst" ]]; then
      echo "  Encoding $dst ($profile)..."
      "$PLW_CLI" encode "$src" "$dst" "$profile"
    fi
    "$PLW_CLI" verify "$dst"
  done
done

echo "=== Step 3: Execute Gate 4 Capacity Arms (100% Offline, Fresh Subprocess/Arm) ==="
CMD=(
  "$PYTHON_BIN" "$GATE4_PY"
  --arms "$ARMS"
  --cap-gib "$CAP_GIB"
  --mlx-dir "$RAW_DIR"
  --rex4-dir "$REX4_DIR"
  --rex3-dir "$REX3_DIR"
  --gen-tokens "$GEN_TOKENS"
  --long-prompt "$LONG_PROMPT"
  --prefill "$PREFILL"
  --out "$OUT_JSON"
)
if [[ "$DRY_RUN" == "1" ]]; then
  echo "DRY-RUN command: HF_HUB_OFFLINE=1 ${CMD[*]}"
  echo "DRY-RUN complete (0 bytes downloaded, 0 GPU work executed)."
  exit 0
fi

mkdir -p "$(dirname "$OUT_JSON")"
HF_HUB_OFFLINE=1 "${CMD[@]}"

echo "=== Summary ==="
HF_HUB_OFFLINE=1 "$PYTHON_BIN" - "$OUT_JSON" <<'PY'
import json, sys
data = json.loads(open(sys.argv[1]).read())
print(f"Cap: {data['cap_gib']} GiB ({data['cap_bytes']:,} B)")
print(f"{'Arm':<12} {'b/w':>7} {'OS fp (MB)':>11} {'Headroom':>10} {'Swapout':>8} {'Pageout':>8} {'Dec tok/s':>10} {'Exact M=14+dec':>16}")
for a in data["arms"]:
    fp_mb = a["os_footprint_after_run"]["phys_footprint_bytes"] / 1e6
    vm = a["vm_delta_total"]
    lc = a.get("logit_compare")
    exact = "REF" if a["arm"] == "mlx_bf16" else (
        "BIT_IDENTICAL" if lc and lc["all_positions_bit_identical"] else (
            f"DIFF ({lc['prompt']['bit_mismatches']+lc['decode']['bit_mismatches']})" if lc else "no-ref"
        )
    )
    print(
        f"{a['arm']:<12} {a['bits_per_weight']:>7.3f} {fp_mb:>11.1f} "
        f"{a['headroom_gib_after_run']:>+9.2f}G {vm['swapouts']:>8d} {vm['pageouts']:>8d} "
        f"{a['decode_tok_per_s']:>10.2f} {exact:>16}"
    )
PY
echo "Saved: $OUT_JSON"
