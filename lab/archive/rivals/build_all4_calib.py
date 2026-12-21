#!/usr/bin/env python3
"""Build tiny 3-case All-Four Dev Calibration Trio (all4_calib_v1).

Sized from measured cmix -c arm64 throughput (~96 B/s, ~170s per 16 KiB,
~14 GiB RSS) so ALL FOUR rivals (7zz, zpaq -m5, paq8px -8, cmix -c) finish
cleanly in a few minutes per case.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

PRISM_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism")
STARTER = PRISM_ROOT / "pzm-archive" / "target" / "archive-fixtures" / "starter_v1"
OUT = PRISM_ROOT / "pzm-archive" / "target" / "archive-fixtures" / "all4_calib_v1"
FIXED_MTIME = 1766304000


def write_det(p: Path, data: bytes) -> dict:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    os.chmod(p, 0o644)
    os.utime(p, (FIXED_MTIME, FIXED_MTIME))
    return {"path": str(p.relative_to(OUT)), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    meta = {"schema_version": 1, "fixture_id": "all4_calib_v1", "offline_only": True, "zero_model_weights": True, "cases": {}}

    # 1. Masked hard binary (16 KiB raw <f8 HOG values, zero .npy magic header)
    blob = (STARTER / "hard_single_file" / "blob.bin").read_bytes()
    meta["cases"]["01_masked_binary.bin"] = write_det(OUT / "01_masked_binary.bin", blob[80 : 80 + 16384])

    # 2. Text / minified JS code (16 KiB)
    js = (STARTER / "ordinary_folder" / "src" / "js" / "echarts.min.js").read_bytes()
    meta["cases"]["02_code_file.js"] = write_det(OUT / "02_code_file.js", js[:16384])

    # 3. Compact mixed folder (Python + CSV + valid SVG + valid binary TTF = ~24 KiB raw)
    mf = OUT / "03_mixed_folder"
    entries = [
        write_det(mf / "app.py", (STARTER / "ordinary_folder" / "src" / "python" / "flask_app.py").read_bytes()[:6144]),
        write_det(mf / "table.csv", (STARTER / "ordinary_folder" / "data" / "csv" / "seaborn_diamonds.csv").read_bytes()[:6144]),
        write_det(mf / "diagram.svg", (STARTER / "ordinary_folder" / "assets" / "vectors" / "diagram_0.svg").read_bytes()),
        write_det(mf / "demo.ttf", (STARTER / "ordinary_folder" / "assets" / "fonts" / "prism_demo_mono.ttf").read_bytes()),
    ]
    meta["cases"]["03_mixed_folder"] = {"files": entries, "total_bytes": sum(e["bytes"] for e in entries)}

    (OUT / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"01_masked_binary.bin : {meta['cases']['01_masked_binary.bin']['bytes']:,} B  sha={meta['cases']['01_masked_binary.bin']['sha256'][:12]}")
    print(f"02_code_file.js      : {meta['cases']['02_code_file.js']['bytes']:,} B  sha={meta['cases']['02_code_file.js']['sha256'][:12]}")
    print(f"03_mixed_folder/     : {len(entries)} files, {meta['cases']['03_mixed_folder']['total_bytes']:,} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
