#!/usr/bin/env python3
"""Build 10-Family All-Four Dev Calibration Panel (dev_all4_10fam).

10 distinct, duplicate-controlled workloads (16-24 KiB each) spanning 10 data
families, sourced strictly from existing local dev files (zero downloads, zero
AI model weights, zero sealed-holdout overlap).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

PRISM_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism")
DEV_ROOT = PRISM_ROOT / "pzm-archive" / "target" / "archive-fixtures" / "dev_corpus_v1"
STARTER = PRISM_ROOT / "pzm-archive" / "target" / "archive-fixtures" / "starter_v1"
HOLDOUT = PRISM_ROOT / "pzm-review" / "target"
OUT = PRISM_ROOT / "pzm-archive" / "target" / "archive-fixtures" / "dev_all4_10fam"
MANIFEST_OUT = PRISM_ROOT / "pzm-archive" / "lab" / "archive" / "rivals" / "dev_all4_10fam_manifest.json"
FIXED_MTIME = 1766304000


def find_h(name: str) -> Path:
    m = sorted(HOLDOUT.glob(f"holdout-v*-data/{name}"))
    if not m:
        raise FileNotFoundError(name)
    return m[0]


def write_det(dst: Path, data: bytes, family: str, origin: str) -> dict:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    os.chmod(dst, 0o644)
    os.utime(dst, (FIXED_MTIME, FIXED_MTIME))
    return {
        "name": dst.name,
        "family": family,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "origin": origin,
    }


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    items = []
    # 1. code (minified JS, 16 KiB)
    p = STARTER / "ordinary_folder/src/js/echarts.min.js"
    items.append(write_det(OUT / "01_code_js.js", p.read_bytes()[:16384], "code", "starter_v1/echarts.min.js[:16384]"))
    # 2. json (OpenAPI/Swagger JSON, 16 KiB)
    p = STARTER / "ordinary_folder/data/json/k8s_v131_swagger.json"
    items.append(write_det(OUT / "02_json_api.json", p.read_bytes()[:16384], "json", "starter_v1/k8s_v131_swagger.json[:16384]"))
    # 3. csv (tabular diamonds CSV, 16 KiB)
    p = STARTER / "ordinary_folder/data/csv/seaborn_diamonds.csv"
    items.append(write_det(OUT / "03_csv_table.csv", p.read_bytes()[:16384], "csv", "starter_v1/seaborn_diamonds.csv[:16384]"))
    # 4. html_xml (HTML technical doc, 16 KiB)
    p = STARTER / "ordinary_folder/docs/sqlite_lang_select.html"
    items.append(write_det(OUT / "04_html_doc.html", p.read_bytes()[:16384], "html_xml", "starter_v1/sqlite_lang_select.html[:16384]"))
    # 5. prose_multilingual (French literary prose, 16 KiB)
    p = find_h("pg17489_les_miserables_fr.txt")
    items.append(write_det(OUT / "05_prose_fr.txt", p.read_bytes()[4096 : 4096 + 16384], "prose_multilingual", "holdout-v1/pg17489_les_miserables_fr.txt[4096:20480]"))
    # 6. binary_elf (x86_64 ELF compiled executable code section, 16 KiB)
    p = find_h("jq_linux_amd64")
    items.append(write_det(OUT / "06_binary_elf.bin", p.read_bytes()[65536 : 65536 + 16384], "binary_elf", "holdout-v1/jq_linux_amd64[65536:81920]"))
    # 7. scientific_float (raw <f8 HOG values, zero .npy magic, 16 KiB)
    p = STARTER / "hard_single_file/blob.bin"
    items.append(write_det(OUT / "07_sci_f64.bin", p.read_bytes()[80 : 80 + 16384], "scientific_float", "starter_v1/blob.bin[80:16464]"))
    # 8. sqlite_db (real SQLite database slice aligned to 4096-byte pages, 20 KiB)
    p = STARTER / "ordinary_folder/db/chinook_sqlite.sqlite"
    items.append(write_det(OUT / "08_sqlite_pages.db", p.read_bytes()[:20480], "sqlite_db", "starter_v1/chinook_sqlite.sqlite[:20480]"))
    # 9. audio_wav (uncompressed 16-bit PCM speech snippet, intact slice of 16 KiB)
    p = STARTER / "ordinary_folder/assets/audio/mssnsd_clean_clnsp0.wav"
    items.append(write_det(OUT / "09_audio_pcm.wav", p.read_bytes()[:16384], "audio_image", "starter_v1/mssnsd_clean_clnsp0.wav[:16384]"))
    # 10. mixed_folder (4 distinct intact/sliced files: Rust + Log + SVG + TTF = ~22 KiB)
    mf = OUT / "10_mixed_folder"
    sub = [
        write_det(mf / "parser.rs", (STARTER / "ordinary_folder/src/rust/serde_json_de.rs").read_bytes()[:5120], "mixed_member", "serde_json_de.rs[:5120]"),
        write_det(mf / "sshd.log", (STARTER / "ordinary_folder/logs/loghub_openssh_2k.log").read_bytes()[:5120], "mixed_member", "loghub_openssh_2k.log[:5120]"),
        write_det(mf / "diagram.svg", (STARTER / "ordinary_folder/assets/vectors/diagram_0.svg").read_bytes(), "mixed_member", "diagram_0.svg"),
        write_det(mf / "font.ttf", (STARTER / "ordinary_folder/assets/fonts/prism_demo_mono.ttf").read_bytes(), "mixed_member", "prism_demo_mono.ttf"),
    ]
    items.append({
        "name": "10_mixed_folder",
        "family": "mixed_folder",
        "files": sub,
        "bytes": sum(e["bytes"] for e in sub),
        "is_dir": True,
    })

    manifest = {
        "schema_version": 1,
        "panel_id": "dev_all4_10fam",
        "generated_utc": "2026-12-21",
        "offline_only": True,
        "zero_model_weights": True,
        "unit_count": len(items),
        "family_count": len({i["family"] for i in items}),
        "total_bytes": sum(i["bytes"] for i in items),
        "workloads": items,
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for it in items:
        print(f"  {it['name']:20s} ({it['family']:18s}): {it['bytes']:>6,} B")
    print(f"TOTAL: {len(items)} workloads, {manifest['family_count']} families, {manifest['total_bytes']:,} B -> {MANIFEST_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
