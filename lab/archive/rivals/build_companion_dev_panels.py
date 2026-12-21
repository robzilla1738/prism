#!/usr/bin/env python3
"""Build offline companion dev panels mandated by victory_protocol_all4_cap_addendum.json:
1. target/archive-fixtures/dev_medium_3rival/ (10 intact files, 256 KiB-1 MiB, 10 families)
2. target/archive-fixtures/dev_desktop_perf/  (>=64 MiB single file + >=64 MiB mixed folder + 30 random-member queries)

Strict rules: 100% offline, ZERO model weights, ZERO home crawling, >=40 GiB free disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Set

PRISM_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism")
HOLDOUT = PRISM_ROOT / "pzm-review" / "target"
STARTER = PRISM_ROOT / "pzm-archive" / "target" / "archive-fixtures" / "starter_v1"
FIXTURES = PRISM_ROOT / "pzm-archive" / "target" / "archive-fixtures"
LAB_RIVALS = PRISM_ROOT / "pzm-archive" / "lab" / "archive" / "rivals"
FIXED_MTIME = 1766304000
BANNED_EXTS = {".safetensors", ".gguf", ".pt", ".pth", ".onnx", ".ckpt"}


def find_h(name: str) -> Path:
    m = sorted(HOLDOUT.glob(f"holdout-v*-data/{name}"))
    if not m:
        raise FileNotFoundError(name)
    if m[0].suffix.lower() in BANNED_EXTS:
        raise ValueError(f"Refusing model file {m[0]}")
    return m[0]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def copy_det(src: Path, dst: Path) -> dict:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    os.chmod(dst, 0o644)
    os.utime(dst, (FIXED_MTIME, FIXED_MTIME))
    return {"bytes": dst.stat().st_size, "sha256": sha256_file(dst), "origin": str(src.relative_to(PRISM_ROOT))}


def build_medium_3rival() -> dict:
    out = FIXTURES / "dev_medium_3rival"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    specs = [
        ("01_code_cpp.cpp", "catch2_amalgamated.cpp", "code"),
        ("02_json_slack.json", "slack_web_no_examples.json", "json"),
        ("03_csv_contracts.csv", "or_government_contracts.csv", "csv"),
        ("04_html_w3.html", "w3_jsonld11.html", "html_xml"),
        ("05_prose_zh.txt", "pg25328_zh_three_kingdoms_1.txt", "prose_multilingual"),
        ("06_wasm_glue.wasm", "wasmoon_glue.wasm", "wasm_binary"),
        ("07_sqlite_chinook.sqlite", "chinook_sqlite.sqlite", "sqlite_db"),
        ("08_raster_de.tif", "ol_de_bw.tif", "raster_image"),
        ("09_audio_tom.wav", "gcl_4OP-FM_tom3.wav", "audio_pcm"),
        ("10_log_elastic.log", "elastic_auth.log", "logs"),
    ]
    rows = []
    seen_sha: Set[str] = set()
    for dst_name, hname, fam in specs:
        src = find_h(hname)
        info = copy_det(src, out / dst_name)
        assert 262_144 <= info["bytes"] <= 1_048_576, f"{dst_name}: {info['bytes']} out of 256KiB-1MiB!"
        assert info["sha256"] not in seen_sha, f"Duplicate {dst_name}"
        seen_sha.add(info["sha256"])
        rows.append({"name": dst_name, "family": fam, **info})

    manifest = {
        "schema_version": 1,
        "panel_id": "dev_medium_3rival",
        "generated_utc": "2026-12-21",
        "offline_only": True,
        "zero_model_weights": True,
        "unit_count": len(rows),
        "family_count": len({r["family"] for r in rows}),
        "total_bytes": sum(r["bytes"] for r in rows),
        "workloads": rows,
    }
    (LAB_RIVALS / "dev_medium_3rival_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_desktop_perf() -> dict:
    out = FIXTURES / "dev_desktop_perf"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # 1. Real single file >= 64 MiB (duckdb_arm64: 69,886,944 B = 66.65 MiB)
    big_src = find_h("duckdb_arm64")
    big_info = copy_det(big_src, out / "large_single_file.bin")
    assert big_info["bytes"] >= 64 * 1024 * 1024

    # 2. Mixed desktop folder >= 64 MiB (ordinary_folder + additional distinct real files)
    lf = out / "large_folder"
    shutil.copytree(STARTER / "ordinary_folder", lf)
    seen_sha: Set[str] = {sha256_file(p) for p in lf.rglob("*") if p.is_file()}
    extra_entries: List[dict] = []
    # Add diverse real non-model files (<= 16 MiB each) until >= 72 MiB total
    target_bytes = 72 * 1024 * 1024
    cur_bytes = sum(p.stat().st_size for p in lf.rglob("*") if p.is_file())
    cands = []
    for v in range(1, 8):
        for p in sorted((HOLDOUT / f"holdout-v{v}-data").iterdir()):
            if not p.is_file() or p.suffix.lower() in BANNED_EXTS:
                continue
            if p.suffix.lower() not in {".csv", ".json", ".html", ".js", ".cpp", ".rs", ".wasm", ".sqlite", ".db", ".wav", ".bmp", ".tif", ".pdf", ".xlsx", ".log", ".po", ".txt", ".md", ".geojson"}:
                continue
            sz = p.stat().st_size
            if 20_000 <= sz <= 12_000_000:
                cands.append(p)
    # Deterministic spread across extensions/sizes
    cands.sort(key=lambda p: (p.suffix.lower(), p.stat().st_size, p.name))
    stride = max(1, len(cands) // 60)
    ordered = cands[::stride] + [p for p in cands if p not in cands[::stride]]
    for p in ordered:
        if cur_bytes >= target_bytes:
            break
        h = sha256_file(p)
        if h in seen_sha:
            continue
        sub = p.suffix.lower().lstrip(".") or "bin"
        dst = lf / "extra" / sub / p.name
        info = copy_det(p, dst)
        seen_sha.add(h)
        cur_bytes += info["bytes"]
        extra_entries.append({"path": dst.relative_to(lf).as_posix(), **info})

    all_lf = sorted(p for p in lf.rglob("*") if p.is_file())
    small_rels = [p.relative_to(lf).as_posix() for p in all_lf if p.stat().st_size <= 512 * 1024]
    assert len(small_rels) >= 30, f"Only {len(small_rels)} small files found!"
    n = len(small_rels)
    # 30 frozen queries: 10 from begin third, 10 from middle third, 10 from end third
    def pick_10(lo: int, hi: int) -> List[str]:
        span = small_rels[lo:hi]
        step = (len(span) - 1) / 9.0
        return [span[round(i * step)] for i in range(10)]
    t1, t2 = n // 3, (2 * n) // 3
    queries = {
        "seed": 20261221,
        "begin": pick_10(0, t1),
        "middle": pick_10(t1, t2),
        "end": pick_10(t2, n),
    }
    queries["all_30"] = queries["begin"] + queries["middle"] + queries["end"]
    assert len(set(queries["all_30"])) == 30
    (out / "random_member_queries.json").write_text(json.dumps(queries, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "panel_id": "dev_desktop_perf",
        "generated_utc": "2026-12-21",
        "offline_only": True,
        "zero_model_weights": True,
        "large_single_file": {"path": "large_single_file.bin", **big_info},
        "large_folder": {
            "path": "large_folder",
            "file_count": len(all_lf),
            "logical_bytes": cur_bytes,
            "logical_mib": round(cur_bytes / (1024 ** 2), 2),
            "small_member_pool_count": len(small_rels),
        },
        "random_member_queries_file": str(out / "random_member_queries.json"),
        "random_member_queries": queries,
    }
    (LAB_RIVALS / "dev_desktop_perf_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    m1 = build_medium_3rival()
    print(f"dev_medium_3rival: {m1['unit_count']} files, {m1['family_count']} families, {m1['total_bytes']:,} B ({m1['total_bytes']/1e6:.2f} MB)")
    m2 = build_desktop_perf()
    print(f"dev_desktop_perf : single={m2['large_single_file']['bytes']/1e6:.2f} MB, folder={m2['large_folder']['file_count']} files / {m2['large_folder']['logical_mib']} MiB, queries=30 (pool={m2['large_folder']['small_member_pool_count']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
