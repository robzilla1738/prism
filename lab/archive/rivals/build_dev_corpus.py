#!/usr/bin/env python3
"""Assemble the 5-scoreboard offline development corpus (dev_corpus_v1).

Strict rules:
- 100% offline (HF_HUB_OFFLINE=1), ZERO AI model weights, ZERO home crawling.
- Uses ONLY existing non-model files in pzm-review/target/holdout-v1..v7-data/,
  starter_v1, pzm-archive's own Git history (SB5), and clean synthetic fixtures.
- Writes corpus to gitignored pzm-archive/target/archive-fixtures/dev_corpus_v1/
  and manifest + overlap audit to lab/archive/rivals/dev_corpus_manifest.json.
"""

from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

PRISM_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism")
HOLDOUT_ROOT = PRISM_ROOT / "pzm-review" / "target"
PZM_ARCHIVE = PRISM_ROOT / "pzm-archive"
STARTER = PZM_ARCHIVE / "target" / "archive-fixtures" / "starter_v1"
OUT_ROOT = PZM_ARCHIVE / "target" / "archive-fixtures" / "dev_corpus_v1"
MANIFEST_OUT = PZM_ARCHIVE / "lab" / "archive" / "rivals" / "dev_corpus_manifest.json"

FIXED_MTIME = 1766304000
BANNED_EXTS = {".safetensors", ".gguf", ".pt", ".pth", ".onnx", ".ckpt"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_det(src: Path, dst: Path) -> dict:
    if src.suffix.lower() in BANNED_EXTS:
        raise ValueError(f"Refusing model-weight file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    os.chmod(dst, 0o644)
    os.utime(dst, (FIXED_MTIME, FIXED_MTIME))
    return {"bytes": dst.stat().st_size, "sha256": sha256_file(dst), "origin": str(src.relative_to(PRISM_ROOT))}


def write_det(dst: Path, data: bytes, origin: str) -> dict:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    os.chmod(dst, 0o644)
    os.utime(dst, (FIXED_MTIME, FIXED_MTIME))
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "origin": origin}


def csprng_bytes(length: int, seed: bytes) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < length:
        out.extend(hashlib.sha256(seed + ctr.to_bytes(8, "little")).digest())
        ctr += 1
    return bytes(out[:length])


def find_file(name: str) -> Path:
    matches = sorted(HOLDOUT_ROOT.glob(f"holdout-v*-data/{name}"))
    if not matches:
        raise FileNotFoundError(name)
    return matches[0]


def pick_matching(exts: List[str], min_b: int = 1000, max_b: int = 6_000_000, exclude_names: Set[str] | None = None,
                  exclude_prefixes: Tuple[str, ...] = (), limit: int = 8) -> List[Path]:
    excl = exclude_names or set()
    cands: List[Path] = []
    for v in range(1, 8):
        for p in sorted((HOLDOUT_ROOT / f"holdout-v{v}-data").iterdir()):
            if not p.is_file() or p.suffix.lower() in BANNED_EXTS:
                continue
            if p.suffix.lower() not in exts:
                continue
            if p.name in excl or p.name.startswith(exclude_prefixes):
                continue
            sz = p.stat().st_size
            if min_b <= sz <= max_b:
                cands.append(p)
    # Dedupe by filename & hash, spread evenly across sizes
    seen_name: Set[str] = set()
    uniq = []
    for p in cands:
        if p.name not in seen_name:
            seen_name.add(p.name)
            uniq.append(p)
    uniq.sort(key=lambda p: (p.stat().st_size, p.name))
    if len(uniq) <= limit:
        return uniq
    step = (len(uniq) - 1) / (limit - 1) if limit > 1 else 1
    return [uniq[round(i * step)] for i in range(limit)]


def shingles_64(data: bytes, max_bytes: int = 1_500_000) -> set[bytes]:
    if len(data) < 64:
        return set()
    if len(data) > max_bytes:
        step = max(64, (len(data) // (max_bytes // 64)) & ~63)
        return {hashlib.blake2b(data[i : i + 64], digest_size=8).digest() for i in range(0, len(data) - 63, step)}
    return {hashlib.blake2b(data[i : i + 64], digest_size=8).digest() for i in range(0, len(data) - 63, 64)}


def audit_folder_overlap(folder: Path, jaccard_thresh: float = 0.02) -> dict:
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    sha_map: Dict[str, str] = {}
    exact_dupes = []
    sh_map: Dict[str, set[bytes]] = {}
    for p in files:
        rel = p.relative_to(folder).as_posix()
        h = sha256_file(p)
        if h in sha_map:
            exact_dupes.append((rel, sha_map[h]))
        else:
            sha_map[h] = rel
        sh_map[rel] = shingles_64(p.read_bytes())
    near_pairs = []
    keys = sorted(sh_map.keys())
    for i in range(len(keys)):
        si = sh_map[keys[i]]
        if not si:
            continue
        for j in range(i + 1, len(keys)):
            sj = sh_map[keys[j]]
            if not sj:
                continue
            inter = len(si & sj)
            if inter:
                jacc = inter / len(si | sj)
                if jacc >= jaccard_thresh:
                    near_pairs.append((keys[i], keys[j], round(jacc, 4)))
    return {
        "files": len(files),
        "bytes": sum(p.stat().st_size for p in files),
        "exact_dupes": exact_dupes,
        "near_pairs_ge_0_02": near_pairs,
    }


def make_sb2_folder(folder: Path, candidates: List[Path], label_map: Dict[str, Path] | None = None,
                    max_jacc: float = 0.02) -> Tuple[List[dict], dict]:
    """Copy candidates into folder while greedily dropping any exact dupe or near-copy (>=max_jacc)."""
    folder.mkdir(parents=True, exist_ok=True)
    accepted: List[dict] = []
    accepted_sha: Set[str] = set()
    accepted_shingles: List[Tuple[str, set[bytes]]] = []
    items = [(f"{p.name}", p) for p in candidates] if label_map is None else list(label_map.items())
    for rel, p in items:
        h = sha256_file(p)
        if h in accepted_sha:
            continue
        sh = shingles_64(p.read_bytes())
        is_near = False
        if sh:
            for _, prev_sh in accepted_shingles:
                if not prev_sh:
                    continue
                inter = len(sh & prev_sh)
                if inter and (inter / len(sh | prev_sh)) >= max_jacc:
                    is_near = True
                    break
        if is_near:
            continue
        info = copy_det(p, folder / rel)
        info["path"] = rel
        accepted.append(info)
        accepted_sha.add(h)
        accepted_shingles.append((rel, sh))
    return accepted, audit_folder_overlap(folder, max_jacc)


def build_sqlite_snapshots(dst: Path) -> List[dict]:
    """Build 4 deterministic edited snapshots of a realistic SQLite + JSON + CSV project."""
    entries = []
    rng = np.random.default_rng(202612)
    rows = [(i, f"item_{i:05d}", f"region_{i%12}", round(float(rng.uniform(10.0, 9999.0)), 2), int(rng.integers(1, 500))) for i in range(1, 4001)]
    for snap in range(1, 5):
        sdir = dst / f"snap_v{snap}"
        sdir.mkdir(parents=True, exist_ok=True)
        # Apply small realistic daily edits (~3% of rows updated + 100 rows appended)
        if snap > 1:
            for idx in rng.choice(len(rows), size=120, replace=False):
                rid, name, reg, val, qty = rows[idx]
                rows[idx] = (rid, name, reg, round(val + float(rng.normal(0, 5.0)), 2), max(1, qty + int(rng.integers(-5, 6))))
            base = len(rows) + 1
            for k in range(100):
                i = base + k
                rows.append((i, f"item_{i:05d}", f"region_{i%12}", round(float(rng.uniform(10.0, 9999.0)), 2), int(rng.integers(1, 500))))
        db_p = sdir / "inventory.sqlite"
        if db_p.exists():
            db_p.unlink()
        con = sqlite3.connect(str(db_p))
        con.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, region TEXT, price REAL, qty INTEGER)")
        con.executemany("INSERT INTO items VALUES (?,?,?,?,?)", rows)
        con.execute("CREATE INDEX idx_region ON items(region)")
        con.commit()
        con.close()
        os.utime(db_p, (FIXED_MTIME + snap * 86400, FIXED_MTIME + snap * 86400))
        entries.append({"path": f"snap_v{snap}/inventory.sqlite", "bytes": db_p.stat().st_size, "sha256": sha256_file(db_p), "origin": f"synthetic_sqlite_snapshot_v{snap}"})
        j_data = json.dumps([{"id": r[0], "name": r[1], "region": r[2], "price": r[3], "qty": r[4]} for r in rows], separators=(",", ":")).encode("utf-8")
        entries.append({"path": f"snap_v{snap}/export.json", **write_det(sdir / "export.json", j_data, f"synthetic_json_snapshot_v{snap}")})
        c_lines = ["id,name,region,price,qty"] + [f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]}" for r in rows]
        entries.append({"path": f"snap_v{snap}/export.csv", **write_det(sdir / "export.csv", ("\n".join(c_lines) + "\n").encode("utf-8"), f"synthetic_csv_snapshot_v{snap}")})
    return entries


def main() -> int:
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "schema_version": 1,
        "corpus_id": "dev_corpus_v1",
        "generated_utc": "2026-12-21",
        "offline_only": True,
        "zero_model_weights": True,
        "scoreboards": {},
    }

    # --- SB1: Single masked files (zero neighbors, extensions stripped) ---
    sb1_dir = OUT_ROOT / "sb1_single_files"
    sb1_specs = [
        ("f01_elf_x64.bin", "jq_linux_amd64"),
        ("f02_macho_arm64.bin", "rg_arm64_macos"),
        ("f03_wasm.bin", "sqljs.wasm"),
        ("f04_npy_f64_hog.bin", "skimg_astronaut_GRAY_hog_L1.npy"),
        ("f05_idx3_u8_imgs.bin", "fmnist_t10k_images.idx3"),
        ("f06_sqlite.bin", "chinook_sqlite.sqlite"),
        ("f07_html_doc.bin", "sqlite_lang_select.html"),
        ("f08_csv_table.bin", "seaborn_diamonds.csv"),
        ("f09_json_api.bin", "k8s_v131_swagger.json"),
        ("f10_log.bin", "loghub_hdfs_2k.log"),
        ("f11_wav_noise.bin", "mssnsd_noise_aircond8.wav"),
        ("f12_bmp_24.bin", "oiio_gracehopper.bmp"),
        ("f13_pdf_spec.bin", "nist_fips_197.pdf"),
        ("f14_orc_uncomp.bin", "orc_demo11_none.orc"),
        ("f15_prose_en.bin", "pg2701_moby_dick.txt"),
    ]
    sb1_entries = []
    for out_name, hname in sb1_specs:
        p = find_file(hname)
        info = copy_det(p, sb1_dir / out_name)
        info["path"] = out_name
        sb1_entries.append(info)
    # Add an explicit incompressible single-file control
    c1 = csprng_bytes(1024 * 1024, b"dev_corpus_v1_sb1_csprng")
    sb1_entries.append({"path": "f16_control_csprng.bin", **write_det(sb1_dir / "f16_control_csprng.bin", c1, "synthetic_csprng:1MiB")})
    manifest["scoreboards"]["sb1_single_files"] = {"files": sb1_entries, "total_bytes": sum(e["bytes"] for e in sb1_entries)}
    print(f"SB1: {len(sb1_entries)} files, {sum(e['bytes'] for e in sb1_entries)/1e6:.2f} MB")

    # --- SB2: 10 Ordinary Unrelated Folders (exact & >=2% 64B Jaccard controlled!) ---
    sb2_root = OUT_ROOT / "sb2_ordinary_folders"
    sb2_meta = {}
    # 01: exact copy of starter_v1/ordinary_folder
    f01 = sb2_root / "01_starter_ordinary"
    shutil.copytree(STARTER / "ordinary_folder", f01)
    sb2_meta["01_starter_ordinary"] = audit_folder_overlap(f01, 0.02)

    starter_used = {e["origin"].split("/")[-1] for e in json.loads((STARTER / "manifest.json").read_text())["files"]["ordinary_folder"] if "holdout-v" in e["origin"]}

    specs_sb2 = [
        ("02_rust_go_cpp_systems", [".rs", ".go", ".cpp", ".h"], 2000, 500_000, ("ch_",), 16),
        ("03_web_frontend_bundle", [".js", ".mjs", ".ts", ".css", ".html"], 5000, 600_000, (), 18),
        ("04_tabular_analytics", [".csv", ".parquet", ".orc", ".db"], 5000, 2_000_000, ("usgs_eq_", "fpq_0000"), 14),
        ("05_geospatial_gis", [".geojson", ".gpkg", ".shp"], 2000, 3_000_000, (), 10),
        ("06_json_api_schemas", [".json", ".jsonl", ".po"], 5000, 1_500_000, ("adyen_AccountService-v4",), 14),
        ("07_logs_and_prose", [".log", ".txt", ".md"], 5000, 800_000, ("fastapi_es_", "fastapi_fr_", "fastapi_pt_", "fastapi_de_"), 14),
        ("08_imaging_scientific", [".bmp", ".tif", ".tga", ".fits", ".dcm"], 2000, 800_000, ("imazen_v5", "oiio_g0", "pillow_16bit.MM", "dicom_JLSL_RGB_ILV1", "dicom_JLSL_RGB_ILV2"), 16),
        ("09_audio_samples", [".wav", ".flac"], 50_000, 2_500_000, ("torchaudio_sox_",), 10),
        ("10_mixed_office_docs", [".xlsx", ".docx", ".pdf", ".csv", ".md", ".html"], 10_000, 1_500_000, ("closedxml_pivot", "closedxml_print_titles"), 10),
    ]
    for name, exts, mn, mx, excl_pfx, lim in specs_sb2:
        cands = pick_matching(exts, mn, mx, exclude_names=starter_used, exclude_prefixes=excl_pfx, limit=lim)
        _, aud = make_sb2_folder(sb2_root / name, cands, max_jacc=0.02)
        sb2_meta[name] = aud
        print(f"SB2 {name:24s}: {aud['files']:2d} files, {aud['bytes']/1e6:5.2f} MB, exact_dupes={len(aud['exact_dupes'])}, near>=2%={len(aud['near_pairs_ge_0_02'])}")
    manifest["scoreboards"]["sb2_ordinary_folders"] = sb2_meta

    # --- SB3: Natural collections (organic duplication & near-copies intentionally preserved) ---
    sb3_root = OUT_ROOT / "sb3_natural_collections"
    sb3_meta = {}
    c1_dir = sb3_root / "01_project_workspace"
    ws_files = [
        ("vendor/echarts.min.js", "echarts.min.js"),
        ("vendor_copy/echarts.min.js", "echarts.min.js"),
        ("docs/LICENSE.html", "apache_license_2.html"),
        ("packages/a/LICENSE.html", "apache_license_2.html"),
        ("data/eq_2024_06.csv", "usgs_eq_2024_06.csv"),
        ("data/eq_2025_01.csv", "usgs_eq_2025_01.csv"),
        ("assets/banner_v4.bmp", "imazen_v4_24bit.bmp"),
        ("assets/banner_v5.bmp", "imazen_v5_24bit.bmp"),
        ("sheets/pivot.xlsx", "closedxml_pivot.xlsx"),
        ("sheets/print_titles.xlsx", "closedxml_print_titles.xlsx"),
        ("api/AccountService-v3.json", "adyen_AccountService-v3.json"),
        ("api/AccountService-v4.json", "adyen_AccountService-v4.json"),
        ("docs/docx_a.docx", "docx_having_images.docx"),
        ("docs/docx_b.docx", "docx_inline_shape.docx"),
    ]
    for rel, hname in ws_files:
        copy_det(find_file(hname), c1_dir / rel)
    sb3_meta["01_project_workspace"] = audit_folder_overlap(c1_dir, 0.02)

    c2_dir = sb3_root / "02_data_science_scratch"
    ds_files = [
        "librosa_core-istft-015.mat", "librosa_core-istft-016.mat",
        "skimg_astronaut_GRAY_hog_L1.npy", "skimg_astronaut_GRAY_hog_L2-Hys.npy",
        "npy_1_msa_t__2QKEE_11.npy", "npy_2_msa_t__2QKEE_41.npy", "npy_3_msa_t__2QKEE_21.npy",
        "prmsl_2000.nc", "prmsl_2002.nc",
    ]
    for hname in ds_files:
        copy_det(find_file(hname), c2_dir / hname)
    sb3_meta["02_data_science_scratch"] = audit_folder_overlap(c2_dir, 0.02)
    manifest["scoreboards"]["sb3_natural_collections"] = sb3_meta
    print(f"SB3: workspace={sb3_meta['01_project_workspace']['bytes']/1e6:.2f} MB (dupes={len(sb3_meta['01_project_workspace']['exact_dupes'])}), ds_scratch={sb3_meta['02_data_science_scratch']['bytes']/1e6:.2f} MB")

    # --- SB4: Hard already-compressed, nested containers, encrypted/CSPRNG ---
    sb4_root = OUT_ROOT / "sb4_hard_compressed_nested"
    sb4_meta = {}
    shutil.copytree(STARTER / "already_compressed", sb4_root / "01_starter_already_compressed")
    sb4_meta["01_starter_already_compressed"] = {"files": 30, "bytes": sum(p.stat().st_size for p in (sb4_root / "01_starter_already_compressed").rglob("*") if p.is_file())}

    p_dir = sb4_root / "02_nested_pdfs_ooxml"
    for hname in ["exceljs_huge.xlsx", "pdflib_linearized.pdf", "pdfjs_plans.pdf", "us_hdoc_110_50.pdf", "pdfminer_f1040nr.pdf", "pdfminer_i1040nr.pdf", "pdfbox_2333.pdf", "pdfbox_5784.pdf"]:
        copy_det(find_file(hname), p_dir / hname)
    sb4_meta["02_nested_pdfs_ooxml"] = {"files": 8, "bytes": sum(p.stat().st_size for p in p_dir.rglob("*") if p.is_file())}

    z_dir = sb4_root / "03_archives_gz_zip"
    for hname in ["gitleaks_darwin_arm64.tar.gz", "yazi_x64_archive.zip", "difft_x64_archive.tar.gz"]:
        copy_det(find_file(hname), z_dir / hname)
    sb4_meta["03_archives_gz_zip"] = {"files": 3, "bytes": sum(p.stat().st_size for p in z_dir.rglob("*") if p.is_file())}

    e_dir = sb4_root / "04_incompressible_encrypted"
    write_det(e_dir / "control_csprng_1mb.bin", csprng_bytes(1 << 20, b"dev_sb4_csprng_1mb"), "synthetic_csprng:1MiB")
    write_det(e_dir / "control_csprng_4mb.bin", csprng_bytes(4 << 20, b"dev_sb4_csprng_4mb"), "synthetic_csprng:4MiB")
    import zlib
    write_det(e_dir / "zlib_wrapped_csprng.zz", zlib.compress(csprng_bytes(1 << 20, b"dev_sb4_zlib_csprng"), 9), "synthetic_zlib9_of_csprng:1MiB")
    write_det(e_dir / "mock_encrypted_container.age", b"age-encryption.org/v1\n-> X25519 synthetic\n---\n" + csprng_bytes(2 << 20, b"dev_sb4_mock_age"), "synthetic_mock_encrypted_2MiB")
    sb4_meta["04_incompressible_encrypted"] = {"files": 4, "bytes": sum(p.stat().st_size for p in e_dir.rglob("*") if p.is_file())}
    manifest["scoreboards"]["sb4_hard_compressed_nested"] = sb4_meta
    print(f"SB4 total: {sum(v['bytes'] for v in sb4_meta.values())/1e6:.2f} MB")

    # --- SB5: Historical versions & snapshots ---
    sb5_root = OUT_ROOT / "sb5_versions_snapshots"
    sb5_meta = {}
    # 5A: Real pzm-archive multi-commit snapshots (crates/prism-archive + docs + Cargo.toml across 6 tags)
    hist_dir = sb5_root / "01_repo_history"
    refs = ["phase8-checkpoint", "phase9-checkpoint", "phase10-checkpoint", "phase11-checkpoint", "phase12-checkpoint", "HEAD"]
    hist_snaps = {}
    for idx, ref in enumerate(refs, 1):
        sdir = hist_dir / f"v{idx}_{ref}"
        sdir.mkdir(parents=True, exist_ok=True)
        raw_tar = subprocess.run(["git", "-C", str(PZM_ARCHIVE), "archive", "--format=tar", ref, "Cargo.toml", "crates/prism-archive", "README.md", "SPEC.md"], check=True, capture_output=True).stdout
        subprocess.run(["tar", "-xf", "-", "-C", str(sdir)], input=raw_tar, check=True)
        hist_snaps[f"v{idx}_{ref}"] = {"files": sum(1 for p in sdir.rglob("*") if p.is_file()), "bytes": sum(p.stat().st_size for p in sdir.rglob("*") if p.is_file())}
    sb5_meta["01_repo_history"] = {"snapshots": hist_snaps, "total_bytes": sum(v["bytes"] for v in hist_snaps.values())}

    # 5B: Synthetic edited SQLite/JSON/CSV daily snapshots
    syn_dir = sb5_root / "02_sqlite_json_csv_snapshots"
    syn_entries = build_sqlite_snapshots(syn_dir)
    sb5_meta["02_sqlite_json_csv_snapshots"] = {"files": len(syn_entries), "total_bytes": sum(e["bytes"] for e in syn_entries)}

    # 5C: Real versioned & cross-arch pairs (strictly isolated in SB5!)
    pairs_dir = sb5_root / "03_versioned_and_cross_arch_pairs"
    for hname in ["zoxide_arm64", "zoxide_x86_64", "sd_arm64", "sd_x86_64", "empdb_load_salary1.sql", "empdb_load_salary2.sql", "usgs_eq_2024_06.csv", "usgs_eq_2025_01.csv", "adyen_AccountService-v3.json", "adyen_AccountService-v4.json"]:
        copy_det(find_file(hname), pairs_dir / hname)
    sb5_meta["03_versioned_and_cross_arch_pairs"] = {"files": 10, "total_bytes": sum(p.stat().st_size for p in pairs_dir.rglob("*") if p.is_file())}
    manifest["scoreboards"]["sb5_versions_snapshots"] = sb5_meta
    print(f"SB5: repo_hist={sb5_meta['01_repo_history']['total_bytes']/1e6:.2f} MB, db_snaps={sb5_meta['02_sqlite_json_csv_snapshots']['total_bytes']/1e6:.2f} MB, pairs={sb5_meta['03_versioned_and_cross_arch_pairs']['total_bytes']/1e6:.2f} MB")

    total_bytes = sum(p.stat().st_size for p in OUT_ROOT.rglob("*") if p.is_file())
    total_files = sum(1 for p in OUT_ROOT.rglob("*") if p.is_file())
    manifest["totals"] = {"files": total_files, "logical_bytes": total_bytes, "logical_mb": round(total_bytes / 1e6, 2)}
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"TOTAL dev_corpus_v1: {total_files} files, {total_bytes:,} B ({total_bytes/1e6:.2f} MB) -> {MANIFEST_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
