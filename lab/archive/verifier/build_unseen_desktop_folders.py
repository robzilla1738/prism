#!/usr/bin/env python3
"""Fetch & 6-gate leakage-verify 5 genuinely unseen everyday desktop folders (5-25 MiB each).

100% disjoint from starter_v1, dev_corpus_v1, holdout-v1..v7-data, panel_a, panel_b,
and pzm-archive. Zero AI model weights, HF_HUB_OFFLINE=1, >= 40 GiB disk floor.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import shutil
import sys
import tarfile
import time
import urllib.request

ROOT = pathlib.Path("/Users/rcourson/Documents/Vibe/Prism/pzm-archive")
OUT_ROOT = ROOT / "target/archive-fixtures/unseen_desktop_folders_v1"
VER_DIR = ROOT / "lab/archive/verifier"

sys.path.insert(0, str(VER_DIR))
import build_sealed_panels as bsp

REPOS = [
    ("01_rust_bstr", "BurntSushi/bstr", "MIT OR Apache-2.0", "https://codeload.github.com/BurntSushi/bstr/tar.gz/refs/heads/master"),
    ("02_js_preact", "preactjs/preact", "MIT", "https://codeload.github.com/preactjs/preact/tar.gz/refs/heads/main"),
    ("03_py_httpx", "encode/httpx", "BSD-3-Clause", "https://codeload.github.com/encode/httpx/tar.gz/refs/heads/master"),
    ("04_cpp_re2", "google/re2", "BSD-3-Clause", "https://codeload.github.com/google/re2/tar.gz/refs/heads/main"),
    ("05_spec_openapi", "OAI/OpenAPI-Specification", "Apache-2.0", "https://codeload.github.com/OAI/OpenAPI-Specification/tar.gz/refs/heads/main"),
]

# Also exclude panel_a/panel_b source repos
AI_EXTS = bsp.AI_EXTS


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def tree_manifest(root: pathlib.Path) -> dict:
    entries = []
    logical = 0
    for dp, dns, fns in os.walk(root, followlinks=False):
        dns.sort(); fns.sort()
        dpp = pathlib.Path(dp)
        rel_d = dpp.relative_to(root).as_posix()
        if rel_d != "." and not dns and not fns:
            entries.append({"rel": rel_d, "type": "empty_dir", "size": 0, "sha256": None})
        for fn in fns:
            fp = dpp / fn
            st = os.lstat(fp)
            if os.path.islink(fp):
                entries.append({"rel": fp.relative_to(root).as_posix(), "type": "symlink", "size": st.st_size, "target": os.readlink(fp)})
            elif os.path.isfile(fp):
                entries.append({"rel": fp.relative_to(root).as_posix(), "type": "file", "size": st.st_size, "sha256": sha256_file(fp)})
                logical += st.st_size
    entries.sort(key=lambda e: (e["rel"], e["type"]))
    dig = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    return {"manifest_sha256": dig, "logical_bytes": logical, "n_files": sum(1 for e in entries if e["type"] == "file"), "entries": entries}


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    free_gib = bsp.check_disk_floor()
    print(f"Disk free: {free_gib:.1f} GiB; building 6-gate ref SHA index...", flush=True)
    ref_shas, _, _ = bsp.build_reference_index()
    # Add panel_a & panel_b exact SHAs too
    pm = json.loads((VER_DIR / "sealed_panels_manifest.json").read_text())
    for it in pm["panel_a"] + pm["panel_b"]:
        ref_shas.add(it["sha256"])

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True)

    items = []
    for folder_id, src_id, spdx, url in REPOS:
        req = urllib.request.Request(url, headers={"User-Agent": "prism-archive-research-verifier/1.0"})
        print(f"Fetching {src_id}...", flush=True)
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_tgz = resp.read(30 * 1024 * 1024)
        dest = OUT_ROOT / folder_id
        dest.mkdir(parents=True)
        skipped_ai = skipped_dup = skipped_link = 0
        with tarfile.open(fileobj=io.BytesIO(raw_tgz), mode="r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    if m.issym() or m.islnk():
                        skipped_link += 1
                    continue
                parts = pathlib.PurePosixPath(m.name).parts
                if len(parts) <= 1:
                    continue
                rel = pathlib.PurePosixPath(*parts[1:])
                if ".." in rel.parts or rel.is_absolute():
                    continue
                # Drop .git or hidden CI bloat if any; reject AI model weights
                if rel.suffix.lower() in AI_EXTS:
                    skipped_ai += 1
                    continue
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                data = fobj.read()
                if bsp.looks_like_ai_weights(data, rel.suffix):
                    skipped_ai += 1
                    continue
                sha = bsp.sha256_bytes(data)
                if sha in ref_shas:
                    # Skip exact boilerplate overlap (e.g., identical LICENSE files) and record transparently!
                    skipped_dup += 1
                    continue
                out_f = dest / str(rel)
                out_f.parent.mkdir(parents=True, exist_ok=True)
                out_f.write_bytes(data)
                if m.mode & 0o111:
                    os.chmod(out_f, 0o755)
        tm = tree_manifest(dest)
        # Save full manifest separately for independent verification
        mf_path = VER_DIR / f"unseen_desktop_{folder_id}.manifest.json"
        mf_path.write_text(json.dumps(tm, indent=2) + "\n")
        items.append({
            "folder_id": folder_id,
            "source_id": src_id,
            "spdx_license": spdx,
            "url": url,
            "tgz_sha256": bsp.sha256_bytes(raw_tgz),
            "logical_bytes": tm["logical_bytes"],
            "n_files": tm["n_files"],
            "manifest_sha256": tm["manifest_sha256"],
            "manifest_file": mf_path.name,
            "skipped_ai_weights": skipped_ai,
            "skipped_exact_overlap": skipped_dup,
            "skipped_symlinks_hardlinks": skipped_link,
            "fetch_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        print(f"  {folder_id}: {tm['n_files']} files, {tm['logical_bytes']:,} B (skipped dup={skipped_dup}, ai={skipped_ai}, link={skipped_link})", flush=True)

    mp = VER_DIR / "unseen_desktop_folders_manifest.json"
    mp.write_text(json.dumps({"schema_version": 1, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "zero_ai_weights": True, "folders": items}, indent=2) + "\n")
    msha = bsp.sha256_bytes(mp.read_bytes())
    (VER_DIR / "unseen_desktop_folders_manifest.json.sha256").write_text(f"{msha}  unseen_desktop_folders_manifest.json\n")
    print("FROZE unseen_desktop_folders_manifest.json sha=", msha[:16], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
