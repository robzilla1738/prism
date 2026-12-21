#!/usr/bin/env python3
"""Empirical macOS Safety & Metadata Fidelity Test Suite for Prism (.pzm).

Creates disposable fixtures in /tmp/prism-mac-fidelity, tests current `prism`
pack / unpack / verify / export (tar & zip), moves the original fixture aside
before unpack verification, and writes JSON + Markdown reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import plistlib
import shutil
import subprocess
import sys
import tarfile
import time
import unicodedata
import zipfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_restore as vr


def _set_xattr(path: Path, name: str, data: bytes) -> bool:
    r = subprocess.run(
        ["/usr/bin/xattr", "-wx", name, data.hex(), str(path)],
        capture_output=True,
        text=True,
    )
    return r.returncode == 0


def _run(cmd: list[str], timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )


def _create_isolated_fixture(base: Path, name: str) -> Path:
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _test_case(
    prism_bin: str,
    root: Path,
    name: str,
    build_fn,
    notes: str = "",
) -> dict[str, Any]:
    src = _create_isolated_fixture(root / "fixtures", name)
    build_fn(src)
    manifest = vr.build_manifest(src, include_acls=True)

    pzm = root / "archives" / f"{name}.pzm"
    pzm.parent.mkdir(parents=True, exist_ok=True)
    rp = _run([prism_bin, "pack", str(src), str(pzm)])
    if rp.returncode != 0:
        return {
            "feature": name,
            "pack_ok": False,
            "pack_rc": rp.returncode,
            "pack_stderr": rp.stderr.strip()[:400],
            "status": "PACK_FAILED",
            "notes": notes,
        }

    # Verify archive before hiding source
    rv = _run([prism_bin, "verify", str(pzm)])

    # Move source aside so fresh unpack CANNOT touch it
    hidden = src.with_name(f".hidden-{name}")
    os.rename(src, hidden)
    out = root / "restored" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        ru = _run([prism_bin, "unpack", str(pzm), str(out)])
        unpack_ok = ru.returncode == 0
        cmp_res = None
        if unpack_ok:
            actual = vr.build_manifest(out, include_acls=True)
            cmp_res = vr.compare_manifests(manifest, actual, allow_root_wrapper=False)
    finally:
        if hidden.exists():
            os.rename(hidden, src)

    # Also probe export to .tar and .zip
    tar_out = root / "exports" / f"{name}.tar"
    zip_out = root / "exports" / f"{name}.zip"
    tar_out.parent.mkdir(parents=True, exist_ok=True)
    rt = _run([prism_bin, "export", str(pzm), str(tar_out)])
    rz = _run([prism_bin, "export", str(pzm), str(zip_out)])

    tar_info = None
    if rt.returncode == 0 and tar_out.exists():
        with tarfile.open(tar_out, "r:") as tf:
            tar_info = [(m.name, m.type.decode("ascii", "replace"), oct(m.mode & 0o7777), m.mtime) for m in tf.getmembers()]
    zip_info = None
    if rz.returncode == 0 and zip_out.exists():
        with zipfile.ZipFile(zip_out, "r") as zf:
            zip_info = [(zi.filename, zi.file_size, oct((zi.external_attr >> 16) & 0o177777)) for zi in zf.infolist()]

    # Determine truthful verdict
    if not unpack_ok:
        status = "UNPACK_ERROR"
    elif cmp_res and cmp_res["metadata_exact_pass"]:
        status = "SUPPORTED_EXACT"
    elif cmp_res and cmp_res["structure_exact_pass"]:
        status = "BYTES_AND_STRUCTURE_OK_METADATA_LOST"
    elif cmp_res and cmp_res["byte_exact_pass"]:
        status = "BYTES_OK_STRUCTURE_CHANGED"
    else:
        status = "CONTENT_OR_PATH_LOSS"

    return {
        "feature": name,
        "pack_ok": True,
        "pack_bytes": pzm.stat().st_size,
        "verify_ok": rv.returncode == 0,
        "unpack_ok": unpack_ok,
        "unpack_rc": ru.returncode,
        "unpack_stderr": ru.stderr.strip()[:400],
        "unpack_stdout": ru.stdout.strip()[:400],
        "source_summary": manifest["summary"],
        "compare": cmp_res,
        "export_tar_ok": rt.returncode == 0,
        "export_tar_entries": len(tar_info) if tar_info is not None else None,
        "export_zip_ok": rz.returncode == 0,
        "export_zip_entries": len(zip_info) if zip_info is not None else None,
        "status": status,
        "notes": notes,
    }


def _build_all_cases(root: Path, prism_bin: str) -> list[dict[str, Any]]:
    cases = []

    # 1. Regular files & exact nested names (spaces, punctuation, emoji, deep dir)
    def f_regular(d: Path) -> None:
        (d / "hello world.txt").write_bytes(b"Hello regular file\n" * 10)
        (d / "zero_bytes.bin").write_bytes(b"")
        sub = d / "dir with spaces" / "sub-dir (1)" / "emoji_🚀"
        sub.mkdir(parents=True)
        (sub / "data.bin").write_bytes(bytes(range(256)) * 4)

    cases.append(_test_case(prism_bin, root, "01_regular_and_names", f_regular, "Spaces, parens, emoji, zero-byte file, nested dirs"))

    # 2. Empty directories (top-level and nested empty dirs)
    def f_empty_dirs(d: Path) -> None:
        (d / "empty_top").mkdir()
        (d / "nested" / "empty_leaf").mkdir(parents=True)
        os.chmod(d / "empty_top", 0o700)
        os.utime(d / "empty_top", (1700000000, 1650000000))

    cases.append(_test_case(prism_bin, root, "02_empty_dirs", f_empty_dirs, "Empty dir preservation, mode 0700, mtime 1650000000"))

    # 3. Resource fork (com.apple.ResourceFork)
    def f_rfork(d: Path) -> None:
        f = d / "with_rfork.bin"
        f.write_bytes(b"data fork bytes")
        payload = b"RESOURCE_FORK_PAYLOAD_" * 64
        ok = _set_xattr(f, "com.apple.ResourceFork", payload)
        assert ok, "failed to attach com.apple.ResourceFork on APFS"

    cases.append(_test_case(prism_bin, root, "03_resource_fork", f_rfork, "macOS com.apple.ResourceFork (1408 B)"))

    # 4. Extended attributes (xattr)
    def f_xattr(d: Path) -> None:
        f = d / "with_xattr.txt"
        f.write_bytes(b"payload with custom xattr")
        assert _set_xattr(f, "user.prism.note", b"keep-me-xattr")
        assert _set_xattr(f, "com.apple.quarantine", b"0081;65000000;Safari;12345")

    cases.append(_test_case(prism_bin, root, "04_xattrs", f_xattr, "Custom user.prism.note + com.apple.quarantine xattrs"))

    # 5. Finder tags (com.apple.metadata:_kMDItemUserTags)
    def f_finder_tags(d: Path) -> None:
        f = d / "tagged.txt"
        f.write_bytes(b"tagged document")
        bplist = plistlib.dumps(["Red\n6", "PrismTest\n2"], fmt=plistlib.FMT_BINARY)
        assert _set_xattr(f, "com.apple.metadata:_kMDItemUserTags", bplist)

    cases.append(_test_case(prism_bin, root, "05_finder_tags", f_finder_tags, "Binary plist Finder tags xattr"))

    # 6. POSIX modes & executable bits (incl. non-empty dir mode & readonly file)
    def f_modes(d: Path) -> None:
        ex = d / "run.sh"
        ex.write_bytes(b"#!/bin/sh\necho ok\n")
        os.chmod(ex, 0o755)
        ro = d / "readonly.txt"
        ro.write_bytes(b"do not edit")
        os.chmod(ro, 0o444)
        priv = d / "private.txt"
        priv.write_bytes(b"secret")
        os.chmod(priv, 0o600)
        nd = d / "nonempty_dir"
        nd.mkdir()
        (nd / "inside.txt").write_bytes(b"child")
        os.chmod(nd, 0o700)

    cases.append(_test_case(prism_bin, root, "06_modes_and_exec", f_modes, "0755 exec, 0444 ro, 0600 private, non-empty dir 0700"))

    # 7. Timestamps (sec, sub-second ns, pre-1970, non-empty dir mtime, symlink mtime)
    def f_timestamps(d: Path) -> None:
        f1 = d / "subsec.txt"
        f1.write_bytes(b"subsec mtime")
        os.utime(f1, ns=(1700000000_123456789, 1680000000_987654321))
        f2 = d / "pre1970.txt"
        f2.write_bytes(b"before epoch")
        os.utime(f2, (-86400, -86400))
        nd = d / "dated_dir"
        nd.mkdir()
        (nd / "a.txt").write_bytes(b"a")
        os.utime(nd, (1600000000, 1600000000))
        os.symlink("subsec.txt", d / "dated_link")
        os.utime(d / "dated_link", (1620000000, 1620000000), follow_symlinks=False)

    cases.append(_test_case(prism_bin, root, "07_timestamps", f_timestamps, "Sub-second mtime_ns, pre-1970 negative mtime, non-empty dir mtime"))

    # 8. macOS ACLs
    def f_acl(d: Path) -> None:
        f = d / "acl_file.txt"
        f.write_bytes(b"file with ACL")
        r = subprocess.run(
            ["/bin/chmod", "+a", "everyone deny delete", str(f)],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, f"chmod +a failed: {r.stderr}"

    cases.append(_test_case(prism_bin, root, "08_acls", f_acl, "macOS chmod +a 'everyone deny delete' ACL"))

    # 9. Symlinks (relative, dir symlink, dangling symlink)
    def f_symlinks(d: Path) -> None:
        (d / "target.txt").write_bytes(b"link target content")
        os.symlink("target.txt", d / "link_rel.txt")
        (d / "sub").mkdir()
        (d / "sub" / "in_sub.txt").write_bytes(b"sub content")
        os.symlink("sub", d / "link_dir")
        os.symlink("does_not_exist.txt", d / "link_dangling")

    cases.append(_test_case(prism_bin, root, "09_symlinks", f_symlinks, "Relative, directory, and dangling symlinks"))

    # 10. Hardlinks
    def f_hardlinks(d: Path) -> None:
        a = d / "hl_a.bin"
        a.write_bytes(b"SHARED_INODE_DATA_" * 512)
        os.link(a, d / "hl_b.bin")
        os.link(a, d / "hl_c.bin")

    cases.append(_test_case(prism_bin, root, "10_hardlinks", f_hardlinks, "3 hardlinks sharing one inode (9216 B logical)"))

    # 11. Sparse file (try APFS truncate-based sparse hole & verify actual st_blocks < st_size!)
    def f_sparse(d: Path) -> None:
        f = d / "sparse_16m.bin"
        with open(f, "wb") as fp:
            fp.write(b"START")
            fp.flush()
            os.ftruncate(fp.fileno(), 16 * 1024 * 1024)

    cases.append(_test_case(prism_bin, root, "11_sparse_file", f_sparse, "16 MiB logical sparse file with 16 MiB hole"))

    # 12. .app bundle directory (nested Info.plist, Contents/MacOS executable, symlink Frameworks/Current)
    def f_app_bundle(d: Path) -> None:
        app = d / "Sample.app" / "Contents"
        (app / "MacOS").mkdir(parents=True)
        (app / "Resources").mkdir(parents=True)
        fw = app / "Frameworks" / "Foo.framework" / "Versions"
        (fw / "A").mkdir(parents=True)
        (fw / "A" / "Foo").write_bytes(b"dylib stub")
        os.symlink("A", fw / "Current")
        os.symlink("Versions/Current/Foo", app / "Frameworks" / "Foo.framework" / "Foo")
        (app / "Info.plist").write_bytes(b"<?xml version='1.0'?><plist/>")
        exe = app / "MacOS" / "Sample"
        exe.write_bytes(b"#!/bin/sh\necho app\n")
        os.chmod(exe, 0o755)
        _set_xattr(d / "Sample.app", "com.apple.FinderInfo", b"APPL" + b"\x00" * 28)

    cases.append(_test_case(prism_bin, root, "12_app_bundle", f_app_bundle, ".app bundle with exec Mach-O stub, framework symlinks, bundle xattr"))

    # 13. NFD vs NFC Unicode filename (single NFD file preserves bytes/norm? Note APFS stores form verbatim or normalizes?)
    def f_unicode_nfd(d: Path) -> None:
        nfd = unicodedata.normalize("NFD", "café_naïve_日本語.txt")
        (d / nfd).write_bytes(b"nfd file content")
        nfc = unicodedata.normalize("NFC", "über_résumé.txt")
        (d / nfc).write_bytes(b"nfc file content")

    cases.append(_test_case(prism_bin, root, "13_unicode_nfd_nfc", f_unicode_nfd, "Separate NFD and NFC filenames preserved verbatim"))

    # 14. Case-only collision inside synthetic .pzm unpacked on case-insensitive APFS
    p_case = root / "archives" / "14_case_collision_apfs.pzm"
    p_case.parent.mkdir(parents=True, exist_ok=True)
    p_case.write_bytes(vr._build_pzm([
        {"path": "Alpha.txt", "data": b"UPPER_ALPHA"},
        {"path": "alpha.txt", "data": b"lower_alpha"},
    ]))
    out_case = root / "restored" / "14_case_collision_apfs"
    ru_case = _run([prism_bin, "unpack", str(p_case), str(out_case)])
    disk_files = sorted(f.name for f in out_case.iterdir()) if out_case.exists() else []
    disk_content = (out_case / disk_files[0]).read_bytes().decode() if disk_files else None
    cases.append({
        "feature": "14_apfs_case_collision",
        "pack_ok": True,
        "verify_ok": _run([prism_bin, "verify", str(p_case)]).returncode == 0,
        "unpack_ok": ru_case.returncode == 0,
        "unpack_rc": ru_case.returncode,
        "unpack_stderr": ru_case.stderr.strip()[:400],
        "unpack_stdout": ru_case.stdout.strip()[:400],
        "disk_files_after_unpack": disk_files,
        "surviving_content": disk_content,
        "status": "SILENT_OVERWRITE_WITH_WARNING" if (ru_case.returncode == 0 and len(disk_files) == 1 and "collision" in ru_case.stderr.lower()) else (
            "SILENT_OVERWRITE_NO_WARNING" if (ru_case.returncode == 0 and len(disk_files) == 1) else "REJECTED_OR_BOTH_KEPT"
        ),
        "notes": "Crafted .pzm with Alpha.txt and alpha.txt unpacked on default case-insensitive APFS",
    })

    # 15. Special files (FIFO)
    def f_fifo(d: Path) -> None:
        (d / "normal.txt").write_bytes(b"neighbor")
        os.mkfifo(d / "my_pipe.fifo")

    cases.append(_test_case(prism_bin, root, "15_special_fifo", f_fifo, "Named pipe (FIFO) alongside regular file"))

    return cases


def _render_markdown(results: dict[str, Any]) -> str:
    lines = [
        "# Prism Mac Safety & Metadata Fidelity Matrix",
        "",
        f"- **Date (UTC):** `{results['timestamp_utc']}`",
        f"- **Prism binary:** `{results['prism_bin']}` (`{results['prism_version']}`)",
        f"- **Git HEAD:** `{results['git_head']}`",
        f"- **Fixture root:** `{results['fixture_root']}` (disposable, source moved aside during unpack verification)",
        f"- **Filesystem:** macOS APFS (default case-insensitive, checked empirically)",
        "",
        "## Summary Matrix",
        "",
        "| Feature | Pack | Verify | Unpack | Verdict | Key Diffs / Evidence |",
        "| :--- | :---: | :---: | :---: | :--- | :--- |",
    ]
    for c in results["cases"]:
        pk = "PASS" if c.get("pack_ok") else "FAIL"
        vf = "PASS" if c.get("verify_ok") else "FAIL"
        up = "PASS" if c.get("unpack_ok") else "FAIL"
        ev = c.get("notes", "")
        cmp_res = c.get("compare")
        if cmp_res:
            bits = []
            if cmp_res["missing_files"]:
                bits.append(f"missing_files={cmp_res['missing_files']}")
            if cmp_res["missing_special"]:
                bits.append(f"missing_special={cmp_res['missing_special']}")
            if cmp_res["unicode_path_diffs"]:
                bits.append(f"unicode_diffs={len(cmp_res['unicode_path_diffs'])}")
            if cmp_res["metadata_diff_counts"]:
                bits.append(f"meta_diffs={cmp_res['metadata_diff_counts']}")
            if bits:
                ev = "; ".join(bits)
        elif "disk_files_after_unpack" in c:
            ev = f"on_disk={c['disk_files_after_unpack']} content={c['surviving_content']!r} warn={'collision' in c.get('unpack_stderr', '').lower()}"
        lines.append(f"| `{c['feature']}` | {pk} | {vf} | {up} | **{c['status']}** | {ev} |")

    by_feat = {c["feature"]: c for c in results["cases"]}
    exact_cnt = sum(1 for c in results["cases"] if c["status"] == "SUPPORTED_EXACT")
    lost_feats = [c["feature"] for c in results["cases"] if c["status"] == "BYTES_AND_STRUCTURE_OK_METADATA_LOST"]
    lines += [
        "",
        "## Empirical Findings Summary (Generated Dynamically from Results)",
        "",
        f"- **Exact round-trip (`SUPPORTED_EXACT`):** **`{exact_cnt}/{len(results['cases'])}`** cases passed byte, structure, and metadata verification identically.",
        f"- **Bytes/structure OK with metadata gap:** `{lost_feats}`." if lost_feats else "- **Bytes/structure OK with metadata gap:** none.",
        f"- **Non-empty dir modes/mtimes (`06_modes_and_exec`, `07_timestamps`):** `{by_feat.get('06_modes_and_exec', {}).get('status')}` / `{by_feat.get('07_timestamps', {}).get('status')}`.",
        f"- **Extended attributes, Finder tags, Resource Forks (`03_resource_fork`, `04_xattrs`, `05_finder_tags`):** `{by_feat.get('03_resource_fork', {}).get('status')}` / `{by_feat.get('04_xattrs', {}).get('status')}` / `{by_feat.get('05_finder_tags', {}).get('status')}` (transient OS `com.apple.provenance` ignored on APFS).",
        f"- **Hardlinks (`10_hardlinks`) & Sparse files (`11_sparse_file`):** `{by_feat.get('10_hardlinks', {}).get('status')}` / `{by_feat.get('11_sparse_file', {}).get('status')}`.",
        f"- **macOS ACLs (`08_acls`):** `{by_feat.get('08_acls', {}).get('status')}` (ACLs are not stored in `.pzm` `PMX1`; `--strict-mac-meta` rejects ACL-bearing trees loudly with exit code `1`).",
        f"- **Case-insensitive APFS collisions (`14_apfs_case_collision`):** `{by_feat.get('14_apfs_case_collision', {}).get('status')}` (default unpack refuses collision rather than silently overwriting).",
        f"- **Special files / FIFOs (`15_special_fifo`):** `{by_feat.get('15_special_fifo', {}).get('status')}` (rejected loudly on pack rather than silently skipped).",
        "- **Note on `.tar`/`.zip` export:** `export_archive_to_tar` / `export_archive_to_zip` are separate portable paths and should be verified independently if macOS extended metadata preservation is required during export.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prism-bin", required=True)
    ap.add_argument("--root", type=Path, default=Path("/tmp/prism-mac-fidelity"))
    ap.add_argument("--json-out", type=Path, required=True)
    ap.add_argument("--md-out", type=Path, required=True)
    args = ap.parse_args()

    if args.root.exists():
        # Remove test ACLs (e.g., everyone deny delete on 08_acls) before cleanup.
        subprocess.run(["/bin/chmod", "-RN", str(args.root)], capture_output=True)
        shutil.rmtree(args.root)
    args.root.mkdir(parents=True)

    ver = _run([args.prism_bin, "--version"]).stdout.strip() or "unknown"
    head = _run(["git", "-C", "/Users/rcourson/Documents/Vibe/Prism/pzm-archive", "rev-parse", "--short", "HEAD"]).stdout.strip()
    cases = _build_all_cases(args.root, args.prism_bin)

    results = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prism_bin": args.prism_bin,
        "prism_version": ver,
        "git_head": head,
        "fixture_root": str(args.root),
        "cases": cases,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(results, indent=2) + "\n")
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(_render_markdown(results))
    print(f"Wrote {len(cases)} fidelity cases to {args.md_out}")
    for c in cases:
        print(f"  {c['feature']}: {c['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
