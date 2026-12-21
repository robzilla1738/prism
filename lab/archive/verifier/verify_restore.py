#!/usr/bin/env python3
"""Independent fresh-process restore verifier & adversarial .pzm harness.

Manifests capture cryptographic content hashes and full POSIX/macOS metadata
without mutating the source tree. Extraction runs in a fresh subprocess and
is compared strictly against the frozen manifest JSON.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import errno
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
import zlib
from pathlib import Path
from typing import Any

# macOS / POSIX libc xattr bindings (always NOFOLLOW so symlinks inspect themselves).
_LIBC = None
if sys.platform == "darwin":
    _LIBC = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    _LIBC.listxattr.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
    _LIBC.listxattr.restype = ctypes.c_ssize_t
    _LIBC.getxattr.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_int,
    ]
    _LIBC.getxattr.restype = ctypes.c_ssize_t
_XATTR_NOFOLLOW = 0x0001


def _path_key(raw: str) -> str:
    return raw


def _encode_path_info(rel_bytes: bytes) -> dict[str, Any]:
    try:
        text = rel_bytes.decode("utf-8", errors="strict")
        utf8_valid = True
    except UnicodeDecodeError:
        text = rel_bytes.decode("utf-8", errors="surrogateescape")
        utf8_valid = False
    nfc = unicodedata.normalize("NFC", text) if utf8_valid else None
    nfd = unicodedata.normalize("NFD", text) if utf8_valid else None
    return {
        "rel_hex": rel_bytes.hex(),
        "rel": text,
        "utf8_valid": utf8_valid,
        "is_nfc": (text == nfc) if utf8_valid else None,
        "is_nfd": (text == nfd) if utf8_valid else None,
        "nfc": nfc,
        "casefold": text.casefold() if utf8_valid else None,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _list_xattrs_nofollow(path: bytes) -> dict[str, str]:
    """Return {xattr_name: sha256_hex:byte_len} without following symlinks."""
    out: dict[str, str] = {}
    if _LIBC is not None:
        sz = _LIBC.listxattr(path, None, 0, _XATTR_NOFOLLOW)
        if sz <= 0:
            return out
        buf = ctypes.create_string_buffer(sz)
        n = _LIBC.listxattr(path, buf, sz, _XATTR_NOFOLLOW)
        if n <= 0:
            return out
        names = [x for x in buf.raw[:n].split(b"\x00") if x]
        for name in sorted(names):
            vsz = _LIBC.getxattr(path, name, None, 0, 0, _XATTR_NOFOLLOW)
            if vsz < 0:
                out[name.decode("utf-8", "surrogateescape")] = f"err:{ctypes.get_errno()}"
                continue
            vbuf = ctypes.create_string_buffer(max(vsz, 1))
            got = _LIBC.getxattr(path, name, vbuf, vsz, 0, _XATTR_NOFOLLOW)
            if got < 0:
                out[name.decode("utf-8", "surrogateescape")] = f"err:{ctypes.get_errno()}"
                continue
            data = vbuf.raw[:got]
            out[name.decode("utf-8", "surrogateescape")] = f"{hashlib.sha256(data).hexdigest()}:{got}"
        return out
    if hasattr(os, "listxattr"):
        for name in sorted(os.listxattr(path, follow_symlinks=False)):
            data = os.getxattr(path, name, follow_symlinks=False)
            out[name] = f"{hashlib.sha256(data).hexdigest()}:{len(data)}"
    return out


def _get_acl_text(path: Path) -> str | None:
    if sys.platform != "darwin":
        return None
    try:
        res = subprocess.run(
            ["/bin/ls", "-ldebO", "--", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            return None
        lines = res.stdout.splitlines()
        acl_lines = [ln.strip() for ln in lines[1:] if re.match(r"^\s*\d+:\s", ln)]
        return "\n".join(acl_lines) if acl_lines else None
    except OSError:
        return None


def _file_kind(mode: int) -> str:
    fmt = stat.S_IFMT(mode)
    if fmt == stat.S_IFREG:
        return "file"
    if fmt == stat.S_IFDIR:
        return "dir"
    if fmt == stat.S_IFLNK:
        return "symlink"
    if fmt == stat.S_IFIFO:
        return "fifo"
    if fmt == stat.S_IFSOCK:
        return "socket"
    if fmt == stat.S_IFBLK:
        return "block"
    if fmt == stat.S_IFCHR:
        return "char"
    return f"other:{oct(fmt)}"


def build_manifest(root: Path, include_acls: bool = True) -> dict[str, Any]:
    if not root.exists() and not root.is_symlink():
        raise FileNotFoundError(f"source path does not exist: {root}")

    is_single = not root.is_dir() or root.is_symlink()
    root_abs = os.path.abspath(os.fsencode(root))
    entries: dict[str, dict[str, Any]] = {}
    hardlink_inodes: dict[tuple[int, int], list[str]] = {}
    unicode_nfc_map: dict[str, list[str]] = {}
    casefold_map: dict[str, list[str]] = {}

    def record(full_b: bytes, rel_b: bytes) -> None:
        st = os.lstat(full_b)
        info = _encode_path_info(rel_b)
        key = info["rel"]
        kind = _file_kind(st.st_mode)
        alloc_bytes = st.st_blocks * 512 if hasattr(st, "st_blocks") else None
        is_sparse = (kind == "file" and alloc_bytes is not None and alloc_bytes < st.st_size)
        xattrs = _list_xattrs_nofollow(full_b)
        acl = _get_acl_text(Path(os.fsdecode(full_b))) if include_acls else None
        bsd_flags = getattr(st, "st_flags", 0)

        entry: dict[str, Any] = {
            **info,
            "kind": kind,
            "mode_full": st.st_mode,
            "mode_oct": oct(stat.S_IMODE(st.st_mode)),
            "size": st.st_size if kind in ("file", "symlink") else 0,
            "alloc_bytes": alloc_bytes,
            "is_sparse": is_sparse,
            "mtime_sec": int(st.st_mtime),
            "mtime_ns": int(st.st_mtime_ns),
            "nlink": st.st_nlink,
            "bsd_flags": bsd_flags,
            "xattrs": xattrs,
            "has_resource_fork": "com.apple.ResourceFork" in xattrs,
            "has_finder_tags": "com.apple.metadata:_kMDItemUserTags" in xattrs,
            "acl": acl,
        }
        if kind == "file":
            entry["sha256"] = _sha256_file(Path(os.fsdecode(full_b)))
            if st.st_nlink > 1:
                hardlink_inodes.setdefault((st.st_dev, st.st_ino), []).append(key)
        elif kind == "symlink":
            tgt_b = os.readlink(full_b)
            entry["symlink_target_hex"] = tgt_b.hex()
            entry["symlink_target"] = tgt_b.decode("utf-8", "surrogateescape")
        elif kind == "dir":
            try:
                entry["is_empty"] = len(os.listdir(full_b)) == 0
            except OSError:
                entry["is_empty"] = None

        entries[key] = entry
        if info["nfc"] is not None:
            unicode_nfc_map.setdefault(info["nfc"], []).append(key)
        if info["casefold"] is not None:
            casefold_map.setdefault(info["casefold"], []).append(key)

    if is_single:
        record(root_abs, os.path.basename(root_abs))
    else:
        for dirpath_b, dirnames_b, filenames_b in os.walk(root_abs, followlinks=False):
            dirnames_b.sort()
            filenames_b.sort()
            for name_b in dirnames_b:
                full_b = os.path.join(dirpath_b, name_b)
                rel_b = os.path.relpath(full_b, root_abs)
                record(full_b, rel_b)
            for name_b in filenames_b:
                full_b = os.path.join(dirpath_b, name_b)
                rel_b = os.path.relpath(full_b, root_abs)
                record(full_b, rel_b)

    hardlink_groups = [sorted(v) for v in hardlink_inodes.values() if len(v) > 1]
    hardlink_groups.sort()
    unicode_collisions = [sorted(v) for v in unicode_nfc_map.values() if len(v) > 1]
    case_collisions = [sorted(v) for v in casefold_map.values() if len(v) > 1]

    # Normalize entries dict by key for deterministic canonical JSON.
    ordered_entries = {k: entries[k] for k in sorted(entries)}
    reg_files = [e for e in ordered_entries.values() if e["kind"] == "file"]
    canonical_digest_h = hashlib.sha256()
    for e in reg_files:
        canonical_digest_h.update(bytes.fromhex(e["rel_hex"]))
        canonical_digest_h.update(b"\x00")
        canonical_digest_h.update(str(e["size"]).encode("ascii"))
        canonical_digest_h.update(b"\x00")
        canonical_digest_h.update(e["sha256"].encode("ascii"))
        canonical_digest_h.update(b"\n")

    return {
        "schema_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_root_name": os.path.basename(root_abs).decode("utf-8", "surrogateescape"),
        "is_single_file": is_single,
        "platform": sys.platform,
        "summary": {
            "total_entries": len(ordered_entries),
            "regular_files": len(reg_files),
            "regular_bytes": sum(e["size"] for e in reg_files),
            "empty_dirs": sum(1 for e in ordered_entries.values() if e["kind"] == "dir" and e.get("is_empty")),
            "non_empty_dirs": sum(1 for e in ordered_entries.values() if e["kind"] == "dir" and not e.get("is_empty")),
            "symlinks": sum(1 for e in ordered_entries.values() if e["kind"] == "symlink"),
            "special_files": sum(1 for e in ordered_entries.values() if e["kind"] not in ("file", "dir", "symlink")),
            "hardlink_groups": len(hardlink_groups),
            "xattr_entries": sum(1 for e in ordered_entries.values() if e["xattrs"]),
            "resource_fork_entries": sum(1 for e in ordered_entries.values() if e["has_resource_fork"]),
            "finder_tag_entries": sum(1 for e in ordered_entries.values() if e["has_finder_tags"]),
            "acl_entries": sum(1 for e in ordered_entries.values() if e["acl"]),
            "sparse_files": sum(1 for e in ordered_entries.values() if e["is_sparse"]),
            "nfd_entries": sum(1 for e in ordered_entries.values() if e["is_nfd"] and not e["is_nfc"]),
            "unicode_collisions": len(unicode_collisions),
            "case_collisions": len(case_collisions),
            "content_tree_sha256": canonical_digest_h.hexdigest(),
        },
        "hardlink_groups": hardlink_groups,
        "unicode_collisions": unicode_collisions,
        "case_collisions": case_collisions,
        "entries": ordered_entries,
    }


def _strip_single_wrapper(manifest: dict[str, Any], restored_entries: dict[str, Any]) -> dict[str, Any]:
    """If an archiver unpacked `foo/` as `restored/foo/...` or single file, unwrap once."""
    if manifest["is_single_file"]:
        return restored_entries
    src_name = manifest["source_root_name"]
    prefix = src_name + "/"
    if src_name in restored_entries and all(
        k == src_name or k.startswith(prefix) for k in restored_entries
    ):
        unwrapped = {}
        for k, v in restored_entries.items():
            if k == src_name:
                continue
            nk = k[len(prefix):]
            nv = dict(v)
            nv["rel"] = nk
            unwrapped[nk] = nv
        return unwrapped
    return restored_entries


def compare_manifests(
    expected: dict[str, Any],
    actual: dict[str, Any],
    allow_root_wrapper: bool = False,
) -> dict[str, Any]:
    exp_e = expected["entries"]
    act_e = actual["entries"]
    unwrapped = False
    if allow_root_wrapper and set(exp_e.keys()) != set(act_e.keys()):
        cand = _strip_single_wrapper(expected, act_e)
        if cand is not act_e:
            act_e = cand
            unwrapped = True

    # Build NFC fallback lookup solely for diagnostic reporting (never hides mismatch!).
    act_by_nfc: dict[str, list[str]] = {}
    for k, v in act_e.items():
        if v.get("nfc") is not None:
            act_by_nfc.setdefault(v["nfc"], []).append(k)

    missing_files: list[str] = []
    extra_files: list[str] = []
    missing_dirs: list[str] = []
    extra_dirs: list[str] = []
    missing_symlinks: list[str] = []
    extra_symlinks: list[str] = []
    missing_special: list[str] = []
    type_mismatches: list[dict[str, Any]] = []
    content_mismatches: list[dict[str, Any]] = []
    symlink_target_mismatches: list[dict[str, Any]] = []
    unicode_path_diffs: list[dict[str, Any]] = []
    metadata_diffs: list[dict[str, Any]] = []

    def add_meta(category: str, path: str, want: Any, got: Any) -> None:
        metadata_diffs.append({"category": category, "path": path, "expected": want, "actual": got})

    all_keys = sorted(set(exp_e.keys()) | set(act_e.keys()))
    for k in all_keys:
        e = exp_e.get(k)
        a = act_e.get(k)
        if e is not None and a is None:
            # Diagnose NFC/NFD rename vs true absence.
            nfc_hits = act_by_nfc.get(e["nfc"], []) if e.get("nfc") is not None else []
            if nfc_hits:
                unicode_path_diffs.append(
                    {"expected": k, "expected_hex": e["rel_hex"], "actual_candidates": nfc_hits}
                )
            if e["kind"] == "file":
                missing_files.append(k)
            elif e["kind"] == "dir":
                missing_dirs.append(k)
            elif e["kind"] == "symlink":
                missing_symlinks.append(k)
            else:
                missing_special.append(k)
            continue
        if e is None and a is not None:
            if a["kind"] == "file":
                extra_files.append(k)
            elif a["kind"] == "dir":
                extra_dirs.append(k)
            elif a["kind"] == "symlink":
                extra_symlinks.append(k)
            continue

        assert e is not None and a is not None
        if e["kind"] != a["kind"]:
            type_mismatches.append({"path": k, "expected": e["kind"], "actual": a["kind"]})
            continue

        if e["rel_hex"] != a["rel_hex"]:
            unicode_path_diffs.append(
                {"expected": k, "expected_hex": e["rel_hex"], "actual_hex": a["rel_hex"]}
            )

        if e["kind"] == "file":
            if e["size"] != a["size"] or e["sha256"] != a["sha256"]:
                content_mismatches.append(
                    {
                        "path": k,
                        "expected_size": e["size"],
                        "actual_size": a["size"],
                        "expected_sha256": e["sha256"],
                        "actual_sha256": a["sha256"],
                    }
                )
            if e["mode_oct"] != a["mode_oct"]:
                add_meta("file_mode", k, e["mode_oct"], a["mode_oct"])
            if e["mtime_sec"] != a["mtime_sec"]:
                add_meta("file_mtime_sec", k, e["mtime_sec"], a["mtime_sec"])
            elif e["mtime_ns"] != a["mtime_ns"]:
                add_meta("file_mtime_ns", k, e["mtime_ns"], a["mtime_ns"])
            if e["is_sparse"] and not a["is_sparse"]:
                add_meta(
                    "sparse_deallocated",
                    k,
                    {"size": e["size"], "alloc": e["alloc_bytes"]},
                    {"size": a["size"], "alloc": a["alloc_bytes"]},
                )
        elif e["kind"] == "symlink":
            if e["symlink_target_hex"] != a["symlink_target_hex"]:
                symlink_target_mismatches.append(
                    {
                        "path": k,
                        "expected": e["symlink_target"],
                        "actual": a["symlink_target"],
                    }
                )
            if e["mtime_sec"] != a["mtime_sec"]:
                add_meta("symlink_mtime_sec", k, e["mtime_sec"], a["mtime_sec"])
        elif e["kind"] == "dir":
            cat_prefix = "empty_dir" if e.get("is_empty") else "non_empty_dir"
            if e["mode_oct"] != a["mode_oct"]:
                add_meta(f"{cat_prefix}_mode", k, e["mode_oct"], a["mode_oct"])
            if e["mtime_sec"] != a["mtime_sec"]:
                add_meta(f"{cat_prefix}_mtime_sec", k, e["mtime_sec"], a["mtime_sec"])

        if e["xattrs"] != a["xattrs"]:
            exp_x, act_x = e["xattrs"], a["xattrs"]
            for xn in sorted(set(exp_x) | set(act_x)):
                if exp_x.get(xn) != act_x.get(xn):
                    cat = "xattr"
                    if xn == "com.apple.ResourceFork":
                        cat = "resource_fork"
                    elif xn == "com.apple.metadata:_kMDItemUserTags":
                        cat = "finder_tags"
                    add_meta(cat, f"{k}::{xn}", exp_x.get(xn), act_x.get(xn))

        if e["acl"] != a["acl"]:
            add_meta("acl", k, e["acl"], a["acl"])
        if e["bsd_flags"] != a["bsd_flags"]:
            add_meta("bsd_flags", k, e["bsd_flags"], a["bsd_flags"])

    # Hardlink group preservation (only check if not unwrapped or adjust keys).
    exp_hl = expected.get("hardlink_groups", [])
    act_hl_set = {tuple(g) for g in actual.get("hardlink_groups", [])}
    if unwrapped:
        prefix = expected["source_root_name"] + "/"
        act_hl_set = {
            tuple(p[len(prefix):] if p.startswith(prefix) else p for p in g)
            for g in actual.get("hardlink_groups", [])
        }
    lost_hardlinks = [g for g in exp_hl if tuple(g) not in act_hl_set]
    for g in lost_hardlinks:
        add_meta("hardlink_group", ",".join(g), "linked", "split_or_missing")

    # Byte-exact check for regular files + exact path names (no flattening, no missing/extra regular files, no corruption).
    exp_reg_empty_diff = not missing_files and not extra_files and not content_mismatches and not type_mismatches
    structure_exact = (
        exp_reg_empty_diff
        and not missing_dirs
        and not extra_dirs
        and not missing_symlinks
        and not extra_symlinks
        and not symlink_target_mismatches
        and not missing_special
    )
    meta_by_cat: dict[str, int] = {}
    for d in metadata_diffs:
        meta_by_cat[d["category"]] = meta_by_cat.get(d["category"], 0) + 1

    return {
        "byte_exact_pass": exp_reg_empty_diff,
        "structure_exact_pass": structure_exact,
        "metadata_exact_pass": structure_exact and not metadata_diffs and not unicode_path_diffs,
        "unwrapped_single_root": unwrapped,
        "missing_files": missing_files,
        "extra_files": extra_files,
        "missing_dirs": missing_dirs,
        "extra_dirs": extra_dirs,
        "missing_symlinks": missing_symlinks,
        "extra_symlinks": extra_symlinks,
        "missing_special": missing_special,
        "type_mismatches": type_mismatches,
        "content_mismatches": content_mismatches,
        "symlink_target_mismatches": symlink_target_mismatches,
        "unicode_path_diffs": unicode_path_diffs,
        "metadata_diff_counts": meta_by_cat,
        "metadata_diffs_sample": metadata_diffs[:100],
        "metadata_diffs_total": len(metadata_diffs),
    }


def _extract_archive_fresh(
    archive: Path,
    dest: Path,
    fmt: str,
    prism_bin: str | None,
    custom_cmd: str | None,
    timeout: int,
) -> subprocess.CompletedProcess[str]:
    dest.mkdir(parents=True, exist_ok=True)
    if custom_cmd:
        cmd_str = custom_cmd.format(archive=str(archive), dest=str(dest))
        return subprocess.run(
            cmd_str,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
    if fmt == "auto":
        name = archive.name.lower()
        if name.endswith(".pzm"):
            fmt = "pzm"
        elif name.endswith(".zip"):
            fmt = "zip"
        elif name.endswith(".7z"):
            fmt = "7z"
        elif name.endswith((".tar", ".tar.gz", ".tgz", ".tar.xz", ".txz", ".tar.zst", ".tar.bz2", ".tar.lz4", ".tar.br")):
            fmt = "tar"
        elif name.endswith(".zpaq"):
            fmt = "zpaq"
        elif name.endswith(".lrz"):
            fmt = "lrz"
        else:
            raise ValueError(f"cannot infer archive format for {archive}; pass --format or --cmd")

    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    if fmt == "pzm":
        if not prism_bin:
            raise ValueError("--prism-bin is required for .pzm extraction")
        cmd = [prism_bin, "unpack", str(archive), str(dest)]
    elif fmt == "zip":
        cmd = ["unzip", "-q", str(archive), "-d", str(dest)]
    elif fmt == "7z":
        seven = shutil.which("7zz") or shutil.which("7z")
        if not seven:
            raise FileNotFoundError("neither 7zz nor 7z found on PATH")
        cmd = [seven, "x", "-y", f"-o{dest}", str(archive)]
    elif fmt == "tar":
        cmd = ["tar", "-xf", str(archive), "-C", str(dest)]
    elif fmt == "zpaq":
        cmd = ["zpaq", "x", str(archive), "-to", str(dest)]
    elif fmt == "lrz":
        cmd = ["lrzip", "-d", "-O", str(dest), str(archive)]
    else:
        raise ValueError(f"unsupported format: {fmt}")

    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)


# ---------------------------------------------------------------------------
# Minimal PZM v1 wire builder for adversarial security tests (SPEC.md §2–§4)
# ---------------------------------------------------------------------------

def _varint(v: int) -> bytes:
    assert v >= 0
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _raw_node_frame(op: int, out_len: int, params: bytes, inputs: list[tuple[int, int, int]]) -> bytes:
    # inputs: (0, off, len) for raw slice, (1, node_idx, 0) for node ref
    out = bytearray()
    out.extend(_varint(1))
    out.append(op)
    out.extend(_varint(out_len))
    out.extend(_varint(len(params)))
    out.extend(params)
    out.extend(_varint(len(inputs)))
    payload_len = 0
    for kind, a, b in inputs:
        if kind == 0:
            out.append(0)
            out.extend(_varint(a))
            out.extend(_varint(b))
            payload_len = max(payload_len, a + b)
        else:
            out.append(1)
            out.append(a & 0xFF)
    return bytes(out)


def _identity_frame(data: bytes) -> bytes:
    return _raw_node_frame(0x00, len(data), b"", [(0, 0, len(data))]) + data


def _build_pzm(
    entries: list[dict[str, Any]],
    *,
    flags: int = 0x04,
    extra_header: bytes = b"",
    cluster_frames: list[tuple[bytes, int, int]] | None = None,
    raw_chunks: list[tuple[int, int, int]] | None = None,
    idx_raw_override: bytes | None = None,
    footer_override: tuple[int, int, int, int] | None = None,
) -> bytes:
    buf = bytearray()
    buf.extend(b"PZM\x01")
    buf.extend(struct.pack("<I", flags))
    buf.extend(extra_header)

    clusters_meta: list[tuple[int, int, int, int, int]] = []
    chunks_meta: list[tuple[int, int, int]] = []

    if cluster_frames is not None:
        for frame_bytes, uncomp_len, sclass in cluster_frames:
            off = len(buf)
            buf.extend(frame_bytes)
            crc = zlib.crc32(frame_bytes) & 0xFFFFFFFF
            clusters_meta.append((off, len(frame_bytes), uncomp_len, sclass, crc))
        if raw_chunks is not None:
            chunks_meta.extend(raw_chunks)
    else:
        concat = bytearray()
        for e in entries:
            data = e.get("data", b"")
            chunks_meta.append((0, len(concat), len(data)))
            concat.extend(data)
        frame = _identity_frame(bytes(concat))
        off = len(buf)
        buf.extend(frame)
        crc = zlib.crc32(frame) & 0xFFFFFFFF
        clusters_meta.append((off, len(frame), len(concat), 6, crc))

    if idx_raw_override is not None:
        idx_raw = idx_raw_override
    else:
        ir = bytearray()
        ir.extend(_varint(len(clusters_meta)))
        for off, clen, ulen, sc, crc in clusters_meta:
            ir.extend(_varint(off))
            ir.extend(_varint(clen))
            ir.extend(_varint(ulen))
            ir.append(sc)
            ir.extend(struct.pack("<I", crc))
        ir.extend(_varint(len(chunks_meta)))
        for cid, off, clen in chunks_meta:
            ir.extend(_varint(cid))
            ir.extend(_varint(off))
            ir.extend(_varint(clen))
        ir.extend(_varint(len(entries)))
        for i, e in enumerate(entries):
            pb = e["path"] if isinstance(e["path"], (bytes, bytearray)) else e["path"].encode("utf-8")
            data = e.get("data", b"")
            orig_sz = e.get("original_size", len(data))
            mode = e.get("mode", 0o100644)
            mtime = e.get("mtime", 1700000000)
            digest = e.get("sha256", hashlib.sha256(data).digest())
            formula = e.get("formula")
            if formula is None:
                cidx = e.get("chunk_id", i)
                formula = b"\x00" + _varint(1) + _varint(cidx)
            ir.extend(_varint(len(pb)))
            ir.extend(pb)
            ir.extend(_varint(orig_sz))
            ir.extend(_varint(mode))
            ir.extend(_varint(mtime))
            ir.extend(digest)
            ir.extend(formula)
        idx_raw = bytes(ir)

    idx_frame = _identity_frame(idx_raw)
    idx_off = len(buf)
    buf.extend(idx_frame)
    idx_crc = zlib.crc32(idx_frame) & 0xFFFFFFFF

    if footer_override is not None:
        fo, fc, fr, fcr = footer_override
    else:
        fo, fc, fr, fcr = idx_off, len(idx_frame), len(idx_raw), idx_crc
    buf.extend(struct.pack("<QQII", fo, fc, fr, fcr))
    buf.extend(b"MZP\x01")
    return bytes(buf)


def _run_prism(prism_bin: str, args: list[str], timeout: int = 30) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        r = subprocess.run(
            [prism_bin, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        elapsed = time.monotonic() - t0
        killed_by_signal = r.returncode < 0
        panicked = ("panicked at" in (r.stderr + r.stdout)) or ("RUST_BACKTRACE" in r.stderr)
        return {
            "rc": r.returncode,
            "killed_by_signal": killed_by_signal,
            "signal": signal.Signals(-r.returncode).name if killed_by_signal else None,
            "panicked": panicked,
            "timed_out": False,
            "elapsed_s": round(elapsed, 4),
            "stdout": r.stdout[:400],
            "stderr": r.stderr[:400],
        }
    except subprocess.TimeoutExpired:
        return {
            "rc": None,
            "killed_by_signal": False,
            "signal": None,
            "panicked": False,
            "timed_out": True,
            "elapsed_s": round(time.monotonic() - t0, 4),
            "stdout": "",
            "stderr": "TIMEOUT",
        }


def run_adversarial_suite(prism_bin: str, work_dir: Path, seed: int = 42) -> dict[str, Any]:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    outside = work_dir / "outside_sentinel"
    outside.mkdir()

    findings: list[dict[str, Any]] = []

    def record(group: str, case: str, passed: bool, severity: str, detail: str, res: dict[str, Any] | None = None) -> None:
        item = {"group": group, "case": case, "passed": passed, "severity": severity, "detail": detail}
        if res is not None:
            item["exec"] = {k: res[k] for k in ("rc", "killed_by_signal", "signal", "panicked", "timed_out", "elapsed_s", "stderr")}
        findings.append(item)

    # Seed valid fixture and pack with prism.
    src = work_dir / "valid_src"
    (src / "sub").mkdir(parents=True)
    (src / "alpha.txt").write_bytes(b"Hello Prism adversarial verification!\n" * 200)
    (src / "sub" / "beta.bin").write_bytes(bytes((i * 37) & 0xFF for i in range(8192)))
    valid_pzm = work_dir / "valid.pzm"
    rp = _run_prism(prism_bin, ["pack", str(src), str(valid_pzm)])
    assert rp["rc"] == 0, f"failed to pack valid fixture: {rp}"
    valid_bytes = valid_pzm.read_bytes()

    # 1. Truncation sweep
    trunc_points = [0, 1, 4, 7, 8, 16, 35, 36, len(valid_bytes) // 2, len(valid_bytes) - 29, len(valid_bytes) - 28, len(valid_bytes) - 1]
    for tp in trunc_points:
        p = work_dir / f"trunc_{tp}.pzm"
        p.write_bytes(valid_bytes[:tp])
        d = work_dir / f"out_trunc_{tp}"
        r = _run_prism(prism_bin, ["unpack", str(p), str(d)])
        ok = r["rc"] != 0 and not r["killed_by_signal"] and not r["panicked"] and not r["timed_out"]
        record("truncation", f"len={tp}", ok, "HIGH" if not ok else "OK", "must fail cleanly with non-zero rc", r)

    # 2. Single-bit flips across header, flags, cluster, index, footer
    fstart = len(valid_bytes) - 28
    idx_off = struct.unpack("<Q", valid_bytes[fstart:fstart + 8])[0]
    flip_targets = [
        ("header_magic", 0, 0x01),
        ("header_flags_enc_no_pw", 4, 0x01),
        ("header_flags_unknown_bit4", 4, 0x10),
        ("header_flags_argon_no_enc", 4, 0x08),
        ("cluster_start_byte", 8, 0x01),
        ("cluster_mid_byte", 8 + max(1, (idx_off - 8) // 2), 0x40),
        ("index_byte0", int(idx_off), 0x01),
        ("index_mid", int(idx_off + (fstart - idx_off) // 2), 0x04),
        ("footer_idx_off", fstart, 0x01),
        ("footer_idx_comp_len", fstart + 8, 0x01),
        ("footer_idx_raw_len", fstart + 16, 0x01),
        ("footer_idx_crc", fstart + 20, 0x01),
        ("footer_magic", len(valid_bytes) - 1, 0x01),
    ]
    for label, pos, mask in flip_targets:
        mut = bytearray(valid_bytes)
        mut[pos] ^= mask
        p = work_dir / f"flip_{label}.pzm"
        p.write_bytes(mut)
        d = work_dir / f"out_flip_{label}"
        r = _run_prism(prism_bin, ["unpack", str(p), str(d)])
        rv = _run_prism(prism_bin, ["verify", str(p)])
        # Note: flipping unknown bit or encrypted/argon bits MUST fail; payload bit-flips must fail.
        ok = (
            r["rc"] != 0 and rv["rc"] != 0
            and not r["killed_by_signal"] and not r["panicked"]
            and not rv["killed_by_signal"] and not rv["panicked"]
        )
        leftover_files = list(d.rglob("*")) if d.exists() else []
        detail = f"unpack_rc={r['rc']} verify_rc={rv['rc']} leftover_entries={len(leftover_files)}"
        record("bit_flip", label, ok, "HIGH" if not ok else "OK", detail, r)

    # 3. Path traversal / absolute / NUL / backslash
    traversal_cases = [
        ("dotdot_root", "../escape_root.txt"),
        ("dotdot_nested", "sub/../../escape_nested.txt"),
        ("abs_path", str(outside / "escape_abs.txt")),
        ("nul_byte", "foo\x00bar.txt"),
        ("curdir_dotdot", "./../escape_cur.txt"),
        ("backslash_dotdot", "sub\\..\\escape_bs.txt"),
    ]
    for label, bad_path in traversal_cases:
        p = work_dir / f"trav_{label}.pzm"
        p.write_bytes(_build_pzm([{"path": bad_path, "data": b"PWNED"}]))
        d = work_dir / f"out_trav_{label}"
        r = _run_prism(prism_bin, ["unpack", str(p), str(d)])
        escaped = any("escape_" in x.name for x in work_dir.iterdir()) or any("escape_" in x.name for x in outside.iterdir())
        if label == "backslash_dotdot":
            # POSIX treats '\' as literal filename char; report behavior honestly.
            ok = (not escaped) and not r["panicked"] and not r["killed_by_signal"]
            detail = f"escaped={escaped} rc={r['rc']} (POSIX literal backslash note)"
            sev = "OK" if ok else "CRITICAL"
        else:
            ok = (r["rc"] != 0) and (not escaped) and (not r["panicked"]) and (not r["killed_by_signal"])
            detail = f"escaped={escaped} rc={r['rc']}"
            sev = "CRITICAL" if escaped else ("HIGH" if not ok else "OK")
        record("path_traversal", label, ok, sev, detail, r)

    # 4. Symlink escapes (archive-internal, order-reversed, pre-existing, case-variant on APFS, self-loop)
    symlink_cases = [
        ("sym_then_file", [
            {"path": "esc", "data": str(outside).encode(), "mode": 0o120777},
            {"path": "esc/pwn_sym_first.txt", "data": b"PWN"},
        ]),
        ("file_then_sym", [
            {"path": "esc/pwn_file_first.txt", "data": b"PWN"},
            {"path": "esc", "data": str(outside).encode(), "mode": 0o120777},
        ]),
        ("case_variant_sym_apfs", [
            {"path": "ESC", "data": str(outside).encode(), "mode": 0o120777},
            {"path": "esc/pwn_case_apfs.txt", "data": b"PWN"},
        ]),
        ("sym_self_loop", [
            {"path": "loop", "data": b"loop", "mode": 0o120777},
        ]),
    ]
    for label, ents in symlink_cases:
        p = work_dir / f"sym_{label}.pzm"
        p.write_bytes(_build_pzm(ents))
        d = work_dir / f"out_sym_{label}"
        r = _run_prism(prism_bin, ["unpack", str(p), str(d)])
        pwned = [x.name for x in outside.iterdir()]
        ok = (not pwned) and not r["panicked"] and not r["killed_by_signal"]
        sev = "CRITICAL" if pwned else ("OK" if ok else "HIGH")
        record("symlink_escape", label, ok, sev, f"outside_created={pwned} rc={r['rc']}", r)

    # Pre-existing symlink in destination
    d_pre = work_dir / "out_sym_preexisting"
    d_pre.mkdir()
    os.symlink(str(outside), d_pre / "pre")
    p_pre = work_dir / "sym_preexisting.pzm"
    p_pre.write_bytes(_build_pzm([{"path": "pre/pwn_pre.txt", "data": b"PWN"}]))
    r_pre = _run_prism(prism_bin, ["unpack", str(p_pre), str(d_pre)])
    pwned_pre = [x.name for x in outside.iterdir()]
    record(
        "symlink_escape",
        "preexisting_dest_symlink",
        r_pre["rc"] != 0 and not pwned_pre and not r_pre["panicked"],
        "CRITICAL" if pwned_pre else ("OK" if r_pre["rc"] != 0 else "HIGH"),
        f"outside_created={pwned_pre} rc={r_pre['rc']}",
        r_pre,
    )

    # 5. Duplicate member names, type collision, APFS case collision, NFC/NFD collision
    p_dup = work_dir / "dup_member.pzm"
    p_dup.write_bytes(_build_pzm([
        {"path": "dup.txt", "data": b"FIRST_CONTENT"},
        {"path": "dup.txt", "data": b"SECOND_CONTENT"},
    ]))
    d_dup = work_dir / "out_dup_member"
    r_dup = _run_prism(prism_bin, ["unpack", str(p_dup), str(d_dup)])
    got_dup = (d_dup / "dup.txt").read_bytes() if (d_dup / "dup.txt").exists() else None
    record(
        "duplicate_and_collision",
        "duplicate_member_name",
        r_dup["rc"] != 0,
        "MEDIUM" if r_dup["rc"] == 0 else "OK",
        f"rc={r_dup['rc']} extracted_content={got_dup!r} (if rc==0: silent duplicate overwrite/race!)",
        r_dup,
    )

    p_tc = work_dir / "type_collision.pzm"
    p_tc.write_bytes(_build_pzm([
        {"path": "coll", "data": b"regular file"},
        {"path": "coll/child.txt", "data": b"child file"},
    ]))
    d_tc = work_dir / "out_type_collision"
    r_tc = _run_prism(prism_bin, ["unpack", str(p_tc), str(d_tc)])
    record(
        "duplicate_and_collision",
        "file_vs_dir_collision",
        r_tc["rc"] != 0 and not r_tc["panicked"],
        "HIGH" if r_tc["rc"] == 0 else "OK",
        f"rc={r_tc['rc']}",
        r_tc,
    )

    p_case = work_dir / "case_collision.pzm"
    p_case.write_bytes(_build_pzm([
        {"path": "Readme.txt", "data": b"UPPER"},
        {"path": "readme.txt", "data": b"lower"},
    ]))
    d_case = work_dir / "out_case_collision"
    r_case = _run_prism(prism_bin, ["unpack", str(p_case), str(d_case)])
    got_case = list(d_case.iterdir()) if d_case.exists() else []
    record(
        "duplicate_and_collision",
        "apfs_case_collision",
        r_case["rc"] != 0 or len(got_case) == 2,
        "MEDIUM" if (r_case["rc"] == 0 and len(got_case) < 2) else "OK",
        f"rc={r_case['rc']} entries_on_disk={len(got_case)} stderr_has_warn={'collision' in r_case['stderr'].lower()}",
        r_case,
    )

    nfc_name = unicodedata.normalize("NFC", "café.txt")
    nfd_name = unicodedata.normalize("NFD", "café.txt")
    p_uni = work_dir / "unicode_collision.pzm"
    p_uni.write_bytes(_build_pzm([
        {"path": nfc_name, "data": b"NFC_DATA"},
        {"path": nfd_name, "data": b"NFD_DATA"},
    ]))
    d_uni = work_dir / "out_unicode_collision"
    r_uni = _run_prism(prism_bin, ["unpack", str(p_uni), str(d_uni)])
    got_uni = list(d_uni.iterdir()) if d_uni.exists() else []
    record(
        "duplicate_and_collision",
        "apfs_nfc_nfd_collision",
        r_uni["rc"] != 0 or len(got_uni) == 2,
        "MEDIUM" if (r_uni["rc"] == 0 and len(got_uni) < 2) else "OK",
        f"rc={r_uni['rc']} entries_on_disk={len(got_uni)} stderr_has_warn={'collision' in r_uni['stderr'].lower()}",
        r_uni,
    )

    # 6. Excessive FileFormula nesting (Spliced depth=40 > MAX_FORMULA_DEPTH=32)
    f_nested = b"\x00" + _varint(1) + _varint(0)  # DirectChunks([0])
    for _ in range(40):
        # Spliced: tag=8, base=f_nested, count=0, original_len=0
        f_nested = b"\x08" + f_nested + _varint(0) + _varint(0)
    p_nest = work_dir / "deep_nesting.pzm"
    p_nest.write_bytes(_build_pzm([
        {"path": "nest.bin", "data": b"", "formula": f_nested, "original_size": 0},
    ]))
    d_nest = work_dir / "out_deep_nesting"
    r_nest = _run_prism(prism_bin, ["unpack", str(p_nest), str(d_nest)])
    record(
        "nesting",
        "spliced_depth_40",
        r_nest["rc"] != 0 and not r_nest["killed_by_signal"] and not r_nest["panicked"],
        "HIGH" if r_nest["rc"] == 0 or r_nest["killed_by_signal"] else "OK",
        f"rc={r_nest['rc']} (MAX_FORMULA_DEPTH=32)",
        r_nest,
    )

    # 7. Expansion bombs & huge declared lengths
    # 7a. RleZero bomb declaring 200 MiB (> 128 MiB MAX_CLUSTER_UNCOMP_BYTES)
    rle_payload = b"\x00" + _varint(200 * 1024 * 1024 - 1)
    rle_frame = _raw_node_frame(0x08, 200 * 1024 * 1024, b"", [(0, 0, len(rle_payload))]) + rle_payload
    p_bomb_rle = work_dir / "bomb_rle_200m.pzm"
    p_bomb_rle.write_bytes(_build_pzm(
        [{"path": "bomb.bin", "data": b"", "original_size": 200 * 1024 * 1024, "sha256": b"\x00" * 32, "chunk_id": 0}],
        cluster_frames=[(rle_frame, 200 * 1024 * 1024, 6)],
        raw_chunks=[(0, 0, 200 * 1024 * 1024)],
    ))
    r_brle = _run_prism(prism_bin, ["unpack", str(p_bomb_rle), str(work_dir / "out_bomb_rle")], timeout=15)
    record(
        "bomb",
        "rle_200mib_cluster",
        r_brle["rc"] != 0 and not r_brle["timed_out"] and not r_brle["killed_by_signal"],
        "HIGH" if r_brle["rc"] == 0 or r_brle["timed_out"] else "OK",
        f"rc={r_brle['rc']} elapsed={r_brle['elapsed_s']}s",
        r_brle,
    )

    # 7b. Declared total uncompressed > 64 GiB
    p_bomb_tot = work_dir / "bomb_total_100gib.pzm"
    p_bomb_tot.write_bytes(_build_pzm([
        {"path": "huge.bin", "data": b"x", "original_size": 100 * 1024 * 1024 * 1024},
    ]))
    r_btot = _run_prism(prism_bin, ["unpack", str(p_bomb_tot), str(work_dir / "out_bomb_tot")], timeout=10)
    record(
        "bomb",
        "declared_total_100gib",
        r_btot["rc"] != 0 and not r_btot["timed_out"] and not r_btot["killed_by_signal"],
        "HIGH" if r_btot["rc"] == 0 else "OK",
        f"rc={r_btot['rc']}",
        r_btot,
    )

    # 7c. Footer huge idx_raw_len / idx_comp_len
    p_bomb_ftr = work_dir / "bomb_footer_huge.pzm"
    p_bomb_ftr.write_bytes(_build_pzm(
        [{"path": "ok.txt", "data": b"ok"}],
        footer_override=(8, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFF, 0),
    ))
    r_bftr = _run_prism(prism_bin, ["unpack", str(p_bomb_ftr), str(work_dir / "out_bomb_ftr")], timeout=10)
    record(
        "bomb",
        "footer_huge_index_len",
        r_bftr["rc"] != 0 and not r_bftr["timed_out"] and not r_bftr["killed_by_signal"],
        "HIGH" if r_bftr["rc"] == 0 else "OK",
        f"rc={r_bftr['rc']}",
        r_bftr,
    )

    # 7d. Argon2id header claiming 2 GiB RAM (> 1 GiB cap)
    p_bomb_arg = work_dir / "bomb_argon2_2gib.pzm"
    arg_hdr = b"\x00" * 16 + struct.pack("<III", 2_000_000, 3, 4)
    p_bomb_arg.write_bytes(_build_pzm(
        [{"path": "ok.txt", "data": b"ok"}],
        flags=0x01 | 0x08,
        extra_header=arg_hdr,
    ))
    r_barg = _run_prism(prism_bin, ["unpack", str(p_bomb_arg), str(work_dir / "out_bomb_arg"), "--password", "x"], timeout=10)
    record(
        "bomb",
        "argon2id_2gib_cap",
        r_barg["rc"] != 0 and not r_barg["timed_out"] and not r_barg["killed_by_signal"],
        "HIGH" if r_barg["rc"] == 0 or r_barg["timed_out"] else "OK",
        f"rc={r_barg['rc']} elapsed={r_barg['elapsed_s']}s",
        r_barg,
    )

    # 7e. DirectChunks amplification (1x 1 MiB chunk referenced 200x = 200 MiB from tiny archive)
    one_mb = b"\x41" * (1024 * 1024)
    amp_formula = b"\x00" + _varint(200) + (_varint(0) * 200)
    p_bomb_amp = work_dir / "bomb_chunk_amp.pzm"
    p_bomb_amp.write_bytes(_build_pzm(
        [{"path": "amp.bin", "data": one_mb, "formula": amp_formula, "original_size": 200 * 1024 * 1024, "sha256": hashlib.sha256(one_mb * 200).digest()}],
    ))
    r_bamp = _run_prism(prism_bin, ["unpack", str(p_bomb_amp), str(work_dir / "out_bomb_amp")], timeout=15)
    amp_out = work_dir / "out_bomb_amp" / "amp.bin"
    amp_written = amp_out.stat().st_size if amp_out.exists() else 0
    record(
        "bomb",
        "chunk_amplification_200x",
        r_bamp["rc"] != 0 and not r_bamp["timed_out"] and not r_bamp["killed_by_signal"],
        "MEDIUM" if r_bamp["rc"] == 0 else "OK",
        f"rc={r_bamp['rc']} elapsed={r_bamp['elapsed_s']}s archive={p_bomb_amp.stat().st_size}B written={amp_written}B (ratio={amp_written / p_bomb_amp.stat().st_size:.1f}x)",
        r_bamp,
    )

    # 8. DAG dependency cycles / forward refs / node count cap
    cyc_frame = _raw_node_frame(0x00, 4, b"", [(1, 0, 0)])  # node 0 references node 0
    fwd_frame = _raw_node_frame(0x00, 4, b"", [(1, 1, 0)])  # node 0 references future node 1
    for label, frm in [("self_cycle", cyc_frame), ("forward_ref", fwd_frame)]:
        p = work_dir / f"dag_{label}.pzm"
        p.write_bytes(_build_pzm(
            [{"path": "x.bin", "data": b"abcd", "chunk_id": 0}],
            cluster_frames=[(frm, 4, 6)],
            raw_chunks=[(0, 0, 4)],
        ))
        r = _run_prism(prism_bin, ["unpack", str(p), str(work_dir / f"out_dag_{label}")])
        record(
            "dag_cycle",
            label,
            r["rc"] != 0 and not r["panicked"] and not r["killed_by_signal"],
            "HIGH" if r["rc"] == 0 else "OK",
            f"rc={r['rc']}",
            r,
        )

    # 65 nodes (> MAX_DAG_NODES = 64)
    n65 = bytearray()
    n65.extend(_varint(65))
    for i in range(65):
        n65.append(0x00)
        n65.extend(_varint(4))
        n65.extend(_varint(0))
        n65.extend(_varint(1))
        if i == 0:
            n65.append(0x00)
            n65.extend(_varint(0))
            n65.extend(_varint(4))
        else:
            n65.append(0x01)
            n65.append(i - 1)
    n65.extend(b"abcd")
    p_n65 = work_dir / "dag_65_nodes.pzm"
    p_n65.write_bytes(_build_pzm(
        [{"path": "x.bin", "data": b"abcd", "chunk_id": 0}],
        cluster_frames=[(bytes(n65), 4, 6)],
        raw_chunks=[(0, 0, 4)],
    ))
    r_n65 = _run_prism(prism_bin, ["unpack", str(p_n65), str(work_dir / "out_dag_65")])
    record("dag_cycle", "exceeds_64_nodes", r_n65["rc"] != 0 and not r_n65["panicked"], "HIGH" if r_n65["rc"] == 0 else "OK", f"rc={r_n65['rc']}", r_n65)

    # 9. Transactional write / interrupted / read-only / error boundaries
    # 9a. Pack over existing valid archive when input fails (missing file)
    existing_out = work_dir / "existing_good.pzm"
    existing_out.write_bytes(valid_bytes)
    bad_src = work_dir / "bad_src_perm"
    bad_src.mkdir()
    unreadable = bad_src / "secret.txt"
    unreadable.write_bytes(b"cant read")
    os.chmod(unreadable, 0o000)
    r_clob = _run_prism(prism_bin, ["pack", str(bad_src), str(existing_out)])
    os.chmod(unreadable, 0o644)
    preserved = existing_out.exists() and existing_out.read_bytes() == valid_bytes
    record(
        "transactional",
        "pack_preserves_existing_on_failure",
        preserved,
        "MEDIUM" if not preserved else "OK",
        f"rc={r_clob['rc']} existing_preserved={preserved} size_after={existing_out.stat().st_size if existing_out.exists() else 'deleted'}",
        r_clob,
    )

    # 9b. Unpack --overwrite partial clobber when 2nd entry fails SHA-256
    p_bad2 = work_dir / "bad_second_sha.pzm"
    p_bad2.write_bytes(_build_pzm([
        {"path": "first.txt", "data": b"NEW_FIRST"},
        {"path": "second.txt", "data": b"SECOND", "sha256": b"\xff" * 32},
    ]))
    d_bad2 = work_dir / "out_bad2"
    d_bad2.mkdir()
    (d_bad2 / "first.txt").write_bytes(b"ORIGINAL_FIRST")
    r_bad2 = _run_prism(prism_bin, ["unpack", str(p_bad2), str(d_bad2), "--overwrite"])
    first_intact = (d_bad2 / "first.txt").read_bytes() == b"ORIGINAL_FIRST"
    record(
        "transactional",
        "unpack_rollback_on_late_sha_failure",
        r_bad2["rc"] != 0 and first_intact,
        "MEDIUM" if not first_intact else "OK",
        f"rc={r_bad2['rc']} pre_existing_first_intact={first_intact} content={(d_bad2 / 'first.txt').read_bytes()!r}",
        r_bad2,
    )

    # 9c. Unpack into read-only directory
    d_ro = work_dir / "out_readonly"
    d_ro.mkdir()
    os.chmod(d_ro, 0o555)
    r_ro = _run_prism(prism_bin, ["unpack", str(valid_pzm), str(d_ro)])
    os.chmod(d_ro, 0o755)
    record(
        "transactional",
        "unpack_into_readonly_dir",
        r_ro["rc"] != 0 and not r_ro["panicked"] and not r_ro["killed_by_signal"],
        "HIGH" if r_ro["rc"] == 0 else "OK",
        f"rc={r_ro['rc']}",
        r_ro,
    )

    # 9d. Export of corrupted archive cleans up partial file
    p_corrupt_exp = work_dir / "corrupt_export.pzm"
    p_corrupt_exp.write_bytes(_build_pzm([
        {"path": "a.txt", "data": b"bad", "sha256": b"\xaa" * 32},
    ]))
    out_exp = work_dir / "out_corrupt.tar"
    r_exp = _run_prism(prism_bin, ["export", str(p_corrupt_exp), str(out_exp)])
    exp_clean = not out_exp.exists()
    record(
        "transactional",
        "export_cleans_up_on_failure",
        r_exp["rc"] != 0 and exp_clean,
        "MEDIUM" if not exp_clean else "OK",
        f"rc={r_exp['rc']} output_removed={exp_clean}",
        r_exp,
    )

    # 9e. Unpack leaves empty parent dirs on bad archive?
    p_bad_sub = work_dir / "bad_sub_sha.pzm"
    p_bad_sub.write_bytes(_build_pzm([
        {"path": "created_dir/deep/file.txt", "data": b"BAD", "sha256": b"\xbb" * 32},
    ]))
    d_bad_sub = work_dir / "out_bad_sub"
    r_bad_sub = _run_prism(prism_bin, ["unpack", str(p_bad_sub), str(d_bad_sub)])
    leftover_dirs = sorted(str(x.relative_to(d_bad_sub)) for x in d_bad_sub.rglob("*")) if d_bad_sub.exists() else []
    record(
        "transactional",
        "unpack_no_leftover_dirs_on_failure",
        r_bad_sub["rc"] != 0 and not leftover_dirs,
        "LOW" if leftover_dirs else "OK",
        f"rc={r_bad_sub['rc']} leftover_paths={leftover_dirs}",
        r_bad_sub,
    )

    # 10. Bounded decoder RAM check (pack ~24 MiB incompressible-ish data, measure peak RSS via /usr/bin/time -l)
    big_src = work_dir / "big_ram_src"
    big_src.mkdir()
    import random
    rng = random.Random(seed)
    for i in range(6):
        (big_src / f"part_{i}.bin").write_bytes(rng.randbytes(4 * 1024 * 1024))
    big_pzm = work_dir / "big_ram.pzm"
    rp_big = _run_prism(prism_bin, ["pack", str(big_src), str(big_pzm)], timeout=60)
    big_out = work_dir / "out_big_ram"
    if rp_big["rc"] == 0:
        t_res = subprocess.run(
            ["/usr/bin/time", "-l", prism_bin, "unpack", str(big_pzm), str(big_out)],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        m = re.search(r"(\d+)\s+maximum resident set size", t_res.stderr)
        peak_rss = int(m.group(1)) if m else None
        # macOS /usr/bin/time -l reports bytes.
        rss_mib = (peak_rss / (1024 * 1024)) if peak_rss else None
        ok_rss = t_res.returncode == 0 and rss_mib is not None and rss_mib < 512.0
        record(
            "ram_bound",
            "unpack_24mib_random_peak_rss",
            ok_rss,
            "MEDIUM" if not ok_rss else "OK",
            f"rc={t_res.returncode} archive_bytes={big_pzm.stat().st_size} peak_rss_bytes={peak_rss} ({rss_mib:.2f} MiB)" if rss_mib else f"rc={t_res.returncode} rss=unknown",
        )

    passed = sum(1 for f in findings if f["passed"])
    failed = [f for f in findings if not f["passed"]]
    return {
        "prism_bin": prism_bin,
        "total_cases": len(findings),
        "passed": passed,
        "failed": len(failed),
        "critical_failures": sum(1 for f in failed if f["severity"] == "CRITICAL"),
        "findings": findings,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("manifest", help="Build frozen cryptographic manifest of a path")
    pm.add_argument("source", type=Path)
    pm.add_argument("output", type=Path)
    pm.add_argument("--no-acls", action="store_true")

    pv = sub.add_parser("verify", help="Compare restored directory strictly against manifest")
    pv.add_argument("manifest", type=Path)
    pv.add_argument("restored", type=Path)
    pv.add_argument("--allow-root-wrapper", action="store_true")
    pv.add_argument("--strict-metadata", action="store_true")
    pv.add_argument("--json", action="store_true")

    pa = sub.add_parser("verify-archive", help="Extract archive in fresh process and verify against manifest")
    pa.add_argument("archive", type=Path)
    pa.add_argument("manifest", type=Path)
    pa.add_argument("--format", default="auto")
    pa.add_argument("--prism-bin", default=None)
    pa.add_argument("--custom-cmd", default=None, help="Shell template using {archive} and {dest}")
    pa.add_argument("--hide-source", type=Path, default=None, help="Temporarily rename disposable source dir during extract")
    pa.add_argument("--work-dir", type=Path, default=None)
    pa.add_argument("--timeout", type=int, default=180)
    pa.add_argument("--keep", action="store_true")
    pa.add_argument("--allow-root-wrapper", action="store_true")
    pa.add_argument("--strict-metadata", action="store_true")
    pa.add_argument("--json", action="store_true")

    padv = sub.add_parser("adversarial", help="Run adversarial security & corruption harness on prism binary")
    padv.add_argument("prism_bin")
    padv.add_argument("--work-dir", type=Path, default=Path("/tmp/prism-adv-test"))
    padv.add_argument("--seed", type=int, default=42)
    padv.add_argument("--output", type=Path, default=None)

    args = ap.parse_args()

    if args.cmd == "manifest":
        m = build_manifest(args.source, include_acls=not args.no_acls)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(m, indent=2, sort_keys=False) + "\n")
        print(json.dumps(m["summary"], indent=2))
        return 0

    if args.cmd == "verify":
        exp = json.loads(args.manifest.read_text())
        act = build_manifest(args.restored, include_acls=True)
        res = compare_manifests(exp, act, allow_root_wrapper=args.allow_root_wrapper)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            status = "PASS" if res["structure_exact_pass"] else "FAIL"
            print(f"[{status}] byte_exact={res['byte_exact_pass']} structure_exact={res['structure_exact_pass']} metadata_exact={res['metadata_exact_pass']} meta_diffs={res['metadata_diff_counts']}")
        ok = res["metadata_exact_pass"] if args.strict_metadata else res["structure_exact_pass"]
        return 0 if ok else 1

    if args.cmd == "verify-archive":
        exp = json.loads(args.manifest.read_text())
        tmp_obj = None
        if args.work_dir:
            work_dir = args.work_dir
            if work_dir.exists():
                shutil.rmtree(work_dir)
            work_dir.mkdir(parents=True)
        else:
            tmp_obj = tempfile.TemporaryDirectory(prefix="prism-verify-")
            work_dir = Path(tmp_obj.name)
        hidden_to = None
        try:
            if args.hide_source is not None:
                src = args.hide_source.resolve()
                hidden_to = src.with_name(f".hidden-{os.getpid()}-{src.name}")
                os.rename(src, hidden_to)
            t0 = time.monotonic()
            proc = _extract_archive_fresh(
                args.archive.resolve(),
                work_dir,
                args.format,
                args.prism_bin,
                args.custom_cmd,
                args.timeout,
            )
            extract_s = round(time.monotonic() - t0, 4)
            if proc.returncode != 0:
                out = {
                    "extract_ok": False,
                    "rc": proc.returncode,
                    "extract_s": extract_s,
                    "stderr": proc.stderr[:1000],
                    "byte_exact_pass": False,
                    "structure_exact_pass": False,
                }
                print(json.dumps(out, indent=2))
                return 2
            act = build_manifest(work_dir, include_acls=True)
            res = compare_manifests(exp, act, allow_root_wrapper=args.allow_root_wrapper)
            res["extract_ok"] = True
            res["extract_s"] = extract_s
            res["source_hidden"] = hidden_to is not None
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                status = "PASS" if res["structure_exact_pass"] else "FAIL"
                print(f"[{status}] extract_s={extract_s} byte_exact={res['byte_exact_pass']} structure_exact={res['structure_exact_pass']} meta_exact={res['metadata_exact_pass']} meta_diffs={res['metadata_diff_counts']}")
            ok = res["metadata_exact_pass"] if args.strict_metadata else res["structure_exact_pass"]
            return 0 if ok else 1
        finally:
            if hidden_to is not None and hidden_to.exists():
                os.rename(hidden_to, args.hide_source.resolve())
            if tmp_obj is not None and not args.keep:
                tmp_obj.cleanup()

    if args.cmd == "adversarial":
        res = run_adversarial_suite(args.prism_bin, args.work_dir, seed=args.seed)
        text = json.dumps(res, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text)
        print(f"Adversarial summary: {res['passed']}/{res['total_cases']} passed, {res['failed']} failed ({res['critical_failures']} CRITICAL)")
        for f in res["findings"]:
            if not f["passed"]:
                print(f"  [{f['severity']}] {f['group']}/{f['case']}: {f['detail']}")
        return 0 if res["critical_failures"] == 0 else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
