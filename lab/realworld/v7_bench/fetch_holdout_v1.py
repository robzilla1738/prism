#!/usr/bin/env python3
"""Validate and acquire pinned `holdout-v1` benchmark inputs (stdlib-only).

Supports offline manifest validation (`--validate-manifest`) with schema, license,
duplicate, and dev-exclusion checks, plus safe SHA-256-verified downloading and
archive member extraction (`.zip`, `.tar.gz`/`.tgz`, `.gz`, or direct bytes).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import os
import posixpath
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

REQUIRED_COLS = (
    "file",
    "category",
    "bytes",
    "sha256",
    "url",
    "member",
    "license",
    "source_group",
    "provider",
    "collected_utc",
    "split",
)

ALLOWED_CATEGORIES = {
    "prose",
    "web_html",
    "web_css_js_min",
    "web_json",
    "multilingual_utf8",
    "source_code",
    "logs_jsonl",
    "tables_csv_tsv",
    "bin_arm64",
    "bin_x86_64",
    "bin_wasm",
    "raster_raw",
    "audio_pcm",
    "numeric_arrays",
    "docs_and_incomp",
    "docs_compressed",
    "incompressible",
}

ALLOWED_LICENSES = {
    "CC0-1.0",
    "PD",
    "US-Gov-PD",
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "Unlicense",
    "OGL-v3",
    "CC-BY-4.0",
}

# Built-in dev/regression exclusions (case-insensitive regexes checked against url, file, provider, source_group).
EXCLUDED_PATTERNS = (
    r"api\.tidesandcurrents\.noaa\.gov",
    r"ncei\.noaa\.gov/pub/data/uscrn",
    r"environment\.data\.gov\.uk/hydrology",
    r"api\.weather\.gc\.ca/collections/climate-hourly",
    r"transport-data-gouv-fr-resource-history",
    r"archive\.ics\.uci\.edu/static/public/(275|381)/",
    r"github\.com/twbs/bootstrap",
    r"github\.com/mrdoob/three\.js",
    r"github\.com/simdjson/simdjson",
    r"github\.com/whatwg/html",
    r"cdn\.jsdelivr\.net/npm/(jquery@3\.7\.1|lodash@4\.17\.21|vue@3\.5\.13|bulma@1\.0\.2|world-countries@5\.1\.0)/",
    r"rfc-editor\.org/rfc/rfc9110\.html",
    r"team-charls/charls",
    r"opencv/opencv_extra",
    r"libjpeg-turbo/libjpeg-turbo",
    r"gutenberg\.org/cache/epub/1342/",
    r"sqlite\.org/2024/sqlite-tools-win-x64-3450300\.zip",
    r"r0k\.us/graphics/kodak",
    r"sun\.aei\.polsl\.pl/.*silesia",
    r"robzilla1738/prism",
)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
MAX_EXTRACT_BYTES = 128 * 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dev_exclusions(paths: list[Path]) -> tuple[set[str], set[str]]:
    shas: set[str] = set()
    urls: set[str] = set()
    for p in paths:
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                sha = (row.get("sha256") or "").strip().lower()
                url = (row.get("url") or "").strip()
                if HEX64_RE.match(sha):
                    shas.add(sha)
                if url:
                    urls.add(url)
    return shas, urls


def read_manifest(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        lines = [line for line in f if line.strip() and not line.startswith("#")]
    if not lines:
        raise ValueError(f"{path}: empty manifest")
    reader = csv.DictReader(lines, delimiter="\t")
    fields = list(reader.fieldnames or [])
    rows = [{k: (v or "").strip() for k, v in row.items() if k is not None} for row in reader]
    return fields, rows


def validate_manifest(
    manifest_path: Path,
    dev_manifests: list[Path],
    allow_pending_sha: bool = False,
) -> list[dict[str, str]]:
    fields, rows = read_manifest(manifest_path)
    missing_cols = [c for c in REQUIRED_COLS if c not in fields]
    if missing_cols:
        raise ValueError(f"{manifest_path}: missing required columns: {missing_cols}")
    if not rows:
        raise ValueError(f"{manifest_path}: zero data rows")

    dev_shas, dev_urls = load_dev_exclusions(dev_manifests)
    excl_res = [re.compile(pat, re.IGNORECASE) for pat in EXCLUDED_PATTERNS]
    seen_files: set[str] = set()
    seen_shas: set[str] = set()
    cat_counts: Counter[str] = Counter()
    errors: list[str] = []

    for idx, r in enumerate(rows, start=2):
        fname = r["file"]
        cat = r["category"]
        url = r["url"]
        member = r["member"]
        lic = r["license"]
        sha = r["sha256"].lower()
        split = r["split"]
        sg = r["source_group"]
        prov = r["provider"]
        ts = r["collected_utc"]

        if not fname or "/" in fname or "\\" in fname or ".." in fname or not SAFE_NAME_RE.match(fname):
            errors.append(f"line {idx}: unsafe filename {fname!r}")
        elif fname in seen_files:
            errors.append(f"line {idx}: duplicate filename {fname!r}")
        seen_files.add(fname)

        if cat not in ALLOWED_CATEGORIES:
            errors.append(f"line {idx} ({fname}): invalid category {cat!r}")
        cat_counts[cat] += 1

        try:
            nbytes = int(r["bytes"])
            if nbytes <= 0 or nbytes > MAX_EXTRACT_BYTES:
                errors.append(f"line {idx} ({fname}): bytes out of range (1..{MAX_EXTRACT_BYTES}): {nbytes}")
        except ValueError:
            errors.append(f"line {idx} ({fname}): invalid bytes {r['bytes']!r}")

        if allow_pending_sha and sha == "pending":
            pass
        elif not HEX64_RE.match(sha):
            errors.append(f"line {idx} ({fname}): invalid sha256 {r['sha256']!r}")
        elif sha in dev_shas:
            errors.append(f"line {idx} ({fname}): sha256 collides with dev manifest: {sha}")
        elif sha in seen_shas:
            errors.append(f"line {idx} ({fname}): duplicate sha256: {sha}")
        else:
            seen_shas.add(sha)

        if not url.startswith("https://"):
            errors.append(f"line {idx} ({fname}): url must use https://: {url!r}")
        elif url in dev_urls:
            errors.append(f"line {idx} ({fname}): url collides with dev manifest: {url}")

        if not member:
            errors.append(f"line {idx} ({fname}): member must be '-' or archive path")
        elif member != "-" and (member.startswith("/") or ".." in member.split("/")):
            errors.append(f"line {idx} ({fname}): unsafe archive member {member!r}")

        if lic not in ALLOWED_LICENSES:
            errors.append(f"line {idx} ({fname}): disallowed license {lic!r}")
        if not sg:
            errors.append(f"line {idx} ({fname}): empty source_group")
        if not prov:
            errors.append(f"line {idx} ({fname}): empty provider")
        if not ISO_UTC_RE.match(ts):
            errors.append(f"line {idx} ({fname}): invalid collected_utc {ts!r} (want YYYY-MM-DDTHH:MM:SSZ)")
        if split != "holdout_v1":
            errors.append(f"line {idx} ({fname}): split must be 'holdout_v1', got {split!r}")

        haystack = " ".join((fname, url, sg, prov))
        for rx in excl_res:
            if rx.search(haystack):
                errors.append(f"line {idx} ({fname}): matches excluded dev pattern /{rx.pattern}/")

    if errors:
        raise ValueError("manifest validation failed:\n  - " + "\n  - ".join(errors))

    print(
        f"VALID: {len(rows)} files, {len(cat_counts)} categories, "
        f"{len({r['source_group'] for r in rows})} source_groups, "
        f"{len({r['provider'] for r in rows})} providers, "
        f"dev_exclusions={len(dev_shas)} shas/{len(dev_urls)} urls"
    )
    for cat, n in sorted(cat_counts.items()):
        print(f"  {cat}: {n}")
    return rows


def _copy_limited(src, dst_path: Path, max_bytes: int) -> int:
    total = 0
    with dst_path.open("wb") as out:
        while True:
            chunk = src.read(1 << 20)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"extracted size exceeds limit {max_bytes}")
            out.write(chunk)
    return total


def extract_member(raw_dl: Path, url: str, member: str, dest: Path, expected_bytes: int) -> None:
    max_b = min(expected_bytes, MAX_EXTRACT_BYTES)
    url_path = url.split("?", 1)[0].lower()

    if member == "-" and not url_path.endswith(".gz"):
        if raw_dl.stat().st_size > MAX_EXTRACT_BYTES:
            raise ValueError("download exceeds MAX_EXTRACT_BYTES")
        shutil.copyfile(raw_dl, dest)
        return

    if member == "-" and url_path.endswith(".gz"):
        with gzip.open(raw_dl, "rb") as gz:
            _copy_limited(gz, dest, max_b)
        return

    if member.startswith("gz:"):
        with gzip.open(raw_dl, "rb") as gz:
            _copy_limited(gz, dest, max_b)
        return

    if url_path.endswith(".zip") or zipfile.is_zipfile(raw_dl):
        with zipfile.ZipFile(raw_dl) as zf:
            info = zf.getinfo(member)
            norm = posixpath.normpath(info.filename)
            if norm.startswith("/") or norm.startswith("..") or "/../" in norm:
                raise ValueError(f"unsafe zip entry {info.filename!r}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"refusing zip symlink {info.filename!r}")
            if info.file_size > max_b:
                raise ValueError(f"zip member too large: {info.file_size} > {max_b}")
            with zf.open(info, "r") as zsrc:
                _copy_limited(zsrc, dest, max_b)
        return

    if url_path.endswith((".tar.gz", ".tgz", ".tar.xz", ".tar.bz2", ".tar")):
        with tarfile.open(raw_dl, "r:*") as tf:
            ti = tf.getmember(member)
            norm = posixpath.normpath(ti.name)
            if not ti.isfile() or norm.startswith("/") or norm.startswith("..") or "/../" in norm:
                raise ValueError(f"unsafe or non-regular tar entry {ti.name!r}")
            if ti.size > max_b:
                raise ValueError(f"tar member too large: {ti.size} > {max_b}")
            tsrc = tf.extractfile(ti)
            if tsrc is None:
                raise ValueError(f"cannot read tar member {member!r}")
            with tsrc:
                _copy_limited(tsrc, dest, max_b)
        return

    raise ValueError(f"unsupported archive/member combination: url={url} member={member}")


def fetch_all(rows: list[dict[str, str]], out_dir: Path, timeout: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        fname = r["file"]
        expected_sha = r["sha256"].lower()
        expected_bytes = int(r["bytes"])
        target = out_dir / fname
        if target.exists():
            got = sha256_file(target)
            if got == expected_sha and target.stat().st_size == expected_bytes:
                print(f"cached {fname} ({expected_bytes} B)")
                continue
            raise ValueError(f"existing file {target} fails digest/size check: got {got}")

        with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
            tmp_dir = Path(tmp)
            dl_path = tmp_dir / "download.bin"
            extracted = tmp_dir / "extracted.bin"
            req = urllib.request.Request(r["url"], headers={"User-Agent": "prism-holdout-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                dl_size = 0
                with dl_path.open("wb") as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        dl_size += len(chunk)
                        if dl_size > MAX_EXTRACT_BYTES * 2:
                            raise ValueError(f"{fname}: download exceeded safety cap")
                        f.write(chunk)
            extract_member(dl_path, r["url"], r["member"], extracted, expected_bytes)
            got_bytes = extracted.stat().st_size
            got_sha = sha256_file(extracted)
            if got_bytes != expected_bytes:
                raise ValueError(f"{fname}: size mismatch expected={expected_bytes} got={got_bytes}")
            if got_sha != expected_sha:
                raise ValueError(f"{fname}: sha256 mismatch expected={expected_sha} got={got_sha}")
            os.replace(extracted, target)
            print(f"fetched {fname} ({got_bytes} B, sha256 ok)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate and fetch holdout-v1 benchmark inputs.")
    ap.add_argument("--manifest", type=Path, required=True, help="Path to holdout-v1 TSV manifest.")
    ap.add_argument("--out-dir", type=Path, default=Path("target/holdout-v1"), help="Output directory.")
    ap.add_argument("--dev-manifests", type=Path, nargs="*", default=[], help="Dev TSV manifests to exclude.")
    ap.add_argument("--validate-manifest", action="store_true", help="Dry-run offline validation only.")
    ap.add_argument("--allow-pending-sha", action="store_true", help="Allow 'pending' sha256 in dry-run drafts.")
    ap.add_argument("--timeout", type=int, default=60, help="Per-file HTTP timeout in seconds.")
    args = ap.parse_args()

    if args.allow_pending_sha and not args.validate_manifest:
        ap.error("--allow-pending-sha is only valid with --validate-manifest")

    try:
        rows = validate_manifest(args.manifest, args.dev_manifests, allow_pending_sha=args.allow_pending_sha)
        if args.validate_manifest:
            return 0
        fetch_all(rows, args.out_dir, args.timeout)
    except (ValueError, OSError, zipfile.BadZipFile, tarfile.TarError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
