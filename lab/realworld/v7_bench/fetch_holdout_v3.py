#!/usr/bin/env python3
"""Validate and acquire pinned multi-GB `holdout-v3` benchmark inputs (stdlib-only).

Enforces streaming-safe extraction (Zip Slip/symlink rejection, size caps),
SHA-256 verification, permissive/PD license checks, and ZERO provider/repo/URL/
SHA-256 collision against ALL prior dev manifests, `holdout-v1`, `holdout-v2`,
and optional local cached corpus directories.

QUARANTINE RULE: `holdout-v3` is strictly sealed until Phase 8 is frozen &
tagged. Do NOT evaluate Prism or automated research tools on `holdout-v3`.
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
import urllib.parse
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
    "ml_tensors",
    "databases",
    "geojson_gis",
    "financial_ts",
    "numeric_arrays",
    "scientific_med_ind",
    "bin_arm64",
    "bin_x86_64",
    "bin_wasm",
    "archives_tar",
    "docs_compressed",
    "audio_pcm",
    "raster_raw",
    "web_html",
    "web_css_js_min",
    "web_json",
    "logs_jsonl",
    "source_code",
    "prose",
    "multilingual_utf8",
    "tables_csv_tsv",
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
    "PSF-2.0",
    "Zlib",
    "PostgreSQL",
    "Unicode-3.0",
    "BSL-1.0",
}

# Static exclusions covering ALL prior dev corpora (including non-manifest web/silesia/extra)
# plus explicit host/repo blocks from dev, holdout-v1, and holdout-v2.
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
    r"cdn\.jsdelivr\.net/npm/(jquery|lodash|vue|bulma|world-countries)@",
    r"rfc-editor\.org/rfc/rfc9110",
    r"team-charls/charls",
    r"opencv/opencv_extra",
    r"libjpeg-turbo/libjpeg-turbo",
    r"gutenberg\.org",
    r"sqlite\.org",
    r"r0k\.us/graphics/kodak",
    r"sun\.aei\.polsl\.pl/.*silesia",
    r"robzilla1738/prism",
    r"nvlpubs\.nist\.gov",
    r"earthquake\.usgs\.gov",
    r"cs\.toronto\.edu/~kriz",
    r"ourworldindata\.org",
    r"go\.dev/dl",
    r"nodejs\.org/dist",
    r"apache\.org/licenses",
)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
MAX_EXTRACT_BYTES = 1024 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def url_repo_key(url: str) -> str:
    pr = urllib.parse.urlparse(url)
    host = pr.netloc.lower()
    parts = [x for x in pr.path.split("/") if x]
    if host in ("github.com", "raw.githubusercontent.com", "huggingface.co") and len(parts) >= 2:
        return f"{host}/{parts[0].lower()}/{parts[1].lower()}"
    if host == "cdn.jsdelivr.net" and len(parts) >= 3:
        pkg = parts[2].lower()
        # Strip version suffix so even a different version of the same npm package is excluded.
        if pkg.startswith("@") and len(parts) >= 4:
            name = parts[3].split("@", 1)[0].lower()
            return f"{host}/{parts[1].lower()}/{pkg}/{name}"
        return f"{host}/{parts[1].lower()}/{pkg.split('@', 1)[0]}"
    if parts:
        return f"{host}/{parts[0].lower()}"
    return host


def load_exclusions(
    paths: list[Path],
    local_dirs: list[Path],
) -> tuple[set[str], set[str], set[str], set[str]]:
    shas: set[str] = set()
    urls: set[str] = set()
    repo_keys: set[str] = set()
    providers: set[str] = set()
    for p in paths:
        with p.open("r", encoding="utf-8", newline="") as f:
            lines = [line for line in f if line.strip() and not line.startswith("#")]
        if not lines:
            continue
        for row in csv.DictReader(lines, delimiter="\t"):
            sha = (row.get("sha256") or "").strip().lower()
            url = (row.get("url") or "").strip()
            prov = (row.get("provider") or "").strip().lower()
            if HEX64_RE.match(sha):
                shas.add(sha)
            if url:
                urls.add(url)
                rk = url_repo_key(url)
                # Keep repo-level dedup for GitHub/jsDelivr/HF; skip bare shared hosts like raw data portals only if generic.
                if "/" in rk:
                    repo_keys.add(rk)
                # Also map github.com/owner/repo <-> raw.githubusercontent.com/owner/repo
                if rk.startswith("raw.githubusercontent.com/"):
                    repo_keys.add("github.com/" + rk.split("/", 1)[1])
                elif rk.startswith("github.com/"):
                    repo_keys.add("raw.githubusercontent.com/" + rk.split("/", 1)[1])
            if prov and prov not in ("github",):
                providers.add(prov)

    for d in local_dirs:
        if not d.exists():
            continue
        if d.is_file():
            shas.add(sha256_file(d))
            continue
        for fpath in d.rglob("*"):
            if fpath.is_file():
                shas.add(sha256_file(fpath))

    return shas, urls, repo_keys, providers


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
    exclude_manifests: list[Path],
    exclude_dirs: list[Path],
    allow_pending_sha: bool = False,
) -> list[dict[str, str]]:
    fields, rows = read_manifest(manifest_path)
    missing = [c for c in REQUIRED_COLS if c not in fields]
    if missing:
        raise ValueError(f"{manifest_path}: missing required columns: {missing}")
    if not rows:
        raise ValueError(f"{manifest_path}: zero data rows")

    ex_shas, ex_urls, ex_repo_keys, ex_providers = load_exclusions(exclude_manifests, exclude_dirs)
    excl_res = [re.compile(pat, re.IGNORECASE) for pat in EXCLUDED_PATTERNS]
    seen_files: set[str] = set()
    seen_shas: set[str] = set()
    cat_counts: Counter[str] = Counter()
    total_bytes = 0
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
            else:
                total_bytes += nbytes
        except ValueError:
            errors.append(f"line {idx} ({fname}): invalid bytes {r['bytes']!r}")

        if allow_pending_sha and sha == "pending":
            pass
        elif not HEX64_RE.match(sha):
            errors.append(f"line {idx} ({fname}): invalid sha256 {r['sha256']!r}")
        elif sha in ex_shas:
            errors.append(f"line {idx} ({fname}): sha256 collides with excluded corpus: {sha}")
        elif sha in seen_shas:
            errors.append(f"line {idx} ({fname}): duplicate sha256: {sha}")
        else:
            seen_shas.add(sha)

        if not url.startswith("https://"):
            errors.append(f"line {idx} ({fname}): url must use https://: {url!r}")
        elif url in ex_urls:
            errors.append(f"line {idx} ({fname}): url collides with excluded manifest: {url}")
        else:
            rk = url_repo_key(url)
            if rk in ex_repo_keys:
                errors.append(f"line {idx} ({fname}): repo/pkg key collides with excluded corpus: {rk}")

        if not member:
            errors.append(f"line {idx} ({fname}): member must be '-', 'as_is', 'gz:', or archive path")
        elif member not in ("-", "as_is", "gz:") and (member.startswith("/") or ".." in member.split("/")):
            errors.append(f"line {idx} ({fname}): unsafe archive member {member!r}")

        if lic not in ALLOWED_LICENSES:
            errors.append(f"line {idx} ({fname}): disallowed license {lic!r}")
        if not sg:
            errors.append(f"line {idx} ({fname}): empty source_group")
        if not prov:
            errors.append(f"line {idx} ({fname}): empty provider")
        elif prov.lower() in ex_providers:
            errors.append(f"line {idx} ({fname}): provider collides with excluded manifest: {prov!r}")
        if not ISO_UTC_RE.match(ts):
            errors.append(f"line {idx} ({fname}): invalid collected_utc {ts!r}")
        if split != "holdout_v3":
            errors.append(f"line {idx} ({fname}): split must be 'holdout_v3', got {split!r}")

        haystack = " ".join((fname, url, sg, prov))
        for rx in excl_res:
            if rx.search(haystack):
                errors.append(f"line {idx} ({fname}): matches excluded pattern /{rx.pattern}/")

    if errors:
        raise ValueError("manifest validation failed:\n  - " + "\n  - ".join(errors))

    print(
        f"VALID: {len(rows)} files, {total_bytes:,} B ({total_bytes / (1024**3):.3f} GiB), "
        f"{len(cat_counts)} categories, {len({r['source_group'] for r in rows})} source_groups, "
        f"{len({r['provider'] for r in rows})} providers, "
        f"exclusions={len(ex_shas)} shas/{len(ex_urls)} urls/{len(ex_repo_keys)} repos/{len(ex_providers)} providers"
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

    if member == "as_is" or (member == "-" and not url_path.endswith(".gz")):
        if raw_dl.stat().st_size > max_b:
            raise ValueError(f"download exceeds max bytes {max_b}")
        shutil.copyfile(raw_dl, dest)
        return

    if member == "gz:" or (member == "-" and url_path.endswith(".gz")):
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
                print(f"cached {fname} ({expected_bytes:,} B)")
                continue
            raise ValueError(f"existing file {target} fails digest/size check: got {got}")

        with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
            tmp_dir = Path(tmp)
            dl_path = tmp_dir / "download.bin"
            extracted = tmp_dir / "extracted.bin"
            req = urllib.request.Request(r["url"], headers={"User-Agent": "prism-holdout-fetch/3.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                dl_size = 0
                with dl_path.open("wb") as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        dl_size += len(chunk)
                        if dl_size > MAX_DOWNLOAD_BYTES:
                            raise ValueError(f"{fname}: download exceeded {MAX_DOWNLOAD_BYTES} B safety cap")
                        f.write(chunk)
            extract_member(dl_path, r["url"], r["member"], extracted, expected_bytes)
            got_bytes = extracted.stat().st_size
            got_sha = sha256_file(extracted)
            if got_bytes != expected_bytes:
                raise ValueError(f"{fname}: size mismatch expected={expected_bytes} got={got_bytes}")
            if got_sha != expected_sha:
                raise ValueError(f"{fname}: sha256 mismatch expected={expected_sha} got={got_sha}")
            os.replace(extracted, target)
            print(f"fetched {fname} ({got_bytes:,} B, sha256 ok)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate and fetch sealed holdout-v3 benchmark inputs.")
    ap.add_argument("--manifest", type=Path, required=True, help="Path to holdout-v3 TSV manifest.")
    ap.add_argument("--out-dir", type=Path, default=Path("target/holdout-v3-data"), help="Output directory.")
    ap.add_argument(
        "--exclude-manifests",
        type=Path,
        nargs="*",
        default=[],
        help="Prior dev, holdout-v1, and holdout-v2 TSV manifests to exclude.",
    )
    ap.add_argument(
        "--exclude-dirs",
        type=Path,
        nargs="*",
        default=[],
        help="Optional local cached corpus dirs/files whose SHA-256 hashes must be excluded.",
    )
    ap.add_argument("--validate-manifest", action="store_true", help="Dry-run offline validation only.")
    ap.add_argument("--allow-pending-sha", action="store_true", help="Allow 'pending' sha256 in dry-run drafts.")
    ap.add_argument("--timeout", type=int, default=180, help="Per-file HTTP timeout in seconds.")
    args = ap.parse_args()

    if args.allow_pending_sha and not args.validate_manifest:
        ap.error("--allow-pending-sha is only valid with --validate-manifest")

    try:
        rows = validate_manifest(
            args.manifest,
            args.exclude_manifests,
            args.exclude_dirs,
            allow_pending_sha=args.allow_pending_sha,
        )
        if args.validate_manifest:
            return 0
        fetch_all(rows, args.out_dir, args.timeout)
    except (ValueError, OSError, zipfile.BadZipFile, tarfile.TarError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
