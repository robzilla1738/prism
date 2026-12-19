#!/usr/bin/env python3
"""Prism Phase-01 benchmark suite (Python 3 standard library only).

Separates four honest, reproducible benchmark dimensions with zero downloads,
zero pip installs, deterministic seeds, and SHA-256 byte-exact restore checks
on every single timed encode/decode run:

  1. Single-file / whole-archive codec performance (no history, no training)
  2. Container & structured-data performance (PDF, ZIP, TAR, gzip, JSONL, CSV)
  3. Multi-revision history retention (separate ZIPs / separate .pzm / tar+gz /
     tar+xz / prism pack / optional prism-vault, restic, borg)
  4. Partial / range-read latency (`prism cat --range` at start & middle offsets
     on direct-chunk vs stateful/compressible entries)

Competitors are auto-detected from PATH and reported honestly with exact tool
versions. Missing external tools are listed explicitly as ``missing`` — never
fabricated or extrapolated.

Usage:
  python3 lab/bench.py [--prism PATH] [--levels 1,3,6,9] [--reps 5]
                       [--range-reps 7] [--seed 20261218]
                       [--out lab/results.json] [--markdown lab/REPORT.md]
                       [--no-build] [--keep-temp]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
MAX_TOTAL_CORPUS_BYTES = 50 * 1024 * 1024
DEFAULT_SEED = 20261218
DEFAULT_REPS = 5
DEFAULT_RANGE_REPS = 7

# --------------------------------------------------------------------------
# Deterministic corpus generators (fixed seeds; no hash(), no clock, no net)
# --------------------------------------------------------------------------

def _make_prose_vocab() -> tuple[list[str], list[float]]:
    common = (
        "the of and to a in that is was he for it with as his on be at by i this "
        "had not are but from or have an they which one you were her all she there "
        "would their we him been has when who will more no if out so said what up "
        "its about into than them can only other new some could time these two may "
        "then do first any my now such like our over man me even most made after "
        "also did many before must through back years where much your way well down "
        "should because each just those people how too little state good very make "
        "world still own see men work long get here between both life being under "
        "never day same another know while last might us great old year off come "
        "since against go came right used take three small place system data file "
        "line read write test build code path name size cost byte tree node park"
    ).split()
    content = (
        "archive compression algorithm benchmark verification checksum latency "
        "throughput memory dictionary entropy window stream record frame header "
        "footer index offset payload cluster container boundary manifest snapshot "
        "revision history delta rename collision digest signature canonical literal "
        "predictor residual encoder decoder pipeline schedule worker thread queue "
        "socket kernel buffer page cache sector storage volume partition replica "
        "network packet router gateway client server protocol format schema parser "
        "compiler linker runtime profile sample metric report matrix variance "
        "median quartile percentile baseline regression improvement tradeoff limit "
        "budget threshold guard policy safety audit integrity corruption recovery "
        "parity mirror journal checkpoint transaction commit rollback lock unlock "
        "directory folder symlink mount device image video audio graphic vector "
        "polygon matrix scalar tensor float integer string boolean symbol token "
        "grammar syntax module package library crate function method struct trait "
        "error warning notice debug trace logging monitoring alerting dashboard "
        "deployment container cluster region zone availability reliability outage "
        "capacity scaling sharding balancing failover migration upgrade downgrade "
        "documentation manual specification appendix tutorial example exercise "
        "question answer hypothesis evidence conclusion analysis experiment trial "
        "laboratory instrument observer calendar quarter century decade morning "
        "evening harbor valley mountain river forest desert island meadow canyon "
        "bridge tunnel highway railway station airport market bakery garden library "
        "museum gallery theater concert studio kitchen lantern compass anchor sail "
        "engine turbine generator battery circuit sensor antenna mirror prism lens "
        "crystal fiber copper silver carbon silicon oxygen nitrogen helium granite "
        "quartz amber velvet cotton linen timber cedar willow maple spruce poplar "
        "falcon heron sparrow turtle salmon badger otter beaver rabbit fox wolf "
        "orchard harvest vineyard grain barley wheat clover saffron pepper ginger "
        "cinnamon almond walnut olive honey kettle teapot saucer napkin blanket "
        "pillow curtain carpet window doorway hallway staircase balcony terrace"
    ).split()
    vocab = common + content
    # Zipf-like weights so common words appear frequently and content words
    # appear realistically with moderate repetition.
    weights = [1.0 / ((i + 1) ** 0.72) for i in range(len(vocab))]
    return vocab, weights


_PROSE_VOCAB, _PROSE_WEIGHTS = _make_prose_vocab()


def _gen_prose_paragraph(rng: random.Random, min_sent: int = 3, max_sent: int = 7) -> str:
    sents = []
    for _ in range(rng.randint(min_sent, max_sent)):
        n = rng.randint(8, 22)
        words = rng.choices(_PROSE_VOCAB, weights=_PROSE_WEIGHTS, k=n)
        # Insert occasional punctuation, numbers, and varied endings.
        if n > 10 and rng.random() < 0.55:
            comma_at = rng.randint(3, n - 4)
            words[comma_at] = words[comma_at] + ","
        if rng.random() < 0.22:
            num_at = rng.randint(2, n - 2)
            words[num_at] = str(rng.randint(12, 9840))
        if rng.random() < 0.14:
            q_at = rng.randint(1, n - 2)
            words[q_at] = f'"{words[q_at]}"'
        words[0] = words[0].capitalize()
        end = rng.choices([".", ".", ".", ".", "?", "!"], k=1)[0]
        sents.append(" ".join(words) + end)
    return " ".join(sents)


def gen_text_prose(rng: random.Random) -> dict[str, bytes]:
    sections = []
    total = 0
    sec_idx = 0
    while total < 280 * 1024:
        header = f"## Chapter {sec_idx + 1}: Field Notes ({1980 + (sec_idx % 46)})\n\n"
        paras = [_gen_prose_paragraph(rng) for _ in range(rng.randint(3, 6))]
        chunk = header + "\n\n".join(paras) + "\n\n"
        sections.append(chunk)
        total += len(chunk)
        sec_idx += 1
    return {"prose.txt": "".join(sections).encode("utf-8")}


def gen_source_like(rng: random.Random) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    # Rust-like files
    for m in range(4):
        lines = [f"// Synthetic Rust module {m}", "use std::io::{self, Read};", ""]
        for i in range(220):
            kind = i % 8
            if kind == 0:
                lines.append(f"pub fn process_frame_{m}_{i}(buf: &[u8]) -> Result<usize, &'static str> {{")
            elif kind == 1:
                lines.append(f"    let tag = buf.get({i % 16}).copied().unwrap_or(0);")
            elif kind == 2:
                lines.append(f"    if tag == 0x{rng.randrange(256):02x} {{ return Err(\"invalid tag\"); }}")
            elif kind == 3:
                lines.append(f"    let acc = buf.iter().fold({i}usize, |a, &b| a.wrapping_add(b as usize));")
            elif kind == 4:
                lines.append(f"    // verify boundary invariant for frame {i}")
            elif kind == 5:
                lines.append(f"    let limit = (acc % 4096).max({(i % 7) + 1});")
            elif kind == 6:
                lines.append("    Ok(limit)")
            else:
                lines.append("}")
        files[f"rust/module_{m}.rs"] = ("\n".join(lines) + "\n").encode("utf-8")

    # TypeScript-like files
    for m in range(4):
        lines = [f"// Synthetic TypeScript service {m}", "export interface RecordRow { id: string; score: number; }", ""]
        for i in range(180):
            kind = i % 7
            if kind == 0:
                lines.append(f"export function transformRow{m}_{i}(row: RecordRow): RecordRow {{")
            elif kind == 1:
                lines.append(f"  const weight = {rng.randint(1, 9)} / 10;")
            elif kind == 2:
                lines.append("  const score = Number((row.score * weight).toFixed(4));")
            elif kind == 3:
                lines.append(f"  if (!row.id.startsWith(\"r-\")) throw new Error(\"bad id {i}\");")
            elif kind == 4:
                lines.append(f"  return {{ ...row, score: score + {i % 13} }};")
            elif kind == 5:
                lines.append("}")
            else:
                lines.append(f"// stage {i}: normalized score guard")
        files[f"ts/service_{m}.ts"] = ("\n".join(lines) + "\n").encode("utf-8")

    # Python-like files
    for m in range(4):
        lines = [f'"""Synthetic Python worker {m}."""', "from dataclasses import dataclass", ""]
        for i in range(180):
            kind = i % 6
            if kind == 0:
                lines.append(f"def compute_bucket_{m}_{i}(values: list[int]) -> int:")
            elif kind == 1:
                lines.append(f"    \"\"\"Aggregate bucket {i} with deterministic modulo.\"\"\"")
            elif kind == 2:
                lines.append(f"    total = sum(v * {(i % 11) + 1} for v in values)")
            elif kind == 3:
                lines.append(f"    return total % {10007 + i}")
            elif kind == 4:
                lines.append("")
            else:
                lines.append(f"# invariant check {i}: non-negative bucket id")
        files[f"py/worker_{m}.py"] = ("\n".join(lines) + "\n").encode("utf-8")
    return files


def _jsonl_bytes(rng: random.Random, n_lines: int) -> bytes:
    regions = ("us-east-1", "us-west-2", "eu-central-1", "ap-south-1")
    statuses = ("COMPLETED", "ACTIVE", "FAILED", "QUEUED")
    out = []
    for i in range(n_lines):
        out.append(
            '{"ts":%d,"id":"evt-%06d","region":"%s","status":"%s","lat":%.6f,"lon":%.6f,"ms":%d}\n'
            % (
                1766061000 + i * 5,
                i,
                regions[i % len(regions)],
                statuses[rng.randrange(len(statuses))],
                33.5 + rng.random(),
                -86.8 - rng.random(),
                rng.randint(1, 900),
            )
        )
    return "".join(out).encode("utf-8")


def gen_jsonl_telemetry(rng: random.Random) -> dict[str, bytes]:
    return {"telemetry.jsonl": _jsonl_bytes(rng, 3500)}


def _csv_bytes(rng: random.Random, n_rows: int) -> bytes:
    lines = ["ts,sensor_id,temp_c,humidity_pct,pressure_hpa,co_ppm"]
    for i in range(n_rows):
        lines.append(
            "%d,S-%03d,%.3f,%.2f,%.2f,%d"
            % (
                1766061000 + i * 60,
                i % 48,
                18.0 + 9.0 * (i % 97) / 97.0 + rng.random() * 0.05,
                30.0 + (i % 61),
                1000.0 + (i % 37) * 0.13,
                (i * 7) % 41,
            )
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def gen_csv_numeric(rng: random.Random) -> dict[str, bytes]:
    return {"sensors.csv": _csv_bytes(rng, 7000)}


def gen_random_binary(rng: random.Random) -> dict[str, bytes]:
    return {"random.bin": rng.randbytes(256 * 1024)}


def gen_repeated_pattern(rng: random.Random) -> dict[str, bytes]:
    block = bytes(rng.randrange(256) for _ in range(4096))
    out = bytearray()
    k = 0
    while len(out) < 512 * 1024:
        out.extend(block)
        out.extend(f"block-{k:05d}\n".encode("ascii"))
        k += 1
    return {"repeated.bin": bytes(out[: 512 * 1024])}


def gen_already_compressed_gz(rng: random.Random) -> dict[str, bytes]:
    plain = _jsonl_bytes(rng, 5000)
    return {"telemetry.jsonl.gz": gzip.compress(plain, compresslevel=6, mtime=0)}


def gen_mixed_desktop(rng: random.Random) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    # Small configs
    for i in range(5):
        files[f"config/app_{i}.toml"] = (
            f"[service]\nname = \"svc-{i}\"\nport = {8000 + i}\nworkers = {2 + (i % 4)}\n"
            f"log_level = \"info\"\nmetrics_enabled = true\n\n[storage]\n"
            f"retention_days = {30 + i * 7}\nmax_cache_mb = {128 * (i + 1)}\n"
        ).encode("utf-8")
    # Tiny files
    for i in range(6):
        files[f"tiny/flag_{i}.txt"] = ("" if i == 0 else f"ok-{i}\n").encode("utf-8")
    # Prose notes
    for i in range(3):
        body = "\n\n".join(_gen_prose_paragraph(rng, 4, 6) for _ in range(8))
        files[f"notes/meeting_{i}.md"] = (f"# Notes {i}\n\n{body}\n").encode("utf-8")
    # Small CSV tables
    files["tables/inventory.csv"] = _csv_bytes(rng, 1800)
    files["tables/events.jsonl"] = _jsonl_bytes(rng, 600)
    # Binary assets (incompressible blobs simulating thumbnails/fonts)
    files["assets/icon_a.bin"] = rng.randbytes(48 * 1024)
    files["assets/icon_b.bin"] = rng.randbytes(32 * 1024)
    # Slightly structured binary header + repeated payload
    files["cache/index.dat"] = (b"IDX1\x00\x01\x00\x00" + rng.randbytes(1024)) * 24
    return files


def gen_pdf_flate_bundle(rng: random.Random) -> dict[str, bytes]:
    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    objs: list[tuple[int, bytes]] = []
    page_ids: list[int] = []
    next_id = 3
    for pg in range(32):
        s_id = next_id
        p_id = next_id + 1
        next_id += 2
        page_ids.append(p_id)
        rows = []
        for row in range(220):
            rows.append(
                f"BT /F1 10 Tf 40 {750 - (row % 65) * 11} Td "
                f"(Quarterly telemetry p{pg + 1:02d} row {row:04d} sensor=S-{row % 48:02d} "
                f"temp={18 + (row % 11)}.{rng.randint(0, 99):02d}C "
                f"status={'OK' if row % 17 else 'WARN'} region=us-east-1) Tj ET"
            )
        raw_stream = ("\n".join(rows) + "\n").encode("ascii")
        comp = zlib.compress(raw_stream, 6)
        objs.append(
            (
                s_id,
                f"{s_id} 0 obj\n<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
                + comp
                + b"\nendstream\nendobj\n",
            )
        )
        objs.append(
            (
                p_id,
                f"{p_id} 0 obj\n<< /Type /Page /Parent 2 0 R /Contents {s_id} 0 R >>\nendobj\n".encode("ascii"),
            )
        )
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    all_objs = [
        (1, b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"),
        (2, f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>\nendobj\n".encode("ascii")),
    ] + objs
    all_objs.sort(key=lambda item: item[0])
    offs: dict[int, int] = {}
    for oid, body in all_objs:
        offs[oid] = len(pdf)
        pdf.extend(body)
    xref_off = len(pdf)
    pdf.extend(f"xref\n0 {len(all_objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for oid, _ in all_objs:
        pdf.extend(f"{offs[oid]:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(all_objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n".encode("ascii")
    )
    return {"telemetry_report.pdf": bytes(pdf)}


def _build_deterministic_zip(members: list[tuple[str, bytes, int]]) -> bytes:
    """Build a deterministic ZIP bytes blob with stored or deflated members."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data, compress_type in members:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = compress_type
            info.external_attr = 0o644 << 16
            if compress_type == zipfile.ZIP_DEFLATED:
                zf.writestr(info, data, compress_type=compress_type, compresslevel=6)
            else:
                zf.writestr(info, data, compress_type=compress_type)
    return buf.getvalue()


def gen_zip_container_revisions(rng: random.Random) -> dict[str, bytes]:
    shared_xml = (
        "<document>\n"
        + "\n".join(
            f'  <entry id="{i:04d}" cat="group-{i % 16}" state="ACTIVE" score="{(i * 17) % 1000}"/>'
            for i in range(1800)
        )
        + "\n</document>\n"
    ).encode("utf-8")
    shared_styles = ("style-rule { font-family: monospace; margin: 4px; }\n" * 400).encode("utf-8")
    shared_blob = rng.randbytes(40 * 1024)
    files: dict[str, bytes] = {}
    for rev in range(1, 5):
        # One deflated member mutates slightly per revision; others remain identical.
        mutated_xml = shared_xml.replace(
            f'id="{rev * 120:04d}"'.encode("ascii"),
            f'id="{rev * 120:04d}" rev="{rev}"'.encode("ascii"),
            1,
        )
        members = [
            ("word/document.xml", mutated_xml, zipfile.ZIP_DEFLATED),
            ("word/styles.xml", shared_styles, zipfile.ZIP_DEFLATED),
            ("word/media/asset.bin", shared_blob, zipfile.ZIP_STORED),
            (
                "docProps/meta.xml",
                f"<meta><revision>{rev}</revision><author>bench</author></meta>\n".encode("utf-8"),
                zipfile.ZIP_STORED,
            ),
        ]
        files[f"bundle_rev{rev}.zip"] = _build_deterministic_zip(members)
    return files


def _mutate_lines(base: list[str], rng: random.Random, frac: float, rev: int) -> list[str]:
    out = []
    for line in base:
        if rng.random() < frac:
            out.append(line.replace("value", f"value_r{rev}_{rng.randint(0, 9999)}"))
        else:
            out.append(line)
    return out


def gen_project_history(rng: random.Random) -> dict[str, bytes]:
    """6-revision synthetic project: unchanged files, renames, small edits, new files."""
    main_base = [
        f"pub const VALUE_{i}: u32 = {i * 31 % 100003}; // module state value {i}"
        for i in range(1400)
    ]
    utils_bytes = (
        "\n".join(
            f"pub fn helper_{i}(x: u64) -> u64 {{ x.wrapping_mul({i * 2 + 1}) }}"
            for i in range(500)
        )
        + "\n"
    ).encode("utf-8")
    config_bytes = (
        "[project]\nname = \"prism-sample\"\nedition = \"2021\"\n\n"
        + "\n".join(f"flag_{i} = true" for i in range(120))
        + "\n"
    ).encode("utf-8")
    shared_jsonl = _jsonl_bytes(rng, 900)
    license_bytes = (_gen_prose_paragraph(rng, 5, 7) + "\n") * 20

    files: dict[str, bytes] = {}
    main_cur = main_base
    changelog_lines = ["# Changelog", ""]

    for rev in range(1, 7):
        prefix = f"rev{rev}"
        if rev > 1:
            main_cur = _mutate_lines(main_cur, rng, 0.025, rev)
        changelog_lines.append(f"## v0.{rev}.0 — revision {rev} incremental update")
        files[f"{prefix}/src/main.rs"] = ("\n".join(main_cur) + "\n").encode("utf-8")
        files[f"{prefix}/data/shared_data.jsonl"] = shared_jsonl  # unchanged across all 6
        files[f"{prefix}/LICENSE.txt"] = license_bytes.encode("utf-8")  # unchanged across all 6
        files[f"{prefix}/CHANGELOG.md"] = ("\n".join(changelog_lines) + "\n").encode("utf-8")
        # Rename 1: src/utils.rs -> src/helpers.rs at rev 3 (identical content)
        if rev < 3:
            files[f"{prefix}/src/utils.rs"] = utils_bytes
        else:
            files[f"{prefix}/src/helpers.rs"] = utils_bytes
        # Rename 2: config/app.toml -> config/settings.toml at rev 5 (identical content)
        if rev < 5:
            files[f"{prefix}/config/app.toml"] = config_bytes
        else:
            files[f"{prefix}/config/settings.toml"] = config_bytes
        # New files introduced at rev 2, 4, 6
        if rev >= 2:
            files[f"{prefix}/migrations/002_init.sql"] = (
                "CREATE TABLE events (id INTEGER PRIMARY KEY, ts INTEGER, payload TEXT);\n" * 60
            ).encode("utf-8")
        if rev >= 4:
            files[f"{prefix}/docs/design_v4.md"] = (
                "# Design Notes v4\n\n" + "\n\n".join(_gen_prose_paragraph(rng) for _ in range(6)) + "\n"
            ).encode("utf-8")
        if rev >= 6:
            files[f"{prefix}/tests/regression_v6.py"] = (
                "\n".join(f"def test_case_{i}(): assert ({i} + 1) > {i}" for i in range(180)) + "\n"
            ).encode("utf-8")
    return files


CORPORA: list[tuple[str, str, Callable[[random.Random], dict[str, bytes]]]] = [
    # Family 1: Single-file codec / whole-archive (no history, no training)
    ("text_prose", "single_file_codec", gen_text_prose),
    ("source_like", "single_file_codec", gen_source_like),
    ("random_binary", "single_file_codec", gen_random_binary),
    ("repeated_pattern", "single_file_codec", gen_repeated_pattern),
    ("mixed_desktop", "single_file_codec", gen_mixed_desktop),
    # Family 2: Container & structured-data performance
    ("jsonl_telemetry", "container_structured", gen_jsonl_telemetry),
    ("csv_numeric", "container_structured", gen_csv_numeric),
    ("already_compressed_gz", "container_structured", gen_already_compressed_gz),
    ("pdf_flate_bundle", "container_structured", gen_pdf_flate_bundle),
    ("zip_container_revisions", "container_structured", gen_zip_container_revisions),
    # Family 3: Multi-revision history retention
    ("project_history", "history_retention", gen_project_history),
]

FAMILY_TITLES = {
    "single_file_codec": "Single-file codec / whole-archive (no history, no training)",
    "container_structured": "Container & structured-data performance",
    "history_retention": "Multi-revision history retention",
}

RANGE_TARGETS = [
    ("random_binary", "random.bin", "direct-chunk / incompressible control"),
    ("jsonl_telemetry", "telemetry.jsonl", "structured compressible"),
    ("text_prose", "prose.txt", "stateful prose compressible"),
    ("repeated_pattern", "repeated.bin", "high-redundancy compressible"),
    ("pdf_flate_bundle", "telemetry_report.pdf", "peeled PDF Flate container"),
    ("already_compressed_gz", "telemetry.jsonl.gz", "peeled gzip container"),
]

# --------------------------------------------------------------------------
# Helpers: hashing, stats, subprocess timing + RSS
# --------------------------------------------------------------------------

def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot_dir(root: Path) -> dict[str, str]:
    snap: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            snap[p.relative_to(root).as_posix()] = sha256_hex(p.read_bytes())
    return snap


def write_corpus(root: Path, files: dict[str, bytes]) -> None:
    for rel, data in files.items():
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


def write_deterministic_tar(tar_path: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(tar_path, "w") as tf:
        for rel in sorted(files):
            data = files[rel]
            info = tarfile.TarInfo(rel)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(data))


def verify_tar_bytes(tar_bytes_path: Path, expected: dict[str, str]) -> bool:
    with tarfile.open(tar_bytes_path, "r:") as tf:
        actual: dict[str, str] = {}
        for member in tf.getmembers():
            if member.isfile():
                fh = tf.extractfile(member)
                assert fh is not None
                actual[member.name] = sha256_hex(fh.read())
    return actual == expected


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize_times(samples: list[float]) -> dict[str, float]:
    s = sorted(samples)
    med = statistics.median(s)
    q1 = _percentile(s, 25.0)
    q3 = _percentile(s, 75.0)
    return {
        "median": round(med, 6),
        "iqr": round(q3 - q1, 6),
        "min": round(s[0], 6),
        "max": round(s[-1], 6),
    }


def mib_per_sec(raw_bytes: int, seconds: float) -> float:
    if seconds <= 0:
        return 0.0
    return round((raw_bytes / (1024.0 * 1024.0)) / seconds, 2)


def _read_proc_vmhwm(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1])
    except OSError:
        return None
    return None


def _has_proc_status() -> bool:
    return os.path.isfile("/proc/self/status")


def run_cmd_measured(
    cmd: list[str],
    *,
    stdin_path: Path | None = None,
    stdout_path: Path | None = None,
    stderr_path: Path | None = None,
    cwd: Path | None = None,
    time_bin: str | None = None,
    probe_rss: bool = False,
) -> tuple[int, float, int | None, str, str]:
    """Run subprocess measuring exact wall time (and optionally true child peak RSS).

    When ``probe_rss=True``:
      - On Linux (``/proc/<pid>/status``), polls ``VmHWM`` directly so child RSS
        is NOT contaminated by the parent Python process's ``fork()`` high-water
        mark (``wait4().ru_maxrss`` inherits parent ``maxrss`` on Linux).
      - If a child exits before the first sample completes (<0.5 ms), returns
        ``None`` with ``rss_method="proc_vmhwm_subms"`` instead of reporting a
        bogus floor.
      - Falls back to ``/usr/bin/time -v`` or ``unavailable`` off Linux.
    """
    stdin_f = open(stdin_path, "rb") if stdin_path else subprocess.DEVNULL
    owns_stdout = stdout_path is not None
    owns_stderr = stderr_path is not None
    if stdout_path is not None:
        stdout_f = open(stdout_path, "wb")
    else:
        stdout_f = tempfile.TemporaryFile()
    if stderr_path is not None:
        stderr_f = open(stderr_path, "wb")
    else:
        stderr_f = tempfile.TemporaryFile()

    rss_kb: int | None = None
    rss_method = "not_probed"
    use_proc = probe_rss and _has_proc_status()
    use_time = probe_rss and (not use_proc) and bool(time_bin)

    full_cmd = [time_bin, "-v", *cmd] if use_time and time_bin else cmd

    try:
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            full_cmd,
            stdin=stdin_f,
            stdout=stdout_f,
            stderr=stderr_f,
            cwd=str(cwd) if cwd else None,
        )
        if use_proc:
            peak = 0
            samples = 0
            while proc.poll() is None:
                val = _read_proc_vmhwm(proc.pid)
                if val is not None and val > peak:
                    peak = val
                    samples += 1
                time.sleep(0.00025)
            elapsed = time.perf_counter() - t0
            rc = proc.returncode if proc.returncode is not None else proc.wait()
            # Filter out tiny pre-execve snapshots (<512 KB for real tools when only 1 sample fired).
            if peak > 512:
                rss_kb = peak
                rss_method = "proc_vmhwm"
            else:
                rss_kb = None
                rss_method = "proc_vmhwm_subms"
        else:
            rc = proc.wait()
            elapsed = time.perf_counter() - t0
    finally:
        if stdin_path and not isinstance(stdin_f, int):
            stdin_f.close()
        if owns_stdout:
            stdout_f.close()
        if owns_stderr:
            stderr_f.close()

    stderr_text = ""
    if not owns_stderr:
        stderr_f.seek(0)
        stderr_text = stderr_f.read().decode("utf-8", errors="replace")
        stderr_f.close()
    elif stderr_path is not None:
        stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")

    if not owns_stdout:
        stdout_f.close()

    if use_time:
        m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr_text)
        if m:
            rss_kb = int(m.group(1))
            rss_method = "usr_bin_time_v"
        else:
            rss_method = "unavailable"
    elif probe_rss and not use_proc:
        rss_method = "unavailable"

    return rc, elapsed, rss_kb, rss_method, stderr_text


# --------------------------------------------------------------------------
# Environment & competitor discovery
# --------------------------------------------------------------------------

def get_cmd_version(cmd: list[str], match_substr: str | None = None) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        text = (proc.stdout or proc.stderr or "").strip()
        if not text:
            return None
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if match_substr:
            for s in lines:
                if match_substr.lower() in s.lower():
                    return s
        return lines[0] if lines else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def get_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                _, _, val = line.partition(":")
                if val.strip():
                    return val.strip()
    return platform.processor() or "unknown"


def get_git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "unknown"


def find_or_build_prism(args: argparse.Namespace) -> Path:
    candidates: list[Path] = []
    if args.prism:
        candidates.append(Path(args.prism))
    if os.environ.get("PRISM_BIN"):
        candidates.append(Path(os.environ["PRISM_BIN"]))
    target_dir = os.environ.get("CARGO_TARGET_DIR")
    if target_dir:
        candidates.append(Path(target_dir) / "release" / "prism")
    candidates.append(REPO_ROOT / "target" / "release" / "prism")
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c.resolve()
    if args.no_build:
        raise SystemExit(
            "no prism binary found (checked --prism, $PRISM_BIN, "
            "$CARGO_TARGET_DIR/release/prism, target/release/prism) and "
            "--no-build was given; build with: cargo build --release -p prism-cli"
        )
    print("building prism release binary (cargo build --release --offline -p prism-cli) ...", file=sys.stderr)
    subprocess.run(
        ["cargo", "build", "--release", "--offline", "-p", "prism-cli"],
        cwd=REPO_ROOT,
        check=True,
    )
    built = (Path(target_dir) / "release" / "prism") if target_dir else (REPO_ROOT / "target" / "release" / "prism")
    if not (built.is_file() and os.access(built, os.X_OK)):
        raise SystemExit(f"cargo build finished but prism binary not found at {built}")
    return built.resolve()


def detect_competitors(prism: Path) -> dict[str, dict]:
    """Detect installed CLI and stdlib competitors without fabricating missing ones."""
    def probe(name: str, bins: list[str], version_args: list[str], note: str, match: str | None = None) -> dict:
        found = None
        for b in bins:
            w = shutil.which(b)
            if w:
                found = w
                break
        if found:
            ver = get_cmd_version([found, *version_args], match_substr=match)
            return {
                "status": "available",
                "backend": "cli",
                "binary": Path(found).name,
                "version": ver,
                "note": note,
            }
        return {
            "status": "missing",
            "backend": "cli",
            "binary": None,
            "version": None,
            "note": note,
        }

    prism_vault_bin = shutil.which("prism-vault")
    if not prism_vault_bin:
        sibling = prism.parent / "prism-vault"
        if sibling.is_file() and os.access(sibling, os.X_OK):
            prism_vault_bin = str(sibling)

    comp = {
        "zipfile": {
            "status": "available",
            "backend": "stdlib",
            "binary": "python3:zipfile",
            "version": sys.version.split()[0],
            "note": "Python stdlib zipfile (ZIP_DEFLATED level 6)",
        },
        "tar+gz (stdlib)": {
            "status": "available",
            "backend": "stdlib",
            "binary": "python3:tarfile",
            "version": sys.version.split()[0],
            "note": "Python stdlib tarfile (w:gz level 6)",
        },
        "tar+xz (stdlib)": {
            "status": "available",
            "backend": "stdlib",
            "binary": "python3:tarfile/lzma",
            "version": sys.version.split()[0],
            "note": "Python stdlib tarfile (w:xz preset 6)",
        },
        "gzip": probe("gzip", ["gzip"], ["--version"], "CLI gzip levels 6 & 9 (direct single-file or tar stream)"),
        "xz": probe("xz", ["xz"], ["--version"], "CLI xz levels 6 & 9 (direct single-file or tar stream)"),
        "zip": probe("zip", ["zip"], ["-v"], "CLI Info-ZIP level 6 (requires unzip for verified restore)", match="This is Zip"),
        "unzip": probe("unzip", ["unzip"], ["-v"], "CLI unzip verifier paired with zip"),
        "tar": probe("tar", ["tar"], ["--version"], "GNU/BSD tar for inspection metadata"),
        "zstd": probe("zstd", ["zstd"], ["--version"], "Optional CLI zstd levels 3 & 19"),
        "lz4": probe("lz4", ["lz4"], ["--version"], "Optional CLI lz4 default level"),
        "brotli": probe("brotli", ["brotli"], ["--version"], "Optional CLI brotli level 6"),
        "7z": probe("7z", ["7zz", "7z"], [], "Optional CLI 7-Zip LZMA2"),
        "restic": probe("restic", ["restic"], ["version"], "Optional history retention competitor"),
        "borg": probe("borg", ["borg"], ["--version"], "Optional history retention competitor"),
        "prism-vault": {
            "status": "available" if prism_vault_bin else "missing",
            "backend": "cli",
            "binary": Path(prism_vault_bin).name if prism_vault_bin else None,
            "version": get_cmd_version([prism_vault_bin, "--version"]) if prism_vault_bin else None,
            "note": "Optional Prism snapshot vault CLI (currently library-only crate)",
        },
    }
    return comp


# --------------------------------------------------------------------------
# Benchmark runners (encode + decode + SHA-256 verification on every rep)
# --------------------------------------------------------------------------

def make_task_specs(
    prism: Path,
    levels: list[int],
    competitors: dict[str, dict],
    corpus_name: str,
    family: str,
    files: dict[str, bytes],
    src_dir: Path,
    tar_path: Path,
    work_dir: Path,
    expected: dict[str, str],
    time_bin: str | None,
) -> list[dict]:
    """Build runnable (encode, decode+verify) benchmark task descriptors."""
    is_single = len(files) == 1
    single_name = next(iter(files)) if is_single else ""
    single_path = src_dir / single_name if is_single else tar_path
    container_kind = "direct" if is_single else "tar"

    tasks: list[dict] = []

    # 1. Prism levels
    for lvl in levels:
        key = f"prism-L{lvl}"
        pzm_path = work_dir / f"{key}.pzm"
        out_dir = work_dir / f"{key}-unpack"

        def _make_prism_fn(level: int, pzm: Path, udir: Path):
            def _run(probe_rss: bool = False) -> dict:
                rc, enc_s, enc_rss, enc_meth, err = run_cmd_measured(
                    [str(prism), "pack", str(src_dir), str(pzm), "--level", str(level), "--verify"],
                    time_bin=time_bin,
                    probe_rss=probe_rss,
                )
                if rc != 0:
                    raise RuntimeError(f"prism pack L{level} failed on {corpus_name}: {err}")
                size = pzm.stat().st_size
                if udir.exists():
                    shutil.rmtree(udir)
                rc2, dec_s, dec_rss, _, err2 = run_cmd_measured(
                    [str(prism), "unpack", str(pzm), str(udir)],
                    time_bin=time_bin,
                    probe_rss=probe_rss,
                )
                if rc2 != 0:
                    raise RuntimeError(f"prism unpack L{level} failed on {corpus_name}: {err2}")
                if snapshot_dir(udir) != expected:
                    raise RuntimeError(f"prism L{level} SHA-256 mismatch on {corpus_name}")
                return {
                    "bytes": size,
                    "encode_s": enc_s,
                    "decode_s": dec_s,
                    "encode_rss_kb": enc_rss,
                    "decode_rss_kb": dec_rss,
                    "rss_method": enc_meth,
                    "verified_sha256": True,
                }
            return _run

        tasks.append({
            "key": key,
            "is_prism": True,
            "level": lvl,
            "container": "pzm",
            "backend": "cli",
            "run": _make_prism_fn(lvl, pzm_path, out_dir),
        })

    # 2. Stdlib baselines (always available, honestly labeled)
    zip_stdlib_path = work_dir / "stdlib-deflated6.zip"

    def _run_zipfile(probe_rss: bool = False) -> dict:
        t0 = time.perf_counter()
        with zipfile.ZipFile(zip_stdlib_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for rel in sorted(files):
                info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                zf.writestr(info, files[rel], compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        enc_s = time.perf_counter() - t0
        size = zip_stdlib_path.stat().st_size

        t1 = time.perf_counter()
        with zipfile.ZipFile(zip_stdlib_path) as zf:
            actual = {name: sha256_hex(zf.read(name)) for name in zf.namelist()}
        dec_s = time.perf_counter() - t1
        if actual != expected:
            raise RuntimeError(f"zipfile SHA-256 mismatch on {corpus_name}")
        return {
            "bytes": size,
            "encode_s": enc_s,
            "decode_s": dec_s,
            "encode_rss_kb": None,
            "decode_rss_kb": None,
            "rss_method": "in_process_stdlib",
            "verified_sha256": True,
        }

    tasks.append({
        "key": "zipfile-deflated-6",
        "is_prism": False,
        "container": "zip",
        "backend": "stdlib",
        "run": _run_zipfile,
    })

    for label, mode, ext, kw in (
        ("tar+gz-6 (stdlib)", "w:gz", "tar.gz", {"compresslevel": 6}),
        ("tar+xz-6 (stdlib)", "w:xz", "tar.xz", {"preset": 6}),
    ):
        arch_path = work_dir / f"stdlib-{ext}"

        def _make_tar_fn(apath: Path, m: str, kwargs: dict, lbl: str):
            def _run(probe_rss: bool = False) -> dict:
                t0 = time.perf_counter()
                with tarfile.open(apath, m, **kwargs) as tf:
                    for rel in sorted(files):
                        data = files[rel]
                        info = tarfile.TarInfo(rel)
                        info.size = len(data)
                        info.mtime = 0
                        info.mode = 0o644
                        tf.addfile(info, io.BytesIO(data))
                enc_s = time.perf_counter() - t0
                size = apath.stat().st_size

                t1 = time.perf_counter()
                with tarfile.open(apath, "r:*") as tf:
                    actual: dict[str, str] = {}
                    for member in tf.getmembers():
                        if member.isfile():
                            fh = tf.extractfile(member)
                            assert fh is not None
                            actual[member.name] = sha256_hex(fh.read())
                dec_s = time.perf_counter() - t1
                if actual != expected:
                    raise RuntimeError(f"{lbl} SHA-256 mismatch on {corpus_name}")
                return {
                    "bytes": size,
                    "encode_s": enc_s,
                    "decode_s": dec_s,
                    "encode_rss_kb": None,
                    "decode_rss_kb": None,
                    "rss_method": "in_process_stdlib",
                    "verified_sha256": True,
                }
            return _run

        tasks.append({
            "key": label,
            "is_prism": False,
            "container": "tar",
            "backend": "stdlib",
            "run": _make_tar_fn(arch_path, mode, kw, label),
        })

    # 3. Helper for stream CLI codecs (gzip, xz, zstd, lz4, brotli)
    def add_stream_codec(key: str, enc_cmd: list[str], dec_cmd: list[str], ext: str):
        in_path = single_path
        out_arch = work_dir / f"{key.replace(' ', '_').replace('/', '_')}.{ext}"
        dec_out = work_dir / f"{key.replace(' ', '_').replace('/', '_')}.dec"

        def _run(probe_rss: bool = False) -> dict:
            rc, enc_s, enc_rss, enc_meth, err = run_cmd_measured(
                enc_cmd, stdin_path=in_path, stdout_path=out_arch, time_bin=time_bin, probe_rss=probe_rss
            )
            if rc != 0:
                raise RuntimeError(f"{key} encode failed on {corpus_name}: {err}")
            size = out_arch.stat().st_size

            rc2, dec_s, dec_rss, _, err2 = run_cmd_measured(
                dec_cmd, stdin_path=out_arch, stdout_path=dec_out, time_bin=time_bin, probe_rss=probe_rss
            )
            if rc2 != 0:
                raise RuntimeError(f"{key} decode failed on {corpus_name}: {err2}")

            if is_single:
                ok = sha256_hex(dec_out.read_bytes()) == expected[single_name]
            else:
                ok = verify_tar_bytes(dec_out, expected)
            if not ok:
                raise RuntimeError(f"{key} SHA-256 mismatch on {corpus_name}")
            return {
                "bytes": size,
                "encode_s": enc_s,
                "decode_s": dec_s,
                "encode_rss_kb": enc_rss,
                "decode_rss_kb": dec_rss,
                "rss_method": enc_meth,
                "verified_sha256": True,
            }

        tasks.append({
            "key": key,
            "is_prism": False,
            "container": container_kind,
            "backend": "cli",
            "run": _run,
        })

    if competitors["gzip"]["status"] == "available":
        gz = shutil.which("gzip")
        assert gz
        add_stream_codec("gzip-6 (cli)", [gz, "-6", "-c"], [gz, "-dc"], "gz")
        add_stream_codec("gzip-9 (cli)", [gz, "-9", "-c"], [gz, "-dc"], "gz")

    if competitors["xz"]["status"] == "available":
        xz = shutil.which("xz")
        assert xz
        add_stream_codec("xz-6 (cli)", [xz, "-6", "-T1", "-c"], [xz, "-dc"], "xz")
        add_stream_codec("xz-9 (cli)", [xz, "-9", "-T1", "-c"], [xz, "-dc"], "xz")

    if competitors["zstd"]["status"] == "available":
        zstd = shutil.which("zstd")
        assert zstd
        add_stream_codec("zstd-3 (cli)", [zstd, "-3", "-q", "-c"], [zstd, "-dq", "-c"], "zst")
        add_stream_codec("zstd-19 (cli)", [zstd, "-19", "-T1", "-q", "-c"], [zstd, "-dq", "-c"], "zst")

    if competitors["lz4"]["status"] == "available":
        lz4 = shutil.which("lz4")
        assert lz4
        add_stream_codec("lz4 (cli)", [lz4, "-q", "-c"], [lz4, "-dq", "-c"], "lz4")

    if competitors["brotli"]["status"] == "available":
        br = shutil.which("brotli")
        assert br
        add_stream_codec("brotli-6 (cli)", [br, "-q", "6", "-c"], [br, "-dc"], "br")

    if competitors["zip"]["status"] == "available" and competitors["unzip"]["status"] == "available":
        zip_bin = shutil.which("zip")
        unzip_bin = shutil.which("unzip")
        assert zip_bin and unzip_bin
        zip_cli_path = work_dir / "cli-infozip6.zip"
        unzip_dir = work_dir / "cli-unzip-out"

        def _run_zip_cli(probe_rss: bool = False) -> dict:
            if zip_cli_path.exists():
                zip_cli_path.unlink()
            rc, enc_s, enc_rss, enc_meth, err = run_cmd_measured(
                [zip_bin, "-r", "-q", "-6", str(zip_cli_path), "."],
                cwd=src_dir,
                time_bin=time_bin,
                probe_rss=probe_rss,
            )
            if rc != 0:
                raise RuntimeError(f"zip-6 (cli) failed on {corpus_name}: {err}")
            size = zip_cli_path.stat().st_size
            if unzip_dir.exists():
                shutil.rmtree(unzip_dir)
            unzip_dir.mkdir(parents=True)
            rc2, dec_s, dec_rss, _, err2 = run_cmd_measured(
                [unzip_bin, "-q", str(zip_cli_path), "-d", str(unzip_dir)],
                time_bin=time_bin,
                probe_rss=probe_rss,
            )
            if rc2 != 0:
                raise RuntimeError(f"unzip failed on {corpus_name}: {err2}")
            if snapshot_dir(unzip_dir) != expected:
                raise RuntimeError(f"zip-6 (cli) SHA-256 mismatch on {corpus_name}")
            return {
                "bytes": size,
                "encode_s": enc_s,
                "decode_s": dec_s,
                "encode_rss_kb": enc_rss,
                "decode_rss_kb": dec_rss,
                "rss_method": enc_meth,
                "verified_sha256": True,
            }

        tasks.append({
            "key": "zip-6 (cli)",
            "is_prism": False,
            "container": "zip",
            "backend": "cli",
            "run": _run_zip_cli,
        })

    if competitors["7z"]["status"] == "available":
        sz_bin = shutil.which("7zz") or shutil.which("7z")
        assert sz_bin
        sz_path = work_dir / "cli-7z.7z"
        sz_dir = work_dir / "cli-7z-out"

        def _run_7z(probe_rss: bool = False) -> dict:
            if sz_path.exists():
                sz_path.unlink()
            rc, enc_s, enc_rss, enc_meth, err = run_cmd_measured(
                [sz_bin, "a", "-t7z", "-mx=5", "-mmt=1", str(sz_path), "."],
                cwd=src_dir,
                time_bin=time_bin,
                probe_rss=probe_rss,
            )
            if rc != 0:
                raise RuntimeError(f"7z failed on {corpus_name}: {err}")
            size = sz_path.stat().st_size
            if sz_dir.exists():
                shutil.rmtree(sz_dir)
            sz_dir.mkdir(parents=True)
            rc2, dec_s, dec_rss, _, err2 = run_cmd_measured(
                [sz_bin, "x", "-y", f"-o{sz_dir}", str(sz_path)],
                time_bin=time_bin,
                probe_rss=probe_rss,
            )
            if rc2 != 0:
                raise RuntimeError(f"7z extract failed on {corpus_name}: {err2}")
            if snapshot_dir(sz_dir) != expected:
                raise RuntimeError(f"7z SHA-256 mismatch on {corpus_name}")
            return {
                "bytes": size,
                "encode_s": enc_s,
                "decode_s": dec_s,
                "encode_rss_kb": enc_rss,
                "decode_rss_kb": dec_rss,
                "rss_method": enc_meth,
                "verified_sha256": True,
            }

        tasks.append({
            "key": "7z-mx5 (cli)",
            "is_prism": False,
            "container": "7z",
            "backend": "cli",
            "run": _run_7z,
        })

    # 4. History-retention specific baselines (separate per-revision archives)
    if family == "history_retention":
        revs = sorted({rel.split("/", 1)[0] for rel in files if "/" in rel})
        rev_files = {
            r: {rel.split("/", 1)[1]: data for rel, data in files.items() if rel.startswith(r + "/")}
            for r in revs
        }

        def _run_separate_zips(probe_rss: bool = False) -> dict:
            total_bytes = 0
            enc_s = 0.0
            dec_s = 0.0
            rev_zips = []
            for r in revs:
                zp = work_dir / f"sep-{r}.zip"
                rev_zips.append((r, zp))
                t0 = time.perf_counter()
                with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                    for rel in sorted(rev_files[r]):
                        info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
                        info.compress_type = zipfile.ZIP_DEFLATED
                        info.external_attr = 0o644 << 16
                        zf.writestr(info, rev_files[r][rel], compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
                enc_s += time.perf_counter() - t0
                total_bytes += zp.stat().st_size

            actual: dict[str, str] = {}
            t1 = time.perf_counter()
            for r, zp in rev_zips:
                with zipfile.ZipFile(zp) as zf:
                    for name in zf.namelist():
                        actual[f"{r}/{name}"] = sha256_hex(zf.read(name))
            dec_s = time.perf_counter() - t1
            if actual != expected:
                raise RuntimeError("separate_zips-6 SHA-256 mismatch")
            return {
                "bytes": total_bytes,
                "encode_s": enc_s,
                "decode_s": dec_s,
                "encode_rss_kb": None,
                "decode_rss_kb": None,
                "rss_method": "in_process_stdlib",
                "verified_sha256": True,
            }

        tasks.append({
            "key": "separate_zips-6 (stdlib)",
            "is_prism": False,
            "container": "multi-zip",
            "backend": "stdlib",
            "run": _run_separate_zips,
        })

        def _run_separate_prism(probe_rss: bool = False) -> dict:
            total_bytes = 0
            enc_s = 0.0
            dec_s = 0.0
            max_enc_rss = 0
            max_dec_rss = 0
            rss_meth = "not_probed"
            for r in revs:
                r_src = src_dir / r
                pzm = work_dir / f"sep-{r}.pzm"
                udir = work_dir / f"sep-{r}-unpack"
                rc, e_s, e_rss, meth, err = run_cmd_measured(
                    [str(prism), "pack", str(r_src), str(pzm), "--level", "6", "--verify"],
                    time_bin=time_bin,
                    probe_rss=probe_rss,
                )
                if rc != 0:
                    raise RuntimeError(f"separate_prism-L6 pack failed on {r}: {err}")
                enc_s += e_s
                total_bytes += pzm.stat().st_size
                if probe_rss:
                    rss_meth = meth
                if e_rss is not None:
                    max_enc_rss = max(max_enc_rss, e_rss)
                if udir.exists():
                    shutil.rmtree(udir)
                rc2, d_s, d_rss, _, err2 = run_cmd_measured(
                    [str(prism), "unpack", str(pzm), str(udir)],
                    time_bin=time_bin,
                    probe_rss=probe_rss,
                )
                if rc2 != 0:
                    raise RuntimeError(f"separate_prism-L6 unpack failed on {r}: {err2}")
                dec_s += d_s
                if d_rss is not None:
                    max_dec_rss = max(max_dec_rss, d_rss)
                r_exp = {k.split("/", 1)[1]: v for k, v in expected.items() if k.startswith(r + "/")}
                if snapshot_dir(udir) != r_exp:
                    raise RuntimeError(f"separate_prism-L6 SHA-256 mismatch on {r}")
            return {
                "bytes": total_bytes,
                "encode_s": enc_s,
                "decode_s": dec_s,
                "encode_rss_kb": max_enc_rss or None,
                "decode_rss_kb": max_dec_rss or None,
                "rss_method": rss_meth,
                "verified_sha256": True,
            }

        tasks.append({
            "key": "separate_prism-L6",
            "is_prism": False,
            "container": "multi-pzm",
            "backend": "cli",
            "run": _run_separate_prism,
        })

    return tasks


def run_corpus_randomized(
    tasks: list[dict],
    raw_bytes: int,
    reps: int,
    order_rng: random.Random,
) -> tuple[dict[str, dict], list[str]]:
    """Run all tasks in randomized order per round; verify every rep."""
    buckets: dict[str, dict] = {
        t["key"]: {
            "is_prism": t["is_prism"],
            "level": t.get("level"),
            "container": t["container"],
            "backend": t["backend"],
            "sizes": [],
            "enc_times": [],
            "dec_times": [],
            "enc_rss": None,
            "dec_rss": None,
            "rss_method": "not_probed",
        }
        for t in tasks
    }
    first_round_order: list[str] = []
    for r in range(reps):
        round_tasks = list(tasks)
        order_rng.shuffle(round_tasks)
        if r == 0:
            first_round_order = [t["key"] for t in round_tasks]
        for t in round_tasks:
            res = t["run"](probe_rss=False)
            b = buckets[t["key"]]
            b["sizes"].append(res["bytes"])
            b["enc_times"].append(res["encode_s"])
            b["dec_times"].append(res["decode_s"])
            b["rss_method"] = res["rss_method"]

    # Dedicated untimed RSS probe pass so polling /proc/<pid>/status never
    # perturbs wall-clock encode/decode medians or IQRs.
    for t in tasks:
        if t["backend"] == "cli":
            probe_res = t["run"](probe_rss=True)
            b = buckets[t["key"]]
            b["enc_rss"] = probe_res["encode_rss_kb"]
            b["dec_rss"] = probe_res["decode_rss_kb"]
            b["rss_method"] = probe_res["rss_method"]

    summarized: dict[str, dict] = {}
    for key, b in buckets.items():
        # Sizes must be identical across deterministic reps; keep first and check variance.
        unique_sizes = sorted(set(b["sizes"]))
        enc_stats = summarize_times(b["enc_times"])
        dec_stats = summarize_times(b["dec_times"])
        size = unique_sizes[0]
        summarized[key] = {
            "is_prism": b["is_prism"],
            "level": b["level"],
            "container": b["container"],
            "backend": b["backend"],
            "bytes": size,
            "size_spread_bytes": unique_sizes[-1] - unique_sizes[0],
            "ratio_vs_raw": round(size / raw_bytes, 6) if raw_bytes else 1.0,
            "encode_seconds_median": enc_stats["median"],
            "encode_seconds_iqr": enc_stats["iqr"],
            "encode_seconds_min": enc_stats["min"],
            "encode_seconds_max": enc_stats["max"],
            "encode_mib_s": mib_per_sec(raw_bytes, enc_stats["median"]),
            "encode_peak_rss_kb": b["enc_rss"],
            "decode_seconds_median": dec_stats["median"],
            "decode_seconds_iqr": dec_stats["iqr"],
            "decode_seconds_min": dec_stats["min"],
            "decode_seconds_max": dec_stats["max"],
            "decode_mib_s": mib_per_sec(raw_bytes, dec_stats["median"]),
            "decode_peak_rss_kb": b["dec_rss"],
            "rss_method": b["rss_method"],
            "reps": reps,
            "verified_sha256": True,
        }
    return summarized, first_round_order


# --------------------------------------------------------------------------
# Range-read latency microbenchmark
# --------------------------------------------------------------------------

def bench_range_reads(
    prism: Path,
    work_root: Path,
    corpus_files: dict[str, dict[str, bytes]],
    levels: list[int],
    range_reps: int,
    order_rng: random.Random,
    time_bin: str | None,
) -> dict:
    lvl = 6 if 6 in levels else levels[len(levels) // 2]
    cases: list[dict] = []
    entries_meta: dict[str, dict] = {}

    for corpus_name, entry_name, label in RANGE_TARGETS:
        if corpus_name not in corpus_files or entry_name not in corpus_files[corpus_name]:
            continue
        pzm = work_root / corpus_name / "out" / f"prism-L{lvl}.pzm"
        if not pzm.is_file():
            continue
        raw = corpus_files[corpus_name][entry_name]
        # Read actual formula metadata from `prism inspect --json`.
        formula = "unknown"
        clusters = None
        proc = subprocess.run([str(prism), "inspect", str(pzm), "--json"], capture_output=True, text=True)
        if proc.returncode == 0:
            try:
                info = json.loads(proc.stdout)
                clusters = len(info.get("clusters", []))
                for f in info.get("files", []):
                    if f.get("path") == entry_name:
                        formula = str(f.get("formula", "unknown"))
                        break
            except json.JSONDecodeError:
                pass
        entries_meta[corpus_name] = {
            "entry": entry_name,
            "label": label,
            "raw_bytes": len(raw),
            "archive_bytes": pzm.stat().st_size,
            "formula": formula,
            "clusters": clusters,
            "level": lvl,
        }
        mid_off = (len(raw) // 2) & ~4095
        for pos_name, start, length in (
            ("start", 0, min(4096, len(raw))),
            ("middle", mid_off, min(4096, len(raw) - mid_off)),
        ):
            expected_slice = raw[start : start + length]
            cases.append({
                "corpus": corpus_name,
                "entry": entry_name,
                "label": label,
                "formula": formula,
                "position": pos_name,
                "range_spec": f"{start}:{length}",
                "expected_len": length,
                "expected_sha256": sha256_hex(expected_slice),
                "pzm": pzm,
                "latencies_ms": [],
                "exit_codes": [],
                "fallbacks": 0,
                "rss_kb": [],
            })

    out_tmp = work_root / "range-read-slice.bin"
    for r_idx in range(range_reps):
        round_cases = list(cases)
        order_rng.shuffle(round_cases)
        for c in round_cases:
            rc, dt, _, _, stderr_text = run_cmd_measured(
                [str(prism), "cat", str(c["pzm"]), c["entry"], "--range", c["range_spec"]],
                stdout_path=out_tmp,
                time_bin=time_bin,
                probe_rss=False,
            )
            c["latencies_ms"].append(dt * 1000.0)
            c["exit_codes"].append(rc)
            if rc != 0:
                raise RuntimeError(f"range read failed ({rc}) for {c['corpus']}:{c['entry']} {c['range_spec']}: {stderr_text}")
            got = out_tmp.read_bytes()
            if len(got) != c["expected_len"] or sha256_hex(got) != c["expected_sha256"]:
                raise RuntimeError(f"range read SHA-256 mismatch for {c['corpus']}:{c['entry']} {c['range_spec']}")
            if "cannot be ranged directly" in stderr_text:
                c["fallbacks"] += 1
    # Separate untimed RSS probe per range-read case
    for c in cases:
        _, _, rss_kb, _, _ = run_cmd_measured(
            [str(prism), "cat", str(c["pzm"]), c["entry"], "--range", c["range_spec"]],
            stdout_path=out_tmp,
            time_bin=time_bin,
            probe_rss=True,
        )
        if rss_kb is not None:
            c["rss_kb"].append(rss_kb)

    measurements = []
    for c in cases:
        s = sorted(c["latencies_ms"])
        measurements.append({
            "corpus": c["corpus"],
            "entry": c["entry"],
            "label": c["label"],
            "formula": c["formula"],
            "position": c["position"],
            "range_spec": c["range_spec"],
            "bytes_read": c["expected_len"],
            "median_ms": round(statistics.median(s), 3),
            "p95_ms": round(_percentile(s, 95.0), 3),
            "min_ms": round(s[0], 3),
            "max_ms": round(s[-1], 3),
            "exit_code": c["exit_codes"][-1],
            "all_exits_ok": all(ec == 0 for ec in c["exit_codes"]),
            "fallback_full_reconstruction": c["fallbacks"] > 0,
            "fallback_count": c["fallbacks"],
            "peak_rss_kb": int(statistics.median(c["rss_kb"])) if c["rss_kb"] else None,
            "reps": range_reps,
            "verified_sha256": True,
        })
    return {
        "level": lvl,
        "reps": range_reps,
        "entries": entries_meta,
        "measurements": measurements,
    }


# --------------------------------------------------------------------------
# Aggregations: weighted geometric mean by family + honest losses
# --------------------------------------------------------------------------

def compute_family_summaries(corpus_results: dict[str, dict], levels: list[int]) -> dict[str, dict]:
    families: dict[str, list[str]] = {}
    for cname, r in corpus_results.items():
        families.setdefault(r["family"], []).append(cname)

    summaries: dict[str, dict] = {}
    for fam, cnames in families.items():
        total_raw = sum(corpus_results[c]["raw_bytes"] for c in cnames)
        # Find tools present in every corpus in this family
        common_tools = set.intersection(*(set(corpus_results[c]["tools"].keys()) for c in cnames))
        wgm_ratio: dict[str, float] = {}
        wgm_vs_best_comp: dict[str, float] = {}
        for tool in sorted(common_tools):
            log_ratio_sum = 0.0
            log_rel_sum = 0.0
            for c in cnames:
                cr = corpus_results[c]
                w = cr["raw_bytes"]
                t_bytes = cr["tools"][tool]["bytes"]
                best_comp = cr["best_competitor_bytes"]
                log_ratio_sum += w * math.log(max(t_bytes, 1) / max(w, 1))
                log_rel_sum += w * math.log(max(t_bytes, 1) / max(best_comp, 1))
            wgm_ratio[tool] = round(math.exp(log_ratio_sum / total_raw), 4)
            wgm_vs_best_comp[tool] = round(math.exp(log_rel_sum / total_raw), 4)

        prism_keys = [f"prism-L{l}" for l in levels if f"prism-L{l}" in common_tools]
        best_prism_key = min(prism_keys, key=lambda k: wgm_ratio[k]) if prism_keys else None
        summaries[fam] = {
            "title": FAMILY_TITLES.get(fam, fam),
            "corpora": cnames,
            "total_raw_bytes": total_raw,
            "best_prism_tool": best_prism_key,
            "weighted_geomean_ratio_vs_raw": wgm_ratio,
            "weighted_geomean_vs_best_competitor": wgm_vs_best_comp,
        }
    return summaries


def compute_honest_losses(corpus_results: dict[str, dict]) -> list[dict]:
    losses: list[dict] = []
    for cname, r in corpus_results.items():
        tools = r["tools"]
        best_prism_key = r["best_prism_tool"]
        best_prism_b = r["best_prism_bytes"]
        best_comp_key = r["best_competitor_tool"]
        best_comp_b = r["best_competitor_bytes"]
        if best_prism_b > best_comp_b:
            delta_pct = (best_prism_b - best_comp_b) * 100.0 / best_comp_b
            losses.append({
                "kind": "size",
                "corpus": cname,
                "family": r["family"],
                "prism_tool": best_prism_key,
                "prism_bytes": best_prism_b,
                "competitor_tool": best_comp_key,
                "competitor_bytes": best_comp_b,
                "delta_pct": round(delta_pct, 2),
            })
        if "prism-L6" in tools:
            fastest_comp_key = min(
                (k for k, v in tools.items() if not v["is_prism"]),
                key=lambda k: tools[k]["encode_seconds_median"],
            )
            p_s = tools["prism-L6"]["encode_seconds_median"]
            c_s = tools[fastest_comp_key]["encode_seconds_median"]
            if p_s > c_s * 1.15 and (p_s - c_s) > 0.005:
                losses.append({
                    "kind": "encode_speed_L6",
                    "corpus": cname,
                    "family": r["family"],
                    "prism_tool": "prism-L6",
                    "prism_seconds": p_s,
                    "competitor_tool": fastest_comp_key,
                    "competitor_seconds": c_s,
                    "slowdown_x": round(p_s / max(c_s, 1e-9), 2),
                })
    return losses


# --------------------------------------------------------------------------
# Markdown report renderer
# --------------------------------------------------------------------------

def fmt_bytes(n: int) -> str:
    return f"{n:,}"


def render_markdown(results: dict) -> str:
    env = results["environment"]
    levels = results["levels"]
    prism_cols = [f"prism-L{l}" for l in levels]
    lines: list[str] = []
    lines.append("# Prism Lab Benchmark Report (Phase 01)")
    lines.append("")
    lines.append(
        "Reproducible, stdlib-only benchmark run generated by `lab/bench.py`. "
        "Every encode/decode run is verified byte-exact by SHA-256. Missing external "
        "competitors are listed explicitly as `missing` and never extrapolated."
    )
    lines.append("")
    lines.append("## Environment & Reproducibility")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{env['timestamp_utc']}`")
    lines.append(f"- **Prism version / commit:** `{env['prism_version']}` (`{env['prism_commit']}`)")
    lines.append(f"- **CPU:** `{env['cpu_model']}` ({env['cpu_arch']}, {env['cpu_cores']} cores)")
    lines.append(f"- **OS / kernel:** `{env['platform']}`")
    lines.append(f"- **Python:** `{env['python_version']}`")
    lines.append(f"- **rustc:** `{env['rustc_version']}`")
    lines.append(f"- **Seed:** `{results['seed']}` (randomized tool order per rep)")
    lines.append(f"- **Reps:** `{results['reps']}` (range-read reps: `{results['range_read']['reps']}`)")
    lines.append(f"- **Total raw corpus:** `{fmt_bytes(results['total_raw_bytes'])}` bytes ({results['total_raw_bytes'] / (1024*1024):.2f} MiB)")
    lines.append(f"- **Total wall time:** `{results['elapsed_seconds']:.1f} s`")
    lines.append(f"- **Reproduction command:** `{results['reproduce_command']}`")
    lines.append("")
    lines.append("## Competitor Availability")
    lines.append("")
    lines.append("| Tool | Status | Backend | Version | Notes |")
    lines.append("| --- | --- | --- | --- | --- |")
    for name, info in results["competitors"].items():
        ver = info["version"] or "—"
        lines.append(f"| `{name}` | `{info['status']}` | `{info['backend']}` | {ver} | {info['note']} |")
    lines.append("")

    # Family summaries (weighted geometric mean)
    lines.append("## Weighted Geometric Mean by Workload Family")
    lines.append("")
    lines.append(
        "Lower is better. Ratio vs raw is weighted geometric mean of `archive_bytes / raw_bytes` "
        "(weighted by corpus raw bytes). Ratio vs best competitor compares each tool against the "
        "smallest detected non-Prism competitor on each corpus (`< 1.000` = Prism smaller, `> 1.000` = Prism larger)."
    )
    lines.append("")
    for fam_key, fam in results["families"].items():
        lines.append(f"### {fam['title']} (`{fam_key}`)")
        lines.append("")
        lines.append(f"Corpora: {', '.join(f'`{c}`' for c in fam['corpora'])} ({fmt_bytes(fam['total_raw_bytes'])} raw bytes total)")
        lines.append("")
        lines.append("| Tool | WGM Ratio vs Raw | WGM vs Best Competitor |")
        lines.append("| --- | ---: | ---: |")
        for tool, ratio in sorted(fam["weighted_geomean_ratio_vs_raw"].items(), key=lambda kv: kv[1]):
            rel = fam["weighted_geomean_vs_best_competitor"][tool]
            lines.append(f"| `{tool}` | {ratio:.4f} | {rel:.4f} |")
        lines.append("")

    # Per-family detailed size & throughput tables
    for fam_key, fam in results["families"].items():
        lines.append(f"## Detailed Results: {fam['title']}")
        lines.append("")
        first_c = results["corpora"][fam["corpora"][0]]
        comp_cols = sorted(k for k, v in first_c["tools"].items() if not v["is_prism"])
        all_cols = prism_cols + comp_cols
        lines.append("### Archive Sizes (bytes, incl. headers/indexes/recipes)")
        lines.append("")
        lines.append("| Corpus | Raw | " + " | ".join(f"`{c}`" for c in all_cols) + " | Best Δ% vs Comp |")
        lines.append("| --- | ---: | " + " | ".join("---:" for _ in all_cols) + " | ---: |")
        for cname in fam["corpora"]:
            cr = results["corpora"][cname]
            vals = " | ".join(fmt_bytes(cr["tools"][c]["bytes"]) for c in all_cols)
            d = cr["prism_best_vs_best_competitor_pct"]
            d_str = f"**{d:+.2f}%**" if d > 0 else f"{d:+.2f}%"
            lines.append(f"| `{cname}` | {fmt_bytes(cr['raw_bytes'])} | {vals} | {d_str} |")
        lines.append("")

        # Speed & RSS table for key tools (prism L1/L6/L9 + non-Prism competitors)
        lines.append("### Encode / Decode Throughput (median MiB/s), Latency IQR (ms), & Peak RSS (KB)")
        lines.append("")
        lines.append("| Corpus | Tool | Enc MiB/s | Enc Med (ms) | Enc IQR (ms) | Dec MiB/s | Dec Med (ms) | Enc RSS (KB) | RSS Method |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for cname in fam["corpora"]:
            cr = results["corpora"][cname]
            for tool in all_cols:
                t = cr["tools"][tool]
                rss = fmt_bytes(t["encode_peak_rss_kb"]) if t["encode_peak_rss_kb"] is not None else "—"
                lines.append(
                    f"| `{cname}` | `{tool}` | {t['encode_mib_s']:.2f} | "
                    f"{t['encode_seconds_median'] * 1000:.2f} | {t['encode_seconds_iqr'] * 1000:.2f} | "
                    f"{t['decode_mib_s']:.2f} | {t['decode_seconds_median'] * 1000:.2f} | "
                    f"{rss} | `{t['rss_method']}` |"
                )
        lines.append("")

    # Range-read microbenchmark
    rr = results["range_read"]
    lines.append("## Partial / Range-Read Latency (`prism cat --range`)")
    lines.append("")
    lines.append(
        f"Tested on L{rr['level']} archives across `{rr['reps']}` randomized reps per `(entry, offset)`. "
        "Every slice is SHA-256 verified against the exact source bytes."
    )
    lines.append("")
    lines.append("| Corpus | Entry | Formula | Position | Range | Median (ms) | p95 (ms) | Min/Max (ms) | Fallback? | RSS (KB) |")
    lines.append("| --- | --- | --- | --- | --- | ---: | ---: | --- | --- | ---: |")
    for m in rr["measurements"]:
        fb = "YES (full)" if m["fallback_full_reconstruction"] else "no (direct)"
        rss = fmt_bytes(m["peak_rss_kb"]) if m["peak_rss_kb"] is not None else "—"
        lines.append(
            f"| `{m['corpus']}` | `{m['entry']}` | `{m['formula']}` | `{m['position']}` | "
            f"`{m['range_spec']}` | {m['median_ms']:.2f} | {m['p95_ms']:.2f} | "
            f"{m['min_ms']:.2f}/{m['max_ms']:.2f} | {fb} | {rss} |"
        )
    lines.append("")

    # Honest losses section
    lines.append("## Honest Losses & Trade-offs")
    lines.append("")
    size_losses = [l for l in results["honest_losses"] if l["kind"] == "size"]
    speed_losses = [l for l in results["honest_losses"] if l["kind"] == "encode_speed_L6"]
    if not size_losses:
        lines.append("- **Size losses:** None against detected competitors on this run.")
    else:
        lines.append("### Size Losses (best tested Prism level larger than smallest detected competitor)")
        lines.append("")
        for l in sorted(size_losses, key=lambda x: -x["delta_pct"]):
            lines.append(
                f"- `{l['corpus']}` (`{l['family']}`): `{l['prism_tool']}` = {fmt_bytes(l['prism_bytes'])} B "
                f"vs `{l['competitor_tool']}` = {fmt_bytes(l['competitor_bytes'])} B "
                f"(**+{l['delta_pct']:.2f}%** larger)"
            )
    lines.append("")
    if speed_losses:
        lines.append("### Encode Speed Losses (`prism-L6` slower than fastest detected competitor)")
        lines.append("")
        for l in sorted(speed_losses, key=lambda x: -x["slowdown_x"]):
            lines.append(
                f"- `{l['corpus']}`: `prism-L6` = {l['prism_seconds'] * 1000:.2f} ms "
                f"vs `{l['competitor_tool']}` = {l['competitor_seconds'] * 1000:.2f} ms "
                f"({l['slowdown_x']:.2f}x slower)"
            )
        lines.append("")

    lines.append("## Caveats")
    lines.append("")
    lines.append(
        "- Synthetic deterministic corpora are small (< 20 MiB total) so the suite finishes fast in CI; "
        "results do not replace real-world multi-GB corpora."
    )
    lines.append(
        "- Stdlib baselines (`zipfile-deflated-6`, `tar+gz-6 (stdlib)`, `tar+xz-6 (stdlib)`) are "
        "explicitly labeled separately from native CLI tools (`gzip`, `xz`, `zip`)."
    )
    lines.append(
        "- In-process stdlib baselines report `—` for peak RSS because they share the harness Python "
        "process. CLI tools are measured in a dedicated untimed probe via `/proc/<pid>/status` `VmHWM` "
        "(so child RSS is NOT contaminated by the parent Python process's `fork()` high-water mark, "
        "unlike `wait4().ru_maxrss` on Linux). Sub-millisecond commands that exit before the first "
        "sample are marked `proc_vmhwm_subms` with `—` instead of a bogus floor."
    )
    lines.append(
        "- `random_binary` is an incompressible control; small ±0.1% size differences reflect container "
        "header/index overhead only."
    )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

class _KeepTempDir:
    def __enter__(self) -> str:
        return tempfile.mkdtemp(prefix="prism-lab-bench-")

    def __exit__(self, *exc) -> bool:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--prism",
        help="path to prism binary (default: $PRISM_BIN, $CARGO_TARGET_DIR/release/prism, target/release/prism, else cargo build)",
    )
    ap.add_argument(
        "--levels",
        default="1,3,6,9",
        help="comma-separated prism levels 1..9 (default: 1,3,6,9)",
    )
    ap.add_argument(
        "--reps",
        type=int,
        default=DEFAULT_REPS,
        help=f"timing repetitions per (corpus, tool) in randomized order (default: {DEFAULT_REPS})",
    )
    ap.add_argument(
        "--range-reps",
        type=int,
        default=DEFAULT_RANGE_REPS,
        help=f"timing repetitions per range-read check (default: {DEFAULT_RANGE_REPS})",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"base deterministic corpus & ordering seed (default: {DEFAULT_SEED})",
    )
    ap.add_argument(
        "--out",
        default=str(LAB_DIR / "results.json"),
        help="JSON results path (default: lab/results.json)",
    )
    ap.add_argument(
        "--markdown",
        default=None,
        help="optional Markdown report output path (e.g. lab/REPORT.md)",
    )
    ap.add_argument(
        "--no-build",
        action="store_true",
        help="fail instead of building prism if no binary is found",
    )
    ap.add_argument(
        "--keep-temp",
        action="store_true",
        help="keep the temp working directory for debugging",
    )
    args = ap.parse_args(argv)

    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    if not levels or any(l < 1 or l > 9 for l in levels):
        ap.error("--levels must be a comma-separated list of integers in 1..9")
    if args.reps < 1:
        ap.error("--reps must be >= 1")
    if args.range_reps < 1:
        ap.error("--range-reps must be >= 1")

    prism = find_or_build_prism(args)
    competitors = detect_competitors(prism)
    time_bin = "/usr/bin/time" if os.path.isfile("/usr/bin/time") and os.access("/usr/bin/time", os.X_OK) else None

    env_meta = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cpu_arch": platform.machine(),
        "cpu_model": get_cpu_model(),
        "cpu_cores": os.cpu_count(),
        "os": platform.system(),
        "kernel": platform.release(),
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "rustc_version": get_cmd_version(["rustc", "--version"]) or "missing",
        "prism_version": get_cmd_version([str(prism), "--version"]) or "unknown",
        "prism_commit": get_git_commit(),
        "rss_backend": "proc_vmhwm" if _has_proc_status() else ("usr_bin_time_v" if time_bin else "unavailable"),
    }

    order_rng = random.Random(args.seed ^ 0x5EEDCAFE)
    start = time.perf_counter()

    corpus_results: dict[str, dict] = {}
    corpus_files_mem: dict[str, dict[str, bytes]] = {}
    total_raw = 0

    ctx = _KeepTempDir() if args.keep_temp else tempfile.TemporaryDirectory(prefix="prism-lab-bench-")
    with ctx as td:
        work_root = Path(td)
        if args.keep_temp:
            print(f"keep-temp: working directory {work_root}", file=sys.stderr)

        for idx, (name, family, gen) in enumerate(CORPORA):
            rng = random.Random(args.seed + idx * 1000)
            files = gen(rng)
            raw = sum(len(v) for v in files.values())
            total_raw += raw
            if total_raw > MAX_TOTAL_CORPUS_BYTES:
                raise SystemExit(f"corpus budget exceeded: {total_raw} > {MAX_TOTAL_CORPUS_BYTES}")

            src = work_root / name / "src"
            src.mkdir(parents=True)
            write_corpus(src, files)
            expected = {rel: sha256_hex(data) for rel, data in files.items()}
            assert snapshot_dir(src) == expected, f"{name}: written corpus hash mismatch"

            work = work_root / name / "out"
            work.mkdir(parents=True)
            tar_path = work / "input.tar"
            if len(files) > 1:
                write_deterministic_tar(tar_path, files)

            tasks = make_task_specs(
                prism=prism,
                levels=levels,
                competitors=competitors,
                corpus_name=name,
                family=family,
                files=files,
                src_dir=src,
                tar_path=tar_path,
                work_dir=work,
                expected=expected,
                time_bin=time_bin,
            )
            tool_res, first_order = run_corpus_randomized(tasks, raw, args.reps, order_rng)

            prism_keys = [f"prism-L{l}" for l in levels]
            comp_keys = [k for k, v in tool_res.items() if not v["is_prism"]]
            best_prism_key = min(prism_keys, key=lambda k: tool_res[k]["bytes"])
            best_comp_key = min(comp_keys, key=lambda k: tool_res[k]["bytes"])
            best_prism_b = tool_res[best_prism_key]["bytes"]
            best_comp_b = tool_res[best_comp_key]["bytes"]
            delta_pct = (best_prism_b - best_comp_b) * 100.0 / best_comp_b if best_comp_b else 0.0

            corpus_results[name] = {
                "family": family,
                "raw_bytes": raw,
                "file_count": len(files),
                "files": sorted(files),
                "reps": args.reps,
                "round0_order": first_order,
                "tools": tool_res,
                "best_prism_tool": best_prism_key,
                "best_prism_bytes": best_prism_b,
                "best_competitor_tool": best_comp_key,
                "best_competitor_bytes": best_comp_b,
                "prism_best_vs_best_competitor_pct": round(delta_pct, 2),
            }
            if name in {t[0] for t in RANGE_TARGETS}:
                corpus_files_mem[name] = files
            print(
                f"[{family}] {name}: raw={raw:,} B, best_prism={best_prism_key} ({best_prism_b:,} B), "
                f"best_comp={best_comp_key} ({best_comp_b:,} B), delta={delta_pct:+.2f}%",
                file=sys.stderr,
            )

        range_results = bench_range_reads(
            prism=prism,
            work_root=work_root,
            corpus_files=corpus_files_mem,
            levels=levels,
            range_reps=args.range_reps,
            order_rng=order_rng,
            time_bin=time_bin,
        )
        print(f"[range_read] verified {len(range_results['measurements'])} range-read cases", file=sys.stderr)

    elapsed = time.perf_counter() - start
    families = compute_family_summaries(corpus_results, levels)
    honest_losses = compute_honest_losses(corpus_results)
    repro_cmd = (
        f"python3 lab/bench.py --levels {','.join(map(str, levels))} "
        f"--reps {args.reps} --range-reps {args.range_reps} --seed {args.seed} "
        f"--out {args.out}" + (f" --markdown {args.markdown}" if args.markdown else "")
    )

    results = {
        "schema_version": 2,
        "harness": "lab/bench.py (python3 stdlib only)",
        "prism_binary": prism.name,
        "environment": env_meta,
        "seed": args.seed,
        "reps": args.reps,
        "levels": levels,
        "total_raw_bytes": total_raw,
        "elapsed_seconds": round(elapsed, 3),
        "reproduce_command": repro_cmd,
        "competitors": competitors,
        "families": families,
        "corpora": corpus_results,
        "range_read": range_results,
        "honest_losses": honest_losses,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    md_text = render_markdown(results)
    if args.markdown:
        md_path = Path(args.markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md_text, encoding="utf-8")

    # Compact stdout summary
    missing = [k for k, v in competitors.items() if v["status"] == "missing"]
    print(f"\nPrism Phase-01 benchmark complete in {elapsed:.1f}s (seed={args.seed}, reps={args.reps})")
    print(f"prism: {env_meta['prism_version']} ({env_meta['prism_commit']})  python: {env_meta['python_version']}")
    print(f"missing optional tools: {', '.join(missing) if missing else 'none'}")
    print(f"{'family':<22} {'corpus':<24} {'raw':>10} {'prism-best':>12} {'comp-best':>12} {'delta%':>9}")
    print("-" * 94)
    for cname, cr in corpus_results.items():
        print(
            f"{cr['family']:<22} {cname:<24} {cr['raw_bytes']:>10,} "
            f"{cr['best_prism_bytes']:>12,} {cr['best_competitor_bytes']:>12,} "
            f"{cr['prism_best_vs_best_competitor_pct']:>+8.2f}%"
        )
    print(f"\nJSON written to {out_path}")
    if args.markdown:
        print(f"Markdown report written to {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
