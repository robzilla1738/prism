#!/usr/bin/env python3
"""Deterministic mutation fuzz harness for Prism ``.pzm`` archives (stdlib only).

Generates mutated copies of a seed archive, records every mutation in
``manifest.jsonl``, then runs ``<bin> verify`` on each mutated copy with a
hard per-case timeout (default 2s; a timeout kills the child, it never
hangs the harness), and writes a ``summary.json``.

This script *packs nothing* and never modifies the seed archive.

Usage:
    python3 lab/fuzz_mutate.py samples/demo_showcase.pzm \
        --seed 42 --count 200 --out lab/fuzz-out --bin target/release/prism

The binary is taken from ``--bin`` first, then the ``PRISM_BIN``
environment variable. Without a binary the mutations + manifest are still
generated and every case is recorded as ``no_binary``.

Mutation kinds (chosen deterministically from the seed):
    truncate   keep only the first N bytes (N uniform in 0..len)
    flip1      xor one byte at a seeded offset with a nonzero mask
    flipN      xor a seeded span of 2..16 bytes with nonzero masks
    header     xor one byte in the first 24 bytes (header flags / salt zone)
    footer     xor one byte in the last 28 bytes (footer / index trailer)

Exit status: 0 when generation + (optional) verification completed,
even if mutated archives were (correctly) rejected by ``verify``.
Exit status 2 on usage errors (missing seed archive, unwritable out dir).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

MUTATION_KINDS = ("truncate", "flip1", "flipN", "header", "footer")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def mutate(data: bytes, rng: random.Random, kind: str) -> tuple[bytes, dict]:
    """Return (mutated_bytes, metadata) for one seeded mutation."""
    n = len(data)
    meta: dict = {"kind": kind, "orig_len": n}
    if kind == "truncate":
        keep = rng.randrange(0, n + 1) if n else 0
        meta["keep_len"] = keep
        meta["offsets"] = []
        return data[:keep], meta

    buf = bytearray(data)
    if kind == "flip1":
        offsets = [rng.randrange(n)]
        spans = [(offsets[0], 1)]
    elif kind == "flipN":
        span_len = rng.randint(2, 16)
        start = rng.randrange(0, n - span_len + 1) if n >= span_len else 0
        span_len = min(span_len, n - start)
        offsets = list(range(start, start + span_len))
        spans = [(start, span_len)]
    elif kind == "header":
        hi = min(24, n)
        offsets = [rng.randrange(hi)] if hi else []
        spans = [(offsets[0], 1)] if offsets else []
    elif kind == "footer":
        lo = max(0, n - 28)
        offsets = [rng.randrange(lo, n)] if n > lo else []
        spans = [(offsets[0], 1)] if offsets else []
    else:  # pragma: no cover - guarded by MUTATION_KINDS
        raise ValueError(f"unknown mutation kind: {kind}")

    masks = []
    for off in offsets:
        mask = rng.randrange(1, 256)
        masks.append(mask)
        buf[off] ^= mask
    meta["offsets"] = offsets
    meta["masks"] = [f"{m:02X}" for m in masks]
    meta["spans"] = [{"offset": o, "len": l} for (o, l) in spans]
    if offsets:
        meta["offset"] = offsets[0]
    return bytes(buf), meta


def resolve_binary(explicit: str | None) -> str | None:
    """--bin wins, then $PRISM_BIN; returns None if neither is set/exists."""
    candidate = explicit or os.environ.get("PRISM_BIN")
    if not candidate:
        return None
    resolved = shutil.which(candidate) or candidate
    return resolved if Path(resolved).is_file() else None


def run_verify(
    binary: str | None,
    case_path: Path,
    timeout: float,
    password: str | None,
) -> dict:
    """Run ``prism verify`` on one case; classify the outcome. Never hangs."""
    result: dict = {
        "binary": binary,
        "exit_code": None,
        "timed_out": False,
        "classification": "no_binary",
        "duration_s": 0.0,
        "stdout_tail": "",
        "stderr_tail": "",
    }
    if binary is None:
        return result

    cmd = [binary, "verify", str(case_path)]
    if password:
        cmd += ["--password", password]

    started = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
        result["duration_s"] = round(time.monotonic() - started, 4)
        result["exit_code"] = proc.returncode
        result["classification"] = "ok" if proc.returncode == 0 else "rejected"
        result["stdout_tail"] = proc.stdout[-500:]
        result["stderr_tail"] = proc.stderr[-500:]
    except subprocess.TimeoutExpired as exc:
        # subprocess.run has already killed the child on timeout.
        result["duration_s"] = round(time.monotonic() - started, 4)
        result["timed_out"] = True
        result["classification"] = "timeout"
        out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        result["stdout_tail"] = out[-500:]
        result["stderr_tail"] = err[-500:]
    except OSError as exc:
        result["duration_s"] = round(time.monotonic() - started, 4)
        result["classification"] = "spawn_error"
        result["stderr_tail"] = str(exc)[-500:]
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Seeded .pzm mutation fuzzer: mutate, manifest, verify (2s timeout)."
    )
    parser.add_argument("archive", help="seed .pzm archive to mutate (never modified)")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed (default: 42)")
    parser.add_argument("--count", type=int, default=200, help="number of cases (default: 200)")
    parser.add_argument(
        "--out",
        default="lab/fuzz-out",
        help="output directory for mutated copies, manifest.jsonl, summary.json",
    )
    parser.add_argument(
        "--bin",
        default=None,
        help="prism binary (overrides $PRISM_BIN); omit to only generate mutations",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        help="per-case verify timeout in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--password",
        default=None,
        help="optional archive password forwarded to `prism verify --password`",
    )
    args = parser.parse_args(argv)

    archive_path = Path(args.archive)
    if not archive_path.is_file():
        parser.error(f"seed archive not found: {archive_path}")
    if args.count < 0:
        parser.error("--count must be >= 0")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")

    data = archive_path.read_bytes()
    out_dir = Path(args.out)
    cases_dir = out_dir / "cases"
    try:
        cases_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"error: cannot create output directory {out_dir}: {exc}", file=sys.stderr)
        return 2

    binary = resolve_binary(args.bin)
    rng = random.Random(args.seed)
    manifest_path = out_dir / "manifest.jsonl"
    summary_path = out_dir / "summary.json"

    counts: dict[str, int] = {k: 0 for k in MUTATION_KINDS}
    classifications: dict[str, int] = {}
    ok_cases: list[int] = []
    timeout_cases: list[int] = []
    slowest_s = 0.0

    with manifest_path.open("w", encoding="utf-8") as manifest:
        for case_id in range(args.count):
            kind = MUTATION_KINDS[rng.randrange(len(MUTATION_KINDS))]
            mutated, meta = mutate(data, rng, kind)
            counts[kind] += 1

            case_name = f"case_{case_id:04d}_{kind}.pzm"
            case_path = cases_dir / case_name
            case_path.write_bytes(mutated)

            verdict = run_verify(binary, case_path, args.timeout, args.password)
            slowest_s = max(slowest_s, verdict["duration_s"])
            classifications[verdict["classification"]] = (
                classifications.get(verdict["classification"], 0) + 1
            )
            if verdict["classification"] == "ok":
                ok_cases.append(case_id)
            elif verdict["classification"] == "timeout":
                timeout_cases.append(case_id)

            record = {
                "case_id": case_id,
                "file": f"cases/{case_name}",
                "sha256": sha256_hex(mutated),
                "mutated_len": len(mutated),
                **meta,
                **verdict,
            }
            manifest.write(json.dumps(record, sort_keys=True) + "\n")
            manifest.flush()

    summary = {
        "archive": str(archive_path),
        "archive_sha256": sha256_hex(data),
        "archive_len": len(data),
        "seed": args.seed,
        "count": args.count,
        "binary": binary,
        "password_supplied": bool(args.password),
        "timeout_s": args.timeout,
        "mutations_by_kind": counts,
        "classifications": classifications,
        "verify_ok_cases": ok_cases,
        "timeout_cases": timeout_cases,
        "slowest_case_s": round(slowest_s, 4),
        "manifest": str(manifest_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"archive:      {archive_path} ({len(data)} bytes, sha256 {summary['archive_sha256']})")
    print(f"seed/count:   {args.seed} / {args.count}")
    print(f"binary:       {binary or '(none — mutations only)'}")
    print(f"mutations:    {counts}")
    print(f"classify:     {classifications}")
    print(f"verify-ok:    {ok_cases}")
    print(f"timeouts:     {timeout_cases}")
    print(f"manifest:     {manifest_path}")
    print(f"summary:      {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
