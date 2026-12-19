#!/usr/bin/env python3
"""Bounded-window deterministic streaming stress generator (Python stdlib only).

Generates arbitrarily sized deterministic byte streams (e.g. 64 MiB to 1 GiB+)
using a constant-memory buffer (default 64 KiB) so developers can stress-test
streaming compression, hashing, and pipe pipelines without filling local disk
or downloading external datasets.

Examples:
    # Compute expected SHA-256 of a virtual 256 MiB JSONL stream (no stdout data)
    python3 lab/scale_stream.py --size-mb 256 --pattern jsonl --hash-only

    # Stream 64 MiB through a command and verify byte-exact roundtrip
    python3 lab/scale_stream.py --size-mb 64 --pattern mixed \
        | gzip -1 | gzip -dc \
        | python3 lab/scale_stream.py --size-mb 64 --pattern mixed --verify-stdin

    # Compare stdin directly against a known SHA-256
    ... | python3 lab/scale_stream.py --verify-stdin --expected-sha256 <hex>
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
import time
from typing import Iterator

PATTERNS = ("mixed", "zeros", "repeated", "jsonl", "csv", "pseudorandom")
DEFAULT_BUFFER_KB = 64
DEFAULT_SEED = 20261218


def _make_repeated_block(seed: int, size: int) -> bytes:
    rng = random.Random(seed ^ 0x51A7E1)
    base = bytearray(rng.randbytes(4096))
    # Ensure block is non-trivial yet highly repetitive within a sliding window.
    out = bytearray()
    k = 0
    while len(out) < size:
        out.extend(base)
        out.extend(f"win-{k:06d}\n".encode("ascii"))
        k += 1
    return bytes(out[:size])


def _make_jsonl_template(seed: int, target_bytes: int) -> bytes:
    rng = random.Random(seed ^ 0x150411)
    regions = ("us-east-1", "us-west-2", "eu-central-1", "ap-south-1")
    statuses = ("COMPLETED", "ACTIVE", "FAILED", "QUEUED")
    lines = []
    total = 0
    idx = 0
    while total < target_bytes:
        line = (
            '{"ts":%d,"id":"evt-%08d","region":"%s","status":"%s",'
            '"lat":%.5f,"lon":%.5f,"ms":%d}\n'
            % (
                1766061000 + idx * 5,
                idx,
                regions[idx % len(regions)],
                statuses[rng.randrange(len(statuses))],
                33.5 + rng.random(),
                -86.8 - rng.random(),
                rng.randint(1, 900),
            )
        )
        encoded = line.encode("ascii")
        lines.append(encoded)
        total += len(encoded)
        idx += 1
    return b"".join(lines)


def _make_csv_template(seed: int, target_bytes: int) -> bytes:
    rng = random.Random(seed ^ 0xC57001)
    lines = [b"ts,sensor_id,temp_c,humidity_pct,pressure_hpa,co_ppm\n"]
    total = len(lines[0])
    idx = 0
    while total < target_bytes:
        line = (
            "%d,S-%03d,%.3f,%.2f,%.2f,%d\n"
            % (
                1766061000 + idx * 60,
                idx % 48,
                18.0 + 9.0 * (idx % 97) / 97.0 + rng.random() * 0.05,
                30.0 + (idx % 61),
                1000.0 + (idx % 37) * 0.13,
                (idx * 7) % 41,
            )
        ).encode("ascii")
        lines.append(line)
        total += len(line)
        idx += 1
    return b"".join(lines)


def iter_stream(
    total_bytes: int,
    pattern: str,
    seed: int,
    buffer_bytes: int,
) -> Iterator[bytes]:
    """Yield exact total_bytes using bounded O(buffer_bytes) memory."""
    if buffer_bytes <= 0:
        raise ValueError("buffer_bytes must be > 0")
    remaining = total_bytes
    chunk_index = 0

    if pattern == "zeros":
        block = bytes(buffer_bytes)
        while remaining > 0:
            n = min(remaining, buffer_bytes)
            yield block if n == buffer_bytes else block[:n]
            remaining -= n
        return

    if pattern == "pseudorandom":
        # Derive per-chunk PRNG deterministically from seed + chunk_index so
        # any prefix is reproducible and memory stays strictly bounded.
        while remaining > 0:
            n = min(remaining, buffer_bytes)
            rng = random.Random(seed ^ (chunk_index * 0x9E3779B1))
            yield rng.randbytes(n)
            remaining -= n
            chunk_index += 1
        return

    if pattern == "repeated":
        base = _make_repeated_block(seed, buffer_bytes)
        while remaining > 0:
            tag = f"[{chunk_index:08x}]".encode("ascii")
            buf = tag + base[len(tag):] if buffer_bytes > len(tag) else base
            n = min(remaining, buffer_bytes)
            yield buf if n == buffer_bytes else buf[:n]
            remaining -= n
            chunk_index += 1
        return

    if pattern == "jsonl":
        tmpl = _make_jsonl_template(seed, buffer_bytes)
        tlen = len(tmpl)
        offset = 0
        while remaining > 0:
            n = min(remaining, buffer_bytes)
            if offset + n <= tlen:
                yield tmpl[offset : offset + n]
                offset += n
            else:
                out = bytearray()
                while len(out) < n:
                    take = min(n - len(out), tlen - offset)
                    out.extend(tmpl[offset : offset + take])
                    offset = (offset + take) % tlen
                yield bytes(out)
            remaining -= n
        return

    if pattern == "csv":
        tmpl = _make_csv_template(seed, buffer_bytes)
        tlen = len(tmpl)
        offset = 0
        while remaining > 0:
            n = min(remaining, buffer_bytes)
            if offset + n <= tlen:
                yield tmpl[offset : offset + n]
                offset += n
            else:
                out = bytearray()
                while len(out) < n:
                    take = min(n - len(out), tlen - offset)
                    out.extend(tmpl[offset : offset + take])
                    offset = (offset + take) % tlen
                yield bytes(out)
            remaining -= n
        return

    if pattern == "mixed":
        quarter = max(1, buffer_bytes // 4)
        rep = _make_repeated_block(seed, quarter)
        js = _make_jsonl_template(seed, quarter)[:quarter]
        cv = _make_csv_template(seed, quarter)[:quarter]
        while remaining > 0:
            n = min(remaining, buffer_bytes)
            mode = chunk_index % 4
            if mode == 0:
                src = rep
            elif mode == 1:
                src = js
            elif mode == 2:
                src = cv
            else:
                rng = random.Random(seed ^ (chunk_index * 0x85EBCA6B))
                src = rng.randbytes(min(n, quarter))
            # Tile or slice strictly to n bytes.
            if len(src) >= n:
                yield src[:n]
            else:
                reps = (n + len(src) - 1) // len(src)
                yield (src * reps)[:n]
            remaining -= n
            chunk_index += 1
        return

    raise ValueError(f"unsupported pattern: {pattern}")


def compute_stream_sha256(
    total_bytes: int, pattern: str, seed: int, buffer_bytes: int
) -> tuple[str, int]:
    h = hashlib.sha256()
    seen = 0
    for chunk in iter_stream(total_bytes, pattern, seed, buffer_bytes):
        h.update(chunk)
        seen += len(chunk)
    return h.hexdigest(), seen


def verify_stdin(
    expected_sha256: str,
    expected_bytes: int | None,
    buffer_bytes: int,
) -> tuple[bool, str, int]:
    h = hashlib.sha256()
    seen = 0
    stdin = sys.stdin.buffer
    while True:
        chunk = stdin.read(buffer_bytes)
        if not chunk:
            break
        h.update(chunk)
        seen += len(chunk)
    actual_sha = h.hexdigest()
    bytes_ok = True if expected_bytes is None else (seen == expected_bytes)
    sha_ok = actual_sha.lower() == expected_sha256.lower()
    return (bytes_ok and sha_ok), actual_sha, seen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--size-mb",
        type=float,
        default=64.0,
        help="virtual stream size in MiB (default: 64.0)",
    )
    ap.add_argument(
        "--pattern",
        choices=PATTERNS,
        default="mixed",
        help="deterministic payload pattern (default: mixed)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"deterministic PRNG seed (default: {DEFAULT_SEED})",
    )
    ap.add_argument(
        "--buffer-kb",
        type=int,
        default=DEFAULT_BUFFER_KB,
        help=f"constant-memory window/buffer size in KiB (default: {DEFAULT_BUFFER_KB})",
    )
    ap.add_argument(
        "--hash-only",
        action="store_true",
        help="compute and print SHA-256 + byte count without emitting stream bytes",
    )
    ap.add_argument(
        "--verify-stdin",
        action="store_true",
        help="read stdin in bounded chunks and verify against expected SHA-256",
    )
    ap.add_argument(
        "--expected-sha256",
        default=None,
        help="explicit expected SHA-256 hex digest for --verify-stdin (otherwise generated from --size-mb/--pattern/--seed)",
    )
    ap.add_argument(
        "--stats",
        action="store_true",
        help="print elapsed time and MiB/s throughput to stderr when streaming",
    )
    args = ap.parse_args(argv)

    if args.size_mb < 0:
        ap.error("--size-mb must be >= 0")
    if args.buffer_kb <= 0:
        ap.error("--buffer-kb must be > 0")
    if args.hash_only and args.verify_stdin:
        ap.error("--hash-only and --verify-stdin are mutually exclusive")

    total_bytes = int(round(args.size_mb * 1024 * 1024))
    buffer_bytes = args.buffer_kb * 1024
    t0 = time.perf_counter()

    if args.hash_only:
        digest, seen = compute_stream_sha256(total_bytes, args.pattern, args.seed, buffer_bytes)
        elapsed = max(time.perf_counter() - t0, 1e-9)
        mib_s = (seen / (1024 * 1024)) / elapsed
        print(
            f"sha256={digest} bytes={seen} pattern={args.pattern} "
            f"seed={args.seed} buffer_kb={args.buffer_kb} elapsed_s={elapsed:.3f} mib_s={mib_s:.1f}"
        )
        return 0

    if args.verify_stdin:
        if args.expected_sha256:
            expected_sha = args.expected_sha256.strip().lower()
            expected_bytes = None
        else:
            expected_sha, expected_bytes = compute_stream_sha256(
                total_bytes, args.pattern, args.seed, buffer_bytes
            )
        t_verify = time.perf_counter()
        ok, actual_sha, seen = verify_stdin(expected_sha, expected_bytes, buffer_bytes)
        elapsed = max(time.perf_counter() - t_verify, 1e-9)
        mib_s = (seen / (1024 * 1024)) / elapsed
        status = "OK" if ok else "MISMATCH"
        exp_b_label = str(expected_bytes) if expected_bytes is not None else "any"
        print(
            f"{status}: actual_sha256={actual_sha} expected_sha256={expected_sha} "
            f"bytes={seen} expected_bytes={exp_b_label} elapsed_s={elapsed:.3f} mib_s={mib_s:.1f}",
            file=sys.stderr if not ok else sys.stdout,
        )
        return 0 if ok else 1

    written = 0
    out = sys.stdout.buffer
    try:
        for chunk in iter_stream(total_bytes, args.pattern, args.seed, buffer_bytes):
            out.write(chunk)
            written += len(chunk)
        out.flush()
    except BrokenPipeError:
        try:
            sys.stderr.close()
        except OSError:
            pass
        return 0

    if args.stats:
        elapsed = max(time.perf_counter() - t0, 1e-9)
        mib_s = (written / (1024 * 1024)) / elapsed
        print(
            f"streamed bytes={written} pattern={args.pattern} seed={args.seed} "
            f"buffer_kb={args.buffer_kb} elapsed_s={elapsed:.3f} mib_s={mib_s:.1f}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
