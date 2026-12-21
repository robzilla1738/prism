#!/usr/bin/env python3
"""Generate compact, CC0-1.0 / repo-synthetic public reproducibility fixture (<= 150 KB).

Zero external files, zero model weights, 100% deterministic byte-for-byte output.
Safe to commit to Git for fresh-checkout verification via repro_all4.py and repro_worst_loss.py.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "public_fixture"
FIXED_MTIME = 1766304000
MAX_TOTAL_BYTES = 150 * 1024


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()


def write_det(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.chmod(path, 0o644)
    os.utime(path, (FIXED_MTIME, FIXED_MTIME))


def make_app_py() -> bytes:
    lines = [
        '"""Synthetic task-queue worker module for deterministic archive benchmarking."""',
        "from __future__ import annotations",
        "import dataclasses, hashlib, heapq, logging, time",
        "from typing import Callable, Dict, Iterable, List, Optional, Tuple",
        "",
        "LOGGER = logging.getLogger('prism.public_fixture.worker')",
        "",
        "@dataclasses.dataclass(order=True)",
        "class JobRecord:",
        "    priority: int",
        "    job_id: str = dataclasses.field(compare=False)",
        "    tenant: str = dataclasses.field(compare=False)",
        "    payload: str = dataclasses.field(compare=False)",
        "    attempts: int = dataclasses.field(default=0, compare=False)",
        "    max_attempts: int = dataclasses.field(default=3, compare=False)",
        "",
        "class RetryScheduler:",
        "    def __init__(self, base_delay_s: float = 0.25, max_delay_s: float = 8.0) -> None:",
        "        self._queue: List[JobRecord] = []",
        "        self._dead_letter: List[JobRecord] = []",
        "        self._completed: Dict[str, str] = {}",
        "        self._base_delay = base_delay_s",
        "        self._max_delay = max_delay_s",
        "",
        "    def submit(self, job: JobRecord) -> None:",
        "        heapq.heappush(self._queue, job)",
        "        LOGGER.debug('queued job=%s tenant=%s prio=%d', job.job_id, job.tenant, job.priority)",
        "",
        "    def backoff_seconds(self, attempts: int) -> float:",
        "        delay = self._base_delay * (2 ** max(0, attempts - 1))",
        "        return min(self._max_delay, delay)",
        "",
        "    def run_next(self, handler: Callable[[JobRecord], str]) -> Optional[Tuple[str, str]]:",
        "        if not self._queue:",
        "            return None",
        "        job = heapq.heappop(self._queue)",
        "        job.attempts += 1",
        "        try:",
        "            digest = hashlib.sha256(handler(job).encode('utf-8')).hexdigest()[:16]",
        "            self._completed[job.job_id] = digest",
        "            return (job.job_id, digest)",
        "        except RuntimeError as exc:",
        "            LOGGER.warning('job=%s failed attempt=%d/%d: %s', job.job_id, job.attempts, job.max_attempts, exc)",
        "            if job.attempts < job.max_attempts:",
        "                job.priority += int(self.backoff_seconds(job.attempts) * 10)",
        "                heapq.heappush(self._queue, job)",
        "            else:",
        "                self._dead_letter.append(job)",
        "            return None",
        "",
    ]
    # Add diverse realistic service helpers
    for i in range(18):
        op = ("normalize", "validate", "aggregate", "compact", "index", "snapshot")[i % 6]
        lines.extend([
            f"def {op}_batch_{i:02d}(items: Iterable[Dict[str, object]], threshold: float = {0.15 + i * 0.03:.2f}) -> List[str]:",
            f'    """Filter and digest batch partition {i} using {op} policy."""',
            "    out: List[str] = []",
            "    for idx, entry in enumerate(items):",
            f"        score = float(entry.get('weight', 0.0)) + ((idx % {i + 3}) * 0.01)",
            "        if score >= threshold and entry.get('active', True):",
            f"            tag = f'{op}:{i}:{{entry.get(\"id\", idx)}}:{{score:.3f}}'",
            "            out.append(tag)",
            "    return sorted(out)",
            "",
        ])
    return ("\n".join(lines) + "\n").encode("utf-8")


def make_table_csv() -> bytes:
    rng = random.Random(20261221)
    regions = ("north", "south", "east", "west", "central")
    skus = ("A100", "A104", "B210", "B215", "C300", "D420", "E510")
    prices = {"A100": 19.50, "A104": 24.00, "B210": 42.25, "B215": 49.90, "C300": 12.75, "D420": 85.00, "E510": 120.50}
    rows = ["timestamp,region,sku,units,unit_price,discount_pct,subtotal,tax,total"]
    ts = 1766000000
    for _ in range(160):
        ts += rng.randint(180, 3600)
        reg = rng.choice(regions)
        sku = rng.choice(skus)
        units = rng.randint(1, 48)
        price = prices[sku]
        disc = rng.choice((0, 0, 5, 10, 15))
        sub = round(units * price * (1.0 - disc / 100.0), 2)
        tax = round(sub * 0.0825, 2)
        tot = round(sub + tax, 2)
        rows.append(f"{ts},{reg},{sku},{units},{price:.2f},{disc},{sub:.2f},{tax:.2f},{tot:.2f}")
    return ("\n".join(rows) + "\n").encode("utf-8")


def make_data_json() -> bytes:
    rng = random.Random(20261222)
    records = []
    owners = ("maya", "devon", "priya", "tomas", "lin", "grant")
    statuses = ("queued", "running", "verified", "archived")
    for i in range(42):
        records.append({
            "id": f"task-{1000 + i}",
            "owner": rng.choice(owners),
            "status": rng.choice(statuses),
            "priority": rng.randint(1, 5),
            "latency_ms": round(rng.uniform(4.2, 189.7), 2),
            "bytes_in": rng.randint(1024, 65536),
            "ratio": round(rng.uniform(0.18, 0.91), 4),
            "tags": sorted(rng.sample(["cli", "codec", "verify", "mac", "fast", "batch", "csv", "audio"], k=3)),
        })
    return (json.dumps({"schema": 1, "generated": "2026-12-21", "records": records}, indent=2) + "\n").encode("utf-8")


def make_diagram_svg() -> bytes:
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="420" viewBox="0 0 800 420">',
        '  <rect width="800" height="420" fill="#f7f9fc"/>',
        '  <text x="24" y="34" font-family="sans-serif" font-size="18" fill="#18202c">Prism Archive Pipeline (Synthetic Fixture)</text>',
    ]
    labels = ["Input Tree", "Classify", "Transforms", "Entropy Coder", "Manifest + CRC", "Output .pzm"]
    for i, label in enumerate(labels):
        x = 30 + i * 124
        y = 140 + (i % 2) * 32
        parts.append(f'  <rect x="{x}" y="{y}" width="102" height="62" rx="8" fill="#0071e8" opacity="{0.65 + 0.06 * i:.2f}" stroke="#0b3c70" stroke-width="1.5"/>')
        parts.append(f'  <text x="{x + 51}" y="{y + 36}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#ffffff">{label}</text>')
        if i + 1 < len(labels):
            nx = 30 + (i + 1) * 124
            ny = 140 + ((i + 1) % 2) * 32
            parts.append(f'  <path d="M {x + 102} {y + 31} C {x + 114} {y + 31}, {nx - 12} {ny + 31}, {nx} {ny + 31}" fill="none" stroke="#314155" stroke-width="2"/>')
    for i in range(18):
        cx = 55 + i * 40
        cy = 310 + int(28 * math.sin(i * 0.55))
        parts.append(f'  <circle cx="{cx}" cy="{cy}" r="{4 + (i % 4)}" fill="#00b6ff" stroke="#0055aa" stroke-width="1"/>')
        if i > 0:
            px = 55 + (i - 1) * 40
            py = 310 + int(28 * math.sin((i - 1) * 0.55))
            parts.append(f'  <line x1="{px}" y1="{py}" x2="{cx}" y2="{cy}" stroke="#0071e8" stroke-width="1.2"/>')
    parts.append("</svg>")
    return ("\n".join(parts) + "\n").encode("utf-8")


def make_structured_f64() -> bytes:
    """16,384 B (2,048 float64 LE) interleaved 4-channel synthetic sensor array."""
    rng = random.Random(20261223)
    buf = bytearray()
    for t in range(512):
        c0 = math.sin(t * 0.09) + 0.15 * math.cos(t * 0.27) + rng.gauss(0.0, 0.002)
        c1 = math.cos(t * 0.045) * 42.0 + t * 0.03 + rng.gauss(0.0, 0.01)
        c2 = round(100.0 + 18.0 * math.sin(t * 0.13) + rng.randint(-1, 1) * 0.25, 2)
        c3 = 0.5 * c0 + 0.02 * c1 + rng.gauss(0.0, 0.0005)
        buf.extend(struct.pack("<4d", c0, c1, c2, c3))
    assert len(buf) == 16384
    return bytes(buf)


def make_structured_wav() -> bytes:
    """16,428 B mono 16-bit PCM WAV (8,192 samples @ 22,050 Hz)."""
    n_samples = 8192
    sr = 22050
    pcm = bytearray()
    rng = random.Random(20261224)
    for i in range(n_samples):
        env = math.exp(-i / 3800.0)
        val = env * (
            0.55 * math.sin(2.0 * math.pi * 220.0 * i / sr)
            + 0.28 * math.sin(2.0 * math.pi * 440.0 * i / sr + 0.3)
            + 0.14 * math.sin(2.0 * math.pi * 659.25 * i / sr)
        ) + rng.gauss(0.0, 0.0015)
        s = max(-32767, min(32767, int(round(val * 28000.0))))
        pcm.extend(struct.pack("<h", s))
    data_sz = len(pcm)
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_sz, b"WAVE",
        b"fmt ", 16, 1, 1, sr, sr * 2, 2, 16,
        b"data", data_sz,
    )
    return hdr + bytes(pcm)


def make_control_csprng(nbytes: int = 8192) -> bytes:
    seed = b"prism-public-fixture-csprng-v1"
    out = bytearray()
    ctr = 0
    while len(out) < nbytes:
        out.extend(hashlib.sha256(seed + struct.pack("<Q", ctr)).digest())
        ctr += 1
    return bytes(out[:nbytes])


def make_worst_loss_js(target_bytes: int = 16384) -> bytes:
    """Exact 16,384 B varied synthetic JS runtime module (hard for fast non-PAQ coders)."""
    rng = random.Random(20261225)
    verbs = ("parse", "resolve", "dispatch", "hydrate", "normalize", "compile", "schedule", "serialize", "coalesce", "evict")
    nouns = ("Token", "Graph", "Frame", "Cursor", "Branch", "Symbol", "Schema", "Binding", "Segment", "Emitter", "Buffer", "Scope")
    fields = ("kind", "offset", "flags", "depth", "parent", "children", "value", "hash", "cacheKey", "cursorPos", "limit", "state")
    chunks = [
        "/* Synthetic JS AST/runtime module (CC0-1.0) — unstructured code worst-loss check */\n",
        "(function(globalScope){\n'use strict';\n",
        "const MASK_LEAF=1<<0,MASK_DIRTY=1<<1,MASK_SEALED=1<<2,MASK_ASYNC=1<<3;\n",
        "class DiagnosticError extends Error{constructor(code,msg,pos){super(msg);this.code=code;this.pos=pos;}}\n",
    ]
    idx = 0
    while len("".join(chunks).encode("utf-8")) < target_bytes:
        v = verbs[(idx * 7 + rng.randrange(len(verbs))) % len(verbs)]
        n = nouns[(idx * 5 + rng.randrange(len(nouns))) % len(nouns)]
        f1, f2, f3 = rng.sample(fields, 3)
        k1 = rng.randint(2, 97)
        k2 = rng.randint(10, 4093)
        comment_words = " ".join(rng.sample(
            ["guards", "boundary", "transitions", "when", "nested", "scopes", "shadow", "inherited", "bindings",
             "during", "incremental", "reconciliation", "across", "detached", "fragments", "without", "mutating", "caller"],
            k=7,
        ))
        chunks.append(
            f"/** {v} {n} node: {comment_words}. */\n"
            f"function {v}{n}{idx}(ctx,node,opts={{}}){{\n"
            f"  if(!node||((node.{f1}|0)&MASK_SEALED)!==0)return opts.fallback??null;\n"
            f"  const acc=((node.{f2}|0)*{k1}+((ctx.seed|0)^{k2}))>>>0;\n"
            f"  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');\n"
            f"  let result=node.{f3};switch(mode){{\n"
            f"    case 'strict':if(acc%7===0)throw new DiagnosticError('E{idx:03d}','invalid {f1}',node.offset|0);result=acc^ctx.epoch;break;\n"
            f"    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;\n"
            f"    default:result=Array.isArray(result)?result.slice(0,{k1 % 13 + 3}):String(result??'').trim();\n"
            f"  }}\n"
            f"  ctx.metrics&&(ctx.metrics['{v}_{n}']=(ctx.metrics['{v}_{n}']||0)+1);\n"
            f"  return {{id:'{n}_{idx}',mode,acc,value:result}};\n"
            f"}}\n"
        )
        idx += 1
    raw = "".join(chunks).encode("utf-8")
    # Trim cleanly to exact target_bytes without splitting UTF-8 (ASCII only)
    return raw[: target_bytes - 1] + b"\n"


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    write_det(OUT / "mixed_project" / "app.py", make_app_py())
    write_det(OUT / "mixed_project" / "table.csv", make_table_csv())
    write_det(OUT / "mixed_project" / "data.json", make_data_json())
    write_det(OUT / "mixed_project" / "diagram.svg", make_diagram_svg())
    write_det(OUT / "structured_f64.bin", make_structured_f64())
    write_det(OUT / "structured_pcm.wav", make_structured_wav())
    write_det(OUT / "control_csprng.bin", make_control_csprng(8192))
    write_det(OUT / "worst_loss_code.js", make_worst_loss_js(16384))

    workload_defs = [
        ("mixed_project", "mixed_folder", "Mixed synthetic Python/CSV/JSON/SVG project folder"),
        ("structured_f64.bin", "scientific_f64", "Synthetic 4-channel float64 sensor array"),
        ("structured_pcm.wav", "audio_pcm", "Synthetic mono 16-bit PCM WAV"),
        ("control_csprng.bin", "csprng_control", "Incompressible SHA-256 CTR control"),
        ("worst_loss_code.js", "unstructured_code", "16 KiB unstructured JS module (PAQ8PX/cmix advantage case)"),
    ]
    workloads = []
    total_bytes = 0
    for rel, cat, desc in workload_defs:
        p = OUT / rel
        if p.is_dir():
            files = sorted(f for f in p.rglob("*") if f.is_file())
            b = sum(f.stat().st_size for f in files)
            entries = [{"path": f.relative_to(OUT).as_posix(), "bytes": f.stat().st_size, "sha256": sha256_file(f)} for f in files]
            workloads.append({"path": rel, "category": cat, "description": desc, "bytes": b, "file_count": len(files), "files": entries})
        else:
            b = p.stat().st_size
            workloads.append({"path": rel, "category": cat, "description": desc, "bytes": b, "file_count": 1, "sha256": sha256_file(p)})
        total_bytes += b

    assert total_bytes <= MAX_TOTAL_BYTES, f"public_fixture exceeded 150 KB budget: {total_bytes} B"
    manifest = {
        "schema_version": 1,
        "fixture_id": "prism_public_fixture_v1",
        "license": "CC0-1.0 (100% repo-synthetic deterministic generator; zero external data or model weights)",
        "generator": "lab/archive/rivals/build_public_fixture.py",
        "total_bytes": total_bytes,
        "max_budget_bytes": MAX_TOTAL_BYTES,
        "workloads": workloads,
    }
    write_det(OUT / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(f"public_fixture built: {len(workloads)} workloads, {total_bytes:,} B ({total_bytes/1024:.1f} KiB) <= 150 KiB")
    for w in workloads:
        print(f"  {w['path']:24s} {w['category']:18s} {w['bytes']:>7,} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
