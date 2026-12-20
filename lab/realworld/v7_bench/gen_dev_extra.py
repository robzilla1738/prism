#!/usr/bin/env python3
"""Generate deterministic synthetic/local dev-stress corpora for Phase 3 sweeps.

Every generated artifact is labeled `synth_dev` or `local_dev` in manifest.tsv
and must NEVER be cited as unseen holdout or production evidence.
Stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import struct
import wave


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_entry(
    out_dir: pathlib.Path,
    rows: list[tuple[str, str, str, int, str, str]],
    name: str,
    category: str,
    split: str,
    data: bytes,
    provenance: str,
) -> None:
    (out_dir / name).write_bytes(data)
    rows.append((name, category, split, len(data), sha256_bytes(data), provenance))


def gen_jsonl_telemetry(seed: int, target_bytes: int) -> bytes:
    rng = random.Random(seed)
    services = ["api-gateway", "auth-svc", "billing", "ingest-worker", "search-idx", "cdn-edge"]
    regions = ["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1"]
    routes = ["/v1/events", "/v1/query", "/v2/upload", "/healthz", "/v1/users/me", "/v1/invoices"]
    methods = ["GET", "POST", "PUT", "DELETE"]
    buf = bytearray()
    ts_base = 1766200000000  # fixed epoch ms
    seq = 0
    while len(buf) < target_bytes:
        ts_base += rng.randint(5, 120)
        seq += 1
        status = 200 if rng.random() < 0.94 else rng.choice([201, 204, 400, 401, 404, 429, 500, 503])
        rec = {
            "ts": ts_base,
            "seq": seq,
            "svc": services[rng.randrange(len(services))],
            "region": regions[rng.randrange(len(regions))],
            "method": methods[0] if rng.random() < 0.7 else methods[rng.randrange(len(methods))],
            "route": routes[rng.randrange(len(routes))],
            "status": status,
            "lat_ms": round(max(0.4, rng.gauss(22.0, 9.5) + (180.0 if status >= 500 else 0.0)), 2),
            "bytes_out": rng.randint(120, 4800) if status < 400 else rng.randint(48, 320),
            "ok": status < 400,
            "err": None if status < 400 else f"E_{status}",
            "pod": f"pod-{rng.randint(1, 12):02d}",
        }
        buf.extend(json.dumps(rec, separators=(",", ":")).encode("utf-8"))
        buf.append(10)
    return bytes(buf)


def gen_nginx_access_log(seed: int, target_bytes: int) -> bytes:
    rng = random.Random(seed)
    paths = [
        "/index.html",
        "/assets/app.8f2a1c.js",
        "/assets/main.3d91b4.css",
        "/api/v1/items?page=1",
        "/api/v1/items?page=2",
        "/api/v1/search?q=prism",
        "/favicon.ico",
        "/robots.txt",
        "/metrics",
    ]
    agents = [
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Mozilla/5.0 (X11; Linux x86_64) Gecko/20100101 Firefox/135.0",
        "curl/8.11.1",
        "kube-probe/1.31",
    ]
    ips = [f"10.{rng.randint(0,3)}.{rng.randint(1,40)}.{rng.randint(1,250)}" for _ in range(120)]
    buf = bytearray()
    sec = 0
    while len(buf) < target_bytes:
        if rng.random() < 0.72:
            sec += rng.randint(0, 2)
        else:
            sec += rng.randint(1, 5)
        day = 1 + (sec // 86400)
        rem = sec % 86400
        hh, mm, ss = rem // 3600, (rem // 60) % 60, rem % 60
        ip = ips[rng.randrange(len(ips))]
        method = "GET" if rng.random() < 0.88 else "POST"
        path = paths[rng.randrange(len(paths))]
        status = 200 if rng.random() < 0.91 else rng.choice([204, 301, 304, 404, 502])
        nbytes = 0 if status in (204, 304) else rng.randint(250, 65000)
        ua = agents[rng.randrange(len(agents))]
        line = (
            f'{ip} - - [{day:02d}/Dec/2026:{hh:02d}:{mm:02d}:{ss:02d} +0000] '
            f'"{method} {path} HTTP/1.1" {status} {nbytes} "-" "{ua}"\n'
        )
        buf.extend(line.encode("ascii"))
    return bytes(buf)


def gen_sensor_f64(seed: int, n_bytes: int) -> bytes:
    rng = random.Random(seed)
    n = n_bytes // 8
    out = bytearray(n * 8)
    v = [21.5, 1013.25, 48.0, 0.0]
    for i in range(n):
        ch = i & 3
        drift = 0.002 * math.sin(i * 0.0007 + ch)
        v[ch] += drift + rng.gauss(0.0, 0.0015)
        struct.pack_into("<d", out, i * 8, round(v[ch], 4))
    return bytes(out)


def gen_waveform_f32(seed: int, n_bytes: int) -> bytes:
    rng = random.Random(seed)
    n = n_bytes // 4
    out = bytearray(n * 4)
    for i in range(n):
        t = i / 48000.0
        env = 0.5 + 0.45 * math.sin(2.0 * math.pi * 1.5 * t)
        val = env * (
            0.55 * math.sin(2.0 * math.pi * 220.0 * t)
            + 0.25 * math.sin(2.0 * math.pi * 554.37 * t)
            + 0.12 * math.sin(2.0 * math.pi * 880.0 * t)
        ) + rng.gauss(0.0, 0.0004)
        struct.pack_into("<f", out, i * 4, val)
    return bytes(out)


def gen_telemetry_i32(seed: int, n_bytes: int) -> bytes:
    rng = random.Random(seed)
    n = n_bytes // 4
    out = bytearray(n * 4)
    acc = 1_000_000
    vel = 7
    for i in range(n):
        if (i & 63) == 0:
            vel = rng.randint(-12, 24)
        acc += vel + rng.randint(-3, 3)
        struct.pack_into("<i", out, i * 4, acc)
    return bytes(out)


def gen_wav_16b_stereo(seed: int, frames: int, rate: int = 44100) -> bytes:
    rng = random.Random(seed)
    import io

    pcm = bytearray(frames * 4)
    for i in range(frames):
        t = i / rate
        env = 0.45 + 0.4 * math.sin(2.0 * math.pi * 0.8 * t)
        mid = env * (
            12000.0 * math.sin(2.0 * math.pi * 261.63 * t)
            + 7500.0 * math.sin(2.0 * math.pi * 329.63 * t)
            + 5000.0 * math.sin(2.0 * math.pi * 392.00 * t)
        )
        side = 900.0 * math.sin(2.0 * math.pi * 523.25 * t)
        l = max(-32768, min(32767, int(mid + side + rng.randint(-3, 3))))
        r = max(-32768, min(32767, int(mid - side + rng.randint(-3, 3))))
        struct.pack_into("<hh", pcm, i * 4, l, r)
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return bio.getvalue()


def gen_wav_24b_stereo(seed: int, frames: int, rate: int = 48000) -> bytes:
    rng = random.Random(seed)
    import io

    pcm = bytearray(frames * 6)
    pos = 0
    for i in range(frames):
        t = i / rate
        # Quiet ambient + slow phrase envelope
        env = max(0.0, math.sin(2.0 * math.pi * 0.4 * t)) ** 2
        mid = env * (
            42000.0 * math.sin(2.0 * math.pi * 196.0 * t)
            + 18000.0 * math.sin(2.0 * math.pi * 392.0 * t)
        )
        side = env * 6500.0 * math.sin(2.0 * math.pi * 293.66 * t)
        for s in (mid + side, mid - side):
            v = max(-8388608, min(8388607, int(s + rng.randint(-12, 12))))
            u = v & 0xFFFFFF
            pcm[pos] = u & 0xFF
            pcm[pos + 1] = (u >> 8) & 0xFF
            pcm[pos + 2] = (u >> 16) & 0xFF
            pos += 3
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(3)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return bio.getvalue()


def gen_incompressible(seed: int, n_bytes: int) -> bytes:
    # Deterministic ChaCha-free counter hash stream (cryptographically flat).
    out = bytearray()
    ctr = 0
    prefix = struct.pack("<Q", seed)
    while len(out) < n_bytes:
        h = hashlib.blake2b(prefix + struct.pack("<Q", ctr), digest_size=64).digest()
        out.extend(h)
        ctr += 1
    return bytes(out[:n_bytes])


def collect_rust_source(repo_root: pathlib.Path) -> tuple[bytes, int]:
    # Exclude experimental crates/prism-lzx/src/v7 so corpus bytes stay stable during Phase 3.
    crates = repo_root / "crates"
    paths = sorted(
        p for p in crates.rglob("*.rs") if "prism-lzx/src/v7/" not in p.as_posix() and "/tests/v7_" not in p.as_posix()
    )
    buf = bytearray()
    for p in paths:
        rel = p.relative_to(repo_root).as_posix()
        buf.extend(f"// === FILE: {rel} ===\n".encode("utf-8"))
        buf.extend(p.read_bytes())
        if not buf.endswith(b"\n"):
            buf.append(10)
    return bytes(buf), len(paths)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="target/w-inmem/dev-extra")
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = pathlib.Path(args.repo_root).resolve()
    rows: list[tuple[str, str, str, int, str, str]] = []

    write_entry(
        out_dir, rows, "jsonl_telemetry.jsonl", "jsonl", "synth_dev",
        gen_jsonl_telemetry(args.seed + 1, 5_000_000),
        f"gen_dev_extra.py:jsonl_telemetry(seed={args.seed + 1})",
    )
    write_entry(
        out_dir, rows, "nginx_access.log", "logs", "synth_dev",
        gen_nginx_access_log(args.seed + 2, 5_000_000),
        f"gen_dev_extra.py:nginx_access_log(seed={args.seed + 2})",
    )
    write_entry(
        out_dir, rows, "sensor_f64.bin", "numeric_float", "synth_dev",
        gen_sensor_f64(args.seed + 3, 4_000_000),
        f"gen_dev_extra.py:sensor_f64(seed={args.seed + 3})",
    )
    write_entry(
        out_dir, rows, "waveform_f32.bin", "numeric_float", "synth_dev",
        gen_waveform_f32(args.seed + 4, 4_000_000),
        f"gen_dev_extra.py:waveform_f32(seed={args.seed + 4})",
    )
    write_entry(
        out_dir, rows, "telemetry_i32.bin", "numeric_int", "synth_dev",
        gen_telemetry_i32(args.seed + 5, 4_000_000),
        f"gen_dev_extra.py:telemetry_i32(seed={args.seed + 5})",
    )
    write_entry(
        out_dir, rows, "harmonic_16b.wav", "audio_pcm", "synth_dev",
        gen_wav_16b_stereo(args.seed + 6, 882_000),  # 20s @ 44.1kHz stereo 16b (~3.53 MB)
        f"gen_dev_extra.py:harmonic_16b_wav(seed={args.seed + 6})",
    )
    write_entry(
        out_dir, rows, "quiet_24b.wav", "audio_pcm", "synth_dev",
        gen_wav_24b_stereo(args.seed + 7, 576_000),  # 12s @ 48kHz stereo 24b (~3.46 MB)
        f"gen_dev_extra.py:quiet_24b_wav(seed={args.seed + 7})",
    )

    prism_bin = repo_root / "target/release/prism"
    if prism_bin.is_file():
        write_entry(
            out_dir, rows, "arm64_bin.macho", "bin_arm64", "local_dev",
            prism_bin.read_bytes(),
            "copy of local target/release/prism (ARM64 Mach-O)",
        )

    rust_src, n_files = collect_rust_source(repo_root)
    write_entry(
        out_dir, rows, "rust_source.rs", "source_code", "local_dev",
        rust_src,
        f"concatenated {n_files} sorted crates/**/*.rs (excl. v7/)",
    )

    write_entry(
        out_dir, rows, "incomp_rand_4m.bin", "incompressible", "synth_dev",
        gen_incompressible(args.seed + 10, 4 * 1024 * 1024),
        f"gen_dev_extra.py:blake2b_counter(seed={args.seed + 10})",
    )

    manifest = out_dir / "manifest.tsv"
    lines = ["file\tcategory\tsplit\tbytes\tsha256\tprovenance"]
    for name, cat, split, nbytes, digest, prov in rows:
        lines.append(f"{name}\t{cat}\t{split}\t{nbytes}\t{digest}\t{prov}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} dev-stress files + {manifest}")
    for line in lines[1:]:
        print(" ", line)


if __name__ == "__main__":
    main()
