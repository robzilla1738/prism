#!/usr/bin/env python3
"""Generate compact deterministic conformance vectors for `ref_decode_pzx1.py`.

Creates synthetic-only payloads in a temporary directory, encodes them using the
verified standalone safe-Rust binaries in `../bin/` (`A6B3`, `CVN3`, `FLC4`) and
the `C03 v3` empirical-tree-delta encoder (`C3V3`), verifies round-trip magic bytes,
and writes `vectors.json` + encoded `.bin` fixtures in this directory.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
INV_DIR = os.path.dirname(HERE)
BIN_DIR = os.path.join(INV_DIR, "bin")

sys.path.insert(0, INV_DIR)
import exp_c03_v3_emp_tree as v3
import proto_c03_cross_stream_deflate as c03


def _canon_cl_rle(all_lens: list[int]) -> list[list[int]]:
    ops: list[list[int]] = []
    n = len(all_lens)
    i = 0
    while i < n:
        val = all_lens[i]
        j = i + 1
        while j < n and all_lens[j] == val:
            j += 1
        cnt = j - i
        if val == 0:
            while cnt >= 11:
                take = min(138, cnt)
                ops.append([18, take - 11])
                cnt -= take
            while cnt >= 3:
                take = min(10, cnt)
                ops.append([17, take - 3])
                cnt -= take
            for _ in range(cnt):
                ops.append([0, 0])
        else:
            ops.append([val, 0])
            cnt -= 1
            while cnt >= 3:
                take = min(6, cnt)
                ops.append([16, take - 3])
                cnt -= take
            for _ in range(cnt):
                ops.append([val, 0])
        i = j
    return ops


def _make_f64_raw() -> bytes:
    """512 smooth LE f64 rows (stride=8) with sparse exact-zero rows + 3-byte prefix."""
    out = bytearray(b"\x01\x02\x03")
    for i in range(512):
        if i % 17 == 0:
            out.extend(b"\x00" * 8)
        else:
            val = 100.0 + 0.25 * i + 2.5 * math.sin(i * 0.13) + 0.001 * (i % 9)
            out.extend(struct.pack("<d", val))
    return bytes(out)


def _make_csv_raw() -> bytes:
    """Compact ~3 KiB CSV exercising header, categoricals, monotone IDs, derived col, and suffix."""
    cats = ["North", "South", "East", "West"]
    grades = ['"A-1"', '"B-2"', '"C-3"']
    lines = ["id,region,grade,a,b,c,derived,note"]
    for i in range(1, 65):
        a = 10 + (i * 3) % 40
        b = 100 + (i * 7) % 120
        c = 50 + (i * 5) % 80
        # In CVN3: na*(nb+nc) / div with div=2000 -> integer at scale=1 is na*(nb+nc)/2000
        scaled = (a * (b + c) + 1000) // 2000
        d_str = f"{scaled // 10}.{scaled % 10}".rstrip("0").rstrip(".")
        note = "ok" if i % 4 else "rev"
        lines.append(
            f"{1000 + i},{cats[i % len(cats)]},{grades[i % len(grades)]},{a},{b},{c},{d_str},{note}"
        )
    return ("\n".join(lines) + "\n#EOF_TAIL").encode("ascii")


def _make_wav_raw() -> bytes:
    """Valid 16-bit mono 16 kHz PCM WAV (4096 B audio) + 10-byte trailing INFO chunk."""
    sr = 16000
    nframes = 2048
    pcm = bytearray()
    for i in range(nframes):
        t = i / sr
        f = 330.0 + 420.0 * (i / nframes)
        amp = 12000.0 * (0.65 + 0.35 * math.sin(2.0 * math.pi * 3.0 * t))
        sample = int(round(amp * math.sin(2.0 * math.pi * f * t)))
        sample = max(-32768, min(32767, sample))
        pcm.extend(struct.pack("<h", sample))
    data_len = len(pcm)
    tail = b"JUNK\x02\x00\x00\x00\xaa\x55"
    riff_size = 36 + data_len + len(tail)
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sr,
        sr * 2,
        2,
        16,
        b"data",
        data_len,
    )
    return hdr + bytes(pcm) + tail


def _encode_c3v3(streams: list[bytes]) -> tuple[bytes, bytes]:
    """Encode raw Deflate streams into `C3V3` wire format; return (encoded, raw_concat)."""
    re_enc = c03.RangeEncoder()
    lm = c03.AdaptiveCtxModel(17)
    rf = c03.AdaptiveCtxModel(2)
    raw_concat = bytearray()
    s_metas = []

    for rd_bytes in streams:
        parsed = c03.parse_deflate_exact(rd_bytes)
        rebuilt = c03.serialize_deflate_exact(
            parsed["payload"], parsed["blocks"], parsed["tokens"], parsed["end_pad"]
        )
        if rebuilt != rd_bytes:
            raise RuntimeError("C03 Deflate parse/serialize round-trip mismatch")
        raw_concat.extend(struct.pack("<I", len(rd_bytes)))
        raw_concat.extend(rd_bytes)

        tpos = 0
        b_metas = []
        dyn_count = 0
        for blk in parsed["blocks"]:
            bt = blk["btype"]
            if bt == 0:
                b_metas.append(
                    {"bfinal": blk["bfinal"], "btype": 0, "pad": blk["pad"], "len": blk["len"]}
                )
            elif bt == 1:
                tpos += blk["ntok"]
                b_metas.append({"bfinal": blk["bfinal"], "btype": 1, "ntok": blk["ntok"]})
            else:
                dyn_count += 1
                ntok = blk["ntok"]
                hdr = blk["hdr"]
                f_ll, f_d = v3._empirical_freqs_for_block(parsed["tokens"][tpos : tpos + ntok])
                tpos += ntok
                p_ll = v3._package_merge_lengths(f_ll, 15)
                p_d = v3._package_merge_lengths(f_d, 15)
                a_ll, a_d = v3._actual_lens_from_hdr(hdr)
                for idx, a_val in enumerate(a_ll):
                    pv = p_ll[idx]
                    sym = 0 if a_val == pv else a_val + 1
                    lm.encode_sym(re_enc, (0 << 5) | (pv & 15) | (16 if (pv == 0 and idx < 256) else 0), sym)
                for idx, a_val in enumerate(a_d):
                    pv = p_d[idx]
                    sym = 0 if a_val == pv else a_val + 1
                    lm.encode_sym(re_enc, (1 << 5) | (pv & 15) | (16 if (pv == 0 and idx < 256) else 0), sym)
                canon = _canon_cl_rle(a_ll + a_d)
                if hdr["cl_ops"] != canon:
                    raise RuntimeError("Synthetic C3V3 stream produced non-canonical CL-RLE")
                rf.encode_sym(re_enc, 0, 1)
                cl_f = [0] * 19
                for cs, _ in canon:
                    cl_f[cs] += 1
                p_cl = v3._package_merge_lengths(cl_f, 7)
                p_cr = [p_cl[c03.CL_ORDER[i]] for i in range(hdr["hclen"] + 4)]
                for i, a_val in enumerate(hdr["cl_lens_raw"]):
                    pv = p_cr[i]
                    sym = 0 if a_val == pv else a_val + 1
                    lm.encode_sym(re_enc, 64 | (pv & 7), sym)
                b_metas.append(
                    {
                        "bfinal": blk["bfinal"],
                        "btype": 2,
                        "ntok": ntok,
                        "hlit": hdr["hlit"],
                        "hdist": hdr["hdist"],
                        "hclen": hdr["hclen"],
                    }
                )
        if dyn_count == 0:
            raise RuntimeError("Synthetic C3V3 stream has no dynamic Huffman block")
        s_metas.append(
            {
                "payload_hex": parsed["payload"].hex(),
                "tokens": parsed["tokens"],
                "end_pad": parsed["end_pad"],
                "blocks": b_metas,
            }
        )

    pay_blob = zlib.compress(json.dumps({"streams": s_metas}, separators=(",", ":")).encode("ascii"), 9)
    rc_bytes = re_enc.finish()
    encoded = (
        b"C3V3"
        + struct.pack("<III", len(streams), len(raw_concat), len(pay_blob))
        + pay_blob
        + struct.pack("<I", len(rc_bytes))
        + rc_bytes
    )
    return encoded, bytes(raw_concat)


def _deflate_raw(data: bytes, level: int = 6) -> bytes:
    co = zlib.compressobj(level=level, wbits=-15)
    return co.compress(data) + co.flush()


def _make_deflate_streams() -> list[bytes]:
    """Two distinct repetitive synthetic texts encoded with zlib level 6 dynamic Huffman blocks."""
    s1 = "".join(
        f"row={i:03d};zone={'NW' if i % 2 == 0 else 'SE'};code=ALPHA_{i % 7};qty={10 + (i * 3) % 25};"
        f"status={'OPEN' if i % 3 else 'CLOSED'};msg=calibration_segment_{i % 5}\n"
        for i in range(40)
    ).encode("ascii")
    s2 = "".join(
        f"{{\"k\":{i},\"tag\":\"item-{i % 6}\",\"kind\":\"{'metric' if i % 2 else 'event'}\","
        f"\"v\":{100 + (i * 11) % 50},\"ok\":{'true' if i % 4 else 'false'}}}\n"
        for i in range(36)
    ).encode("ascii")
    return [_deflate_raw(s1, 6), _deflate_raw(s2, 6)]


def _run_enc(cmd: list[str], out_path: str, expected_magic: bytes) -> bytes:
    subprocess.run(cmd, check=True)
    enc = open(out_path, "rb").read()
    if enc[:4] != expected_magic:
        raise RuntimeError(f"Expected magic {expected_magic!r}, got {enc[:4]!r} for {out_path}")
    return enc


def main() -> int:
    vectors = []
    with tempfile.TemporaryDirectory() as td:
        # 1) A6B3 (blind column-sort + rANS/RLE0/A12)
        f64_raw = _make_f64_raw()
        f64_in = os.path.join(td, "f64.raw")
        f64_out = os.path.join(HERE, "vec_a6b3.bin")
        open(f64_in, "wb").write(f64_raw)
        f64_enc = _run_enc(
            [os.path.join(BIN_DIR, "proto_a06_a12_blind"), "enc", "plain", f64_in, f64_out],
            f64_out,
            b"A6B3",
        )
        vectors.append(
            {
                "id": "synth_f64_stride8",
                "format": "A6B3",
                "encoded_file": "vec_a6b3.bin",
                "raw_bytes": len(f64_raw),
                "raw_sha256": hashlib.sha256(f64_raw).hexdigest(),
                "encoded_bytes": len(f64_enc),
            }
        )

        # 2) CVN3 (zero-sort compact columnar CSV)
        csv_raw = _make_csv_raw()
        csv_in = os.path.join(td, "csv.raw")
        csv_out = os.path.join(HERE, "vec_cvn3.bin")
        open(csv_in, "wb").write(csv_raw)
        csv_enc = _run_enc(
            [os.path.join(BIN_DIR, "proto_cvna_tiny"), "enc", csv_in, csv_out],
            csv_out,
            b"CVN3",
        )
        vectors.append(
            {
                "id": "synth_csv_64r",
                "format": "CVN3",
                "encoded_file": "vec_cvn3.bin",
                "raw_bytes": len(csv_raw),
                "raw_sha256": hashlib.sha256(csv_raw).hexdigest(),
                "encoded_bytes": len(csv_enc),
            }
        )

        # 3) FLC4 (frame-adaptive Fixed/LPC + Rice 16-bit PCM WAV)
        wav_raw = _make_wav_raw()
        wav_in = os.path.join(td, "wav.raw")
        wav_out = os.path.join(HERE, "vec_flc4.bin")
        open(wav_in, "wb").write(wav_raw)
        wav_enc = _run_enc(
            [os.path.join(BIN_DIR, "proto_wav_flac_lpc4"), "enc", "512", wav_in, wav_out],
            wav_out,
            b"FLC4",
        )
        vectors.append(
            {
                "id": "synth_wav_chirp",
                "format": "FLC4",
                "encoded_file": "vec_flc4.bin",
                "raw_bytes": len(wav_raw),
                "raw_sha256": hashlib.sha256(wav_raw).hexdigest(),
                "encoded_bytes": len(wav_enc),
            }
        )

        # 4) C3V3 (2-stream empirical-tree-delta + canonical CL-RLE + persistent RC)
        c3_enc, c3_raw = _encode_c3v3(_make_deflate_streams())
        c3_out = os.path.join(HERE, "vec_c3v3.bin")
        open(c3_out, "wb").write(c3_enc)
        vectors.append(
            {
                "id": "synth_deflate_2s",
                "format": "C3V3",
                "encoded_file": "vec_c3v3.bin",
                "raw_bytes": len(c3_raw),
                "raw_sha256": hashlib.sha256(c3_raw).hexdigest(),
                "encoded_bytes": len(c3_enc),
            }
        )

    manifest = {
        "schema": "prism-pzx1-ref-vectors-v1",
        "note": "Synthetic-only deterministic conformance vectors; zero licensed/external data.",
        "vectors": vectors,
    }
    manifest_path = os.path.join(HERE, "vectors.json")
    open(manifest_path, "w").write(json.dumps(manifest, indent=2) + "\n")
    total_enc = sum(v["encoded_bytes"] for v in vectors)
    print(f"Wrote {len(vectors)} vectors + vectors.json (encoded total={total_enc} B)")
    for v in vectors:
        print(f"  {v['id']:18s} {v['format']} raw={v['raw_bytes']:5d} enc={v['encoded_bytes']:5d} sha={v['raw_sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
