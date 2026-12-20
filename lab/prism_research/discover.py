#!/usr/bin/env python3
"""Prism Research — Autonomous reversible-transform discovery engine (Phase 8 R2).

Evaluates reversible, self-contained byte pre-transforms directly in front of
REAL Prism PZS v7 (`v7:auto` L3, `v7:l8` L8, `v7:ultra` L9 via libprism_ffi),
compared against real `zstd:3` and `br:11` reference baselines.

Strictly separates DEV and disjoint VALIDATION splits (never accesses holdout-v3),
verifies SHA-256 byte-exact roundtrip on every input, computes a multi-objective
Pareto frontier, rejects overfitters automatically, and appends every experiment
to registry.jsonl. Stdlib + repo bindings/python/prism_py.py only.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import math
import pathlib
import re
import resource
import struct
import subprocess
import sys
import time
from typing import Callable

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RESEARCH_DIR = pathlib.Path(__file__).resolve().parent
REGISTRY_PATH = RESEARCH_DIR / "registry.jsonl"
REPORT_JSON = RESEARCH_DIR / "discovery_v2_report.json"
REPORT_MD = RESEARCH_DIR / "discovery_v2_report.md"

sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))
from prism_py import PrismV7  # noqa: E402

MAX_SLICE_BYTES = 131_072
OVERFIT_DEV_MIN_GAIN_PCT = 0.2
OVERFIT_VAL_MAX_REGRESS_PCT = 0.05

PHRASE_RE = re.compile(
    rb'[<"][A-Za-z0-9_./:-]{3,20}[>"= :]|[A-Za-z_][A-Za-z0-9_$-]{3,19}'
)
JSON_KEY_RE = re.compile(rb'"([A-Za-z0-9_./-]{2,28})":')

ESC_BYTE = 0xFD
DICT_ESC = 0xFE

# Encoding layout for utf8_cp_id:
#   0x00..0x7F  : literal ASCII byte
#   0x80..0xEF  : 112 most frequent multi-byte UTF-8 codepoints (1 byte!)
#   0xF0..0xFD  : 14 * 256 = 3,584 next multi-byte codepoints (2 bytes!)
#   0xFE <raw>  : raw escaped byte >= 0x80 (rare codepoint or invalid UTF-8)
CP_ONE_BYTE_BASE = 0x80
CP_ONE_BYTE_COUNT = 112  # 0x80..=0xEF
CP_TWO_BYTE_BASE = 0xF0
CP_TWO_BYTE_LEADS = 14   # 0xF0..=0xFD
CP_TWO_BYTE_COUNT = CP_TWO_BYTE_LEADS * 256
CP_RAW_ESC = 0xFE
CP_MAX_VOCAB = CP_ONE_BYTE_COUNT + CP_TWO_BYTE_COUNT


def assert_not_holdout_v3(path: pathlib.Path) -> None:
    if "holdout-v3" in str(path) or "holdout_v3" in str(path):
        raise ValueError(f"Refusing to access sealed holdout-v3 path: {path}")


# ---------------------------------------------------------------------------
# Reversible Byte Transforms (100% self-contained header/dictionary charged)
# ---------------------------------------------------------------------------

def _u32(n: int) -> bytes:
    return struct.pack("<I", n)


def _read_u32(buf: bytes, pos: int) -> tuple[int, int]:
    return struct.unpack_from("<I", buf, pos)[0], pos + 4


def _byte_plane_fwd(data: bytes, stride: int) -> bytes:
    n = len(data)
    if n < stride * 2:
        return b"\x00" + data
    out = bytearray(5 + n)
    out[0] = 1
    struct.pack_into("<I", out, 1, n)
    pos = 5
    for r in range(stride):
        sl = data[r::stride]
        out[pos : pos + len(sl)] = sl
        pos += len(sl)
    return bytes(out)


def _byte_plane_inv(buf: bytes, stride: int) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    n, pos = _read_u32(buf, 1)
    out = bytearray(n)
    for r in range(stride):
        count = (n - r + stride - 1) // stride
        out[r::stride] = buf[pos : pos + count]
        pos += count
    return bytes(out)


def _delta_fwd(data: bytes, stride: int) -> bytes:
    if len(data) <= stride:
        return data
    out = bytearray(data[:stride])
    out.extend((a - b) & 0xFF for a, b in zip(data[stride:], data))
    return bytes(out)


def _delta_inv(buf: bytes, stride: int) -> bytes:
    if len(buf) <= stride:
        return buf
    out = bytearray(buf)
    for i in range(stride, len(buf)):
        out[i] = (out[i] + out[i - stride]) & 0xFF
    return bytes(out)


def _xor_delta_fwd(data: bytes, stride: int) -> bytes:
    if len(data) <= stride:
        return data
    out = bytearray(data[:stride])
    out.extend(a ^ b for a, b in zip(data[stride:], data))
    return bytes(out)


def _xor_delta_inv(buf: bytes, stride: int) -> bytes:
    if len(buf) <= stride:
        return buf
    out = bytearray(buf)
    for i in range(stride, len(buf)):
        out[i] ^= out[i - stride]
    return bytes(out)


def _iter_utf8_tokens(data: bytes) -> list[tuple[bool, bytes]]:
    """Split bytes into (is_multibyte_cp, raw_bytes) preserving invalid UTF-8 verbatim."""
    toks: list[tuple[bool, bytes]] = []
    n = len(data)
    i = 0
    while i < n:
        b = data[i]
        if b < 0x80:
            toks.append((False, data[i : i + 1]))
            i += 1
        elif 0xC2 <= b <= 0xDF and i + 1 < n and 0x80 <= data[i + 1] <= 0xBF:
            toks.append((True, data[i : i + 2]))
            i += 2
        elif (
            0xE0 <= b <= 0xEF
            and i + 2 < n
            and 0x80 <= data[i + 1] <= 0xBF
            and 0x80 <= data[i + 2] <= 0xBF
        ):
            cp = ((b & 0x0F) << 12) | ((data[i + 1] & 0x3F) << 6) | (data[i + 2] & 0x3F)
            if cp < 0x0800 or 0xD800 <= cp <= 0xDFFF:
                toks.append((False, data[i : i + 1]))
                i += 1
            else:
                toks.append((True, data[i : i + 3]))
                i += 3
        elif (
            0xF0 <= b <= 0xF4
            and i + 3 < n
            and 0x80 <= data[i + 1] <= 0xBF
            and 0x80 <= data[i + 2] <= 0xBF
            and 0x80 <= data[i + 3] <= 0xBF
        ):
            cp = (
                ((b & 0x07) << 18)
                | ((data[i + 1] & 0x3F) << 12)
                | ((data[i + 2] & 0x3F) << 6)
                | (data[i + 3] & 0x3F)
            )
            if cp < 0x10000 or cp > 0x10FFFF:
                toks.append((False, data[i : i + 1]))
                i += 1
            else:
                toks.append((True, data[i : i + 4]))
                i += 4
        else:
            toks.append((False, data[i : i + 1]))
            i += 1
    return toks


def _utf8_cp_id_fwd(data: bytes) -> bytes:
    """Map frequent multi-byte UTF-8 chars to compact 1B/2B IDs (ASCII verbatim)."""
    n = len(data)
    if n == 0 or sum(1 for b in data if b >= 0x80) * 100 < n * 3:
        return b"\x00" + data
    toks = _iter_utf8_tokens(data)
    mb_counts: collections.Counter[bytes] = collections.Counter(raw for is_mb, raw in toks if is_mb)
    if not mb_counts:
        return b"\x00" + data

    # Check if valid multi-byte chars dominate raw high bytes (skips binary data quickly).
    mb_bytes = sum(len(raw) * c for raw, c in mb_counts.items())
    high_bytes = sum(1 for b in data if b >= 0x80)
    if mb_bytes * 10 < high_bytes * 7:
        return b"\x00" + data

    # Sort by net savings: top 112 get 1-byte IDs, next 3,584 get 2-byte IDs.
    ranked = sorted(mb_counts.items(), key=lambda kv: kv[1] * len(kv[0]), reverse=True)
    vocab = [raw for raw, c in ranked[:CP_MAX_VOCAB] if c >= 2]
    if not vocab:
        return b"\x00" + data

    id_map = {raw: idx for idx, raw in enumerate(vocab)}
    header = bytearray([1])
    header.extend(struct.pack("<H", len(vocab)))
    # Compact dictionary: packed UTF-8 bytes (self-delimiting by UTF-8 lead byte!).
    for raw in vocab:
        header.extend(raw)

    body = bytearray()
    for is_mb, raw in toks:
        if not is_mb:
            b = raw[0]
            if b < 0x80:
                body.append(b)
            else:
                body.append(CP_RAW_ESC)
                body.append(b)
            continue
        idx = id_map.get(raw)
        if idx is None:
            for b in raw:
                body.append(CP_RAW_ESC)
                body.append(b)
        elif idx < CP_ONE_BYTE_COUNT:
            body.append(CP_ONE_BYTE_BASE + idx)
        else:
            rel = idx - CP_ONE_BYTE_COUNT
            body.append(CP_TWO_BYTE_BASE + (rel >> 8))
            body.append(rel & 0xFF)

    out = bytes(header) + bytes(body)
    if len(out) >= n:
        return b"\x00" + data
    return out


def _utf8_cp_id_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    n_vocab = struct.unpack_from("<H", buf, 1)[0]
    pos = 3
    vocab: list[bytes] = []
    for _ in range(n_vocab):
        b = buf[pos]
        ln = 2 if b < 0xE0 else (3 if b < 0xF0 else 4)
        vocab.append(buf[pos : pos + ln])
        pos += ln
    out = bytearray()
    end = len(buf)
    while pos < end:
        b = buf[pos]
        pos += 1
        if b < 0x80:
            out.append(b)
        elif b < CP_TWO_BYTE_BASE:
            out.extend(vocab[b - CP_ONE_BYTE_BASE])
        elif b < CP_RAW_ESC:
            lo = buf[pos]
            pos += 1
            idx = CP_ONE_BYTE_COUNT + ((b - CP_TWO_BYTE_BASE) << 8) + lo
            out.extend(vocab[idx])
        else:
            out.append(buf[pos])
            pos += 1
    return bytes(out)


def _utf8_plane_fwd(data: bytes) -> bytes:
    """Lossless UTF-8 length-class + lead/continuation plane split (for ablation vs cp_id)."""
    n = len(data)
    if n == 0 or sum(1 for b in data if b >= 0x80) * 100 < n * 2:
        return b"\x00" + data
    cls = bytearray()
    p1 = bytearray()
    p2l, p2c = bytearray(), bytearray()
    p3l, p3c1, p3c2 = bytearray(), bytearray(), bytearray()
    p4l, p4c1, p4c2, p4c3 = bytearray(), bytearray(), bytearray(), bytearray()
    pinv = bytearray()
    for is_mb, raw in _iter_utf8_tokens(data):
        if not is_mb:
            b = raw[0]
            if b < 0x80:
                cls.append(1)
                p1.append(b)
            else:
                cls.append(0)
                pinv.append(b)
        elif len(raw) == 2:
            cls.append(2)
            p2l.append(raw[0]); p2c.append(raw[1])
        elif len(raw) == 3:
            cls.append(3)
            p3l.append(raw[0]); p3c1.append(raw[1]); p3c2.append(raw[2])
        else:
            cls.append(4)
            p4l.append(raw[0]); p4c1.append(raw[1]); p4c2.append(raw[2]); p4c3.append(raw[3])
    parts = [cls, p1, p2l, p2c, p3l, p3c1, p3c2, p4l, p4c1, p4c2, p4c3, pinv]
    out = bytearray(b"\x01")
    for p in parts:
        out.extend(_u32(len(p)))
    for p in parts:
        out.extend(p)
    return bytes(out)


def _utf8_plane_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    pos = 1
    parts: list[bytes] = []
    lens = []
    for _ in range(12):
        val, pos = _read_u32(buf, pos)
        lens.append(val)
    for ln in lens:
        parts.append(buf[pos : pos + ln])
        pos += ln
    cls, p1, p2l, p2c, p3l, p3c1, p3c2, p4l, p4c1, p4c2, p4c3, pinv = parts
    i1 = i2 = i3 = i4 = ii = 0
    out = bytearray()
    for c in cls:
        if c == 1:
            out.append(p1[i1]); i1 += 1
        elif c == 2:
            out.extend((p2l[i2], p2c[i2])); i2 += 1
        elif c == 3:
            out.extend((p3l[i3], p3c1[i3], p3c2[i3])); i3 += 1
        elif c == 4:
            out.extend((p4l[i4], p4c1[i4], p4c2[i4], p4c3[i4])); i4 += 1
        else:
            out.append(pinv[ii]); ii += 1
    return bytes(out)


def _esc_dict_fwd(data: bytes, pattern: re.Pattern[bytes], max_entries: int, esc: int) -> bytes:
    counts = collections.Counter(pattern.findall(data))
    esc_count = data.count(esc)
    profitable = []
    for tok, c in counts.items():
        if isinstance(tok, bytes) and len(tok) >= 4 and c >= 3:
            saving = c * (len(tok) - 2) - (len(tok) + 1)
            if saving > 0:
                profitable.append((saving, tok))
    profitable.sort(reverse=True)
    vocab = [tok for _, tok in profitable[: min(max_entries, 255)]]
    if not vocab or sum(s for s, _ in profitable[: len(vocab)]) - esc_count <= 64:
        return b"\x00" + data
    slot_map = {tok: idx for idx, tok in enumerate(vocab)}
    header = bytearray([1, esc, len(vocab)])
    for tok in vocab:
        header.append(len(tok))
        header.extend(tok)
    body = bytearray()
    pos = 0
    esc_b = bytes([esc])
    esc_rep = bytes([esc, 0xFF])
    for m in pattern.finditer(data):
        ms, me = m.span()
        gap = data[pos:ms]
        body.extend(gap.replace(esc_b, esc_rep) if esc in gap else gap)
        tok = m.group(0)
        slot = slot_map.get(tok)
        if slot is not None:
            body.append(esc)
            body.append(slot)
        else:
            body.extend(tok.replace(esc_b, esc_rep) if esc in tok else tok)
        pos = me
    tail = data[pos:]
    body.extend(tail.replace(esc_b, esc_rep) if esc in tail else tail)
    return bytes(header) + bytes(body)


def _esc_dict_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    esc, n_vocab = buf[1], buf[2]
    pos = 3
    vocab: list[bytes] = []
    for _ in range(n_vocab):
        ln = buf[pos]
        pos += 1
        vocab.append(buf[pos : pos + ln])
        pos += ln
    out = bytearray()
    end = len(buf)
    while pos < end:
        b = buf[pos]
        pos += 1
        if b == esc:
            code = buf[pos]
            pos += 1
            if code == 0xFF:
                out.append(esc)
            else:
                out.extend(vocab[code])
        else:
            out.append(b)
    return bytes(out)


def _json_key_hoist_fwd(data: bytes) -> bytes:
    if data.count(b'":') < 8:
        return b"\x00" + data
    counts = collections.Counter(JSON_KEY_RE.findall(data))
    profitable = []
    for k, c in counts.items():
        full = b'"' + k + b'":'
        saving = c * (len(full) - 2) - (len(full) + 1)
        if saving > 0:
            profitable.append((saving, full))
    profitable.sort(reverse=True)
    vocab = [tok for _, tok in profitable[:255]]
    esc = DICT_ESC
    if not vocab or sum(s for s, _ in profitable[: len(vocab)]) - data.count(esc) <= 64:
        return b"\x00" + data
    slot_map = {tok: idx for idx, tok in enumerate(vocab)}
    header = bytearray([1, esc, len(vocab)])
    for tok in vocab:
        header.append(len(tok))
        header.extend(tok)
    body = bytearray()
    pos = 0
    esc_b = bytes([esc])
    esc_rep = bytes([esc, 0xFF])
    for m in JSON_KEY_RE.finditer(data):
        ms, me = m.span()
        gap = data[pos:ms]
        body.extend(gap.replace(esc_b, esc_rep) if esc in gap else gap)
        tok = m.group(0)
        slot = slot_map.get(tok)
        if slot is not None:
            body.append(esc)
            body.append(slot)
        else:
            body.extend(tok.replace(esc_b, esc_rep) if esc in tok else tok)
        pos = me
    tail = data[pos:]
    body.extend(tail.replace(esc_b, esc_rep) if esc in tail else tail)
    return bytes(header) + bytes(body)


def _entropy_split_16k_fwd(data: bytes) -> bytes:
    """Reorder incompressible (>7.6 bpb) 16 KiB chunks separately from compressible ones."""
    chunk = 16_384
    if len(data) < chunk * 2:
        return b"\x00" + data
    comp = bytearray()
    raw = bytearray()
    flags = bytearray()
    for off in range(0, len(data), chunk):
        sl = data[off : off + chunk]
        cnt = collections.Counter(sl)
        ln = len(sl)
        log_ln = math.log2(ln)
        h = sum(c * (log_ln - math.log2(c)) for c in cnt.values()) / ln
        if h >= 7.6:
            flags.append(1)
            raw.extend(sl)
        else:
            flags.append(0)
            comp.extend(sl)
    if not raw or not comp:
        return b"\x00" + data
    return (
        b"\x01"
        + _u32(len(data))
        + _u32(len(flags))
        + _u32(len(comp))
        + bytes(flags)
        + bytes(comp)
        + bytes(raw)
    )


def _entropy_split_16k_inv(buf: bytes) -> bytes:
    if not buf or buf[0] == 0:
        return buf[1:]
    total, pos = _read_u32(buf, 1)
    nflags, pos = _read_u32(buf, pos)
    ncomp, pos = _read_u32(buf, pos)
    flags = buf[pos : pos + nflags]
    pos += nflags
    comp = buf[pos : pos + ncomp]
    raw = buf[pos + ncomp :]
    ci = ri = 0
    out = bytearray()
    chunk = 16_384
    rem = total
    for fl in flags:
        take = min(chunk, rem)
        if fl:
            out.extend(raw[ri : ri + take])
            ri += take
        else:
            out.extend(comp[ci : ci + take])
            ci += take
        rem -= take
    return bytes(out)


@dataclasses.dataclass(frozen=True)
class Transform:
    name: str
    forward: Callable[[bytes], bytes]
    inverse: Callable[[bytes], bytes]


PRIMITIVES: dict[str, Transform] = {
    "identity": Transform("identity", lambda b: b, lambda b: b),
    "byte_plane_2": Transform("byte_plane_2", lambda b: _byte_plane_fwd(b, 2), lambda b: _byte_plane_inv(b, 2)),
    "byte_plane_4": Transform("byte_plane_4", lambda b: _byte_plane_fwd(b, 4), lambda b: _byte_plane_inv(b, 4)),
    "byte_plane_8": Transform("byte_plane_8", lambda b: _byte_plane_fwd(b, 8), lambda b: _byte_plane_inv(b, 8)),
    "delta_1": Transform("delta_1", lambda b: _delta_fwd(b, 1), lambda b: _delta_inv(b, 1)),
    "delta_2": Transform("delta_2", lambda b: _delta_fwd(b, 2), lambda b: _delta_inv(b, 2)),
    "delta_4": Transform("delta_4", lambda b: _delta_fwd(b, 4), lambda b: _delta_inv(b, 4)),
    "xor_4": Transform("xor_4", lambda b: _xor_delta_fwd(b, 4), lambda b: _xor_delta_inv(b, 4)),
    "utf8_plane": Transform("utf8_plane", _utf8_plane_fwd, _utf8_plane_inv),
    "utf8_cp_id": Transform("utf8_cp_id", _utf8_cp_id_fwd, _utf8_cp_id_inv),
    "phrase_dict_64": Transform(
        "phrase_dict_64",
        lambda b: _esc_dict_fwd(b, PHRASE_RE, 64, ESC_BYTE),
        _esc_dict_inv,
    ),
    "phrase_dict_128": Transform(
        "phrase_dict_128",
        lambda b: _esc_dict_fwd(b, PHRASE_RE, 128, ESC_BYTE),
        _esc_dict_inv,
    ),
    "phrase_dict_255": Transform(
        "phrase_dict_255",
        lambda b: _esc_dict_fwd(b, PHRASE_RE, 255, ESC_BYTE),
        _esc_dict_inv,
    ),
    "json_key_hoist": Transform("json_key_hoist", _json_key_hoist_fwd, _esc_dict_inv),
    "entropy_split_16k": Transform("entropy_split_16k", _entropy_split_16k_fwd, _entropy_split_16k_inv),
}


def compose(names: tuple[str, ...]) -> Transform:
    steps = [PRIMITIVES[n] for n in names]

    def fwd(data: bytes) -> bytes:
        cur = data
        for st in steps:
            cur = st.forward(cur)
        return cur

    def inv(buf: bytes) -> bytes:
        cur = buf
        for st in reversed(steps):
            cur = st.inverse(cur)
        return cur

    return Transform("+".join(names), fwd, inv)


# ---------------------------------------------------------------------------
# Disjoint Dev & Validation Splits (reclassified dev/hv1/hv2; NEVER holdout-v3)
# ---------------------------------------------------------------------------

def _load_slice(path: pathlib.Path, limit: int = MAX_SLICE_BYTES) -> bytes:
    assert_not_holdout_v3(path)
    sz = path.stat().st_size
    if sz <= limit:
        return path.read_bytes()
    with path.open("rb") as f:
        f.seek((sz - limit) // 2)
        return f.read(limit)


def _infer_category(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("_zh_", "_ja_", "_ru_", "_ar_", "_el_")):
        return "multilingual_utf8"
    if low.endswith(".html"):
        return "web_html"
    if low.endswith((".css", ".js", ".mjs", ".ts")):
        return "web_css_js_min"
    if low.endswith((".jsonl", ".log")):
        return "logs_jsonl"
    if low.endswith(".json"):
        return "web_json"
    if low.endswith((".csv", ".tsv")):
        return "tables_csv_tsv"
    if low.endswith((".rs", ".py", ".go", ".c", ".h", ".java")):
        return "source_code"
    if low.endswith(".wasm"):
        return "bin_wasm"
    if low.endswith((".pgm", ".ppm", ".bmp")):
        return "raster_raw"
    if low.endswith(".wav"):
        return "audio_pcm"
    if any(k in low for k in ("sensor", "waveform", "telemetry")):
        return "numeric_arrays"
    if low.endswith((".exe", ".macho", "amd64", "arm64")):
        return "bin_exec"
    if low.endswith(".txt"):
        return "prose"
    return "general"


def load_splits() -> tuple[list[tuple[str, str, bytes]], list[tuple[str, str, bytes]]]:
    dev_paths = [
        REPO_ROOT / "target/text.uZhazno8/web/whatwg-html-spec.html",
        REPO_ROOT / "target/text.uZhazno8/web/bootstrap.min.css",
        REPO_ROOT / "target/text.uZhazno8/web/three.module.js",
        REPO_ROOT / "target/text.uZhazno8/web/citm_catalog.json",
        REPO_ROOT / "target/text.uZhazno8/web/twitter.json",
        REPO_ROOT / "target/field-fresh/8518750-water_level.csv",
        REPO_ROOT / "target/more-stations/8443970-predictions.csv",
        REPO_ROOT / "target/nontable/pg1342.txt",
        REPO_ROOT / "target/nontable/tulips.pgm",
        REPO_ROOT / "target/nontable/sqlite3.exe",
        REPO_ROOT / "target/w-inmem/dev-extra/rust_source.rs",
        REPO_ROOT / "target/w-inmem/dev-extra/jsonl_telemetry.jsonl",
        REPO_ROOT / "target/w-inmem/dev-extra/nginx_access.log",
        REPO_ROOT / "target/w-inmem/dev-extra/sensor_f64.bin",
        REPO_ROOT / "target/w-inmem/dev-extra/telemetry_i32.bin",
        REPO_ROOT / "target/w-inmem/dev-extra/harmonic_16b.wav",
        REPO_ROOT / "target/evidence/silesia.raw",
        # Reclassified holdout-v2 multilingual & wasm (DEV half).
        REPO_ROOT / "target/holdout-v2-data/pg25328_zh_three_kingdoms_1.txt",
        REPO_ROOT / "target/holdout-v2-data/pg30774_ru_text_1.txt",
        REPO_ROOT / "target/holdout-v2-data/pg43007_ar_arabic_1.txt",
        REPO_ROOT / "target/holdout-v2-data/pg34013_ja_kokoro.txt",
        REPO_ROOT / "target/holdout-v2-data/loghub_bgl_2k.log",
        REPO_ROOT / "target/holdout-v2-data/harfbuzz_hb.wasm",
    ]
    val_paths = [
        REPO_ROOT / "target/text.uZhazno8/hold/html.html",
        REPO_ROOT / "target/text.uZhazno8/hold/bulma.min.css",
        REPO_ROOT / "target/text.uZhazno8/hold/jquery.min.js",
        REPO_ROOT / "target/text.uZhazno8/hold/vue.global.prod.js",
        REPO_ROOT / "target/text.uZhazno8/hold/countries.json",
        REPO_ROOT / "target/holdout-v1-data/flask_app.py",
        REPO_ROOT / "target/holdout-v1-data/go_http_server.go",
        REPO_ROOT / "target/holdout-v1-data/sqljs.wasm",
        # Reclassified holdout-v2 multilingual & logs (DISJOINT VAL half).
        REPO_ROOT / "target/holdout-v2-data/pg24225_zh_journey_west.txt",
        REPO_ROOT / "target/holdout-v2-data/pg14741_ru_text_2.txt",
        REPO_ROOT / "target/holdout-v2-data/pg1982_ja_rashomon.txt",
        REPO_ROOT / "target/holdout-v2-data/pg39536_el_greek_1.txt",
        REPO_ROOT / "target/holdout-v2-data/loghub_hpc_2k.log",
        REPO_ROOT / "target/holdout-v2-data/loghub_healthapp_2k.log",
        REPO_ROOT / "target/holdout-v2-data/loghub_mac_2k.log",
        REPO_ROOT / "target/holdout-v2-data/mermaid.min.js",
    ]

    dev: list[tuple[str, str, bytes]] = []
    dev_hashes: set[str] = set()
    for p in dev_paths:
        assert_not_holdout_v3(p)
        if not p.exists():
            continue
        buf = _load_slice(p)
        dev_hashes.add(hashlib.sha256(buf).hexdigest())
        dev.append((p.name, _infer_category(p.name), buf))

    val: list[tuple[str, str, bytes]] = []
    for p in val_paths:
        assert_not_holdout_v3(p)
        if not p.exists():
            continue
        buf = _load_slice(p)
        if hashlib.sha256(buf).hexdigest() in dev_hashes:
            continue
        val.append((p.name, _infer_category(p.name), buf))

    return dev, val


# ---------------------------------------------------------------------------
# Real Codec Evaluators (PrismV7 via ctypes + zstd:3 + br:11 refs)
# ---------------------------------------------------------------------------

def eval_prism(
    prism: PrismV7,
    level: int,
    xform: Transform,
    split_items: list[tuple[str, str, bytes]],
) -> dict[str, object]:
    raw_total = comp_total = 0
    enc_s = dec_s = 0.0
    per_cat: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    byte_exact = True

    for _, cat, raw in split_items:
        sha = hashlib.sha256(raw).digest()
        t0 = time.perf_counter()
        transformed = xform.forward(raw)
        packed = prism.compress(transformed, level=level)
        enc_s += time.perf_counter() - t0

        t1 = time.perf_counter()
        unpacked = prism.decompress(packed)
        restored = xform.inverse(unpacked)
        dec_s += time.perf_counter() - t1

        if hashlib.sha256(restored).digest() != sha:
            byte_exact = False
        raw_total += len(raw)
        comp_total += len(packed)
        per_cat[cat][0] += len(raw)
        per_cat[cat][1] += len(packed)

    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss_bytes *= 1024
    return {
        "raw_bytes": raw_total,
        "out_bytes": comp_total,
        "ratio": round(raw_total / max(1, comp_total), 4),
        "enc_mbs": round((raw_total / 1e6) / max(1e-9, enc_s), 2),
        "dec_mbs": round((raw_total / 1e6) / max(1e-9, dec_s), 2),
        "peak_rss_bytes": rss_bytes,
        "byte_exact": byte_exact,
        "by_category": {
            cat: {"raw_bytes": r, "out_bytes": c, "ratio": round(r / max(1, c), 4)}
            for cat, (r, c) in sorted(per_cat.items())
        },
    }


def eval_cli_ref(cmd: list[str], split_items: list[tuple[str, str, bytes]]) -> dict[str, object]:
    raw_total = comp_total = 0
    per_cat: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for _, cat, raw in split_items:
        out = subprocess.run(cmd, input=raw, capture_output=True, check=True).stdout
        raw_total += len(raw)
        comp_total += len(out)
        per_cat[cat][0] += len(raw)
        per_cat[cat][1] += len(out)
    return {
        "raw_bytes": raw_total,
        "out_bytes": comp_total,
        "ratio": round(raw_total / max(1, comp_total), 4),
        "by_category": {
            cat: {"raw_bytes": r, "out_bytes": c, "ratio": round(r / max(1, c), 4)}
            for cat, (r, c) in sorted(per_cat.items())
        },
    }


def classify_overfit(
    name: str,
    dev_m: dict[str, object],
    val_m: dict[str, object],
    base_dev: dict[str, object],
    base_val: dict[str, object],
) -> tuple[str, str]:
    if not dev_m["byte_exact"] or not val_m["byte_exact"]:
        return "rejected_corrupt", "failed byte-exact SHA-256 roundtrip"
    if name == "identity":
        return "kept", "baseline"
    dd_all = 100.0 * (dev_m["out_bytes"] - base_dev["out_bytes"]) / max(1, base_dev["out_bytes"])
    vd_all = 100.0 * (val_m["out_bytes"] - base_val["out_bytes"]) / max(1, base_val["out_bytes"])
    if dd_all < -OVERFIT_DEV_MIN_GAIN_PCT and vd_all > OVERFIT_VAL_MAX_REGRESS_PCT:
        return "rejected_overfit", f"dev {dd_all:+.2f}% but val {vd_all:+.2f}%"
    cat_wins = []
    cat_overfits = []
    for cat, dc in dev_m["by_category"].items():
        if cat not in base_dev["by_category"] or cat not in val_m["by_category"] or cat not in base_val["by_category"]:
            continue
        dd = 100.0 * (dc["out_bytes"] - base_dev["by_category"][cat]["out_bytes"]) / max(1, base_dev["by_category"][cat]["out_bytes"])
        vd = 100.0 * (val_m["by_category"][cat]["out_bytes"] - base_val["by_category"][cat]["out_bytes"]) / max(1, base_val["by_category"][cat]["out_bytes"])
        if dd < -0.5 and vd < -0.2:
            cat_wins.append(f"{cat}: {dd:+.1f}%/{vd:+.1f}%")
        elif dd < -1.0 and vd > 0.5:
            cat_overfits.append(f"{cat}: {dd:+.1f}%/{vd:+.1f}%")
    if cat_overfits and not cat_wins:
        return "rejected_overfit", "category overfit " + "; ".join(cat_overfits)
    if dd_all < 0 and vd_all <= OVERFIT_VAL_MAX_REGRESS_PCT:
        return "kept", f"dev {dd_all:+.2f}%, val {vd_all:+.2f}% (generalizes)"
    if cat_wins:
        return "kept", "specialist: " + "; ".join(cat_wins)
    return "rejected_dominated", f"dev {dd_all:+.2f}%, val {vd_all:+.2f}%"


def pareto_frontier(records: list[dict[str, object]], backend: str) -> list[str]:
    eligible = [r for r in records if r["backend"] == backend and r["status"] == "kept"]
    front: list[str] = []
    for a in eligible:
        da = a["dev"]
        if not any(
            (db := b["dev"])["out_bytes"] <= da["out_bytes"]
            and db["enc_mbs"] >= da["enc_mbs"]
            and db["dec_mbs"] >= da["dec_mbs"]
            and (db["out_bytes"] < da["out_bytes"] or db["enc_mbs"] > da["enc_mbs"] or db["dec_mbs"] > da["dec_mbs"])
            for b in eligible
            if b["name"] != a["name"]
        ):
            front.append(a["name"])
    return front


def category_winners(
    records: list[dict[str, object]],
    backend: str,
    base_dev: dict[str, object],
    base_val: dict[str, object],
) -> dict[str, dict[str, object]]:
    winners: dict[str, dict[str, object]] = {}
    for cat in sorted(set(base_dev["by_category"]) & set(base_val["by_category"])):
        bd = base_dev["by_category"][cat]["out_bytes"]
        bv = base_val["by_category"][cat]["out_bytes"]
        best = None
        best_b = bd
        for rec in records:
            if rec["backend"] != backend or rec["name"] == "identity":
                continue
            if not rec["dev"]["byte_exact"] or not rec["val"]["byte_exact"]:
                continue
            dc = rec["dev"]["by_category"].get(cat)
            vc = rec["val"]["by_category"].get(cat)
            if not dc or not vc:
                continue
            dd = 100.0 * (dc["out_bytes"] - bd) / max(1, bd)
            vd = 100.0 * (vc["out_bytes"] - bv) / max(1, bv)
            if dd < -0.5 and vd < -0.2 and dc["out_bytes"] < best_b:
                best_b = dc["out_bytes"]
                best = {
                    "transform": rec["name"],
                    "dev_delta_pct": round(dd, 2),
                    "val_delta_pct": round(vd, 2),
                    "dev_bytes": dc["out_bytes"],
                    "base_dev_bytes": bd,
                    "val_bytes": vc["out_bytes"],
                    "base_val_bytes": bv,
                }
        if best is not None:
            winners[cat] = best
    return winners


def run_campaign(campaign: str) -> dict[str, object]:
    t0 = time.perf_counter()
    lib_path = REPO_ROOT / "target/w-research/release/libprism_ffi.dylib"
    if not lib_path.exists():
        lib_path = REPO_ROOT / "target/release/libprism_ffi.dylib"
    prism = PrismV7(lib_path)

    dev, val = load_splits()
    print(f"Loaded dev={len(dev)} ({sum(len(b) for _, _, b in dev):,} B), val={len(val)} ({sum(len(b) for _, _, b in val):,} B)")

    print("Measuring real CLI baselines: zstd:3 and br:11")
    z3_dev = eval_cli_ref(["zstd", "-3", "-q", "-c"], dev)
    z3_val = eval_cli_ref(["zstd", "-3", "-q", "-c"], val)
    br11_dev = eval_cli_ref(["brotli", "-q", "11", "-c"], dev)
    br11_val = eval_cli_ref(["brotli", "-q", "11", "-c"], val)
    print(f"  zstd:3 dev={z3_dev['out_bytes']:,} val={z3_val['out_bytes']:,}")
    print(f"  br:11  dev={br11_dev['out_bytes']:,} val={br11_val['out_bytes']:,}")

    records: list[dict[str, object]] = []
    bases: dict[int, tuple[dict[str, object], dict[str, object]]] = {}

    def eval_and_log(level: int, gen: int, pipe: tuple[str, ...]) -> dict[str, object]:
        backend = f"prism_v7_l{level}"
        xf = compose(pipe)
        dm = eval_prism(prism, level, xf, dev)
        vm = eval_prism(prism, level, xf, val)
        if xf.name == "identity":
            bases[level] = (dm, vm)
        bd, bv = bases[level]
        status, reason = classify_overfit(xf.name, dm, vm, bd, bv)
        rec = {
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "campaign": campaign,
            "generation": gen,
            "backend": backend,
            "name": xf.name,
            "pipeline": list(pipe),
            "status": status,
            "reason": reason,
            "dev": dm,
            "val": vm,
        }
        records.append(rec)
        print(
            f"  [G{gen} L{level}] {xf.name:34s} {status:18s} "
            f"dev={dm['out_bytes']:,} ({dm['ratio']:.3f}x) "
            f"val={vm['out_bytes']:,} ({vm['ratio']:.3f}x) "
            f"enc={dm['enc_mbs']:.1f} dec={dm['dec_mbs']:.1f} MB/s"
        )
        return rec

    print("Gen 0: single primitives on REAL Prism v7:auto (L3)")
    gen0_pipes = [(name,) for name in PRIMITIVES]
    g0_recs = [eval_and_log(3, 0, p) for p in gen0_pipes]

    # Evolutionary Gen 1: automatically combine top non-identity exact non-overfitting primitives.
    ranked_g0 = [
        r for r in g0_recs
        if r["name"] != "identity" and r["status"] == "kept"
    ]
    ranked_g0.sort(key=lambda r: r["dev"]["out_bytes"])
    top_names = [r["name"] for r in ranked_g0[:4]]
    # Ensure utf8_cp_id + json_key_hoist + phrase_dict_128 participate if they kept.
    for key in ("utf8_cp_id", "json_key_hoist", "phrase_dict_128", "entropy_split_16k"):
        if key not in top_names and any(r["name"] == key and r["dev"]["byte_exact"] for r in g0_recs):
            top_names.append(key)

    gen1_pipes: list[tuple[str, ...]] = []
    seen = set(gen0_pipes)
    for a in top_names[:5]:
        for b in top_names[:5]:
            if a == b:
                continue
            p = (a, b)
            if p not in seen:
                seen.add(p)
                gen1_pipes.append(p)
    # Limit Gen 1 to 10 sharpest compositions for crisp turnaround.
    gen1_pipes = gen1_pipes[:10]
    print(f"Gen 1: evolutionary compositions ({len(gen1_pipes)}) on REAL Prism v7:auto (L3)")
    g1_recs = [eval_and_log(3, 1, p) for p in gen1_pipes]

    # Gen 2: verify identity + top L3 winners on REAL v7:l8 (L8) and v7:ultra (L9) vs br:11.
    finalists = [("identity",)]
    cand_pool = [r for r in (g0_recs + g1_recs) if r["name"] != "identity" and r["status"] == "kept"]
    cand_pool.sort(key=lambda r: r["dev"]["out_bytes"])
    for r in cand_pool:
        p = tuple(r["pipeline"])
        if p not in finalists:
            finalists.append(p)
        if len(finalists) >= 5:
            break
    if ("utf8_cp_id",) not in finalists:
        finalists.append(("utf8_cp_id",))

    for lvl in (8, 9):
        print(f"Gen 2: finalists on REAL Prism v7 L{lvl}")
        for p in finalists:
            eval_and_log(lvl, 2, p)

    with REGISTRY_PATH.open("a") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": campaign,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "dev_files": len(dev),
        "val_files": len(val),
        "dev_bytes": bases[3][0]["raw_bytes"],
        "val_bytes": bases[3][1]["raw_bytes"],
        "refs": {"zstd3": {"dev": z3_dev, "val": z3_val}, "br11": {"dev": br11_dev, "val": br11_val}},
        "pareto": {
            f"prism_v7_l{lvl}": pareto_frontier(records, f"prism_v7_l{lvl}")
            for lvl in (3, 8, 9)
        },
        "category_winners": {
            f"prism_v7_l{lvl}": category_winners(records, f"prism_v7_l{lvl}", bases[lvl][0], bases[lvl][1])
            for lvl in (3, 8, 9)
        },
        "counts": dict(collections.Counter(r["status"] for r in records)),
        "experiments": records,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    REPORT_MD.write_text(render_md(report))
    return report


def render_md(report: dict[str, object]) -> str:
    z3d, z3v = report["refs"]["zstd3"]["dev"], report["refs"]["zstd3"]["val"]
    brd, brv = report["refs"]["br11"]["dev"], report["refs"]["br11"]["val"]
    lines = [
        "# Prism Research — Phase 8 Round 2 Discovery Report (Real PZS v7)",
        "",
        f"- Generated: `{report['generated_utc']}` (`{report['elapsed_s']:.1f}s`)",
        f"- Split hygiene: DEV `{report['dev_files']}` files (`{report['dev_bytes']:,}` B) | VAL `{report['val_files']}` files (`{report['val_bytes']:,}` B) | **zero `holdout-v3` access**",
        f"- Real refs: `zstd:3` dev `{z3d['out_bytes']:,}` / val `{z3v['out_bytes']:,}` | `br:11` dev `{brd['out_bytes']:,}` / val `{brv['out_bytes']:,}`",
        f"- Status counts: `{report['counts']}`",
        f"- Pareto (`L3`): `{', '.join(report['pareto']['prism_v7_l3'])}`",
        f"- Pareto (`L8`): `{', '.join(report['pareto']['prism_v7_l8'])}`",
        f"- Pareto (`L9`): `{', '.join(report['pareto']['prism_v7_l9'])}`",
        "",
        "## Generalizable Category Winners (Improved BOTH Dev AND Validation on Real PZS v7)",
        "",
    ]
    for backend in ("prism_v7_l3", "prism_v7_l8", "prism_v7_l9"):
        cw = report["category_winners"][backend]
        lines.append(f"### `{backend}`")
        if not cw:
            lines.append("- None exceeded both dev (`<-0.5%`) and val (`<-0.2%`) thresholds beyond built-in PZS v7.")
        else:
            lines.append("| Category | Transform | Dev Δ | Val Δ | Dev `new / base` B | Val `new / base` B |")
            lines.append("|---|---|---:|---:|---:|---:|")
            for cat, w in sorted(cw.items()):
                lines.append(
                    f"| `{cat}` | `{w['transform']}` | {w['dev_delta_pct']:+.2f}% | {w['val_delta_pct']:+.2f}% | "
                    f"{w['dev_bytes']:,} / {w['base_dev_bytes']:,} | {w['val_bytes']:,} / {w['base_val_bytes']:,} |"
                )
        lines.append("")
    lines.extend([
        "## All Experiments",
        "",
        "| Gen | Backend | Transform | Status | Dev B | Val B | Enc/Dec MB/s | Reason |",
        "|---:|---|---|---|---:|---:|---:|---|",
    ])
    for r in report["experiments"]:
        lines.append(
            f"| G{r['generation']} | `{r['backend']}` | `{r['name']}` | `{r['status']}` | "
            f"{r['dev']['out_bytes']:,} | {r['val']['out_bytes']:,} | "
            f"{r['dev']['enc_mbs']:.1f}/{r['dev']['dec_mbs']:.1f} | {r['reason']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    campaign = sys.argv[1] if len(sys.argv) > 1 else "phase8_r2_real_v7"
    report = run_campaign(campaign)
    print(f"Done in {report['elapsed_s']:.1f}s -> {REGISTRY_PATH}, {REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
