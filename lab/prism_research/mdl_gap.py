#!/usr/bin/env python3
"""First-principles MDL and information-theoretic gap analyzer for Prism Phase 8.

Reads committed Phase 7 benchmark CSVs (dev suites + reclassified holdout-v2)
and computes byte-level Order-0/1/2/3 conditional entropy, held-out cross-entropy
(50/50 interleaved block split), UTF-8 codepoint-plane entropy, periodic stride
plane/delta entropy, and self-contained phrase-grammar MDL savings estimates.

Strictly refuses to access holdout-v3. Stdlib only.
"""

from __future__ import annotations

import collections
import csv
import json
import math
import pathlib
import re
import statistics
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EVIDENCE_DIR = REPO_ROOT / "lab" / "realworld" / "v7_bench" / "evidence" / "phase7"
OUT_JSON = pathlib.Path(__file__).resolve().parent / "mdl_report.json"
OUT_MD = pathlib.Path(__file__).resolve().parent / "mdl_report.md"

FOCUS_CATEGORIES = [
    "web_html",
    "web_css_js_min",
    "web_json",
    "logs_jsonl",
    "source_code",
    "multilingual_utf8",
    "bin_wasm",
    "tables_csv_tsv",
]

STRIDES = (2, 3, 4, 8, 16, 32, 64)
MAX_SAMPLE_BYTES = 262_144
WINDOW_SIZE = 65_536
SPLIT_BLOCK = 4_096

# Generic recurring token patterns (no corpus/filename hints).
PHRASE_RE = re.compile(
    rb'[<"][A-Za-z0-9_./:-]{3,24}[>"= :]|[A-Za-z_][A-Za-z0-9_$-]{3,23}|\x00{4,16}'
)


def assert_not_holdout_v3(path: pathlib.Path) -> None:
    if "holdout-v3" in str(path) or "holdout_v3" in str(path):
        raise ValueError(f"Refusing to access sealed holdout-v3 path: {path}")


def build_file_index() -> dict[str, pathlib.Path]:
    dirs = [
        REPO_ROOT / "target" / "field-fresh",
        REPO_ROOT / "target" / "more-stations",
        REPO_ROOT / "target" / "nontable",
        REPO_ROOT / "target" / "text.uZhazno8" / "web",
        REPO_ROOT / "target" / "text.uZhazno8" / "hold",
        REPO_ROOT / "target" / "w-inmem" / "dev-extra",
        REPO_ROOT / "target" / "holdout-v2-data",
    ]
    index: dict[str, pathlib.Path] = {}
    for d in dirs:
        assert_not_holdout_v3(d)
        if not d.exists():
            continue
        for p in d.iterdir():
            if p.is_file() and p.name != "manifest.tsv":
                index.setdefault(p.name, p)
    silesia = REPO_ROOT / "target" / "evidence" / "silesia.raw"
    if silesia.exists():
        index["silesia.raw"] = silesia
    return index


def load_phase7_rows() -> list[dict[str, Any]]:
    """Merge fast and ultra rows keyed by (suite, file)."""
    sources: list[tuple[str, str, pathlib.Path]] = [
        ("dev", "tables_ctrl", EVIDENCE_DIR / "fast_tables_ctrl.csv"),
        ("dev", "tables_ctrl", EVIDENCE_DIR / "ultra_tables_ctrl.csv"),
        ("dev", "tables_prod", EVIDENCE_DIR / "fast_tables_prod.csv"),
        ("dev", "tables_prod", EVIDENCE_DIR / "ultra_tables_prod.csv"),
        ("dev", "nontable", EVIDENCE_DIR / "fast_nontable.csv"),
        ("dev", "nontable", EVIDENCE_DIR / "ultra_nontable.csv"),
        ("dev", "web_dev", EVIDENCE_DIR / "fast_web_dev.csv"),
        ("dev", "web_dev", EVIDENCE_DIR / "ultra_web_dev.csv"),
        ("val", "web_hold", EVIDENCE_DIR / "fast_web_hold.csv"),
        ("val", "web_hold", EVIDENCE_DIR / "ultra_web_hold.csv"),
        ("dev", "dev_extra", EVIDENCE_DIR / "fast_dev_extra.csv"),
        ("dev", "dev_extra", EVIDENCE_DIR / "ultra_dev_extra.csv"),
        ("dev", "silesia", EVIDENCE_DIR / "fast_silesia.csv"),
        ("hv2_reclass", "holdout_v2", EVIDENCE_DIR / "holdout_v2" / "fast_holdout_v2.csv"),
        ("hv2_reclass", "holdout_v2", EVIDENCE_DIR / "holdout_v2" / "ultra_holdout_v2.csv"),
    ]
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for split, suite, csv_path in sources:
        assert_not_holdout_v3(csv_path)
        if not csv_path.exists():
            continue
        with csv_path.open("r", newline="") as f:
            for row in csv.DictReader(f):
                key = (suite, row["file"])
                entry = merged.setdefault(
                    key,
                    {
                        "split": split,
                        "suite": suite,
                        "file": row["file"],
                        "category": normalize_category(suite, row["file"], row["category"]),
                        "raw_bytes": int(row["raw_bytes"]),
                        "codecs": {},
                    },
                )
                entry["codecs"][row["codec"]] = {
                    "out_bytes": int(row["out_bytes"]),
                    "enc_mbs": float(row["enc_mbs"]),
                    "dec_mbs": float(row["dec_mbs"]),
                    "roundtrip_ok": row["roundtrip_ok"].lower() == "true",
                }
    return list(merged.values())


def normalize_category(suite: str, filename: str, raw_cat: str) -> str:
    if suite in ("tables_ctrl", "tables_prod"):
        return "tables_csv_tsv"
    if suite in ("web_dev", "web_hold"):
        if filename.endswith(".html"):
            return "web_html"
        if filename.endswith(".json"):
            return "web_json"
        if filename.endswith((".css", ".js")):
            return "web_css_js_min"
    if raw_cat == "jsonl":
        return "logs_jsonl"
    if raw_cat == "logs":
        return "logs_jsonl"
    return raw_cat


def read_stratified_windows(path: pathlib.Path) -> tuple[list[bytes], bool]:
    assert_not_holdout_v3(path)
    size = path.stat().st_size
    if size <= MAX_SAMPLE_BYTES:
        return [path.read_bytes()], False
    n_win = MAX_SAMPLE_BYTES // WINDOW_SIZE
    windows: list[bytes] = []
    with path.open("rb") as f:
        for i in range(n_win):
            off = (i * (size - WINDOW_SIZE)) // max(1, n_win - 1)
            f.seek(off)
            windows.append(f.read(WINDOW_SIZE))
    return windows, True


def shannon_bpb(counts: collections.Counter[Any] | list[int], total: int) -> float:
    if total <= 0:
        return 0.0
    inv = 1.0 / total
    log_total = math.log2(total)
    s = 0.0
    values = counts.values() if isinstance(counts, dict) else counts
    for c in values:
        if c:
            s += c * (log_total - math.log2(c))
    return s * inv


def conditional_entropy_bpb(pair_counts: collections.Counter[Any], total: int) -> tuple[float, int]:
    """Compute H(X | C) from Counter of (ctx, sym) tuples, plus context cardinality."""
    if total <= 0:
        return 0.0, 0
    ctx_totals: collections.Counter[Any] = collections.Counter()
    for (ctx, _), c in pair_counts.items():
        ctx_totals[ctx] += c
    # H(X|C) = H(C, X) - H(C)
    h_joint = shannon_bpb(pair_counts, total)
    h_ctx = shannon_bpb(ctx_totals, total)
    return max(0.0, h_joint - h_ctx), len(ctx_totals)


def compute_order_metrics(windows: list[bytes]) -> dict[str, Any]:
    """Empirical H0..H3 plus 50/50 interleaved-block smoothed cross-entropy O1..O3."""
    o0 = [0] * 256
    o1: collections.Counter[tuple[int, int]] = collections.Counter()
    o2: collections.Counter[tuple[int, int]] = collections.Counter()
    o3: collections.Counter[tuple[int, int]] = collections.Counter()

    # Interleaved even/odd 4 KiB splits for honest held-out cross-entropy (anti-bias for O2/O3).
    tr_o0 = [0] * 256
    tr_o1_sym: dict[int, collections.Counter[int]] = {}
    tr_o1_tot = [0] * 256
    tr_o2_sym: dict[int, collections.Counter[int]] = {}
    tr_o2_tot: collections.Counter[int] = collections.Counter()
    tr_o3_sym: dict[int, collections.Counter[int]] = {}
    tr_o3_tot: collections.Counter[int] = collections.Counter()
    ev_chunks: list[bytes] = []

    total = 0
    n1 = n2 = n3 = 0
    for win in windows:
        lw = len(win)
        total += lw
        for b in win:
            o0[b] += 1
        if lw >= 2:
            o1.update(zip(win, win[1:]))
            n1 += lw - 1
        if lw >= 3:
            c2 = (a << 8 | b for a, b in zip(win, win[1:]))
            o2.update(zip(c2, win[2:]))
            n2 += lw - 2
        if lw >= 4:
            c3 = (a << 16 | b << 8 | c for a, b, c in zip(win, win[1:], win[2:]))
            o3.update(zip(c3, win[3:]))
            n3 += lw - 3

        for bi in range(0, lw, SPLIT_BLOCK):
            chunk = win[bi : bi + SPLIT_BLOCK]
            if (bi // SPLIT_BLOCK) % 2 == 0:
                for b in chunk:
                    tr_o0[b] += 1
                lc = len(chunk)
                for i in range(1, lc):
                    b0, b1 = chunk[i - 1], chunk[i]
                    d1 = tr_o1_sym.get(b0)
                    if d1 is None:
                        d1 = collections.Counter()
                        tr_o1_sym[b0] = d1
                    d1[b1] += 1
                    tr_o1_tot[b0] += 1
                    if i >= 2:
                        k2 = (chunk[i - 2] << 8) | b0
                        d2 = tr_o2_sym.get(k2)
                        if d2 is None:
                            d2 = collections.Counter()
                            tr_o2_sym[k2] = d2
                        d2[b1] += 1
                        tr_o2_tot[k2] += 1
                    if i >= 3:
                        k3 = (chunk[i - 3] << 16) | (chunk[i - 2] << 8) | b0
                        d3 = tr_o3_sym.get(k3)
                        if d3 is None:
                            d3 = collections.Counter()
                            tr_o3_sym[k3] = d3
                        d3[b1] += 1
                        tr_o3_tot[k3] += 1
            else:
                ev_chunks.append(chunk)

    h0 = shannon_bpb(o0, total)
    h1, ctx1 = conditional_entropy_bpb(o1, n1)
    h2, ctx2 = conditional_entropy_bpb(o2, n2)
    h3, ctx3 = conditional_entropy_bpb(o3, n3)

    # Hierarchical interpolated backoff cross-entropy on held-out odd blocks.
    tr_total = sum(tr_o0)
    p0 = [(c + 0.5) / (tr_total + 128.0) for c in tr_o0] if tr_total else [1.0 / 256.0] * 256
    sum_ce0 = sum_ce1 = sum_ce2 = sum_ce3 = 0.0
    ev_n = 0
    log2 = math.log2
    for chunk in ev_chunks:
        lc = len(chunk)
        for i in range(3, lc):
            sym = chunk[i]
            pr0 = p0[sym]
            b0 = chunk[i - 1]
            t1 = tr_o1_tot[b0]
            if t1:
                c1 = tr_o1_sym[b0].get(sym, 0)
                pr1 = (c1 + 0.5 * pr0) / (t1 + 0.5)
            else:
                pr1 = pr0
            k2 = (chunk[i - 2] << 8) | b0
            t2 = tr_o2_tot.get(k2, 0)
            if t2:
                c2 = tr_o2_sym[k2].get(sym, 0)
                pr2 = (c2 + 0.8 * pr1) / (t2 + 0.8)
            else:
                pr2 = pr1
            k3 = (chunk[i - 3] << 16) | k2
            t3 = tr_o3_tot.get(k3, 0)
            if t3:
                c3 = tr_o3_sym[k3].get(sym, 0)
                pr3 = (c3 + 1.0 * pr2) / (t3 + 1.0)
            else:
                pr3 = pr2
            sum_ce0 -= log2(pr0)
            sum_ce1 -= log2(pr1)
            sum_ce2 -= log2(pr2)
            sum_ce3 -= log2(pr3)
            ev_n += 1

    inv_ev = (1.0 / ev_n) if ev_n else 0.0
    return {
        "analyzed_bytes": total,
        "h0_bpb": round(h0, 4),
        "h1_bpb": round(h1, 4),
        "h2_bpb": round(h2, 4),
        "h3_bpb": round(h3, 4),
        "o1_contexts": ctx1,
        "o2_contexts": ctx2,
        "o3_contexts": ctx3,
        "mdl_o0_bpb": round(sum_ce0 * inv_ev, 4),
        "mdl_o1_bpb": round(sum_ce1 * inv_ev, 4),
        "mdl_o2_bpb": round(sum_ce2 * inv_ev, 4),
        "mdl_o3_bpb": round(sum_ce3 * inv_ev, 4),
        "gain_o1_to_o2_bpb": round((sum_ce1 - sum_ce2) * inv_ev, 4),
        "gain_o2_to_o3_bpb": round((sum_ce2 - sum_ce3) * inv_ev, 4),
        "raw_non_ascii_pct": round(100.0 * sum(o0[128:]) / max(1, total), 2),
        "raw_o0_counts": o0,
    }


def compute_utf8_metrics(windows: list[bytes], raw_h0: float, raw_h1: float) -> dict[str, Any]:
    """Compare raw byte H0/H1 against lossless UTF-8 codepoint-plane H0/H1."""
    total_bytes = sum(len(w) for w in windows)
    non_ascii = sum(sum(1 for b in w if b >= 0x80) for w in windows)
    if total_bytes == 0 or non_ascii * 100 < total_bytes:
        return {"applicable": False, "non_ascii_pct": round(100.0 * non_ascii / max(1, total_bytes), 2)}

    # Lossless plane decomposition:
    # - class_plane: 0=invalid raw byte, 1=ASCII, 2=2B, 3=3B, 4=4B
    # - payload planes: lead/p1/p2/p3 bytes for each codepoint (invalid byte goes into raw_esc plane)
    class_plane = bytearray()
    p_ascii = bytearray()
    p_2l, p_2c = bytearray(), bytearray()
    p_3l, p_3c1, p_3c2 = bytearray(), bytearray(), bytearray()
    p_4l, p_4c1, p_4c2, p_4c3 = bytearray(), bytearray(), bytearray(), bytearray()
    p_inv = bytearray()
    cps: list[int] = []
    invalid_bytes = 0
    scripts = {"ascii": 0, "latin_ext": 0, "cyrillic": 0, "arabic_hebrew": 0, "cjk_hangul_kana": 0, "other_mb": 0}

    for w in windows:
        i = 0
        lw = len(w)
        while i < lw:
            b = w[i]
            if b < 0x80:
                class_plane.append(1)
                p_ascii.append(b)
                cps.append(b)
                scripts["ascii"] += 1
                i += 1
            elif 0xC2 <= b <= 0xDF and i + 1 < lw and 0x80 <= w[i + 1] <= 0xBF:
                b1 = w[i + 1]
                cp = ((b & 0x1F) << 6) | (b1 & 0x3F)
                class_plane.append(2)
                p_2l.append(b)
                p_2c.append(b1)
                cps.append(cp)
                if cp <= 0x024F:
                    scripts["latin_ext"] += 1
                elif 0x0400 <= cp <= 0x04FF:
                    scripts["cyrillic"] += 1
                elif 0x0590 <= cp <= 0x06FF:
                    scripts["arabic_hebrew"] += 1
                else:
                    scripts["other_mb"] += 1
                i += 2
            elif (
                0xE0 <= b <= 0xEF
                and i + 2 < lw
                and 0x80 <= w[i + 1] <= 0xBF
                and 0x80 <= w[i + 2] <= 0xBF
            ):
                b1, b2 = w[i + 1], w[i + 2]
                cp = ((b & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
                if cp < 0x0800 or 0xD800 <= cp <= 0xDFFF:
                    class_plane.append(0)
                    p_inv.append(b)
                    invalid_bytes += 1
                    i += 1
                    continue
                class_plane.append(3)
                p_3l.append(b)
                p_3c1.append(b1)
                p_3c2.append(b2)
                cps.append(cp)
                if 0x3000 <= cp <= 0x9FFF or 0xAC00 <= cp <= 0xD7AF or 0xF900 <= cp <= 0xFAFF:
                    scripts["cjk_hangul_kana"] += 1
                else:
                    scripts["other_mb"] += 1
                i += 3
            elif (
                0xF0 <= b <= 0xF4
                and i + 3 < lw
                and 0x80 <= w[i + 1] <= 0xBF
                and 0x80 <= w[i + 2] <= 0xBF
                and 0x80 <= w[i + 3] <= 0xBF
            ):
                b1, b2, b3 = w[i + 1], w[i + 2], w[i + 3]
                cp = ((b & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F)
                if cp < 0x10000 or cp > 0x10FFFF:
                    class_plane.append(0)
                    p_inv.append(b)
                    invalid_bytes += 1
                    i += 1
                    continue
                class_plane.append(4)
                p_4l.append(b)
                p_4c1.append(b1)
                p_4c2.append(b2)
                p_4c3.append(b3)
                cps.append(cp)
                scripts["other_mb"] += 1
                i += 4
            else:
                class_plane.append(0)
                p_inv.append(b)
                invalid_bytes += 1
                i += 1

    def plane_bits(buf: bytearray) -> tuple[float, float]:
        n = len(buf)
        if n == 0:
            return 0.0, 0.0
        h0 = shannon_bpb(collections.Counter(buf), n)
        if n >= 2:
            h1, _ = conditional_entropy_bpb(collections.Counter(zip(buf, buf[1:])), n - 1)
        else:
            h1 = h0
        return h0 * n, h1 * n

    planes = [class_plane, p_ascii, p_2l, p_2c, p_3l, p_3c1, p_3c2, p_4l, p_4c1, p_4c2, p_4c3, p_inv]
    bits_o0 = bits_o1 = 0.0
    for pl in planes:
        b0, b1 = plane_bits(pl)
        bits_o0 += b0
        bits_o1 += b1

    # Also measure raw codepoint O0/O1 entropy (upper bound if decoder knows alphabet of ~unique CPs).
    cp_o0_bpb = cp_o1_bpb = None
    cp_unique = 0
    if cps:
        cp_counts = collections.Counter(cps)
        cp_unique = len(cp_counts)
        cp_o0_bits = shannon_bpb(cp_counts, len(cps)) * len(cps)
        # Charge compact 2-byte-per-unique-codepoint table overhead for MDL honesty.
        cp_table_bits = cp_unique * 16.0
        cp_o0_bpb = (cp_o0_bits + cp_table_bits) / total_bytes
        if len(cps) >= 2:
            h1_cp, _ = conditional_entropy_bpb(collections.Counter(zip(cps, cps[1:])), len(cps) - 1)
            cp_o1_bpb = (h1_cp * len(cps) + cp_table_bits) / total_bytes

    plane_o0_bpb = bits_o0 / total_bytes
    plane_o1_bpb = bits_o1 / total_bytes
    tot_cp = max(1, len(cps))
    return {
        "applicable": True,
        "non_ascii_pct": round(100.0 * non_ascii / total_bytes, 2),
        "invalid_utf8_pct": round(100.0 * invalid_bytes / total_bytes, 3),
        "multibyte_cp_pct": round(100.0 * (tot_cp - scripts["ascii"]) / tot_cp, 2),
        "unique_codepoints": cp_unique,
        "plane_o0_bpb": round(plane_o0_bpb, 4),
        "plane_o1_bpb": round(plane_o1_bpb, 4),
        "plane_o0_gain_bpb": round(raw_h0 - plane_o0_bpb, 4),
        "plane_o1_gain_bpb": round(raw_h1 - plane_o1_bpb, 4),
        "cp_o0_mdl_bpb": round(cp_o0_bpb, 4) if cp_o0_bpb is not None else None,
        "cp_o1_mdl_bpb": round(cp_o1_bpb, 4) if cp_o1_bpb is not None else None,
        "scripts_pct": {k: round(100.0 * v / tot_cp, 1) for k, v in scripts.items() if v > 0},
    }


def compute_stride_metrics(windows: list[bytes], raw_h0: float) -> dict[str, Any]:
    total = sum(len(w) for w in windows)
    best_plane = (1, raw_h0)
    best_delta = (1, raw_h0)
    plane_table: dict[str, float] = {}
    delta_table: dict[str, float] = {}

    for s in STRIDES:
        # Lane-separated O0 entropy: sum_r H0(lane r) * len(lane r) / N.
        plane_bits = 0.0
        for r in range(s):
            counts = [0] * 256
            cnt = 0
            for w in windows:
                sl = w[r::s]
                cnt += len(sl)
                for b in sl:
                    counts[b] += 1
            plane_bits += shannon_bpb(counts, cnt) * cnt
        pb = plane_bits / max(1, total)
        plane_table[str(s)] = round(pb, 4)
        if pb < best_plane[1]:
            best_plane = (s, pb)

        # Delta-by-stride O0 entropy: (b[i] - b[i-s]) & 0xFF.
        dcounts = [0] * 256
        dcnt = 0
        for w in windows:
            if len(w) <= s:
                continue
            for a, b in zip(w[s:], w):
                dcounts[(a - b) & 0xFF] += 1
            dcnt += len(w) - s
        db = shannon_bpb(dcounts, dcnt) if dcnt else raw_h0
        delta_table[str(s)] = round(db, 4)
        if db < best_delta[1]:
            best_delta = (s, db)

    return {
        "best_plane_stride": best_plane[0],
        "best_plane_bpb": round(best_plane[1], 4),
        "best_plane_gain_bpb": round(raw_h0 - best_plane[1], 4),
        "best_delta_stride": best_delta[0],
        "best_delta_bpb": round(best_delta[1], 4),
        "best_delta_gain_bpb": round(raw_h0 - best_delta[1], 4),
        "plane_bpb_by_stride": plane_table,
        "delta_bpb_by_stride": delta_table,
    }


def compute_phrase_mdl(windows: list[bytes]) -> dict[str, Any]:
    """Estimate self-contained phrase-grammar savings charging full dict + 2-byte codes."""
    total = sum(len(w) for w in windows)
    tok_counts: collections.Counter[bytes] = collections.Counter()
    for w in windows:
        tok_counts.update(PHRASE_RE.findall(w))

    # Charge 2 bytes per replacement code + (len + 2) dictionary entry cost (self-contained!).
    profitable: list[tuple[int, bytes, int]] = []
    for tok, c in tok_counts.items():
        if c < 3 or len(tok) < 4:
            continue
        # Net saving with 1.5 B average entropy-coded phrase token (conservative vs 1.0 B slot).
        saving = int(c * (len(tok) - 2.0) - (len(tok) + 2))
        if saving > 0:
            profitable.append((saving, tok, c))
    profitable.sort(reverse=True)
    top = profitable[:2048]
    saved_bytes = sum(s for s, _, _ in top)
    dict_bytes = sum(len(t) + 2 for _, t, _ in top)
    total_hits = sum(c for _, _, c in top)
    avg_len = (sum(len(t) * c for _, t, c in top) / total_hits) if total_hits else 0.0

    # Also measure fixed 4-byte sliding n-gram redundancy for binary/WASM/table data.
    ng4: collections.Counter[bytes] = collections.Counter()
    for w in windows:
        for i in range(0, len(w) - 3, 2):
            ng4[w[i : i + 4]] += 1
    ng4_top = [(c, g) for g, c in ng4.most_common(512) if c >= 6]
    ng4_saved = sum(c * 2 - 6 for c, _ in ng4_top if c * 2 - 6 > 0)

    return {
        "profitable_phrases": len(top),
        "phrase_dict_bytes": dict_bytes,
        "phrase_net_saved_bytes": saved_bytes,
        "phrase_net_saved_pct": round(100.0 * saved_bytes / max(1, total), 2),
        "phrase_avg_token_len": round(avg_len, 2),
        "phrase_decode_expansion_x": round(avg_len / 2.0, 2) if avg_len else 1.0,
        "ngram4_net_saved_pct": round(100.0 * ng4_saved / max(1, total), 2),
    }


def compute_gaps(row: dict[str, Any]) -> dict[str, Any]:
    raw = row["raw_bytes"]
    c = row["codecs"]

    def gap(lhs: str, rhs: str) -> dict[str, Any] | None:
        if lhs not in c or rhs not in c:
            return None
        lb, rb = c[lhs]["out_bytes"], c[rhs]["out_bytes"]
        delta = lb - rb
        return {
            "lhs_bytes": lb,
            "rhs_bytes": rb,
            "delta_bytes": delta,
            "delta_pct": round(100.0 * delta / max(1, rb), 2),
            "delta_bpb": round(8.0 * delta / max(1, raw), 4),
            "lhs_bpb": round(8.0 * lb / max(1, raw), 4),
            "rhs_bpb": round(8.0 * rb / max(1, raw), 4),
            "lhs_enc_mbs": c[lhs]["enc_mbs"],
            "rhs_enc_mbs": c[rhs]["enc_mbs"],
            "lhs_dec_mbs": c[lhs]["dec_mbs"],
            "rhs_dec_mbs": c[rhs]["dec_mbs"],
        }

    return {
        "ultra_vs_br11": gap("v7:ultra", "br:11"),
        "l8_vs_br11": gap("v7:l8", "br:11"),
        "ultra_vs_zstd22": gap("v7:ultra", "zstd:22"),
        "auto_vs_zstd3": gap("v7:auto", "zstd:3"),
    }


def summarize_category(cat: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    def agg_gap(name: str) -> dict[str, Any] | None:
        vals = [it for it in items if it["gaps"].get(name) is not None]
        if not vals:
            return None
        raw_sum = sum(it["raw_bytes"] for it in vals)
        lhs_sum = sum(it["gaps"][name]["lhs_bytes"] for it in vals)
        rhs_sum = sum(it["gaps"][name]["rhs_bytes"] for it in vals)
        delta = lhs_sum - rhs_sum
        return {
            "n": len(vals),
            "raw_bytes": raw_sum,
            "lhs_bytes": lhs_sum,
            "rhs_bytes": rhs_sum,
            "delta_bytes": delta,
            "delta_pct": round(100.0 * delta / max(1, rhs_sum), 2),
            "delta_bpb": round(8.0 * delta / max(1, raw_sum), 4),
            "lhs_bpb": round(8.0 * lhs_sum / max(1, raw_sum), 4),
            "rhs_bpb": round(8.0 * rhs_sum / max(1, raw_sum), 4),
            "lhs_wins": sum(1 for it in vals if it["gaps"][name]["delta_bytes"] < 0),
        }

    def med(fn: Any) -> float | None:
        xs = [fn(it) for it in items]
        xs = [x for x in xs if x is not None]
        return round(statistics.median(xs), 4) if xs else None

    return {
        "category": cat,
        "files_analyzed": len(items),
        "raw_bytes": sum(it["raw_bytes"] for it in items),
        "gaps": {
            k: agg_gap(k)
            for k in ("ultra_vs_br11", "l8_vs_br11", "ultra_vs_zstd22", "auto_vs_zstd3")
        },
        "med_h0_bpb": med(lambda x: x["orders"]["h0_bpb"]),
        "med_h1_bpb": med(lambda x: x["orders"]["h1_bpb"]),
        "med_h2_bpb": med(lambda x: x["orders"]["h2_bpb"]),
        "med_h3_bpb": med(lambda x: x["orders"]["h3_bpb"]),
        "med_mdl_o1_bpb": med(lambda x: x["orders"]["mdl_o1_bpb"]),
        "med_mdl_o2_bpb": med(lambda x: x["orders"]["mdl_o2_bpb"]),
        "med_mdl_o3_bpb": med(lambda x: x["orders"]["mdl_o3_bpb"]),
        "med_gain_o1_to_o2_bpb": med(lambda x: x["orders"]["gain_o1_to_o2_bpb"]),
        "med_gain_o2_to_o3_bpb": med(lambda x: x["orders"]["gain_o2_to_o3_bpb"]),
        "med_utf8_plane_o1_gain_bpb": med(
            lambda x: x["utf8"]["plane_o1_gain_bpb"] if x["utf8"]["applicable"] else None
        ),
        "med_utf8_plane_o0_gain_bpb": med(
            lambda x: x["utf8"]["plane_o0_gain_bpb"] if x["utf8"]["applicable"] else None
        ),
        "med_stride_plane_gain_bpb": med(lambda x: x["stride"]["best_plane_gain_bpb"]),
        "med_stride_delta_gain_bpb": med(lambda x: x["stride"]["best_delta_gain_bpb"]),
        "top_plane_strides": collections.Counter(
            it["stride"]["best_plane_stride"] for it in items
        ).most_common(3),
        "med_phrase_net_saved_pct": med(lambda x: x["phrase"]["phrase_net_saved_pct"]),
        "med_phrase_avg_len": med(lambda x: x["phrase"]["phrase_avg_token_len"]),
        "med_ngram4_saved_pct": med(lambda x: x["phrase"]["ngram4_net_saved_pct"]),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Phase 8 First-Principles MDL & Information-Theoretic Gap Report",
        "",
        f"- Generated: `{report['generated_utc']}` in `{report['elapsed_s']:.1f}s`",
        f"- Sources: Phase 7 committed CSVs (`dev` suites + reclassified `holdout-v2` failure categories; **zero `holdout-v3` access**)",
        f"- Files analyzed: `{report['total_files_analyzed']}` (`<= {MAX_SAMPLE_BYTES // 1024} KiB` exact, larger stratified `4 x {WINDOW_SIZE // 1024} KiB`)",
        "- Cross-entropy `mdl_o1/o2/o3` uses a 50/50 interleaved 4 KiB block split with hierarchical Dirichlet backoff so finite-sample bias does not fabricate Order-3 gains.",
        "",
        "## Category Summary — Residual Gaps vs `br:11`, `zstd:3`, `zstd:22`",
        "",
        "| Category | n | `v7:ultra` vs `br:11` | `v7:l8` vs `br:11` | `v7:auto` vs `zstd:3` | `mdl_o1→o2→o3` bpb | UTF-8 plane Δ bpb | Best Stride Δ bpb | Phrase MDL % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordered = FOCUS_CATEGORIES + sorted(
        c for c in report["categories"] if c not in FOCUS_CATEGORIES
    )
    for cat in ordered:
        s = report["categories"].get(cat)
        if not s:
            continue

        def fmt_gap(g: dict[str, Any] | None) -> str:
            if not g:
                return "—"
            return f"{g['delta_pct']:+.2f}% ({g['delta_bpb']:+.3f} bpb, {g['lhs_wins']}/{g['n']})"

        u8 = f"{s['med_utf8_plane_o1_gain_bpb']:+.3f}" if s["med_utf8_plane_o1_gain_bpb"] is not None else "—"
        st = f"{s['med_stride_plane_gain_bpb']:+.3f} (s={s['top_plane_strides'][0][0]})"
        lines.append(
            f"| `{cat}` | {s['files_analyzed']} | {fmt_gap(s['gaps']['ultra_vs_br11'])} | "
            f"{fmt_gap(s['gaps']['l8_vs_br11'])} | {fmt_gap(s['gaps']['auto_vs_zstd3'])} | "
            f"`{s['med_mdl_o1_bpb']:.2f}→{s['med_mdl_o2_bpb']:.2f}→{s['med_mdl_o3_bpb']:.2f}` | "
            f"{u8} | {st} | {s['med_phrase_net_saved_pct']:.1f}% (len {s['med_phrase_avg_len']:.1f}) |"
        )

    lines.extend([
        "",
        "## Actionable Signals by Team",
        "",
        "### Focus Failure Categories (Per-File Worst `v7:ultra` vs `br:11` Gaps)",
        "",
        "| File | Category | Split | Raw B | `v7:ultra` - `br:11` | `mdl_o1→o2→o3` | `o2→o3` gain | UTF-8 O1 gain | Stride plane gain | Phrase MDL % |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    worst = [
        it
        for it in report["files"]
        if it["category"] in FOCUS_CATEGORIES and it["gaps"].get("ultra_vs_br11")
    ]
    worst.sort(key=lambda x: x["gaps"]["ultra_vs_br11"]["delta_bytes"], reverse=True)
    for it in worst[:25]:
        g = it["gaps"]["ultra_vs_br11"]
        o = it["orders"]
        u8 = f"{it['utf8']['plane_o1_gain_bpb']:+.3f}" if it["utf8"]["applicable"] else "—"
        st = f"{it['stride']['best_plane_gain_bpb']:+.3f} (s={it['stride']['best_plane_stride']})"
        lines.append(
            f"| `{it['file']}` | `{it['category']}` | `{it['split']}` | {it['raw_bytes']:,} | "
            f"{g['delta_bytes']:+,} B ({g['delta_pct']:+.1f}%, {g['delta_bpb']:+.3f} bpb) | "
            f"`{o['mdl_o1_bpb']:.2f}→{o['mdl_o2_bpb']:.2f}→{o['mdl_o3_bpb']:.2f}` | "
            f"{o['gain_o2_to_o3_bpb']:+.3f} | {u8} | {st} | {it['phrase']['phrase_net_saved_pct']:.1f}% |"
        )

    lines.extend([
        "",
        "## Methodology Limits",
        "",
        "- `mdl_o1/o2/o3` measures stationary fixed-order backoff cross-entropy inside 4 KiB interleaved blocks; it captures local Markov predictability, NOT long-range LZ/grammar matches.",
        "- `phrase_net_saved_pct` charges `2 B` per emitted token + `len + 2 B` per dictionary entry, without downstream entropy-coder synergy (BWT/rANS compression of phrase tokens typically amplifies gains further).",
        "- `holdout-v2` rows are formally reclassified as dev-retrospective; future unseen validation must use sealed `holdout-v3`.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    t0 = time.perf_counter()
    file_index = build_file_index()
    rows = load_phase7_rows()

    results: list[dict[str, Any]] = []
    skipped_missing = 0
    for row in rows:
        path = file_index.get(row["file"])
        if path is None:
            skipped_missing += 1
            continue
        # Analyze all focus categories + all dev/val suites + sampled hv2 contrasts (skip huge >300 MB incompressible duplicates? still fast with 256 KiB windows!).
        windows, sampled = read_stratified_windows(path)
        orders = compute_order_metrics(windows)
        raw_h0 = orders.pop("raw_o0_counts")
        del raw_h0
        utf8 = compute_utf8_metrics(windows, orders["h0_bpb"], orders["h1_bpb"])
        stride = compute_stride_metrics(windows, orders["h0_bpb"])
        phrase = compute_phrase_mdl(windows)
        gaps = compute_gaps(row)
        results.append({
            "split": row["split"],
            "suite": row["suite"],
            "file": row["file"],
            "category": row["category"],
            "raw_bytes": row["raw_bytes"],
            "sampled": sampled,
            "orders": orders,
            "utf8": utf8,
            "stride": stride,
            "phrase": phrase,
            "gaps": gaps,
        })

    by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_files_analyzed": len(results),
        "skipped_missing": skipped_missing,
        "sample_cap_bytes": MAX_SAMPLE_BYTES,
        "categories": {cat: summarize_category(cat, items) for cat, items in sorted(by_cat.items())},
        "files": results,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    OUT_MD.write_text(render_markdown(report))
    print(f"Analyzed {len(results)} files ({skipped_missing} missing) in {report['elapsed_s']:.1f}s")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
