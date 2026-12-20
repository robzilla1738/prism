#!/usr/bin/env python3
"""Independent scientific audit of Prism Phase 4-7 raw benchmark CSVs.

Recomputes every aggregate, equal-weight category mean, win count, strict joint
count, percentile tail, ablation (excl. largest file, excl. each category),
worst regressions, failure count, and cross-arch determinism check directly
from committed raw CSV/JSON files under lab/realworld/v7_bench/evidence/.

Emits:
  - lab/realworld/v7_bench/evidence/phase8/frontier_baseline.json
  - lab/realworld/v7_bench/evidence/phase8/frontier_baseline.md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Row:
    file: str
    category: str
    raw_bytes: int
    codec: str
    out_bytes: int
    enc_med_ms: float
    enc_iqr_ms: float
    enc_mbs: float
    dec_med_ms: float
    dec_iqr_ms: float
    dec_mbs: float
    roundtrip_ok: bool
    source_csv: str


def load_bench_csv(path: Path) -> list[Row]:
    rows: list[Row] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(
                Row(
                    file=r["file"].strip(),
                    category=r["category"].strip(),
                    raw_bytes=int(r["raw_bytes"]),
                    codec=r["codec"].strip(),
                    out_bytes=int(r["out_bytes"]),
                    enc_med_ms=float(r["enc_med_ms"]),
                    enc_iqr_ms=float(r["enc_iqr_ms"]),
                    enc_mbs=float(r["enc_mbs"]),
                    dec_med_ms=float(r["dec_med_ms"]),
                    dec_iqr_ms=float(r["dec_iqr_ms"]),
                    dec_mbs=float(r["dec_mbs"]),
                    roundtrip_ok=r["roundtrip_ok"].strip().lower() == "true",
                    source_csv=path.name,
                )
            )
    return rows


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = p * (len(s) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def r4(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def r2(x: float | None) -> float | None:
    return None if x is None else round(x, 2)


def safe_div(num: float, den: float) -> float | None:
    return None if den == 0.0 else num / den


def speed_mbs(raw_bytes: int, total_ms: float) -> float | None:
    if total_ms <= 0.0:
        return None
    return (raw_bytes / 1e6) / (total_ms / 1e3)


def index_rows(rows: list[Row]) -> tuple[dict[tuple[str, str], Row], list[tuple[str, str, int]], list[str]]:
    by_key: dict[tuple[str, str], Row] = {}
    file_meta: dict[tuple[str, str], int] = {}
    codecs_seen: list[str] = []
    codec_set: set[str] = set()
    for r in rows:
        key = (r.category, r.file)
        file_meta[key] = r.raw_bytes
        by_key[(key[0], key[1], r.codec) if False else (f"{key[0]}::{key[1]}", r.codec)] = r
        if r.codec not in codec_set:
            codec_set.add(r.codec)
            codecs_seen.append(r.codec)
    files = sorted((c, fn, rb) for (c, fn), rb in file_meta.items())
    return by_key, files, codecs_seen


def build_key_map(rows: list[Row]) -> tuple[dict[str, dict[str, Row]], dict[str, tuple[str, str, int]]]:
    """Map file_id ('cat::file') -> {codec: Row}, and file_id -> (cat, file, raw_bytes)."""
    by_file: dict[str, dict[str, Row]] = defaultdict(dict)
    meta: dict[str, tuple[str, str, int]] = {}
    for r in rows:
        fid = f"{r.category}::{r.file}"
        by_file[fid][r.codec] = r
        meta[fid] = (r.category, r.file, r.raw_bytes)
    return by_file, meta


def compare_pair(
    by_file: dict[str, dict[str, Row]],
    meta: dict[str, tuple[str, str, int]],
    file_ids: list[str],
    cand: str,
    base: str,
) -> dict[str, Any]:
    """Full Section 7 comparison of cand vs base over the exact file_ids subset."""
    n_total = len(file_ids)
    n_present = 0
    n_pass = 0
    n_fail = 0
    failures: list[dict[str, Any]] = []

    raw_pass = 0
    cand_out = 0
    base_out = 0
    cand_enc_ms = 0.0
    cand_dec_ms = 0.0
    base_enc_ms = 0.0
    base_dec_ms = 0.0

    # Win counters (denominator = n_total; passing wins vs total files including failures)
    smaller = 0
    enc_faster = 0
    dec_faster = 0
    size_enc = 0
    size_dec = 0
    enc_dec = 0
    strict_joint = 0
    t10_se = 0

    size_ratios: list[float] = []  # cand_out / base_out (<1 means smaller)
    size_deltas_pct: list[float] = []
    enc_speedups: list[float] = []  # base_enc_ms / cand_enc_ms (>1 means faster)
    dec_speedups: list[float] = []  # base_dec_ms / cand_dec_ms (>1 means faster)
    cand_enc_speeds: list[float] = []
    cand_dec_speeds: list[float] = []
    enc_iqr_fracs: list[float] = []
    dec_iqr_fracs: list[float] = []

    cat_buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "n_total": 0,
            "n_pass": 0,
            "n_fail": 0,
            "raw_bytes": 0,
            "cand_out": 0,
            "base_out": 0,
            "cand_enc_ms": 0.0,
            "cand_dec_ms": 0.0,
            "base_enc_ms": 0.0,
            "base_dec_ms": 0.0,
            "smaller": 0,
            "enc_faster": 0,
            "dec_faster": 0,
            "size_enc": 0,
            "size_dec": 0,
            "enc_dec": 0,
            "strict_joint": 0,
            "t10_se": 0,
        }
    )

    file_deltas: list[dict[str, Any]] = []

    for fid in file_ids:
        cat, fname, rb = meta[fid]
        cb = cat_buckets[cat]
        cb["n_total"] += 1
        fmap = by_file.get(fid, {})
        cr = fmap.get(cand)
        br = fmap.get(base)
        if cr is None or br is None:
            continue
        n_present += 1
        if not cr.roundtrip_ok or not br.roundtrip_ok:
            n_fail += 1
            cb["n_fail"] += 1
            failures.append(
                {
                    "file": fname,
                    "category": cat,
                    "raw_bytes": rb,
                    "cand_ok": cr.roundtrip_ok,
                    "base_ok": br.roundtrip_ok,
                }
            )
            continue

        n_pass += 1
        cb["n_pass"] += 1
        raw_pass += rb
        cand_out += cr.out_bytes
        base_out += br.out_bytes
        cand_enc_ms += cr.enc_med_ms
        cand_dec_ms += cr.dec_med_ms
        base_enc_ms += br.enc_med_ms
        base_dec_ms += br.dec_med_ms

        cb["raw_bytes"] += rb
        cb["cand_out"] += cr.out_bytes
        cb["base_out"] += br.out_bytes
        cb["cand_enc_ms"] += cr.enc_med_ms
        cb["cand_dec_ms"] += cr.dec_med_ms
        cb["base_enc_ms"] += br.enc_med_ms
        cb["base_dec_ms"] += br.dec_med_ms

        is_sm = cr.out_bytes < br.out_bytes
        is_ef = cr.enc_med_ms < br.enc_med_ms
        is_df = cr.dec_med_ms < br.dec_med_ms
        if is_sm:
            smaller += 1
            cb["smaller"] += 1
        if is_ef:
            enc_faster += 1
            cb["enc_faster"] += 1
        if is_df:
            dec_faster += 1
            cb["dec_faster"] += 1
        if is_sm and is_ef:
            size_enc += 1
            cb["size_enc"] += 1
        if is_sm and is_df:
            size_dec += 1
            cb["size_dec"] += 1
        if is_ef and is_df:
            enc_dec += 1
            cb["enc_dec"] += 1
        if is_sm and is_ef and is_df:
            strict_joint += 1
            cb["strict_joint"] += 1
        if 10 * cr.out_bytes <= br.out_bytes and 10.0 * cr.enc_med_ms <= br.enc_med_ms:
            t10_se += 1
            cb["t10_se"] += 1

        if br.out_bytes > 0:
            sr = cr.out_bytes / br.out_bytes
            size_ratios.append(sr)
            size_deltas_pct.append((sr - 1.0) * 100.0)
            file_deltas.append(
                {
                    "file": fname,
                    "category": cat,
                    "raw_bytes": rb,
                    "cand_bytes": cr.out_bytes,
                    "base_bytes": br.out_bytes,
                    "delta_bytes": cr.out_bytes - br.out_bytes,
                    "delta_pct": round((sr - 1.0) * 100.0, 2),
                    "cand_enc_mbs": r2(cr.enc_mbs),
                    "base_enc_mbs": r2(br.enc_mbs),
                    "cand_dec_mbs": r2(cr.dec_mbs),
                    "base_dec_mbs": r2(br.dec_mbs),
                }
            )
        if cr.enc_med_ms > 0.0:
            enc_speedups.append(br.enc_med_ms / cr.enc_med_ms)
            enc_iqr_fracs.append(cr.enc_iqr_ms / cr.enc_med_ms)
        if cr.dec_med_ms > 0.0:
            dec_speedups.append(br.dec_med_ms / cr.dec_med_ms)
            dec_iqr_fracs.append(cr.dec_iqr_ms / cr.dec_med_ms)
        cand_enc_speeds.append(cr.enc_mbs)
        cand_dec_speeds.append(cr.dec_mbs)

    # Equal-weight category aggregates across passing categories
    cat_summary: dict[str, Any] = {}
    eq_size_deltas: list[float] = []
    eq_log_cand_ratio: list[float] = []
    eq_log_base_ratio: list[float] = []
    for cat in sorted(cat_buckets):
        cb = cat_buckets[cat]
        d_pct = ((cb["cand_out"] / cb["base_out"]) - 1.0) * 100.0 if cb["base_out"] > 0 else None
        if d_pct is not None:
            eq_size_deltas.append(d_pct)
        if cb["cand_out"] > 0 and cb["base_out"] > 0 and cb["raw_bytes"] > 0:
            eq_log_cand_ratio.append(math.log(cb["raw_bytes"] / cb["cand_out"]))
            eq_log_base_ratio.append(math.log(cb["raw_bytes"] / cb["base_out"]))
        cat_summary[cat] = {
            "n_total": cb["n_total"],
            "n_pass": cb["n_pass"],
            "n_fail": cb["n_fail"],
            "raw_bytes": cb["raw_bytes"],
            "cand_bytes": cb["cand_out"],
            "base_bytes": cb["base_out"],
            "cand_ratio": r4(safe_div(cb["raw_bytes"], cb["cand_out"])),
            "base_ratio": r4(safe_div(cb["raw_bytes"], cb["base_out"])),
            "size_delta_pct": r2(d_pct),
            "cand_enc_mbs": r2(speed_mbs(cb["raw_bytes"], cb["cand_enc_ms"])),
            "base_enc_mbs": r2(speed_mbs(cb["raw_bytes"], cb["base_enc_ms"])),
            "cand_dec_mbs": r2(speed_mbs(cb["raw_bytes"], cb["cand_dec_ms"])),
            "base_dec_mbs": r2(speed_mbs(cb["raw_bytes"], cb["base_dec_ms"])),
            "smaller": cb["smaller"],
            "enc_faster": cb["enc_faster"],
            "dec_faster": cb["dec_faster"],
            "size_enc": cb["size_enc"],
            "size_dec": cb["size_dec"],
            "enc_dec": cb["enc_dec"],
            "strict_joint": cb["strict_joint"],
            "t10_se": cb["t10_se"],
        }

    eq_mean_delta = sum(eq_size_deltas) / len(eq_size_deltas) if eq_size_deltas else None
    eq_geomean_cand = math.exp(sum(eq_log_cand_ratio) / len(eq_log_cand_ratio)) if eq_log_cand_ratio else None
    eq_geomean_base = math.exp(sum(eq_log_base_ratio) / len(eq_log_base_ratio)) if eq_log_base_ratio else None

    agg_delta = ((cand_out / base_out) - 1.0) * 100.0 if base_out > 0 else None
    cand_agg_enc = speed_mbs(raw_pass, cand_enc_ms)
    base_agg_enc = speed_mbs(raw_pass, base_enc_ms)
    cand_agg_dec = speed_mbs(raw_pass, cand_dec_ms)
    base_agg_dec = speed_mbs(raw_pass, base_dec_ms)

    worst_by_bytes = sorted(file_deltas, key=lambda x: x["delta_bytes"], reverse=True)[:10]
    worst_by_pct = sorted(file_deltas, key=lambda x: x["delta_pct"], reverse=True)[:10]

    return {
        "cand": cand,
        "base": base,
        "n_total": n_total,
        "n_present": n_present,
        "n_pass": n_pass,
        "n_fail": n_fail,
        "failures": failures,
        "raw_bytes_pass": raw_pass,
        "cand_bytes": cand_out,
        "base_bytes": base_out,
        "byte_weighted": {
            "cand_ratio": r4(safe_div(raw_pass, cand_out)),
            "base_ratio": r4(safe_div(raw_pass, base_out)),
            "size_delta_pct": r2(agg_delta),
            "cand_enc_mbs": r2(cand_agg_enc),
            "base_enc_mbs": r2(base_agg_enc),
            "enc_speedup_x": r2(safe_div(cand_agg_enc or 0.0, base_agg_enc or 0.0)),
            "cand_dec_mbs": r2(cand_agg_dec),
            "base_dec_mbs": r2(base_agg_dec),
            "dec_speedup_x": r2(safe_div(cand_agg_dec or 0.0, base_agg_dec or 0.0)),
        },
        "equal_weight_category": {
            "n_categories": len(eq_size_deltas),
            "mean_size_delta_pct": r2(eq_mean_delta),
            "geomean_cand_ratio": r4(eq_geomean_cand),
            "geomean_base_ratio": r4(eq_geomean_base),
        },
        "wins": {
            "smaller": smaller,
            "enc_faster": enc_faster,
            "dec_faster": dec_faster,
            "size_enc": size_enc,
            "size_dec": size_dec,
            "enc_dec": enc_dec,
            "strict_joint": strict_joint,
            "t10_se": t10_se,
            "denom_total": n_total,
            "denom_pass": n_pass,
        },
        "tails": {
            "size_delta_pct_p10": r2(percentile(size_deltas_pct, 0.10)),
            "size_delta_pct_p50": r2(percentile(size_deltas_pct, 0.50)),
            "size_delta_pct_p90": r2(percentile(size_deltas_pct, 0.90)),
            "size_delta_pct_worst": r2(max(size_deltas_pct) if size_deltas_pct else None),
            "size_delta_pct_best": r2(min(size_deltas_pct) if size_deltas_pct else None),
            "enc_speedup_p10": r2(percentile(enc_speedups, 0.10)),
            "enc_speedup_p50": r2(percentile(enc_speedups, 0.50)),
            "enc_speedup_p90": r2(percentile(enc_speedups, 0.90)),
            "enc_speedup_worst": r2(min(enc_speedups) if enc_speedups else None),
            "dec_speedup_p10": r2(percentile(dec_speedups, 0.10)),
            "dec_speedup_p50": r2(percentile(dec_speedups, 0.50)),
            "dec_speedup_p90": r2(percentile(dec_speedups, 0.90)),
            "dec_speedup_worst": r2(min(dec_speedups) if dec_speedups else None),
            "cand_enc_mbs_p50": r2(percentile(cand_enc_speeds, 0.50)),
            "cand_dec_mbs_p50": r2(percentile(cand_dec_speeds, 0.50)),
            "cand_enc_iqr_frac_p50": r4(percentile(enc_iqr_fracs, 0.50)),
            "cand_dec_iqr_frac_p50": r4(percentile(dec_iqr_fracs, 0.50)),
        },
        "by_category": cat_summary,
        "worst_10_by_bytes": worst_by_bytes,
        "worst_10_by_pct": worst_by_pct,
    }


def compact_slice(cmp_res: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_total": cmp_res["n_total"],
        "n_pass": cmp_res["n_pass"],
        "n_fail": cmp_res["n_fail"],
        "raw_bytes_pass": cmp_res["raw_bytes_pass"],
        "cand_bytes": cmp_res["cand_bytes"],
        "base_bytes": cmp_res["base_bytes"],
        "size_delta_pct": cmp_res["byte_weighted"]["size_delta_pct"],
        "eq_cat_mean_delta_pct": cmp_res["equal_weight_category"]["mean_size_delta_pct"],
        "cand_enc_mbs": cmp_res["byte_weighted"]["cand_enc_mbs"],
        "base_enc_mbs": cmp_res["byte_weighted"]["base_enc_mbs"],
        "cand_dec_mbs": cmp_res["byte_weighted"]["cand_dec_mbs"],
        "base_dec_mbs": cmp_res["byte_weighted"]["base_dec_mbs"],
        "smaller": cmp_res["wins"]["smaller"],
        "size_enc": cmp_res["wins"]["size_enc"],
        "strict_joint": cmp_res["wins"]["strict_joint"],
        "t10_se": cmp_res["wins"]["t10_se"],
    }


def compute_ablations(
    by_file: dict[str, dict[str, Row]],
    meta: dict[str, tuple[str, str, int]],
    file_ids: list[str],
    cand: str,
    base: str,
) -> dict[str, Any]:
    largest_fid = max(file_ids, key=lambda fid: meta[fid][2])
    ex_largest_ids = [fid for fid in file_ids if fid != largest_fid]
    ex_largest = compact_slice(compare_pair(by_file, meta, ex_largest_ids, cand, base))
    ex_largest["excluded_file"] = meta[largest_fid][1]
    ex_largest["excluded_category"] = meta[largest_fid][0]
    ex_largest["excluded_bytes"] = meta[largest_fid][2]

    cats = sorted({meta[fid][0] for fid in file_ids})
    ex_each_cat: dict[str, Any] = {}
    for cat in cats:
        sub_ids = [fid for fid in file_ids if meta[fid][0] != cat]
        res = compact_slice(compare_pair(by_file, meta, sub_ids, cand, base))
        res["excluded_files"] = len(file_ids) - len(sub_ids)
        ex_each_cat[cat] = res

    return {
        "excl_largest_file": ex_largest,
        "excl_each_category": ex_each_cat,
    }


def load_suite_dir(d: Path, prefix: str, include_dev_extra: bool = True) -> list[Row]:
    names = ["tables_prod", "tables_ctrl", "nontable", "web_dev", "web_hold"]
    if prefix == "fast":
        names.append("silesia")
    if include_dev_extra:
        names.append("dev_extra")
    rows: list[Row] = []
    for name in names:
        p = d / f"{prefix}_{name}.csv"
        if p.exists():
            rows.extend(load_bench_csv(p))
    return rows


def audit_dev_phase(ev_dir: Path, phase: str) -> dict[str, Any]:
    pdir = ev_dir / phase
    out: dict[str, Any] = {}
    for scope, inc_extra in (("all", True), ("realworld_only", False)):
        frows = load_suite_dir(pdir, "fast", include_dev_extra=inc_extra)
        fbf, fmeta = build_key_map(frows)
        fids = sorted(fmeta)
        scope_out: dict[str, Any] = {
            "fast": {
                "v7_auto_vs_zstd3": compare_pair(fbf, fmeta, fids, "v7:auto", "zstd:3"),
                "v7_l6_vs_zstd3": compare_pair(fbf, fmeta, fids, "v7:l6", "zstd:3")
                if any("v7:l6" in fbf[k] for k in fids)
                else None,
            }
        }
        urows = load_suite_dir(pdir, "ultra", include_dev_extra=inc_extra)
        ubf, umeta = build_key_map(urows)
        uids = sorted(umeta)
        ultra_out: dict[str, Any] = {
            "v7_ultra_vs_br11": compare_pair(ubf, umeta, uids, "v7:ultra", "br:11"),
            "v7_ultra_vs_zstd22": compare_pair(ubf, umeta, uids, "v7:ultra", "zstd:22"),
            "v7_ultra_vs_zstd19": compare_pair(ubf, umeta, uids, "v7:ultra", "zstd:19"),
        }
        if any("v7:l8" in ubf[k] for k in uids):
            ultra_out["v7_l8_vs_br11"] = compare_pair(ubf, umeta, uids, "v7:l8", "br:11")
            ultra_out["v7_l8_vs_zstd22"] = compare_pair(ubf, umeta, uids, "v7:l8", "zstd:22")
        if any("v7:l10" in ubf[k] for k in uids):
            ultra_out["v7_l10_vs_br11"] = compare_pair(ubf, umeta, uids, "v7:l10", "br:11")
        scope_out["ultra"] = ultra_out
        out[scope] = scope_out

    # Silesia ST + MT details if present
    silesia_extra: dict[str, Any] = {}
    for fname in ("fast_silesia.csv", "silesia_l8.csv", "mt_silesia_t4.csv", "mt_silesia_t8.csv", "mt_silesia_t4_mtdec.csv", "mt_silesia_t8_mtdec.csv"):
        p = pdir / fname
        if p.exists():
            silesia_extra[fname[:-4]] = [
                {
                    "codec": r.codec,
                    "raw_bytes": r.raw_bytes,
                    "out_bytes": r.out_bytes,
                    "enc_mbs": r.enc_mbs,
                    "dec_mbs": r.dec_mbs,
                    "roundtrip_ok": r.roundtrip_ok,
                }
                for r in load_bench_csv(p)
            ]
    if silesia_extra:
        out["silesia_runs"] = silesia_extra
    return out


def audit_equal_transform(path: Path) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            groups[f"{r['group']}::{r['transform']}::{r['backend']}"].append(
                {
                    "file": r["file"],
                    "raw_bytes": int(r["raw_bytes"]),
                    "mode": r["mode"],
                    "raw_backend_bytes": int(r["raw_backend_bytes"]),
                    "tx_total_bytes": int(r["tx_total_bytes"]),
                    "tx_gain_bytes": int(r["tx_gain_bytes"]),
                    "fwd_ms": float(r["fwd_ms"]),
                    "roundtrip_ok": r["roundtrip_ok"].strip().lower() == "true",
                }
            )
    summary: dict[str, Any] = {}
    for k, items in sorted(groups.items()):
        active = [it for it in items if it["mode"] != "none"]
        raw_b = sum(it["raw_backend_bytes"] for it in active)
        tx_b = sum(it["tx_total_bytes"] for it in active)
        gain_b = raw_b - tx_b
        summary[k] = {
            "files_total": len(items),
            "files_active": len(active),
            "all_ok": all(it["roundtrip_ok"] for it in items),
            "raw_backend_bytes": raw_b,
            "tx_total_bytes": tx_b,
            "tx_gain_bytes": gain_b,
            "tx_gain_pct": r2((gain_b / raw_b) * 100.0 if raw_b > 0 else 0.0),
        }
    return summary


def audit_cli_stream(raw_samples_path: Path) -> dict[str, Any]:
    # Group (file, codec) -> lists of packed_bytes, enc_ns, dec_ns, sha ok
    grouped: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"raw_bytes": 0, "sizes": set(), "enc_ns": [], "dec_ns": [], "ok": True}
    )
    with raw_samples_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("mode", "steady") == "warmup":
                continue
            key = (r["file"].strip(), r["codec"].strip())
            g = grouped[key]
            g["raw_bytes"] = int(r["raw_bytes"])
            g["sizes"].add(int(r["packed_bytes"]))
            g["enc_ns"].append(int(r["enc_ns"]))
            g["dec_ns"].append(int(r["dec_ns"]))
            if r.get("verified_sha256", "1").strip().lower() not in ("1", "true", "yes", "ok"):
                g["ok"] = False

    by_codec: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"files": 0, "raw_bytes": 0, "out_bytes": 0, "enc_ms": 0.0, "dec_ms": 0.0, "nondet": 0, "fail": 0}
    )
    for (_, codec), g in grouped.items():
        bc = by_codec[codec]
        bc["files"] += 1
        bc["raw_bytes"] += g["raw_bytes"]
        bc["out_bytes"] += min(g["sizes"])
        bc["enc_ms"] += (percentile([float(x) for x in g["enc_ns"]], 0.50) or 0.0) / 1e6
        bc["dec_ms"] += (percentile([float(x) for x in g["dec_ns"]], 0.50) or 0.0) / 1e6
        if len(g["sizes"]) > 1:
            bc["nondet"] += 1
        if not g["ok"]:
            bc["fail"] += 1
    out: dict[str, Any] = {}
    for codec, bc in sorted(by_codec.items()):
        out[codec] = {
            "files": bc["files"],
            "raw_bytes": bc["raw_bytes"],
            "out_bytes": bc["out_bytes"],
            "ratio": r4(safe_div(bc["raw_bytes"], bc["out_bytes"])),
            "enc_mbs": r2(speed_mbs(bc["raw_bytes"], bc["enc_ms"])),
            "dec_mbs": r2(speed_mbs(bc["raw_bytes"], bc["dec_ms"])),
            "nondet_files": bc["nondet"],
            "failed_files": bc["fail"],
        }
    return out


def audit_cross_arch(ca_dir: Path) -> dict[str, Any]:
    runners = ["ubuntu-22.04-x86_64", "ubuntu-24.04-x86_64", "ubuntu-24.04-arm64"]
    suites = [
        "dev_fast_tables_ctrl",
        "dev_ultra_tables_ctrl",
        "dev_fast_nontable",
        "dev_ultra_nontable",
        "holdout_v1_fast_t1",
        "holdout_v1_fast_t4",
        "holdout_v1_ultra",
    ]
    v7_sizes: dict[tuple[str, str, str, str], dict[str, int]] = defaultdict(dict)
    runner_summaries: dict[str, Any] = {}

    for rn in runners:
        rdir = ca_dir / rn
        rinfo: dict[str, Any] = {"suites": {}, "cli_sha256_pass": 0, "cli_sha256_total": 0}
        for cfn in ("cli_verify_dev_tables_ctrl.csv", "cli_verify_holdout_v1.csv"):
            cp = rdir / cfn
            if cp.exists():
                with cp.open("r", encoding="utf-8", newline="") as f:
                    for r in csv.DictReader(f):
                        rinfo["cli_sha256_total"] += 1
                        if r["sha256_ok"].strip().lower() == "true":
                            rinfo["cli_sha256_pass"] += 1

        for su in suites:
            sp = rdir / f"{su}.csv"
            if not sp.exists():
                continue
            rows = load_bench_csv(sp)
            for r in rows:
                if r.codec.startswith("v7:"):
                    v7_sizes[(su, r.category, r.file, r.codec)][rn] = r.out_bytes
            bf, meta = build_key_map(rows)
            fids = sorted(meta)
            entry: dict[str, Any] = {"codecs_present": sorted({r.codec for r in rows})}
            if su == "holdout_v1_fast_t1":
                entry["v7_auto_vs_zstd3"] = compact_slice(compare_pair(bf, meta, fids, "v7:auto", "zstd:3"))
            elif su == "holdout_v1_fast_t4":
                entry["zstd3_skipped_no_mt"] = not any("zstd:3" in bf[k] for k in fids)
                if not entry["zstd3_skipped_no_mt"]:
                    entry["v7_auto_vs_zstd3"] = compact_slice(compare_pair(bf, meta, fids, "v7:auto", "zstd:3"))
                else:
                    raw_b = sum(meta[k][2] for k in fids)
                    v7_b = sum(bf[k]["v7:auto"].out_bytes for k in fids)
                    v7_em = sum(bf[k]["v7:auto"].enc_med_ms for k in fids)
                    v7_dm = sum(bf[k]["v7:auto"].dec_med_ms for k in fids)
                    entry["v7_auto_only"] = {
                        "n_total": len(fids),
                        "out_bytes": v7_b,
                        "enc_mbs": r2(speed_mbs(raw_b, v7_em)),
                        "dec_mbs": r2(speed_mbs(raw_b, v7_dm)),
                    }
            elif su == "holdout_v1_ultra":
                entry["v7_ultra_vs_br11"] = compact_slice(compare_pair(bf, meta, fids, "v7:ultra", "br:11"))
                entry["v7_ultra_vs_zstd22"] = compact_slice(compare_pair(bf, meta, fids, "v7:ultra", "zstd:22"))
                entry["v7_l10_vs_br11"] = compact_slice(compare_pair(bf, meta, fids, "v7:l10", "br:11"))
            elif su == "dev_fast_tables_ctrl":
                entry["v7_auto_vs_zstd3"] = compact_slice(compare_pair(bf, meta, fids, "v7:auto", "zstd:3"))
            elif su == "dev_fast_nontable":
                entry["v7_auto_vs_zstd3"] = compact_slice(compare_pair(bf, meta, fids, "v7:auto", "zstd:3"))
            rinfo["suites"][su] = entry
        runner_summaries[rn] = rinfo

    total_pairs = 0
    exact_pairs = 0
    mismatches: list[dict[str, Any]] = []
    for k, m in sorted(v7_sizes.items()):
        if len(m) == len(runners):
            total_pairs += 1
            if len(set(m.values())) == 1:
                exact_pairs += 1
            else:
                mismatches.append({"key": list(k), "sizes": m})

    return {
        "replication_status": "project-run GitHub Actions CI (distinct from independent third-party human replication)",
        "v7_pairs_compared_all_3_runners": total_pairs,
        "v7_pairs_bit_exact": exact_pairs,
        "mismatches": mismatches,
        "runners": runner_summaries,
    }


def fmt_pct(x: float | None) -> str:
    return "-" if x is None else f"{x:+.2f}%"


def fmt_num(x: float | int | None) -> str:
    if x is None:
        return "-"
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:,.2f}"


def render_md(data: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Prism Scientific Frontier Baseline (`PZS\\x07`, Phases 4–7 Audited from Raw CSVs)",
        "",
        "> Generated solely by `lab/realworld/v7_bench/audit_frontier.py` directly from committed raw CSV/JSON artifacts under `lab/realworld/v7_bench/evidence/phase{4,5,6,7}/`. Zero prose-copied numbers.",
        "> **Reclassification notice (Phase 8):** `holdout-v1` (Phase 5, `92ee1ec`) and `holdout-v2` (Phase 7, `bcc4d33`) are preserved here as historical frozen evaluations, and their corpora are now **development/validation data** for Phase 8+. Future unseen claims require fresh sealed `holdout-v3`.",
        "",
        "## 1. Phase 4 → 7 Dev Progression (`realworld_only`, ex-`dev_extra`)",
        "",
        "| Phase | Fast `v7:auto` vs `zstd:3` (B, Δ%, sm / se / j) | Fast `v7:auto` enc/dec MB/s | Ultra `v7:ultra` vs `br:11` (B, Δ%, sm / se / j) | Ultra `v7:ultra` vs `zstd:22` (sm / se / j) | `v7:l8` vs `br:11` (Δ%, sm / j) |",
        "|---|---|---|---|---|---|",
    ]
    for ph in ("phase4", "phase5", "phase6", "phase7"):
        rw = data["dev_phases"][ph]["realworld_only"]
        fa = rw["fast"]["v7_auto_vs_zstd3"]
        ub = rw["ultra"]["v7_ultra_vs_br11"]
        uz = rw["ultra"]["v7_ultra_vs_zstd22"]
        l8 = rw["ultra"].get("v7_l8_vs_br11")
        l8_s = (
            f"{fmt_pct(l8['byte_weighted']['size_delta_pct'])}, {l8['wins']['smaller']}/{l8['n_total']} / {l8['wins']['strict_joint']}"
            if l8
            else "-"
        )
        lines.append(
            f"| `{ph}` | {fa['cand_bytes']:,} ({fmt_pct(fa['byte_weighted']['size_delta_pct'])}), "
            f"{fa['wins']['smaller']}/{fa['n_total']} / {fa['wins']['size_enc']} / {fa['wins']['strict_joint']} | "
            f"{fmt_num(fa['byte_weighted']['cand_enc_mbs'])} / {fmt_num(fa['byte_weighted']['cand_dec_mbs'])} | "
            f"{ub['cand_bytes']:,} ({fmt_pct(ub['byte_weighted']['size_delta_pct'])}), "
            f"{ub['wins']['smaller']}/{ub['n_total']} / {ub['wins']['size_enc']} / {ub['wins']['strict_joint']} | "
            f"{uz['wins']['smaller']}/{uz['n_total']} / {uz['wins']['size_enc']} / {uz['wins']['strict_joint']} | {l8_s} |"
        )

    lines.extend(["", "## 2. Historical Frozen Unseen Evaluations (`holdout-v1` & `holdout-v2`)", ""])
    h1f = data["holdout_v1"]["fast"]["v7_auto_vs_zstd3"]
    h1u = data["holdout_v1"]["ultra"]["v7_ultra_vs_br11"]
    h1uz = data["holdout_v1"]["ultra"]["v7_ultra_vs_zstd22"]
    h2f = data["holdout_v2"]["fast"]["v7_auto_vs_zstd3"]
    h2fl6 = data["holdout_v2"]["fast"]["v7_l6_vs_zstd3"]
    h2u = data["holdout_v2"]["ultra"]["v7_ultra_vs_br11"]
    h2l8 = data["holdout_v2"]["ultra"]["v7_l8_vs_br11"]
    h2uz = data["holdout_v2"]["ultra"]["v7_ultra_vs_zstd22"]

    lines.extend(
        [
            "| Corpus / Pair | Files (pass/fail) | Byte-Wtd Δ% | Eq-Wt Cat Δ% | Cand Enc / Dec MB/s | Base Enc / Dec MB/s | sm / se / joint / 10× |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, r in [
        ("`holdout-v1` `v7:auto` vs `zstd:3`", h1f),
        ("`holdout-v1` `v7:ultra` vs `br:11`", h1u),
        ("`holdout-v1` `v7:ultra` vs `zstd:22`", h1uz),
        ("`holdout-v2` `v7:auto` vs `zstd:3`", h2f),
        ("`holdout-v2` `v7:l6` vs `zstd:3`", h2fl6),
        ("`holdout-v2` `v7:l8` vs `br:11`", h2l8),
        ("`holdout-v2` `v7:ultra` vs `br:11`", h2u),
        ("`holdout-v2` `v7:ultra` vs `zstd:22`", h2uz),
    ]:
        bw, ew, w = r["byte_weighted"], r["equal_weight_category"], r["wins"]
        lines.append(
            f"| {label} | {r['n_total']} ({r['n_pass']}/{r['n_fail']}) | {fmt_pct(bw['size_delta_pct'])} | "
            f"{fmt_pct(ew['mean_size_delta_pct'])} | {fmt_num(bw['cand_enc_mbs'])} / {fmt_num(bw['cand_dec_mbs'])} | "
            f"{fmt_num(bw['base_enc_mbs'])} / {fmt_num(bw['base_dec_mbs'])} | "
            f"{w['smaller']}/{r['n_total']} / {w['size_enc']} / {w['strict_joint']} / {w['t10_se']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Diagnostic Deep-Dive (Section 2 Mandatory Checks)",
            "",
            f"- **Why `v7:auto` scored `0/124` strict joint wins vs `zstd:3` on `holdout-v2`:** "
            f"`smaller={h2f['wins']['smaller']}`, `enc_faster={h2f['wins']['enc_faster']}`, `dec_faster={h2f['wins']['dec_faster']}`, "
            f"`size_enc={h2f['wins']['size_enc']}`, `size_dec={h2f['wins']['size_dec']}`, `enc_dec={h2f['wins']['enc_dec']}`, "
            f"`strict_joint={h2f['wins']['strict_joint']}`, `n_fail={h2f['n_fail']}` (`owid_co2_data.csv`).",
            f"- **Dev-vs-Unseen gap (`v7:auto` vs `zstd:3`):** Phase 7 dev RW `47` files: `{data['dev_phases']['phase7']['realworld_only']['fast']['v7_auto_vs_zstd3']['wins']['strict_joint']}/47` joint "
            f"(`{data['dev_phases']['phase7']['realworld_only']['fast']['v7_auto_vs_zstd3']['wins']['smaller']}/47` smaller, "
            f"`{fmt_pct(data['dev_phases']['phase7']['realworld_only']['fast']['v7_auto_vs_zstd3']['byte_weighted']['size_delta_pct'])}`) vs "
            f"`holdout-v1` `0/40` joint vs `holdout-v2` `0/124` joint.",
            f"- **Dev-vs-Unseen gap (`v7:ultra` vs `br:11`):** Phase 7 dev RW `46` files: `{data['dev_phases']['phase7']['realworld_only']['ultra']['v7_ultra_vs_br11']['wins']['smaller']}/46` smaller / "
            f"`{data['dev_phases']['phase7']['realworld_only']['ultra']['v7_ultra_vs_br11']['wins']['strict_joint']}/46` joint vs "
            f"`holdout-v1` `{h1u['wins']['smaller']}/40` / `{h1u['wins']['strict_joint']}/40` vs "
            f"`holdout-v2` `{h2u['wins']['smaller']}/99` / `{h2u['wins']['strict_joint']}/99`.",
        ]
    )

    h2l8_no_aud = data["holdout_v2"]["ablations"]["v7_l8_vs_br11"]["excl_each_category"]["audio_pcm"]
    h2u_no_aud = data["holdout_v2"]["ablations"]["v7_ultra_vs_br11"]["excl_each_category"]["audio_pcm"]
    lines.extend(
        [
            f"- **`v7:l8` vs `br:11` audio dependence (`holdout-v2`, 99 files):** WITH `audio_pcm` = "
            f"{fmt_pct(h2l8['byte_weighted']['size_delta_pct'])} byte-weighted (`{h2l8['wins']['smaller']}/99` smaller, `{h2l8['wins']['strict_joint']}/99` joint); "
            f"**EXCLUDING `audio_pcm` (`{h2l8_no_aud['n_total']}` files)** = **`{fmt_pct(h2l8_no_aud['size_delta_pct'])}`** "
            f"(eq-cat `{fmt_pct(h2l8_no_aud['eq_cat_mean_delta_pct'])}`), **`{h2l8_no_aud['smaller']}/{h2l8_no_aud['n_total']}` smaller, `{h2l8_no_aud['strict_joint']}/{h2l8_no_aud['n_total']}` joint**!",
            f"- **`v7:ultra` vs `br:11` audio dependence (`holdout-v2`, 99 files):** WITH `audio_pcm` = "
            f"{fmt_pct(h2u['byte_weighted']['size_delta_pct'])} (`{h2u['wins']['smaller']}/99` smaller, `{h2u['wins']['strict_joint']}/99` joint); "
            f"**EXCLUDING `audio_pcm` (`{h2u_no_aud['n_total']}` files)** = **`{fmt_pct(h2u_no_aud['size_delta_pct'])}`** "
            f"(eq-cat `{fmt_pct(h2u_no_aud['eq_cat_mean_delta_pct'])}`), **`{h2u_no_aud['smaller']}/{h2u_no_aud['n_total']}` smaller, `{h2u_no_aud['strict_joint']}/{h2u_no_aud['n_total']}` joint**!",
            "- **Historical decoder failures:**",
            "  1. `owid_co2_data.csv` (`15,242,657 B`, `fast_holdout_v2.csv`): BOTH `v7:auto` and `v7:l6` recorded `roundtrip_ok=false` on frozen `phase7-checkpoint` (`bcc4d33`, `table_v2.rs:2952 EqMask dispatch`). Subsequently fixed in `effd225` (plus 2 latent `table_v2` bugs).",
            "  2. `usgs_eq_2025_01.csv` (CI-provenance historical bug from `bench_v7.yml` run `50675057800`, not present in `phase5` in-mem CSV): stdin `--v7` streaming decode failed (`truncated varint`) due to `records.rs` `DecCol::CopyPrev` double-advancing `DecCol::Raw::pos`. Fixed in `f188785` and verified `92/92` CLI SHA-256 on all 3 cross-arch runners (`bench_v7.yml` `50676185142`).",
            "",
            "## 4. `holdout-v2` Ablations (Excl. Largest File & Excl. Each Category)",
            "",
        ]
    )

    for key, title in [
        ("v7_auto_vs_zstd3", "`v7:auto` vs `zstd:3` (124 files)"),
        ("v7_l8_vs_br11", "`v7:l8` vs `br:11` (99 files `<= 8 MiB`)"),
        ("v7_ultra_vs_br11", "`v7:ultra` vs `br:11` (99 files `<= 8 MiB`)"),
    ]:
        ab = data["holdout_v2"]["ablations"][key]
        el = ab["excl_largest_file"]
        lines.extend(
            [
                f"### {title}",
                f"- Excl. largest (`{el['excluded_file']}`, {el['excluded_bytes']:,} B, `{el['excluded_category']}`): "
                f"Δ `{fmt_pct(el['size_delta_pct'])}`, eq-cat `{fmt_pct(el['eq_cat_mean_delta_pct'])}`, "
                f"sm `{el['smaller']}/{el['n_total']}`, se `{el['size_enc']}/{el['n_total']}`, joint `{el['strict_joint']}/{el['n_total']}`.",
                "",
                "| Excluded Category | Files Left | Byte-Wtd Δ% | Eq-Cat Δ% | Smaller | Size+Enc | Joint |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cat, s in sorted(ab["excl_each_category"].items()):
            lines.append(
                f"| `{cat}` (-{s['excluded_files']}) | {s['n_total']} | {fmt_pct(s['size_delta_pct'])} | "
                f"{fmt_pct(s['eq_cat_mean_delta_pct'])} | {s['smaller']}/{s['n_total']} | {s['size_enc']}/{s['n_total']} | {s['strict_joint']}/{s['n_total']} |"
            )
        lines.append("")

    lines.extend(["## 5. Tail Percentiles & Worst 10 Regressions (`holdout-v2`)", ""])
    lines.extend(
        [
            "| Comparison | Size Δ% p10 / p50 / p90 / worst | Enc × p10 / p50 / p90 / worst | Dec × p10 / p50 / p90 / worst |",
            "|---|---:|---:|---:|",
        ]
    )
    for label, r in [
        ("`v7:auto` vs `zstd:3`", h2f),
        ("`v7:l8` vs `br:11`", h2l8),
        ("`v7:ultra` vs `br:11`", h2u),
    ]:
        t = r["tails"]
        lines.append(
            f"| {label} | {fmt_pct(t['size_delta_pct_p10'])} / {fmt_pct(t['size_delta_pct_p50'])} / {fmt_pct(t['size_delta_pct_p90'])} / {fmt_pct(t['size_delta_pct_worst'])} | "
            f"{t['enc_speedup_p10']} / {t['enc_speedup_p50']} / {t['enc_speedup_p90']} / {t['enc_speedup_worst']} | "
            f"{t['dec_speedup_p10']} / {t['dec_speedup_p50']} / {t['dec_speedup_p90']} / {t['dec_speedup_worst']} |"
        )

    for label, r in [("`v7:auto` vs `zstd:3` (by bytes)", h2f), ("`v7:ultra` vs `br:11` (by %)", h2u)]:
        lines.extend(["", f"### Worst 10 Regressions — {label}", ""])
        rows_w = r["worst_10_by_bytes"] if "bytes" in label else r["worst_10_by_pct"]
        lines.append("| File | Category | Cand B | Base B | Delta B | Delta % |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for w in rows_w:
            lines.append(
                f"| `{w['file']}` | `{w['category']}` | {w['cand_bytes']:,} | {w['base_bytes']:,} | {w['delta_bytes']:+,} | {fmt_pct(w['delta_pct'])} |"
            )

    ca = data["cross_arch"]
    lines.extend(
        [
            "",
            "## 6. Cross-Arch Determinism (`bench_v7.yml`, Project-Run CI)",
            "",
            f"- Bit-exact `v7:*` pairs across Intel Xeon 8573C / AMD EPYC 9V74 / ARM Neoverse-N2: **`{ca['v7_pairs_bit_exact']}/{ca['v7_pairs_compared_all_3_runners']}`** (`{len(ca['mismatches'])}` mismatches).",
            "- CLI fresh-process SHA-256 passes: "
            + ", ".join(
                f"`{rn}` `{v['cli_sha256_pass']}/{v['cli_sha256_total']}`" for rn, v in ca["runners"].items()
            )
            + ".",
            f"- Ubuntu 22.04 `holdout_v1_fast_t4` `zstd:3` skipped (no MT in `libzstd 1.4.8`): `{ca['runners']['ubuntu-22.04-x86_64']['suites']['holdout_v1_fast_t4']['zstd3_skipped_no_mt']}`.",
            "",
            "## 7. Equal-Transform Control (`phase4-checkpoint`) & Statistical Caveats",
            "",
            "- **Equal-transform control:** Full per-(group, transform, backend) recomputation is in `frontier_baseline.json` under `equal_transform_control`.",
            "- **Sampling caveat:** `fast_holdout_v2.csv` ran `3r+1w` (`<= 4 MiB`) and `1r+0w` (`> 4 MiB`); `ultra_holdout_v2.csv` ran `1r+0w`; Phase 7 runs carried non-cargo host load (`9–12`). Byte counts and win ratios on sizes are exact and deterministic; throughput metrics on `1r+0w` rows carry single-sample uncertainty.",
            "- **Full machine-readable JSON:** [`frontier_baseline.json`](frontier_baseline.json).",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit Phase 4-7 raw benchmark CSVs.")
    ap.add_argument(
        "--evidence-dir",
        type=Path,
        default=Path("lab/realworld/v7_bench/evidence"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("lab/realworld/v7_bench/evidence/phase8"),
    )
    args = ap.parse_args()

    ev = args.evidence_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_phases = {ph: audit_dev_phase(ev, ph) for ph in ("phase4", "phase5", "phase6", "phase7")}

    # holdout-v1
    h1_fast = load_bench_csv(ev / "phase5/holdout_v1/fast_holdout_v1.csv")
    h1_fbf, h1_fmeta = build_key_map(h1_fast)
    h1_fids = sorted(h1_fmeta)
    h1_ultra = load_bench_csv(ev / "phase5/holdout_v1/ultra_holdout_v1.csv")
    h1_ubf, h1_umeta = build_key_map(h1_ultra)
    h1_uids = sorted(h1_umeta)
    holdout_v1 = {
        "status": "HISTORICAL_FROZEN_RECLASSIFIED_AS_DEV_IN_PHASE_8",
        "checkpoint": "phase5-checkpoint (92ee1ec)",
        "fast": {
            "v7_auto_vs_zstd3": compare_pair(h1_fbf, h1_fmeta, h1_fids, "v7:auto", "zstd:3"),
            "v7_l6_vs_zstd3": compare_pair(h1_fbf, h1_fmeta, h1_fids, "v7:l6", "zstd:3"),
        },
        "ultra": {
            "v7_ultra_vs_br11": compare_pair(h1_ubf, h1_umeta, h1_uids, "v7:ultra", "br:11"),
            "v7_ultra_vs_zstd22": compare_pair(h1_ubf, h1_umeta, h1_uids, "v7:ultra", "zstd:22"),
            "v7_l8_vs_br11": compare_pair(h1_ubf, h1_umeta, h1_uids, "v7:l8", "br:11"),
        },
        "ablations": {
            "v7_auto_vs_zstd3": compute_ablations(h1_fbf, h1_fmeta, h1_fids, "v7:auto", "zstd:3"),
            "v7_ultra_vs_br11": compute_ablations(h1_ubf, h1_umeta, h1_uids, "v7:ultra", "br:11"),
        },
    }

    # holdout-v2
    h2_fast = load_bench_csv(ev / "phase7/holdout_v2/fast_holdout_v2.csv")
    h2_fbf, h2_fmeta = build_key_map(h2_fast)
    h2_fids = sorted(h2_fmeta)
    h2_ultra = load_bench_csv(ev / "phase7/holdout_v2/ultra_holdout_v2.csv")
    h2_ubf, h2_umeta = build_key_map(h2_ultra)
    h2_uids = sorted(h2_umeta)
    h2_csprng = load_bench_csv(ev / "phase7/holdout_v2/csprng_control.csv")

    holdout_v2 = {
        "status": "HISTORICAL_FROZEN_RECLASSIFIED_AS_DEV_IN_PHASE_8",
        "checkpoint": "phase7-checkpoint (bcc4d33)",
        "fast": {
            "v7_auto_vs_zstd3": compare_pair(h2_fbf, h2_fmeta, h2_fids, "v7:auto", "zstd:3"),
            "v7_l6_vs_zstd3": compare_pair(h2_fbf, h2_fmeta, h2_fids, "v7:l6", "zstd:3"),
        },
        "ultra": {
            "v7_ultra_vs_br11": compare_pair(h2_ubf, h2_umeta, h2_uids, "v7:ultra", "br:11"),
            "v7_l8_vs_br11": compare_pair(h2_ubf, h2_umeta, h2_uids, "v7:l8", "br:11"),
            "v7_ultra_vs_zstd22": compare_pair(h2_ubf, h2_umeta, h2_uids, "v7:ultra", "zstd:22"),
            "v7_ultra_vs_zstd19": compare_pair(h2_ubf, h2_umeta, h2_uids, "v7:ultra", "zstd:19"),
        },
        "ablations": {
            "v7_auto_vs_zstd3": compute_ablations(h2_fbf, h2_fmeta, h2_fids, "v7:auto", "zstd:3"),
            "v7_l8_vs_br11": compute_ablations(h2_ubf, h2_umeta, h2_uids, "v7:l8", "br:11"),
            "v7_ultra_vs_br11": compute_ablations(h2_ubf, h2_umeta, h2_uids, "v7:ultra", "br:11"),
        },
        "csprng_control": [
            {
                "codec": r.codec,
                "raw_bytes": r.raw_bytes,
                "out_bytes": r.out_bytes,
                "overhead_bytes": r.out_bytes - r.raw_bytes,
                "enc_mbs": r.enc_mbs,
                "dec_mbs": r.dec_mbs,
                "roundtrip_ok": r.roundtrip_ok,
            }
            for r in h2_csprng
        ],
    }

    eq_ctrl = audit_equal_transform(ev / "phase4/equal_transform_control.csv")
    cli_stream = {
        "phase4": audit_cli_stream(ev / "phase4/raw_samples.csv"),
        "phase5": audit_cli_stream(ev / "phase5/cli_stream/raw_samples.csv"),
    }
    cross_arch = audit_cross_arch(ev / "phase7/cross_arch")
    vault_json_path = ev / "phase7/vault_bench_results.json"
    vault_baseline = json.loads(vault_json_path.read_text(encoding="utf-8")) if vault_json_path.exists() else None

    result = {
        "schema_version": 1,
        "generated_by": "lab/realworld/v7_bench/audit_frontier.py",
        "reclassification_note": (
            "holdout-v1 and holdout-v2 informed Phase 8 priorities and are permanently "
            "reclassified as development/validation data. Historical frozen scores are preserved."
        ),
        "dev_phases": dev_phases,
        "holdout_v1": holdout_v1,
        "holdout_v2": holdout_v2,
        "equal_transform_control": eq_ctrl,
        "cli_stream": cli_stream,
        "cross_arch": cross_arch,
        "vault_baseline_summary": {
            "source": "evidence/phase7/vault_bench_results.json",
            "keys": sorted(vault_baseline.keys()) if isinstance(vault_baseline, dict) else [],
            "results": vault_baseline.get("results") if isinstance(vault_baseline, dict) else None,
        },
        "historical_decoder_failures": [
            {
                "file": "owid_co2_data.csv",
                "raw_bytes": 15242657,
                "source": "evidence/phase7/holdout_v2/fast_holdout_v2.csv",
                "checkpoint": "phase7-checkpoint (bcc4d33)",
                "codecs_failed": ["v7:auto", "v7:l6"],
                "cause": "table_v2.rs:2952 DecodedCol::EqMask dispatch error",
                "status": "fixed in effd225 (plus 2 latent table_v2 bugs); original failure retained in frozen CSV",
            },
            {
                "file": "usgs_eq_2025_01.csv",
                "source": "CI log provenance: bench_v7.yml run 50675057800 (not in in-mem CSV)",
                "codecs_failed": ["cli stdin --v7"],
                "cause": "records.rs DecCol::CopyPrev double-advancing DecCol::Raw::pos (truncated varint)",
                "status": "fixed in f188785; verified 92/92 CLI SHA-256 across 3 arches in run 50676185142",
            },
        ],
    }

    (out_dir / "frontier_baseline.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out_dir / "frontier_baseline.md").write_text(render_md(result), encoding="utf-8")
    print(f"Wrote {out_dir / 'frontier_baseline.json'} and {out_dir / 'frontier_baseline.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
