#!/usr/bin/env python3
"""Scientific Prism Search Benchmark Suite.

Compares Prism Search (loaded from an optional compiled Rust bench runner binary
`target/w-search-bench/release/prism_search_bench` or invoked per workload) against
HONESTLY audited local competitors:
- Installed: ripgrep (`rg`), SQLite 3 with FTS5, PyArrow/Parquet, git, zstd, Python csv
- Missing (logged honestly, NEVER faked): DuckDB, Java/Apache Lucene, Tantivy, Whoosh, Polars, Pandas

Writes raw JSON, CSV, and Markdown scorecard under `lab/realworld/search_bench/evidence/`.
Never touches `holdout-v4`, `holdout-v5`, `holdout-v6`, or user directories.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_ROOT = REPO_ROOT / "target" / "w-search-bench" / "tmp" / "search_bench_fixtures"
EVIDENCE_DIR = Path(__file__).resolve().parent / "evidence"
WORK_TMP = REPO_ROOT / "target" / "w-search-bench" / "tmp" / "search_bench_work"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_size(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    total = 0
    for f in p.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total


def cmd_version(cmd: list[str]) -> str | None:
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=5)
        first = out.strip().splitlines()[0] if out.strip() else "ok"
        return f"{exe} | {first}"
    except Exception:
        return None


def audit_environment() -> dict:
    tools = {
        "rg": cmd_version(["rg", "--version"]),
        "grep": cmd_version(["grep", "--version"]),
        "sqlite3_cli": cmd_version(["sqlite3", "--version"]),
        "duckdb": cmd_version(["duckdb", "--version"]),
        "java_lucene": cmd_version(["java", "-version"]),
        "git": cmd_version(["git", "--version"]),
        "zstd": cmd_version(["zstd", "--version"]),
        "brotli": cmd_version(["brotli", "--version"]),
        "lz4": cmd_version(["lz4", "--version"]),
    }
    py_mods = {}
    for mod in ("pyarrow", "duckdb", "pandas", "polars", "tantivy", "whoosh", "bm25s", "rank_bm25", "zstandard"):
        try:
            m = __import__(mod)
            py_mods[mod] = getattr(m, "__version__", "installed")
        except Exception:
            py_mods[mod] = None
    fts5_ok = False
    try:
        c = sqlite3.connect(":memory:")
        c.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        fts5_ok = True
        c.close()
    except Exception:
        pass
    load = os.getloadavg() if hasattr(os, "getloadavg") else (0.0, 0.0, 0.0)
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "python_sqlite3": sqlite3.sqlite_version,
        "sqlite3_fts5": fts5_ok,
        "load_avg_1m_5m_15m": [round(x, 2) for x in load],
        "git_head": subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip(),
        "tools": tools,
        "python_packages": py_mods,
    }


def timed_median_ms(fn, warmup: int = 1, repeats: int = 5) -> tuple[float, float, list[float], object]:
    last = None
    for _ in range(warmup):
        last = fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        last = fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples), min(samples), [round(s, 3) for s in samples], last


# ---------------------------------------------------------------------------
# Workload A: Full-text search across 18.71 MB real text/code/HTML/logs
# ---------------------------------------------------------------------------


def bench_text_workload(manifest: dict, prism_bin: Path | None) -> dict:
    text_dir = FIXTURE_ROOT / "text"
    files = sorted(text_dir.iterdir())
    total_raw = sum(f.stat().st_size for f in files)
    work = WORK_TMP / "text"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    # Queries covering exact (rare/medium/common), phrase, wildcard, regex.
    queries = [
        {"id": "exact_rare", "mode": "exact", "pattern": "Queequeg", "desc": "rare exact name"},
        {"id": "exact_med", "mode": "exact", "pattern": "serde_json", "desc": "medium exact identifier"},
        {"id": "exact_common", "mode": "exact", "pattern": "return", "desc": "common keyword"},
        {"id": "phrase", "mode": "exact", "pattern": "white whale", "desc": "multi-word phrase"},
        {"id": "wildcard", "mode": "wildcard", "pattern": "SELECT * FROM", "desc": "wildcard SQL pattern"},
        {"id": "regex", "mode": "regex", "pattern": r"HTTP/[12]\.[01]", "desc": "regex protocol version"},
    ]

    # Ground truth: naive exact scan over raw files (byte-exact occurrences).
    raw_cache = {f.name: f.read_bytes() for f in files}
    gt_counts = {}
    for q in queries:
        cnt = 0
        if q["mode"] == "exact":
            nb = q["pattern"].encode("utf-8")
            for b in raw_cache.values():
                start = 0
                while True:
                    idx = b.find(nb, start)
                    if idx < 0:
                        break
                    cnt += 1
                    start = idx + 1
        elif q["mode"] == "wildcard":
            pat = re.escape(q["pattern"]).replace(r"\*", ".*").replace(r"\?", ".")
            rx = re.compile(pat.encode("utf-8"))
            for b in raw_cache.values():
                cnt += len(rx.findall(b))
        else:
            rx = re.compile(q["pattern"].encode("utf-8"))
            for b in raw_cache.values():
                cnt += len(rx.findall(b))
        gt_counts[q["id"]] = cnt

    results = {
        "corpus_files": len(files),
        "corpus_raw_bytes": total_raw,
        "ground_truth_counts": gt_counts,
        "engines": {},
    }

    # 1. zstd:3 baseline archive (full decompress + scan).
    zst_dir = work / "zst3"
    zst_dir.mkdir()
    t0 = time.perf_counter()
    zst_bytes = 0
    for f in files:
        out_z = zst_dir / (f.name + ".zst")
        subprocess.run(["zstd", "-q", "-3", "-f", str(f), "-o", str(out_z)], check=True)
        zst_bytes += out_z.stat().st_size
    zst_build_ms = (time.perf_counter() - t0) * 1000.0

    # Verify byte-exact recovery via zstd -d.
    zst_sha_ok = True
    for f in files:
        dec = subprocess.check_output(["zstd", "-q", "-d", "-c", str(zst_dir / (f.name + ".zst"))])
        if sha256_bytes(dec) != sha256_bytes(raw_cache[f.name]):
            zst_sha_ok = False

    zst_files = sorted(zst_dir.iterdir())
    # Single zstd invocation across all 12 files (eliminates 11 extra fork/exec spawns for fair competitor timing).
    zst_queries = {}
    for q in queries:
        if q["mode"] == "exact":
            nb = q["pattern"].encode("utf-8")
            def run_q():
                dec = subprocess.check_output(["zstd", "-q", "-d", "-c", *[str(z) for z in zst_files]])
                total = 0
                pos = 0
                while True:
                    i = dec.find(nb, pos)
                    if i < 0:
                        break
                    total += 1
                    pos = i + 1
                return total
        elif q["mode"] == "wildcard":
            pat = re.escape(q["pattern"]).replace(r"\*", ".*").replace(r"\?", ".")
            rx = re.compile(pat.encode("utf-8"))
            def run_q():
                dec = subprocess.check_output(["zstd", "-q", "-d", "-c", *[str(z) for z in zst_files]])
                return len(rx.findall(dec))
        else:
            rx = re.compile(q["pattern"].encode("utf-8"))
            def run_q():
                dec = subprocess.check_output(["zstd", "-q", "-d", "-c", *[str(z) for z in zst_files]])
                return len(rx.findall(dec))
        med, mn, samples, cnt = timed_median_ms(run_q, warmup=0, repeats=3)
        zst_queries[q["id"]] = {
            "count": cnt,
            "exact_match": cnt == gt_counts[q["id"]],
            "warm_ms_med": round(med, 3),
            "warm_ms_min": round(mn, 3),
            "bytes_read": zst_bytes,
            "bytes_decompressed": total_raw,
        }
    results["engines"]["zstd3_decompress_scan"] = {
        "index_build_ms": round(zst_build_ms, 2),
        "storage_bytes": zst_bytes,
        "overhead_pct_vs_raw": round((zst_bytes / total_raw - 1.0) * 100.0, 2),
        "recovery_sha256_ok": zst_sha_ok,
        "queries": zst_queries,
    }

    # 2. ripgrep (rg) over uncompressed raw files (no index build; raw disk = 100%).
    if shutil.which("rg"):
        rg_queries = {}
        for q in queries:
            args = ["rg", "--no-heading", "--color=never", "-c"]
            if q["mode"] == "exact":
                args += ["-F", "-o", q["pattern"]]
            elif q["mode"] == "wildcard":
                pat = re.escape(q["pattern"]).replace(r"\*", ".*").replace(r"\?", ".")
                args += ["-o", pat]
            else:
                args += ["-o", q["pattern"]]
            args.append(str(text_dir))

            def run_rg():
                p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                total = 0
                for ln in p.stdout.splitlines():
                    if ":" in ln:
                        total += int(ln.rsplit(":", 1)[1])
                return total

            # Note: rg `-o -c` counts matching lines in ripgrep, so use `--count-matches` for occurrence counts.
            args2 = ["rg", "--no-heading", "--color=never", "--count-matches"]
            if q["mode"] == "exact":
                args2 += ["-F", q["pattern"]]
            elif q["mode"] == "wildcard":
                pat = re.escape(q["pattern"]).replace(r"\*", ".*").replace(r"\?", ".")
                args2 += [pat]
            else:
                args2 += [q["pattern"]]
            args2.append(str(text_dir))

            def run_rg_occ():
                p = subprocess.run(args2, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                total = 0
                for ln in p.stdout.splitlines():
                    if ":" in ln:
                        total += int(ln.rsplit(":", 1)[1])
                return total

            t0 = time.perf_counter()
            cold_cnt = run_rg_occ()
            cold_ms = (time.perf_counter() - t0) * 1000.0
            med, mn, _, cnt = timed_median_ms(run_rg_occ, warmup=1, repeats=5)
            rg_queries[q["id"]] = {
                "count": cnt,
                "exact_match": cnt == gt_counts[q["id"]],
                "cold_ms": round(cold_ms, 3),
                "warm_ms_med": round(med, 3),
                "warm_ms_min": round(mn, 3),
                "bytes_read": total_raw,
                "bytes_decompressed": 0,
            }
        results["engines"]["ripgrep_raw"] = {
            "index_build_ms": 0.0,
            "storage_bytes": total_raw,
            "overhead_pct_vs_raw": 0.0,
            "recovery_sha256_ok": True,
            "note": "Uncompressed raw files (no index); scans all raw bytes per query.",
            "queries": rg_queries,
        }

    # 3. SQLite FTS5 (uncompressed content + FTS5 inverted index on disk).
    db_path = work / "fts5.db"
    t0 = time.perf_counter()
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("CREATE VIRTUAL TABLE docs USING fts5(name, body, tokenize='unicode61')")
    for f in files:
        conn.execute("INSERT INTO docs(name, body) VALUES (?, ?)", (f.name, raw_cache[f.name].decode("utf-8", errors="replace")))
    conn.commit()
    conn.close()
    fts_build_ms = (time.perf_counter() - t0) * 1000.0
    fts_bytes = db_path.stat().st_size

    fts_queries = {}
    conn = sqlite3.connect(str(db_path))
    for q in queries:
        if q["mode"] in ("exact", "phrase") and (" " in q["pattern"] or q["pattern"].isidentifier()):
            expr = f'"{q["pattern"]}"'
            def run_fts():
                return conn.execute("SELECT count(*) FROM docs WHERE docs MATCH ?", (expr,)).fetchone()[0]
            t0 = time.perf_counter()
            cold_val = run_fts()
            cold_ms = (time.perf_counter() - t0) * 1000.0
            med, mn, _, doc_hits = timed_median_ms(run_fts, warmup=1, repeats=7)
            fts_queries[q["id"]] = {
                "doc_matches": doc_hits,
                "exact_match": None,  # FTS5 counts tokenized matching docs, not raw byte substring occurrences
                "note": "FTS5 doc-level token match (not raw byte substring occurrence count)",
                "cold_ms": round(cold_ms, 3),
                "warm_ms_med": round(med, 3),
                "warm_ms_min": round(mn, 3),
                "bytes_read": None,
                "bytes_decompressed": 0,
            }
        else:
            fts_queries[q["id"]] = {
                "supported": False,
                "note": "SQLite FTS5 unicode61 does not support arbitrary substring regex/wildcard natively",
            }
    conn.close()
    results["engines"]["sqlite_fts5"] = {
        "index_build_ms": round(fts_build_ms, 2),
        "storage_bytes": fts_bytes,
        "overhead_pct_vs_raw": round((fts_bytes / total_raw - 1.0) * 100.0, 2),
        "overhead_pct_vs_zstd3": round((fts_bytes / zst_bytes - 1.0) * 100.0, 2),
        "recovery_sha256_ok": None,
        "queries": fts_queries,
    }

    # 4. Prism Search (optional Rust runner binary).
    if prism_bin and prism_bin.exists():
        out = subprocess.check_output([str(prism_bin), "text", str(text_dir), str(work / "prism_text")], text=True)
        ps = json.loads(out)
        for qid, qd in ps.get("queries", {}).items():
            if qid in gt_counts:
                qd["exact_match"] = qd.get("count") == gt_counts[qid]
        results["engines"]["prism_search"] = ps

    return results


# ---------------------------------------------------------------------------
# Workload B: Tabular computation (CSV / JSONL)
# ---------------------------------------------------------------------------


def bench_tables_workload(manifest: dict, prism_bin: Path | None) -> dict:
    csv_path = FIXTURE_ROOT / "tables" / "seaborn_diamonds.csv"
    raw_bytes = csv_path.stat().st_size
    work = WORK_TMP / "tables"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    # Reference exact computation via Python csv.
    def py_csv_compute(src_open):
        with src_open() as f:
            r = csv.DictReader(f)
            filtered = 0
            groups: dict[str, list[float]] = {}
            top_prices: list[tuple[float, str]] = []
            sum_x = 0.0
            sum_x2 = 0.0
            n = 0
            for row in r:
                price = float(row["price"])
                carat = float(row["carat"])
                cut = row["cut"]
                if price >= 5000.0 and carat >= 1.0:
                    filtered += 1
                groups.setdefault(cut, [0, 0.0])[0] += 1
                groups[cut][1] += price
                if len(top_prices) < 10 or price > top_prices[0][0]:
                    top_prices.append((price, cut))
                    top_prices.sort(key=lambda t: t[0])
                    if len(top_prices) > 10:
                        top_prices.pop(0)
                n += 1
                sum_x += price
                sum_x2 += price * price
            mean = sum_x / n
            var = (sum_x2 / n) - mean * mean
            return {
                "rows": n,
                "filtered_count": filtered,
                "group_counts": {k: int(v[0]) for k, v in sorted(groups.items())},
                "group_sums": {k: round(v[1], 2) for k, v in sorted(groups.items())},
                "top10_max_price": round(max(p for p, _ in top_prices), 2),
                "mean_price": round(mean, 4),
                "std_price": round(math.sqrt(max(var, 0.0)), 4),
            }

    t0 = time.perf_counter()
    ref_out = py_csv_compute(lambda: csv_path.open("r", encoding="utf-8", newline=""))
    py_med, py_min, _, _ = timed_median_ms(
        lambda: py_csv_compute(lambda: csv_path.open("r", encoding="utf-8", newline="")),
        warmup=0,
        repeats=3,
    )

    # zstd:3 compressed CSV + decompress + Python csv scan
    zst_csv = work / "diamonds.csv.zst"
    t0 = time.perf_counter()
    subprocess.run(["zstd", "-q", "-3", "-f", str(csv_path), "-o", str(zst_csv)], check=True)
    zst_build_ms = (time.perf_counter() - t0) * 1000.0
    zst_sz = zst_csv.stat().st_size
    zst_med, zst_min, _, _ = timed_median_ms(
        lambda: py_csv_compute(
            lambda: io.StringIO(subprocess.check_output(["zstd", "-q", "-d", "-c", str(zst_csv)]).decode("utf-8"))
        ),
        warmup=0,
        repeats=3,
    )

    engines = {
        "python_csv_raw": {
            "build_ms": 0.0,
            "storage_bytes": raw_bytes,
            "all_queries_ms_med": round(py_med, 3),
            "all_queries_ms_min": round(py_min, 3),
            "bytes_read": raw_bytes,
            "bytes_decompressed": 0,
            "exact_match": True,
        },
        "zstd3_decompress_python_csv": {
            "build_ms": round(zst_build_ms, 2),
            "storage_bytes": zst_sz,
            "all_queries_ms_med": round(zst_med, 3),
            "all_queries_ms_min": round(zst_min, 3),
            "bytes_read": zst_sz,
            "bytes_decompressed": raw_bytes,
            "exact_match": True,
        },
    }

    # SQLite 3.55 tabular compute
    sq_path = work / "diamonds.db"
    t0 = time.perf_counter()
    conn = sqlite3.connect(str(sq_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("CREATE TABLE diamonds(carat REAL, cut TEXT, color TEXT, clarity TEXT, depth REAL, tbl REAL, price REAL, x REAL, y REAL, z REAL)")
    conn.execute("CREATE TABLE cut_tier(cut TEXT PRIMARY KEY, tier INTEGER)")
    conn.executemany("INSERT INTO cut_tier VALUES (?,?)", [("Fair", 1), ("Good", 2), ("Very Good", 3), ("Premium", 4), ("Ideal", 5)])
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        conn.executemany(
            "INSERT INTO diamonds VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(float(x["carat"]), x["cut"], x["color"], x["clarity"], float(x["depth"]), float(x["table"]), float(x["price"]), float(x["x"]), float(x["y"]), float(x["z"])) for x in r],
        )
    conn.commit()
    sq_build_ms = (time.perf_counter() - t0) * 1000.0
    sq_sz = sq_path.stat().st_size

    def run_sq():
        fc = conn.execute("SELECT count(*) FROM diamonds WHERE price >= 5000 AND carat >= 1.0").fetchone()[0]
        grp = conn.execute("SELECT cut, count(*), sum(price) FROM diamonds GROUP BY cut ORDER BY cut").fetchall()
        top = conn.execute("SELECT price FROM diamonds ORDER BY price DESC LIMIT 10").fetchall()
        jn = conn.execute("SELECT t.tier, count(*) FROM diamonds d JOIN cut_tier t ON d.cut = t.cut GROUP BY t.tier").fetchall()
        st = conn.execute("SELECT count(*), avg(price), min(price), max(price) FROM diamonds").fetchone()
        return (fc, grp, top[0][0], jn, st)

    sq_med, sq_min, _, sq_out = timed_median_ms(run_sq, warmup=1, repeats=5)
    sq_join_rows = sum(c for _, c in sq_out[3])
    conn.close()
    engines["sqlite3_on_disk"] = {
        "build_ms": round(sq_build_ms, 2),
        "storage_bytes": sq_sz,
        "all_queries_ms_med": round(sq_med, 3),
        "all_queries_ms_min": round(sq_min, 3),
        "bytes_read": None,
        "bytes_decompressed": 0,
        "join_rows": sq_join_rows,
        "exact_match": sq_out[0] == ref_out["filtered_count"] and sq_join_rows == ref_out["rows"] and round(sq_out[4][1], 4) == ref_out["mean_price"],
    }

    # PyArrow / Parquet (zstd) if installed
    try:
        import pyarrow as pa
        import pyarrow.csv as pacsv
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        pq_path = work / "diamonds.zstd.parquet"
        t0 = time.perf_counter()
        tbl = pacsv.read_csv(str(csv_path))
        pq.write_table(tbl, str(pq_path), compression="zstd")
        pq_build_ms = (time.perf_counter() - t0) * 1000.0
        pq_sz = pq_path.stat().st_size

        t_dim = pa.table({
            "cut": ["Fair", "Good", "Very Good", "Premium", "Ideal"],
            "tier": [1, 2, 3, 4, 5],
        })

        def run_pq():
            t = pq.read_table(str(pq_path), columns=["carat", "cut", "price"])
            mask = pc.and_(pc.greater_equal(t["price"], 5000), pc.greater_equal(t["carat"], 1.0))
            fc = pc.sum(mask).as_py()
            grp = t.group_by("cut").aggregate([("price", "count"), ("price", "sum")])
            top_idx = pc.top_k_unstable(t["price"], k=10)
            jn = t.join(t_dim, keys="cut", join_type="inner")
            st_mean = pc.mean(t["price"]).as_py()
            st_std = pc.stddev(t["price"]).as_py()
            return (fc, grp.num_rows, top_idx.to_pylist(), jn.num_rows, round(st_mean, 4), round(st_std, 4))

        pq_med, pq_min, _, pq_out = timed_median_ms(run_pq, warmup=1, repeats=5)
        engines["pyarrow_parquet_zstd"] = {
            "build_ms": round(pq_build_ms, 2),
            "storage_bytes": pq_sz,
            "overhead_pct_vs_raw": round((pq_sz / raw_bytes - 1.0) * 100.0, 2),
            "all_queries_ms_med": round(pq_med, 3),
            "all_queries_ms_min": round(pq_min, 3),
            "bytes_read": pq_sz,
            "bytes_decompressed": None,
            "join_rows": pq_out[3],
            "exact_match": pq_out[0] == ref_out["filtered_count"] and pq_out[3] == ref_out["rows"] and pq_out[4] == ref_out["mean_price"],
        }
    except Exception as e:
        engines["pyarrow_parquet_zstd"] = {"available": False, "error": str(e)}

    if prism_bin and prism_bin.exists():
        out = subprocess.check_output([str(prism_bin), "tables", str(csv_path), str(work / "prism_tbl")], text=True)
        engines["prism_search_compute"] = json.loads(out)

    return {
        "dataset": "seaborn_diamonds.csv",
        "raw_bytes": raw_bytes,
        "reference": ref_out,
        "engines": engines,
    }


# ---------------------------------------------------------------------------
# Workload C: 15-commit multi-revision Vault search vs git
# ---------------------------------------------------------------------------


def bench_vault15_workload(manifest: dict, prism_bin: Path | None) -> dict:
    v15 = manifest["vault15"]
    git_work = Path(v15["git_work"])
    git_dir = git_work / ".git"
    commits = v15["commits"]
    total_logical = sum(c["logical_bytes"] for c in commits)
    git_bytes = dir_size(git_dir)

    work = WORK_TMP / "vault15_run"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    query_token = "VaultSession"
    # Ground truth across all 15 exported revision directories (raw scan).
    gt_total = 0
    gt_lines = 0
    nb = query_token.encode("utf-8")
    for c in commits:
        rdir = Path(c["dir"])
        for p in rdir.rglob("*"):
            if p.is_file():
                b = p.read_bytes()
                start = 0
                while True:
                    i = b.find(nb, start)
                    if i < 0:
                        break
                    gt_total += 1
                    start = i + 1
                for ln in b.split(b"\n"):
                    if nb in ln:
                        gt_lines += 1

    # Competitor 1: git grep across all 15 commits (no checkout!)
    def run_git_grep_all():
        total = 0
        for c in commits:
            p = subprocess.run(
                ["git", "-C", str(git_work), "grep", "-F", "--count", query_token, c["bench_git_sha"]],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            for ln in p.stdout.splitlines():
                total += int(ln.rsplit(":", 1)[1])
        return total

    t0 = time.perf_counter()
    cold_gg_lines = run_git_grep_all()
    cold_gg_ms = (time.perf_counter() - t0) * 1000.0
    gg_med, gg_min, _, _ = timed_median_ms(run_git_grep_all, warmup=0, repeats=3)

    # Competitor 2: git log -S (pickaxe commit discovery)
    def run_git_log_s():
        out = subprocess.check_output(
            ["git", "-C", str(git_work), "log", "--oneline", "-S", query_token],
            text=True,
        )
        return len([ln for ln in out.splitlines() if ln.strip()])

    ls_med, ls_min, _, ls_commits = timed_median_ms(run_git_log_s, warmup=0, repeats=3)

    # Competitor 3: full checkout (git archive) + rg over all 15 commits
    def run_checkout_rg():
        chk = work / "checkout"
        total = 0
        for c in commits:
            if chk.exists():
                shutil.rmtree(chk)
            chk.mkdir(parents=True)
            proc = subprocess.Popen(
                ["git", "-C", str(git_work), "archive", "--format=tar", c["bench_git_sha"]],
                stdout=subprocess.PIPE,
            )
            subprocess.run(["tar", "-xf", "-", "-C", str(chk)], stdin=proc.stdout, check=True)
            proc.wait()
            p = subprocess.run(
                ["rg", "--no-heading", "--color=never", "-F", "--count-matches", query_token, str(chk)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            for ln in p.stdout.splitlines():
                total += int(ln.rsplit(":", 1)[1])
        return total

    t0 = time.perf_counter()
    chk_cnt = run_checkout_rg()
    chk_ms = (time.perf_counter() - t0) * 1000.0

    engines = {
        "git_grep_15_revs": {
            "storage_bytes_total_git": git_bytes,
            "cold_ms": round(cold_gg_ms, 2),
            "warm_ms_med": round(gg_med, 2),
            "warm_ms_min": round(gg_min, 2),
            "matching_lines": cold_gg_lines,
            "exact_match": cold_gg_lines == gt_lines,
            "note": "git grep --count counts matching lines (compared against ground_truth_lines).",
        },
        "git_log_S_pickaxe": {
            "storage_bytes_total_git": git_bytes,
            "warm_ms_med": round(ls_med, 2),
            "warm_ms_min": round(ls_min, 2),
            "commits_touched": ls_commits,
        },
        "git_checkout_plus_rg_15_revs": {
            "storage_bytes_total_git": git_bytes,
            "cold_ms": round(chk_ms, 2),
            "occurrences": chk_cnt,
            "exact_match": chk_cnt == gt_total,
            "bytes_decompressed": total_logical,
        },
    }

    if prism_bin and prism_bin.exists():
        out = subprocess.check_output(
            [str(prism_bin), "vault15", str(FIXTURE_ROOT / "vault15" / "revisions"), str(work / "prism_vault"), query_token],
            text=True,
        )
        pvs = json.loads(out)
        pvs["exact_match"] = (
            pvs.get("occurrences") == gt_total and pvs.get("matching_lines") == gt_lines
        )
        if "unified_fm" in pvs:
            pvs["unified_fm"]["exact_match"] = pvs["unified_fm"].get("count") == gt_total
        engines["prism_vault_search"] = pvs

    return {
        "commits": len(commits),
        "total_logical_bytes": total_logical,
        "query_token": query_token,
        "ground_truth_occurrences": gt_total,
        "ground_truth_lines": gt_lines,
        "engines": engines,
    }


# ---------------------------------------------------------------------------
# Workload D: Multi-format document bundle
# ---------------------------------------------------------------------------


def bench_docs_workload(manifest: dict, prism_bin: Path | None) -> dict:
    docs_dir = FIXTURE_ROOT / "docs"
    work = WORK_TMP / "docs"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    docs = manifest["docs"]
    total_raw = sum(d["bytes"] for d in docs)
    zst_total = 0
    for d in docs:
        src = docs_dir / d["name"]
        out_z = work / (d["name"] + ".zst")
        subprocess.run(["zstd", "-q", "-3", "-f", str(src), "-o", str(out_z)], check=True)
        zst_total += out_z.stat().st_size

    out = {
        "doc_count": len(docs),
        "total_raw_bytes": total_raw,
        "zstd3_total_bytes": zst_total,
        "docs": docs,
    }
    if prism_bin and prism_bin.exists():
        res = subprocess.check_output([str(prism_bin), "docs", str(docs_dir), str(work / "prism_docs")], text=True)
        out["prism_docs"] = json.loads(res)
    return out


# ---------------------------------------------------------------------------
# Reporting (JSON + CSV + Markdown)
# ---------------------------------------------------------------------------


def write_reports(report: dict, tag: str) -> None:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    json_path = EVIDENCE_DIR / f"search_bench_{tag}.json"
    csv_path = EVIDENCE_DIR / f"search_bench_{tag}.csv"
    md_path = EVIDENCE_DIR / f"scorecard_{tag}.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Compact flat CSV summarizing key measurements.
    rows = []
    txt = report["workloads"]["text"]
    for eng, ed in txt["engines"].items():
        if "queries" in ed:
            for qid, qd in ed["queries"].items():
                if not qd.get("supported", True):
                    continue
                rows.append({
                    "workload": "text",
                    "engine": eng,
                    "metric_or_query": qid,
                    "storage_bytes": ed.get("storage_bytes"),
                    "build_ms": ed.get("index_build_ms"),
                    "warm_ms_med": qd.get("warm_ms_med"),
                    "bytes_read": qd.get("bytes_read"),
                    "bytes_decompressed": qd.get("bytes_decompressed"),
                    "exact_match": qd.get("exact_match"),
                })
    tbl = report["workloads"]["tables"]
    for eng, ed in tbl["engines"].items():
        if ed.get("available", True):
            rows.append({
                "workload": "tables",
                "engine": eng,
                "metric_or_query": "filter+groupby+orderby+join+stats",
                "storage_bytes": ed.get("storage_bytes"),
                "build_ms": ed.get("build_ms"),
                "warm_ms_med": ed.get("all_queries_ms_med"),
                "bytes_read": ed.get("bytes_read"),
                "bytes_decompressed": ed.get("bytes_decompressed"),
                "exact_match": ed.get("exact_match"),
            })
    v15 = report["workloads"]["vault15"]
    for eng, ed in v15["engines"].items():
        rows.append({
            "workload": "vault15",
            "engine": eng,
            "metric_or_query": v15["query_token"],
            "storage_bytes": ed.get("storage_bytes_total_git") or ed.get("total_storage_bytes"),
            "build_ms": ed.get("index_build_ms"),
            "warm_ms_med": ed.get("warm_ms_med"),
            "bytes_read": ed.get("bytes_read"),
            "bytes_decompressed": ed.get("bytes_decompressed"),
            "exact_match": ed.get("exact_match"),
        })

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["workload", "engine", "metric_or_query", "storage_bytes", "build_ms", "warm_ms_med", "bytes_read", "bytes_decompressed", "exact_match"],
        )
        w.writeheader()
        w.writerows(rows)

    env = report["environment"]
    md = [
        f"# Prism Search Scientific Benchmark Scorecard (`{tag}`)",
        "",
        f"- **Timestamp:** `{env['timestamp_utc']}`",
        f"- **Git HEAD:** `{env['git_head']}`",
        f"- **Host:** `{env['platform']}` (`{env['cpu_count']}` CPUs, load `{env['load_avg_1m_5m_15m']}`)",
        f"- **Status:** `{report['run_mode']}`",
        "",
        "## Competitor Availability Audit (Never Faked)",
        "",
        "| Tool / Package | Status | Version / Path |",
        "| --- | --- | --- |",
    ]
    for k, v in env["tools"].items():
        md.append(f"| `{k}` | {'INSTALLED' if v else 'MISSING'} | `{v or 'not installed'}` |")
    for k, v in env["python_packages"].items():
        md.append(f"| `python:{k}` | {'INSTALLED' if v else 'MISSING'} | `{v or 'not installed'}` |")
    md.append(f"| `sqlite3 FTS5` | {'INSTALLED' if env['sqlite3_fts5'] else 'MISSING'} | `sqlite {env['python_sqlite3']}` |")

    md += [
        "",
        "## Workload A — Full-Text Search (18.71 MB Text/Code/HTML/Logs)",
        "",
        "| Engine | Build ms | Storage Bytes | vs Raw % | Rare Exact ms | Phrase ms | Regex ms | Bytes Decomp (rare) | Exact |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for eng, ed in txt["engines"].items():
        qs = ed.get("queries", {})
        rare = qs.get("exact_rare", {})
        phr = qs.get("phrase", {})
        rx = qs.get("regex", {})
        md.append(
            f"| `{eng}` | {ed.get('index_build_ms', '—')} | {ed.get('storage_bytes', '—'):,} | {ed.get('overhead_pct_vs_raw', '—')}% | "
            f"{rare.get('warm_ms_med', '—')} | {phr.get('warm_ms_med', '—')} | {rx.get('warm_ms_med', '—')} | "
            f"{rare.get('bytes_decompressed', '—')} | {rare.get('exact_match', 'n/a')} |"
        )

    md += [
        "",
        "## Workload B — Tabular Computation (`seaborn_diamonds.csv`, 2.6 MB)",
        "",
        "| Engine | Build ms | Storage Bytes | All Queries Med ms | Join Rows | Exact |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for eng, ed in tbl["engines"].items():
        if not ed.get("available", True):
            continue
        jr = ed.get("join_rows", "—")
        md.append(
            f"| `{eng}` | {ed.get('build_ms', '—')} | {ed.get('storage_bytes', '—'):,} | {ed.get('all_queries_ms_med', '—')} | {jr} | {ed.get('exact_match', '—')} |"
        )
        if eng == "prism_search_compute" and ed.get("all_queries_streaming_ms_med") is not None:
            md.append(
                f"| `prism_search_compute (hash_join_agg)` | {ed.get('build_ms', '—')} | {ed.get('storage_bytes', '—'):,} | {ed.get('all_queries_streaming_ms_med')} (join `{ed.get('join_agg_only_ms_med')}` ms) | {ed.get('join_agg_rows', '—')} | {ed.get('exact_match', '—')} |"
            )
    md += [
        "",
        "*(Join parity disclosure: `hash_join` materializes all 53,940 joined `Vec<Vec<Vec<u8>>>` rows; `hash_join_agg` streams directly over dictionary IDs into `GROUP BY t.tier, count(*)` with zero row materialization, matching SQLite3's aggregation while PyArrow retains columnar Arrow buffers.)*",
    ]

    md += [
        "",
        "## Workload C — 15-Commit Multi-Revision Vault Search (51.89 MB Logical)",
        "",
        "| Engine | Total Storage Bytes | Cold ms | Warm Med ms | Bytes Decomp | Exact |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for eng, ed in v15["engines"].items():
        sb = ed.get("storage_bytes_total_git") or ed.get("total_storage_bytes") or 0
        md.append(
            f"| `{eng}` | {sb:,} | {ed.get('cold_ms', '—')} | {ed.get('warm_ms_med', '—')} | {ed.get('bytes_decompressed', '—')} | {ed.get('exact_match', 'n/a')} |"
        )

    ps = txt["engines"].get("prism_search")
    if ps:
        ob = ps.get("overhead_breakdown", {})
        v7s = ps.get("v7_l3_inproc_scan", {})
        gs = ps.get("grammar_search_moby", {})
        loc = ps.get("locate_plus_snippet_rare", {})
        rare_ms = ps["queries"]["exact_rare"]["warm_ms_med"]
        spd = (v7s["rare_warm_ms_med"] / rare_ms) if rare_ms > 0 else 0.0
        md += [
            "",
            "### Prism Search Breakdown (`PSFM\\x01` + `PSGS\\x01` + in-process `v7:l3` scan)",
            "",
            f"- `PSFM\\x01` total: `{ps['storage_bytes']:,} B` (`bwt_payload={ps['bwt_payload_bytes']:,} B`, `index_overhead={ps['index_overhead_bytes']:,} B` = **`{ps['index_overhead_pct_vs_bwt']}%`** vs BWT payload; `occ={ob.get('chunk_occ',0):,}`, `crc={ob.get('chunk_crc',0):,}`, `super_occ={ob.get('super_occ',0):,}`, `dir={ob.get('chunk_dir',0):,}`, `sa_inv={ob.get('sa_inv',0):,}`, `hdr={ob.get('headers',0):,}`).",
            f"- `PSFM\\x01` byte-exact recovery: `{ps['recovery_sha256_ok']}`; `exact_rare` `count` = `{rare_ms:.4f} ms` (`bytes_read={ps['queries']['exact_rare']['bytes_read']:,}`, `bytes_decompressed={ps['queries']['exact_rare']['bytes_decompressed']}` doc bytes, `bwt_chunks_skipped={ps['queries']['exact_rare']['bwt_chunks_skipped']}`, `bwt_chunks_decoded={ps['queries']['exact_rare']['bwt_chunks_decoded']}`, `crc_checks={ps['queries']['exact_rare']['crc_checks']}`), vs in-process `v7:l3` decompress+scan `{v7s['rare_warm_ms_med']:.3f} ms` (**`{spd:.1f}×` selective speedup**, `v7_l3={v7s['storage_bytes']:,} B`).",
            f"  *(Honesty note: `count()` reconstructs 0 original document bytes while still decoding the targeted 16 KiB BWT mini-blocks required by FM-index `Occ` queries — both `bwt_chunks_decoded` and `bytes_read` are reported above.)*",
            f"- `PSFM\\x01` `locate`+`snippet` (`exact_rare`): `{loc.get('warm_ms_med',0):.4f} ms`, `bytes_read={loc.get('bytes_read',0):,}`, `bytes_decompressed={loc.get('bytes_decompressed',0):,}`, `bwt_chunks_skipped={loc.get('bwt_chunks_skipped',0)}`, `bwt_chunks_decoded={loc.get('bwt_chunks_decoded',0)}`, `crc_checks={loc.get('crc_checks',0)}`.",
            f"- `PSGS\\x01` Grammar Search (`{gs.get('file','')}`): `{gs.get('storage_bytes',0):,} B` vs `{gs.get('raw_bytes',0):,} B` raw, `build={gs.get('build_ms',0):.2f} ms`, `query={gs.get('query_ms',0):.3f} ms`, `rules={gs.get('rules',0)}`, `bytes_expanded={gs.get('bytes_expanded',0):,}`, `exact={gs.get('exact_match')}`, `recovery={gs.get('recovery_ok')}`.",
        ]

    pvs = v15["engines"].get("prism_vault_search")
    if pvs:
        ufm = pvs.get("unified_fm", {})
        md += [
            "",
            "### Prism Vault Search Detail (`PVSI\\x01` + `UnifiedFmIndex`)",
            "",
            f"- `SidecarTrigram`: vault=`{pvs['vault_only_bytes']:,} B`, search=`{pvs['search_index_bytes']:,} B` (`+{pvs['search_overhead_pct_of_vault']}%` of vault, `{pvs['search_overhead_pct_of_logical']}%` of logical), `unique_chunks={pvs['unique_chunks']}`, `unique_file_versions={pvs['unique_file_versions']}`, `seams={pvs['unique_seams']}`, `bytes_decompressed={pvs['bytes_decompressed']:,} / {pvs['logical_bytes_in_scope']:,} B`, `symbol_history={pvs['symbol_history_ms']:.3f} ms` (`{pvs['symbol_history_events']}` events), `inc_1file`: buffered `{pvs['inc_1file_buffered_ms']:.3f} ms` / hinted `{pvs['inc_1file_hinted_ms']:.3f} ms` / fullfsync `{pvs['inc_1file_fullfsync_ms']:.3f} ms`.",
            f"- `UnifiedFmIndex`: pvsi=`{ufm.get('pvsi_bytes',0):,} B`, fm_store=`{ufm.get('fm_store_bytes',0):,} B`, `count_exact`=`{ufm.get('count',0)}` (exact=`{ufm.get('exact_match')}`), `warm_count_ms_med={ufm.get('warm_count_ms_med',0):.3f} ms`, **`bytes_decompressed={ufm.get('bytes_decompressed',0)}`** (`chunks_decompressed={ufm.get('chunks_decompressed',0)}`).",
        ]

    docs = report["workloads"].get("docs", {})
    pdocs = docs.get("prism_docs")
    if pdocs:
        md += [
            "",
            "## Workload D — Multi-Format Documents (`PSDC\\x01`)",
            "",
            f"- Total: `{pdocs['raw_total_bytes']:,} B` raw, `{docs['zstd3_total_bytes']:,} B` `zstd:3`, **`{pdocs['psdc_total_bytes']:,} B`** `PSDC\\x01` (`all_roundtrip_ok={pdocs['all_roundtrip_ok']}`)",
            "",
            "| Document | Format | Raw Bytes | PSDC Bytes | Pack ms | Spans | Marker Found | Roundtrip |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
        for d in pdocs["docs"]:
            md.append(
                f"| `{d['name']}` | `{d['format']}` | {d['raw_bytes']:,} | {d['psdc_bytes']:,} | {d['pack_ms']} | {d['spans']} | {d['marker_found']} | {d['roundtrip_ok']} |"
            )

    inc600 = report.get("inc600")
    if inc600:
        md += [
            "",
            "## 600-File Incremental 1-File Search Sync",
            "",
            f"- `VaultSearchSession::sync_changed_at` (`Buffered`, resident WAL + passed `SnapshotId`): **`{inc600.get('session_at_buffered_ms_med', '—')} ms` med** (`min {inc600.get('session_at_buffered_ms_min', '—')} ms`, batch `flush()={inc600.get('session_flush_ms', '—')} ms`)",
            f"- `VaultSearchSession::sync_changed` (`Buffered`, re-reads `HEAD` post-rename APFS): `{inc600.get('session_buffered_ms_med', '—')} ms` med (`min {inc600.get('session_buffered_ms_min', '—')} ms`)",
            f"- `VaultSearchIndex::sync` (`Buffered`, derived WAL + manifest reload): `{inc600['buffered_ms_med']} ms` med (`min {inc600['buffered_ms_min']} ms`)",
            f"- `VaultSearchIndex::sync` (`Buffered + changed_bytes hint`): `{inc600['hinted_ms_med']} ms` med (`min {inc600['hinted_ms_min']} ms`)",
            f"- `VaultSearchIndex::sync` (`FullFsync`, macOS `F_FULLFSYNC` barrier): `{inc600['fullfsync_ms_med']} ms` med (`min {inc600['fullfsync_ms_min']} ms`)",
        ]

    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {json_path}\nWrote {csv_path}\nWrote {md_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="directional", help="Output filename tag")
    ap.add_argument("--run-mode", default="directional (run uncontended on quiet CPU for official numbers)")
    ap.add_argument("--prism-bin", type=Path, default=None, help="Optional compiled Rust prism_search_bench binary")
    args = ap.parse_args()

    manifest_path = FIXTURE_ROOT / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Missing fixtures at {manifest_path}; run build_fixtures.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    inc600_res = None
    if args.prism_bin and args.prism_bin.exists():
        inc_out = subprocess.check_output(
            [str(args.prism_bin), "inc600", str(WORK_TMP / "inc600_bench")], text=True
        )
        inc600_res = json.loads(inc_out)

    report = {
        "run_mode": args.run_mode,
        "environment": audit_environment(),
        "workloads": {
            "text": bench_text_workload(manifest, args.prism_bin),
            "tables": bench_tables_workload(manifest, args.prism_bin),
            "vault15": bench_vault15_workload(manifest, args.prism_bin),
            "docs": bench_docs_workload(manifest, args.prism_bin),
        },
        "inc600": inc600_res,
    }
    write_reports(report, args.tag)


if __name__ == "__main__":
    main()
