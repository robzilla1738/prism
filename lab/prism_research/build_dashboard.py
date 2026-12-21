#!/usr/bin/env python3
"""Build a standalone zero-dependency raw-evidence HTML dashboard for Prism.

Reads ONLY committed raw CSV/JSON/MD evidence under lab/realworld/v7_bench/evidence/
and lab/realworld/search_bench/evidence/ (zero hardcoded performance numbers,
zero external CDNs, zero raw holdout data access).
Outputs bindings/dashboard/index.html.
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EVID = REPO_ROOT / "lab" / "realworld" / "v7_bench" / "evidence"
SEARCH_EVID = REPO_ROOT / "lab" / "realworld" / "search_bench" / "evidence"
OUT_HTML = REPO_ROOT / "bindings" / "dashboard" / "index.html"


def read_json(rel: str, manifest: list[str], root: pathlib.Path = EVID) -> dict[str, Any]:
    p = root / rel
    manifest.append(str(p.relative_to(REPO_ROOT)))
    return json.loads(p.read_text())


def read_csv_rows(rel: str, manifest: list[str]) -> list[dict[str, str]]:
    p = EVID / rel
    manifest.append(str(p.relative_to(REPO_ROOT)))
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def compact_csv(rows: list[dict[str, str]], codecs: set[str]) -> list[dict[str, Any]]:
    by_file: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r["codec"] not in codecs:
            continue
        item = by_file.setdefault(
            r["file"],
            {
                "f": r["file"],
                "c": r["category"],
                "r": int(r["raw_bytes"]),
                "m": {},
            },
        )
        item["m"][r["codec"]] = [
            int(r["out_bytes"]),
            round(float(r["enc_mbs"]), 2),
            round(float(r["dec_mbs"]), 2),
            r["roundtrip_ok"].lower() == "true",
            round(float(r.get("dec_bw_pct", "0") or 0), 2),
        ]
    return list(by_file.values())


def parse_vault_latency_matrix(rel: str, manifest: list[str]) -> list[dict[str, str]]:
    p = EVID / rel
    manifest.append(str(p.relative_to(REPO_ROOT)))
    rows: list[dict[str, str]] = []
    in_section = False
    for line in p.read_text().splitlines():
        if line.startswith("## 2."):
            in_section = True
            continue
        if in_section and line.startswith("## "):
            break
        if not in_section or not line.startswith("|"):
            continue
        if "---" in line or "Path / Durability" in line:
            continue
        parts = [c.strip().strip("*") for c in line.strip().strip("|").split("|")]
        if len(parts) >= 4:
            rows.append({
                "path": parts[0].replace("`", ""),
                "median": parts[1],
                "min": parts[2],
                "samples": parts[3].strip("`"),
            })
    return rows


def load_cross_arch(manifest: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for phase_name, commit, rel_dir in (
        ("Phase 7", "f188785", "phase7/cross_arch"),
        ("Phase 8", "b1837e7", "phase8/cross_arch"),
        ("Phase 9", "8928447", "phase9/cross_arch"),
        ("Phase 10", "cf63f4a", "phase10/cross_arch"),
    ):
        base = EVID / rel_dir
        if not base.exists():
            continue
        for runner in sorted(d for d in base.iterdir() if d.is_dir()):
            env_file = runner / "environment.txt"
            cpu = runner.name
            if env_file.exists():
                manifest.append(str(env_file.relative_to(REPO_ROOT)))
                for line in env_file.read_text().splitlines():
                    low = line.lower()
                    if low.startswith("model name:") or low.startswith("cpu_model=") or low.startswith("model_name="):
                        cpu = line.split(":", 1)[-1].split("=", 1)[-1].strip()
                        break
            nt_csv = runner / "dev_fast_nontable.csv"
            if not nt_csv.exists():
                continue
            rows = read_csv_rows(str(nt_csv.relative_to(EVID)), manifest)
            v7_rows = [r for r in rows if r["codec"] == "v7:auto"]
            z3_rows = [r for r in rows if r["codec"] == "zstd:3"]
            if not v7_rows or not z3_rows:
                continue
            v7_raw = sum(int(r["raw_bytes"]) for r in v7_rows)
            v7_out = sum(int(r["out_bytes"]) for r in v7_rows)
            z3_out = sum(int(r["out_bytes"]) for r in z3_rows)
            v7_enc_t = sum(int(r["raw_bytes"]) / max(1e-6, float(r["enc_mbs"])) for r in v7_rows)
            v7_dec_t = sum(int(r["raw_bytes"]) / max(1e-6, float(r["dec_mbs"])) for r in v7_rows)
            z3_dec_t = sum(int(r["raw_bytes"]) / max(1e-6, float(r["dec_mbs"])) for r in z3_rows)
            out.append({
                "phase": phase_name,
                "commit": commit,
                "runner": runner.name,
                "cpu": cpu,
                "v7_bytes": v7_out,
                "z3_bytes": z3_out,
                "raw_bytes": v7_raw,
                "v7_enc_agg": round(v7_raw / max(1e-6, v7_enc_t), 1),
                "v7_dec_agg": round(v7_raw / max(1e-6, v7_dec_t), 1),
                "z3_dec_agg": round(v7_raw / max(1e-6, z3_dec_t), 1),
            })
    return out


def build_payload() -> dict[str, Any]:
    manifest: list[str] = []
    frontier = read_json("phase8/frontier_baseline.json", manifest)
    h3_audit = read_json("phase8/holdout_v3/holdout_v3_audit.json", manifest)
    h4_audit = read_json("phase9/holdout_v4/holdout_v4_audit.json", manifest)
    h5_audit = read_json("phase10/holdout_v5/holdout_v5_audit.json", manifest)
    vault_p10 = read_json("phase10/vault/vault_bench_p10b.json", manifest)
    vault_latency = parse_vault_latency_matrix("phase10/vault/scorecard.md", manifest)
    search_raw = read_json("search_bench_uncontended_p10b.json", manifest, root=SEARCH_EVID)

    h3_fast_raw = read_csv_rows("phase8/holdout_v3/fast_holdout_v3.csv", manifest)
    h3_ultra_raw = read_csv_rows("phase8/holdout_v3/ultra_holdout_v3.csv", manifest)
    h4_fast_raw = read_csv_rows("phase9/holdout_v4/fast_holdout_v4.csv", manifest)
    h4_ultra_raw = read_csv_rows("phase9/holdout_v4/ultra_holdout_v4.csv", manifest)
    h5_fast_raw = read_csv_rows("phase10/holdout_v5/fast_holdout_v5.csv", manifest)
    h5_ultra_raw = read_csv_rows("phase10/holdout_v5/ultra_holdout_v5.csv", manifest)
    h5_csprng_raw = read_csv_rows("phase10/holdout_v5/csprng_control.csv", manifest)
    h5_bw_meta = read_json("phase10/holdout_v5/fast_h5_le4m.json", manifest)

    fast_codecs = {"v7:auto", "zstd:3", "lzfse:1", "lz4:1"}
    ultra_codecs = {"v7:l8", "v7:ultra", "v7:l10", "br:11", "zstd:19", "zstd:22"}

    h1_fast = frontier["holdout_v1"]["fast"]["v7_auto_vs_zstd3"]
    h2_fast = frontier["holdout_v2"]["fast"]["v7_auto_vs_zstd3"]
    h3_fast_sum = h3_audit["fast_v7_auto_vs_zstd3"]
    h4_fast_sum = h4_audit["fast_all227_vs_zstd3"]
    h5_fast_sum = h5_audit["fast_all230_vs_zstd3"]

    h5_all_rows = h5_fast_raw + h5_ultra_raw + h5_csprng_raw
    h5_rt_ok = sum(1 for r in h5_all_rows if r["roundtrip_ok"].lower() == "true")

    unseen_traj = [
        {
            "label": "h1 (P5, 92ee1ec)",
            "n": h1_fast["n_total"],
            "smaller": h1_fast["wins"]["smaller"],
            "joint": h1_fast["wins"]["strict_joint"],
            "size_delta_pct": h1_fast["byte_weighted"]["size_delta_pct"],
            "enc_x": round(h1_fast["byte_weighted"]["cand_enc_mbs"] / max(1e-6, h1_fast["byte_weighted"]["base_enc_mbs"]), 2),
            "dec_x": round(h1_fast["byte_weighted"]["cand_dec_mbs"] / max(1e-6, h1_fast["byte_weighted"]["base_dec_mbs"]), 2),
        },
        {
            "label": "h2 (P7, bcc4d33)",
            "n": h2_fast["n_total"],
            "smaller": h2_fast["wins"]["smaller"],
            "joint": h2_fast["wins"]["strict_joint"],
            "size_delta_pct": h2_fast["byte_weighted"]["size_delta_pct"],
            "enc_x": round(h2_fast["byte_weighted"]["cand_enc_mbs"] / max(1e-6, h2_fast["byte_weighted"]["base_enc_mbs"]), 2),
            "dec_x": round(h2_fast["byte_weighted"]["cand_dec_mbs"] / max(1e-6, h2_fast["byte_weighted"]["base_dec_mbs"]), 2),
        },
        {
            "label": "h3 (P8, b1837e7)",
            "n": h3_fast_sum["n_total"],
            "smaller": h3_fast_sum["wins"]["smaller"],
            "joint": h3_fast_sum["wins"]["strict_joint"],
            "size_delta_pct": h3_fast_sum["byte_weighted"]["size_delta_pct"],
            "enc_x": round(h3_fast_sum["byte_weighted"]["cand_enc_mbs"] / max(1e-6, h3_fast_sum["byte_weighted"]["base_enc_mbs"]), 2),
            "dec_x": round(h3_fast_sum["byte_weighted"]["cand_dec_mbs"] / max(1e-6, h3_fast_sum["byte_weighted"]["base_dec_mbs"]), 2),
        },
        {
            "label": "h4 (P9, 8928447)",
            "n": h4_fast_sum["n"],
            "smaller": h4_fast_sum["sm"],
            "joint": h4_fast_sum["j"],
            "size_delta_pct": round(h4_fast_sum["pct"], 2),
            "enc_x": round(h4_fast_sum["a_enc"] / max(1e-6, h4_fast_sum["b_enc"]), 2),
            "dec_x": round(h4_fast_sum["a_dec"] / max(1e-6, h4_fast_sum["b_dec"]), 2),
        },
        {
            "label": "h5 (P10, cf63f4a)",
            "n": h5_fast_sum["n"],
            "smaller": h5_fast_sum["sm"],
            "joint": h5_fast_sum["j"],
            "size_delta_pct": round(h5_fast_sum["pct"], 2),
            "enc_x": round(h5_fast_sum["a_enc"] / max(1e-6, h5_fast_sum["b_enc"]), 2),
            "dec_x": round(h5_fast_sum["a_dec"] / max(1e-6, h5_fast_sum["b_dec"]), 2),
        },
    ]

    csprng = [
        {
            "codec": r["codec"],
            "out": int(r["out_bytes"]),
            "raw": int(r["raw_bytes"]),
            "enc_mbs": float(r["enc_mbs"]),
            "dec_mbs": float(r["dec_mbs"]),
            "dec_bw_pct": float(r.get("dec_bw_pct", "0") or 0),
        }
        for r in h5_csprng_raw
    ]

    w = search_raw["workloads"]
    missing_tools = [k for k, v in search_raw["environment"]["tools"].items() if v is None]
    missing_py = [k for k, v in search_raw["environment"]["python_packages"].items() if v is None]
    search_payload = {
        "run_mode": search_raw["run_mode"],
        "git_head": search_raw["environment"]["git_head"],
        "timestamp_utc": search_raw["environment"]["timestamp_utc"],
        "missing_tools": missing_tools,
        "missing_py": missing_py,
        "text": {
            "corpus_files": w["text"]["corpus_files"],
            "corpus_raw_bytes": w["text"]["corpus_raw_bytes"],
            "engines": w["text"]["engines"],
        },
        "tables": {
            "dataset": w["tables"]["dataset"],
            "raw_bytes": w["tables"]["raw_bytes"],
            "engines": w["tables"]["engines"],
        },
        "vault15": {
            "commits": w["vault15"]["commits"],
            "total_logical_bytes": w["vault15"]["total_logical_bytes"],
            "query_token": w["vault15"]["query_token"],
            "engines": w["vault15"]["engines"],
        },
        "docs": {
            "doc_count": w["docs"]["doc_count"],
            "total_raw_bytes": w["docs"]["total_raw_bytes"],
            "zstd3_total_bytes": w["docs"]["zstd3_total_bytes"],
            "prism_docs": w["docs"]["prism_docs"],
        },
        "inc600": search_raw["inc600"],
    }

    h3_fast_compact = compact_csv(h3_fast_raw, fast_codecs)
    h3_raw_sum = sum(r["r"] for r in h3_fast_compact)
    h3_cats = len({r["c"] for r in h3_fast_compact})
    h4_fast_compact = compact_csv(h4_fast_raw, fast_codecs)
    h5_fast_compact = compact_csv(h5_fast_raw, fast_codecs)

    cross_arch = load_cross_arch(manifest)
    return {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_commit": h5_audit["frozen_commit"],
        "frozen_tag": h5_audit["frozen_tag"],
        "breakthrough_level": "Level 1 — Competitive",
        "source_manifest": sorted(set(manifest)),
        "unseen_trajectory": unseen_traj,
        "h5_summary": {
            "fast_vs_z3": h5_audit["fast_all230_vs_zstd3"],
            "fast_ex_largest_vs_z3": h5_audit["fast_ex_largest_vs_zstd3"],
            "fast_ex_ml_vs_z3": h5_audit["fast_ex_ml_vs_zstd3"],
            "fast_vs_lzfse1": h5_audit["fast_vs_lzfse1"],
            "dense_l10_vs_br11": h5_audit["dense_l10_vs_br11"],
            "dense_l10_ex_audio_vs_br11": h5_audit["dense_l10_ex_audio_vs_br11"],
            "dense_ultra_vs_br11": h5_audit["dense_all166_vs_br11"],
            "dense_l8_vs_br11": h5_audit["dense_l8_all166_vs_br11"],
            "failures": h5_audit["failures"],
            "roundtrip_ok": h5_rt_ok,
            "roundtrip_total": len(h5_all_rows),
        },
        "datasets": {
            "h5": {
                "label": f"Sealed holdout-v5 ({h5_audit['frozen_commit'][:7]}, {h5_fast_sum['raw'] / (1024**3):.3f} GiB, {h5_fast_sum['n']} files, {h5_fast_sum['cats']} cats, {len(h5_audit['failures'])} failures)",
                "fast": h5_fast_compact,
                "ultra": compact_csv(h5_ultra_raw, ultra_codecs),
            },
            "h4": {
                "label": f"holdout-v4 ({h4_audit['frozen_commit'][:7]}, {h4_fast_sum['raw'] / (1024**3):.3f} GiB, {h4_fast_sum['n']} files, {h4_fast_sum['cats']} cats, {len(h4_audit['failures'])} failures)",
                "fast": h4_fast_compact,
                "ultra": compact_csv(h4_ultra_raw, ultra_codecs),
            },
            "h3": {
                "label": f"holdout-v3 ({h3_audit['frozen_commit'][:7]}, {h3_raw_sum / (1024**3):.3f} GiB, {len(h3_fast_compact)} files, {h3_cats} cats, {len(h3_audit['failures'])} failures)",
                "fast": h3_fast_compact,
                "ultra": compact_csv(h3_ultra_raw, ultra_codecs),
            },
        },
        "bw_probe": h5_bw_meta.get("bw_ceiling") or {},
        "csprng": csprng,
        "cross_arch": cross_arch,
        "vault": {
            "commits": vault_p10["commits"],
            "machine": vault_p10["machine"],
            "total_logical_bytes": vault_p10["total_logical_bytes"],
            "total_changed_bytes": vault_p10["total_changed_bytes"],
            "results": vault_p10["results"],
            "latency_matrix": vault_latency,
        },
        "search": search_payload,
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prism — Raw-Evidence Compression Dashboard</title>
<style>
  :root {
    --bg: #f6f8fa;
    --surface: #ffffff;
    --surface-hover: #f0f4f8;
    --text: #111827;
    --muted: #526071;
    --line: #dfe5ec;
    --accent: #0071e8;
    --accent-soft: #e6f2ff;
    --win: #15803d;
    --loss: #b91c1c;
    --neutral-bar: #94a3b8;
    --radius: 8px;
    --radius-sm: 6px;
    --font: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  [data-theme="dark"] {
    --bg: #0d1117;
    --surface: #151b23;
    --surface-hover: #1c2430;
    --text: #e6edf3;
    --muted: #8b949e;
    --line: #28303b;
    --accent: #2b95ff;
    --accent-soft: #10253d;
    --win: #34d399;
    --loss: #f87171;
    --neutral-bar: #64748b;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: var(--font); font-size: 14px; line-height: 1.45; }
  .shell { max-width: 1240px; margin: 0 auto; padding: 20px 16px 48px; }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; padding-bottom: 16px; border-bottom: 1px solid var(--line); }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand-mark { width: 28px; height: 28px; border-radius: var(--radius-sm); background: var(--accent); color: #fff; display: grid; place-items: center; font-weight: 700; font-size: 13px; letter-spacing: -0.02em; }
  h1 { margin: 0; font-size: 18px; font-weight: 650; letter-spacing: -0.015em; }
  .sub { color: var(--muted); font-size: 12px; margin-top: 2px; font-family: var(--mono); }
  .toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .ctrl {
    height: 32px; padding: 0 10px; border-radius: var(--radius-sm);
    border: 1px solid var(--line); background: var(--surface); color: var(--text);
    font-family: var(--font); font-size: 13px; line-height: 30px; display: inline-flex; align-items: center; gap: 6px;
  }
  button.ctrl { cursor: pointer; font-weight: 500; }
  button.ctrl:hover, select.ctrl:hover { background: var(--surface-hover); }
  button.ctrl:focus-visible, select.ctrl:focus-visible, input.ctrl:focus-visible, [role="tab"]:focus-visible {
    outline: 2px solid var(--accent); outline-offset: 2px;
  }
  .badge { display: inline-flex; align-items: center; height: 24px; padding: 0 8px; border-radius: 999px; background: var(--accent-soft); color: var(--accent); font-size: 12px; font-weight: 600; }
  nav[role="tablist"] { display: flex; gap: 4px; overflow-x: auto; padding: 12px 0 0; border-bottom: 1px solid var(--line); margin-bottom: 20px; }
  [role="tab"] {
    height: 34px; padding: 0 12px; border: 0; border-bottom: 2px solid transparent;
    background: transparent; color: var(--muted); font-family: var(--font); font-size: 13px; font-weight: 550;
    cursor: pointer; white-space: nowrap;
  }
  [role="tab"][aria-selected="true"] { color: var(--text); border-bottom-color: var(--accent); }
  [role="tab"]:hover { color: var(--text); }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 20px; }
  .card { background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius); padding: 16px; }
  .kpi-label { font-size: 12px; color: var(--muted); font-weight: 500; }
  .kpi-val { font-size: 24px; font-weight: 700; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; margin-top: 4px; }
  .kpi-note { font-size: 12px; color: var(--muted); margin-top: 4px; font-variant-numeric: tabular-nums; }
  .win { color: var(--win); font-weight: 600; }
  .loss { color: var(--loss); font-weight: 600; }
  .panel-title { font-size: 14px; font-weight: 650; margin: 0 0 12px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }
  .table-wrap { width: 100%; overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 13px; }
  th { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line); color: var(--muted); font-weight: 600; font-size: 12px; white-space: nowrap; }
  th.num, td.num { text-align: right; }
  td { padding: 8px 10px; white-space: nowrap; }
  tbody tr:hover { background: var(--surface-hover); }
  .mono { font-family: var(--mono); font-size: 12px; }
  .section-gap { display: grid; gap: 16px; }
  .bar-row { display: grid; grid-template-columns: 170px 1fr 180px; align-items: center; gap: 10px; padding: 5px 0; font-variant-numeric: tabular-nums; }
  .bar-track { height: 14px; background: var(--bg); border-radius: 4px; position: relative; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 4px; }
  .zero-line { position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: var(--muted); opacity: 0.5; }
  .hidden { display: none; }
  .manifest-list { margin: 0; padding-left: 18px; columns: 2; column-gap: 24px; }
  footer { margin-top: 28px; padding-top: 14px; border-top: 1px solid var(--line); font-size: 12px; color: var(--muted); }
  @media (max-width: 720px) {
    .bar-row { grid-template-columns: 120px 1fr 100px; font-size: 12px; }
    .kpi-val { font-size: 20px; }
    .manifest-list { columns: 1; }
  }
  @media (prefers-reduced-motion: reduce) {
    * { transition: none !important; animation: none !important; }
  }
</style>
</head>
<body>
<div class="shell">
  <header>
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">P10</div>
      <div>
        <h1>Prism Raw-Evidence Benchmark Dashboard</h1>
        <div class="sub" id="meta-line">loading…</div>
      </div>
    </div>
    <div class="toolbar">
      <span class="badge" id="level-badge">Level 1 — Competitive</span>
      <button type="button" class="ctrl" id="theme-btn" aria-label="Toggle color theme">Theme</button>
    </div>
  </header>

  <nav role="tablist" aria-label="Dashboard sections">
    <button type="button" role="tab" aria-selected="true" data-tab="overview">Overview</button>
    <button type="button" role="tab" aria-selected="false" data-tab="holdout">Holdouts (v5 / v4 / v3)</button>
    <button type="button" role="tab" aria-selected="false" data-tab="files">File Explorer</button>
    <button type="button" role="tab" aria-selected="false" data-tab="crossarch">Cross-Arch CI</button>
    <button type="button" role="tab" aria-selected="false" data-tab="bw">Bandwidth Ceilings</button>
    <button type="button" role="tab" aria-selected="false" data-tab="vault">Prism Vault</button>
    <button type="button" role="tab" aria-selected="false" data-tab="search">Prism Search</button>
  </nav>

  <main id="panel-overview" role="tabpanel" class="section-gap">
    <div class="kpi-grid" id="overview-kpis"></div>
    <div class="card">
      <h2 class="panel-title">Sealed Unseen Holdout Trajectory (Phase 5 → Phase 10, `v7:auto` vs `zstd:3`)</h2>
      <div id="traj-bars"></div>
      <div class="kpi-note" id="overview-note" style="margin-top:10px;"></div>
    </div>
    <div class="card">
      <h2 class="panel-title">Source Evidence Manifest (Committed Raw Files)</h2>
      <div class="table-wrap"><ul id="manifest-list" class="mono manifest-list"></ul></div>
    </div>
  </main>

  <main id="panel-holdout" role="tabpanel" class="section-gap hidden">
    <div class="card">
      <div class="panel-title">
        <span id="ho-title">Sealed holdout-v5</span>
        <div class="toolbar">
          <select class="ctrl" id="ho-ds" aria-label="Holdout corpus">
            <option value="h5">holdout-v5 (P10, 230 files)</option>
            <option value="h4">holdout-v4 (P9, 227 files)</option>
            <option value="h3">holdout-v3 (P8, 207 files)</option>
          </select>
          <select class="ctrl" id="ho-mode" aria-label="Comparison preset">
            <option value="auto_z3">v7:auto vs zstd:3</option>
            <option value="auto_lzfse">v7:auto vs lzfse:1</option>
            <option value="l10_br11">v7:l10 vs br:11 (&lt;=8 MiB)</option>
            <option value="ultra_br11">v7:ultra vs br:11 (&lt;=8 MiB)</option>
            <option value="l8_br11">v7:l8 vs br:11 (&lt;=8 MiB)</option>
            <option value="ultra_z22">v7:ultra vs zstd:22 (&lt;=8 MiB)</option>
          </select>
          <select class="ctrl" id="ho-ablation" aria-label="Ablation filter">
            <option value="all">All categories</option>
            <option value="excl_largest">Excl. largest file</option>
            <option value="excl_audio_pcm">Excl. audio_pcm</option>
            <option value="excl_ml_tensors">Excl. ml_tensors</option>
            <option value="excl_geojson_gis">Excl. geojson_gis</option>
          </select>
        </div>
      </div>
      <div class="kpi-grid" id="ho-kpis"></div>
      <div id="ho-cat-bars" style="margin-top:8px;"></div>
    </div>
    <div class="card">
      <h2 class="panel-title">Per-Category Breakdown</h2>
      <div class="table-wrap"><table id="ho-cat-table"></table></div>
    </div>
  </main>

  <main id="panel-files" role="tabpanel" class="section-gap hidden">
    <div class="card">
      <div class="panel-title">
        <span>Per-File Explorer (`v7:auto` vs `zstd:3`)</span>
        <div class="toolbar">
          <select class="ctrl" id="file-ds" aria-label="File explorer corpus">
            <option value="h5">holdout-v5 (230)</option>
            <option value="h4">holdout-v4 (227)</option>
            <option value="h3">holdout-v3 (207)</option>
          </select>
          <input type="search" class="ctrl" id="file-search" placeholder="Filter file or category…" aria-label="Filter files">
          <select class="ctrl" id="file-filter" aria-label="Result filter">
            <option value="all">All files</option>
            <option value="joint">Strict joint wins</option>
            <option value="regress">Regressions (&gt; 0%)</option>
          </select>
          <select class="ctrl" id="file-sort" aria-label="Sort order">
            <option value="delta_pct_desc">Worst % Δ</option>
            <option value="delta_b_desc">Worst byte Δ</option>
            <option value="delta_b_asc">Biggest byte win</option>
            <option value="raw_desc">Largest raw size</option>
          </select>
        </div>
      </div>
      <div class="table-wrap"><table id="file-table"></table></div>
    </div>
  </main>

  <main id="panel-crossarch" role="tabpanel" class="section-gap hidden">
    <div class="card">
      <h2 class="panel-title">Cross-Architecture GitHub CI (`nontable`, project-run CI — distinct from independent third-party replication)</h2>
      <div class="table-wrap"><table id="cross-table"></table></div>
    </div>
  </main>

  <main id="panel-bw" role="tabpanel" class="section-gap hidden">
    <div class="kpi-grid" id="bw-kpis"></div>
    <div class="card">
      <h2 class="panel-title" id="bw-title">4 MiB CSPRNG Control — Raw Bypass &amp; Memory Bandwidth %</h2>
      <div id="bw-bars"></div>
      <div class="table-wrap" style="margin-top:12px;"><table id="bw-table"></table></div>
    </div>
  </main>

  <main id="panel-vault" role="tabpanel" class="section-gap hidden">
    <div class="kpi-grid" id="vault-kpis"></div>
    <div class="card">
      <h2 class="panel-title" id="vault-title">Prism Vault Phase 10B.2 — Real Commits (`PVM3+WAL` + RFC 8439 `PVAE` AEAD, all metadata charged)</h2>
      <div class="table-wrap"><table id="vault-table"></table></div>
    </div>
    <div class="card">
      <h2 class="panel-title">600-File 3-Tier Snapshot Latency Matrix (Cold CLI vs In-Process vs Warm Session)</h2>
      <div class="table-wrap"><table id="vault-lat-table"></table></div>
      <div class="kpi-note" style="margin-top:10px;">`DeferredFlush` is non-durable until `flush()` completes and is reported separately from `FullFsync` / `SyncData`.</div>
    </div>
  </main>

  <main id="panel-search" role="tabpanel" class="section-gap hidden">
    <div class="kpi-grid" id="search-kpis"></div>
    <div class="card">
      <h2 class="panel-title" id="search-text-title">Workload A — Full-Text Search (`PSFM\x01` + baselines)</h2>
      <div class="table-wrap"><table id="search-text-table"></table></div>
      <div class="kpi-note" id="search-text-extra" style="margin-top:10px;"></div>
    </div>
    <div class="card">
      <h2 class="panel-title" id="search-table-title">Workload B — Tabular Computation (`TableV2` vs Parquet / SQLite / CSV)</h2>
      <div class="table-wrap"><table id="search-table-table"></table></div>
    </div>
    <div class="card">
      <h2 class="panel-title" id="search-vault-title">Workload C — Multi-Revision Vault Search (`UnifiedFmIndex` + `PVSI\x01` vs Git)</h2>
      <div class="table-wrap"><table id="search-vault-table"></table></div>
      <div class="kpi-note" id="search-inc600-note" style="margin-top:10px;"></div>
    </div>
    <div class="card">
      <h2 class="panel-title" id="search-docs-title">Workload D — Multi-Format Documents (`PSDC\x01`)</h2>
      <div class="table-wrap"><table id="search-docs-table"></table></div>
    </div>
    <div class="card">
      <h2 class="panel-title">Methodology &amp; Honesty Disclosures</h2>
      <ul id="search-disclosures" class="kpi-note" style="margin:0;padding-left:18px;display:grid;gap:6px;"></ul>
    </div>
  </main>

  <footer>
    Reproduce locally: <span class="mono">python3 lab/prism_research/build_dashboard.py --verify</span> &middot;
    Apache-2.0 &middot; Every number computed directly from committed raw CSV/JSON/MD evidence.
  </footer>
</div>

<script id="prism-data" type="application/json">__PAYLOAD__</script>
<script>
(() => {
  const D = JSON.parse(document.getElementById("prism-data").textContent);
  const fmtB = (n) => Number(n).toLocaleString("en-US");
  const fmtMB = (n) => (n / 1e6).toFixed(2) + " MB";
  const fmtPct = (n) => (n >= 0 ? "+" : "") + n.toFixed(2) + "%";
  const clsPct = (n) => n < 0 ? "win" : (n > 0 ? "loss" : "");

  const root = document.documentElement;
  const saved = localStorage.getItem("prism-theme");
  const prefersDark = matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = saved || (prefersDark ? "dark" : "light");
  document.getElementById("theme-btn").addEventListener("click", () => {
    const next = root.dataset.theme === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    localStorage.setItem("prism-theme", next);
  });

  document.getElementById("meta-line").textContent =
    `frozen ${D.frozen_commit.slice(0, 7)} (${D.frozen_tag}) · built ${D.generated_utc} · ${D.source_manifest.length} raw sources`;
  document.getElementById("level-badge").textContent = D.breakthrough_level;

  const tabs = [...document.querySelectorAll('[role="tab"]')];
  const panels = new Map(tabs.map(t => [t.dataset.tab, document.getElementById("panel-" + t.dataset.tab)]));
  function showTab(name) {
    tabs.forEach(t => {
      const sel = t.dataset.tab === name;
      t.setAttribute("aria-selected", sel ? "true" : "false");
      panels.get(t.dataset.tab).classList.toggle("hidden", !sel);
    });
  }
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => showTab(t.dataset.tab));
    t.addEventListener("keydown", e => {
      if (e.key === "ArrowRight") { tabs[(i + 1) % tabs.length].focus(); showTab(tabs[(i + 1) % tabs.length].dataset.tab); }
      if (e.key === "ArrowLeft") { tabs[(i - 1 + tabs.length) % tabs.length].focus(); showTab(tabs[(i - 1 + tabs.length) % tabs.length].dataset.tab); }
    });
  });

  // Overview KPIs (Phase 10 sealed holdout-v5)
  const fz = D.h5_summary.fast_vs_z3;
  const fex = D.h5_summary.fast_ex_ml_vs_z3;
  const lb = D.h5_summary.dense_l10_vs_br11;
  const gib = (fz.raw / (1024 ** 3)).toFixed(3);
  document.getElementById("overview-kpis").innerHTML = [
    ["holdout-v5 v7:auto vs zstd:3", fmtPct(fz.pct), `${fz.j}/${fz.n} strict joint · ${fz.sm} smaller · eq ${fmtPct(fz.eq_cat_pct)}`],
    [`v7:auto Throughput (${gib} GiB)`, `${fz.a_enc.toFixed(0)} / ${fz.a_dec.toFixed(0)}`, `MB/s (z3: ${fz.b_enc.toFixed(0)} / ${fz.b_dec.toFixed(0)})`],
    ["v7:l10 vs br:11 (&lt;=8 MiB)", fmtPct(lb.pct), `${lb.j}/${lb.n} joint · ${lb.sm} smaller · ex-aud ${fmtPct(D.h5_summary.dense_l10_ex_audio_vs_br11.pct)}`],
    ["Integrity Failures (h5)", String(D.h5_summary.failures.length), `${fmtB(D.h5_summary.roundtrip_ok)}/${fmtB(D.h5_summary.roundtrip_total)} SHA-256 verified · ${gib} GiB`],
  ].map(([l, v, n]) => `<div class="card"><div class="kpi-label">${l}</div><div class="kpi-val">${v}</div><div class="kpi-note">${n}</div></div>`).join("");

  document.getElementById("traj-bars").innerHTML = D.unseen_trajectory.map(t => {
    const pct = Math.min(100, Math.abs(t.size_delta_pct) * 6);
    return `<div class="bar-row">
      <div class="mono">${t.label}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:var(--accent)"></div></div>
      <div class="num mono">${t.joint}/${t.n} j · ${fmtPct(t.size_delta_pct)} · ${t.enc_x}×e · ${t.dec_x}×d</div>
    </div>`;
  }).join("");

  const decGap = ((fz.a_dec - fz.b_dec) * 100 / fz.b_dec).toFixed(1);
  document.getElementById("overview-note").textContent =
    `Why Level 1 (not Level 2 yet): ALL ${fz.n} v7:auto decode trails zstd:3 by ${decGap}% (${fz.a_dec.toFixed(1)} vs ${fz.b_dec.toFixed(1)} MB/s), ` +
    `excl. ml_tensors (${fex.n} files, ${(fex.raw / (1024 ** 3)).toFixed(3)} GiB) is ${fmtPct(fex.pct)} at ${fex.a_enc.toFixed(0)}/${fex.a_dec.toFixed(0)} vs ${fex.b_enc.toFixed(0)}/${fex.b_dec.toFixed(0)} MB/s, ` +
    `and per-file median Δ is ${fmtPct(fz.p50)}. Intra-split note: 4 incompressible .tar.gz archives in holdout-v5 share URLs with extracted bin_x86_64 members (0 cross-split leakage).`;

  document.getElementById("manifest-list").innerHTML = D.source_manifest.map(s => `<li>${s}</li>`).join("");

  // Holdout Explorer (v4 / v3)
  const MODE_DEF = {
    auto_z3: ["fast", "v7:auto", "zstd:3"],
    auto_lzfse: ["fast", "v7:auto", "lzfse:1"],
    l10_br11: ["ultra", "v7:l10", "br:11"],
    ultra_br11: ["ultra", "v7:ultra", "br:11"],
    l8_br11: ["ultra", "v7:l8", "br:11"],
    ultra_z22: ["ultra", "v7:ultra", "zstd:22"],
  };
  function renderHoldout() {
    const dsKey = document.getElementById("ho-ds").value;
    const ds = D.datasets[dsKey];
    const [bucket, lhs, rhs] = MODE_DEF[document.getElementById("ho-mode").value];
    const abl = document.getElementById("ho-ablation").value;
    document.getElementById("ho-title").textContent = ds.label;
    let rows = ds[bucket].filter(r => r.m[lhs] && r.m[rhs]);
    if (abl === "excl_largest") {
      const mx = rows.reduce((a, b) => (a.r > b.r ? a : b));
      rows = rows.filter(r => r !== mx);
    } else if (abl.startsWith("excl_")) {
      const drop = abl.slice(5);
      rows = rows.filter(r => r.c !== drop);
    }
    const rawS = rows.reduce((s, r) => s + r.r, 0);
    const lS = rows.reduce((s, r) => s + r.m[lhs][0], 0);
    const rS = rows.reduce((s, r) => s + r.m[rhs][0], 0);
    const deltaPct = 100 * (lS - rS) / Math.max(1, rS);
    const sm = rows.filter(r => r.m[lhs][0] < r.m[rhs][0]).length;
    const jn = rows.filter(r => r.m[lhs][0] < r.m[rhs][0] && r.m[lhs][1] > r.m[rhs][1] && r.m[lhs][2] > r.m[rhs][2]).length;
    const encL = rawS / rows.reduce((s, r) => s + r.r / Math.max(1e-6, r.m[lhs][1]), 0);
    const decL = rawS / rows.reduce((s, r) => s + r.r / Math.max(1e-6, r.m[lhs][2]), 0);
    const encR = rawS / rows.reduce((s, r) => s + r.r / Math.max(1e-6, r.m[rhs][1]), 0);
    const decR = rawS / rows.reduce((s, r) => s + r.r / Math.max(1e-6, r.m[rhs][2]), 0);

    document.getElementById("ho-kpis").innerHTML = [
      ["Aggregate Size Δ", fmtPct(deltaPct), `${fmtMB(lS)} vs ${fmtMB(rS)}`],
      ["Per-File Wins", `${sm}/${rows.length}`, `${jn} strict joint (s+e+d)`],
      ["Enc MB/s", encL.toFixed(1), `${rhs}: ${encR.toFixed(1)}`],
      ["Dec MB/s", decL.toFixed(1), `${rhs}: ${decR.toFixed(1)}`],
    ].map(([l, v, n]) => `<div class="card"><div class="kpi-label">${l}</div><div class="kpi-val ${l.includes('Δ') ? clsPct(deltaPct) : ''}">${v}</div><div class="kpi-note">${n}</div></div>`).join("");

    const cats = new Map();
    for (const r of rows) {
      if (!cats.has(r.c)) cats.set(r.c, []);
      cats.get(r.c).push(r);
    }
    const catStats = [...cats.entries()].map(([c, rs]) => {
      const cr = rs.reduce((s, x) => s + x.r, 0);
      const cl = rs.reduce((s, x) => s + x.m[lhs][0], 0);
      const cb = rs.reduce((s, x) => s + x.m[rhs][0], 0);
      const el = cr / rs.reduce((s, x) => s + x.r / Math.max(1e-6, x.m[lhs][1]), 0);
      const dl = cr / rs.reduce((s, x) => s + x.r / Math.max(1e-6, x.m[lhs][2]), 0);
      const er = cr / rs.reduce((s, x) => s + x.r / Math.max(1e-6, x.m[rhs][1]), 0);
      const dr = cr / rs.reduce((s, x) => s + x.r / Math.max(1e-6, x.m[rhs][2]), 0);
      const smC = rs.filter(x => x.m[lhs][0] < x.m[rhs][0]).length;
      const jnC = rs.filter(x => x.m[lhs][0] < x.m[rhs][0] && x.m[lhs][1] > x.m[rhs][1] && x.m[lhs][2] > x.m[rhs][2]).length;
      return { c, n: rs.length, cr, cl, cb, dp: 100 * (cl - cb) / Math.max(1, cb), el, dl, er, dr, smC, jnC };
    }).sort((a, b) => a.dp - b.dp);

    const maxAbs = Math.max(10, ...catStats.map(s => Math.abs(s.dp)));
    document.getElementById("ho-cat-bars").innerHTML = catStats.map(s => {
      const w = Math.min(48, (Math.abs(s.dp) / maxAbs) * 48);
      const left = s.dp < 0 ? 50 - w : 50;
      const col = s.dp < 0 ? "var(--win)" : "var(--loss)";
      return `<div class="bar-row">
        <div class="mono">${s.c}</div>
        <div class="bar-track"><div class="zero-line"></div><div class="bar-fill" style="position:absolute;left:${left}%;width:${w}%;background:${col}"></div></div>
        <div class="num mono ${clsPct(s.dp)}">${fmtPct(s.dp)}</div>
      </div>`;
    }).join("");

    document.getElementById("ho-cat-table").innerHTML =
      `<thead><tr><th>Category</th><th class="num">n</th><th class="num">Raw B</th><th class="num">${lhs} B</th><th class="num">${rhs} B</th><th class="num">Δ %</th><th class="num">sm / j</th><th class="num">Enc (L/R)</th><th class="num">Dec (L/R)</th></tr></thead><tbody>` +
      catStats.map(s => `<tr><td class="mono">${s.c}</td><td class="num">${s.n}</td><td class="num">${fmtB(s.cr)}</td><td class="num">${fmtB(s.cl)}</td><td class="num">${fmtB(s.cb)}</td><td class="num ${clsPct(s.dp)}">${fmtPct(s.dp)}</td><td class="num">${s.smC} / ${s.jnC}</td><td class="num">${s.el.toFixed(0)} / ${s.er.toFixed(0)}</td><td class="num">${s.dl.toFixed(0)} / ${s.dr.toFixed(0)}</td></tr>`).join("") +
      `</tbody>`;
  }
  ["ho-ds", "ho-mode", "ho-ablation"].forEach(id => document.getElementById(id).addEventListener("change", renderHoldout));
  renderHoldout();

  // File explorer
  function renderFiles() {
    const dsKey = document.getElementById("file-ds").value;
    const q = document.getElementById("file-search").value.trim().toLowerCase();
    const filt = document.getElementById("file-filter").value;
    const sort = document.getElementById("file-sort").value;
    let rows = D.datasets[dsKey].fast.filter(r => r.m["v7:auto"] && r.m["zstd:3"]).map(r => {
      const a = r.m["v7:auto"], z = r.m["zstd:3"];
      const db = a[0] - z[0];
      const dp = 100 * db / Math.max(1, z[0]);
      const joint = a[0] < z[0] && a[1] > z[1] && a[2] > z[2];
      return { f: r.f, c: r.c, r: r.r, a, z, db, dp, joint };
    });
    if (q) rows = rows.filter(x => x.f.toLowerCase().includes(q) || x.c.toLowerCase().includes(q));
    if (filt === "joint") rows = rows.filter(x => x.joint);
    if (filt === "regress") rows = rows.filter(x => x.db > 0);
    if (sort === "delta_pct_desc") rows.sort((x, y) => y.dp - x.dp);
    if (sort === "delta_b_desc") rows.sort((x, y) => y.db - x.db);
    if (sort === "delta_b_asc") rows.sort((x, y) => x.db - y.db);
    if (sort === "raw_desc") rows.sort((x, y) => y.r - x.r);
    document.getElementById("file-table").innerHTML =
      `<thead><tr><th>File</th><th>Category</th><th class="num">Raw B</th><th class="num">v7:auto B</th><th class="num">zstd:3 B</th><th class="num">Δ %</th><th class="num">Enc / Dec MB/s</th><th class="num">Joint</th></tr></thead><tbody>` +
      rows.slice(0, 250).map(x => `<tr><td class="mono">${x.f}</td><td class="mono">${x.c}</td><td class="num">${fmtB(x.r)}</td><td class="num">${fmtB(x.a[0])}</td><td class="num">${fmtB(x.z[0])}</td><td class="num ${clsPct(x.dp)}">${fmtPct(x.dp)}</td><td class="num">${x.a[1].toFixed(0)} / ${x.a[2].toFixed(0)}</td><td class="num">${x.joint ? '<span class="win">YES</span>' : "—"}</td></tr>`).join("") +
      `</tbody>`;
  }
  ["file-ds", "file-search", "file-filter", "file-sort"].forEach(id => document.getElementById(id).addEventListener("input", renderFiles));
  renderFiles();

  // Cross-arch table
  document.getElementById("cross-table").innerHTML =
    `<thead><tr><th>Phase</th><th>Commit</th><th>Runner</th><th>CPU</th><th class="num">v7:auto B</th><th class="num">zstd:3 B</th><th class="num">Δ %</th><th class="num">v7 Enc / Dec</th><th class="num">z3 Dec</th></tr></thead><tbody>` +
    D.cross_arch.map(c => {
      const dp = 100 * (c.v7_bytes - c.z3_bytes) / Math.max(1, c.z3_bytes);
      return `<tr><td>${c.phase}</td><td class="mono">${c.commit}</td><td class="mono">${c.runner}</td><td>${c.cpu}</td><td class="num">${fmtB(c.v7_bytes)}</td><td class="num">${fmtB(c.z3_bytes)}</td><td class="num ${clsPct(dp)}">${fmtPct(dp)}</td><td class="num">${c.v7_enc_agg} / ${c.v7_dec_agg}</td><td class="num">${c.z3_dec_agg}</td></tr>`;
    }).join("") +
    `</tbody>`;

  // Bandwidth ceilings
  document.getElementById("bw-title").textContent =
    `4 MiB CSPRNG Control (${D.frozen_tag}, ${D.frozen_commit.slice(0, 7)}) — Raw Bypass & Memory Bandwidth %`;
  if (D.bw_probe && D.bw_probe.memcpy_st_mbs) {
    document.getElementById("bw-kpis").innerHTML = [
      ["64 MiB memcpy ST", (D.bw_probe.memcpy_st_mbs / 1000).toFixed(1) + " GB/s", "measured DRAM ceiling"],
      ["64 MiB write ST", (D.bw_probe.write_st_mbs / 1000).toFixed(1) + " GB/s", "sequential write ceiling"],
    ].map(([l, v, n]) => `<div class="card"><div class="kpi-label">${l}</div><div class="kpi-val">${v}</div><div class="kpi-note">${n}</div></div>`).join("");
  }
  const maxDec = Math.max(1, ...D.csprng.map(x => x.dec_mbs));
  document.getElementById("bw-bars").innerHTML = D.csprng.map(c => {
    const w = Math.min(100, (c.dec_mbs / maxDec) * 100);
    const col = c.codec.startsWith("v7:") ? "var(--accent)" : "var(--neutral-bar)";
    return `<div class="bar-row"><div class="mono">${c.codec}</div><div class="bar-track"><div class="bar-fill" style="width:${w}%;background:${col}"></div></div><div class="num mono">${(c.dec_mbs / 1000).toFixed(1)} GB/s</div></div>`;
  }).join("");
  document.getElementById("bw-table").innerHTML =
    `<thead><tr><th>Codec</th><th class="num">Out B (4 MiB raw)</th><th class="num">Overhead B</th><th class="num">Enc MB/s</th><th class="num">Dec MB/s</th><th class="num">Dec % BW</th></tr></thead><tbody>` +
    D.csprng.map(c => `<tr><td class="mono">${c.codec}</td><td class="num">${fmtB(c.out)}</td><td class="num">+${fmtB(c.out - c.raw)}</td><td class="num">${c.enc_mbs.toFixed(1)}</td><td class="num">${c.dec_mbs.toFixed(1)}</td><td class="num">${c.dec_bw_pct.toFixed(1)}%</td></tr>`).join("") +
    `</tbody>`;

  // Vault Phase 10B.2 + 600-file 3-tier latency matrix
  const vr = D.vault.results;
  const vUltra = vr.find(x => String(x.mode).includes("ultra")) || vr[0];
  const vEnc = vr.find(x => String(x.mode).includes("PVAE")) || vr[0];
  const vPlain = vr.find(x => String(x.mode).includes("PVM3+WAL") && !String(x.mode).includes("ultra")) || vr[0];
  const vGit = vr.find(x => String(x.mode).includes("git")) || vr[0];
  const vInProc = D.vault.latency_matrix.find(r => r.path.includes("In-process") && r.path.includes("FullFsync"));
  const vWarmDef = D.vault.latency_matrix.find(r => r.path.includes("Warm") && r.path.includes("DeferredFlush"));
  document.getElementById("vault-title").textContent =
    `Prism Vault Phase 10B.2 — ${D.vault.commits.length} Real Commits (PVM3+WAL + RFC 8439 PVAE AEAD, all metadata charged)`;
  document.getElementById("vault-kpis").innerHTML = [
    ["--ultra vs git .git/", fmtPct((vUltra.physical_bytes - vGit.physical_bytes) * 100 / vGit.physical_bytes), `${fmtB(vUltra.physical_bytes)} vs ${fmtB(vGit.physical_bytes)} B`],
    ["--v7 / PVAE vs .git/", fmtPct((vEnc.physical_bytes - vGit.physical_bytes) * 100 / vGit.physical_bytes), `plain ${fmtPct((vPlain.physical_bytes - vGit.physical_bytes) * 100 / vGit.physical_bytes)} · AEAD +${fmtB(vEnc.physical_bytes - vPlain.physical_bytes)} B`],
    ["In-Proc full_walk (Fsync)", vInProc ? vInProc.median : "—", vInProc ? `min ${vInProc.min} (600 files)` : "600 files"],
    ["Warm Deferred (non-dur.)", vWarmDef ? vWarmDef.median : "—", vWarmDef ? `min ${vWarmDef.min} · restore ${vPlain.latest_restore_ms.toFixed(1)} ms` : ""],
  ].map(([l, v, n]) => `<div class="card"><div class="kpi-label">${l}</div><div class="kpi-val">${v}</div><div class="kpi-note">${n}</div></div>`).join("");

  const fmtOpt = (v) => v == null ? "—" : v.toFixed(1);
  document.getElementById("vault-table").innerHTML =
    `<thead><tr><th>Mode</th><th class="num">Total Phys B</th><th class="num">Packs B</th><th class="num">Keymeta B</th><th class="num">Dedup</th><th class="num">Med Inc ms</th><th class="num">1-File ms</th><th class="num">--changed ms</th><th class="num">Restore ms</th><th class="num">RSS MiB</th><th class="num">Verified</th></tr></thead><tbody>` +
    vr.map(x => `<tr><td class="mono">${x.mode}</td><td class="num">${fmtB(x.physical_bytes)}</td><td class="num">${fmtB(x.packs_bytes)}</td><td class="num">${fmtB(x.keymeta_bytes || 0)}</td><td class="num">${x.dedup_ratio.toFixed(2)}×</td><td class="num">${x.median_inc_ms.toFixed(1)}</td><td class="num">${fmtOpt(x.one_file_edit_med_ms)}</td><td class="num">${fmtOpt(x.one_file_changed_full_fsync_med_ms)}</td><td class="num">${x.latest_restore_ms.toFixed(1)}</td><td class="num">${(x.peak_rss_bytes / (1024 * 1024)).toFixed(1)}</td><td class="num">${x.verified}</td></tr>`).join("") +
    `</tbody>`;

  document.getElementById("vault-lat-table").innerHTML =
    `<thead><tr><th>Path / Durability</th><th class="num">Median</th><th class="num">Min</th><th>Samples</th></tr></thead><tbody>` +
    D.vault.latency_matrix.map(r => `<tr><td class="mono">${r.path}</td><td class="num">${r.median}</td><td class="num">${r.min}</td><td class="mono">${r.samples}</td></tr>`).join("") +
    `</tbody>`;

  // Prism Search (Phase 10B.3 uncontended)
  const S = D.search;
  const st = S.text.engines;
  const ps = st.prism_search;
  const zs = st.zstd3_decompress_scan;
  const rg = st.ripgrep_raw;
  const fts = st.sqlite_fts5;
  const tbl = S.tables.engines;
  const pt = tbl.prism_search_compute;
  const pq = tbl.pyarrow_parquet_zstd;
  const v15 = S.vault15.engines;
  const pv = v15.prism_vault_search;
  const ufm = pv.unified_fm;
  const gg = v15.git_grep_15_revs;
  const gcr = v15.git_checkout_plus_rg_15_revs;
  const psVsZ3 = (ps.storage_bytes - zs.storage_bytes) * 100 / zs.storage_bytes;
  const rgSpeedup = rg.queries.exact_rare.warm_ms_med / ps.queries.exact_rare.warm_ms_med;
  const tblVsPq = (pt.storage_bytes - pq.storage_bytes) * 100 / pq.storage_bytes;
  const ufmVsGg = gg.warm_ms_med / ufm.warm_count_ms_med;
  const ufmVsGcr = gcr.cold_ms / ufm.warm_count_ms_med;

  document.getElementById("search-kpis").innerHTML = [
    ["PSFM\\x01 vs zstd:3", fmtPct(psVsZ3), `${ps.queries.exact_rare.warm_ms_med.toFixed(2)} ms rare · ${rgSpeedup.toFixed(2)}× vs rg`],
    ["TableV2 vs Parquet zstd", fmtPct(tblVsPq), `${pt.all_queries_ms_med.toFixed(3)} vs ${pq.all_queries_ms_med.toFixed(3)} ms`],
    ["UnifiedFmIndex (15 revs)", `${ufm.warm_count_ms_med.toFixed(2)} ms`, `${ufmVsGg.toFixed(1)}× vs git grep · ${ufmVsGcr.toFixed(0)}× vs checkout+rg`],
    ["600-File Inc. Search Sync", `${S.inc600.hinted_ms_med.toFixed(2)} ms`, `hinted (buf ${S.inc600.buffered_ms_med.toFixed(2)} · fsync ${S.inc600.fullfsync_ms_med.toFixed(2)})`],
  ].map(([l, v, n]) => `<div class="card"><div class="kpi-label">${l}</div><div class="kpi-val">${v}</div><div class="kpi-note">${n}</div></div>`).join("");

  document.getElementById("search-text-title").textContent =
    `Workload A — Full-Text Search (${S.text.corpus_files} files, ${fmtMB(S.text.corpus_raw_bytes)}, ${S.git_head}, uncontended)`;
  const textRows = [
    ["prism_search (PSFM\\x01)", ps.index_build_ms, ps.storage_bytes, ps.overhead_pct_vs_raw, ps.queries.exact_rare.warm_ms_med, ps.queries.phrase.warm_ms_med, ps.queries.regex.warm_ms_med, ps.queries.exact_rare.bytes_decompressed, `${ps.queries.exact_rare.bwt_chunks_decoded} dec / ${ps.queries.exact_rare.bwt_chunks_skipped} skip`, String(ps.recovery_sha256_ok)],
    ["zstd3_decompress_scan", zs.index_build_ms, zs.storage_bytes, zs.overhead_pct_vs_raw, zs.queries.exact_rare.warm_ms_med, zs.queries.phrase.warm_ms_med, zs.queries.regex.warm_ms_med, zs.queries.exact_rare.bytes_decompressed, "full stream", String(zs.recovery_sha256_ok)],
    ["ripgrep_raw (no index)", rg.index_build_ms, rg.storage_bytes, rg.overhead_pct_vs_raw, rg.queries.exact_rare.warm_ms_med, rg.queries.phrase.warm_ms_med, rg.queries.regex.warm_ms_med, 0, "raw scan", String(rg.recovery_sha256_ok)],
    ["sqlite_fts5 (doc-level)", fts.index_build_ms, fts.storage_bytes, fts.overhead_pct_vs_raw, fts.queries.exact_rare.warm_ms_med, fts.queries.phrase.warm_ms_med, null, 0, "no regex/wc", "n/a"],
  ];
  document.getElementById("search-text-table").innerHTML =
    `<thead><tr><th>Engine</th><th class="num">Build ms</th><th class="num">Storage B</th><th class="num">vs Raw</th><th class="num">Rare ms</th><th class="num">Phrase ms</th><th class="num">Regex ms</th><th class="num">Doc B Decomp</th><th>BWT Blocks / Mode</th><th>Exact</th></tr></thead><tbody>` +
    textRows.map(r => `<tr><td class="mono">${r[0]}</td><td class="num">${r[1].toFixed(1)}</td><td class="num">${fmtB(r[2])}</td><td class="num ${clsPct(r[3])}">${fmtPct(r[3])}</td><td class="num">${r[4].toFixed(3)}</td><td class="num">${r[5].toFixed(3)}</td><td class="num">${r[6] == null ? "—" : r[6].toFixed(3)}</td><td class="num">${fmtB(r[7])}</td><td class="mono">${r[8]}</td><td>${r[9]}</td></tr>`).join("") +
    `</tbody>`;
  const gs = ps.grammar_search_moby;
  const loc = ps.locate_plus_snippet_rare;
  document.getElementById("search-text-extra").textContent =
    `PSFM\\x01 index overhead: ${fmtB(ps.index_overhead_bytes)} B (${ps.index_overhead_pct_vs_bwt.toFixed(2)}% of BWT payload); ` +
    `rare bytes_read=${fmtB(ps.queries.exact_rare.bytes_read)} B, crc_checks=${ps.queries.exact_rare.crc_checks}. ` +
    `locate+snippet (rare): ${loc.warm_ms_med.toFixed(1)} ms (${fmtB(loc.bytes_decompressed)} B decomp). ` +
    `PSGS\\x01 grammar (${gs.file}): ${fmtB(gs.storage_bytes)} B vs ${fmtB(gs.raw_bytes)} B raw, ${gs.query_ms.toFixed(3)} ms (${gs.rules} rules, ${fmtB(gs.bytes_expanded)} B expanded).`;

  document.getElementById("search-table-title").textContent =
    `Workload B — Tabular Computation (${S.tables.dataset}, ${fmtB(S.tables.raw_bytes)} B)`;
  document.getElementById("search-table-table").innerHTML =
    `<thead><tr><th>Engine</th><th class="num">Build ms</th><th class="num">Storage B</th><th class="num">vs Raw</th><th class="num">All Queries ms</th><th class="num">Bytes Decomp</th><th>Exact</th></tr></thead><tbody>` +
    [
      ["prism_search_compute (TableV2)", pt.build_ms, pt.storage_bytes, pt.all_queries_ms_med, pt.bytes_decompressed, pt.exact_match],
      ["pyarrow_parquet_zstd", pq.build_ms, pq.storage_bytes, pq.all_queries_ms_med, pq.bytes_decompressed, pq.exact_match],
      ["sqlite3_on_disk", tbl.sqlite3_on_disk.build_ms, tbl.sqlite3_on_disk.storage_bytes, tbl.sqlite3_on_disk.all_queries_ms_med, tbl.sqlite3_on_disk.bytes_decompressed, tbl.sqlite3_on_disk.exact_match],
      ["zstd3_decompress_python_csv", tbl.zstd3_decompress_python_csv.build_ms, tbl.zstd3_decompress_python_csv.storage_bytes, tbl.zstd3_decompress_python_csv.all_queries_ms_med, tbl.zstd3_decompress_python_csv.bytes_decompressed, tbl.zstd3_decompress_python_csv.exact_match],
      ["python_csv_raw", tbl.python_csv_raw.build_ms, tbl.python_csv_raw.storage_bytes, tbl.python_csv_raw.all_queries_ms_med, tbl.python_csv_raw.bytes_decompressed, tbl.python_csv_raw.exact_match],
    ].map(r => {
      const dp = (r[2] - S.tables.raw_bytes) * 100 / S.tables.raw_bytes;
      return `<tr><td class="mono">${r[0]}</td><td class="num">${r[1].toFixed(2)}</td><td class="num">${fmtB(r[2])}</td><td class="num ${clsPct(dp)}">${fmtPct(dp)}</td><td class="num">${r[3].toFixed(3)}</td><td class="num">${r[4] == null ? "—" : fmtB(r[4])}</td><td>${r[5]}</td></tr>`;
    }).join("") +
    `</tbody>`;

  document.getElementById("search-vault-title").textContent =
    `Workload C — ${S.vault15.commits}-Commit Multi-Revision Vault Search (${fmtMB(S.vault15.total_logical_bytes)} logical, token "${S.vault15.query_token}")`;
  document.getElementById("search-vault-table").innerHTML =
    `<thead><tr><th>Engine</th><th class="num">Storage B</th><th class="num">Cold ms</th><th class="num">Warm Med ms</th><th class="num">Bytes Decomp</th><th class="num">Chunks Decomp</th><th>Exact</th></tr></thead><tbody>` +
    [
      ["UnifiedFmIndex (PVSI + FM)", ufm.total_search_bytes, ufm.cold_count_ms, ufm.warm_count_ms_med, ufm.bytes_decompressed, ufm.chunks_decompressed, String(ufm.exact_match)],
      ["SidecarTrigram (PVSI\\x01 + Vault)", pv.total_storage_bytes, pv.cold_ms, pv.warm_ms_med, pv.bytes_decompressed, pv.chunks_decompressed, String(pv.exact_match)],
      ["git grep (15 revs)", gg.storage_bytes_total_git, gg.cold_ms, gg.warm_ms_med, null, null, String(gg.exact_match)],
      ["git log -S pickaxe", v15.git_log_S_pickaxe.storage_bytes_total_git, null, v15.git_log_S_pickaxe.warm_ms_med, null, null, "commits"],
      ["git checkout + rg (15 revs)", gcr.storage_bytes_total_git, gcr.cold_ms, null, gcr.bytes_decompressed, null, String(gcr.exact_match)],
    ].map(r => `<tr><td class="mono">${r[0]}</td><td class="num">${fmtB(r[1])}</td><td class="num">${r[2] == null ? "—" : r[2].toFixed(2)}</td><td class="num">${r[3] == null ? "—" : r[3].toFixed(2)}</td><td class="num">${r[4] == null ? "—" : fmtB(r[4])}</td><td class="num">${r[5] == null ? "—" : r[5]}</td><td>${r[6]}</td></tr>`).join("") +
    `</tbody>`;
  document.getElementById("search-inc600-note").textContent =
    `600-file 1-file incremental search sync: buffered WAL ${S.inc600.buffered_ms_med.toFixed(3)} ms (min ${S.inc600.buffered_ms_min.toFixed(3)}), ` +
    `buffered+hint ${S.inc600.hinted_ms_med.toFixed(3)} ms (min ${S.inc600.hinted_ms_min.toFixed(3)}), ` +
    `FullFsync ${S.inc600.fullfsync_ms_med.toFixed(3)} ms (min ${S.inc600.fullfsync_ms_min.toFixed(3)}). ` +
    `SidecarTrigram symbol_history: ${pv.symbol_history_ms.toFixed(2)} ms (${pv.symbol_history_events} events).`;

  const pd = S.docs.prism_docs;
  document.getElementById("search-docs-title").textContent =
    `Workload D — Multi-Format Documents (PSDC\\x01: ${fmtB(pd.psdc_total_bytes)} B vs raw ${fmtB(pd.raw_total_bytes)} B / zstd:3 ${fmtB(S.docs.zstd3_total_bytes)} B)`;
  document.getElementById("search-docs-table").innerHTML =
    `<thead><tr><th>Document</th><th>Format</th><th class="num">Raw B</th><th class="num">PSDC B</th><th class="num">Pack ms</th><th class="num">Spans</th><th>Marker</th><th>Roundtrip</th></tr></thead><tbody>` +
    pd.docs.map(d => `<tr><td class="mono">${d.name}</td><td class="mono">${d.format}</td><td class="num">${fmtB(d.raw_bytes)}</td><td class="num">${fmtB(d.psdc_bytes)}</td><td class="num">${d.pack_ms.toFixed(2)}</td><td class="num">${fmtB(d.spans)}</td><td>${d.marker_found == null ? "—" : String(d.marker_found)}</td><td>${d.roundtrip_ok}</td></tr>`).join("") +
    `</tbody>`;

  document.getElementById("search-disclosures").innerHTML = [
    `1. PSFM\\x01 count() reconstructs 0 original document bytes while decoding targeted 16 KiB BWT mini-blocks required by FM-index Occ queries (exact_rare: ${ps.queries.exact_rare.bwt_chunks_decoded} decoded, ${fmtB(ps.queries.exact_rare.bytes_read)} B read). Wildcard (${ps.queries.wildcard.warm_ms_med.toFixed(1)} ms), regex (${ps.queries.regex.warm_ms_med.toFixed(1)} ms), and locate+snippet (${loc.warm_ms_med.toFixed(1)} ms, ${fmtB(loc.bytes_decompressed)} B decomp) are slower than raw ripgrep (${rg.queries.regex.warm_ms_med.toFixed(1)} ms).`,
    `2. SQLite FTS5 reports token-level document matches (not raw byte substring occurrence counts) and does not support arbitrary substring regex/wildcard queries natively. Missing optional competitors are never faked (tools: ${S.missing_tools.join(", ")}; python: ${S.missing_py.join(", ")}).`,
    `3. UnifiedFmIndex stores ${fmtB(ufm.fm_store_bytes)} B FM-store alongside ${fmtB(ufm.pvsi_bytes)} B PVSI (${fmtB(ufm.total_search_bytes)} B search total vs ${fmtB(gg.storage_bytes_total_git)} B .git/); 600-file Buffered derived WAL latency is distinct from FullFsync (macOS F_FULLFSYNC). PSDC\\x01 (${fmtB(pd.psdc_total_bytes)} B) is larger than zstd:3 (${fmtB(S.docs.zstd3_total_bytes)} B) on small ZIP/OOXML docs due to per-span metadata.`,
    `4. Privacy & ML disclosures: VaultSearch sidecars (.prism/search/{index.pvsi,index.wal,fm_chunks.psfs}) are currently plaintext/unencrypted at rest (CRC32C + SHA-256 integrity only) — do not enable on encrypted PVAE vaults expecting encrypted search indices. LocalRetriever Hybrid mode uses deterministic hashed char-3gram i8 cosine sketches (not a neural embedding model), fully accounted in semantic_bytes.`,
    `5. Table join caveat: the hash_join benchmark slot recorded join_rows=0 because dim_csv fell below table_v2::compress's minimum size threshold (SQLite3 executed the join while TableV2 skipped it).`,
  ].map(s => `<li>${s}</li>`).join("");
})();
</script>
</body>
</html>
"""


def main() -> int:
    payload = build_payload()
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    raw_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__PAYLOAD__", raw_json)
    OUT_HTML.write_text(html)
    print(f"Wrote {OUT_HTML} ({len(html):,} B, {len(payload['source_manifest'])} sources)")

    if "--verify" in sys.argv:
        h3_fast = {r["f"]: r for r in payload["datasets"]["h3"]["fast"]}
        h4_fast = {r["f"]: r for r in payload["datasets"]["h4"]["fast"]}
        h5_fast = {r["f"]: r for r in payload["datasets"]["h5"]["fast"]}
        assert len(h3_fast) == 207, f"expected 207 h3 fast files, got {len(h3_fast)}"
        assert len(h4_fast) == 227, f"expected 227 h4 fast files, got {len(h4_fast)}"
        assert len(h5_fast) == 230, f"expected 230 h5 fast files, got {len(h5_fast)}"
        h5_v7_sum = sum(r["m"]["v7:auto"][0] for r in h5_fast.values())
        h5_z3_sum = sum(r["m"]["zstd:3"][0] for r in h5_fast.values())
        assert h5_v7_sum == payload["h5_summary"]["fast_vs_z3"]["ca"], (
            f"h5 v7:auto mismatch: {h5_v7_sum} vs {payload['h5_summary']['fast_vs_z3']['ca']}"
        )
        assert h5_z3_sum == payload["h5_summary"]["fast_vs_z3"]["cb"], (
            f"h5 zstd:3 mismatch: {h5_z3_sum} vs {payload['h5_summary']['fast_vs_z3']['cb']}"
        )
        assert payload["h5_summary"]["roundtrip_ok"] == payload["h5_summary"]["roundtrip_total"], (
            "h5 roundtrip failure detected"
        )
        joined_manifest = " ".join(payload["source_manifest"])
        assert "holdout-v6" not in joined_manifest and "target/holdout-v5-data" not in joined_manifest
        assert "https://" not in html and "http://" not in html, "unexpected external URL in dashboard"
        assert len(payload["cross_arch"]) == 12, (
            f"expected 12 cross_arch rows (Phases 7-10), got {len(payload['cross_arch'])}"
        )
        assert all(c["v7_bytes"] > 0 for c in payload["cross_arch"]), "cross_arch row has zero v7_bytes"
        assert len(payload["vault"]["latency_matrix"]) == 13, (
            f"expected 13 latency matrix rows, got {len(payload['vault']['latency_matrix'])}"
        )
        assert payload["search"]["text"]["engines"]["prism_search"]["recovery_sha256_ok"] is True
        assert payload["search"]["tables"]["engines"]["prism_search_compute"]["exact_match"] is True
        assert payload["search"]["vault15"]["engines"]["prism_vault_search"]["unified_fm"]["exact_match"] is True
        assert payload["search"]["docs"]["prism_docs"]["all_roundtrip_ok"] is True
        print(
            f"Dashboard verification PASSED: h3=207, h4=227, h5=230 (v7:auto={h5_v7_sum:,} B, zstd:3={h5_z3_sum:,} B exact, "
            f"{payload['h5_summary']['roundtrip_ok']}/{payload['h5_summary']['roundtrip_total']} rt), "
            f"vault_lat={len(payload['vault']['latency_matrix'])}, cross_arch={len(payload['cross_arch'])}, "
            f"search=4/4 exact, zero external URLs."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
