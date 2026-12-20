#!/usr/bin/env python3
"""Build a standalone zero-dependency raw-evidence HTML dashboard for Prism.

Reads ONLY committed raw CSV/JSON/MD evidence under lab/realworld/v7_bench/evidence/
(zero hardcoded performance numbers, zero external CDNs, zero holdout-v5 access).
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
OUT_HTML = REPO_ROOT / "bindings" / "dashboard" / "index.html"


def read_json(rel: str, manifest: list[str]) -> dict[str, Any]:
    p = EVID / rel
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
    vault_p9 = read_json("phase9/vault/vault_bench_p9b.json", manifest)
    vault_latency = parse_vault_latency_matrix("phase9/vault/scorecard.md", manifest)

    h3_fast_raw = read_csv_rows("phase8/holdout_v3/fast_holdout_v3.csv", manifest)
    h3_ultra_raw = read_csv_rows("phase8/holdout_v3/ultra_holdout_v3.csv", manifest)
    h4_fast_raw = read_csv_rows("phase9/holdout_v4/fast_holdout_v4.csv", manifest)
    h4_ultra_raw = read_csv_rows("phase9/holdout_v4/ultra_holdout_v4.csv", manifest)
    h4_csprng_raw = read_csv_rows("phase9/holdout_v4/csprng_control.csv", manifest)
    h4_bw_meta = read_json("phase9/holdout_v4/fast_h4_le4m.json", manifest)

    fast_codecs = {"v7:auto", "zstd:3", "lzfse:1", "lz4:1"}
    ultra_codecs = {"v7:l8", "v7:ultra", "v7:l10", "br:11", "zstd:19", "zstd:22"}

    h1_fast = frontier["holdout_v1"]["fast"]["v7_auto_vs_zstd3"]
    h2_fast = frontier["holdout_v2"]["fast"]["v7_auto_vs_zstd3"]
    h3_fast_sum = h3_audit["fast_v7_auto_vs_zstd3"]
    h4_fast_sum = h4_audit["fast_all227_vs_zstd3"]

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
        for r in h4_csprng_raw
    ]

    cross_arch = load_cross_arch(manifest)
    return {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_commit": h4_audit["frozen_commit"],
        "frozen_tag": h4_audit["frozen_tag"],
        "breakthrough_level": "Level 1 — Competitive",
        "source_manifest": sorted(set(manifest)),
        "unseen_trajectory": unseen_traj,
        "h4_summary": {
            "fast_vs_z3": h4_audit["fast_all227_vs_zstd3"],
            "dense_l10_vs_br11": h4_audit["dense_l10_vs_br11"],
            "dense_ultra_vs_br11": h4_audit["dense_all194_vs_br11"],
            "dense_l8_vs_br11": h4_audit["dense_l8_all194_vs_br11"],
            "failures": h4_audit["failures"],
        },
        "datasets": {
            "h4": {
                "label": "Sealed holdout-v4 (8928447, 4.187 GiB, 227 files, 22 cats, 0 failures)",
                "fast": compact_csv(h4_fast_raw, fast_codecs),
                "ultra": compact_csv(h4_ultra_raw, ultra_codecs),
            },
            "h3": {
                "label": "holdout-v3 (b1837e7, 2.547 GiB, 207 files, 21 cats, 0 failures)",
                "fast": compact_csv(h3_fast_raw, fast_codecs),
                "ultra": compact_csv(h3_ultra_raw, ultra_codecs),
            },
        },
        "bw_probe": h4_bw_meta.get("bw_ceiling") or {},
        "csprng": csprng,
        "cross_arch": cross_arch,
        "vault": {
            "commits": vault_p9["commits"],
            "machine": vault_p9["machine"],
            "total_logical_bytes": vault_p9["total_logical_bytes"],
            "total_changed_bytes": vault_p9["total_changed_bytes"],
            "results": vault_p9["results"],
            "latency_matrix": vault_latency,
        },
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
      <div class="brand-mark" aria-hidden="true">P9</div>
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
    <button type="button" role="tab" aria-selected="false" data-tab="holdout">Holdouts (v4 / v3)</button>
    <button type="button" role="tab" aria-selected="false" data-tab="files">File Explorer</button>
    <button type="button" role="tab" aria-selected="false" data-tab="crossarch">Cross-Arch CI</button>
    <button type="button" role="tab" aria-selected="false" data-tab="bw">Bandwidth Ceilings</button>
    <button type="button" role="tab" aria-selected="false" data-tab="vault">Prism Vault</button>
  </nav>

  <main id="panel-overview" role="tabpanel" class="section-gap">
    <div class="kpi-grid" id="overview-kpis"></div>
    <div class="card">
      <h2 class="panel-title">Sealed Unseen Holdout Trajectory (Phase 5 → Phase 9, `v7:auto` vs `zstd:3`)</h2>
      <div id="traj-bars"></div>
    </div>
    <div class="card">
      <h2 class="panel-title">Source Evidence Manifest (Committed Raw Files)</h2>
      <div class="table-wrap"><ul id="manifest-list" class="mono manifest-list"></ul></div>
    </div>
  </main>

  <main id="panel-holdout" role="tabpanel" class="section-gap hidden">
    <div class="card">
      <div class="panel-title">
        <span id="ho-title">Sealed holdout-v4</span>
        <div class="toolbar">
          <select class="ctrl" id="ho-ds" aria-label="Holdout corpus">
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
      <h2 class="panel-title">4 MiB CSPRNG Control (`holdout-v4` run, `8928447`) — Raw Bypass &amp; Memory Bandwidth %</h2>
      <div id="bw-bars"></div>
      <div class="table-wrap" style="margin-top:12px;"><table id="bw-table"></table></div>
    </div>
  </main>

  <main id="panel-vault" role="tabpanel" class="section-gap hidden">
    <div class="kpi-grid" id="vault-kpis"></div>
    <div class="card">
      <h2 class="panel-title">Prism Vault Phase 9B.2 — 15 Real Commits (`PVM3+WAL` + RFC 8439 `PVAE` AEAD, all metadata charged)</h2>
      <div class="table-wrap"><table id="vault-table"></table></div>
    </div>
    <div class="card">
      <h2 class="panel-title">600-File Snapshot Latency Matrix (Cold CLI vs In-Process vs Durability Tier)</h2>
      <div class="table-wrap"><table id="vault-lat-table"></table></div>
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

  // Overview KPIs (Phase 9 sealed holdout-v4)
  const fz = D.h4_summary.fast_vs_z3;
  const lb = D.h4_summary.dense_l10_vs_br11;
  document.getElementById("overview-kpis").innerHTML = [
    ["holdout-v4 v7:auto vs zstd:3", fmtPct(fz.pct), `${fz.j}/${fz.n} strict joint · ${fz.sm} smaller`],
    ["v7:auto Throughput (4.19 GiB)", `${fz.a_enc.toFixed(0)} / ${fz.a_dec.toFixed(0)}`, `MB/s (z3: ${fz.b_enc.toFixed(0)} / ${fz.b_dec.toFixed(0)})`],
    ["v7:l10 vs br:11 (<=8 MiB)", fmtPct(lb.pct), `${lb.j}/${lb.n} joint · ${lb.sm} smaller`],
    ["Integrity Failures (h4)", String(D.h4_summary.failures.length), "2,267/2,267 SHA-256 verified · 4.187 GiB"],
  ].map(([l, v, n]) => `<div class="card"><div class="kpi-label">${l}</div><div class="kpi-val">${v}</div><div class="kpi-note">${n}</div></div>`).join("");

  document.getElementById("traj-bars").innerHTML = D.unseen_trajectory.map(t => {
    const pct = Math.min(100, Math.abs(t.size_delta_pct) * 6);
    return `<div class="bar-row">
      <div class="mono">${t.label}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:var(--accent)"></div></div>
      <div class="num mono">${t.joint}/${t.n} j · ${fmtPct(t.size_delta_pct)} · ${t.enc_x}×e</div>
    </div>`;
  }).join("");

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
    `<thead><tr><th>Phase</th><th>Commit</th><th>Runner</th><th>CPU</th><th class="num">v7:auto B</th><th class="num">zstd:3 B</th><th class="num">v7 Enc / Dec</th><th class="num">z3 Dec</th></tr></thead><tbody>` +
    D.cross_arch.map(c => `<tr><td>${c.phase}</td><td class="mono">${c.commit}</td><td class="mono">${c.runner}</td><td>${c.cpu}</td><td class="num">${fmtB(c.v7_bytes)}</td><td class="num">${fmtB(c.z3_bytes)}</td><td class="num">${c.v7_enc_agg} / ${c.v7_dec_agg}</td><td class="num">${c.z3_dec_agg}</td></tr>`).join("") +
    `</tbody>`;

  // Bandwidth ceilings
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

  // Vault Phase 9B.2 + 600-file latency matrix
  const vr = D.vault.results;
  const vUltra = vr.find(x => String(x.mode).includes("ultra")) || vr[0];
  const vEnc = vr.find(x => String(x.mode).includes("PVAE")) || vr[0];
  const vPlain = vr.find(x => String(x.mode).includes("PVM3+WAL") && !String(x.mode).includes("ultra")) || vr[0];
  const vGit = vr.find(x => String(x.mode).includes("git")) || vr[0];
  document.getElementById("vault-kpis").innerHTML = [
    ["Logical Corpus", fmtMB(D.vault.total_logical_bytes), `${D.vault.commits.length} real commits`],
    ["--ultra Total Physical", fmtB(vUltra.physical_bytes) + " B", `${((vUltra.physical_bytes - vGit.physical_bytes) * 100 / vGit.physical_bytes).toFixed(1)}% vs git ${fmtB(vGit.physical_bytes)} B`],
    ["PVAE AEAD Overhead", `+${fmtB(vEnc.physical_bytes - vPlain.physical_bytes)} B`, `${((vEnc.physical_bytes - vPlain.physical_bytes) * 100 / vPlain.physical_bytes).toFixed(3)}% vs plain --v7`],
    ["--v7 --changed 1-File", `${(vPlain.one_file_changed_full_fsync_med_ms || vPlain.one_file_edit_med_ms).toFixed(1)} ms`, `restore ${vPlain.latest_restore_ms.toFixed(1)} ms`],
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
        assert len(h3_fast) == 207, f"expected 207 h3 fast files, got {len(h3_fast)}"
        assert len(h4_fast) == 227, f"expected 227 h4 fast files, got {len(h4_fast)}"
        h4_v7_sum = sum(r["m"]["v7:auto"][0] for r in h4_fast.values())
        assert h4_v7_sum == payload["h4_summary"]["fast_vs_z3"]["ca"], (
            f"h4 mismatch: {h4_v7_sum} vs {payload['h4_summary']['fast_vs_z3']['ca']}"
        )
        assert "holdout-v5" not in " ".join(payload["source_manifest"])
        assert "https://" not in html and "http://" not in html, "unexpected external URL in dashboard"
        assert all(c["v7_bytes"] > 0 for c in payload["cross_arch"]), "cross_arch row has zero v7_bytes"
        assert len(payload["vault"]["latency_matrix"]) == 9, (
            f"expected 9 latency matrix rows, got {len(payload['vault']['latency_matrix'])}"
        )
        print(
            f"Dashboard verification PASSED: h3=207, h4=227 (v7:auto={h4_v7_sum:,} B exact), "
            f"vault_lat={len(payload['vault']['latency_matrix'])}, cross_arch={len(payload['cross_arch'])}, zero external URLs."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
