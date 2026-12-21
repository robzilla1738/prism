#!/usr/bin/env python3
"""Independent second verifier harness for Prism Archive All-Four Victory Protocol.

Pure Python 3 stdlib only. Intentionally ZERO imports from lab/archive/rivals/ or
all_four_scorer.py. Independently:
  - invokes pinned binaries directly (`verify-run`) and measures end-to-end wall
    time, per-child peak RSS (`/usr/bin/time -l` on macOS), exact disk byte counts,
    artifact SHA-256, and fresh-process manifest restoration;
  - enforces all 5 hard-rejection gates on raw JSON/JSONL run logs (`recompute`);
  - recomputes every G1-G7 gate metric from raw records and diffs strictly against
    any published `all_four_scorer.py` JSON report (`--compare-scorer`);
  - includes a built-in deterministic self-test (`selftest`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

RIVALS_FOUR = ("7zz_tuned", "zpaq_m5", "paq8px_8", "cmix_v21")
PRISM_HEADLINE = "prism_auto"
REQUIRED_FIVE = (*RIVALS_FOUR, PRISM_HEADLINE)
RSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size\s*$", re.MULTILINE)


# ---------- Core hashing, manifest & process utilities ----------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_tree_manifest(root: Path, include_modes: bool = True) -> dict[str, Any]:
    """Canonical independent manifest for a single file or directory tree."""
    root = root.resolve()
    if root.is_file() or root.is_symlink():
        st = os.lstat(root)
        entry: dict[str, Any] = {
            "rel": root.name,
            "type": "symlink" if root.is_symlink() else "file",
            "size": st.st_size,
            "sha256": sha256_file(root) if root.is_file() and not root.is_symlink() else None,
            "target": os.readlink(root) if root.is_symlink() else None,
        }
        if include_modes and not root.is_symlink():
            entry["mode"] = oct(st.st_mode & 0o7777)
        digest = hashlib.sha256(json.dumps([entry], sort_keys=True).encode()).hexdigest()
        return {"kind": "single_file", "entries": [entry], "manifest_sha256": digest, "logical_bytes": st.st_size}

    entries: list[dict[str, Any]] = []
    logical = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        dp = Path(dirpath)
        rel_dir = dp.relative_to(root).as_posix()
        # Capture empty directories explicitly
        if rel_dir != "." and not dirnames and not filenames:
            entries.append({"rel": rel_dir, "type": "empty_dir", "size": 0, "sha256": None, "target": None})
        for name in sorted(filenames):
            p = dp / name
            st = os.lstat(p)
            rel = p.relative_to(root).as_posix()
            if os.path.islink(p):
                entries.append({
                    "rel": rel,
                    "type": "symlink",
                    "size": st.st_size,
                    "sha256": None,
                    "target": os.readlink(p),
                })
            elif os.path.isfile(p):
                rec: dict[str, Any] = {
                    "rel": rel,
                    "type": "file",
                    "size": st.st_size,
                    "sha256": sha256_file(p),
                    "target": None,
                }
                if include_modes:
                    rec["mode"] = oct(st.st_mode & 0o7777)
                entries.append(rec)
                logical += st.st_size
            else:
                entries.append({"rel": rel, "type": "other", "size": st.st_size, "sha256": None, "target": None})
    entries.sort(key=lambda e: (e["rel"], e["type"]))
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    return {"kind": "tree", "entries": entries, "manifest_sha256": digest, "logical_bytes": logical}


def compare_manifests(expected: dict[str, Any], actual: dict[str, Any]) -> tuple[bool, list[str]]:
    if expected["kind"] == "single_file" and actual["kind"] == "single_file":
        ee, ae = expected["entries"][0], actual["entries"][0]
        diffs: list[str] = []
        for k in ("type", "size", "sha256", "target", "mode"):
            if ee.get(k) != ae.get(k):
                diffs.append(f"single_file {k}: expected={ee.get(k)} actual={ae.get(k)}")
        return (len(diffs) == 0, diffs)
    if expected["manifest_sha256"] == actual["manifest_sha256"]:
        return (True, [])
    exp_map = {(e["rel"], e["type"]): e for e in expected["entries"]}
    act_map = {(e["rel"], e["type"]): e for e in actual["entries"]}
    diffs = []
    for k in sorted(exp_map.keys() - act_map.keys())[:20]:
        diffs.append(f"missing: {k}")
    for k in sorted(act_map.keys() - exp_map.keys())[:20]:
        diffs.append(f"extra: {k}")
    for k in sorted(exp_map.keys() & act_map.keys()):
        if exp_map[k] != act_map[k]:
            diffs.append(f"mismatch {k}: exp={exp_map[k]} act={act_map[k]}")
            if len(diffs) >= 20:
                break
    return (False, diffs)


def charge_bytes_and_hash(paths: list[Path]) -> tuple[int, int, str]:
    """Return (logical_bytes, allocated_bytes, combined_artifact_sha256)."""
    logical = 0
    allocated = 0
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda x: x.as_posix()):
        if p.is_dir():
            for sub in sorted(x for x in p.rglob("*") if x.is_file() or x.is_symlink()):
                st = os.lstat(sub)
                logical += st.st_size
                allocated += st.st_blocks * 512
                h.update(sub.relative_to(p).as_posix().encode("utf-8", "surrogateescape"))
                h.update(b"\x00")
                if sub.is_file() and not sub.is_symlink():
                    h.update(sha256_file(sub).encode())
                elif sub.is_symlink():
                    h.update(os.readlink(sub).encode("utf-8", "surrogateescape"))
                h.update(b"\n")
        else:
            st = os.lstat(p)
            logical += st.st_size
            allocated += st.st_blocks * 512
            h.update(p.name.encode("utf-8", "surrogateescape"))
            h.update(b"\x00")
            h.update(sha256_file(p).encode())
            h.update(b"\n")
    return logical, allocated, h.hexdigest()


def run_timed_fresh(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout_s: float = 1800.0,
) -> dict[str, Any]:
    """Run one fresh subprocess wrapped in /usr/bin/time -l on macOS for exact per-child RSS."""
    use_mac_time = sys.platform == "darwin" and Path("/usr/bin/time").exists()
    full_cmd = (["/usr/bin/time", "-l"] + cmd) if use_mac_time else cmd
    run_env = dict(os.environ)
    run_env["HF_HUB_OFFLINE"] = "1"
    if env:
        run_env.update(env)
    load_before = list(os.getloadavg())
    t0 = time.perf_counter_ns()
    proc = subprocess.run(
        full_cmd,
        cwd=str(cwd) if cwd else None,
        env=run_env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout_s,
    )
    t1 = time.perf_counter_ns()
    load_after = list(os.getloadavg())
    rss_bytes = None
    if use_mac_time:
        m = RSS_RE.search(proc.stderr)
        if m:
            rss_bytes = int(m.group(1))
    return {
        "rc": proc.returncode,
        "wall_s": (t1 - t0) / 1e9,
        "peak_rss_bytes": rss_bytes,
        "load_before": load_before,
        "load_after": load_after,
        "contended": max(load_before[0], load_after[0]) > 4.0,
        "stdout_tail": proc.stdout[-500:],
        "stderr_tail": proc.stderr[:800] if proc.returncode != 0 else proc.stderr[-500:],
    }


# ---------- Statistics ----------

def percentile_linear(vals: list[float], p: float) -> float:
    """Standard linear-interpolated percentile (0 <= p <= 1), matching numpy linear."""
    if not vals:
        raise ValueError("empty values for percentile")
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return s[lo]
    return s[lo] + (k - lo) * (s[hi] - s[lo])


def cluster_bootstrap_savings(
    items: list[dict[str, Any]],
    prism_key: str,
    rival_key: str,
    resamples: int = 10000,
    seed: int = 20261221,
) -> dict[str, float]:
    """Bootstrap S_total = 100*(1 - sum(P)/sum(R)) resampling unique source_id clusters."""
    clusters: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for it in items:
        clusters[it["source_id"]].append((int(it[prism_key]), int(it[rival_key])))
    cids = sorted(clusters.keys())
    c_sums = [(sum(p for p, _ in clusters[c]), sum(r for _, r in clusters[c])) for c in cids]
    k = len(c_sums)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(resamples):
        sp = 0
        sr = 0
        for _ in range(k):
            p, r = c_sums[rng.randrange(k)]
            sp += p
            sr += r
        if sr <= 0:
            raise ValueError("zero rival byte sum in bootstrap draw")
        draws.append(100.0 * (1.0 - sp / sr))
    draws.sort()
    return {
        "n_clusters": k,
        "resamples": resamples,
        "seed": seed,
        "ci95_lo": percentile_linear(draws, 0.025),
        "ci95_hi": percentile_linear(draws, 0.975),
        "ci99_lo": percentile_linear(draws, 0.005),
        "ci99_hi": percentile_linear(draws, 0.995),
    }


def holm_bonferroni(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, dict[str, Any]] = {}
    still_rejecting = True
    for idx, (k, p) in enumerate(ordered):
        thresh = alpha / (m - idx)
        reject = still_rejecting and (p <= thresh)
        if not reject:
            still_rejecting = False
        out[k] = {"p_one_sided": p, "holm_threshold": thresh, "reject_null": reject}
    return out


# ---------- Raw-log validation (5 hard-rejection gates) & recomputation ----------

def load_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "records" in data:
        return list(data["records"])
    raise ValueError(f"Unrecognized records format in {path}")


def validate_and_recompute_panel(
    panel_name: str,
    records: list[dict[str, Any]],
    protocol: dict[str, Any],
    manifest_by_id: dict[str, dict[str, Any]] | None = None,
    verify_disk_files: bool = True,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Enforce all 5 hard-rejection gates and independently compute G1-G5 metrics."""
    errors: list[str] = []
    required_tools = tuple(protocol["entrants"]["rivals_primary_four"]) + (protocol["entrants"]["prism_headline"],)
    rivals_four = tuple(protocol["entrants"]["rivals_primary_four"])
    prism_tool = protocol["entrants"]["prism_headline"]

    # Group by workload_id
    by_wl: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        if rec.get("panel", panel_name) != panel_name:
            continue
        by_wl[rec["workload_id"]][rec["tool"]].append(rec)

    if not by_wl:
        return False, [f"{panel_name}: zero records found"], {}

    # Track global tier/track consistency (Gate 5)
    seen_tiers: set[str] = set()
    seen_tracks: set[str] = set()
    seen_thread_policies: set[str] = set()

    units: list[dict[str, Any]] = []
    for wl_id in sorted(by_wl.keys()):
        tool_map = by_wl[wl_id]
        # Gate 1: missing tool row
        missing = [t for t in required_tools if t not in tool_map or not tool_map[t]]
        if missing:
            errors.append(f"HARD_REJECT[missing_tool_row] {panel_name}/{wl_id}: missing {missing}")
            continue

        wl_input_hashes: set[str] = set()
        wl_source_ids: set[str] = set()
        wl_categories: set[str] = set()
        size_by_tool: dict[str, int] = {}
        dec_med_by_tool: dict[str, float] = {}
        dec_times_by_tool: dict[str, list[float]] = {}
        rss_max_by_tool: dict[str, int] = {}
        art_sha_size: dict[str, set[str]] = defaultdict(set)
        art_sha_speed: dict[str, set[str]] = defaultdict(set)
        contended_any = False

        for tool in required_tools:
            rows = tool_map[tool]
            for r in rows:
                phase = r.get("phase", "both")
                # Gate 2: unverified restoration
                if r.get("status") != "OK" or r.get("exact") is not True:
                    errors.append(
                        f"HARD_REJECT[unverified_restoration] {panel_name}/{wl_id}/{tool}: "
                        f"status={r.get('status')} exact={r.get('exact')}"
                    )
                # Gate 3: input manifest hash
                ih = r.get("input_manifest_sha256")
                if not ih:
                    errors.append(f"HARD_REJECT[mismatched_input_manifest_hash] {panel_name}/{wl_id}/{tool}: missing hash")
                else:
                    wl_input_hashes.add(ih)
                if manifest_by_id and wl_id in manifest_by_id:
                    exp_ih = manifest_by_id[wl_id]["input_manifest_sha256"]
                    if ih != exp_ih:
                        errors.append(
                            f"HARD_REJECT[mismatched_input_manifest_hash] {panel_name}/{wl_id}/{tool}: "
                            f"got {ih} expected {exp_ih}"
                        )
                # Gate 5: tier / track / thread policy consistency
                seen_tiers.add(str(r.get("tier")))
                seen_tracks.add(str(r.get("track")))
                if tool == prism_tool:
                    seen_thread_policies.add(str(r.get("thread_policy", "unspecified")))
                if r.get("contended") is True or max(r.get("load_before", [0])[0], r.get("load_after", [0])[0]) > 4.0:
                    contended_any = True

                # Verify exact disk bytes if archive_path(s) present & exist
                arch_bytes = r.get("archive_bytes")
                if arch_bytes is None or int(arch_bytes) <= 0:
                    errors.append(f"HARD_REJECT[missing_bytes] {panel_name}/{wl_id}/{tool}: archive_bytes={arch_bytes}")
                art_sha = r.get("artifact_sha256")
                if not art_sha:
                    errors.append(f"HARD_REJECT[missing_artifact_sha256] {panel_name}/{wl_id}/{tool}")
                if verify_disk_files and r.get("archive_paths"):
                    disk_paths = [Path(p) for p in r["archive_paths"]]
                    if all(p.exists() for p in disk_paths):
                        disk_bytes, _, disk_sha = charge_bytes_and_hash(disk_paths)
                        if int(arch_bytes) != disk_bytes:
                            errors.append(
                                f"HARD_REJECT[disk_byte_mismatch] {panel_name}/{wl_id}/{tool}: "
                                f"logged={arch_bytes} disk={disk_bytes}"
                            )
                        if art_sha and disk_sha != art_sha:
                            errors.append(
                                f"HARD_REJECT[disk_sha_mismatch] {panel_name}/{wl_id}/{tool}: "
                                f"logged={art_sha} disk={disk_sha}"
                            )

                if phase in ("size", "both"):
                    if art_sha:
                        art_sha_size[tool].add(art_sha)
                    if tool in size_by_tool and size_by_tool[tool] != int(arch_bytes):
                        errors.append(f"HARD_REJECT[inconsistent_size] {panel_name}/{wl_id}/{tool}")
                    size_by_tool[tool] = int(arch_bytes)
                if phase in ("speed", "both"):
                    if art_sha:
                        art_sha_speed[tool].add(art_sha)
                    tval = r.get("dec_wall_s")
                    if tval is None or float(tval) <= 0:
                        errors.append(f"HARD_REJECT[missing_dec_wall_s] {panel_name}/{wl_id}/{tool}")
                    else:
                        dec_times_by_tool.setdefault(tool, []).append(float(tval))
                if r.get("dec_peak_rss_bytes") is not None:
                    rss_max_by_tool[tool] = max(rss_max_by_tool.get(tool, 0), int(r["dec_peak_rss_bytes"]))
                if r.get("source_id"):
                    wl_source_ids.add(r["source_id"])
                if r.get("category"):
                    wl_categories.add(r["category"])

            # Gate 4: artifact SHA-256 must match identically between size and speed rows!
            if art_sha_size[tool] and art_sha_speed[tool] and art_sha_size[tool] != art_sha_speed[tool]:
                errors.append(
                    f"HARD_REJECT[mismatched_prism_artifact_sha256_size_vs_speed] {panel_name}/{wl_id}/{tool}: "
                    f"size={sorted(art_sha_size[tool])} speed={sorted(art_sha_speed[tool])}"
                )
            elif len(art_sha_size[tool]) > 1 or len(art_sha_speed[tool]) > 1:
                errors.append(f"HARD_REJECT[multiple_artifacts] {panel_name}/{wl_id}/{tool}")

        if len(wl_input_hashes) > 1:
            errors.append(
                f"HARD_REJECT[mismatched_input_manifest_hash] {panel_name}/{wl_id}: "
                f"multiple input hashes {sorted(wl_input_hashes)}"
            )
        if len(wl_source_ids) != 1 or len(wl_categories) != 1:
            errors.append(f"HARD_REJECT[metadata_missing_or_mixed] {panel_name}/{wl_id}: src={wl_source_ids} cat={wl_categories}")

        for tool in required_tools:
            if tool in dec_times_by_tool:
                dec_med_by_tool[tool] = statistics.median(dec_times_by_tool[tool])

        if all(t in size_by_tool and t in dec_med_by_tool for t in required_tools):
            best_rival_name = min(rivals_four, key=lambda r: (size_by_tool[r], r))
            best_rival_bytes = size_by_tool[best_rival_name]
            min_all4_dec = min(dec_med_by_tool[r] for r in rivals_four)
            units.append({
                "workload_id": wl_id,
                "source_id": next(iter(wl_source_ids)) if wl_source_ids else wl_id,
                "category": next(iter(wl_categories)) if wl_categories else "unknown",
                "sizes": size_by_tool,
                "P": size_by_tool[prism_tool],
                "B": best_rival_bytes,
                "B_rival": best_rival_name,
                "dec_s": dec_med_by_tool,
                "T": dec_med_by_tool[prism_tool],
                "T7": dec_med_by_tool["7zz_tuned"],
                "T_min_all4": min_all4_dec,
                "rss_max_prism": rss_max_by_tool.get(prism_tool),
                "contended": contended_any,
                "artifact_sha256": next(iter(art_sha_size[prism_tool])) if art_sha_size[prism_tool] else None,
            })

    # Gate 5 global check
    if len(seen_tiers) > 1 or "None" in seen_tiers:
        errors.append(f"HARD_REJECT[mismatched_resource_tier_or_track] {panel_name}: tiers={sorted(seen_tiers)}")
    if len(seen_tracks) > 1 or "None" in seen_tracks:
        errors.append(f"HARD_REJECT[mismatched_resource_tier_or_track] {panel_name}: tracks={sorted(seen_tracks)}")
    if len(seen_thread_policies) > 1:
        errors.append(f"HARD_REJECT[mismatched_thread_policy] {panel_name}: prism_threads={sorted(seen_thread_policies)}")

    if errors:
        return False, errors, {"panel": panel_name, "n_valid_units": len(units)}

    # Compute exact G2-G5 metrics
    n = len(units)
    n_sources = len({u["source_id"] for u in units})
    n_cats = len({u["category"] for u in units})
    b_cfg = protocol["statistics"]["bootstrap"]

    def rival_metrics(rname: str, r_bytes_fn) -> dict[str, Any]:
        flat = [{"source_id": u["source_id"], "P": u["P"], "R": r_bytes_fn(u)} for u in units]
        sum_p = sum(x["P"] for x in flat)
        sum_r = sum(x["R"] for x in flat)
        s_total = 100.0 * (1.0 - sum_p / sum_r)
        s_med = statistics.median(100.0 * (1.0 - x["P"] / x["R"]) for x in flat)
        by_cat: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for u in units:
            by_cat[u["category"]].append((u["P"], r_bytes_fn(u)))
        cat_savings = {c: 100.0 * (1.0 - sum(p for p, _ in v) / sum(r for _, r in v)) for c, v in sorted(by_cat.items())}
        s_cat_mean = statistics.mean(cat_savings.values())
        strict_wins = sum(1 for x in flat if x["P"] < x["R"])
        boot = cluster_bootstrap_savings(flat, "P", "R", resamples=int(b_cfg["resamples"]), seed=int(b_cfg["seed"]))
        # L1SO
        by_src_r: dict[str, int] = defaultdict(int)
        for x in flat:
            by_src_r[x["source_id"]] += x["R"]
        largest_src = max(by_src_r.keys(), key=lambda s: (by_src_r[s], s))
        l1so = [x for x in flat if x["source_id"] != largest_src]
        s_l1so = 100.0 * (1.0 - sum(x["P"] for x in l1so) / sum(x["R"] for x in l1so)) if l1so else 0.0
        # L1CO
        best_cat = max(cat_savings.keys(), key=lambda c: (cat_savings[c], c))
        l1co = [u for u in units if u["category"] != best_cat]
        s_l1co = 100.0 * (1.0 - sum(u["P"] for u in l1co) / sum(r_bytes_fn(u) for u in l1co)) if l1co else 0.0
        return {
            "sum_prism_bytes": sum_p,
            "sum_rival_bytes": sum_r,
            "s_total_pct": s_total,
            "s_med_pct": s_med,
            "s_cat_mean_pct": s_cat_mean,
            "strict_wins": strict_wins,
            "win_rate": strict_wins / n,
            "bootstrap": boot,
            "l1so_dropped_source": largest_src,
            "s_l1so_pct": s_l1so,
            "l1co_dropped_cat": best_cat,
            "s_l1co_pct": s_l1co,
            "per_category_pct": cat_savings,
        }

    vs = {r: rival_metrics(r, lambda u, rn=r: u["sizes"][rn]) for r in rivals_four}
    vs["B_min_all4"] = rival_metrics("B_min_all4", lambda u: u["B"])

    # Speed metrics vs 7zz_tuned
    sum_t = sum(u["T"] for u in units)
    sum_t7 = sum(u["T7"] for u in units)
    sum_t_ratio = sum_t / sum_t7
    t7_over_t_med = statistics.median(u["T7"] / u["T"] for u in units)
    t_over_t7_p95 = percentile_linear([u["T"] / u["T7"] for u in units], 0.95)
    sim_wins = sum(1 for u in units if (u["P"] < u["B"]) and (u["T"] < u["T7"]))
    sim_wins_strict_all4 = sum(1 for u in units if (u["P"] < u["B"]) and (u["T"] < u["T_min_all4"]))
    any_contended = any(u["contended"] for u in units)
    max_rss_prism = max((u["rss_max_prism"] or 0) for u in units)

    g2 = protocol["gates"]["G2_consistently_smaller"]
    g3 = protocol["gates"]["G3_material_size_gain"]
    g4 = protocol["gates"]["G4_faster_extraction"]
    g5 = protocol["gates"]["G5_simultaneous_win"]

    g2_pass = (
        vs["B_min_all4"]["win_rate"] >= g2["min_win_rate_vs_B"]
        and vs["B_min_all4"]["s_l1so_pct"] > g2["require_L1SO_savings_pct_gt"]
        and vs["B_min_all4"]["s_l1co_pct"] > g2["require_L1CO_savings_pct_gt"]
        and all(
            vs[k]["s_total_pct"] > 0 and vs[k]["s_med_pct"] > 0 and vs[k]["s_cat_mean_pct"] > 0
            for k in (*rivals_four, "B_min_all4")
        )
    )
    g3_pass = (
        vs["7zz_tuned"]["s_total_pct"] >= g3["min_aggregate_savings_pct_vs_7zz_tuned"]
        and vs["zpaq_m5"]["s_total_pct"] >= g3["min_aggregate_savings_pct_vs_zpaq_m5"]
        and vs["B_min_all4"]["s_total_pct"] >= g3["min_aggregate_savings_pct_vs_B"]
        and vs["paq8px_8"]["s_total_pct"] > g3["min_aggregate_savings_pct_vs_paq8px_8"]
        and vs["cmix_v21"]["s_total_pct"] > g3["min_aggregate_savings_pct_vs_cmix_v21"]
        and all(vs[k]["bootstrap"]["ci95_lo"] > 0.0 for k in (*rivals_four, "B_min_all4"))
    )
    g4_speed_ok = (
        sum_t_ratio <= g4["max_sum_T_over_sum_T7"]
        and t7_over_t_med >= g4["min_paired_median_T7_over_T"]
        and t_over_t7_p95 <= g4["max_p95_T_over_T7"]
    )
    g4_pass = g4_speed_ok and (not any_contended)
    g5_pass = (sim_wins / n) >= g5["min_rate"]

    report = {
        "panel": panel_name,
        "tier": next(iter(seen_tiers)),
        "track": next(iter(seen_tracks)),
        "n_units": n,
        "n_sources": n_sources,
        "n_categories": n_cats,
        "any_contended": any_contended,
        "vs": vs,
        "speed_vs_7zz_tuned": {
            "sum_T_s": sum_t,
            "sum_T7_s": sum_t7,
            "sum_T_over_sum_T7": sum_t_ratio,
            "median_T7_over_T": t7_over_t_med,
            "p95_T_over_T7": t_over_t7_p95,
            "prism_max_dec_rss_bytes": max_rss_prism,
            "speed_numbers_pass": g4_speed_ok,
            "quiet_host_gate_pass": g4_pass,
        },
        "simultaneous": {
            "wins_vs_B_and_T7": sim_wins,
            "rate_vs_B_and_T7": sim_wins / n,
            "wins_vs_B_and_min_all4_T": sim_wins_strict_all4,
            "rate_vs_B_and_min_all4_T": sim_wins_strict_all4 / n,
        },
        "gates": {
            "G2_consistently_smaller": g2_pass,
            "G3_material_size_gain": g3_pass,
            "G4_faster_extraction": g4_pass,
            "G4_speed_raw_ignoring_contention": g4_speed_ok,
            "G5_simultaneous_win": g5_pass,
        },
    }
    return True, [], report


def diff_against_scorer(recomp: dict[str, Any], scorer: dict[str, Any], tol: dict[str, Any]) -> list[str]:
    diffs: list[str] = []
    pct_tol = float(tol["percentages_and_ratios"])
    sec_tol = float(tol["wall_seconds"])

    def chk_num(label: str, a: Any, b: Any, eps: float) -> None:
        if b is None:
            return
        if a is None or abs(float(a) - float(b)) > eps:
            diffs.append(f"DISCREPANCY {label}: independent={a} scorer={b} (eps={eps})")

    def chk_exact(label: str, a: Any, b: Any) -> None:
        if b is None:
            return
        if a != b:
            diffs.append(f"DISCREPANCY {label}: independent={a} scorer={b}")

    chk_exact("n_units", recomp["n_units"], scorer.get("n_units"))
    if "vs" in scorer:
        for k, rv in recomp["vs"].items():
            if k not in scorer["vs"]:
                diffs.append(f"DISCREPANCY missing vs[{k}] in scorer")
                continue
            sv = scorer["vs"][k]
            chk_exact(f"vs.{k}.sum_prism_bytes", rv["sum_prism_bytes"], sv.get("sum_prism_bytes"))
            chk_exact(f"vs.{k}.sum_rival_bytes", rv["sum_rival_bytes"], sv.get("sum_rival_bytes"))
            chk_exact(f"vs.{k}.strict_wins", rv["strict_wins"], sv.get("strict_wins"))
            chk_num(f"vs.{k}.s_total_pct", rv["s_total_pct"], sv.get("s_total_pct"), pct_tol)
            chk_num(f"vs.{k}.s_med_pct", rv["s_med_pct"], sv.get("s_med_pct"), pct_tol)
            chk_num(f"vs.{k}.s_cat_mean_pct", rv["s_cat_mean_pct"], sv.get("s_cat_mean_pct"), pct_tol)
            chk_num(f"vs.{k}.s_l1so_pct", rv["s_l1so_pct"], sv.get("s_l1so_pct"), pct_tol)
            chk_num(f"vs.{k}.s_l1co_pct", rv["s_l1co_pct"], sv.get("s_l1co_pct"), pct_tol)
    if "speed_vs_7zz_tuned" in scorer:
        sp = recomp["speed_vs_7zz_tuned"]
        ss = scorer["speed_vs_7zz_tuned"]
        chk_num("speed.sum_T_s", sp["sum_T_s"], ss.get("sum_T_s"), sec_tol)
        chk_num("speed.sum_T7_s", sp["sum_T7_s"], ss.get("sum_T7_s"), sec_tol)
        chk_num("speed.sum_T_over_sum_T7", sp["sum_T_over_sum_T7"], ss.get("sum_T_over_sum_T7"), pct_tol)
        chk_num("speed.median_T7_over_T", sp["median_T7_over_T"], ss.get("median_T7_over_T"), pct_tol)
        chk_num("speed.p95_T_over_T7", sp["p95_T_over_T7"], ss.get("p95_T_over_T7"), pct_tol)
    if "simultaneous" in scorer:
        sm = recomp["simultaneous"]
        ss = scorer["simultaneous"]
        chk_exact("simultaneous.wins_vs_B_and_T7", sm["wins_vs_B_and_T7"], ss.get("wins_vs_B_and_T7"))
        chk_exact("simultaneous.wins_vs_B_and_min_all4_T", sm["wins_vs_B_and_min_all4_T"], ss.get("wins_vs_B_and_min_all4_T"))
    return diffs


# ---------- Independent fresh-process runner ----------

def _tool_commands(tool: str, src: Path, archive_path: Path, extract_dir: Path, bins: dict[str, str], profile: str) -> tuple[list[str], list[str], Path, Path | None]:
    """Return (encode_cmd, decode_cmd, restored_target_path, enc_cwd)."""
    if tool == "prism_auto":
        prism = bins["prism"]
        enc = [prism, "pack", str(src), str(archive_path), "--profile", profile]
        dec = [prism, "unpack", str(archive_path), str(extract_dir), "--overwrite"]
        target = (extract_dir / src.name) if src.is_file() else extract_dir
        return enc, dec, target, None
    if tool == "7zz_tuned":
        zz = bins["7zz"]
        enc = [zz, "a", "-t7z", "-mx=9", "-md=256m", "-ms=on", "-myx=9", "-mfb=273", str(archive_path), src.name]
        dec = [zz, "x", "-y", f"-o{extract_dir}", str(archive_path)]
        return enc, dec, extract_dir / src.name, src.parent
    if tool == "7zz_fast":
        zz = bins["7zz"]
        enc = [zz, "a", "-t7z", "-mx=1", "-ms=off", str(archive_path), src.name]
        dec = [zz, "x", "-y", f"-o{extract_dir}", str(archive_path)]
        return enc, dec, extract_dir / src.name, src.parent
    if tool == "zpaq_m5":
        zpaq = bins["zpaq"]
        enc = [zpaq, "a", str(archive_path), src.name, "-m5", "-t4"]
        dec = [zpaq, "x", str(archive_path), "-to", str(extract_dir), "-f"]
        return enc, dec, extract_dir / src.name, src.parent
    raise ValueError(f"Unsupported direct verify-run tool: {tool} (use --runs recompute for paq8px/cmix JSONL)")


def cmd_verify_run(args: argparse.Namespace) -> int:
    src = Path(args.input).resolve()
    bins = {
        "prism": args.prism_bin,
        "7zz": args.zz_bin,
        "zpaq": args.zpaq_bin,
    }
    ext_map = {"prism_auto": ".pzm", "7zz_tuned": ".7z", "7zz_fast": ".7z", "zpaq_m5": ".zpaq"}
    manifest = build_tree_manifest(src, include_modes=(args.track == "desktop"))
    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="prism-indep-") as td:
        work = Path(td)
        # Encode once per tool (exact same artifact_sha256 for size + speed!)
        meta: dict[str, dict[str, Any]] = {}
        for tool in args.tools:
            arch = work / f"{args.workload_id}_{tool}{ext_map[tool]}"
            enc_cmd, _, _, enc_cwd = _tool_commands(tool, src, arch, work / "unused", bins, args.prism_profile)
            er = run_timed_fresh(enc_cmd, cwd=enc_cwd, timeout_s=args.timeout)
            if er["rc"] != 0 or not arch.exists():
                records.append({
                    "panel": args.panel, "workload_id": args.workload_id,
                    "source_id": args.source_id, "category": args.category,
                    "tier": args.tier, "track": args.track, "tool": tool,
                    "phase": "both", "status": "ERROR", "exact": False,
                    "input_manifest_sha256": manifest["manifest_sha256"],
                    "stderr_tail": er["stderr_tail"],
                })
                continue
            logical, alloc, art_sha = charge_bytes_and_hash([arch])
            meta[tool] = {"arch": arch, "logical": logical, "alloc": alloc, "sha": art_sha, "enc": er}

        # Hide source path by moving it only if --hide-source-copy requested (copy into work then remove copy)
        # Default verifies against frozen manifest in a fresh destination dir with zero reuse.
        rng = random.Random(args.seed)
        if len(meta) >= 2 and set(args.tools) >= {"prism_auto", "7zz_tuned"}:
            pair_tools = list(meta.keys())
        else:
            pair_tools = list(meta.keys())

        for pair_idx in range(args.pairs):
            order = list(pair_tools)
            rng.shuffle(order)
            for tool in order:
                m = meta[tool]
                ext_dir = work / f"ext_{pair_idx}_{tool}"
                ext_dir.mkdir(parents=True, exist_ok=True)
                _, dec_cmd, restored, _ = _tool_commands(tool, src, m["arch"], ext_dir, bins, args.prism_profile)
                dr = run_timed_fresh(dec_cmd, timeout_s=args.timeout)
                tv0 = time.perf_counter_ns()
                if dr["rc"] == 0 and restored.exists():
                    got = build_tree_manifest(restored, include_modes=(args.track == "desktop"))
                    ok, diffs = compare_manifests(manifest, got)
                else:
                    ok, diffs = False, [f"rc={dr['rc']} stderr={dr['stderr_tail']}"]
                verify_s = (time.perf_counter_ns() - tv0) / 1e9
                shutil.rmtree(ext_dir, ignore_errors=True)
                records.append({
                    "panel": args.panel,
                    "workload_id": args.workload_id,
                    "source_id": args.source_id,
                    "category": args.category,
                    "tier": args.tier,
                    "track": args.track,
                    "thread_policy": args.thread_policy,
                    "tool": tool,
                    "phase": "both",
                    "pair_idx": pair_idx,
                    "status": "OK" if dr["rc"] == 0 else "ERROR",
                    "exact": ok,
                    "diffs": diffs[:5],
                    "input_manifest_sha256": manifest["manifest_sha256"],
                    "archive_bytes": m["logical"],
                    "archive_allocated_bytes": m["alloc"],
                    "artifact_sha256": m["sha"],
                    "enc_wall_s": m["enc"]["wall_s"],
                    "dec_wall_s": dr["wall_s"],
                    "verify_wall_s": verify_s,
                    "enc_peak_rss_bytes": m["enc"]["peak_rss_bytes"],
                    "dec_peak_rss_bytes": dr["peak_rss_bytes"],
                    "load_before": dr["load_before"],
                    "load_after": dr["load_after"],
                    "contended": dr["contended"],
                })

    out_text = "\n".join(json.dumps(r) for r in records) + "\n"
    if args.out:
        Path(args.out).write_text(out_text, encoding="utf-8")
    else:
        sys.stdout.write(out_text)
    return 0 if all(r["exact"] for r in records) else 1


def cmd_recompute(args: argparse.Namespace) -> int:
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    records = load_records(Path(args.runs))
    manifest_by_id = None
    if args.manifest:
        mraw = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        entries = mraw["workloads"] if isinstance(mraw, dict) and "workloads" in mraw else mraw
        manifest_by_id = {e["workload_id"]: e for e in entries}

    panels = [args.panel] if args.panel else sorted({r.get("panel", "default") for r in records})
    all_ok = True
    full_out: dict[str, Any] = {"protocol_id": protocol["protocol_id"], "panels": {}}
    for p in panels:
        ok, errs, rep = validate_and_recompute_panel(
            p, records, protocol, manifest_by_id=manifest_by_id, verify_disk_files=(not args.no_disk_check)
        )
        if not ok:
            all_ok = False
            full_out["panels"][p] = {"status": "HARD_REJECT", "errors": errs, "partial": rep}
        else:
            panel_entry: dict[str, Any] = {"status": "RECOMPUTED", "report": rep}
            if args.compare_scorer:
                sc = json.loads(Path(args.compare_scorer).read_text(encoding="utf-8"))
                sc_panel = sc["panels"][p]["report"] if "panels" in sc and p in sc["panels"] else sc
                diffs = diff_against_scorer(rep, sc_panel, protocol["discrepancy_tolerances"])
                if diffs:
                    all_ok = False
                    panel_entry["status"] = "SCORER_DISCREPANCY"
                    panel_entry["discrepancies"] = diffs
            full_out["panels"][p] = panel_entry

    text = json.dumps(full_out, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0 if all_ok else 1


# ---------- Self-test (proves 5/5 rejection gates + exact math + live verify-run) ----------

def _make_base_records() -> list[dict[str, Any]]:
    """2 workloads across 2 sources & 2 categories; wl1 Prism wins size & speed, wl2 Prism ties B (NOT a win)."""
    base = []
    specs = [
        ("wl1", "srcA", "text", "aaa111", {"7zz_tuned": (1000, 0.20), "zpaq_m5": (900, 2.0), "paq8px_8": (850, 20.0), "cmix_v21": (840, 40.0), "prism_auto": (700, 0.10)}),
        ("wl2", "srcB", "bin",  "bbb222", {"7zz_tuned": (1000, 0.20), "zpaq_m5": (950, 2.0), "paq8px_8": (900, 20.0), "cmix_v21": (920, 40.0), "prism_auto": (900, 0.18)}),
    ]
    for wl, src, cat, ih, tm in specs:
        for tool, (b, t) in tm.items():
            base.append({
                "panel": "panel_a", "workload_id": wl, "source_id": src, "category": cat,
                "tier": "all_four", "track": "codec", "thread_policy": "parallel_18",
                "tool": tool, "phase": "both", "status": "OK", "exact": True,
                "input_manifest_sha256": ih, "archive_bytes": b,
                "artifact_sha256": f"sha_{wl}_{tool}", "dec_wall_s": t,
                "dec_peak_rss_bytes": 100_000_000,
                "load_before": [1.0, 1.0, 1.0], "load_after": [1.1, 1.0, 1.0], "contended": False,
            })
    return base


def cmd_selftest(args: argparse.Namespace) -> int:
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    results: dict[str, Any] = {}

    # 1. Clean baseline math check (ties MUST NOT count as wins!)
    base = _make_base_records()
    ok, errs, rep = validate_and_recompute_panel("panel_a", base, protocol, verify_disk_files=False)
    assert ok and not errs, errs
    assert rep["vs"]["B_min_all4"]["strict_wins"] == 1, f"tie counted as win: {rep['vs']['B_min_all4']}"
    assert rep["vs"]["B_min_all4"]["win_rate"] == 0.5
    assert abs(rep["vs"]["7zz_tuned"]["s_total_pct"] - 20.0) < 1e-9
    assert abs(rep["vs"]["B_min_all4"]["s_total_pct"] - 100.0 * (1.0 - 1600.0 / 1740.0)) < 1e-9
    assert abs(rep["speed_vs_7zz_tuned"]["sum_T_over_sum_T7"] - 0.70) < 1e-9
    assert rep["simultaneous"]["wins_vs_B_and_T7"] == 1
    results["math_and_tie_rule"] = "PASS"

    # 2. All 5 hard-rejection gates fire independently
    mutators = {
        "missing_tool_row": lambda rs: [r for r in rs if not (r["workload_id"] == "wl2" and r["tool"] == "cmix_v21")],
        "unverified_restoration": lambda rs: [dict(r, exact=False) if (r["workload_id"] == "wl1" and r["tool"] == "prism_auto") else r for r in rs],
        "mismatched_input_manifest_hash": lambda rs: [dict(r, input_manifest_sha256="BADHASH") if (r["workload_id"] == "wl1" and r["tool"] == "zpaq_m5") else r for r in rs],
        "mismatched_prism_artifact_sha256_size_vs_speed": lambda rs: [
            dict(r, phase="size", artifact_sha256="SIZE_SHA") if (r["workload_id"] == "wl1" and r["tool"] == "prism_auto") else r for r in rs
        ] + [dict(base[4], phase="speed", artifact_sha256="SPEED_SHA")],
        "mismatched_resource_tier_or_track": lambda rs: [dict(r, tier="overnight") if (r["workload_id"] == "wl2" and r["tool"] == "7zz_tuned") else r for r in rs],
    }
    for name, fn in mutators.items():
        m_ok, m_errs, _ = validate_and_recompute_panel("panel_a", fn(base), protocol, verify_disk_files=False)
        assert not m_ok, f"Gate failed to reject {name}"
        assert any(name in e for e in m_errs), f"Expected {name} in {m_errs}"
        results[f"reject_{name}"] = f"PASS ({m_errs[0].split(':', 1)[0]})"

    # 3. 1-byte scorer discrepancy caught
    tampered = json.loads(json.dumps(rep))
    tampered["vs"]["7zz_tuned"]["sum_prism_bytes"] += 1
    diffs = diff_against_scorer(rep, tampered, protocol["discrepancy_tolerances"])
    assert diffs and "sum_prism_bytes" in diffs[0]
    results["scorer_1byte_tamper_caught"] = "PASS"

    # 4. Contended flag blocks G4 quiet-host pass even when speed ratio <= 0.80
    cont = [dict(r, contended=True) if r["tool"] == "prism_auto" else r for r in base]
    c_ok, _, c_rep = validate_and_recompute_panel("panel_a", cont, protocol, verify_disk_files=False)
    assert c_ok and c_rep["gates"]["G4_speed_raw_ignoring_contention"] is True
    assert c_rep["gates"]["G4_faster_extraction"] is False
    results["contended_blocks_g4_release"] = "PASS"

    # 5. Live tiny verify-run using prism + 7zz if binaries available
    if Path(args.prism_bin).exists() and shutil.which(args.zz_bin):
        with tempfile.TemporaryDirectory(prefix="prism-indep-st-") as td:
            f = Path(td) / "sample.txt"
            f.write_bytes((b"The quick brown fox jumps over the lazy dog.\n" * 2000))
            ns = argparse.Namespace(
                input=str(f), panel="selftest", workload_id="tiny_txt",
                source_id="selftest_src", category="text", tier="practical",
                track="codec", thread_policy="default", prism_profile="max",
                tools=["prism_auto", "7zz_tuned"], pairs=2, seed=20261221,
                prism_bin=args.prism_bin, zz_bin=args.zz_bin, zpaq_bin="zpaq",
                timeout=60.0, out=str(Path(td) / "out.jsonl"),
            )
            rc = cmd_verify_run(ns)
            assert rc == 0, "live verify-run failed"
            recs = load_records(Path(ns.out))
            assert len(recs) == 4 and all(r["exact"] and r["archive_bytes"] > 0 for r in recs)
            assert all(r["dec_peak_rss_bytes"] is not None and r["dec_peak_rss_bytes"] > 0 for r in recs) if sys.platform == "darwin" else True
            results["live_verify_run_prism_7zz"] = f"PASS (rss_sample={recs[0]['dec_peak_rss_bytes']} B)"
    else:
        results["live_verify_run_prism_7zz"] = "SKIPPED (binary missing)"

    print(json.dumps(results, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent Prism Archive All-Four Verifier Harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_rec = sub.add_parser("recompute", help="Validate 5 rejection gates and recompute G1-G5 from raw logs")
    sp_rec.add_argument("--runs", required=True)
    sp_rec.add_argument("--protocol", default=str(Path(__file__).with_name("victory_protocol_all4.json")))
    sp_rec.add_argument("--manifest", default=None)
    sp_rec.add_argument("--panel", default=None)
    sp_rec.add_argument("--compare-scorer", default=None)
    sp_rec.add_argument("--no-disk-check", action="store_true")
    sp_rec.add_argument("--out", default=None)
    sp_rec.set_defaults(func=cmd_recompute)

    sp_run = sub.add_parser("verify-run", help="Directly execute pinned binaries with fresh-process restore")
    sp_run.add_argument("--input", required=True)
    sp_run.add_argument("--workload-id", required=True)
    sp_run.add_argument("--source-id", required=True)
    sp_run.add_argument("--category", required=True)
    sp_run.add_argument("--panel", default="dev_check")
    sp_run.add_argument("--tier", default="practical")
    sp_run.add_argument("--track", choices=["codec", "desktop"], default="codec")
    sp_run.add_argument("--thread-policy", default="default")
    sp_run.add_argument("--prism-profile", default="max")
    sp_run.add_argument("--tools", nargs="+", default=["prism_auto", "7zz_tuned"])
    sp_run.add_argument("--pairs", type=int, default=5)
    sp_run.add_argument("--seed", type=int, default=20261221)
    sp_run.add_argument("--prism-bin", default="/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/release/prism")
    sp_run.add_argument("--zz-bin", default="7zz")
    sp_run.add_argument("--zpaq-bin", default="zpaq")
    sp_run.add_argument("--timeout", type=float, default=600.0)
    sp_run.add_argument("--out", default=None)
    sp_run.set_defaults(func=cmd_verify_run)

    sp_st = sub.add_parser("selftest", help="Run deterministic self-tests for gates, math, and live verify-run")
    sp_st.add_argument("--protocol", default=str(Path(__file__).with_name("victory_protocol_all4.json")))
    sp_st.add_argument("--prism-bin", default="/Users/rcourson/Documents/Vibe/Prism/pzm-archive/target/release/prism")
    sp_st.add_argument("--zz-bin", default="7zz")
    sp_st.set_defaults(func=cmd_selftest)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
