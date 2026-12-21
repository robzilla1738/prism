#!/usr/bin/env python3
"""Strict, hard-rejecting All-Four Competition Scorer (7-Zip, ZPAQ, PAQ8PX, cmix, Prism).

Enforces all 5 mandatory integrity gates (§3.1 & §3.4-3.6):
  (a) MISSING_TOOL_ROW        — every required entrant must be present per workload.
  (b) UNVERIFIED_RESTORATION  — status == 'OK' and restore_verified is True on every row.
  (c) INPUT_MANIFEST_MISMATCH — input_manifest_sha256 (and tar_stream_sha256 on codec
                                track) must match identically across all entrants on a workload.
  (d) ARTIFACT_SHA_MISMATCH   — size row and speed row(s) for Prism (and any entrant)
                                must carry the EXACT same artifact_sha256!
  (e) TIER_MISMATCH           — entrants compared on a workload must share the same
                                declared comparison_tier (no mixing research vs practical).

Outputs summary ratios against each of the four rivals and per-workload best B=min(R_j),
separating fixed automatic Prism config from optional best-of-prespecified settings.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REQUIRED_FAMILIES = ("7zz", "zpaq", "paq8px", "cmix", "prism")


class ScoringError(ValueError):
    """Hard rejection error with machine-readable code."""

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def entrant_family(rival_id: str) -> str:
    rid = rival_id.lower()
    if rid.startswith("7zz"):
        return "7zz"
    if rid.startswith("zpaq"):
        return "zpaq"
    if rid.startswith("paq8px"):
        return "paq8px"
    if rid.startswith("cmix"):
        return "cmix"
    if rid.startswith("prism"):
        return "prism"
    return rid


def validate_and_score(bundle: dict) -> dict:
    track = bundle.get("track")
    if track not in ("codec", "desktop"):
        raise ScoringError("INVALID_TRACK", f"Expected track in ('codec','desktop'), got {track!r}")
    workloads = bundle.get("workloads")
    if not isinstance(workloads, list) or not workloads:
        raise ScoringError("EMPTY_WORKLOADS", "No workloads present in bundle")

    required_tier = bundle.get("comparison_tier")
    if not required_tier:
        raise ScoringError("TIER_MISMATCH", "Bundle missing top-level comparison_tier")

    per_workload = []
    tot_prism = 0
    tot_rivals: Dict[str, int] = {f: 0 for f in ("7zz", "zpaq", "paq8px", "cmix")}
    tot_best_r = 0
    tot_t_prism = 0.0
    tot_t_7zz = 0.0
    wins_vs_best = 0
    simul_wins_vs_7zz = 0
    simul_wins_vs_all4 = 0
    speedups_vs_7zz = []
    ratios_t_over_t7 = []
    cat_totals_prism: Dict[str, int] = {}
    cat_totals_best: Dict[str, int] = {}
    unit_savings_vs_best = []
    unit_savings_vs_7zz = []

    for wl in workloads:
        wid = wl.get("workload_id", "<unnamed>")
        cat = wl.get("category", "uncategorized")
        rows = wl.get("rows", [])
        if not rows:
            raise ScoringError("MISSING_TOOL_ROW", f"{wid}: zero rows")

        # Separate primary size/speed rows per family (allow optional fast_extract_7zz row)
        by_family: Dict[str, List[dict]] = {}
        fast_7zz_rows: List[dict] = []
        for r in rows:
            if r.get("is_fast_extract_7zz"):
                fast_7zz_rows.append(r)
                continue
            fam = entrant_family(r.get("rival", ""))
            by_family.setdefault(fam, []).append(r)

        # Gate (a): missing tool rows
        missing = [f for f in REQUIRED_FAMILIES if f not in by_family]
        if missing:
            raise ScoringError("MISSING_TOOL_ROW", f"{wid}: missing required entrant(s): {missing}")

        # Pick canonical row per family (for Prism prefer config_mode=='auto_fixed' if multiple)
        chosen: Dict[str, dict] = {}
        for fam in REQUIRED_FAMILIES:
            cands = by_family[fam]
            if fam == "prism":
                auto_cands = [c for c in cands if c.get("config_mode", "auto_fixed") == "auto_fixed"]
                chosen[fam] = auto_cands[0] if auto_cands else cands[0]
            else:
                chosen[fam] = cands[0]

        # Validate ALL rows (including fast_7zz_rows & optional extra prism rows)
        all_rows = list(chosen.values()) + fast_7zz_rows
        ref_manifest = None
        ref_tar_sha = None
        for r in all_rows:
            rid = r.get("rival", "<unknown>")
            # Gate (b): unverified restoration
            if r.get("status") != "OK" or r.get("restore_verified") is not True:
                raise ScoringError(
                    "UNVERIFIED_RESTORATION",
                    f"{wid}/{rid}: status={r.get('status')!r} restore_verified={r.get('restore_verified')!r}",
                )
            # Gate (c): input manifest hash (+ tar_stream_sha256 on codec track)
            msha = r.get("input_manifest_sha256")
            if not msha:
                raise ScoringError("INPUT_MANIFEST_MISMATCH", f"{wid}/{rid}: missing input_manifest_sha256")
            if ref_manifest is None:
                ref_manifest = msha
            elif msha != ref_manifest:
                raise ScoringError(
                    "INPUT_MANIFEST_MISMATCH",
                    f"{wid}/{rid}: manifest {msha[:12]} != ref {ref_manifest[:12]}",
                )
            if track == "codec":
                tsha = r.get("tar_stream_sha256")
                if not tsha:
                    raise ScoringError("INPUT_MANIFEST_MISMATCH", f"{wid}/{rid}: codec track requires tar_stream_sha256")
                if ref_tar_sha is None:
                    ref_tar_sha = tsha
                elif tsha != ref_tar_sha:
                    raise ScoringError(
                        "INPUT_MANIFEST_MISMATCH",
                        f"{wid}/{rid}: tar_stream_sha256 {tsha[:12]} != ref {ref_tar_sha[:12]}",
                    )
            # Gate (d): exact artifact SHA-256 parity between size & speed rows
            asha = r.get("artifact_sha256")
            s_asha = r.get("size_artifact_sha256", asha)
            t_asha = r.get("speed_artifact_sha256", asha)
            if not asha or not s_asha or not t_asha or not (asha == s_asha == t_asha):
                raise ScoringError(
                    "ARTIFACT_SHA_MISMATCH",
                    f"{wid}/{rid}: artifact_sha256={asha!r} size={s_asha!r} speed={t_asha!r}",
                )
            # Gate (e): matching comparison tier AND track
            rtier = r.get("comparison_tier")
            if rtier != required_tier:
                raise ScoringError(
                    "TIER_MISMATCH",
                    f"{wid}/{rid}: comparison_tier={rtier!r} != bundle tier {required_tier!r}",
                )
            rtrack = r.get("track")
            if rtrack is not None and rtrack != track:
                raise ScoringError(
                    "TIER_MISMATCH",
                    f"{wid}/{rid}: row track={rtrack!r} != bundle track {track!r}",
                )
            # Sanity check numeric fields
            b = r.get("archive_bytes")
            dt = r.get("decode_wall_s")
            if not isinstance(b, int) or b <= 0:
                raise ScoringError("INVALID_BYTES", f"{wid}/{rid}: archive_bytes={b!r}")
            if not isinstance(dt, (int, float)) or dt <= 0:
                raise ScoringError("INVALID_TIME", f"{wid}/{rid}: decode_wall_s={dt!r}")

        p = chosen["prism"]
        p_bytes = p["archive_bytes"]
        p_dec = float(p["decode_wall_s"])
        r_bytes = {f: chosen[f]["archive_bytes"] for f in ("7zz", "zpaq", "paq8px", "cmix")}
        r_dec = {f: float(chosen[f]["decode_wall_s"]) for f in ("7zz", "zpaq", "paq8px", "cmix")}
        best_r_fam, best_r_bytes = min(r_bytes.items(), key=lambda kv: kv[1])
        min_r_dec = min(r_dec.values())

        tot_prism += p_bytes
        for f, vb in r_bytes.items():
            tot_rivals[f] += vb
        tot_best_r += best_r_bytes
        tot_t_prism += p_dec
        tot_t_7zz += r_dec["7zz"]

        # Ties do NOT count as wins!
        is_size_win = p_bytes < best_r_bytes
        is_faster_7zz = p_dec < r_dec["7zz"]
        is_faster_all4 = p_dec < min_r_dec
        if is_size_win:
            wins_vs_best += 1
        if is_size_win and is_faster_7zz:
            simul_wins_vs_7zz += 1
        if is_size_win and is_faster_all4:
            simul_wins_vs_all4 += 1

        sav_best = 1.0 - (p_bytes / best_r_bytes)
        sav_7zz = 1.0 - (p_bytes / r_bytes["7zz"])
        unit_savings_vs_best.append(sav_best)
        unit_savings_vs_7zz.append(sav_7zz)
        cat_totals_prism[cat] = cat_totals_prism.get(cat, 0) + p_bytes
        cat_totals_best[cat] = cat_totals_best.get(cat, 0) + best_r_bytes
        speedups_vs_7zz.append(r_dec["7zz"] / p_dec)
        ratios_t_over_t7.append(p_dec / r_dec["7zz"])

        per_workload.append({
            "workload_id": wid,
            "category": cat,
            "prism_bytes": p_bytes,
            "prism_artifact_sha256": p["artifact_sha256"],
            "prism_config_mode": p.get("config_mode", "auto_fixed"),
            "prism_decode_wall_s": p_dec,
            "rival_bytes": r_bytes,
            "rival_decode_wall_s": r_dec,
            "best_rival": best_r_fam,
            "best_rival_bytes": best_r_bytes,
            "saving_vs_best_pct": round(100.0 * sav_best, 4),
            "saving_vs_7zz_pct": round(100.0 * sav_7zz, 4),
            "speedup_vs_7zz": round(r_dec["7zz"] / p_dec, 4),
            "size_win_vs_best": is_size_win,
            "simul_win_vs_7zz": is_size_win and is_faster_7zz,
            "simul_win_vs_all4": is_size_win and is_faster_all4,
            "fast_7zz_decode_wall_s": float(fast_7zz_rows[0]["decode_wall_s"]) if fast_7zz_rows else None,
        })

    n = len(per_workload)
    sorted_t_ratios = sorted(ratios_t_over_t7)
    # Linear interpolation percentile matching victory_protocol_all4.json
    if n == 1:
        p95_val = sorted_t_ratios[0]
    else:
        pos = 0.95 * (n - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        p95_val = sorted_t_ratios[lo] + (pos - lo) * (sorted_t_ratios[hi] - sorted_t_ratios[lo])
    cat_means = [1.0 - (cat_totals_prism[c] / cat_totals_best[c]) for c in cat_totals_prism]

    return {
        "schema_version": 1,
        "verdict": "VALID_BUNDLE",
        "track": track,
        "comparison_tier": required_tier,
        "workload_count": n,
        "totals": {
            "prism_bytes": tot_prism,
            "rival_bytes": tot_rivals,
            "best_per_workload_rival_bytes": tot_best_r,
            "prism_decode_wall_s": round(tot_t_prism, 6),
            "7zz_decode_wall_s": round(tot_t_7zz, 6),
        },
        "metrics": {
            "agg_saving_vs_7zz_pct": round(100.0 * (1.0 - tot_prism / tot_rivals["7zz"]), 4),
            "agg_saving_vs_zpaq_pct": round(100.0 * (1.0 - tot_prism / tot_rivals["zpaq"]), 4),
            "agg_saving_vs_paq8px_pct": round(100.0 * (1.0 - tot_prism / tot_rivals["paq8px"]), 4),
            "agg_saving_vs_cmix_pct": round(100.0 * (1.0 - tot_prism / tot_rivals["cmix"]), 4),
            "agg_saving_vs_best_pct": round(100.0 * (1.0 - tot_prism / tot_best_r), 4),
            "median_saving_vs_best_pct": round(100.0 * statistics.median(unit_savings_vs_best), 4),
            "equal_category_mean_saving_vs_best_pct": round(100.0 * statistics.fmean(cat_means), 4),
            "win_rate_vs_best_pct": round(100.0 * wins_vs_best / n, 2),
            "simul_win_rate_vs_7zz_pct": round(100.0 * simul_wins_vs_7zz / n, 2),
            "simul_win_rate_vs_all4_pct": round(100.0 * simul_wins_vs_all4 / n, 2),
            "agg_restore_ratio_vs_7zz": round(tot_t_prism / tot_t_7zz, 4),
            "paired_median_speedup_vs_7zz": round(statistics.median(speedups_vs_7zz), 4),
            "p95_restore_ratio_vs_7zz": round(p95_val, 4),
        },
        "workloads": per_workload,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Strict rejecting all-four scorer")
    ap.add_argument("--input", required=True, help="Input bundle JSON")
    ap.add_argument("--output", default=None, help="Optional output JSON report")
    args = ap.parse_args()
    bundle = json.loads(Path(args.input).read_text(encoding="utf-8"))
    try:
        res = validate_and_score(bundle)
    except ScoringError as e:
        print(f"REJECTED: {e}", file=sys.stderr)
        return 2
    txt = json.dumps(res, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(txt, encoding="utf-8")
    else:
        print(txt, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
