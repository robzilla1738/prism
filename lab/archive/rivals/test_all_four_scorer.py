#!/usr/bin/env python3
"""Automated unit tests verifying all 5 hard-rejection gates in all_four_scorer.py."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import all_four_scorer as sc


def valid_bundle() -> dict:
    def row(rival: str, b: int, dt: float, asha: str) -> dict:
        return {
            "rival": rival,
            "status": "OK",
            "restore_verified": True,
            "input_manifest_sha256": "aaa111",
            "tar_stream_sha256": "bbb222",
            "artifact_sha256": asha,
            "size_artifact_sha256": asha,
            "speed_artifact_sha256": asha,
            "comparison_tier": "all4_panel_encode",
            "archive_bytes": b,
            "decode_wall_s": dt,
            "config_mode": "auto_fixed",
        }

    return {
        "track": "codec",
        "comparison_tier": "all4_panel_encode",
        "workloads": [
            {
                "workload_id": "w1",
                "category": "code",
                "rows": [
                    row("7zz-solid-256m-extsort-fb273", 1000, 0.10, "s7"),
                    row("zpaq-m5", 900, 0.50, "sz"),
                    row("paq8px-l8", 850, 20.0, "sp"),
                    row("cmix-v21", 840, 100.0, "sc"),
                    row("prism:auto", 790, 0.06, "spr"),
                ],
            }
        ],
    }


def expect_reject(mutator, expected_code: str, label: str) -> None:
    b = valid_bundle()
    mutator(b)
    try:
        sc.validate_and_score(b)
    except sc.ScoringError as e:
        if e.code != expected_code:
            raise AssertionError(f"{label}: expected {expected_code}, got {e.code} ({e.message})")
        print(f"PASS {label}: rejected with [{e.code}] {e.message}")
        return
    raise AssertionError(f"{label}: expected rejection [{expected_code}], but bundle PASSED!")


def main() -> int:
    # Sanity: valid bundle passes and computes expected metrics
    out = sc.validate_and_score(valid_bundle())
    assert out["verdict"] == "VALID_BUNDLE"
    assert out["metrics"]["win_rate_vs_best_pct"] == 100.0
    assert out["metrics"]["simul_win_rate_vs_7zz_pct"] == 100.0
    assert out["metrics"]["simul_win_rate_vs_all4_pct"] == 100.0
    print("PASS valid_bundle: accepted")

    # (a) missing tool row
    expect_reject(lambda b: b["workloads"][0]["rows"].pop(3), "MISSING_TOOL_ROW", "gate_a_missing_cmix")
    # (b) unverified restoration
    expect_reject(lambda b: b["workloads"][0]["rows"][4].update({"restore_verified": False}), "UNVERIFIED_RESTORATION", "gate_b_unverified_restore")
    # (c) mismatched input manifest hash (+ tar_stream_sha256)
    expect_reject(lambda b: b["workloads"][0]["rows"][2].update({"input_manifest_sha256": "deadbeef"}), "INPUT_MANIFEST_MISMATCH", "gate_c_manifest_mismatch")
    expect_reject(lambda b: b["workloads"][0]["rows"][2].update({"tar_stream_sha256": "cafebabe"}), "INPUT_MANIFEST_MISMATCH", "gate_c_tar_sha_mismatch")
    # (d) mismatched Prism artifact_sha256 between size & speed rows
    expect_reject(lambda b: b["workloads"][0]["rows"][4].update({"speed_artifact_sha256": "different_artifact"}), "ARTIFACT_SHA_MISMATCH", "gate_d_artifact_sha_mismatch")
    # (e) mismatched resource tier + mismatched track
    expect_reject(lambda b: b["workloads"][0]["rows"][1].update({"comparison_tier": "practical"}), "TIER_MISMATCH", "gate_e_tier_mismatch")
    expect_reject(lambda b: b["workloads"][0]["rows"][1].update({"track": "desktop"}), "TIER_MISMATCH", "gate_e_track_mismatch")

    # Check linear-interpolated p95 on n=3 matches victory_protocol_all4.json
    b3 = valid_bundle()
    b3["workloads"].append(copy.deepcopy(b3["workloads"][0]))
    b3["workloads"].append(copy.deepcopy(b3["workloads"][0]))
    b3["workloads"][0]["workload_id"] = "w1"; b3["workloads"][0]["rows"][4]["decode_wall_s"] = 0.0864
    b3["workloads"][1]["workload_id"] = "w2"; b3["workloads"][1]["rows"][4]["decode_wall_s"] = 0.0868
    b3["workloads"][2]["workload_id"] = "w3"; b3["workloads"][2]["rows"][4]["decode_wall_s"] = 0.10925
    out3 = sc.validate_and_score(b3)
    assert abs(out3["metrics"]["p95_restore_ratio_vs_7zz"] - 1.0700) < 0.001, out3["metrics"]["p95_restore_ratio_vs_7zz"]
    print(f"PASS p95_linear_interp: {out3['metrics']['p95_restore_ratio_vs_7zz']}")

    print("ALL 5/5 REJECTION GATES (+ valid + tar_sha) PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
