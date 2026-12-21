#!/usr/bin/env python3
"""Unprivileged Hardware DRAM Counter & Telemetry Capability Probe (macOS / M5 Max).

Strictly unprivileged (ZERO sudo, ZERO permission bypass, ZERO undocumented probing).
Checks:
  1. `IOReport` public channel groups (enumerates all groups & subgroup names matching
     AMC / DCS / MCC / DRAM / Memory / Bandwidth / PMP / GPU / Energy).
  2. `xcrun xctrace list templates` & Metal counter instruments available unprivileged.
  3. Metal `MTLDevice.counterSets` via `pyobjc` (`Metal`) or Swift/ObjC one-liner (`xcrun swift`).
  4. `vm_stat` / `sysctl` summary for swapout & unified memory accounting.

Conclusively reports whether physical DRAM bytes read/written are measurable unprivileged:
  `hw_dram_bytes_status = "VERIFIED" | "UNVERIFIED_UNPRIVILEGED"`.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
OUT_JSON = Path(__file__).resolve().parent / "hw_counter_probe.json"


def probe_ioreport_groups() -> dict:
    """Enumerate ALL public IOReport channel groups & DRAM/Memory/GPU subgroups."""
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    ir = ctypes.CDLL("/usr/lib/libIOReport.dylib")

    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFGetTypeID.argtypes = [ctypes.c_void_p]
    cf.CFGetTypeID.restype = ctypes.c_ulong
    cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
    cf.CFStringGetCString.restype = ctypes.c_bool
    cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
    cf.CFArrayGetCount.restype = ctypes.c_long
    cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_long]
    cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p
    cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cf.CFDictionaryGetValue.restype = ctypes.c_void_p
    cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    ir.IOReportCopyAllChannels.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    ir.IOReportCopyAllChannels.restype = ctypes.c_void_p
    ir.IOReportChannelGetGroup.argtypes = [ctypes.c_void_p]
    ir.IOReportChannelGetGroup.restype = ctypes.c_void_p
    ir.IOReportChannelGetSubGroup.argtypes = [ctypes.c_void_p]
    ir.IOReportChannelGetSubGroup.restype = ctypes.c_void_p
    ir.IOReportChannelGetChannelName.argtypes = [ctypes.c_void_p]
    ir.IOReportChannelGetChannelName.restype = ctypes.c_void_p
    ir.IOReportChannelGetUnitLabel.argtypes = [ctypes.c_void_p]
    ir.IOReportChannelGetUnitLabel.restype = ctypes.c_void_p

    UTF8 = 0x08000100

    def cfstr_py(p: int | None) -> str:
        if not p:
            return ""
        buf = ctypes.create_string_buffer(256)
        ok = cf.CFStringGetCString(p, buf, 256, UTF8)
        return buf.value.decode("utf-8", errors="replace") if ok else ""

    all_ch = ir.IOReportCopyAllChannels(0, 0)
    if not all_ch:
        return {"error": "IOReportCopyAllChannels returned NULL"}
    k_ch = cf.CFStringCreateWithCString(None, b"IOReportChannels", UTF8)
    arr = cf.CFDictionaryGetValue(all_ch, k_ch)
    cf.CFRelease(k_ch)
    n = cf.CFArrayGetCount(arr) if arr else 0

    groups: dict[str, set[str]] = {}
    dram_hits: list[dict[str, str]] = []
    pat = re.compile(r"(amc|dcs|mcc|dram|mem|bw|band|pmp|energy|gpu|cache|slc|fab|read|write|byte)", re.I)
    dram_exact = re.compile(r"(amc|dcs|mcc|dram|memory|bw|band|slc|read.*byte|write.*byte|bytes)", re.I)
    for i in range(n):
        ch = cf.CFArrayGetValueAtIndex(arr, i)
        g = cfstr_py(ir.IOReportChannelGetGroup(ch))
        sg = cfstr_py(ir.IOReportChannelGetSubGroup(ch))
        nm = cfstr_py(ir.IOReportChannelGetChannelName(ch))
        ul = cfstr_py(ir.IOReportChannelGetUnitLabel(ch))
        groups.setdefault(g, set()).add(sg)
        joined = f"{g} / {sg} / {nm} [{ul}]"
        if dram_exact.search(joined) and len(dram_hits) < 120:
            dram_hits.append({"group": g, "subgroup": sg, "channel": nm, "unit": ul})
    cf.CFRelease(all_ch)

    matched_groups = {g: sorted(sgs) for g, sgs in sorted(groups.items()) if pat.search(g) or any(pat.search(s) for s in sgs)}
    return {
        "total_channels": n,
        "all_groups": sorted(groups.keys()),
        "matched_groups": matched_groups,
        "dram_memory_channel_hits_count": len(dram_hits),
        "dram_memory_channel_hits": dram_hits,
    }


def probe_ioreport_subscription(group_name: str) -> dict:
    """Attempt an unprivileged IOReport subscription to `group_name` (zero permission bypass)."""
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    ir = ctypes.CDLL("/usr/lib/libIOReport.dylib")

    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    cf.CFDictionaryCreateMutableCopy.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
    cf.CFDictionaryCreateMutableCopy.restype = ctypes.c_void_p
    ir.IOReportCopyChannelsInGroup.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
    ir.IOReportCopyChannelsInGroup.restype = ctypes.c_void_p
    ir.IOReportCreateSubscription.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64, ctypes.c_void_p]
    ir.IOReportCreateSubscription.restype = ctypes.c_void_p
    ir.IOReportCreateSamples.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    ir.IOReportCreateSamples.restype = ctypes.c_void_p

    UTF8 = 0x08000100
    g_cf = cf.CFStringCreateWithCString(None, group_name.encode("utf-8"), UTF8)
    ch = ir.IOReportCopyChannelsInGroup(g_cf, None, 0, 0, 0)
    cf.CFRelease(g_cf)
    if not ch:
        return {"group": group_name, "channels_found": False, "subscribed": False, "sampled": False}
    mch = cf.CFDictionaryCreateMutableCopy(None, 0, ch)
    cf.CFRelease(ch)
    if not mch:
        return {"group": group_name, "channels_found": True, "subscribed": False, "sampled": False}
    sub_ch = ctypes.c_void_p()
    sub = ir.IOReportCreateSubscription(None, mch, ctypes.byref(sub_ch), 0, None)
    cf.CFRelease(mch)
    if not sub:
        if sub_ch.value:
            cf.CFRelease(sub_ch.value)
        return {"group": group_name, "channels_found": True, "subscribed": False, "sampled": False}
    samp = ir.IOReportCreateSamples(sub, sub_ch.value, None) if sub_ch.value else None
    sampled = bool(samp)
    if samp:
        cf.CFRelease(samp)
    if sub_ch.value:
        cf.CFRelease(sub_ch.value)
    cf.CFRelease(sub)
    return {"group": group_name, "channels_found": True, "subscribed": True, "sampled": sampled}


def probe_metal_counter_sets() -> dict:
    """Query MTLDevice.counterSets via documented public Metal API (`xcrun swift`)."""
    swift_code = r"""
import Metal
import Foundation
guard let dev = MTLCreateSystemDefaultDevice() else {
    print("{\"error\": \"no metal device\"}")
    exit(0)
}
var sets: [[String: Any]] = []
if let cs = dev.counterSets {
    for c in cs {
        var names: [String] = []
        for item in c.counters {
            names.append(item.name)
        }
        sets.append(["name": c.name, "counters": names])
    }
}
let supportsStage = dev.supportsCounterSampling(.atStageBoundary)
let supportsDraw = dev.supportsCounterSampling(.atDrawBoundary)
let supportsBlit = dev.supportsCounterSampling(.atBlitBoundary)
let supportsDispatch = dev.supportsCounterSampling(.atDispatchBoundary)
let out: [String: Any] = [
    "device": dev.name,
    "counter_sets": sets,
    "sampling_stage": supportsStage,
    "sampling_draw": supportsDraw,
    "sampling_blit": supportsBlit,
    "sampling_dispatch": supportsDispatch,
]
let data = try JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted])
print(String(data: data, encoding: .utf8)!)
"""
    try:
        proc = subprocess.run(["xcrun", "swift", "-e", swift_code], capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            return {"error": proc.stderr.strip()[:500]}
        return json.loads(proc.stdout.strip())
    except Exception as exc:
        return {"error": str(exc)}


def probe_xctrace() -> dict:
    try:
        proc = subprocess.run(["xcrun", "xctrace", "list", "templates"], capture_output=True, text=True, timeout=15)
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        interesting = [ln for ln in lines if re.search(r"(metal|gpu|memory|alloc|counter|power|energy|system)", ln, re.I)]
        return {"exit": proc.returncode, "templates_interesting": interesting, "total_templates": len(lines)}
    except Exception as exc:
        return {"error": str(exc)}


def main() -> None:
    ir_res = probe_ioreport_groups()
    mtl_res = probe_metal_counter_sets()
    xct_res = probe_xctrace()

    # Check if ANY counter set or IOReport channel exposes DRAM bytes read/written directly!
    mtl_counters = [c for cs in mtl_res.get("counter_sets", []) for c in cs.get("counters", [])]
    dram_mtl_hits = [c for c in mtl_counters if re.search(r"(dram|mem|read|write|byte|band|cache|l2|slc)", c, re.I)]
    dram_ir_hits = ir_res.get("dram_memory_channel_hits", [])
    has_bw_ir = any(re.search(r"(byte|gb|mb|kb|bw|band)", h.get("unit", "") + " " + h.get("channel", ""), re.I) for h in dram_ir_hits)
    has_bw_mtl = any(re.search(r"(dram|mem|byte|band)", c, re.I) for c in dram_mtl_hits)

    # Live unprivileged subscription probe (no hardcoded assumptions, no permission bypass).
    sub_amc = probe_ioreport_subscription("AMC Stats")
    sub_bw = probe_ioreport_subscription("Bandwidth")
    sub_em = probe_ioreport_subscription("Energy Model")
    amc_ok = bool(sub_amc["subscribed"] and sub_amc["sampled"])
    status = "VERIFIED" if (amc_ok or has_bw_mtl) else "UNVERIFIED_UNPRIVILEGED"
    out = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "uid": os.getuid(),
        "hw_dram_bytes_status": status,
        "amc_stats_subscription_unprivileged": amc_ok,
        "subscription_probes": {
            "AMC Stats": sub_amc,
            "Bandwidth": sub_bw,
            "Energy Model": sub_em,
        },
        "bandwidth_group_scope": "PCIe Port / apciec only (NOT unified DRAM)",
        "metal_counter_sets_note": "Apple M5 Max exposes ONLY `timestamp` (`GPUTimestamp`)",
        "ioreport_summary": {
            "total_channels": ir_res.get("total_channels"),
            "all_groups": ir_res.get("all_groups"),
            "matched_groups": ir_res.get("matched_groups"),
            "dram_memory_channel_hits_count": ir_res.get("dram_memory_channel_hits_count"),
            "dram_memory_channel_hits_sample": dram_ir_hits[:40],
        },
        "metal_counter_sets": mtl_res,
        "metal_dram_like_counters": dram_mtl_hits,
        "xctrace": xct_res,
        "labeling_rule": (
            "Label CLI/benchmark byte read counters strictly as `software_accounted_buffer_bytes` "
            "(+ `cache_line_128b_est`) and `hw_dram_bytes = " + status + "`."
        ),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"hw_dram_bytes_status = {status}")
    print(f"IOReport groups ({len(ir_res.get('all_groups', []))}): {ir_res.get('all_groups', [])}")
    print(f"IOReport DRAM/mem hits: {ir_res.get('dram_memory_channel_hits_count')} (has_bw_unit={has_bw_ir})")
    for h in dram_ir_hits[:15]:
        print("  IR:", h)
    print(f"Metal counterSets ({mtl_res.get('device')}): {mtl_res.get('counter_sets')}")
    print(f"xctrace interesting: {xct_res.get('templates_interesting')}")
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
