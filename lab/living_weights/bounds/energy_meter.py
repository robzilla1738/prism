"""Unprivileged Apple Silicon energy meter via user-space macOS IOReport.

Uses standard /usr/lib/libIOReport.dylib ("Energy Model" group) with ZERO sudo
and ZERO access-control bypasses.

IMPORTANT MEASUREMENT HONESTY (empirically verified on M5 Max, macOS 27.2.1):
  - `GPU Energy` (unit `nJ`) ticks live at <=50 ms cadence and responds sharply
    to real Metal/MLX load (~0.9 W idle -> ~37-100 W under 4096x4096 BF16 GEMM).
  - `CPU Energy`, `PCPU`, `MCPU0`, `MCPU1`, `DRAM0`, `ANE0`, `GPU0` (unit `mJ`)
    stay frozen (delta == 0 across 3+ s) for unprivileged callers on macOS 27.2.1.
  - This module probes each rail dynamically: frozen/unavailable rails are
    reported as `None` with explicit status `"frozen_unprivileged"` (or
    `"unavailable"`). It NEVER reports GPU-rail energy as total SoC/wall energy!

Interfaces:
  - `EnergyMeter`: context manager with optional background trace sampling and
    `mark(name)` phase boundaries (`load`, `prefill`, `decode`, ...).
  - `measure_subprocess(cmd, ...)`: wraps any fresh subprocess command.
  - CLI: `python energy_meter.py --selftest` or `-- <cmd> [args...]`
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import threading
import time
from ctypes import (
    POINTER,
    byref,
    c_bool,
    c_char_p,
    c_int32,
    c_int64,
    c_uint32,
    c_uint64,
    c_void_p,
)
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

_UTF8 = 0x08000100

_UNIT_TO_JOULES = {
    "nJ": 1e-9,
    "uJ": 1e-6,
    "mJ": 1e-3,
    "J": 1.0,
}

# Canonical logical rail names -> IOReport "Energy Model" channel names.
RAIL_CHANNELS: dict[str, str] = {
    "gpu_energy": "GPU Energy",
    "cpu_energy": "CPU Energy",
    "dram_energy": "DRAM0",
    "ane_energy": "ANE0",
    "gpu0_mj": "GPU0",
    "pcpu_energy": "PCPU",
    "mcpu0_energy": "MCPU0",
    "mcpu1_energy": "MCPU1",
}

_WANTED_NAMES = set(RAIL_CHANNELS.values())
_NAME_TO_RAIL = {v: k for k, v in RAIL_CHANNELS.items()}
_TOP_LEVEL_RAILS = ("gpu_energy", "cpu_energy", "dram_energy", "ane_energy")


class _IOReportClient:
    """Thin ctypes wrapper around CoreFoundation + libIOReport.dylib."""

    def __init__(self) -> None:
        self._cf = ctypes.CDLL(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )
        self._ior = ctypes.CDLL("/usr/lib/libIOReport.dylib")
        cf, ior = self._cf, self._ior

        cf.CFStringCreateWithCString.argtypes = [c_void_p, c_char_p, c_uint32]
        cf.CFStringCreateWithCString.restype = c_void_p
        cf.CFStringGetCString.argtypes = [c_void_p, c_char_p, c_int64, c_uint32]
        cf.CFStringGetCString.restype = c_bool
        cf.CFDictionaryGetValue.argtypes = [c_void_p, c_void_p]
        cf.CFDictionaryGetValue.restype = c_void_p
        cf.CFArrayGetCount.argtypes = [c_void_p]
        cf.CFArrayGetCount.restype = c_int64
        cf.CFArrayGetValueAtIndex.argtypes = [c_void_p, c_int64]
        cf.CFArrayGetValueAtIndex.restype = c_void_p
        cf.CFRelease.argtypes = [c_void_p]
        cf.CFRelease.restype = None

        ior.IOReportCopyChannelsInGroup.argtypes = [
            c_void_p,
            c_void_p,
            c_uint64,
            c_uint64,
            c_uint64,
        ]
        ior.IOReportCopyChannelsInGroup.restype = c_void_p
        ior.IOReportCreateSubscription.argtypes = [
            c_void_p,
            c_void_p,
            POINTER(c_void_p),
            c_uint64,
            c_void_p,
        ]
        ior.IOReportCreateSubscription.restype = c_void_p
        ior.IOReportCreateSamples.argtypes = [c_void_p, c_void_p, c_void_p]
        ior.IOReportCreateSamples.restype = c_void_p
        ior.IOReportChannelGetChannelName.argtypes = [c_void_p]
        ior.IOReportChannelGetChannelName.restype = c_void_p
        ior.IOReportChannelGetUnitLabel.argtypes = [c_void_p]
        ior.IOReportChannelGetUnitLabel.restype = c_void_p
        ior.IOReportSimpleGetIntegerValue.argtypes = [c_void_p, c_int32]
        ior.IOReportSimpleGetIntegerValue.restype = c_int64

        self._lock = threading.Lock()
        self._arr_key = self._cfstr("IOReportChannels")
        grp = self._cfstr("Energy Model")
        ch = ior.IOReportCopyChannelsInGroup(grp, None, 0, 0, 0)
        cf.CFRelease(grp)
        if not ch:
            raise RuntimeError("IOReportCopyChannelsInGroup('Energy Model') returned NULL")
        self._subbed = c_void_p()
        self._sub = ior.IOReportCreateSubscription(None, ch, byref(self._subbed), 0, None)
        cf.CFRelease(ch)
        if not self._sub or not self._subbed.value:
            if self._sub:
                cf.CFRelease(self._sub)
            if self._subbed.value:
                cf.CFRelease(self._subbed)
            raise RuntimeError("IOReportCreateSubscription('Energy Model') failed")

    def _cfstr(self, s: str) -> int:
        p = self._cf.CFStringCreateWithCString(None, s.encode("utf-8"), _UTF8)
        if not p:
            raise RuntimeError(f"CFStringCreateWithCString failed for {s!r}")
        return p

    def _pystr(self, p: int | None) -> str:
        if not p:
            return ""
        buf = ctypes.create_string_buffer(256)
        if self._cf.CFStringGetCString(p, buf, 256, _UTF8):
            return buf.value.decode("utf-8", "replace")
        return ""

    def read_raw(self) -> tuple[float, dict[str, tuple[int, str]]]:
        """Return (monotonic_sec, {rail: (raw_int_value, unit_label)})."""
        with self._lock:
            t = time.perf_counter()
            sample = self._ior.IOReportCreateSamples(self._sub, self._subbed, None)
            if not sample:
                raise RuntimeError("IOReportCreateSamples returned NULL")
            try:
                arr = self._cf.CFDictionaryGetValue(sample, self._arr_key)
                if not arr:
                    return t, {}
                cnt = self._cf.CFArrayGetCount(arr)
                out: dict[str, tuple[int, str]] = {}
                for i in range(cnt):
                    item = self._cf.CFArrayGetValueAtIndex(arr, i)
                    name = self._pystr(self._ior.IOReportChannelGetChannelName(item))
                    if name in _WANTED_NAMES:
                        rail = _NAME_TO_RAIL[name]
                        unit = self._pystr(self._ior.IOReportChannelGetUnitLabel(item)).strip()
                        val = int(self._ior.IOReportSimpleGetIntegerValue(item, 0))
                        out[rail] = (val, unit)
                return t, out
            finally:
                self._cf.CFRelease(sample)

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_arr_key", None):
                self._cf.CFRelease(self._arr_key)
                self._arr_key = None
            if getattr(self, "_sub", None):
                self._cf.CFRelease(self._sub)
                self._sub = None
            if getattr(self, "_subbed", None) and self._subbed.value:
                self._cf.CFRelease(self._subbed)
                self._subbed = c_void_p()


_SHARED_CLIENT_LOCK = threading.Lock()
_SHARED_CLIENT: _IOReportClient | None = None
_RAIL_STATUS_CACHE: dict[str, str] | None = None


def _get_client() -> _IOReportClient:
    global _SHARED_CLIENT
    with _SHARED_CLIENT_LOCK:
        if _SHARED_CLIENT is None:
            _SHARED_CLIENT = _IOReportClient()
        return _SHARED_CLIENT


def _delta_joules(
    a: Mapping[str, tuple[int, str]],
    b: Mapping[str, tuple[int, str]],
    rail: str,
) -> tuple[float | None, bool]:
    """Return (joules_delta, reset_detected)."""
    if rail not in a or rail not in b:
        return None, False
    va, ua = a[rail]
    vb, ub = b[rail]
    if ua != ub or ua not in _UNIT_TO_JOULES:
        return None, False
    if vb < va:
        return None, True
    return (vb - va) * _UNIT_TO_JOULES[ua], False


def probe_rail_status(probe_sec: float = 0.25, force: bool = False) -> dict[str, str]:
    """Classify each Energy Model rail as live / frozen_unprivileged / unavailable."""
    global _RAIL_STATUS_CACHE
    if _RAIL_STATUS_CACHE is not None and not force:
        return dict(_RAIL_STATUS_CACHE)
    client = _get_client()
    _, s0 = client.read_raw()
    time.sleep(max(0.05, probe_sec))
    _, s1 = client.read_raw()
    status: dict[str, str] = {}
    for rail in RAIL_CHANNELS:
        if rail not in s0 or rail not in s1:
            status[rail] = "unavailable"
        elif s1[rail][0] > s0[rail][0]:
            status[rail] = "live"
        elif s1[rail][0] == s0[rail][0]:
            status[rail] = "frozen_unprivileged"
        else:
            status[rail] = "counter_reset"
    _RAIL_STATUS_CACHE = dict(status)
    return status


def measure_idle_baseline(duration_sec: float = 0.5) -> dict[str, Any]:
    """Measure short ambient idle power before launching a workload."""
    client = _get_client()
    t0, s0 = client.read_raw()
    time.sleep(max(0.05, duration_sec))
    t1, s1 = client.read_raw()
    dt = max(1e-9, t1 - t0)
    watts: dict[str, float | None] = {}
    for rail in _TOP_LEVEL_RAILS:
        dj, _ = _delta_joules(s0, s1, rail)
        watts[rail] = (dj / dt) if (dj is not None and dj > 0.0) else None
    return {
        "duration_sec": dt,
        "gpu_watts": watts["gpu_energy"],
        "cpu_watts": watts["cpu_energy"],
        "dram_watts": watts["dram_energy"],
        "ane_watts": watts["ane_energy"],
    }


def _scope_label(live_rails: list[str]) -> str:
    core = [r for r in _TOP_LEVEL_RAILS if r in live_rails]
    if core == ["gpu_energy"]:
        return "gpu_rail_only_ioreport_nj"
    if set(core) == set(_TOP_LEVEL_RAILS):
        return "cpu_gpu_dram_ane_ioreport"
    if not core:
        return "no_live_rails_unprivileged"
    return "partial_ioreport_" + "_".join(core)


def _summarize_interval(
    t0: float,
    s0: Mapping[str, tuple[int, str]],
    t1: float,
    s1: Mapping[str, tuple[int, str]],
    rail_status: Mapping[str, str],
    samples: Sequence[tuple[float, dict[str, tuple[int, str]]]] | None = None,
    baseline_gpu_watts: float | None = None,
    generated_tokens: int | None = None,
    prompt_tokens: int | None = None,
) -> dict[str, Any]:
    dt = max(1e-9, t1 - t0)
    joules: dict[str, float | None] = {}
    watts: dict[str, float | None] = {}
    resets: list[str] = []
    live_rails: list[str] = []

    for rail in _TOP_LEVEL_RAILS:
        dj, reset = _delta_joules(s0, s1, rail)
        if reset:
            resets.append(rail)
        # Keep non-zero live readings; report frozen_unprivileged rails as None
        # so callers never confuse a gated 0 mJ counter with 0.0 W real draw.
        is_live = (rail_status.get(rail) == "live") or (dj is not None and dj > 0.0)
        if is_live and dj is not None:
            joules[rail] = dj
            watts[rail] = dj / dt
            live_rails.append(rail)
        else:
            joules[rail] = None
            watts[rail] = None

    gpu_j = joules["gpu_energy"]
    gpu_w = watts["gpu_energy"]
    gpu_above_idle_j = (
        max(0.0, gpu_j - baseline_gpu_watts * dt)
        if (gpu_j is not None and baseline_gpu_watts is not None)
        else None
    )

    # Only sum total SoC watts if all 4 primary rails are live.
    all_four_live = all(joules[r] is not None for r in _TOP_LEVEL_RAILS)
    total_j = (
        sum(joules[r] for r in _TOP_LEVEL_RAILS if joules[r] is not None)
        if all_four_live
        else None
    )
    total_w = (total_j / dt) if total_j is not None else None

    # Optional trace statistics (instantaneous GPU watts across polling steps)
    gpu_w_trace: list[float] = []
    if samples and len(samples) >= 2:
        for (ta, sa), (tb, sb) in zip(samples[:-1], samples[1:]):
            idt = tb - ta
            dj, reset = _delta_joules(sa, sb, "gpu_energy")
            if not reset and dj is not None and idt > 1e-4:
                gpu_w_trace.append(dj / idt)

    def _pct(vals: list[float], p: float) -> float | None:
        if not vals:
            return None
        sv = sorted(vals)
        idx = min(len(sv) - 1, max(0, int(round((p / 100.0) * (len(sv) - 1)))))
        return sv[idx]

    out: dict[str, Any] = {
        "duration_sec": dt,
        "sample_count": len(samples) if samples else 2,
        "measurement_scope": _scope_label(live_rails),
        "live_rails": live_rails,
        "rail_status": {r: rail_status.get(r, "unknown") for r in _TOP_LEVEL_RAILS},
        "counter_resets": resets,
        "gpu_energy_j": gpu_j,
        "gpu_watts_mean": gpu_w,
        "gpu_watts_p50": _pct(gpu_w_trace, 50.0) if gpu_w_trace else gpu_w,
        "gpu_watts_p95": _pct(gpu_w_trace, 95.0) if gpu_w_trace else gpu_w,
        "gpu_watts_max": max(gpu_w_trace) if gpu_w_trace else gpu_w,
        "cpu_energy_j": joules["cpu_energy"],
        "cpu_watts_mean": watts["cpu_energy"],
        "dram_energy_j": joules["dram_energy"],
        "dram_watts_mean": watts["dram_energy"],
        "ane_energy_j": joules["ane_energy"],
        "ane_watts_mean": watts["ane_energy"],
        "total_soc_energy_j": total_j,
        "total_soc_watts_mean": total_w,
        "baseline_gpu_watts": baseline_gpu_watts,
        "gpu_energy_above_idle_j": gpu_above_idle_j,
    }
    if generated_tokens is not None and generated_tokens > 0:
        out["generated_tokens"] = generated_tokens
        out["gpu_j_per_generated_token"] = (
            (gpu_j / generated_tokens) if gpu_j is not None else None
        )
        out["gpu_j_above_idle_per_generated_token"] = (
            (gpu_above_idle_j / generated_tokens) if gpu_above_idle_j is not None else None
        )
        out["total_soc_j_per_generated_token"] = (
            (total_j / generated_tokens) if total_j is not None else None
        )
    if prompt_tokens is not None and prompt_tokens > 0:
        out["prompt_tokens"] = prompt_tokens
        out["gpu_j_per_prompt_token"] = (
            (gpu_j / prompt_tokens) if gpu_j is not None else None
        )
    return out


@dataclass
class _Mark:
    name: str
    t: float
    snap: dict[str, tuple[int, str]]


class EnergyMeter:
    """Context manager measuring unprivileged IOReport energy across phases.

    Call `mx.synchronize()` immediately before `mark()` / exit when measuring
    MLX GPU phases so asynchronous command buffers do not cross boundaries.
    """

    def __init__(
        self,
        sample_interval_ms: float = 0.0,
        baseline_gpu_watts: float | None = None,
        rail_status: Mapping[str, str] | None = None,
    ) -> None:
        self._sample_interval_sec = max(0.0, sample_interval_ms / 1000.0)
        self._baseline_gpu_watts = baseline_gpu_watts
        self._rail_status = dict(rail_status) if rail_status is not None else None
        self._client: _IOReportClient | None = None
        self._marks: list[_Mark] = []
        self._samples: list[tuple[float, dict[str, tuple[int, str]]]] = []
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self.result: dict[str, Any] = {}

    def _poll_loop(self) -> None:
        assert self._client is not None
        while not self._stop_evt.wait(self._sample_interval_sec):
            try:
                self._samples.append(self._client.read_raw())
            except Exception:
                break

    def __enter__(self) -> "EnergyMeter":
        self._client = _get_client()
        if self._rail_status is None:
            self._rail_status = probe_rail_status(probe_sec=0.10)
        t0, s0 = self._client.read_raw()
        self._marks = [_Mark("start", t0, s0)]
        self._samples = [(t0, s0)]
        if self._sample_interval_sec > 0.0:
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
        return self

    def mark(self, name: str) -> None:
        if self._client is None:
            raise RuntimeError("EnergyMeter must be entered before calling mark()")
        t, s = self._client.read_raw()
        self._marks.append(_Mark(name, t, s))
        self._samples.append((t, s))

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._thread is not None:
            self._stop_evt.set()
            self._thread.join(timeout=2.0)
            self._thread = None
        assert self._client is not None
        t_end, s_end = self._client.read_raw()
        self._marks.append(_Mark("end", t_end, s_end))
        self._samples.append((t_end, s_end))
        self._samples.sort(key=lambda pair: pair[0])

        rs = self._rail_status or {}
        # Build consecutive phase dict from marks
        phases: dict[str, dict[str, Any]] = {}
        for ma, mb in zip(self._marks[:-1], self._marks[1:]):
            p_samples = [
                (ts, sn) for (ts, sn) in self._samples if ma.t <= ts <= mb.t
            ]
            label = f"{ma.name}_to_{mb.name}"
            phases[label] = _summarize_interval(
                ma.t,
                ma.snap,
                mb.t,
                mb.snap,
                rs,
                samples=p_samples if len(p_samples) >= 2 else [(ma.t, ma.snap), (mb.t, mb.snap)],
                baseline_gpu_watts=self._baseline_gpu_watts,
            )

        self.result = _summarize_interval(
            self._marks[0].t,
            self._marks[0].snap,
            self._marks[-1].t,
            self._marks[-1].snap,
            rs,
            samples=self._samples,
            baseline_gpu_watts=self._baseline_gpu_watts,
        )
        self.result["phases"] = phases

    def summary(
        self,
        generated_tokens: int | None = None,
        prompt_tokens: int | None = None,
        decode_phase: str | None = None,
        prefill_phase: str | None = None,
    ) -> dict[str, Any]:
        """Return report dict enriched with per-token and task-level rollups."""
        out = dict(self.result)
        dt = out.get("duration_sec", 0.0)
        if generated_tokens and generated_tokens > 0:
            gpu_j = out.get("gpu_energy_j")
            gpu_ai = out.get("gpu_energy_above_idle_j")
            out["generated_tokens"] = generated_tokens
            out["task_gpu_j_per_generated_token"] = (
                (gpu_j / generated_tokens) if gpu_j is not None else None
            )
            if decode_phase and decode_phase in out.get("phases", {}):
                dp = out["phases"][decode_phase]
                dg = dp.get("gpu_energy_j")
                dai = dp.get("gpu_energy_above_idle_j")
                out["decode_gpu_j_per_generated_token"] = (
                    (dg / generated_tokens) if dg is not None else None
                )
                out["decode_gpu_j_above_idle_per_generated_token"] = (
                    (dai / generated_tokens) if dai is not None else None
                )
            elif gpu_ai is not None and dt > 0:
                out["task_gpu_j_above_idle_per_generated_token"] = gpu_ai / generated_tokens
        if prefill_phase and prefill_phase in out.get("phases", {}) and decode_phase and decode_phase in out.get("phases", {}):
            pp = out["phases"][prefill_phase]
            dp = out["phases"][decode_phase]
            pg, dg = pp.get("gpu_energy_j"), dp.get("gpu_energy_j")
            out["prefill_plus_decode_gpu_energy_j"] = (
                (pg + dg) if (pg is not None and dg is not None) else None
            )
            out["prefill_plus_decode_duration_sec"] = (
                pp["duration_sec"] + dp["duration_sec"]
            )
            if prompt_tokens and prompt_tokens > 0 and pg is not None:
                out["prefill_gpu_j_per_prompt_token"] = pg / prompt_tokens
        out["load_prefill_decode_gpu_energy_j"] = out.get("gpu_energy_j")
        return out


def measure_subprocess(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
    sample_interval_ms: float = 50.0,
    baseline_sec: float = 0.0,
    generated_tokens: int | None = None,
    prompt_tokens: int | None = None,
    capture_output: bool = True,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run `cmd` in a subprocess while profiling system-wide live IOReport rails.

    Note: IOReport counters are system-wide per rail, NOT per-PID; run under a
    quiet machine (check loadavg) for clean attribution.
    """
    rail_status = probe_rail_status(probe_sec=0.10)
    baseline_w: float | None = None
    if baseline_sec > 0.0:
        baseline_w = measure_idle_baseline(baseline_sec)["gpu_watts"]

    client = _get_client()
    stop_evt = threading.Event()
    samples: list[tuple[float, dict[str, tuple[int, str]]]] = []

    def _poll() -> None:
        interval = max(0.01, sample_interval_ms / 1000.0)
        while not stop_evt.wait(interval):
            try:
                samples.append(client.read_raw())
            except Exception:
                break

    t0, s0 = client.read_raw()
    samples.append((t0, s0))
    poll_thr = threading.Thread(target=_poll, daemon=True)
    poll_thr.start()

    stdout_text: str | None = None
    stderr_text: str | None = None
    try:
        proc = subprocess.Popen(
            list(cmd),
            env=dict(env) if env is not None else None,
            cwd=cwd,
            stdout=subprocess.PIPE if capture_output else None,
            stderr=subprocess.PIPE if capture_output else None,
            text=True,
        )
        out_b, err_b = proc.communicate(timeout=timeout)
        rc = proc.returncode
        stdout_text, stderr_text = out_b, err_b
    finally:
        stop_evt.set()
        poll_thr.join(timeout=2.0)

    t1, s1 = client.read_raw()
    samples.append((t1, s1))
    samples.sort(key=lambda pair: pair[0])

    report = _summarize_interval(
        t0,
        s0,
        t1,
        s1,
        rail_status,
        samples=samples,
        baseline_gpu_watts=baseline_w,
        generated_tokens=generated_tokens,
        prompt_tokens=prompt_tokens,
    )
    report["cmd"] = list(cmd)
    report["returncode"] = rc
    report["attribution_note"] = (
        "IOReport Energy Model counters are system-wide per rail, not per-PID; "
        "require quiet-machine runs for clean comparison."
    )
    if capture_output:
        report["stdout"] = stdout_text
        report["stderr"] = stderr_text
    return report


def _run_selftest() -> dict[str, Any]:
    import mlx.core as mx

    status = probe_rail_status(probe_sec=0.25, force=True)
    idle_base = measure_idle_baseline(duration_sec=0.5)

    # 1. Leak/sanity loop (50 back-to-back reads)
    client = _get_client()
    for _ in range(50):
        client.read_raw()

    # 2. Phase conservation + idle vs active GPU + 2x linearity check
    a = mx.random.normal((4096, 4096), dtype=mx.bfloat16)
    b = mx.random.normal((4096, 4096), dtype=mx.bfloat16)
    mx.eval(a, b)
    # Warmup shader
    w = a @ b
    mx.eval(w)
    mx.synchronize()

    with EnergyMeter(
        sample_interval_ms=25.0,
        baseline_gpu_watts=idle_base["gpu_watts"],
        rail_status=status,
    ) as em:
        time.sleep(0.5)
        mx.synchronize()
        em.mark("idle_done")

        for _ in range(25):
            c = a @ b
            mx.eval(c)
        mx.synchronize()
        em.mark("gemm25_done")

        for _ in range(50):
            c = a @ b
            mx.eval(c)
        mx.synchronize()
        em.mark("gemm50_done")

        time.sleep(0.5)

    p = em.result["phases"]
    idle_p = p["start_to_idle_done"]
    g25 = p["idle_done_to_gemm25_done"]
    g50 = p["gemm25_done_to_gemm50_done"]
    post_p = p["gemm50_done_to_end"]

    sum_j = sum(v["gpu_energy_j"] for v in p.values() if v["gpu_energy_j"] is not None)
    tot_j = em.result["gpu_energy_j"] or 0.0
    conserv_err_j = abs(sum_j - tot_j)

    ratio_active_idle = (
        g25["gpu_watts_mean"] / max(1e-6, idle_p["gpu_watts_mean"])
        if (g25["gpu_watts_mean"] is not None and idle_p["gpu_watts_mean"] is not None)
        else 0.0
    )
    ratio_50_25 = (
        g50["gpu_energy_j"] / max(1e-9, g25["gpu_energy_j"])
        if (g50["gpu_energy_j"] is not None and g25["gpu_energy_j"] is not None)
        else 0.0
    )

    # 3. Subprocess profiler test
    sub_code = (
        "import mlx.core as mx; "
        "a=mx.random.normal((2048,2048),dtype=mx.bfloat16); "
        "b=mx.random.normal((2048,2048),dtype=mx.bfloat16); "
        "mx.eval(a,b); "
        "[mx.eval(a@b) for _ in range(60)]; mx.synchronize(); print('ok')"
    )
    sub_res = measure_subprocess(
        [sys.executable, "-c", sub_code],
        sample_interval_ms=25.0,
        baseline_sec=0.25,
        generated_tokens=60,
    )
    sub_res_clean = {k: v for k, v in sub_res.items() if k not in ("stdout", "stderr")}

    checks = {
        "gpu_energy_live": status.get("gpu_energy") == "live",
        "no_counter_resets": len(em.result["counter_resets"]) == 0,
        "phase_conservation_lt_1uJ": conserv_err_j < 1e-6,
        "active_vs_idle_gt_5x": ratio_active_idle > 5.0,
        "linearity_50_over_25_in_1p5_2p5": 1.5 <= ratio_50_25 <= 2.5,
        "subprocess_ok": sub_res["returncode"] == 0 and (sub_res["gpu_energy_j"] or 0.0) > 0.0,
        "subprocess_samples_ge_2": sub_res["sample_count"] >= 2,
        "honest_frozen_rails_none": all(
            em.result[f"{r.replace('_energy', '')}_watts_mean"] is None
            for r in ("cpu_energy", "dram_energy", "ane_energy")
            if status.get(r) != "live"
        ),
    }

    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "rail_status": status,
        "measurement_scope": em.result["measurement_scope"],
        "idle_baseline": idle_base,
        "phase_conservation_err_j": conserv_err_j,
        "active_over_idle_power_ratio": ratio_active_idle,
        "gemm50_over_gemm25_energy_ratio": ratio_50_25,
        "total": {k: v for k, v in em.result.items() if k != "phases"},
        "phases": {
            "idle_0p5s": idle_p,
            "gemm25_4096": g25,
            "gemm50_4096": g50,
            "post_idle_0p5s": post_p,
        },
        "subprocess_test": sub_res_clean,
    }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unprivileged Apple Silicon IOReport energy meter")
    ap.add_argument("--selftest", action="store_true", help="Run validation self-test")
    ap.add_argument("--probe", action="store_true", help="Print live/frozen rail status and exit")
    ap.add_argument("--interval-ms", type=float, default=50.0, help="Polling interval in ms")
    ap.add_argument("--baseline-sec", type=float, default=0.0, help="Pre-run idle baseline duration")
    ap.add_argument("--gen-tokens", type=int, default=None, help="Generated token count for J/tok")
    ap.add_argument("--prompt-tokens", type=int, default=None, help="Prompt token count for J/tok")
    ap.add_argument("--json-out", type=str, default=None, help="Optional JSON output path")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Command after -- to profile")
    args = ap.parse_args(argv)

    if args.probe:
        st = probe_rail_status(probe_sec=0.30, force=True)
        print(json.dumps({"rail_status": st, "measurement_scope": _scope_label([k for k, v in st.items() if v == "live"])}, indent=2))
        return 0

    if args.selftest:
        rep = _run_selftest()
        txt = json.dumps(rep, indent=2)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                f.write(txt)
        print(txt)
        return 0 if rep["passed"] else 1

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("Provide --selftest, --probe, or a command after --")

    rep = measure_subprocess(
        cmd,
        sample_interval_ms=args.interval_ms,
        baseline_sec=args.baseline_sec,
        generated_tokens=args.gen_tokens,
        prompt_tokens=args.prompt_tokens,
        capture_output=False,
    )
    txt = json.dumps(rep, indent=2)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            f.write(txt)
    print(txt)
    return int(rep["returncode"])


if __name__ == "__main__":
    raise SystemExit(main())
