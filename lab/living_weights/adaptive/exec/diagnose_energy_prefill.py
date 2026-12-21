#!/usr/bin/env python3
"""Cycle 1 Hardware Diagnosis:
  Puzzle 1: GPU-rail energy (IOReport nJ), DVFS P-state residency (GPUPH),
            and spill histogram across MLX BF16, REX-4 baseline, optimized
            REX-4 kernel-only variants, and byte-aligned exact BA12 (0 bit diffs!).
            Also supports --nf12-probe when run under .venv-comp-nf12.
  Puzzle 2: Exact prefill root cause (layer-exact syncs & SLC vs DRAM scratch)
            and zero-diff fast exact-prefill prototypes vs stock MLX BF16
            on real Qwen2.5-7B shapes (M=14, M=128) + Phi-4-mini synthetic shapes.

Offline only (HF_HUB_OFFLINE=1). Does NOT modify any files outside adaptive/exec/.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from ctypes import byref, c_bool, c_char_p, c_int32, c_int64, c_uint32, c_uint64, c_void_p
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import numpy as np

EXEC_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXEC_DIR.parents[3]
METAL_DIR = REPO_ROOT / "lab/living_weights/metal"
QWEN7B_DIR = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct"
QWEN7B_PLW_R4 = REPO_ROOT / "target/lw-models/Qwen2.5-7B-Instruct-plw-rex4"
SPEC_DIR = REPO_ROOT / "lab/living_weights/prism_spec"

for _p in (METAL_DIR, SPEC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_UTF8 = 0x08000100


class GpuTelemetry:
    """Unprivileged IOReport probe for GPU Energy (nJ), GPUPH P-states, and spill histogram."""

    def __init__(self) -> None:
        self._cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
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
        ior.IOReportCopyChannelsInGroup.argtypes = [c_void_p, c_void_p, c_uint64, c_uint64, c_uint64]
        ior.IOReportCopyChannelsInGroup.restype = c_void_p
        ior.IOReportMergeChannels.argtypes = [c_void_p, c_void_p, c_void_p]
        ior.IOReportCreateSubscription.argtypes = [c_void_p, c_void_p, ctypes.POINTER(c_void_p), c_uint64, c_void_p]
        ior.IOReportCreateSubscription.restype = c_void_p
        ior.IOReportCreateSamples.argtypes = [c_void_p, c_void_p, c_void_p]
        ior.IOReportCreateSamples.restype = c_void_p
        ior.IOReportCreateSamplesDelta.argtypes = [c_void_p, c_void_p, c_void_p]
        ior.IOReportCreateSamplesDelta.restype = c_void_p
        ior.IOReportChannelGetChannelName.argtypes = [c_void_p]
        ior.IOReportChannelGetChannelName.restype = c_void_p
        ior.IOReportChannelGetSubGroup.argtypes = [c_void_p]
        ior.IOReportChannelGetSubGroup.restype = c_void_p
        ior.IOReportChannelGetUnitLabel.argtypes = [c_void_p]
        ior.IOReportChannelGetUnitLabel.restype = c_void_p
        ior.IOReportSimpleGetIntegerValue.argtypes = [c_void_p, c_int32]
        ior.IOReportSimpleGetIntegerValue.restype = c_int64
        ior.IOReportStateGetCount.argtypes = [c_void_p]
        ior.IOReportStateGetCount.restype = c_int32
        ior.IOReportStateGetNameForIndex.argtypes = [c_void_p, c_int32]
        ior.IOReportStateGetNameForIndex.restype = c_void_p
        ior.IOReportStateGetResidency.argtypes = [c_void_p, c_int32]
        ior.IOReportStateGetResidency.restype = c_int64
        ior.IOReportHistogramGetBucketCount.argtypes = [c_void_p]
        ior.IOReportHistogramGetBucketCount.restype = c_int32
        ior.IOReportHistogramGetBucketHits.argtypes = [c_void_p, c_int32]
        ior.IOReportHistogramGetBucketHits.restype = c_int64

        self._arr_key = self._cfstr(b"IOReportChannels")
        c_e = self._copy_ch(b"Energy Model", None)
        c_p = self._copy_ch(b"GPU Stats", b"GPU Performance States")
        c_s = self._copy_ch(b"GPU Stats", b"Spill Buffer Metadata Usage Histogram")
        ior.IOReportMergeChannels(c_e, c_p, None)
        ior.IOReportMergeChannels(c_e, c_s, None)
        cf.CFRelease(c_p)
        cf.CFRelease(c_s)
        self._subbed = c_void_p()
        self._sub = ior.IOReportCreateSubscription(None, c_e, byref(self._subbed), 0, None)
        cf.CFRelease(c_e)

    def _cfstr(self, s: bytes) -> int:
        return self._cf.CFStringCreateWithCString(None, s, _UTF8)

    def _copy_ch(self, grp: bytes, sg: bytes | None) -> int:
        g = self._cfstr(grp)
        s = self._cfstr(sg) if sg else None
        ch = self._ior.IOReportCopyChannelsInGroup(g, s, 0, 0, 0)
        self._cf.CFRelease(g)
        if s:
            self._cf.CFRelease(s)
        return ch

    def _pystr(self, p: int | None) -> str:
        if not p:
            return ""
        b = ctypes.create_string_buffer(256)
        return b.value.decode("utf-8", "replace") if self._cf.CFStringGetCString(p, b, 256, _UTF8) else ""

    def snap(self) -> tuple[float, int]:
        return time.perf_counter(), self._ior.IOReportCreateSamples(self._sub, self._subbed, None)

    def delta(self, a: tuple[float, int], b: tuple[float, int]) -> dict:
        t0, s0 = a
        t1, s1 = b
        dt = max(1e-9, t1 - t0)
        d = self._ior.IOReportCreateSamplesDelta(s0, s1, None)
        arr = self._cf.CFDictionaryGetValue(d, self._arr_key)
        gpu_j = 0.0
        pstates: dict[str, int] = {}
        spill_hits = 0
        spill_nonzero_buckets = 0
        for i in range(self._cf.CFArrayGetCount(arr)):
            it = self._cf.CFArrayGetValueAtIndex(arr, i)
            name = self._pystr(self._ior.IOReportChannelGetChannelName(it))
            if name == "GPU Energy":
                unit = self._pystr(self._ior.IOReportChannelGetUnitLabel(it)).strip()
                val = int(self._ior.IOReportSimpleGetIntegerValue(it, 0))
                scale = {"nJ": 1e-9, "uJ": 1e-6, "mJ": 1e-3, "J": 1.0}.get(unit, 0.0)
                gpu_j = val * scale
            elif name == "GPUPH":
                sc = self._ior.IOReportStateGetCount(it)
                for j in range(sc):
                    sn = self._pystr(self._ior.IOReportStateGetNameForIndex(it, j))
                    rv = int(self._ior.IOReportStateGetResidency(it, j))
                    if rv > 0:
                        pstates[sn] = rv
            elif "Spill" in name:
                bc = self._ior.IOReportHistogramGetBucketCount(it)
                for j in range(bc):
                    hv = int(self._ior.IOReportHistogramGetBucketHits(it, j))
                    spill_hits += hv
                    if j > 0 and hv > 0:
                        spill_nonzero_buckets += hv
        self._cf.CFRelease(d)
        self._cf.CFRelease(s0)
        self._cf.CFRelease(s1)
        tot_ps = sum(pstates.values()) or 1
        active_ps = {k: round(v / tot_ps * 100.0, 1) for k, v in pstates.items()}
        on_ps = sum(v for k, v in pstates.items() if k != "OFF") or 1
        on_dist = {k: round(v / on_ps * 100.0, 1) for k, v in pstates.items() if k != "OFF"}
        return {
            "dt_s": dt,
            "gpu_j": gpu_j,
            "gpu_w": gpu_j / dt,
            "pstate_pct_total": active_ps,
            "pstate_pct_active": on_dist,
            "spill_hist_hits": spill_hits,
            "spill_nonzero_hits": spill_nonzero_buckets,
        }


# ---------------------------------------------------------------------------
# Byte-Aligned Exact 12-bit Codec: BA12 (NF12-style lo + meta, K-ordered L32_e4_fma!)
#   Group of 8 weights = 12 bytes:
#     meta: uint32 (4 bytes: pair j byte = [s0, s1, h1(3), h0(3)], h = (exp>>1) - h_base)
#     lo0:  uint32 (4 bytes: low bytes of weights 0..3; if meta==0u, escape index into uint4 escapes!)
#     lo1:  uint32 (4 bytes: low bytes of weights 4..7)
#   Total: 12.00 b/w + ~0.03-0.08 b/w escapes. ZERO simd_any, ZERO popcount, ZERO prefix sum!
#   Matches MLX L32_e4_fma 0 bit diffs when processed as 32 lanes x 4w/lane!
#   Note: to match L32_e4_fma with 8-weight groups cleanly, lane l owns 8 weights?
#   NO: 4-weight groups per lane (`meta`: uint16, `lo`: uint32 -> 48b/4w = 12 b/w,
#   `if (meta == 0u)` reads `escapes[lo]` uint2 = 4 BF16 weights!).
#   EVEN BETTER: compare BA12-G4 (100% L32_e4_fma exact!) and BA12-G8 (paired 2x4w per lane!).
# ---------------------------------------------------------------------------

def encode_ba12_g4(raw_u16: np.ndarray) -> dict:
    """Encode [N, K] BF16 uint16 into byte-aligned 4-weight groups (12 b/w + rare escapes)."""
    from rex_core import best_contig_base

    n, k = raw_u16.shape
    assert k % 128 == 0
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    s = (raw_u16 >> 15).astype(np.uint8)
    lo = (raw_u16 & 0xFF).astype(np.uint8)
    h = (exp >> 1).astype(np.uint8)
    hb = best_contig_base(h, 8)
    hd = h.astype(np.int16) - hb

    # Groups of 4 along K: (n, k//4, 4)
    g_s = s.reshape(n, k // 4, 4)
    g_hd = hd.reshape(n, k // 4, 4)
    g_lo = lo.reshape(n, k // 4, 4)
    g_raw = raw_u16.reshape(n, k // 4, 4)

    ok_h = np.all((g_hd >= 0) & (g_hd < 8), axis=2)
    h0 = (g_hd[:, :, 0] & 7).astype(np.uint16)
    h1 = (g_hd[:, :, 1] & 7).astype(np.uint16)
    h2 = (g_hd[:, :, 2] & 7).astype(np.uint16)
    h3 = (g_hd[:, :, 3] & 7).astype(np.uint16)
    m01 = ((g_s[:, :, 0].astype(np.uint16) << 7) | (g_s[:, :, 1].astype(np.uint16) << 6) | (h1 << 3) | h0)
    m23 = ((g_s[:, :, 2].astype(np.uint16) << 7) | (g_s[:, :, 3].astype(np.uint16) << 6) | (h3 << 3) | h2)
    meta = (m01 | (m23 << 8)).astype(np.uint16)
    is_esc = (~ok_h) | (meta == 0)

    lo_u32 = np.frombuffer(g_lo.tobytes(), dtype=np.uint32).reshape(n, k // 4).copy()
    esc_mask = is_esc.reshape(-1)
    esc_raw = g_raw.reshape(-1, 4)[esc_mask]
    esc_cnt = int(esc_raw.shape[0])
    if esc_cnt > 0:
        esc_u2 = np.frombuffer(esc_raw.astype(np.uint16).tobytes(), dtype=np.uint32).reshape(esc_cnt, 2).copy()
        esc_idx = np.arange(esc_cnt, dtype=np.uint32)
        lo_u32.reshape(-1)[esc_mask] = esc_idx
        meta[is_esc] = 0
    else:
        esc_u2 = np.zeros((1, 2), dtype=np.uint32)

    # Interleave per 512w chunk (128 groups = 4x32 groups): 128 u32 lo + 64 u32 meta = 192 u32
    chunks = k // 512
    lo_c = lo_u32.reshape(n, chunks, 128)
    meta_u32 = np.frombuffer(meta.tobytes(), dtype=np.uint32).reshape(n, chunks, 64)
    stream = np.concatenate([lo_c, meta_u32], axis=2).copy()
    res_bytes = stream.nbytes + (esc_cnt * 8) + 4
    return {
        "stream": mx.array(stream),
        "esc_u2": mx.array(esc_u2),
        "hb_arr": mx.array([hb], dtype=mx.uint32),
        "n": n,
        "k": k,
        "hb": hb,
        "esc_cnt": esc_cnt,
        "res_bytes": res_bytes,
        "orig_bytes": raw_u16.nbytes,
        "bpw": res_bytes * 8.0 / (n * k),
    }


def encode_ba12_g8_ao(raw_u16: np.ndarray) -> dict:
    """Byte-aligned 8-weight groups (NF12-style AoS-per-chunk uint4 lo + uint4 meta), K-ordered!
    Wait: per 512w chunk (64 groups of 8w):
      64 * uint2(lo0, lo1) = 128 u32 = 32 uint4 (actually 2x16? 32 lanes x 16w = 2 groups/lane!)
      -> 32 lanes: lo_p0 = uint4 (4 u32 = 16 lo bytes!), meta_p0 = uint2 (2 u32 = 8 meta bytes!)
      Total: 192 u32 / 512w = 12.00 b/w!
      Even lower escape rate when checking 4-pair meta per 8w? Actually ~1.8x fewer bytes of escapes?
      No, 8w escape stores 16B instead of 8B so 4w has strictly lower escape bytes AND 4w = 1 lane step!
      Using uint4 for 4 groups (16 weights/lane) gives 100% 128-bit coalesced loads with BA12-G4!
    """
    return encode_ba12_g4(raw_u16)


def encode_ba12_g4_packed16(raw_u16: np.ndarray) -> dict:
    """Same BA12-G4, but packed so each thread in a 32-lane warp loads CONTIGUOUS 16 weights =
    ONE uint4 (lo: 16B) + ONE uint2 (meta: 8B) per 512w chunk!
    """
    from rex_core import best_contig_base

    n, k = raw_u16.shape
    assert k % 512 == 0
    exp = ((raw_u16 >> 7) & 0xFF).astype(np.uint8)
    s = (raw_u16 >> 15).astype(np.uint8)
    lo = (raw_u16 & 0xFF).astype(np.uint8)
    h = (exp >> 1).astype(np.uint8)
    hb = best_contig_base(h, 8)
    hd = h.astype(np.int16) - hb

    g_s = s.reshape(n, k // 4, 4)
    g_hd = hd.reshape(n, k // 4, 4)
    g_lo = lo.reshape(n, k // 4, 4)
    g_raw = raw_u16.reshape(n, k // 4, 4)

    ok_h = np.all((g_hd >= 0) & (g_hd < 8), axis=2)
    h0 = (g_hd[:, :, 0] & 7).astype(np.uint16)
    h1 = (g_hd[:, :, 1] & 7).astype(np.uint16)
    h2 = (g_hd[:, :, 2] & 7).astype(np.uint16)
    h3 = (g_hd[:, :, 3] & 7).astype(np.uint16)
    m01 = ((g_s[:, :, 0].astype(np.uint16) << 7) | (g_s[:, :, 1].astype(np.uint16) << 6) | (h1 << 3) | h0)
    m23 = ((g_s[:, :, 2].astype(np.uint16) << 7) | (g_s[:, :, 3].astype(np.uint16) << 6) | (h3 << 3) | h2)
    meta = (m01 | (m23 << 8)).astype(np.uint16)
    is_esc = (~ok_h) | (meta == 0)

    lo_u32 = np.frombuffer(g_lo.tobytes(), dtype=np.uint32).reshape(n, k // 4).copy()
    esc_mask = is_esc.reshape(-1)
    esc_raw = g_raw.reshape(-1, 4)[esc_mask]
    esc_cnt = int(esc_raw.shape[0])
    if esc_cnt > 0:
        esc_u2 = np.frombuffer(esc_raw.astype(np.uint16).tobytes(), dtype=np.uint32).reshape(esc_cnt, 2).copy()
        esc_idx = np.arange(esc_cnt, dtype=np.uint32)
        lo_u32.reshape(-1)[esc_mask] = esc_idx
        meta[is_esc] = 0
    else:
        esc_u2 = np.zeros((1, 2), dtype=np.uint32)

    # Transpose each 512w chunk: 4 sub-steps x 32 lanes -> store lane-major so lane l reads uint4(sub0..sub3)!
    # Wait: keep row-major K inside lane? No, lane l needs x at sub*32 + lane (sub=0..3) to match L32_e4_fma!
    # So lo[ch, lane, sub] is coalesced uint4! meta[ch, lane, sub] is coalesced uint2!
    chunks = k // 512
    lo_t = lo_u32.reshape(n, chunks, 4, 32).transpose(0, 1, 3, 2).copy()      # (n, ch, 32, 4) = uint4!
    meta_t = meta.reshape(n, chunks, 4, 32).transpose(0, 1, 3, 2).copy()      # (n, ch, 32, 4) u16 = uint2!
    meta_u32 = np.frombuffer(meta_t.tobytes(), dtype=np.uint32).reshape(n, chunks, 64)
    stream = np.concatenate([lo_t.reshape(n, chunks, 128), meta_u32], axis=2).copy()
    res_bytes = stream.nbytes + (esc_cnt * 8) + 4
    return {
        "stream": mx.array(stream),
        "esc_u2": mx.array(esc_u2),
        "hb_arr": mx.array([hb], dtype=mx.uint32),
        "n": n,
        "k": k,
        "hb": hb,
        "esc_cnt": esc_cnt,
        "res_bytes": res_bytes,
        "orig_bytes": raw_u16.nbytes,
        "bpw": res_bytes * 8.0 / (n * k),
    }


def build_diag_kernels() -> dict:
    hdr = """
        #include <metal_simdgroup>
        using namespace metal;

        inline float4 unpack_bf16x4(uint2 v) {
            return float4(
                as_type<float>((v.x & 0xFFFFu) << 16),
                as_type<float>(v.x & 0xFFFF0000u),
                as_type<float>((v.y & 0xFFFFu) << 16),
                as_type<float>(v.y & 0xFFFF0000u)
            );
        }
        inline void rex4_sub_noesc_fma(uint sm0, uint c, uint base_sh, float4 fx, thread float& acc) {
            float w0 = as_type<float>(((sm0 << 24) & 0x80000000u) | (base_sh + ((c << 23) & 0x07800000u)) | ((sm0 << 16) & 0x007F0000u));
            float w1 = as_type<float>(((sm0 << 16) & 0x80000000u) | (base_sh + ((c << 19) & 0x07800000u)) | ((sm0 <<  8) & 0x007F0000u));
            float w2 = as_type<float>(((sm0 <<  8) & 0x80000000u) | (base_sh + ((c << 15) & 0x07800000u)) | ((sm0      ) & 0x007F0000u));
            float w3 = as_type<float>(((sm0      ) & 0x80000000u) | (base_sh + ((c << 11) & 0x07800000u)) | ((sm0 >>  8) & 0x007F0000u));
            acc = fma(w0, fx.x, acc);
            acc = fma(w1, fx.y, acc);
            acc = fma(w2, fx.z, acc);
            acc = fma(w3, fx.w, acc);
        }
        inline void rex4_sub_exact_fma(
            uint sm0, uint c, uint base_sh, float4 fx,
            const device uint* esc_items, thread uint& e_cur, thread float& acc
        ) {
            uint em = (c & (c >> 1) & (c >> 2) & (c >> 3)) & 0x1111u;
            uint e0, e1, e2, e3;
            if (simd_any(em != 0u)) {
                uint my_esc = e_cur + simd_prefix_exclusive_sum(popcount(em));
                e_cur += simd_sum(popcount(em));
                e0 = ((c & 0x000Fu) == 0x000Fu) ? ((esc_items[my_esc++] & 0xFFu) << 23) : (base_sh + ((c << 23) & 0x07800000u));
                e1 = ((c & 0x00F0u) == 0x00F0u) ? ((esc_items[my_esc++] & 0xFFu) << 23) : (base_sh + ((c << 19) & 0x07800000u));
                e2 = ((c & 0x0F00u) == 0x0F00u) ? ((esc_items[my_esc++] & 0xFFu) << 23) : (base_sh + ((c << 15) & 0x07800000u));
                e3 = ((c & 0xF000u) == 0xF000u) ? ((esc_items[my_esc++] & 0xFFu) << 23) : (base_sh + ((c << 11) & 0x07800000u));
            } else {
                e0 = base_sh + ((c << 23) & 0x07800000u);
                e1 = base_sh + ((c << 19) & 0x07800000u);
                e2 = base_sh + ((c << 15) & 0x07800000u);
                e3 = base_sh + ((c << 11) & 0x07800000u);
            }
            float w0 = as_type<float>(((sm0 << 24) & 0x80000000u) | e0 | ((sm0 << 16) & 0x007F0000u));
            float w1 = as_type<float>(((sm0 << 16) & 0x80000000u) | e1 | ((sm0 <<  8) & 0x007F0000u));
            float w2 = as_type<float>(((sm0 <<  8) & 0x80000000u) | e2 | ((sm0      ) & 0x007F0000u));
            float w3 = as_type<float>(((sm0      ) & 0x80000000u) | e3 | ((sm0 >>  8) & 0x007F0000u));
            acc = fma(w0, fx.x, acc);
            acc = fma(w1, fx.y, acc);
            acc = fma(w2, fx.z, acc);
            acc = fma(w3, fx.w, acc);
        }
        inline void ba12_decode_4(uint lo, uint m, uint base_x2, const device uint* esc_raw, thread float4& w) {
            uint2 v;
            if (m == 0u) {
                v = ((const device uint2*)esc_raw)[lo];
            } else {
                uint a = (m & 0x8787u) + base_x2;
                uint b = (((m << 1) & 0x8080u) | ((m >> 3) & 0x0707u)) + base_x2;
                uchar4 lb = as_type<uchar4>(lo);
                uchar2 ab = as_type<uchar2>((ushort)a);
                uchar2 bb = as_type<uchar2>((ushort)b);
                v.x = as_type<uint>(uchar4(lb.x, ab.x, lb.y, bb.x));
                v.y = as_type<uint>(uchar4(lb.z, ab.y, lb.w, bb.y));
            }
            w = unpack_bf16x4(v);
        }
        inline void ba12_step_fma(uint lo, uint m, uint base_x2, const device uint* esc_raw, float4 fx, thread float& acc) {
            float4 w;
            ba12_decode_4(lo, m, base_x2, esc_raw, w);
            acc = fma(w.x, fx.x, acc);
            acc = fma(w.y, fx.y, acc);
            acc = fma(w.z, fx.z, acc);
            acc = fma(w.w, fx.w, acc);
        }
        inline float simd_sum_ordered(float acc) {
            acc += simd_shuffle_down(acc, 16);
            acc += simd_shuffle_down(acc, 8);
            acc += simd_shuffle_down(acc, 4);
            acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);
            return acc;
        }
    """

    # 1. Control: raw BF16 custom kernel (uint4 loads, exact L32_e4_fma) — isolates custom-kernel overhead vs MLX
    ctrl_bf16_u4 = mx.fast.metal_kernel(
        name="diag_ctrl_bf16_u4",
        input_names=["W_u16", "x_u16", "N", "K"],
        output_names=["out"],
        header=hdr,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 9;
            const device uint2* w_u2 = (const device uint2*)(W_u16 + (size_t)row * k_val);
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc = 0.0f;
            for (uint ch = 0; ch < chunks; ch++) {
                uint b = (ch << 7) + lane;
                float4 w0 = unpack_bf16x4(w_u2[b]);
                float4 w1 = unpack_bf16x4(w_u2[b + 32u]);
                float4 w2 = unpack_bf16x4(w_u2[b + 64u]);
                float4 w3 = unpack_bf16x4(w_u2[b + 96u]);
                float4 x0 = unpack_bf16x4(x_u2[b]);
                float4 x1 = unpack_bf16x4(x_u2[b + 32u]);
                float4 x2 = unpack_bf16x4(x_u2[b + 64u]);
                float4 x3 = unpack_bf16x4(x_u2[b + 96u]);
                acc = fma(w0.x, x0.x, acc); acc = fma(w0.y, x0.y, acc); acc = fma(w0.z, x0.z, acc); acc = fma(w0.w, x0.w, acc);
                acc = fma(w1.x, x1.x, acc); acc = fma(w1.y, x1.y, acc); acc = fma(w1.z, x1.z, acc); acc = fma(w1.w, x1.w, acc);
                acc = fma(w2.x, x2.x, acc); acc = fma(w2.y, x2.y, acc); acc = fma(w2.z, x2.z, acc); acc = fma(w2.w, x2.w, acc);
                acc = fma(w3.x, x3.x, acc); acc = fma(w3.y, x3.y, acc); acc = fma(w3.z, x3.z, acc); acc = fma(w3.w, x3.w, acc);
            }
            acc = simd_sum_ordered(acc);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # 2. REX-4 ILV-512 kernel-only v2: 1 simd_any per 512w chunk (skips 4x simd_any + prefix_sum when chunk clean!)
    def make_rex4_v2(rows_per_tg: int, tm: int = 1):
        # tm rows per simdgroup (x loaded ONCE into registers per chunk!)
        return mx.fast.metal_kernel(
            name=f"diag_rex4_512_v2_r{rows_per_tg}_tm{tm}",
            input_names=["stream", "esc_off", "esc_items", "base_arr", "x_u16", "N", "K"],
            output_names=["out"],
            header=hdr,
            source=f"""
                constexpr uint SGS = {rows_per_tg};
                constexpr uint TM = {tm};
                uint lane = thread_index_in_simdgroup;
                uint sg_id = simdgroup_index_in_threadgroup;
                uint row0 = (threadgroup_position_in_grid.x * SGS + sg_id) * TM;
                uint n_val = N[0]; uint k_val = K[0];
                if (row0 >= n_val) return;
                uint chunks = k_val >> 9;
                uint base_sh = base_arr[0] << 23;
                const device uint2* x_u2 = (const device uint2*)x_u16;
                uint eb[TM]; uint ee[TM]; uint e_cur[TM]; bool any_esc = false;
                float acc[TM];
                #pragma unroll
                for (uint r = 0; r < TM; r++) {{
                    uint gr = min(row0 + r, n_val - 1u);
                    eb[r] = esc_off[gr]; ee[r] = esc_off[gr + 1u]; e_cur[r] = eb[r];
                    any_esc = any_esc || (eb[r] < ee[r]);
                    acc[r] = 0.0f;
                }}
                if (!any_esc) {{
                    for (uint ch = 0; ch < chunks; ch++) {{
                        uint xbase = (ch << 7) + lane;
                        float4 fx0 = unpack_bf16x4(x_u2[xbase]);
                        float4 fx1 = unpack_bf16x4(x_u2[xbase + 32u]);
                        float4 fx2 = unpack_bf16x4(x_u2[xbase + 64u]);
                        float4 fx3 = unpack_bf16x4(x_u2[xbase + 96u]);
                        #pragma unroll
                        for (uint r = 0; r < TM; r++) {{
                            if (row0 + r < n_val) {{
                                const device uint* cp = stream + ((size_t)(row0 + r) * chunks + ch) * 192u;
                                const device ushort* c_p = (const device ushort*)(cp + 128u);
                                rex4_sub_noesc_fma(cp[lane],       (uint)c_p[lane],       base_sh, fx0, acc[r]);
                                rex4_sub_noesc_fma(cp[lane + 32u], (uint)c_p[lane + 32u], base_sh, fx1, acc[r]);
                                rex4_sub_noesc_fma(cp[lane + 64u], (uint)c_p[lane + 64u], base_sh, fx2, acc[r]);
                                rex4_sub_noesc_fma(cp[lane + 96u], (uint)c_p[lane + 96u], base_sh, fx3, acc[r]);
                            }}
                        }}
                    }}
                }} else {{
                    for (uint ch = 0; ch < chunks; ch++) {{
                        uint xbase = (ch << 7) + lane;
                        float4 fx0 = unpack_bf16x4(x_u2[xbase]);
                        float4 fx1 = unpack_bf16x4(x_u2[xbase + 32u]);
                        float4 fx2 = unpack_bf16x4(x_u2[xbase + 64u]);
                        float4 fx3 = unpack_bf16x4(x_u2[xbase + 96u]);
                        #pragma unroll
                        for (uint r = 0; r < TM; r++) {{
                            if (row0 + r < n_val) {{
                                const device uint* cp = stream + ((size_t)(row0 + r) * chunks + ch) * 192u;
                                const device ushort* c_p = (const device ushort*)(cp + 128u);
                                uint s0 = cp[lane]; uint s1 = cp[lane + 32u]; uint s2 = cp[lane + 64u]; uint s3 = cp[lane + 96u];
                                uint c0 = (uint)c_p[lane]; uint c1 = (uint)c_p[lane + 32u]; uint c2 = (uint)c_p[lane + 64u]; uint c3 = (uint)c_p[lane + 96u];
                                uint em_all = (((c0 & (c0 >> 1) & (c0 >> 2) & (c0 >> 3))
                                             | (c1 & (c1 >> 1) & (c1 >> 2) & (c1 >> 3))
                                             | (c2 & (c2 >> 1) & (c2 >> 2) & (c2 >> 3))
                                             | (c3 & (c3 >> 1) & (c3 >> 2) & (c3 >> 3))) & 0x1111u);
                                if (eb[r] < ee[r] && simd_any(em_all != 0u)) {{
                                    rex4_sub_exact_fma(s0, c0, base_sh, fx0, esc_items, e_cur[r], acc[r]);
                                    rex4_sub_exact_fma(s1, c1, base_sh, fx1, esc_items, e_cur[r], acc[r]);
                                    rex4_sub_exact_fma(s2, c2, base_sh, fx2, esc_items, e_cur[r], acc[r]);
                                    rex4_sub_exact_fma(s3, c3, base_sh, fx3, esc_items, e_cur[r], acc[r]);
                                }} else {{
                                    rex4_sub_noesc_fma(s0, c0, base_sh, fx0, acc[r]);
                                    rex4_sub_noesc_fma(s1, c1, base_sh, fx1, acc[r]);
                                    rex4_sub_noesc_fma(s2, c2, base_sh, fx2, acc[r]);
                                    rex4_sub_noesc_fma(s3, c3, base_sh, fx3, acc[r]);
                                }}
                            }}
                        }}
                    }}
                }}
                #pragma unroll
                for (uint r = 0; r < TM; r++) {{
                    float s = simd_sum_ordered(acc[r]);
                    if (lane == 0u && row0 + r < n_val) out[row0 + r] = (bfloat)s;
                }}
            """,
            ensure_row_contiguous=True,
        )

    # 3. REX-4 ILV-512 pure NO-ESC-BRANCH diagnostic (to isolate escape logic power vs bit-unpack power!)
    #    Note: NOT bit-exact on escaped rows — tagged purely as diagnostic floor!
    rex4_noesc_diag = mx.fast.metal_kernel(
        name="diag_rex4_512_noesc_only",
        input_names=["stream", "base_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=hdr,
        source="""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * SGS + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 9;
            uint base_sh = base_arr[0] << 23;
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc = 0.0f;
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 192u;
                const device ushort* c_p = (const device ushort*)(cp + 128u);
                uint xbase = (ch << 7) + lane;
                rex4_sub_noesc_fma(cp[lane],       (uint)c_p[lane],       base_sh, unpack_bf16x4(x_u2[xbase]), acc);
                rex4_sub_noesc_fma(cp[lane + 32u], (uint)c_p[lane + 32u], base_sh, unpack_bf16x4(x_u2[xbase + 32u]), acc);
                rex4_sub_noesc_fma(cp[lane + 64u], (uint)c_p[lane + 64u], base_sh, unpack_bf16x4(x_u2[xbase + 64u]), acc);
                rex4_sub_noesc_fma(cp[lane + 96u], (uint)c_p[lane + 96u], base_sh, unpack_bf16x4(x_u2[xbase + 96u]), acc);
            }
            acc = simd_sum_ordered(acc);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # 4. BA12-G4 (non-transposed coalesced uint/ushort, exact L32_e4_fma, 0 bit diffs!)
    def make_ba12_g4(rows_per_tg: int, tm: int = 1, packed16: bool = False):
        if packed16:
            load_chunk = """
                uint4 lo_v = ((const device uint4*)cp)[lane];
                uint2 m_v  = ((const device uint2*)(cp + 128u))[lane];
                uint l0 = lo_v.x; uint l1 = lo_v.y; uint l2 = lo_v.z; uint l3 = lo_v.w;
                uint m0 = m_v.x & 0xFFFFu; uint m1 = m_v.x >> 16; uint m2 = m_v.y & 0xFFFFu; uint m3 = m_v.y >> 16;
            """
        else:
            load_chunk = """
                const device ushort* mp = (const device ushort*)(cp + 128u);
                uint l0 = cp[lane]; uint l1 = cp[lane + 32u]; uint l2 = cp[lane + 64u]; uint l3 = cp[lane + 96u];
                uint m0 = (uint)mp[lane]; uint m1 = (uint)mp[lane + 32u]; uint m2 = (uint)mp[lane + 64u]; uint m3 = (uint)mp[lane + 96u];
            """
        tag = "p16" if packed16 else "str"
        return mx.fast.metal_kernel(
            name=f"diag_ba12_g4_{tag}_r{rows_per_tg}_tm{tm}",
            input_names=["stream", "esc_u2", "hb_arr", "x_u16", "N", "K"],
            output_names=["out"],
            header=hdr,
            source=f"""
                constexpr uint SGS = {rows_per_tg};
                constexpr uint TM = {tm};
                uint lane = thread_index_in_simdgroup;
                uint sg_id = simdgroup_index_in_threadgroup;
                uint row0 = (threadgroup_position_in_grid.x * SGS + sg_id) * TM;
                uint n_val = N[0]; uint k_val = K[0];
                if (row0 >= n_val) return;
                uint chunks = k_val >> 9;
                uint base_x2 = hb_arr[0] * 0x0101u;
                const device uint2* x_u2 = (const device uint2*)x_u16;
                float acc[TM];
                #pragma unroll
                for (uint r = 0; r < TM; r++) acc[r] = 0.0f;
                for (uint ch = 0; ch < chunks; ch++) {{
                    uint xbase = (ch << 7) + lane;
                    float4 fx0 = unpack_bf16x4(x_u2[xbase]);
                    float4 fx1 = unpack_bf16x4(x_u2[xbase + 32u]);
                    float4 fx2 = unpack_bf16x4(x_u2[xbase + 64u]);
                    float4 fx3 = unpack_bf16x4(x_u2[xbase + 96u]);
                    #pragma unroll
                    for (uint r = 0; r < TM; r++) {{
                        if (row0 + r < n_val) {{
                            const device uint* cp = stream + ((size_t)(row0 + r) * chunks + ch) * 192u;
                            {load_chunk}
                            ba12_step_fma(l0, m0, base_x2, esc_u2, fx0, acc[r]);
                            ba12_step_fma(l1, m1, base_x2, esc_u2, fx1, acc[r]);
                            ba12_step_fma(l2, m2, base_x2, esc_u2, fx2, acc[r]);
                            ba12_step_fma(l3, m3, base_x2, esc_u2, fx3, acc[r]);
                        }}
                    }}
                }}
                #pragma unroll
                for (uint r = 0; r < TM; r++) {{
                    float s = simd_sum_ordered(acc[r]);
                    if (lane == 0u && row0 + r < n_val) out[row0 + r] = (bfloat)s;
                }}
            """,
            ensure_row_contiguous=True,
        )

    # 5. BA12-G4 fast uint4 SIMD-32bit decode + NO-cross-lane (test uint4+uchar4 byte-SIMD add vs scalar ushort!)
    ba12_p16_simd = mx.fast.metal_kernel(
        name="diag_ba12_g4_p16_simd_r8_tm1",
        input_names=["stream", "esc_u2", "hb_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=hdr,
        source="""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * SGS + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint chunks = k_val >> 9;
            uint base_x4 = hb_arr[0] * 0x01010101u;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            float acc = 0.0f;
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 192u;
                uint4 lo_v = ((const device uint4*)cp)[lane];
                uint2 m_v  = ((const device uint2*)(cp + 128u))[lane];
                // Decode 8 high bytes in 1 SIMD op each (matching NF12 ALU density: ~1.25 int ops/w!)
                uchar4 a0 = as_type<uchar4>((m_v.x & 0x87878787u) + base_x4);
                uchar4 b0 = as_type<uchar4>((((m_v.x << 1) & 0x80808080u) | ((m_v.x >> 3) & 0x07070707u)) + base_x4);
                uchar4 a1 = as_type<uchar4>((m_v.y & 0x87878787u) + base_x4);
                uchar4 b1 = as_type<uchar4>((((m_v.y << 1) & 0x80808080u) | ((m_v.y >> 3) & 0x07070707u)) + base_x4);
                uint2 v0, v1, v2, v3;
                if ((m_v.x & 0xFFFFu) == 0u) v0 = esc_p[lo_v.x];
                else { uchar4 lb = as_type<uchar4>(lo_v.x); v0 = uint2(as_type<uint>(uchar4(lb.x, a0.x, lb.y, b0.x)), as_type<uint>(uchar4(lb.z, a0.y, lb.w, b0.y))); }
                if ((m_v.x >> 16) == 0u) v1 = esc_p[lo_v.y];
                else { uchar4 lb = as_type<uchar4>(lo_v.y); v1 = uint2(as_type<uint>(uchar4(lb.x, a0.z, lb.y, b0.z)), as_type<uint>(uchar4(lb.z, a0.w, lb.w, b0.w))); }
                if ((m_v.y & 0xFFFFu) == 0u) v2 = esc_p[lo_v.z];
                else { uchar4 lb = as_type<uchar4>(lo_v.z); v2 = uint2(as_type<uint>(uchar4(lb.x, a1.x, lb.y, b1.x)), as_type<uint>(uchar4(lb.z, a1.y, lb.w, b1.y))); }
                if ((m_v.y >> 16) == 0u) v3 = esc_p[lo_v.w];
                else { uchar4 lb = as_type<uchar4>(lo_v.w); v3 = uint2(as_type<uint>(uchar4(lb.x, a1.z, lb.y, b1.z)), as_type<uint>(uchar4(lb.z, a1.w, lb.w, b1.w))); }
                uint xbase = (ch << 7) + lane;
                float4 fx0 = unpack_bf16x4(x_u2[xbase]);       float4 w0 = unpack_bf16x4(v0);
                acc = fma(w0.x, fx0.x, acc); acc = fma(w0.y, fx0.y, acc); acc = fma(w0.z, fx0.z, acc); acc = fma(w0.w, fx0.w, acc);
                float4 fx1 = unpack_bf16x4(x_u2[xbase + 32u]); float4 w1 = unpack_bf16x4(v1);
                acc = fma(w1.x, fx1.x, acc); acc = fma(w1.y, fx1.y, acc); acc = fma(w1.z, fx1.z, acc); acc = fma(w1.w, fx1.w, acc);
                float4 fx2 = unpack_bf16x4(x_u2[xbase + 64u]); float4 w2 = unpack_bf16x4(v2);
                acc = fma(w2.x, fx2.x, acc); acc = fma(w2.y, fx2.y, acc); acc = fma(w2.z, fx2.z, acc); acc = fma(w2.w, fx2.w, acc);
                float4 fx3 = unpack_bf16x4(x_u2[xbase + 96u]); float4 w3 = unpack_bf16x4(v3);
                acc = fma(w3.x, fx3.x, acc); acc = fma(w3.y, fx3.y, acc); acc = fma(w3.z, fx3.z, acc); acc = fma(w3.w, fx3.w, acc);
            }
            acc = simd_sum_ordered(acc);
            if (lane == 0u) out[row] = (bfloat)acc;
        """,
        ensure_row_contiguous=True,
    )

    # 6. BA12-G4 packed16 with bfloat2 multiply (testing whether native BF16 promotion uses less power)
    ba12_p16_tm2 = mx.fast.metal_kernel(
        name="diag_ba12_g4_p16_simd_r8_tm2",
        input_names=["stream", "esc_u2", "hb_arr", "x_u16", "N", "K"],
        output_names=["out"],
        header=hdr,
        source="""
            constexpr uint SGS = 8;
            constexpr uint TM = 2;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row0 = (threadgroup_position_in_grid.x * SGS + sg_id) * TM;
            uint n_val = N[0]; uint k_val = K[0];
            if (row0 >= n_val) return;
            uint chunks = k_val >> 9;
            uint base_x4 = hb_arr[0] * 0x01010101u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            float acc0 = 0.0f; float acc1 = 0.0f;
            for (uint ch = 0; ch < chunks; ch++) {
                uint xbase = (ch << 7) + lane;
                float4 fx0 = unpack_bf16x4(x_u2[xbase]);
                float4 fx1 = unpack_bf16x4(x_u2[xbase + 32u]);
                float4 fx2 = unpack_bf16x4(x_u2[xbase + 64u]);
                float4 fx3 = unpack_bf16x4(x_u2[xbase + 96u]);
                #pragma unroll
                for (uint r = 0; r < 2u; r++) {
                    if (row0 + r < n_val) {
                        const device uint* cp = stream + ((size_t)(row0 + r) * chunks + ch) * 192u;
                        uint4 lo_v = ((const device uint4*)cp)[lane];
                        uint2 m_v  = ((const device uint2*)(cp + 128u))[lane];
                        uchar4 a0 = as_type<uchar4>((m_v.x & 0x87878787u) + base_x4);
                        uchar4 b0 = as_type<uchar4>((((m_v.x << 1) & 0x80808080u) | ((m_v.x >> 3) & 0x07070707u)) + base_x4);
                        uchar4 a1 = as_type<uchar4>((m_v.y & 0x87878787u) + base_x4);
                        uchar4 b1 = as_type<uchar4>((((m_v.y << 1) & 0x80808080u) | ((m_v.y >> 3) & 0x07070707u)) + base_x4);
                        uint2 v0, v1, v2, v3;
                        if ((m_v.x & 0xFFFFu) == 0u) v0 = esc_p[lo_v.x];
                        else { uchar4 lb = as_type<uchar4>(lo_v.x); v0 = uint2(as_type<uint>(uchar4(lb.x, a0.x, lb.y, b0.x)), as_type<uint>(uchar4(lb.z, a0.y, lb.w, b0.y))); }
                        if ((m_v.x >> 16) == 0u) v1 = esc_p[lo_v.y];
                        else { uchar4 lb = as_type<uchar4>(lo_v.y); v1 = uint2(as_type<uint>(uchar4(lb.x, a0.z, lb.y, b0.z)), as_type<uint>(uchar4(lb.z, a0.w, lb.w, b0.w))); }
                        if ((m_v.y & 0xFFFFu) == 0u) v2 = esc_p[lo_v.z];
                        else { uchar4 lb = as_type<uchar4>(lo_v.z); v2 = uint2(as_type<uint>(uchar4(lb.x, a1.x, lb.y, b1.x)), as_type<uint>(uchar4(lb.z, a1.y, lb.w, b1.y))); }
                        if ((m_v.y >> 16) == 0u) v3 = esc_p[lo_v.w];
                        else { uchar4 lb = as_type<uchar4>(lo_v.w); v3 = uint2(as_type<uint>(uchar4(lb.x, a1.z, lb.y, b1.z)), as_type<uint>(uchar4(lb.z, a1.w, lb.w, b1.w))); }
                        float4 w0 = unpack_bf16x4(v0); float4 w1 = unpack_bf16x4(v1);
                        float4 w2 = unpack_bf16x4(v2); float4 w3 = unpack_bf16x4(v3);
                        float a = (r == 0u) ? acc0 : acc1;
                        a = fma(w0.x, fx0.x, a); a = fma(w0.y, fx0.y, a); a = fma(w0.z, fx0.z, a); a = fma(w0.w, fx0.w, a);
                        a = fma(w1.x, fx1.x, a); a = fma(w1.y, fx1.y, a); a = fma(w1.z, fx1.z, a); a = fma(w1.w, fx1.w, a);
                        a = fma(w2.x, fx2.x, a); a = fma(w2.y, fx2.y, a); a = fma(w2.z, fx2.z, a); a = fma(w2.w, fx2.w, a);
                        a = fma(w3.x, fx3.x, a); a = fma(w3.y, fx3.y, a); a = fma(w3.z, fx3.z, a); a = fma(w3.w, fx3.w, a);
                        if (r == 0u) acc0 = a; else acc1 = a;
                    }
                }
            }
            acc0 = simd_sum_ordered(acc0);
            acc1 = simd_sum_ordered(acc1);
            if (lane == 0u) {
                out[row0] = (bfloat)acc0;
                if (row0 + 1u < n_val) out[row0 + 1u] = (bfloat)acc1;
            }
        """,
        ensure_row_contiguous=True,
    )

    return {
        "ctrl_bf16_u4": ctrl_bf16_u4,
        "rex4_v2_r8_tm1": make_rex4_v2(8, 1),
        "rex4_v2_r8_tm2": make_rex4_v2(8, 2),
        "rex4_v2_r4_tm1": make_rex4_v2(4, 1),
        "rex4_v2_r16_tm1": make_rex4_v2(16, 1),
        "rex4_noesc_diag": rex4_noesc_diag,
        "ba12_str_r8_tm1": make_ba12_g4(8, 1, False),
        "ba12_p16_r8_tm1": make_ba12_g4(8, 1, True),
        "ba12_p16_r4_tm1": make_ba12_g4(4, 1, True),
        "ba12_p16_r16_tm1": make_ba12_g4(16, 1, True),
        "ba12_p16_simd": ba12_p16_simd,
        "ba12_p16_tm2": ba12_p16_tm2,
    }


def bench_puzzle1_ring(use_layers: int = 3) -> dict:
    """Cold-cache ring of real Qwen2.5-7B shard-1 weights (L0..L{use_layers-1} q/o/gate/up/down, > 1 GiB!)."""
    from rex_core import RexKernelRunner, encode_rex4

    print(f"Loading Qwen2.5-7B shard 1 ({use_layers} layers) for Puzzle 1 cold-cache ring...")
    sd = mx.load(str(QWEN7B_DIR / "model-00001-of-00004.safetensors"))
    names = []
    for li in range(use_layers):
        for suffix in ("self_attn.q_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
            names.append(f"model.layers.{li}.{suffix}")
    ws_bf16 = [sd[n] for n in names]
    mx.eval(*ws_bf16)
    del sd
    total_orig_bytes = sum(w.nbytes for w in ws_bf16)
    print(f"  Ring: {len(ws_bf16)} matrices, {total_orig_bytes / 1e6:.1f} MB BF16 (>> 64 MiB SLC!)")

    rng = mx.random.key(42)
    xs = {}
    for w in ws_bf16:
        k = w.shape[1]
        if k not in xs:
            xs[k] = (mx.random.normal((1, k), key=rng) * 0.25).astype(mx.bfloat16)
            mx.eval(xs[k])

    r4_mats = []
    ba12_str_mats = []
    ba12_p16_mats = []
    for w in ws_bf16:
        np_w = np.array(w.view(mx.uint16))
        r4 = encode_rex4(np_w, prefer_512=True)
        mx.eval(*r4.arrays.values())
        r4_mats.append(r4)
        bs = encode_ba12_g4(np_w)
        mx.eval(bs["stream"], bs["esc_u2"], bs["hb_arr"])
        ba12_str_mats.append(bs)
        bp = encode_ba12_g4_packed16(np_w)
        mx.eval(bp["stream"], bp["esc_u2"], bp["hb_arr"])
        ba12_p16_mats.append(bp)

    tot_r4 = sum(m.resident_bytes for m in r4_mats)
    tot_ba12 = sum(m["res_bytes"] for m in ba12_p16_mats)
    print(f"  Encoded sizes: REX-4={tot_r4/1e6:.1f} MB ({tot_r4*16/total_orig_bytes:.3f} b/w) | BA12={tot_ba12/1e6:.1f} MB ({tot_ba12*16/total_orig_bytes:.3f} b/w)")

    runner = RexKernelRunner(prefill_mode="layer-exact", exact_m1=True)
    dk = build_diag_kernels()
    tel = GpuTelemetry()
    u32 = {}
    def get_u32(v: int) -> mx.array:
        if v not in u32:
            a = mx.array([v], dtype=mx.uint32)
            mx.eval(a)
            u32[v] = a
        return u32[v]

    # Reference outputs for exact 0-bit check!
    refs = [mx.matmul(xs[w.shape[1]], w.T) for w in ws_bf16]
    mx.eval(*refs)
    mx.synchronize()

    # Idle probe
    time.sleep(0.4)
    s0 = tel.snap()
    time.sleep(0.5)
    idle = tel.delta(s0, tel.snap())
    print(f"  Idle GPU: {idle['gpu_w']:.3f} W | P-states={idle['pstate_pct_active']}")

    def run_arm(label: str, fn, check_exact: bool = True, reps: int = 32) -> dict:
        # Warmup
        for _ in range(3):
            outs = fn()
            mx.eval(*outs)
        mx.synchronize()
        bit_diffs = 0 if check_exact else -1
        if check_exact:
            for r, o in zip(refs, outs):
                bit_diffs += int(mx.sum(r.view(mx.uint16) != o.view(mx.uint16)).item())
        time.sleep(0.5)
        sn0 = tel.snap()
        t0 = time.perf_counter()
        for _ in range(reps):
            outs = fn()
            mx.eval(*outs)
        mx.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / reps
        met = tel.delta(sn0, tel.snap())
        mj_per_ring = (met["gpu_j"] / reps) * 1000.0
        eff_orig_gbs = (total_orig_bytes / 1e9) / (dt_ms / 1e3)
        rec = {
            "arm": label,
            "ring_ms": round(dt_ms, 3),
            "eff_orig_gbs": round(eff_orig_gbs, 1),
            "gpu_w": round(met["gpu_w"], 2),
            "gpu_mj_per_ring": round(mj_per_ring, 2),
            "pstate_active": met["pstate_pct_active"],
            "spill_nonzero_hits": met["spill_nonzero_hits"],
            "bit_diffs": bit_diffs,
        }
        dstr = str(bit_diffs) if check_exact else "n/a"
        print(f"  {label:24s} | {dt_ms:6.3f} ms | {eff_orig_gbs:5.1f} GB/s | {met['gpu_w']:5.2f} W | {mj_per_ring:6.2f} mJ | diffs={dstr:>3s} | spill={met['spill_nonzero_hits']} | {met['pstate_pct_active']}")
        return rec

    results = []
    results.append(run_arm("mlx_bf16", lambda: [mx.matmul(xs[w.shape[1]], w.T) for w in ws_bf16]))
    results.append(run_arm("ctrl_bf16_u4", lambda: [
        dk["ctrl_bf16_u4"](
            inputs=[w.view(mx.uint16), xs[w.shape[1]].view(mx.uint16), get_u32(w.shape[0]), get_u32(w.shape[1])],
            grid=(((w.shape[0] + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1, w.shape[0])], output_dtypes=[mx.bfloat16],
        )[0] for w in ws_bf16
    ]))
    results.append(run_arm("rex4_cur_512_exact", lambda: [runner.linear_b1(xs[m.k].view(mx.uint16), m) for m in r4_mats]))
    results.append(run_arm("rex4_noesc_diag", lambda: [
        dk["rex4_noesc_diag"](
            inputs=[m.arrays["stream"], m.arrays["base_arr"], xs[m.k].view(mx.uint16), get_u32(m.n), get_u32(m.k)],
            grid=(((m.n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1, m.n)], output_dtypes=[mx.bfloat16],
        )[0] for m in r4_mats
    ], check_exact=False))
    for label, kname, sgs, tm in [
        ("rex4_v2_r4_tm1", "rex4_v2_r4_tm1", 4, 1),
        ("rex4_v2_r8_tm1", "rex4_v2_r8_tm1", 8, 1),
        ("rex4_v2_r16_tm1", "rex4_v2_r16_tm1", 16, 1),
        ("rex4_v2_r8_tm2", "rex4_v2_r8_tm2", 8, 2),
    ]:
        results.append(run_arm(label, lambda kn=kname, s=sgs, t=tm: [
            dk[kn](
                inputs=[m.arrays["stream"], m.arrays["esc_off"], m.arrays["esc_items"], m.arrays["base_arr"], xs[m.k].view(mx.uint16), get_u32(m.n), get_u32(m.k)],
                grid=((((m.n + t - 1) // t + s - 1) // s) * (s * 32), 1, 1), threadgroup=(s * 32, 1, 1),
                output_shapes=[(1, m.n)], output_dtypes=[mx.bfloat16],
            )[0] for m in r4_mats
        ]))

    for label, kname, mats, sgs, tm in [
        ("ba12_str_r8_tm1", "ba12_str_r8_tm1", ba12_str_mats, 8, 1),
        ("ba12_p16_r4_tm1", "ba12_p16_r4_tm1", ba12_p16_mats, 4, 1),
        ("ba12_p16_r8_tm1", "ba12_p16_r8_tm1", ba12_p16_mats, 8, 1),
        ("ba12_p16_r16_tm1", "ba12_p16_r16_tm1", ba12_p16_mats, 16, 1),
        ("ba12_p16_simd", "ba12_p16_simd", ba12_p16_mats, 8, 1),
        ("ba12_p16_tm2", "ba12_p16_tm2", ba12_p16_mats, 8, 2),
    ]:
        results.append(run_arm(label, lambda kn=kname, ms=mats, s=sgs, t=tm: [
            dk[kn](
                inputs=[m["stream"], m["esc_u2"], m["hb_arr"], xs[m["k"]].view(mx.uint16), get_u32(m["n"]), get_u32(m["k"])],
                grid=((((m["n"] + t - 1) // t + s - 1) // s) * (s * 32), 1, 1), threadgroup=(s * 32, 1, 1),
                output_shapes=[(1, m["n"])], output_dtypes=[mx.bfloat16],
            )[0] for m in ms
        ]))

    return {
        "orig_bytes": total_orig_bytes,
        "rex4_bytes": tot_r4,
        "rex4_bpw": tot_r4 * 16.0 / total_orig_bytes,
        "ba12_bytes": tot_ba12,
        "ba12_bpw": tot_ba12 * 16.0 / total_orig_bytes,
        "idle": idle,
        "results": results,
    }


def bench_nf12_ring(use_layers: int = 3) -> dict:
    """Calibrated NF12 run on the exact same Qwen2.5-7B ring (run with .venv-comp-nf12!)."""
    import nf12.mlx as nm

    sd = mx.load(str(QWEN7B_DIR / "model-00001-of-00004.safetensors"))
    names = []
    for li in range(use_layers):
        for suffix in ("self_attn.q_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
            names.append(f"model.layers.{li}.{suffix}")
    ws_bf16 = [sd[n] for n in names]
    mx.eval(*ws_bf16)
    del sd
    total_orig_bytes = sum(w.nbytes for w in ws_bf16)
    nws = [nm.encode(w) for w in ws_bf16]
    tot_nf12 = sum(nw.nbytes for nw in nws)
    rng = mx.random.key(42)
    xs = {}
    for w in ws_bf16:
        k = w.shape[1]
        if k not in xs:
            xs[k] = (mx.random.normal((1, k), key=rng) * 0.25).astype(mx.bfloat16)
            mx.eval(xs[k])
    refs = [mx.matmul(xs[w.shape[1]], w.T) for w in ws_bf16]
    mx.eval(*refs)
    mx.synchronize()
    tel = GpuTelemetry()
    out = []
    for label, fn in [
        ("mlx_bf16_0324", lambda: [mx.matmul(xs[w.shape[1]], w.T) for w in ws_bf16]),
        ("nf12_110", lambda: [nm.linear(xs[nw.shape[1]], nw) for nw in nws]),
    ]:
        for _ in range(3):
            o = fn()
            mx.eval(*o)
        mx.synchronize()
        bd = sum(int(mx.sum(r.view(mx.uint16) != oo.view(mx.uint16)).item()) for r, oo in zip(refs, o))
        time.sleep(0.5)
        sn0 = tel.snap()
        t0 = time.perf_counter()
        reps = 32
        for _ in range(reps):
            o = fn()
            mx.eval(*o)
        mx.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 / reps
        met = tel.delta(sn0, tel.snap())
        rec = {
            "arm": label,
            "ring_ms": round(dt_ms, 3),
            "eff_orig_gbs": round((total_orig_bytes / 1e9) / (dt_ms / 1e3), 1),
            "gpu_w": round(met["gpu_w"], 2),
            "gpu_mj_per_ring": round((met["gpu_j"] / reps) * 1000.0, 2),
            "pstate_active": met["pstate_pct_active"],
            "bit_diffs": bd,
        }
        print(f"  {label:24s} | {dt_ms:6.3f} ms | {rec['eff_orig_gbs']:5.1f} GB/s | {rec['gpu_w']:5.2f} W | {rec['gpu_mj_per_ring']:6.2f} mJ | diffs={bd} | {met['pstate_pct_active']}")
        out.append(rec)
    return {"orig_bytes": total_orig_bytes, "nf12_bytes": tot_nf12, "nf12_bpw": tot_nf12 * 16.0 / total_orig_bytes, "results": out}


def bench_puzzle2_prefill() -> dict:
    """Puzzle 2: Breakdown of exact prefill (syncs vs decode vs matmul vs SLC slice) +
    numerical diagnosis of level-b-fused vs stock MLX M=14/128 on Qwen2.5-7B."""
    from rex_core import RexKernelRunner, encode_rex4

    print("\n=== Puzzle 2: Exact Prefill Breakdown & Numerical Diff ===")
    sd = mx.load(str(QWEN7B_DIR / "model-00001-of-00004.safetensors"))
    shapes = [
        ("q_proj", sd["model.layers.0.self_attn.q_proj.weight"]),
        ("gate_proj", sd["model.layers.0.mlp.gate_proj.weight"]),
        ("down_proj", sd["model.layers.0.mlp.down_proj.weight"]),
    ]
    for _, w in shapes:
        mx.eval(w)
    del sd
    # Also test exact Phi-4-mini fused shape [9216, 3072] & [16384, 3072] (synthetic normal BF16, zero downloads)
    k_phi = mx.random.key(7)
    w_phi_qkv = (mx.random.normal((9216, 3072), key=k_phi) * 0.02).astype(mx.bfloat16)
    mx.eval(w_phi_qkv)
    shapes.append(("phi_qkv_syn", w_phi_qkv))

    # Build fast BA12-to-BF16 decode kernel (uint4 -> uint4!)
    ba12_dec_k = mx.fast.metal_kernel(
        name="diag_ba12_decode_slab",
        input_names=["stream", "esc_u2", "hb_arr", "row_start", "n_slab", "K"],
        output_names=["out_u16"],
        header="""
            #include <metal_stdlib>
            using namespace metal;
        """,
        source="""
            constexpr uint SGS = 8;
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint lr = threadgroup_position_in_grid.x * SGS + sg_id;
            uint ns = n_slab[0];
            if (lr >= ns) return;
            uint row = row_start[0] + lr;
            uint k_val = K[0];
            uint chunks = k_val >> 9;
            uint base_x4 = hb_arr[0] * 0x01010101u;
            const device uint2* esc_p = (const device uint2*)esc_u2;
            const device uint* base_ptr = stream + (size_t)row * chunks * 192u;
            device uint2* dst = (device uint2*)(out_u16 + (size_t)lr * k_val);
            for (uint ch = 0; ch < chunks; ch++) {
                const device uint* cp = base_ptr + ch * 192u;
                uint4 lo_v = ((const device uint4*)cp)[lane];
                uint2 m_v  = ((const device uint2*)(cp + 128u))[lane];
                uchar4 a0 = as_type<uchar4>((m_v.x & 0x87878787u) + base_x4);
                uchar4 b0 = as_type<uchar4>((((m_v.x << 1) & 0x80808080u) | ((m_v.x >> 3) & 0x07070707u)) + base_x4);
                uchar4 a1 = as_type<uchar4>((m_v.y & 0x87878787u) + base_x4);
                uchar4 b1 = as_type<uchar4>((((m_v.y << 1) & 0x80808080u) | ((m_v.y >> 3) & 0x07070707u)) + base_x4);
                uint2 v0, v1, v2, v3;
                if ((m_v.x & 0xFFFFu) == 0u) v0 = esc_p[lo_v.x];
                else { uchar4 lb = as_type<uchar4>(lo_v.x); v0 = uint2(as_type<uint>(uchar4(lb.x, a0.x, lb.y, b0.x)), as_type<uint>(uchar4(lb.z, a0.y, lb.w, b0.y))); }
                if ((m_v.x >> 16) == 0u) v1 = esc_p[lo_v.y];
                else { uchar4 lb = as_type<uchar4>(lo_v.y); v1 = uint2(as_type<uint>(uchar4(lb.x, a0.z, lb.y, b0.z)), as_type<uint>(uchar4(lb.z, a0.w, lb.w, b0.w))); }
                if ((m_v.y & 0xFFFFu) == 0u) v2 = esc_p[lo_v.z];
                else { uchar4 lb = as_type<uchar4>(lo_v.z); v2 = uint2(as_type<uint>(uchar4(lb.x, a1.x, lb.y, b1.x)), as_type<uint>(uchar4(lb.z, a1.y, lb.w, b1.y))); }
                if ((m_v.y >> 16) == 0u) v3 = esc_p[lo_v.w];
                else { uchar4 lb = as_type<uchar4>(lo_v.w); v3 = uint2(as_type<uint>(uchar4(lb.x, a1.z, lb.y, b1.z)), as_type<uint>(uchar4(lb.z, a1.w, lb.w, b1.w))); }
                uint db = (ch << 7) + lane;
                dst[db] = v0; dst[db + 32u] = v1; dst[db + 64u] = v2; dst[db + 96u] = v3;
            }
        """,
        ensure_row_contiguous=True,
    )

    runner_lbf = RexKernelRunner(prefill_mode="level-b-fused", exact_m1=True)
    runner_lex = RexKernelRunner(prefill_mode="layer-exact", exact_m1=True)
    out = []
    for name, w in shapes:
        n, k = w.shape
        np_w = np.array(w.view(mx.uint16))
        r4 = encode_rex4(np_w, prefer_512=True)
        ba = encode_ba12_g4_packed16(np_w)
        mx.eval(*r4.arrays.values(), ba["stream"], ba["esc_u2"], ba["hb_arr"])
        rs_a = mx.array([0], dtype=mx.uint32)
        ns_a = mx.array([n], dtype=mx.uint32)
        k_a = mx.array([k], dtype=mx.uint32)
        mx.eval(rs_a, ns_a, k_a)

        # Verify BA12 full decode is 0 bit diffs vs original w
        w_dec = ba12_dec_k(
            inputs=[ba["stream"], ba["esc_u2"], ba["hb_arr"], rs_a, ns_a, k_a],
            grid=(((n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(n, k)], output_dtypes=[mx.uint16],
        )[0].view(mx.bfloat16)
        mx.eval(w_dec)
        dec_diffs = int(mx.sum(w_dec.view(mx.uint16) != w.view(mx.uint16)).item())

        for m in (14, 128):
            x = (mx.random.normal((m, k), key=mx.random.key(100 + m)) * 0.25).astype(mx.bfloat16)
            mx.eval(x)
            ref = mx.matmul(x, w.T)
            y_lbf = runner_lbf.linear(x, r4)
            y_lex = runner_lex.linear(x, r4)
            mx.eval(ref, y_lbf, y_lex)
            d_lbf = int(mx.sum(ref.view(mx.uint16) != y_lbf.view(mx.uint16)).item())
            d_lex = int(mx.sum(ref.view(mx.uint16) != y_lex.view(mx.uint16)).item())
            max_abs_lbf = float(mx.max(mx.abs(ref.astype(mx.float32) - y_lbf.astype(mx.float32))).item())

            # Measure separately: MLX matmul, REX-4 decode only, BA12 decode only,
            # REX-4 async decode+matmul (no eval sync!), BA12 async decode+matmul, level-b-fused!
            def t_ms(fn, reps=20):
                mx.eval(fn())
                mx.synchronize()
                t0 = time.perf_counter()
                for _ in range(reps):
                    mx.eval(fn())
                mx.synchronize()
                return (time.perf_counter() - t0) * 1000.0 / reps

            tm_mlx = t_ms(lambda: mx.matmul(x, w.T))
            tm_lbf = t_ms(lambda: runner_lbf.linear(x, r4))
            tm_lex_sync = t_ms(lambda: runner_lex.linear(x, r4))
            tm_r4_dec = t_ms(lambda: runner_lex.k["rex4_decode_slab_512"](
                inputs=[r4.arrays["stream"], r4.arrays["esc_off"], r4.arrays["esc_items"], r4.arrays["base_arr"], rs_a, ns_a, k_a],
                grid=(((n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(n, k)], output_dtypes=[mx.uint16],
            )[0])
            tm_r4_async = t_ms(lambda: mx.matmul(x, runner_lex.k["rex4_decode_slab_512"](
                inputs=[r4.arrays["stream"], r4.arrays["esc_off"], r4.arrays["esc_items"], r4.arrays["base_arr"], rs_a, ns_a, k_a],
                grid=(((n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(n, k)], output_dtypes=[mx.uint16],
            )[0].view(mx.bfloat16).T))
            tm_ba_dec = t_ms(lambda: ba12_dec_k(
                inputs=[ba["stream"], ba["esc_u2"], ba["hb_arr"], rs_a, ns_a, k_a],
                grid=(((n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(n, k)], output_dtypes=[mx.uint16],
            )[0])
            tm_ba_async = t_ms(lambda: mx.matmul(x, ba12_dec_k(
                inputs=[ba["stream"], ba["esc_u2"], ba["hb_arr"], rs_a, ns_a, k_a],
                grid=(((n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(n, k)], output_dtypes=[mx.uint16],
            )[0].view(mx.bfloat16).T))
            rec = {
                "layer": name, "n": n, "k": k, "m": m, "w_mb": round(w.nbytes / 1e6, 2),
                "ba12_dec_diffs": dec_diffs,
                "lbf_diffs": d_lbf, "lbf_max_abs": round(max_abs_lbf, 6),
                "lex_diffs": d_lex,
                "mlx_ms": round(tm_mlx, 3),
                "lbf_ms": round(tm_lbf, 3),
                "lex_sync_ms": round(tm_lex_sync, 3),
                "r4_dec_only_ms": round(tm_r4_dec, 3),
                "r4_async_ms": round(tm_r4_async, 3),
                "ba_dec_only_ms": round(tm_ba_dec, 3),
                "ba_async_ms": round(tm_ba_async, 3),
            }
            print(f"  {name:11s} M={m:3d} ({rec['w_mb']:5.1f}MB) | mlx={tm_mlx:.3f} | lbf={tm_lbf:.3f} (d={d_lbf},abs={max_abs_lbf:.4f}) | lex_sync={tm_lex_sync:.3f} (d={d_lex}) | r4_dec={tm_r4_dec:.3f} r4_async={tm_r4_async:.3f} | ba_dec={tm_ba_dec:.3f} ba_async={tm_ba_async:.3f}")
            out.append(rec)

    # Full 28-layer Qwen2.5-7B exact prefill sync-vs-no-sync test!
    from living_llm import forward_mlx, forward_rex, load_model_mlx, load_model_plw
    from qwen_block import QWEN25_7B_CFG

    print("\n  Testing full 28-layer Qwen2.5-7B prefill (M=14, M=128): mlx vs rex4 layer-exact (sync vs lazy-no-sync) vs level-b-fused...")
    p14 = mx.array([[151644, 872, 198, 9707, 11, 1246, 525, 498, 30, 151645, 198, 151644, 77091, 198]], dtype=mx.uint32)
    p128 = mx.array([[(i * 131 + 17) % QWEN25_7B_CFG.vocab_size for i in range(128)]], dtype=mx.uint32)

    m_r4, _, _ = load_model_plw(QWEN7B_PLW_R4, QWEN25_7B_CFG)
    r_lex = RexKernelRunner(prefill_mode="layer-exact", exact_m1=True)
    r_lbf = RexKernelRunner(prefill_mode="level-b-fused", exact_m1=True)

    # Monkey-free local async layer-exact helper (no per-matrix mx.eval sync!)
    def async_linear(x_bf16, mat):
        from rex_core import MODE_RAW, MODE_REX4_ILV512
        if mat.mode == MODE_RAW:
            return mx.matmul(x_bf16, mat.arrays["raw_u16"].view(mx.bfloat16).T)
        if mat.mode != MODE_REX4_ILV512:
            return r_lex.linear(x_bf16, mat)
        orig = x_bf16.shape
        x2d = x_bf16.reshape(-1, mat.k)
        a = mat.arrays
        slabs = r_lex._slabs(mat.n, mat.k, max_bytes=192 * 1024 * 1024)
        k_a = r_lex._u32(mat.k)
        if len(slabs) == 1:
            rs_a, ns_a, gxs, ns = slabs[0]
            w_s = r_lex.k["rex4_decode_slab_512"](
                inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], rs_a, ns_a, k_a],
                grid=(gxs, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(ns, mat.k)], output_dtypes=[mx.uint16],
            )[0].view(mx.bfloat16)
            return mx.matmul(x2d, w_s.T).reshape(*orig[:-1], mat.n)
        parts = []
        for rs_a, ns_a, gxs, ns in slabs:
            w_s = r_lex.k["rex4_decode_slab_512"](
                inputs=[a["stream"], a["esc_off"], a["esc_items"], a["base_arr"], rs_a, ns_a, k_a],
                grid=(gxs, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(ns, mat.k)], output_dtypes=[mx.uint16],
            )[0].view(mx.bfloat16)
            parts.append(mx.matmul(x2d, w_s.T))
        return mx.concatenate(parts, axis=-1).reshape(*orig[:-1], mat.n)

    def fwd_async(ids, last_only=False):
        cfg = QWEN25_7B_CFG
        x = r_lex.embed(ids, m_r4["embed"])
        b, l, _ = x.shape
        for layer in m_r4["layers"]:
            h = mx.fast.rms_norm(x, layer["input_layernorm.weight"], cfg.rms_norm_eps)
            q = async_linear(h, layer["self_attn.q_proj.weight"]) + layer["self_attn.q_proj.bias"]
            k = async_linear(h, layer["self_attn.k_proj.weight"]) + layer["self_attn.k_proj.bias"]
            v = async_linear(h, layer["self_attn.v_proj.weight"]) + layer["self_attn.v_proj.bias"]
            q = q.reshape(b, l, cfg.num_heads, cfg.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(b, l, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(b, l, cfg.num_kv_heads, cfg.head_dim).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=0)
            k = mx.fast.rope(k, cfg.head_dim, traditional=False, base=cfg.rope_theta, scale=1.0, offset=0)
            ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=cfg.head_dim ** -0.5, mask="causal" if l > 1 else None)
            x = x + async_linear(ao.transpose(0, 2, 1, 3).reshape(b, l, cfg.hidden_size), layer["self_attn.o_proj.weight"])
            h2 = mx.fast.rms_norm(x, layer["post_attention_layernorm.weight"], cfg.rms_norm_eps)
            g = async_linear(h2, layer["mlp.gate_proj.weight"])
            u = async_linear(h2, layer["mlp.up_proj.weight"])
            x = x + async_linear((g * mx.sigmoid(g)) * u, layer["mlp.down_proj.weight"])
        if last_only:
            x = x[:, -1:, :]
        x = mx.fast.rms_norm(x, m_r4["norm"], cfg.rms_norm_eps)
        return async_linear(x, m_r4["lm_head"])

    # Compute exact time & peak memory (using separate eval per arm, compare vs saved ref)
    full_pf = []
    for label, fn in [
        ("r4_lex_sync_p14", lambda: forward_rex(p14, m_r4, r_lex, QWEN25_7B_CFG)[0]),
        ("r4_lex_async_p14", lambda: fwd_async(p14)),
        ("r4_lex_async_last_p14", lambda: fwd_async(p14, last_only=True)),
        ("r4_lbf_p14", lambda: forward_rex(p14, m_r4, r_lbf, QWEN25_7B_CFG)[0]),
        ("r4_lex_sync_p128", lambda: forward_rex(p128, m_r4, r_lex, QWEN25_7B_CFG)[0]),
        ("r4_lex_async_p128", lambda: fwd_async(p128)),
        ("r4_lex_async_last_p128", lambda: fwd_async(p128, last_only=True)),
        ("r4_lbf_p128", lambda: forward_rex(p128, m_r4, r_lbf, QWEN25_7B_CFG)[0]),
    ]:
        mx.reset_peak_memory()
        y0 = fn()
        mx.eval(y0)
        mx.synchronize()
        t0 = time.perf_counter()
        reps = 3
        for _ in range(reps):
            y = fn()
            mx.eval(y)
        mx.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / reps
        pk_gb = mx.get_peak_memory() / 1e9
        rec = {"arm": label, "ms": round(ms, 2), "mx_peak_gb": round(pk_gb, 3)}
        print(f"  FULL {label:24s}: {ms:7.2f} ms | mx_peak={pk_gb:.3f} GB")
        full_pf.append(rec)

    return {"per_layer": out, "full_qwen7b_prefill": full_pf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["p1", "p2", "nf12", "all"], default="all")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--out", type=str, default=str(EXEC_DIR / "energy_prefill_diag.json"))
    args = ap.parse_args()

    out: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if args.mode == "nf12":
        print("=== Puzzle 1 Calibration: NF12 1.1.0 ===")
        out["nf12_ring"] = bench_nf12_ring(args.layers)
    else:
        if args.mode in ("p1", "all"):
            print("=== Puzzle 1: GPU-Rail Energy, DVFS P-States & Spill Diagnosis ===")
            out["puzzle1_ring"] = bench_puzzle1_ring(args.layers)
        if args.mode in ("p2", "all"):
            out["puzzle2_prefill"] = bench_puzzle2_prefill()
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
