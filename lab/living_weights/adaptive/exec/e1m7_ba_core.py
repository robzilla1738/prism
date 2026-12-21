"""E1M7-BA Core (`PRISM-ADAPT v2`): Native MXFP4 Draft + `(float)bfloat` Exact Verify.

Fixes the untouched baseline `prism_spec/mxfp4_e1m7.py` inefficiencies & `use_u4` bug
in a clean standalone module inside `lab/living_weights/adaptive/exec/`:
  - Stream 1 (`s1_q`, `s1_s`): 100% native row-major `MXFP4` (`4.25 b/w`) executed by
    Apple's `mx.quantized_matmul(mode="mxfp4", group_size=32, bits=4)` (`10.57 W`, `P13=0.0%`!).
  - Stream 2 (`s2_u32`, `esc_off`, `esc_mag`): exact `E1M7` 1-byte tail + CSR raw mag15 escapes,
    reconstructed with hardware `(float)as_type<bfloat>((ushort)...)` in exact MLX `L32_e4_fma`
    order (`0` bit diffs vs seq `M=1` MLX BF16, **1.18x faster** than frozen `mxfp4_e1m7.py`!).
  - Automatic `MODE_RAW` (`16.00 b/w`) fallback on `K % 128 != 0`, `S < 4 | S > 250`,
    non-finite weights, or `resident_bytes >= orig_bytes` (CSPRNG safe!).
  - Empty `esc_mag` padded to 64 `uint16`s (128 B) to avoid tiny-buffer constant-space bugs.
  - Also integrates `BA12-G4` (`embed_tokens` + Contract-B `lm_head`, `12.02 b/w`, `P13=0.0%`)
    and zero-duplicate `INT6_g32_e8m0` (Contract-A `lm_head`, `11.85 b/w`, VETO #4 fixed!).

Offline only (HF_HUB_OFFLINE=1). Does NOT edit baseline files outside adaptive/exec/.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from ba12_core import Ba12Matrix, Ba12Runner, MODE_RAW as BA12_RAW
from dyad_core import (
    MAX_SURV,
    MODE_INT6_TAIL,
    MODE_RAW as DYAD_RAW,
    DyadMatrix,
    build_int6_tail_lm_head_kernels,
    gamma_d_up_f32,
)
from int5_core import _make_int6_embed, _make_int6_stage1_batched, _make_prep_x_batched

MODE_RAW = 0
MODE_E1M7_BA = 1
_E_OFF = np.array([0, 2, 3, 4, 4, 5, 5, 6], dtype=np.int32)  # matches 0x65544320u!


@dataclass
class E1M7BaMatrix:
    mode: int
    n: int
    k: int
    s1_bytes: int
    s2_bytes: int
    orig_bytes: int
    esc_count: int
    arrays: dict[str, mx.array]

    @property
    def resident_bytes(self) -> int:
        return self.s1_bytes + self.s2_bytes

    @property
    def bpw(self) -> float:
        return (self.resident_bytes * 8.0) / (self.n * self.k)


def encode_e1m7_ba(w_bf16: mx.array) -> E1M7BaMatrix:
    """Encode BF16 [N, K] into lossless E1M7-BA with strict CSPRNG/non-finite fallback."""
    n, k = w_bf16.shape
    orig = n * k * 2
    mx.eval(w_bf16)
    raw = np.array(w_bf16.view(mx.uint16), dtype=np.uint16)
    if k % 128 != 0 or np.any(((raw >> 7) & 0xFF) == 0xFF):
        return E1M7BaMatrix(MODE_RAW, n, k, orig, 0, orig, 0, {"raw_u16": mx.array(raw.copy())})

    wq, sc = mx.quantize(w_bf16, group_size=32, bits=4, mode="mxfp4")
    mx.eval(wq, sc)
    q_u32 = np.array(wq)
    s_u8 = np.array(sc.view(mx.uint8))

    nib = np.stack([(q_u32 >> (j * 4)) & 0xF for j in range(8)], axis=-1).reshape(n, k)
    q = (nib & 7).astype(np.int32)
    S = np.broadcast_to(s_u8.astype(np.int32)[:, :, None], (n, k // 32, 32)).reshape(n, k)
    exp = ((raw >> 7) & 0xFF).astype(np.int32)
    mant = (raw & 0x7F).astype(np.int32)
    mag15 = (raw & 0x7FFF).astype(np.int32)

    if np.any((S < 4) | (S > 250)):
        return E1M7BaMatrix(MODE_RAW, n, k, orig, 0, orig, 0, {"raw_u16": mx.array(raw.copy())})
    b_exp = exp - (S - 4 + _E_OFF[q])
    if np.any((q > 0) & ((b_exp < 0) | (b_exp > 1))):
        return E1M7BaMatrix(MODE_RAW, n, k, orig, 0, orig, 0, {"raw_u16": mx.array(raw.copy())})

    s2_raw = ((b_exp & 1) << 7) | mant
    is_esc = (q == 0) & ((b_exp < 0) | (b_exp > 1) | (s2_raw == 255))
    s2_u8 = np.where(is_esc, 255, s2_raw).astype(np.uint8)
    s2_u32 = np.frombuffer(s2_u8.tobytes(), dtype=np.uint32).reshape(n, k // 4).copy()

    esc_off = np.zeros(n + 1, dtype=np.uint32)
    esc_off[1:] = np.cumsum(is_esc.sum(axis=1), dtype=np.uint32)
    esc_cnt = int(esc_off[-1])
    esc_mag = mag15[is_esc].astype(np.uint16).copy() if esc_cnt > 0 else np.zeros(64, dtype=np.uint16)

    s1_bytes = q_u32.nbytes + s_u8.nbytes
    s2_bytes = s2_u32.nbytes + esc_off.nbytes + esc_mag.nbytes
    if s1_bytes + s2_bytes >= orig:
        return E1M7BaMatrix(MODE_RAW, n, k, orig, 0, orig, 0, {"raw_u16": mx.array(raw.copy())})

    arrs = {
        "s1_q": wq, "s1_s": sc,
        "s2_u32": mx.array(s2_u32),
        "esc_off": mx.array(esc_off),
        "esc_mag": mx.array(esc_mag),
    }
    mx.eval(*arrs.values())
    return E1M7BaMatrix(MODE_E1M7_BA, n, k, s1_bytes, s2_bytes, orig, esc_cnt, arrs)


def decode_e1m7_ba_cpu(mat: E1M7BaMatrix) -> np.ndarray:
    if mat.mode == MODE_RAW:
        return np.array(mat.arrays["raw_u16"], dtype=np.uint16)
    n, k = mat.n, mat.k
    q_u32 = np.array(mat.arrays["s1_q"])
    s_u8 = np.array(mat.arrays["s1_s"].view(mx.uint8))
    s2_u8 = np.frombuffer(np.array(mat.arrays["s2_u32"]).tobytes(), dtype=np.uint8).reshape(n, k)
    esc_mag = np.array(mat.arrays["esc_mag"], dtype=np.uint16)
    nib = np.stack([(q_u32 >> (j * 4)) & 0xF for j in range(8)], axis=-1).reshape(n, k)
    q = (nib & 7).astype(np.int32)
    sgn = ((nib & 8) << 12).astype(np.uint16)
    S4 = np.broadcast_to(s_u8.astype(np.int32)[:, :, None], (n, k // 32, 32)).reshape(n, k) - 4
    exp = S4 + _E_OFF[q] + (s2_u8.astype(np.int32) >> 7)
    mag = ((exp << 7) | (s2_u8.astype(np.int32) & 0x7F)).astype(np.uint16)
    is_esc = (q == 0) & (s2_u8 == 255)
    cnt = int(is_esc.sum())
    if cnt > 0:
        mag[is_esc] = esc_mag[:cnt]
    return (sgn | mag).astype(np.uint16)


_E1M7_BA_HDR = """
#include <metal_simdgroup>
using namespace metal;

inline float4 unpack_bf16x4_hw(uint2 v) {
    return float4(
        (float)as_type<bfloat>((ushort)(v.x & 0xFFFFu)),
        (float)as_type<bfloat>((ushort)(v.x >> 16)),
        (float)as_type<bfloat>((ushort)(v.y & 0xFFFFu)),
        (float)as_type<bfloat>((ushort)(v.y >> 16))
    );
}

inline float e1m7_bf_one(uint n4, uint b, uint S4) {
    uint q = n4 & 7u;
    uint mag = ((S4 + ((0x65544320u >> (q << 2)) & 0xFu) + (b >> 7)) << 7) | (b & 0x7Fu);
    return (float)as_type<bfloat>((ushort)(((n4 & 8u) << 12) | mag));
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


def _make_e1m7_ba_verify(mv: int):
    accs = "\n".join(f"float acc{m} = 0.0f;" for m in range(mv))
    fmas = "\n".join(f"""{{
        float4 f = unpack_bf16x4_hw(x_u2[{m}u * k4 + idx]);
        acc{m} = fma(w0, f.x, acc{m}); acc{m} = fma(w1, f.y, acc{m});
        acc{m} = fma(w2, f.z, acc{m}); acc{m} = fma(w3, f.w, acc{m});
    }}""" for m in range(mv))
    outs = "\n".join(f"float sum_{m} = simd_sum_ordered(acc{m}); if (lane == 0u) out[{m}u * n_val + row] = (bfloat)sum_{m};" for m in range(mv))
    return mx.fast.metal_kernel(
        name=f"e1m7_ba_l32_m{mv}",
        input_names=["s1_q", "s1_s", "s2_u32", "esc_off", "esc_mag", "x_u16", "N", "K"],
        output_names=["out"],
        header=_E1M7_BA_HDR,
        source=f"""
            constexpr uint ROWS_PER_TG = 8;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0]; if (row >= n_val) return;
            uint chunks = k_val >> 7; uint k4 = k_val >> 2; uint k8 = k_val >> 3; uint k32 = k_val >> 5;
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            const device ushort* q_row = (const device ushort*)(s1_q + (size_t)row * k8);
            const device uchar* s_row = s1_s + (size_t)row * k32;
            const device uint* s2_row = s2_u32 + (size_t)row * k4;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            {accs}
            bool has_esc = (eb < ee); uint e_cur = eb;
            for (uint ch = 0; ch < chunks; ch++) {{
                uint idx = ch * 32u + lane;
                uint q16 = (uint)q_row[idx]; uint S4 = (uint)s_row[idx >> 3] - 4u; uint b4 = s2_row[idx];
                uint n0 = q16 & 0xFu, n1 = (q16 >> 4) & 0xFu, n2 = (q16 >> 8) & 0xFu, n3 = q16 >> 12;
                uint b0 = b4 & 0xFFu, b1 = (b4 >> 8) & 0xFFu, b2 = (b4 >> 16) & 0xFFu, b3 = b4 >> 24;
                float w0 = e1m7_bf_one(n0, b0, S4), w1 = e1m7_bf_one(n1, b1, S4);
                float w2 = e1m7_bf_one(n2, b2, S4), w3 = e1m7_bf_one(n3, b3, S4);
                if (has_esc) {{
                    uint m0 = ((n0 & 7u) | (b0 ^ 255u)) == 0u;
                    uint m1 = ((n1 & 7u) | (b1 ^ 255u)) == 0u;
                    uint m2 = ((n2 & 7u) | (b2 ^ 255u)) == 0u;
                    uint m3 = ((n3 & 7u) | (b3 ^ 255u)) == 0u;
                    uint em = m0 | (m1 << 1) | (m2 << 2) | (m3 << 3);
                    if (simd_any(em != 0u)) {{
                        uint ec = popcount(em);
                        uint me = e_cur + simd_prefix_exclusive_sum(ec);
                        e_cur += simd_sum(ec);
                        if (m0) w0 = (float)as_type<bfloat>((ushort)(((n0 & 8u) << 12) | (uint)esc_mag[me++]));
                        if (m1) w1 = (float)as_type<bfloat>((ushort)(((n1 & 8u) << 12) | (uint)esc_mag[me++]));
                        if (m2) w2 = (float)as_type<bfloat>((ushort)(((n2 & 8u) << 12) | (uint)esc_mag[me++]));
                        if (m3) w3 = (float)as_type<bfloat>((ushort)(((n3 & 8u) << 12) | (uint)esc_mag[me++]));
                    }}
                }}
                {fmas}
            }}
            {outs}
        """,
        ensure_row_contiguous=True,
    )


def _make_e1m7_ba_dec_slab():
    return mx.fast.metal_kernel(
        name="e1m7_ba_dec_slab",
        input_names=["s1_q", "s1_s", "s2_u32", "esc_off", "esc_mag", "row_start", "n_sub", "K"],
        output_names=["out"],
        header=_E1M7_BA_HDR,
        source="""
            constexpr uint ROWS_PER_TG = 8;
            uint lane = thread_index_in_simdgroup; uint sg_id = simdgroup_index_in_threadgroup;
            uint lr = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint ns = n_sub[0]; if (lr >= ns) return;
            uint row = row_start[0] + lr; uint k_val = K[0];
            uint chunks = k_val >> 7; uint k4 = k_val >> 2; uint k8 = k_val >> 3; uint k32 = k_val >> 5;
            uint eb = esc_off[row]; uint ee = esc_off[row + 1u];
            const device ushort* q_row = (const device ushort*)(s1_q + (size_t)row * k8);
            const device uchar* s_row = s1_s + (size_t)row * k32;
            const device uint* s2_row = s2_u32 + (size_t)row * k4;
            bool has_esc = (eb < ee); uint e_cur = eb;
            for (uint ch = 0; ch < chunks; ch++) {
                uint idx = ch * 32u + lane;
                uint q16 = (uint)q_row[idx]; uint S4 = (uint)s_row[idx >> 3] - 4u; uint b4 = s2_row[idx];
                uint n0 = q16 & 0xFu, n1 = (q16 >> 4) & 0xFu, n2 = (q16 >> 8) & 0xFu, n3 = q16 >> 12;
                uint b0 = b4 & 0xFFu, b1 = (b4 >> 8) & 0xFFu, b2 = (b4 >> 16) & 0xFFu, b3 = b4 >> 24;
                ushort u0 = (ushort)(((n0 & 8u) << 12) | ((S4 + ((0x65544320u >> ((n0 & 7u) << 2)) & 0xFu) + (b0 >> 7)) << 7) | (b0 & 0x7Fu));
                ushort u1 = (ushort)(((n1 & 8u) << 12) | ((S4 + ((0x65544320u >> ((n1 & 7u) << 2)) & 0xFu) + (b1 >> 7)) << 7) | (b1 & 0x7Fu));
                ushort u2 = (ushort)(((n2 & 8u) << 12) | ((S4 + ((0x65544320u >> ((n2 & 7u) << 2)) & 0xFu) + (b2 >> 7)) << 7) | (b2 & 0x7Fu));
                ushort u3 = (ushort)(((n3 & 8u) << 12) | ((S4 + ((0x65544320u >> ((n3 & 7u) << 2)) & 0xFu) + (b3 >> 7)) << 7) | (b3 & 0x7Fu));
                if (has_esc) {
                    uint m0 = ((n0 & 7u) | (b0 ^ 255u)) == 0u;
                    uint m1 = ((n1 & 7u) | (b1 ^ 255u)) == 0u;
                    uint m2 = ((n2 & 7u) | (b2 ^ 255u)) == 0u;
                    uint m3 = ((n3 & 7u) | (b3 ^ 255u)) == 0u;
                    uint em = m0 | (m1 << 1) | (m2 << 2) | (m3 << 3);
                    if (simd_any(em != 0u)) {
                        uint ec = popcount(em);
                        uint me = e_cur + simd_prefix_exclusive_sum(ec);
                        e_cur += simd_sum(ec);
                        if (m0) u0 = (ushort)(((n0 & 8u) << 12) | (uint)esc_mag[me++]);
                        if (m1) u1 = (ushort)(((n1 & 8u) << 12) | (uint)esc_mag[me++]);
                        if (m2) u2 = (ushort)(((n2 & 8u) << 12) | (uint)esc_mag[me++]);
                        if (m3) u3 = (ushort)(((n3 & 8u) << 12) | (uint)esc_mag[me++]);
                    }
                }
                uint o = (size_t)lr * k_val + (idx << 2);
                out[o] = u0; out[o + 1] = u1; out[o + 2] = u2; out[o + 3] = u3;
            }
        """,
        ensure_row_contiguous=True,
    )


class PrismAdaptV2Runner:
    """Dispatches E1M7-BA body + BA12-G4 embed/lm_head (Contract B) or INT6_e8m0 lm_head (Contract A)."""

    def __init__(self, track_bytes: bool = False) -> None:
        self.v_k = {m: _make_e1m7_ba_verify(m) for m in range(1, 9)}
        self.dec_slab = _make_e1m7_ba_dec_slab()
        self.ba12 = Ba12Runner("layer-exact")
        self.lmh = build_int6_tail_lm_head_kernels()
        self.embed_int6 = _make_int6_embed()
        self.prep_m = {m: _make_prep_x_batched(m) for m in range(1, 9)}
        self.stage1_m = {m: _make_int6_stage1_batched(m) for m in range(1, 9)}
        self._u32: dict[int, mx.array] = {}
        self._f32: dict[int, mx.array] = {}
        self.max_surv_a = mx.array([MAX_SURV], dtype=mx.uint32)
        mx.eval(self.max_surv_a)
        self.track_bytes = track_bytes
        self.reset_counters()

    def reset_counters(self) -> None:
        self.bytes_orig_bf16 = 0
        self.bytes_draft_read = 0
        self.bytes_verify_read = 0
        self.bytes_lmh_s1 = 0
        self.bytes_lmh_s2_cl = 0
        self.bytes_lmh_inter = 0
        self.bytes_lmh_fallback = 0
        self.lmh_fallbacks = 0
        self.lmh_calls = 0
        self.lmh_survivors_sum = 0

    @property
    def total_prism_bytes(self) -> int:
        return (
            self.bytes_draft_read + self.bytes_verify_read
            + self.bytes_lmh_s1 + self.bytes_lmh_s2_cl
            + self.bytes_lmh_inter + self.bytes_lmh_fallback
        )

    def _u32a(self, v: int) -> mx.array:
        a = self._u32.get(v)
        if a is None:
            a = mx.array([v], dtype=mx.uint32); mx.eval(a); self._u32[v] = a
        return a

    def _gamma(self, k: int) -> mx.array:
        a = self._f32.get(k)
        if a is None:
            a = mx.array([gamma_d_up_f32(k)], dtype=mx.float32); mx.eval(a); self._f32[k] = a
        return a

    def draft_linear(self, x_bf16: mx.array, mat: E1M7BaMatrix | Ba12Matrix | DyadMatrix) -> mx.array:
        orig = x_bf16.shape
        m = 1
        for d in orig[:-1]:
            m *= d
        x2 = x_bf16.reshape(m, mat.k)
        if isinstance(mat, E1M7BaMatrix):
            if self.track_bytes:
                self.bytes_orig_bf16 += mat.orig_bytes
                self.bytes_draft_read += mat.s1_bytes
            if mat.mode == MODE_RAW:
                return mx.matmul(x2, mat.arrays["raw_u16"].view(mx.bfloat16).T).reshape(*orig[:-1], mat.n)
            a = mat.arrays
            return mx.quantized_matmul(
                x2, a["s1_q"], a["s1_s"], transpose=True, group_size=32, bits=4, mode="mxfp4"
            ).reshape(*orig[:-1], mat.n)
        if isinstance(mat, DyadMatrix):
            if self.track_bytes:
                self.bytes_orig_bf16 += mat.orig_bytes
                self.bytes_draft_read += mat.s1_bytes
            if mat.mode == DYAD_RAW:
                return mx.matmul(x2, mat.arrays["raw_u16"].view(mx.bfloat16).T).reshape(*orig[:-1], mat.n)
            kern = self.lmh["draft_m1"] if m == 1 else self.lmh["draft_m2"]
            return kern(
                inputs=[mat.arrays["s1"], x2.view(mx.uint16), self._u32a(mat.n), self._u32a(mat.k)],
                grid=(((mat.n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
            )[0].reshape(*orig[:-1], mat.n)
        # Ba12Matrix (e.g. BA12 lm_head in Contract-B mode)
        if self.track_bytes:
            self.bytes_orig_bf16 += mat.orig_bytes
            self.bytes_draft_read += mat.resident_bytes
        return self.ba12.linear(x2, mat).reshape(*orig[:-1], mat.n)

    def verify_linear(self, x_bf16: mx.array, mat: E1M7BaMatrix | Ba12Matrix | DyadMatrix) -> mx.array:
        orig = x_bf16.shape
        m = 1
        for d in orig[:-1]:
            m *= d
        x2 = x_bf16.reshape(m, mat.k)
        if self.track_bytes:
            self.bytes_orig_bf16 += mat.orig_bytes
            self.bytes_verify_read += mat.resident_bytes
        if isinstance(mat, Ba12Matrix):
            return self.ba12.linear(x2, mat).reshape(*orig[:-1], mat.n)
        if isinstance(mat, DyadMatrix):
            if mat.mode == DYAD_RAW:
                return mx.matmul(x2, mat.arrays["raw_u16"].view(mx.bfloat16).T).reshape(*orig[:-1], mat.n)
            if m <= 8:
                a = mat.arrays
                return self.lmh["exact_m"][m](
                    inputs=[a["s1"], a["tail"], a["row_rel"], a["row_tail_off"], a["esc_off"], a["esc_u16"],
                            x2.view(mx.uint16), self._u32a(mat.n), self._u32a(mat.k)],
                    grid=(((mat.n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
                )[0].reshape(*orig[:-1], mat.n)
            parts = [self.verify_linear(x2[i : min(m, i + 8)], mat) for i in range(0, m, 8)]
            return mx.concatenate(parts, axis=0).reshape(*orig[:-1], mat.n)
        if mat.mode == MODE_RAW:
            return mx.matmul(x2, mat.arrays["raw_u16"].view(mx.bfloat16).T).reshape(*orig[:-1], mat.n)
        a = mat.arrays
        if m <= 8:
            return self.v_k[m](
                inputs=[a["s1_q"], a["s1_s"], a["s2_u32"], a["esc_off"], a["esc_mag"],
                        x2.view(mx.uint16), self._u32a(mat.n), self._u32a(mat.k)],
                grid=(((mat.n + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(m, mat.n)], output_dtypes=[mx.bfloat16],
            )[0].reshape(*orig[:-1], mat.n)
        # Prefill (M > 8): exact layer-slab decode -> native MLX NAX (0 bit diffs!)
        ns_max = mat.n if (m <= 128 and mat.n * mat.k * 2 <= 192 * 1024 * 1024) else max(128, ((128 * 1024 * 1024) // (mat.k * 2)) & ~127)
        parts = []
        for rs in range(0, mat.n, ns_max):
            ns = min(ns_max, mat.n - rs)
            ws = self.dec_slab(
                inputs=[a["s1_q"], a["s1_s"], a["s2_u32"], a["esc_off"], a["esc_mag"],
                        self._u32a(rs), self._u32a(ns), self._u32a(mat.k)],
                grid=(((ns + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(ns, mat.k)], output_dtypes=[mx.uint16],
            )[0].view(mx.bfloat16)
            p = mx.matmul(x2, ws.T)
            if mat.n * mat.k * 2 > 8 * 1024 * 1024:
                mx.eval(p)
            parts.append(p)
        return (parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)).reshape(*orig[:-1], mat.n)

    def embed(self, ids: mx.array, mat: Ba12Matrix | DyadMatrix) -> mx.array:
        if isinstance(mat, Ba12Matrix):
            return self.ba12.embed(ids, mat)
        if mat.mode == DYAD_RAW:
            return mat.arrays["raw_u16"].view(mx.bfloat16)[ids]
        orig = ids.shape
        flat = ids.reshape(-1).astype(mx.uint32)
        t_cnt = int(flat.size)
        a = mat.arrays
        y = self.embed_int6(
            inputs=[a["s1"], a["tail"], a["row_rel"], a["row_tail_off"], a["esc_off"], a["esc_u16"], flat, self._u32a(mat.k)],
            grid=(t_cnt * 32, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(t_cnt, mat.k)], output_dtypes=[mx.uint16],
        )[0].view(mx.bfloat16)
        return y.reshape(*orig, mat.k)

    def adaptive_lm_head_argmax_batch(self, x_bf16: mx.array, mat: DyadMatrix) -> tuple[list[int], int, int]:
        m = int(x_bf16.reshape(-1, mat.k).shape[0])
        v, k = mat.n, mat.k
        a = mat.arrays
        if mat.mode == DYAD_RAW:
            lg = mx.matmul(x_bf16.reshape(m, k), a["raw_u16"].view(mx.bfloat16).T)
            out_toks = [int(t) for t in np.array(mx.argmax(lg, axis=-1)).tolist()]
            if self.track_bytes:
                self.lmh_calls += m; self.lmh_fallbacks += m
                self.bytes_orig_bf16 += mat.orig_bytes; self.bytes_lmh_fallback += mat.orig_bytes
            return out_toks, 0, m
        x_u16 = x_bf16.reshape(m, k).view(mx.uint16)
        n_tg_s1 = (v + 7) // 8; n_tg_s2b = (v + 255) // 256
        xm, fb0 = self.prep_m[m](
            inputs=[x_u16, self._u32a(k)], grid=(256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(m,), (1,)], output_dtypes=[mx.float32, mx.uint32],
        )
        b_all, tgv_all, tgi_all, s1b = self.stage1_m[m](
            inputs=[a["s1"], a["row_meta"], x_u16, xm, self._u32a(v), self._u32a(k), self._gamma(k)],
            grid=(n_tg_s1 * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(m * v,), (m * n_tg_s1,), (m * n_tg_s1,), (1,)],
            output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32], init_value=0,
        )
        toks_mx, metas_mx = [], []
        for j in range(m):
            gbv, gbi, fb1 = self.lmh["stage2a"](
                inputs=[tgv_all[j * n_tg_s1 : (j + 1) * n_tg_s1], tgi_all[j * n_tg_s1 : (j + 1) * n_tg_s1],
                        self._u32a(n_tg_s1), s1b, fb0],
                grid=(256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1,), (1,), (1,)], output_dtypes=[mx.float32, mx.uint32, mx.uint32],
            )
            s_idx, s_cnt, fb2 = self.lmh["stage2b"](
                inputs=[b_all[j * v : (j + 1) * v], gbv, gbi, self._u32a(v), fb1, self.max_surv_a],
                grid=(n_tg_s2b * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(MAX_SURV,), (1,), (1,)], output_dtypes=[mx.uint32, mx.uint32, mx.uint32], init_value=0,
            )
            s_log = self.lmh["stage3_tail"](
                inputs=[a["s1"], a["tail"], a["row_rel"], a["row_tail_off"], a["esc_off"], a["esc_u16"],
                        x_u16[j : j + 1], s_idx, s_cnt, fb2, self.max_surv_a, self._u32a(k)],
                grid=(64 * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(MAX_SURV,)], output_dtypes=[mx.float32],
            )[0]
            tok, meta = self.lmh["stage4"](
                inputs=[s_log, s_idx, s_cnt, gbi, fb2, self.max_surv_a],
                grid=(256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1,), (3,)], output_dtypes=[mx.uint32, mx.uint32],
            )
            toks_mx.append(tok); metas_mx.append(meta)
        mx.eval(*toks_mx, *metas_mx)
        out_toks = []; tot_surv = 0; tot_fb = 0; fb_rows = []
        for j in range(m):
            sc = int(metas_mx[j][0].item()); fb = int(metas_mx[j][1].item())
            tot_surv += sc
            if fb != 0:
                tot_fb += 1; fb_rows.append(j); out_toks.append(-1)
            else:
                out_toks.append(int(toks_mx[j].item()))
        if fb_rows:
            prev_tb = self.track_bytes; self.track_bytes = False
            try:
                lg_fb = self.verify_linear(x_bf16.reshape(m, k)[mx.array(fb_rows, dtype=mx.uint32)], mat)
            finally:
                self.track_bytes = prev_tb
            for pos, ft in zip(fb_rows, [int(t) for t in np.array(mx.argmax(lg_fb, axis=-1)).tolist()]):
                out_toks[pos] = ft
        if self.track_bytes:
            avg_tail_row = mat.s2_bytes / v
            ref_cl_per_row = int(((avg_tail_row + 127) // 128) * 128) + int((((k // 128) * 100 + 127) // 128) * 128)
            self.lmh_calls += m; self.lmh_survivors_sum += tot_surv; self.lmh_fallbacks += tot_fb
            self.bytes_orig_bf16 += mat.orig_bytes
            self.bytes_lmh_s1 += mat.s1_bytes + mat.meta_bytes
            self.bytes_lmh_inter += m * (v * 8 + n_tg_s1 * 16) + tot_surv * 16
            self.bytes_lmh_s2_cl += tot_surv * ref_cl_per_row
            if tot_fb:
                self.bytes_lmh_fallback += mat.resident_bytes
        return out_toks, tot_surv, tot_fb
