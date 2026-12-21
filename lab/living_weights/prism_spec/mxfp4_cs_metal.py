"""PRISM-SPEC MXFP4-CS Metal engine: native MLX MXFP4 draft + zero-scratch exact BF16 verify.

Stream 1 (4.25 b/w, unmodified MLX `mx.quantize(..., mode="mxfp4")`):
  - Draft executes natively via `mx.quantized_matmul(..., mode="mxfp4")`!
Stream 2 (~7.2 b/w, exact MLX round-to-nearest-even conditional tail, inline u8 escapes):
  - `lo6` (6.00 b/w fixed), `hi_buf` (block-byte-aligned), `blk_hi_len` (u8/32w), `chunk_off` (u32/512w).
  - Verify decodes Stream 1 + Stream 2 in registers (or `W_tg` for exact MLX `L32_e4_fma` order)
    with ZERO DRAM scratch, reconstructing exact BF16 for all M tokens in a single DRAM pass!
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

_LIB_PATH = Path(__file__).resolve().parent / "libmxfp4_cs.dylib"
_LIB = ctypes.CDLL(str(_LIB_PATH))
_LIB.build_mlx_mxfp4_lo_tbl.argtypes = [ctypes.POINTER(ctypes.c_uint16)]
_LIB.build_mlx_mxfp4_lo_tbl.restype = None
_LIB.encode_mxfp4_cs_stream2.argtypes = [
    ctypes.POINTER(ctypes.c_uint16),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint16),
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint8),
]
_LIB.encode_mxfp4_cs_stream2.restype = ctypes.c_uint64
_LIB.decode_mxfp4_cs_cpu.argtypes = [
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_uint16),
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_uint16),
]
_LIB.decode_mxfp4_cs_cpu.restype = None

_LO_TBL_NP = np.zeros(256 * 8, dtype=np.uint16)
_LIB.build_mlx_mxfp4_lo_tbl(_LO_TBL_NP.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)))
LO_TBL_MX = mx.array(_LO_TBL_NP)
mx.eval(LO_TBL_MX)

MODE_RAW = 0
MODE_MXFP4_CS = 1


@dataclass
class Mxfp4CsMatrix:
    mode: int
    n: int
    k: int
    orig_bytes: int
    resident_bytes: int
    # Stream 1 (native MLX MXFP4, unchanged!)
    s1_q: mx.array | None = None
    s1_s: mx.array | None = None
    # Stream 2 (exact conditional tail)
    lo6: mx.array | None = None
    blk_hi_len: mx.array | None = None
    chunk_off: mx.array | None = None
    hi_buf: mx.array | None = None
    # Fallback
    raw_bf16: mx.array | None = None

    @property
    def bpw(self) -> float:
        return (self.resident_bytes * 8.0) / (self.n * self.k)


def encode_mxfp4_cs_mlx(w_bf16: mx.array, force_raw: bool = False) -> Mxfp4CsMatrix:
    """Encode 2D BF16 matrix into MXFP4-CS using MLX's exact native `mxfp4` Stream 1."""
    n, k = w_bf16.shape
    orig_bytes = n * k * 2
    if force_raw or (k % 512 != 0):
        mx.eval(w_bf16)
        return Mxfp4CsMatrix(MODE_RAW, n, k, orig_bytes, orig_bytes, raw_bf16=w_bf16)

    wq, sc = mx.quantize(w_bf16, group_size=32, bits=4, mode="mxfp4")
    mx.eval(w_bf16, wq, sc)

    raw_np = np.ascontiguousarray(np.array(w_bf16.view(mx.uint16)), dtype=np.uint16)
    q_np = np.ascontiguousarray(np.array(wq), dtype=np.uint32)
    s_np = np.ascontiguousarray(np.array(sc.view(mx.uint8)), dtype=np.uint8)

    total_blks = n * (k // 32)
    chunks_per_row = (k // 32 + 15) // 16
    lo6_np = np.empty(total_blks * 24, dtype=np.uint8)
    blk_len_np = np.empty(total_blks, dtype=np.uint8)
    chunk_off_np = np.empty(n * chunks_per_row + 1, dtype=np.uint32)
    hi_tmp = np.empty(total_blks * 64 + 8, dtype=np.uint8)

    hi_bytes = int(
        _LIB.encode_mxfp4_cs_stream2(
            raw_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            q_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            s_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            _LO_TBL_NP.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            n,
            k,
            lo6_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            blk_len_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            chunk_off_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            hi_tmp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
    )
    if hi_bytes == (1 << 64) - 1:
        return Mxfp4CsMatrix(MODE_RAW, n, k, orig_bytes, orig_bytes, raw_bf16=w_bf16)

    hi_padded_bytes = ((hi_bytes + 15) // 4) * 4 + 16
    hi_np = np.zeros(hi_padded_bytes, dtype=np.uint8)
    if hi_bytes > 0:
        hi_np[:hi_bytes] = hi_tmp[:hi_bytes]

    resident = q_np.nbytes + s_np.nbytes + lo6_np.nbytes + blk_len_np.nbytes + chunk_off_np.nbytes + hi_bytes + 16
    if resident >= orig_bytes:
        return Mxfp4CsMatrix(MODE_RAW, n, k, orig_bytes, orig_bytes, raw_bf16=w_bf16)

    # Note: lo6 is 24B/block (uint32-aligned); hi_buf viewed as uint32 for aligned word refills.
    lo6_mx = mx.array(np.frombuffer(lo6_np.tobytes(), dtype=np.uint32).copy())
    blk_len_mx = mx.array(blk_len_np)
    chunk_off_mx = mx.array(chunk_off_np)
    hi_mx = mx.array(np.frombuffer(hi_np.tobytes(), dtype=np.uint32).copy())
    mx.eval(wq, sc, lo6_mx, blk_len_mx, chunk_off_mx, hi_mx)
    return Mxfp4CsMatrix(
        MODE_MXFP4_CS,
        n,
        k,
        orig_bytes,
        resident,
        s1_q=wq,
        s1_s=sc,
        lo6=lo6_mx,
        blk_hi_len=blk_len_mx,
        chunk_off=chunk_off_mx,
        hi_buf=hi_mx,
    )


def decode_mxfp4_cs_to_u16(mat: Mxfp4CsMatrix) -> np.ndarray:
    if mat.mode == MODE_RAW:
        return np.array(mat.raw_bf16.view(mx.uint16))
    q_np = np.ascontiguousarray(np.array(mat.s1_q), dtype=np.uint32)
    s_np = np.ascontiguousarray(np.array(mat.s1_s.view(mx.uint8)), dtype=np.uint8)
    lo6_np = np.ascontiguousarray(np.frombuffer(np.array(mat.lo6).tobytes(), dtype=np.uint8))
    blk_len_np = np.ascontiguousarray(np.array(mat.blk_hi_len), dtype=np.uint8)
    chunk_off_np = np.ascontiguousarray(np.array(mat.chunk_off), dtype=np.uint32)
    hi_np = np.ascontiguousarray(np.frombuffer(np.array(mat.hi_buf).tobytes(), dtype=np.uint8))
    out = np.empty((mat.n, mat.k), dtype=np.uint16)
    _LIB.decode_mxfp4_cs_cpu(
        q_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        s_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        lo6_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        blk_len_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        chunk_off_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        hi_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        _LO_TBL_NP.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        mat.n,
        mat.k,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
    )
    return out


_METAL_HEADER = """
#include <metal_simdgroup>
using namespace metal;

constant int LO_OFF[8] = {0, -255, -64, 33, 96, 161, 224, 289};

struct HiReader {
    const device uint* p;
    uint wi;
    ulong acc;
    uint avail;

    inline void init(const device uint* hi_u32, uint byte_off) {
        p = hi_u32;
        wi = byte_off >> 2;
        uint sh = (byte_off & 3u) << 3;
        ulong w0 = (ulong)p[wi];
        ulong w1 = (ulong)p[wi + 1u];
        acc = (w0 | (w1 << 32)) >> sh;
        avail = 64u - sh;
        wi += 2u;
    }
    inline void ensure16() {
        if (avail <= 32u) {
            acc |= ((ulong)p[wi++]) << avail;
            avail += 32u;
        }
    }
    inline uint read(uint n) {
        uint v = (uint)acc & ((1u << n) - 1u);
        acc >>= n;
        avail -= n;
        return v;
    }
};

inline float4 unpack_bf16x4(uint2 v) {
    return float4(
        as_type<float>((v.x & 0xFFFFu) << 16),
        as_type<float>(v.x & 0xFFFF0000u),
        as_type<float>((v.y & 0xFFFFu) << 16),
        as_type<float>(v.y & 0xFFFF0000u)
    );
}
"""

_DECODE_BLOCK_BODY = """
    // Decode 1 MXFP4-CS block (32 weights) with zero-table LO_OFF + aligned uint32 HiReader + ctz.
    uint4 qv = ((const device uint4*)s1_q)[blk];
    uint S = (uint)s1_s[blk];
    int s_base = (int)(S << 7);
    const device uint* l6u = lo6 + blk * 6u;
    HiReader hr;
    hr.init(hi_buf, hi_byte_off);
    uint qwords[4] = {qv.x, qv.y, qv.z, qv.w};
    uint lw0 = l6u[0]; uint lw1 = l6u[1]; uint lw2 = l6u[2];
    uint lw3 = l6u[3]; uint lw4 = l6u[4]; uint lw5 = l6u[5];
    uint lbytes[6] = {lw0, lw1, lw2, lw3, lw4, lw5};
    #pragma unroll
    for (uint g = 0; g < 8u; g++) {
        uint bit0 = g * 24u;
        uint w_i = bit0 >> 5;
        uint sh = bit0 & 31u;
        uint v24 = (lbytes[w_i] >> sh);
        if (sh > 8u) v24 |= (lbytes[w_i + 1u] << (32u - sh));
        v24 &= 0xFFFFFFu;
        uint qword = qwords[g >> 1];
        uint qshift0 = (g & 1u) ? 16u : 0u;
        hr.ensure16();
        #pragma unroll
        for (uint j = 0; j < 4u; j++) {
            hr.ensure16();
            uint nib = (qword >> (qshift0 + j * 4u)) & 0xFu;
            uint sgn = (nib >> 3) << 15;
            uint q = nib & 7u;
            uint l6 = (v24 >> (j * 6u)) & 0x3Fu;
            uint u16;
            if (q == 0u) {
                uint m6 = hr.read(1u);
                uint d = ctz(~((uint)hr.acc & 0x3Fu));
                if (d >= 6u) {
                    hr.acc >>= 6u; hr.avail -= 6u;
                    uint e = hr.read(8u);
                    u16 = sgn | (e << 7) | (m6 << 6) | l6;
                } else {
                    hr.acc >>= (d + 1u); hr.avail -= (d + 1u);
                    uint e = S - 3u - d;
                    u16 = sgn | (e << 7) | (m6 << 6) | l6;
                }
            } else {
                uint lo = (uint)(s_base + LO_OFF[q]);
                uint rem = l6;
                if (q == 1u) {
                    uint b0 = hr.read(1u);
                    if (b0 != 0u) rem += (hr.read(1u) ? 128u : 64u);
                } else if (q == 2u) {
                    rem += hr.read(1u) << 6;
                } else if ((q == 4u || q == 6u) && l6 == 63u) {
                    rem = 63u + hr.read(2u);
                }
                u16 = sgn | (lo + rem);
            }
            dst_w[g * 4u + j] = (ushort)u16;
        }
    }
"""


def make_mxfp4_cs_verify_kernel(m_val: int, exact_order: bool = True):
    """Build fused MXFP4-CS batched verify kernel for M = 1..8 (ZERO DRAM scratch).

    exact_order=True: decodes 32 blocks (1024w) per SG via W_tg (2 KiB/SG) and accumulates in
    EXACT MLX `gemv_t` L32_e4_fma order -> 0 bit diffs vs stock MLX BF16 M=1!
    exact_order=False: pure-register direct accumulate (zero W_tg, zero barrier; ~1 ULP FP32 diff).
    """
    tag = "exact" if exact_order else "fast"
    if exact_order:
        body = f"""
            constexpr uint ROWS_PER_TG = 8;
            constexpr uint M_VAL = {m_val};
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint blks_per_row = k_val >> 5;
            uint chunks_per_row = (blks_per_row + 15u) >> 4;
            uint row_blk0 = row * blks_per_row;
            uint row_ch0 = row * chunks_per_row;

            threadgroup ushort W_tg[ROWS_PER_TG][1024]; // 16 KiB total
            threadgroup ushort* my_tg = W_tg[sg_id];
            const device uint2* x_u2 = (const device uint2*)x_u16;
            uint k_u2_stride = k_val >> 2;

            float acc[M_VAL];
            #pragma unroll
            for (uint m = 0; m < M_VAL; m++) acc[m] = 0.0f;

            for (uint ch0 = 0; ch0 < chunks_per_row; ch0 += 2u) {{
                bool has_c1 = (ch0 + 1u) < chunks_per_row;
                uint which_c = lane >> 4; // 0 for lanes 0..15, 1 for lanes 16..31
                uint sub_b = lane & 15u;
                uint ch = ch0 + which_c;
                bool active_lane = (which_c == 0u) || has_c1;
                uint blk = row_blk0 + ch * 16u + sub_b;
                uint blen = active_lane ? (uint)blk_hi_len[blk] : 0u;
                // Compute block hi_buf offset inside each 16-block chunk via warp prefix sum.
                uint base_off = active_lane ? chunk_off[row_ch0 + ch] : 0u;
                uint psum = simd_prefix_exclusive_sum(blen);
                if (which_c == 1u) {{
                    // Subtract chunk 0 total byte len (lane 15's psum + blen)!
                    uint c0_tot = simd_shuffle(psum + blen, 15u);
                    psum -= c0_tot;
                }}
                if (active_lane) {{
                    uint hi_byte_off = base_off + psum;
                    threadgroup ushort* dst_w = my_tg + lane * 32u;
                    {_DECODE_BLOCK_BODY}
                }}
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint n_subs = has_c1 ? 8u : 4u;
                uint col_u2_base = (ch0 << 7) + lane;
                for (uint sub = 0; sub < n_subs; sub++) {{
                    uint2 w01 = *(const threadgroup uint2*)(my_tg + sub * 128u + lane * 4u);
                    float4 fw = unpack_bf16x4(w01);
                    uint xu2 = col_u2_base + sub * 32u;
                    #pragma unroll
                    for (uint m = 0; m < M_VAL; m++) {{
                        float4 fx = unpack_bf16x4(x_u2[(size_t)m * k_u2_stride + xu2]);
                        acc[m] = fma(fw.x, fx.x, acc[m]);
                        acc[m] = fma(fw.y, fx.y, acc[m]);
                        acc[m] = fma(fw.z, fx.z, acc[m]);
                        acc[m] = fma(fw.w, fx.w, acc[m]);
                    }}
                }}
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }}
            #pragma unroll
            for (uint m = 0; m < M_VAL; m++) {{
                float s = acc[m];
                s += simd_shuffle_down(s, 16);
                s += simd_shuffle_down(s, 8);
                s += simd_shuffle_down(s, 4);
                s += simd_shuffle_down(s, 2);
                s += simd_shuffle_down(s, 1);
                if (lane == 0u) out[(size_t)m * n_val + row] = (bfloat)s;
            }}
        """
    else:
        body = f"""
            constexpr uint ROWS_PER_TG = 8;
            constexpr uint M_VAL = {m_val};
            uint lane = thread_index_in_simdgroup;
            uint sg_id = simdgroup_index_in_threadgroup;
            uint row = threadgroup_position_in_grid.x * ROWS_PER_TG + sg_id;
            uint n_val = N[0]; uint k_val = K[0];
            if (row >= n_val) return;
            uint blks_per_row = k_val >> 5;
            uint chunks_per_row = (blks_per_row + 15u) >> 4;
            uint row_blk0 = row * blks_per_row;
            uint row_ch0 = row * chunks_per_row;
            const device uint2* x_u2 = (const device uint2*)x_u16;
            uint k_u2_stride = k_val >> 2;
            float acc[M_VAL];
            #pragma unroll
            for (uint m = 0; m < M_VAL; m++) acc[m] = 0.0f;

            for (uint ch0 = 0; ch0 < chunks_per_row; ch0 += 2u) {{
                bool has_c1 = (ch0 + 1u) < chunks_per_row;
                uint which_c = lane >> 4;
                uint sub_b = lane & 15u;
                uint ch = ch0 + which_c;
                bool active_lane = (which_c == 0u) || has_c1;
                uint blk = row_blk0 + ch * 16u + sub_b;
                uint blen = active_lane ? (uint)blk_hi_len[blk] : 0u;
                uint base_off = active_lane ? chunk_off[row_ch0 + ch] : 0u;
                uint psum = simd_prefix_exclusive_sum(blen);
                if (which_c == 1u) {{
                    psum -= simd_shuffle(psum + blen, 15u);
                }}
                if (active_lane) {{
                    uint hi_byte_off = base_off + psum;
                    ushort dst_w[32];
                    {_DECODE_BLOCK_BODY}
                    uint blk_u2 = (ch * 16u + sub_b) * 8u;
                    #pragma unroll
                    for (uint t = 0; t < 8u; t++) {{
                        uint2 w01 = uint2(
                            (uint)dst_w[t * 4u + 0u] | ((uint)dst_w[t * 4u + 1u] << 16),
                            (uint)dst_w[t * 4u + 2u] | ((uint)dst_w[t * 4u + 3u] << 16)
                        );
                        float4 fw = unpack_bf16x4(w01);
                        uint xu2 = blk_u2 + t;
                        #pragma unroll
                        for (uint m = 0; m < M_VAL; m++) {{
                            float4 fx = unpack_bf16x4(x_u2[(size_t)m * k_u2_stride + xu2]);
                            acc[m] = fma(fw.x, fx.x, acc[m]);
                            acc[m] = fma(fw.y, fx.y, acc[m]);
                            acc[m] = fma(fw.z, fx.z, acc[m]);
                            acc[m] = fma(fw.w, fx.w, acc[m]);
                        }}
                    }}
                }}
            }}
            #pragma unroll
            for (uint m = 0; m < M_VAL; m++) {{
                float s = acc[m];
                s += simd_shuffle_down(s, 16);
                s += simd_shuffle_down(s, 8);
                s += simd_shuffle_down(s, 4);
                s += simd_shuffle_down(s, 2);
                s += simd_shuffle_down(s, 1);
                if (lane == 0u) out[(size_t)m * n_val + row] = (bfloat)s;
            }}
        """

    return mx.fast.metal_kernel(
        name=f"mxfp4_cs_verify_{tag}_m{m_val}",
        input_names=["s1_q", "s1_s", "lo6", "blk_hi_len", "chunk_off", "hi_buf", "x_u16", "N", "K"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=body,
        ensure_row_contiguous=True,
    )


def make_mxfp4_cs_embed_kernel():
    """Exact row gather from MXFP4-CS (for embed_tokens; 0 bit diffs, zero full matrix unpack!)."""
    return mx.fast.metal_kernel(
        name="mxfp4_cs_embed_gather",
        input_names=["s1_q", "s1_s", "lo6", "blk_hi_len", "chunk_off", "hi_buf", "ids", "K"],
        output_names=["out"],
        header=_METAL_HEADER,
        source=f"""
            uint tok = threadgroup_position_in_grid.y;
            uint ch = threadgroup_position_in_grid.x;
            uint sub_b = thread_index_in_simdgroup;
            if (sub_b >= 16u) return;
            uint row = (uint)ids[tok];
            uint k_val = K[0];
            uint blks_per_row = k_val >> 5;
            uint chunks_per_row = (blks_per_row + 15u) >> 4;
            uint blk = row * blks_per_row + ch * 16u + sub_b;
            uint blen = (uint)blk_hi_len[blk];
            uint psum = simd_prefix_exclusive_sum(blen);
            uint base_off = chunk_off[row * chunks_per_row + ch];
            uint hi_byte_off = base_off + psum;
            ushort dst_w[32];
            {_DECODE_BLOCK_BODY}
            uint out_off = tok * k_val + (ch * 16u + sub_b) * 32u;
            for (uint i = 0; i < 32u; i++) out[out_off + i] = as_type<bfloat>(dst_w[i]);
        """,
        ensure_row_contiguous=True,
    )


class Mxfp4CsRunner:
    def __init__(self, exact_order: bool = True):
        self.exact_order = exact_order
        self._verify: dict[int, object] = {}
        self._embed = make_mxfp4_cs_embed_kernel()
        self._n_cache: dict[int, mx.array] = {}
        self._k_cache: dict[int, mx.array] = {}

    def _u32(self, cache: dict[int, mx.array], val: int) -> mx.array:
        arr = cache.get(val)
        if arr is None:
            arr = mx.array([val], dtype=mx.uint32)
            mx.eval(arr)
            cache[val] = arr
        return arr

    def linear_draft(self, x: mx.array, mat: Mxfp4CsMatrix) -> mx.array:
        if mat.mode == MODE_RAW:
            return mx.matmul(x, mat.raw_bf16.T)
        return mx.quantized_matmul(x, mat.s1_q, scales=mat.s1_s, transpose=True, group_size=32, bits=4, mode="mxfp4")

    def linear_verify(self, x: mx.array, mat: Mxfp4CsMatrix) -> mx.array:
        if mat.mode == MODE_RAW:
            return mx.matmul(x, mat.raw_bf16.T)
        orig_shape = x.shape
        x2 = x.reshape(-1, mat.k)
        m = int(x2.shape[0])
        if m > 8:
            # Chunk long prefills into M=8 verify strips (or caller uses layer-exact for prompt prefill).
            outs = [self.linear_verify(x2[i : i + 8], mat) for i in range(0, m, 8)]
            return mx.concatenate(outs, axis=0).reshape(*orig_shape[:-1], mat.n)
        kern = self._verify.get(m)
        if kern is None:
            kern = make_mxfp4_cs_verify_kernel(m, exact_order=self.exact_order)
            self._verify[m] = kern
        n_tg = (mat.n + 7) // 8
        out = kern(
            inputs=[
                mat.s1_q,
                mat.s1_s.view(mx.uint8),
                mat.lo6,
                mat.blk_hi_len,
                mat.chunk_off,
                mat.hi_buf,
                x2.view(mx.uint16),
                self._u32(self._n_cache, mat.n),
                self._u32(self._k_cache, mat.k),
            ],
            grid=(n_tg * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m, mat.n)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out.reshape(*orig_shape[:-1], mat.n)

    def embed(self, ids: mx.array, mat: Mxfp4CsMatrix) -> mx.array:
        if mat.mode == MODE_RAW:
            return mat.raw_bf16[ids]
        orig_shape = ids.shape
        flat = ids.reshape(-1).astype(mx.int32)
        t = int(flat.shape[0])
        chunks = mat.k // 512
        out = self._embed(
            inputs=[
                mat.s1_q,
                mat.s1_s.view(mx.uint8),
                mat.lo6,
                mat.blk_hi_len,
                mat.chunk_off,
                mat.hi_buf,
                flat,
                self._u32(self._k_cache, mat.k),
            ],
            grid=(chunks * 32, t, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(t, mat.k)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return out.reshape(*orig_shape, mat.k)
