# Experiment 1 Report: Can Exactness Tell Us When to Stop Reading?

**Timestamp (UTC):** `2026-12-21T12:47:26Z`  
**Reference Arithmetic:** Exact Metal GPU `L32_e4_fma` + `simd_shuffle_down(16,8,4,2,1)` + `(bfloat)` RNE  
**MLX `argmax` Tie-Breaking Rule (Empirically Verified):** Lowest index wins equal values (incl. `-0.0 == +0.0`); non-finite triggers dense exact fallback.

## 1. Adversarial Counterexample Suite

| Case | Status | Enclosed All | Exact Match | Survivors | Contract B Certified | Sound |
|---|---|---:|---:|---:|---:|---:|
| `exact_tie_all` | CHECKED | True | True | 1/16 | 16/16 (sound=True) | **True** |
| `one_ulp_near_tie` | CHECKED | True | True | 1/16 | 16/16 (sound=True) | **True** |
| `catastrophic_cancellation` | CHECKED | True | True | 8/8 | 0/8 (sound=True) | **True** |
| `signed_zeros` | CHECKED | True | True | 1/8 | 0/8 (sound=True) | **True** |
| `bf16_subnormals_underflow` | CHECKED | True | True | 1/8 | 0/8 (sound=True) | **True** |
| `bf16_subnormals_normal_x` | CHECKED | True | True | 8/8 | 0/8 (sound=True) | **True** |
| `extreme_scale_overflow` | `FALLBACK_OVERFLOW_GUARD` | — | — | — | — | **True** |
| `pos_inf_weight` | `FALLBACK_NONFINITE` | — | — | — | — | **True** |
| `nan_weight` | `FALLBACK_NONFINITE` | — | — | — | — | **True** |
| `nan_activation` | `FALLBACK_NONFINITE` | — | — | — | — | **True** |
| `csprng_finite_256x512` | CHECKED | True | True | 1/256 | 0/256 (sound=True) | **True** |
| `csprng_prefix10_l2` | CHECKED | True | True | 60/256 | 0/256 (sound=True) | **True** |

## 2. MLX `argmax` Tie-Breaking Probe

```json
{
  "exact_tie_pos": {
    "u16_hex": [
      "0x4000",
      "0x4080",
      "0x4080",
      "0x4000"
    ],
    "mlx_argmax_idx": 1
  },
  "exact_tie_neg_zero_pos_zero": {
    "u16_hex": [
      "0xbf80",
      "0x8000",
      "0x0000",
      "0xbf80"
    ],
    "mlx_argmax_idx": 1
  },
  "exact_tie_pos_zero_neg_zero": {
    "u16_hex": [
      "0xbf80",
      "0x0000",
      "0x8000",
      "0xbf80"
    ],
    "mlx_argmax_idx": 1
  },
  "pos_inf_tie": {
    "u16_hex": [
      "0x4000",
      "0x7f80",
      "0x7f80",
      "0x7f7f"
    ],
    "mlx_argmax_idx": 1
  },
  "neg_inf_all": {
    "u16_hex": [
      "0xff80",
      "0xff80"
    ],
    "mlx_argmax_idx": 0
  },
  "nan_first": {
    "u16_hex": [
      "0x7fc0",
      "0x4000",
      "0x4080"
    ],
    "mlx_argmax_idx": 0
  },
  "nan_last": {
    "u16_hex": [
      "0x4000",
      "0x4080",
      "0x7fc0"
    ],
    "mlx_argmax_idx": 2
  },
  "subnormal_vs_zero": {
    "u16_hex": [
      "0x0000",
      "0x0001",
      "0x8001"
    ],
    "mlx_argmax_idx": 0
  }
}
```

## 3. Model: smollm2-135m (`smollm`, `lm_head=49152×576`, `56.6 MB`)

**ORACLE UPPER BOUND (theoretical only, NOT achievable):** `lm_head` is `21.0%` of weight bytes (`6.2%` of `decode_b1` time) → skipping 100% of `lm_head` caps end-to-end speedup at **`1.267×` (bytes) / `1.066×` (time)**.

**Exact Gram SVD Energy Spectrum (`lm_head`):** `{"top_16": 0.5671839503109982, "top_32": 0.5906986865781936, "top_64": 0.6310879055298664, "top_128": 0.7013482944417635, "top_256": 0.8182149697361157, "top_512": 0.9820892994779671}`

**Captured real states (`n=15`):** top1-top2 BF16 logit gap range `[0.250, 3.875]` (median `1.375`), entropy `[1.95, 9.35]` bits.

### Contract A — Exact Next-Token Decision (All Metadata + Index Bytes Charged)

| Method | Easy Mean Surv | Easy Min Surv | Easy Byte Ratio | Easy Best Ratio | Hard Mean Surv | Hard Byte Ratio | All Mean b/w |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L2_CS__INT6_g32` | 1.01% | 0.05% | 0.416× | 0.410× | 1.15% | 0.417× | 6.66 |
| `Holder__INT6_g32` | 0.80% | 0.05% | 0.421× | 0.417× | 0.90% | 0.422× | 6.75 |
| `L2_CS__INT8_g32` | 0.01% | 0.00% | 0.535× | 0.535× | 0.01% | 0.535× | 8.56 |
| `DiagScaledL2__INT8_g32` | 0.01% | 0.00% | 0.535× | 0.535× | 0.00% | 0.535× | 8.56 |
| `Holder__INT8_g32` | 0.01% | 0.00% | 0.542× | 0.542× | 0.01% | 0.542× | 8.67 |
| `MultiTier_MXFP4_INT8_Exact` | 0.01% | 0.00% | 0.542× | 0.542× | 0.01% | 0.542× | 8.67 |
| `ElemDelta__BF16_12b_m3` | 0.23% | 0.03% | 0.751× | 0.750× | 0.21% | 0.751× | 12.01 |
| `L2_CS__BF16_12b_m3` | 1.29% | 0.14% | 0.757× | 0.754× | 1.40% | 0.757× | 12.11 |
| `Holder__BF16_12b_m3` | 1.29% | 0.14% | 0.764× | 0.761× | 1.40% | 0.764× | 12.22 |
| `ElemDelta__BF16_14b_m5` | 0.01% | 0.00% | 0.875× | 0.875× | 0.01% | 0.875× | 14.00 |
| `L2_CS__BF16_14b_m5` | 0.01% | 0.00% | 0.878× | 0.878× | 0.01% | 0.878× | 14.06 |
| `Holder__BF16_14b_m5` | 0.01% | 0.00% | 0.885× | 0.885× | 0.01% | 0.885× | 14.17 |
| `DiagScaledL2__BF16_12b_m3` | 64.19% | 36.81% | 0.916× | 0.847× | 51.17% | 0.883× | 14.43 |
| `ElemDelta__BF16_10b_m1` | 97.79% | 89.49% | 0.995× | 0.964× | 97.23% | 0.993× | 15.91 |
| `L2_CS__BF16_10b_m1` | 100.00% | 99.99% | 1.007× | 1.007× | 100.00% | 1.007× | 16.11 |
| `L2_CS__MXFP4_g32` | 100.00% | 100.00% | 1.007× | 1.007× | 100.00% | 1.007× | 16.11 |
| `DiagScaledL2__MXFP4_g32` | 100.00% | 100.00% | 1.007× | 1.007× | 100.00% | 1.007× | 16.11 |
| `Holder__BF16_10b_m1` | 100.00% | 99.99% | 1.014× | 1.014× | 100.00% | 1.014× | 16.22 |
| `Holder__MXFP4_g32` | 100.00% | 100.00% | 1.014× | 1.014× | 100.00% | 1.014× | 16.22 |
| `ColPart_Exact_p12` | 100.00% | 100.00% | 1.035× | 1.035× | 100.00% | 1.035× | 16.56 |
| `ColPart_Exact_p25` | 100.00% | 100.00% | 1.035× | 1.035× | 100.00% | 1.035× | 16.56 |
| `ColPart_Exact_p50` | 100.00% | 100.00% | 1.035× | 1.035× | 100.00% | 1.035× | 16.56 |
| `SVD_r32_Exact` | 100.00% | 100.00% | 1.063× | 1.063× | 100.00% | 1.063× | 17.01 |
| `SVD_r64_Exact` | 100.00% | 100.00% | 1.119× | 1.119× | 100.00% | 1.119× | 17.91 |
| `SVD_r128_Exact` | 100.00% | 100.00% | 1.232× | 1.232× | 100.00% | 1.232× | 19.71 |
| `SVD_r256_Exact` | 100.00% | 100.00% | 1.457× | 1.457× | 100.00% | 1.457× | 23.31 |

### Contract B — Ziv-Style Bit-Identical BF16 Rounding-Bin Certification

| Matrix / Layer | Prefix / Format | b/w | L2 Certified Early | Holder Certified Early | ElemDelta Certified Early |
|---|---|---:|---:|---:|---:|
| `lm_head` | `MXFP4_g32` | 4.25 | 0.00% | 0.00% | — |
| `lm_head` | `INT6_g32` | 6.50 | 0.00% | 0.00% | — |
| `lm_head` | `INT8_g32` | 8.50 | 0.00% | 0.00% | — |
| `lm_head` | `BF16_10b_m1` | 10.00 | 0.00% | 0.00% | 0.00% |
| `lm_head` | `BF16_12b_m3` | 12.00 | 0.00% | 0.00% | 0.00% |
| `lm_head` | `BF16_14b_m5` | 14.00 | 0.00% | 0.00% | 0.00% |
| `layer0_q_proj` (576×576) | `MXFP4_4.25b` | 4.25 | 0.00% | — | — |
| `layer0_q_proj` (576×576) | `INT6_6.5b` | 6.50 | 0.00% | — | — |
| `layer0_q_proj` (576×576) | `INT8_8.5b` | 8.50 | 0.00% | — | — |
| `layer0_q_proj` (576×576) | `BF16_10b_m1` | 10.00 | 0.00% | — | 0.00% |
| `layer0_q_proj` (576×576) | `BF16_12b_m3` | 12.00 | 0.00% | — | 0.00% |
| `layer0_q_proj` (576×576) | `BF16_14b_m5` | 14.00 | 0.00% | — | 0.00% |
| `layer0_down_proj` (576×1536) | `MXFP4_4.25b` | 4.25 | 0.00% | — | — |
| `layer0_down_proj` (576×1536) | `INT6_6.5b` | 6.50 | 0.00% | — | — |
| `layer0_down_proj` (576×1536) | `INT8_8.5b` | 8.50 | 0.00% | — | — |
| `layer0_down_proj` (576×1536) | `BF16_10b_m1` | 10.00 | 0.00% | — | 0.00% |
| `layer0_down_proj` (576×1536) | `BF16_12b_m3` | 12.00 | 0.00% | — | 0.00% |
| `layer0_down_proj` (576×1536) | `BF16_14b_m5` | 14.00 | 0.00% | — | 0.00% |

## 3. Model: qwen2.5-0.5b (`qwen`, `lm_head=151936×896`, `272.3 MB`)

**ORACLE UPPER BOUND (theoretical only, NOT achievable):** `lm_head` is `27.6%` of weight bytes (`15.1%` of `decode_b1` time) → skipping 100% of `lm_head` caps end-to-end speedup at **`1.380×` (bytes) / `1.177×` (time)**.

**Exact Gram SVD Energy Spectrum (`lm_head`):** `{"top_16": 0.2167041732494717, "top_32": 0.24048296294096946, "top_64": 0.28304393411323986, "top_128": 0.3604902256576047, "top_256": 0.49960001266093146, "top_512": 0.7406090197797452}`

**Captured real states (`n=15`):** top1-top2 BF16 logit gap range `[0.000, 11.562]` (median `1.125`), entropy `[0.00, 5.76]` bits.

### Contract A — Exact Next-Token Decision (All Metadata + Index Bytes Charged)

| Method | Easy Mean Surv | Easy Min Surv | Easy Byte Ratio | Easy Best Ratio | Hard Mean Surv | Hard Byte Ratio | All Mean b/w |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L2_CS__INT6_g32` | 0.01% | 0.00% | 0.409× | 0.408× | 0.03% | 0.409× | 6.54 |
| `Holder__INT6_g32` | 0.01% | 0.00% | 0.413× | 0.413× | 0.03% | 0.413× | 6.61 |
| `MultiTier_MXFP4_INT8_Exact` | 0.00% | 0.00% | 0.445× | 0.282× | 0.00% | 0.519× | 7.60 |
| `L2_CS__INT8_g32` | 0.00% | 0.00% | 0.533× | 0.533× | 0.00% | 0.533× | 8.54 |
| `DiagScaledL2__INT8_g32` | 0.00% | 0.00% | 0.533× | 0.533× | 0.00% | 0.534× | 8.54 |
| `Holder__INT8_g32` | 0.00% | 0.00% | 0.538× | 0.538× | 0.00% | 0.538× | 8.61 |
| `ElemDelta__BF16_10b_m1` | 5.58% | 0.03% | 0.646× | 0.625× | 10.56% | 0.665× | 10.46 |
| `ElemDelta__BF16_12b_m3` | 0.01% | 0.00% | 0.750× | 0.750× | 0.02% | 0.750× | 12.00 |
| `L2_CS__BF16_12b_m3` | 0.03% | 0.00% | 0.752× | 0.752× | 0.06% | 0.752× | 12.04 |
| `DiagScaledL2__BF16_12b_m3` | 0.03% | 0.00% | 0.752× | 0.752× | 0.14% | 0.753× | 12.04 |
| `Holder__BF16_12b_m3` | 0.03% | 0.00% | 0.757× | 0.757× | 0.06% | 0.757× | 12.11 |
| `L2_CS__MXFP4_g32` | 65.74% | 5.33% | 0.752× | 0.307× | 93.10% | 0.954× | 13.32 |
| `Holder__MXFP4_g32` | 65.74% | 5.33% | 0.757× | 0.312× | 93.10% | 0.958× | 13.39 |
| `L2_CS__BF16_10b_m1` | 55.12% | 2.12% | 0.835× | 0.635× | 78.07% | 0.922× | 13.92 |
| `Holder__BF16_10b_m1` | 55.12% | 2.12% | 0.840× | 0.640× | 78.07% | 0.926× | 13.99 |
| `ElemDelta__BF16_14b_m5` | 0.00% | 0.00% | 0.875× | 0.875× | 0.00% | 0.875× | 14.00 |
| `L2_CS__BF16_14b_m5` | 0.00% | 0.00% | 0.877× | 0.877× | 0.00% | 0.877× | 14.04 |
| `Holder__BF16_14b_m5` | 0.00% | 0.00% | 0.882× | 0.882× | 0.00% | 0.882× | 14.11 |
| `DiagScaledL2__MXFP4_g32` | 97.19% | 89.76% | 0.984× | 0.929× | 96.39% | 0.978× | 15.70 |
| `ColPart_Exact_p12` | 100.00% | 100.00% | 1.033× | 1.033× | 100.00% | 1.033× | 16.54 |
| `ColPart_Exact_p25` | 100.00% | 100.00% | 1.033× | 1.033× | 100.00% | 1.033× | 16.54 |
| `ColPart_Exact_p50` | 100.00% | 100.00% | 1.033× | 1.033× | 100.00% | 1.033× | 16.54 |
| `SVD_r32_Exact` | 100.00% | 100.00% | 1.040× | 1.040× | 100.00% | 1.040× | 16.65 |
| `SVD_r64_Exact` | 100.00% | 100.00% | 1.076× | 1.076× | 100.00% | 1.076× | 17.22 |
| `SVD_r128_Exact` | 100.00% | 100.00% | 1.148× | 1.148× | 100.00% | 1.148× | 18.37 |
| `SVD_r256_Exact` | 100.00% | 100.00% | 1.292× | 1.292× | 100.00% | 1.292× | 20.67 |

### Contract B — Ziv-Style Bit-Identical BF16 Rounding-Bin Certification

| Matrix / Layer | Prefix / Format | b/w | L2 Certified Early | Holder Certified Early | ElemDelta Certified Early |
|---|---|---:|---:|---:|---:|
| `lm_head` | `MXFP4_g32` | 4.25 | 0.00% | 0.00% | — |
| `lm_head` | `INT6_g32` | 6.50 | 0.00% | 0.00% | — |
| `lm_head` | `INT8_g32` | 8.50 | 0.00% | 0.00% | — |
| `lm_head` | `BF16_10b_m1` | 10.00 | 0.00% | 0.00% | 0.00% |
| `lm_head` | `BF16_12b_m3` | 12.00 | 0.00% | 0.00% | 0.00% |
| `lm_head` | `BF16_14b_m5` | 14.00 | 0.00% | 0.00% | 0.00% |
| `layer0_q_proj` (896×896) | `MXFP4_4.25b` | 4.25 | 0.00% | — | — |
| `layer0_q_proj` (896×896) | `INT6_6.5b` | 6.50 | 0.00% | — | — |
| `layer0_q_proj` (896×896) | `INT8_8.5b` | 8.50 | 0.00% | — | — |
| `layer0_q_proj` (896×896) | `BF16_10b_m1` | 10.00 | 0.00% | — | 0.00% |
| `layer0_q_proj` (896×896) | `BF16_12b_m3` | 12.00 | 0.00% | — | 0.00% |
| `layer0_q_proj` (896×896) | `BF16_14b_m5` | 14.00 | 0.00% | — | 0.00% |
| `layer0_down_proj` (896×4864) | `MXFP4_4.25b` | 4.25 | 0.00% | — | — |
| `layer0_down_proj` (896×4864) | `INT6_6.5b` | 6.50 | 0.00% | — | — |
| `layer0_down_proj` (896×4864) | `INT8_8.5b` | 8.50 | 0.00% | — | — |
| `layer0_down_proj` (896×4864) | `BF16_10b_m1` | 10.00 | 0.00% | — | 0.00% |
| `layer0_down_proj` (896×4864) | `BF16_12b_m3` | 12.00 | 0.00% | — | 0.00% |
| `layer0_down_proj` (896×4864) | `BF16_14b_m5` | 14.00 | 0.00% | — | 0.00% |

## 3. Model: smollm2-1.7b (`smollm17b`, `lm_head=49152×2048`, `201.3 MB`)

**ORACLE UPPER BOUND (theoretical only, NOT achievable):** `lm_head` is `5.9%` of weight bytes (`5.0%` of `decode_b1` time) → skipping 100% of `lm_head` caps end-to-end speedup at **`1.062×` (bytes) / `1.053×` (time)**.

**Exact Gram SVD Energy Spectrum (`lm_head`):** `{"top_16": 0.14182007948669526, "top_32": 0.16037502459835767, "top_64": 0.1889648898761884, "top_128": 0.23702647862385176, "top_256": 0.3207798686420623, "top_512": 0.4656409078659963}`

**Captured real states (`n=15`):** top1-top2 BF16 logit gap range `[0.875, 15.750]` (median `7.000`), entropy `[0.00, 3.32]` bits.

### Contract A — Exact Next-Token Decision (All Metadata + Index Bytes Charged)

| Method | Easy Mean Surv | Easy Min Surv | Easy Byte Ratio | Easy Best Ratio | Hard Mean Surv | Hard Byte Ratio | All Mean b/w |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L2_CS__INT6_g32` | 0.23% | 0.00% | 0.409× | 0.407× | 0.22% | 0.409× | 6.54 |
| `Holder__INT6_g32` | 0.23% | 0.00% | 0.411× | 0.409× | 0.22% | 0.410× | 6.57 |
| `L2_CS__INT8_g32` | 0.00% | 0.00% | 0.532× | 0.532× | 0.00% | 0.532× | 8.52 |
| `DiagScaledL2__INT8_g32` | 0.00% | 0.00% | 0.532× | 0.532× | 0.00% | 0.532× | 8.52 |
| `Holder__INT8_g32` | 0.00% | 0.00% | 0.534× | 0.534× | 0.00% | 0.534× | 8.55 |
| `MultiTier_MXFP4_INT8_Exact` | 0.00% | 0.00% | 0.534× | 0.534× | 0.00% | 0.534× | 8.55 |
| `ElemDelta__BF16_12b_m3` | 0.01% | 0.00% | 0.750× | 0.750× | 0.01% | 0.750× | 12.00 |
| `L2_CS__BF16_12b_m3` | 0.04% | 0.00% | 0.751× | 0.751× | 0.06% | 0.751× | 12.02 |
| `Holder__BF16_12b_m3` | 0.04% | 0.00% | 0.753× | 0.753× | 0.06% | 0.753× | 12.05 |
| `DiagScaledL2__BF16_12b_m3` | 3.55% | 0.08% | 0.760× | 0.751× | 3.53% | 0.760× | 12.16 |
| `ElemDelta__BF16_14b_m5` | 0.00% | 0.00% | 0.875× | 0.875× | 0.00% | 0.875× | 14.00 |
| `L2_CS__BF16_14b_m5` | 0.00% | 0.00% | 0.876× | 0.876× | 0.00% | 0.876× | 14.02 |
| `Holder__BF16_14b_m5` | 0.00% | 0.00% | 0.878× | 0.878× | 0.00% | 0.878× | 14.05 |
| `ElemDelta__BF16_10b_m1` | 76.77% | 25.87% | 0.914× | 0.722× | 69.46% | 0.886× | 14.44 |
| `L2_CS__BF16_10b_m1` | 90.84% | 59.47% | 0.967× | 0.850× | 85.05% | 0.946× | 15.34 |
| `Holder__BF16_10b_m1` | 90.84% | 59.47% | 0.969× | 0.852× | 85.05% | 0.948× | 15.37 |
| `L2_CS__MXFP4_g32` | 100.00% | 100.00% | 1.002× | 1.002× | 100.00% | 1.002× | 16.03 |
| `DiagScaledL2__MXFP4_g32` | 100.00% | 100.00% | 1.002× | 1.002× | 100.00% | 1.002× | 16.03 |
| `Holder__MXFP4_g32` | 100.00% | 100.00% | 1.004× | 1.004× | 100.00% | 1.004× | 16.06 |
| `ColPart_Exact_p12` | 100.00% | 100.00% | 1.017× | 1.017× | 100.00% | 1.017× | 16.27 |
| `ColPart_Exact_p25` | 100.00% | 100.00% | 1.017× | 1.017× | 100.00% | 1.017× | 16.27 |
| `ColPart_Exact_p50` | 100.00% | 100.00% | 1.017× | 1.017× | 100.00% | 1.017× | 16.27 |
| `SVD_r32_Exact` | 100.00% | 100.00% | 1.018× | 1.018× | 100.00% | 1.018× | 16.29 |
| `SVD_r64_Exact` | 100.00% | 100.00% | 1.035× | 1.035× | 100.00% | 1.035× | 16.55 |
| `SVD_r128_Exact` | 100.00% | 100.00% | 1.067× | 1.067× | 100.00% | 1.067× | 17.07 |
| `SVD_r256_Exact` | 100.00% | 100.00% | 1.132× | 1.132× | 100.00% | 1.132× | 18.11 |

### Contract B — Ziv-Style Bit-Identical BF16 Rounding-Bin Certification

| Matrix / Layer | Prefix / Format | b/w | L2 Certified Early | Holder Certified Early | ElemDelta Certified Early |
|---|---|---:|---:|---:|---:|
| `lm_head` | `MXFP4_g32` | 4.25 | 0.00% | 0.00% | — |
| `lm_head` | `INT6_g32` | 6.50 | 0.00% | 0.00% | — |
| `lm_head` | `INT8_g32` | 8.50 | 0.00% | 0.00% | — |
| `lm_head` | `BF16_10b_m1` | 10.00 | 0.00% | 0.00% | 0.00% |
| `lm_head` | `BF16_12b_m3` | 12.00 | 0.00% | 0.00% | 0.00% |
| `lm_head` | `BF16_14b_m5` | 14.00 | 0.00% | 0.00% | 0.00% |
| `layer0_q_proj` (2048×2048) | `MXFP4_4.25b` | 4.25 | 0.00% | — | — |
| `layer0_q_proj` (2048×2048) | `INT6_6.5b` | 6.50 | 0.00% | — | — |
| `layer0_q_proj` (2048×2048) | `INT8_8.5b` | 8.50 | 0.00% | — | — |
| `layer0_q_proj` (2048×2048) | `BF16_10b_m1` | 10.00 | 0.00% | — | 0.00% |
| `layer0_q_proj` (2048×2048) | `BF16_12b_m3` | 12.00 | 0.00% | — | 0.00% |
| `layer0_q_proj` (2048×2048) | `BF16_14b_m5` | 14.00 | 0.00% | — | 0.00% |
| `layer0_down_proj` (2048×8192) | `MXFP4_4.25b` | 4.25 | 0.00% | — | — |
| `layer0_down_proj` (2048×8192) | `INT6_6.5b` | 6.50 | 0.00% | — | — |
| `layer0_down_proj` (2048×8192) | `INT8_8.5b` | 8.50 | 0.00% | — | — |
| `layer0_down_proj` (2048×8192) | `BF16_10b_m1` | 10.00 | 0.00% | — | 0.00% |
| `layer0_down_proj` (2048×8192) | `BF16_12b_m3` | 12.00 | 0.00% | — | 0.00% |
| `layer0_down_proj` (2048×8192) | `BF16_14b_m5` | 14.00 | 0.00% | — | 0.00% |

## 3. Model: qwen2.5-7b (`qwen7b`, `lm_head=152064×3584`, `1090.0 MB`)

**ORACLE UPPER BOUND (theoretical only, NOT achievable):** `lm_head` is `7.2%` of weight bytes (`8.8%` of `decode_b1` time) → skipping 100% of `lm_head` caps end-to-end speedup at **`1.077×` (bytes) / `1.096×` (time)**.

**Exact Gram SVD Energy Spectrum (`lm_head`):** `{"top_16": 0.12603907909562612, "top_32": 0.1359886385957495, "top_64": 0.15168526959430118, "top_128": 0.17814248135064528, "top_256": 0.22493863127844813, "top_512": 0.31018112279984944}`

**Captured real states (`n=15`):** top1-top2 BF16 logit gap range `[0.000, 14.438]` (median `1.375`), entropy `[0.00, 4.26]` bits.

### Contract A — Exact Next-Token Decision (All Metadata + Index Bytes Charged)

| Method | Easy Mean Surv | Easy Min Surv | Easy Byte Ratio | Easy Best Ratio | Hard Mean Surv | Hard Byte Ratio | All Mean b/w |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L2_CS__INT6_g32` | 0.13% | 0.00% | 0.408× | 0.407× | 0.05% | 0.407× | 6.52 |
| `Holder__INT6_g32` | 0.13% | 0.00% | 0.409× | 0.408× | 0.05% | 0.408× | 6.54 |
| `L2_CS__INT8_g32` | 0.00% | 0.00% | 0.532× | 0.532× | 0.00% | 0.532× | 8.51 |
| `DiagScaledL2__INT8_g32` | 0.00% | 0.00% | 0.532× | 0.532× | 0.00% | 0.532× | 8.51 |
| `MultiTier_MXFP4_INT8_Exact` | 0.00% | 0.00% | 0.533× | 0.532× | 0.00% | 0.533× | 8.53 |
| `Holder__INT8_g32` | 0.00% | 0.00% | 0.533× | 0.533× | 0.00% | 0.533× | 8.53 |
| `ElemDelta__BF16_12b_m3` | 0.01% | 0.00% | 0.750× | 0.750× | 0.02% | 0.750× | 12.00 |
| `L2_CS__BF16_12b_m3` | 0.51% | 0.00% | 0.752× | 0.751× | 0.11% | 0.751× | 12.02 |
| `Holder__BF16_12b_m3` | 0.51% | 0.00% | 0.753× | 0.752× | 0.11% | 0.752× | 12.04 |
| `DiagScaledL2__BF16_12b_m3` | 5.64% | 0.36% | 0.765× | 0.751× | 7.58% | 0.770× | 12.27 |
| `ElemDelta__BF16_10b_m1` | 35.98% | 0.16% | 0.760× | 0.626× | 82.27% | 0.934× | 13.27 |
| `ElemDelta__BF16_14b_m5` | 0.00% | 0.00% | 0.875× | 0.875× | 0.00% | 0.875× | 14.00 |
| `L2_CS__BF16_14b_m5` | 0.00% | 0.00% | 0.876× | 0.876× | 0.00% | 0.876× | 14.01 |
| `Holder__BF16_14b_m5` | 0.00% | 0.00% | 0.877× | 0.877× | 0.00% | 0.877× | 14.03 |
| `L2_CS__BF16_10b_m1` | 97.51% | 83.42% | 0.992× | 0.939× | 100.00% | 1.001× | 15.93 |
| `Holder__BF16_10b_m1` | 97.51% | 83.42% | 0.993× | 0.940× | 100.00% | 1.002× | 15.95 |
| `L2_CS__MXFP4_g32` | 99.96% | 99.73% | 1.001× | 0.999× | 100.00% | 1.001× | 16.01 |
| `DiagScaledL2__MXFP4_g32` | 100.00% | 100.00% | 1.001× | 1.001× | 100.00% | 1.001× | 16.02 |
| `Holder__MXFP4_g32` | 99.96% | 99.73% | 1.002× | 1.000× | 100.00% | 1.002× | 16.03 |
| `SVD_r32_Exact` | 100.00% | 100.00% | 1.010× | 1.010× | 100.00% | 1.010× | 16.16 |
| `ColPart_Exact_p12` | 100.00% | 100.00% | 1.016× | 1.016× | 100.00% | 1.016× | 16.26 |
| `ColPart_Exact_p25` | 100.00% | 100.00% | 1.016× | 1.016× | 100.00% | 1.016× | 16.26 |
| `ColPart_Exact_p50` | 100.00% | 100.00% | 1.016× | 1.016× | 100.00% | 1.016× | 16.26 |
| `SVD_r64_Exact` | 100.00% | 100.00% | 1.019× | 1.019× | 100.00% | 1.019× | 16.31 |
| `SVD_r128_Exact` | 100.00% | 100.00% | 1.038× | 1.038× | 100.00% | 1.038× | 16.60 |
| `SVD_r256_Exact` | 100.00% | 100.00% | 1.074× | 1.074× | 100.00% | 1.074× | 17.19 |

### Contract B — Ziv-Style Bit-Identical BF16 Rounding-Bin Certification

| Matrix / Layer | Prefix / Format | b/w | L2 Certified Early | Holder Certified Early | ElemDelta Certified Early |
|---|---|---:|---:|---:|---:|
| `lm_head` | `MXFP4_g32` | 4.25 | 0.00% | 0.00% | — |
| `lm_head` | `INT6_g32` | 6.50 | 0.00% | 0.00% | — |
| `lm_head` | `INT8_g32` | 8.50 | 0.00% | 0.00% | — |
| `lm_head` | `BF16_10b_m1` | 10.00 | 0.00% | 0.00% | 0.00% |
| `lm_head` | `BF16_12b_m3` | 12.00 | 0.00% | 0.00% | 0.00% |
| `lm_head` | `BF16_14b_m5` | 14.00 | 0.00% | 0.00% | 0.00% |
| `layer0_q_proj` (3584×3584) | `MXFP4_4.25b` | 4.25 | 0.00% | — | — |
| `layer0_q_proj` (3584×3584) | `INT6_6.5b` | 6.50 | 0.00% | — | — |
| `layer0_q_proj` (3584×3584) | `INT8_8.5b` | 8.50 | 0.00% | — | — |
| `layer0_q_proj` (3584×3584) | `BF16_10b_m1` | 10.00 | 0.00% | — | 0.00% |
| `layer0_q_proj` (3584×3584) | `BF16_12b_m3` | 12.00 | 0.00% | — | 0.00% |
| `layer0_q_proj` (3584×3584) | `BF16_14b_m5` | 14.00 | 0.00% | — | 0.00% |
| `layer0_down_proj` (3584×18944) | `MXFP4_4.25b` | 4.25 | 0.00% | — | — |
| `layer0_down_proj` (3584×18944) | `INT6_6.5b` | 6.50 | 0.00% | — | — |
| `layer0_down_proj` (3584×18944) | `INT8_8.5b` | 8.50 | 0.00% | — | — |
| `layer0_down_proj` (3584×18944) | `BF16_10b_m1` | 10.00 | 0.00% | — | 0.00% |
| `layer0_down_proj` (3584×18944) | `BF16_12b_m3` | 12.00 | 0.00% | — | 0.00% |
| `layer0_down_proj` (3584×18944) | `BF16_14b_m5` | 14.00 | 0.00% | — | 0.00% |
