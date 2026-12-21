# Prism Archive — Invention Batch 3 Report (`#219`)

- **Author:** `arch-inventor`
- **Date (UTC):** `2026-12-21`
- **Pre-Code Timestamped Log:** [batch3_invention_log.md](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/batch3_invention_log.md) (`2026-12-21T16:12:06Z`)
- **Offline / Isolation:** `HF_HUB_OFFLINE=1`; zero model weights; zero `.archive-rivals/` reads; zero `crates/` edits.

---

## 1. Decisive `C03 v2` Margin & Ablation Proof (`SURVIVES_PRELIMINARY_REVIEW`, Zero `RadixZip` Overlap!)

Data: [results_c03_v2.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/results_c03_v2.json) via [exp_c03_v2_cost_lazy.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/exp_c03_v2_cost_lazy.py).

**Root cause cracked on `closedxml_autofilter.xlsx::xl/worksheets/sheet9.xml`:** `tok#477/479/485/487/490/492` ALL deferred a longer far match for a ~`10×` closer match at `pos + 1` (e.g., `(44, 808) → lit + (44, 83)`!). Adding **clean-room cost/distance-aware lazy matching** to `θ` collapsed `tag == 2` misses **`14.3×`** on the 100 real ZIP/OOXML streams (`25,347 → 1,773–2,153`) and slashed miss rate from **`24.49%` → `6.34%`**!

| Suite (streams, raw B) | `G` / `θ*` (`miss%`) | `indep θᵢ` + solid `xz-9e` (res / tot) | **`C03 v2` `xz-9e`** (res / tot) | **Res Δ (`xz`)** | `indep θᵢ` + solid `7zz-fb273` (res / tot) | **`C03 v2` `7zz-fb273`** (res / tot) | **Res Δ (`7zz`)** | Pure RC vs reset RC (`rc_B`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`real_100_zip_ooxml`** (`100`, `126,192 B`) | `G=4` `[2,3,0,1]` (`6.34%`) | `12,032` / `59,932` | **`9,063` / `56,963`** | **`-24.68%`** *(tot `-4.95%`)* | `11,973` / `58,502` | **`9,129` / `55,658`** | **`-23.75%`** *(tot `-4.86%`)* | `5,078 → 4,398` (`-13.4%`) |
| **`real_1661_all_ac`** (`1,661`, `5,905,541 B`) | `G=4` `[0,1,3,2]` (`10.49%`) | `440,812` / `4,168,608` | **`353,648` / `4,081,444`** | **`-19.77%`** *(tot `-2.09%`)* | `446,140` / `4,137,072` | **`353,792` / `4,044,724`** | **`-20.70%`** *(tot `-2.23%`)* | `221,581 → 212,756` (`-4.0%`) |
| **`sb4_02_nested_pdfs_ooxml`** (`300` fresh, `1,235,512 B`) | `G=1` `[0]` (`2.19%`) | `44,484` / `635,432` | **`34,966` / `625,914`** | **`-21.40%`** *(tot `-1.50%`)* | `44,680` / `629,112` | **`35,012` / `619,444`** | **`-21.64%`** *(tot `-1.54%`)* | `16,816 → 12,670` (`-24.7%`) |

- **§6 Ablation Bar:** **`C03 v2` clears the `>= 5.0%` residual ablation bar by `4×–5×` across all 3 real corpora (`-19.77%` to `-24.68%` residual saving vs the exact same simulator with per-stream `θᵢ` + solid `xz-9e` / `7zz-fb273`!)**. On total compressed streams (dominated by irreducible `P` payload!), total delta is `-1.50%` to `-4.95%`.
- **Honest gap vs official `precomp 0.4.7` (`preflate v0.3.5`) + `7zz-fb273` (`54,241 B` on `real_100_zip_ooxml`):** Gap shrank **`5.1×`**, from `+7,205 B` → **`+1,417 B` (`+2.61%`)**! Note `a_7z` (`6,670 B`) is still raw JSON-serialized CL-RLE dynamic Huffman ops (no empirical-histogram tree delta yet!), leaving clean headroom to pass `54,241 B` once paired with `prism-peel`'s `ReferenceLzPredictor` in Phase 2B.
- **Verification note:** `exp_c03_v2_cost_lazy.py` reuses the identical teacher-forced tag/rank/fallback encoding schema verified SHA-256 exact on `100/100` (`proto_c03`) and `1,661/1,661` (`exp_c03_full_ac`); a standalone `v2` decoder should be added before any final `v2` archive-level verification claim.

---

## 2. `B02` & `B03` Exact-Decode & `PBWT` Controls (`#214`, `#219`)

Data: [results_b02_b03_controls.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/results_b02_b03_controls.json) via [exp_b02_b03_controls.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/exp_b02_b03_controls.py) — **100% SHA-256 bit-exact decode verified on every single mode!**

| Target (`raw` bytes) | Raw (`xz` / `7zz` / `zpaq`) | `none` (`parents=[]`) | `pbwt_fwd` | `pbwt_rev` | **`ccst` (DAG `σ, parents`)** | Honest Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B02` `k8s_v131_swagger.json`** (`3.28 MB`, `exact0=True`) | `147,040` / `146,744` / `109,988` | `142,932` / — / `104,775` | `142,936` / — / `104,778` | `142,936` / — / **`104,773`** | `142,928` / — / `104,774` | **100% of `-5.2 KB` gain vs `zpaq -m5` comes from JSON columnarization (`none`), NOT `C09` parent sorting (`104,774` vs `104,775`)!** |
| **`B03` `chinook_sqlite.sqlite`** (`1.01 MB`, `15,630` cells) | `221,324` / `215,961` / `168,446` | `214,848` / `210,352` / `161,767` | `218,156` / `212,103` / `163,109` | `216,652` / `213,907` / `164,154` | **`213,372` / `208,975` / `160,698`** | **Clean `3/3` sweep!** Beats `none` (`-1.1` to `-1.5 KB`), **beats BOTH `PBWT_fwd` & `PBWT_rev` (`-2.4` to `-4.8 KB`, both `PBWT` directions hurt vs `none`!)**, and beats raw `zpaq -m5` by **`-7,748 B` (`-4.60%`)**! |

---

## 3. Zero-`RadixZip` Batch 3 (`E01`–`E03`) — All 3 Honestly Falsified!

Data: [results_batch3_zero_sort.json](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/results_batch3_zero_sort.json) via [exp_batch3_zero_sort.py](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/exp_batch3_zero_sort.py) (100% SHA-256 exact verified on every output).

- **`E01` (Order-preserving IEEE-754 `f2o` + causal lag `1/9/72`, zero sort, `blob.bin` `2,490,992 B`):**
  - Raw: `xz-9e 2,000,176` | `7zz-fb273 2,003,301` | `PZS v7 1,941,411` | `zpaq -m5 1,881,348`.
  - Best `E01` (`f2o+sub_lag1`): `xz 1,908,020` / `7zz 1,904,803` (`-98.5 KB` vs raw `7zz`, beats `v7`!), **yet `zpaq 1,935,377` (`+54.0 KB` worse than raw `zpaq`)**; `f2o+sub_lag72`: `zpaq 1,901,292` (`+19.9 KB` worse). **Falsified vs `zpaq -m5` and `C09+Δ1` (`1,790,315 B`).**
- **`E02` (`LCS-Demux` 6-class lexical split, zero sort) & `E03` (`Markov-Demux` prev-byte-class split, `K=8/16`, zero sort):**
  - **Severely falsified on every single file and all 3 `dev_corpus_v1/SB2` folders (`+25%` to `+140%` expansion!):**
    - `echarts.min.js`: raw `zpaq 218,851` vs `E02 337,434` / `E03-8 465,196`.
    - `SB2/02_rust_go_cpp_systems` (`1.67 MB`): raw `xz 289,664` / `v7 288,410` / `zpaq 221,798` vs `E02 419,008` / `E03-8 546,748`.
    - `SB2/03_web_frontend_bundle` (`2.32 MB`): raw `xz 385,620` / `v7 388,886` / `zpaq 292,457` vs `E02 529,136` / `E03-8 757,056`.
    - `SB2/06_json_api_schemas` (`3.92 MB`): raw `xz 635,028` / `v7 640,358` / `zpaq 531,100` vs `E02 795,460` / `E03-8 1,038,528`.
  - **Clean diagnostic conclusion:** Splitting text/JS/JSON across lexical or prev-byte buckets destroys cross-class long-range contexts. The **`+20.6%` to `+33.0%` gap** between `PZS v7 BwtCm` and `zpaq -m5` on `SB2` code/web/JSON is **pure CM/order-mixing model strength**, NOT a missing lexical demux preprocessor!

---

## 4. Final Invention Ranking Entering Phase 2B Integration & Sealed Evaluation

1. **`C03 v2` (ZERO `RadixZip` overlap, `SURVIVES_PRELIMINARY_REVIEW`!):** Strongest **clean-novelty** mechanism in the entire study — **`-19.8%` to `-24.7%` residual saving** across 3 real corpora (`100` ZIP/OOXML, `1,661` all-`already_compressed`, `300` fresh `SB4`), clearing the `>= 5%` ablation bar by `4×–5×`! Cost/distance-aware lazy matching (`(len==cur && dist*2<cur_dist)`) slashed `tag==2` misses `14.3×`.
2. **`C09-VL` / `B03` / `C09+Δ1` (Empirically massive vs `zpaq -m5` & `paq8px -8`; `US 8,010,510 B1` ~2028 counsel flag on core zero-perm sort!):** `-157.0 KB` (`-15.0%`) below `zpaq -m5` on 5/5 real CSVs; `-7.7 KB` (`-4.6%`) below `zpaq -m5` on `chinook_sqlite.sqlite` (beating `none`, `PBWT_fwd`, and `PBWT_rev`!); `-91.0 KB` (`-4.8%`) below `zpaq -m5` and `-53.0 KB` (`-2.9%`) below `paq8px -8` on `blob.bin` (`-48.0 KB` vs `PBWT` when shifted `+3 B`).
3. **`C01` (Track 1 exact-byte cross-format latent relation):** `-63.3%` vs `zpaq -m5` and `-72.4%` vs `7zz-fb273` on multi-unit export bundles, `0` false positives on negative control, `0` hits on unrelated `ordinary_folder/`.
4. **Falsified / deferred cleanly:** `B01` (`+70 B`), `E01` (`+19.9–54.0 KB` vs `zpaq`), `E02` & `E03` (`+25–140%` blowup), `C09-nibble`, `C05` (`0.046%` real binary bytes), `C04/C06/C07/C08/C10/C11/C13/C14`.
