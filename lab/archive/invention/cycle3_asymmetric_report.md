# Asymmetric Cycle 3 Report (`#271`, `#275`, `#283`)

**Date:** `2026-12-21` | **Author:** `arch-inventor`  
**Workspace:** `/Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/`  
**Pre-implementation immutable logs (untouched, SHA-256 verified):**
- `asymmetric_cycle3_log.md` (`2026-12-21T18:11:11Z`, `sha256: 71b1cafef714da5e978baa30e89d5d5e71cdf784d6d06d9dd71bc1345794b8ca`) — `A19`, `A19-P`, `A17-Striped`, `A15`.
- `asymmetric_cycle3_a20_log.md` (`2026-12-21T18:13:42Z`, `sha256: 0a3b5059a0fdaa32c602d4e1e58856214e980f3694fe1ab63d09a24f7f35462c`) — `A20` (`SPP`).

**Constraints respected:** zero reads of `.archive-rivals/` source, zero edits to `crates/`/`pzm-review/`/`pzm-docs/`, `HF_HUB_OFFLINE=1`, zero model downloads, zero hardcoded English/domain dictionaries, `#![forbid(unsafe_code)]`, zero external crates, zero stray `tmp_*` dirs.  
**Prior-art labels (`#270`, `#279`, `#281`, NOT legal FTO):** `A20`, `A17-Striped`, `A19`, `A19-P Part 1 (ParamSplit)`, `BCJ+RIP`, `FLAC+LPC6`, and `CVNA v3-fast` are **`ENGINEERING_ONLY / NO_NOVELTY`**. Counsel awareness flag **`US 8,010,510 B1`** (`RadixZip`, Google Inc., nominal ~`2028`) applies to progressive column sorting in both `A06+A12 v4` and `CVNA v3-fast`.

---

## 1. Major Cycle 3 Engineering Bug Found & Fixed (`u8 >> 8` Wrap!)

In both `proto_fast_cm.rs` and `proto_a20_spp.rs`, the `MatchModel` bit shift wrote `u8 >> (bit_i + 1)`. At `bit_i == 7`, Rust release builds wrap `u8 >> 8` to `mb >> 0`, corrupting the MSB bit-history prediction on every non-zero byte. Changing this to **`(mb as u32) >> (bit_i + 1)`** immediately unlocked:
- `dev_all4_10fam` raw `A20`: `58,971 -> 57,283 B` (**`-1,688 B`**).
- `echarts.min.js` (`1,030,855 B`): `~272.1 KB -> 257,606 B` (**`-14.5 KB`**), and `ParamSplit+A20` -> **`247,312 B`**.
- `proto_fast_cm` online `02_code_file.js`: `5,531 -> 5,457 B` (`12.277 ms` dec, `EXACT=PASS`).

---

## 2. Exact Results vs ALL FOUR (`all4_calib_v1`, `56,752 B` raw)

Baselines from `lab/archive/rivals/all4_calib_baseline.json` (zero-external-dict confirmed `#278`/`#282`). All prototype outputs verified `100%` bit-exact (`cmp`).

| Workload (`raw`) | `7zz-fb273` (`ms`) | `ZPAQ -m5` (`ms`) | `PAQ8PX -8` (`ms`) | `cmix -c` (`ms`) | `prism:max` (`ms`) | Cycle 3 Best Prototype (`ms` in-proc) | vs `7zz` | vs `PAQ8PX` |
|---|---|---|---|---|---|---|---|---|
| `01_masked_binary.bin` (`16,384 B`) | `14,861` (`17.8`) | `14,987` (`67.1`) | **`13,682`** (`4,496.8`) | `13,811` (`169,530.6`) | `14,810` (`15.5`) | **`13,900`** (`A06+A12v4`, **`0.184 ms`**) | **`-6.47%`** | `+1.59%` (`24,439×` faster) |
| `02_code_file.js` (`16,384 B`) | `5,933` (`13.2`) | `6,017` (`47.6`) | **`4,165`** (`1,278.4`) | `4,243` (`134,690.1`) | `5,908` (`14.4`) | **`5,248`** (`ParamSplit+A20`, `16.893 ms`) | **`-11.55%`** | `+26.00%` (`75.7×` faster) |
| `03_mixed_folder/` (`23,984 B`, 4 files) | `6,010` (`18.5`) | `6,137` (`59.8`) | **`3,744`** (`2,568.7`) | `3,999` (`283,829.6`) | `6,338` (`16.0`) | **`5,253` est.** (`5,093 + ~160 manifest`, `6.787 ms` par.) | **`-12.60%`** | `+40.30%` (`378×` faster) |
| **TOTAL (`56,752 B`)** | `26,804` (`49.5`) | `27,141` (`174.5`) | **`21,591`** (`8,343.9`) | `22,053` (`588,050.3`) | `27,056` (`45.8`) | **`24,401` est.** (`~23.9 ms` in-proc sum) | **`-8.97%`** | `+13.01%` (`~349×` faster) |

> **Timing honesty note:** Prototype `dec_ms` values are in-process wall time (excluding process spawn overhead), whereas rival timings are end-to-end fresh-process wall times. On `02_code_file.js` alone, `16.89 ms` in-process does NOT yet beat `7zz`'s `13.2 ms` fresh-process; `A20` is currently a `max`/`overnight` small-file tier, not the `>= 250 MB/s` large-file tier.

`03_mixed_folder/` per-file `A20` (`results_cycle3_dev10_and_all4.json`): `app.py 2,043 B (4.96 ms)` | `demo.ttf 1,274 B (5.51 ms)` | `diagram.svg 722 B (6.79 ms)` | `table.csv 1,054 B (6.45 ms)` (`sum = 5,093 B`).  
`01_masked_binary.bin` `A20 raw`: `14,366 B (12.49 ms)`. `02_code_file.js` `A20 raw`: `5,326 B (15.78 ms)`.

---

## 3. Exact Results on `dev_all4_10fam/` (`173,488 B`, 10 Families, `#282`/`#283`)

Baselines from `lab/archive/rivals/dev_all4_10fam_probe.json` (`cmix` pending verifier lock). All prototypes `cmp` `EXACT=PASS` (`results_cycle3_dev10_and_all4.json`).

| Workload (`raw`) | `7zz-fb273` | `ZPAQ -m5` | `PAQ8PX -8` | `prism:max` | `A20 raw` (`ms`) | Best Cycle 3 (`algo`, `ms`) | vs `7zz` | vs `PAQ8PX` |
|---|---|---|---|---|---|---|---|---|
| `01_code_js.js` (`16,384`) | `5,925` | `6,015` | `4,165` | `5,906` | `5,326` (`16.96`) | **`5,248`** (`ParamSplit+A20`, `17.27`) | **`-11.43%`** | `+26.00%` |
| `02_json_api.json` (`16,384`) | `3,967` | `4,304` | `2,798` | `3,972` | **`3,577`** (`15.81`) | **`3,577`** (`A20`, `15.81`) | **`-9.83%`** | `+27.84%` |
| `03_csv_table.csv` (`16,384`) | `3,616` | `3,347` | `1,733` | `3,099` | **`2,420`** (`15.59`) | **`2,420`** (`A20`, `15.59`; `CVNA v3=3,214`) | **`-33.08%`** | `+39.64%` |
| `04_html_doc.html` (`16,384`) | `4,065` | `4,372` | `2,555` | `4,027` | **`3,605`** (`19.69`) | **`3,605`** (`A20`, `19.69`) | **`-11.32%`** | `+41.09%` |
| `05_prose_fr.txt` (`16,384`) | `6,922` | `6,574` | `5,053` | `6,347` | **`6,180`** (`17.21`) | **`6,180`** (`A20`, `17.21`) | **`-10.72%`** | `+22.30%` |
| `06_binary_elf.bin` (`16,384`) | `7,700` | `7,598` | `4,276` | `7,695` | `6,926` (`21.96`) | **`5,785`** (`BCJ+RIP+A20`, `18.57`) | **`-24.87%`** | `+35.29%` |
| `07_sci_f64.bin` (`16,384`) | `14,853` | `14,981` | `13,682` | `14,804` | `14,366` (`13.62`) | **`13,900`** (`A06+A12v4`, **`0.315`**) | **`-6.42%`** | `+1.59%` |
| `08_sqlite_pages.db` (`20,480`) | `960` | `1,726` | `580` | `937` | **`744`** (`10.71`) | **`744`** (`A20`, `10.71`) | **`-22.50%`** | `+28.28%` |
| `09_audio_pcm.wav` (`16,384`) | `10,453` | `10,543` | `8,726` | `11,043` | `9,660` (`15.73`) | **`8,516`** (`FLAC+LPC6 bs=512`, **`0.096`**) | **`-18.53%`** | **`-2.41%` WIN!** |
| `10_mixed_folder/` (`21,936`) | `4,817` | `5,338` | `3,127` | `5,335` | **`4,479` est.** (`4,359+120`, `6.92`) | **`4,479` est.** (`A20`, `6.92`) | **`-7.02%`** | `+43.24%` |
| **TOTAL (`173,488 B`)** | **`63,278`** | **`64,798`** | **`46,695`** | **`63,165`** | **`57,283`** (**10/10 wins**) | **`54,454`** (**10/10 wins vs 3, 1/10 vs PAQ8PX!**) | **`-13.94%`** | **`+16.62%`** |

*(Note: `10_mixed_folder/` per-file `A20`: `parser.rs 1,585`, `sshd.log 778`, `diagram.svg 722`, `font.ttf 1,274`; `sum=4,359 B`. On `09_audio_pcm.wav`, compiled safe-Rust `proto_wav_flac_lpc4` `bs=512` hit `8,516 B @ 0.067 ms (244.1 MB/s)` in isolated run — **beats `PAQ8PX -8` (`8,726 B`) by `-210 B` (`-2.41%`)**!)*

---

## 4. `echarts.min.js` (`1,030,855 B`) & `A17-Striped` Warm-Start Seed Ablation

*(All `EXACT=PASS`, post-`u8>>8` fix; `7zz-fb273 = 273,136 B`, `ZPAQ -m5 ≈ 218,847 B`, `PAQ8PX -8` on `1 MiB` = `162,297 B @ 84.40 s, 1,987 MiB RSS`.)*

| Configuration | Bytes | vs `7zz` (`273,136`) | Decode `ms` | Speed |
|---|---|---|---|---|
| `A20 raw`, `ckb=0` (single-stream) | `257,606` | `-5.69%` | `892 ms` | `1.16 MB/s` |
| **`ParamSplit + A20`, `ckb=0`** | **`247,312`** (`sk=208,348 + vb=38,964`) | **`-9.45%`** | — | `~1 MB/s` |
| **`ParamSplit + A20`, `ckb=64, sd=2048`** | **`279,729`** (`sk=240,597 + vb=39,132`) | `+2.41%` | — | `~13 MB/s` |
| `A20 raw`, `ckb=128, sd=0` | `280,578` | `+2.72%` | `129.93 ms` | `7.9 MB/s` |
| `A20 raw`, `ckb=128, sd=2048` | `280,417` (`-161 B`) | `+2.67%` | `134.78 ms` | `7.6 MB/s` |
| `A20 raw`, `ckb=64, sd=0` | `292,200` | `+6.98%` | `75.90 ms` | `13.6 MB/s` |
| `A20 raw`, `ckb=64, sd=2048` | `291,492` (`-708 B`) | `+6.72%` | `76.56 ms` | `13.5 MB/s` |
| `A20 raw`, `ckb=64, sd=4096` | `290,078` (`-2,122 B`) | `+6.20%` | `77.61 ms` | `13.3 MB/s` |

**Honest `A17-Striped` verdict:** Warm-start seed (`<= 4 KiB`) saves only `0.06%` at `128 KiB` chunks and `0.24%–0.73%` at `64 KiB` chunks — useful only mildly, and `ckb=64` stays at **`13.6 MB/s`** (far below `>= 250 MB/s`, so `A20` does NOT clear the desktop large-file speed bar!).

---

## 5. Honest Falsifications & Retirements (Cycle 3)

| Contender | Status | Exact Evidence |
|---|---|---|
| **`A15` (`C03-LUT`)** | **RETIRED / FALSIFIED** on diverse `real_1661` | Earlier buggy script (`exp_a15_c03_lut.py`) checked `s_ctx_base` bit 7 (`lazy_better`) instead of bit 8 (`p_is_m`) and used weaker `C03 v1` `thetas`. Fixed **`exp_a15_c03v2_lut.py`** (`results_a15_c03v2_lut.json`) reproduces `results_c03_v2.json` **to the single byte**: on homogeneous `real_100_zip_ooxml` (`9,006 B` base), LUT saves `-683 B` in-sample (`8,323 B`) / **`-339 B` 2-fold CV (`8,667 B`, `-0.66%` of `51,753 B`)**; on diverse **`real_1661`** (`353,200 B` base), even though misses dropped `-34,003` (`461,210 -> 427,207`), **range-coded trace got WORSE** (`rc +952 B` in-sample -> **`354,416 B`, `+1,216 B` / `+0.34%`**; **2-fold OOS CV -> `358,825 B`, `+5,625 B` / `+1.59%`!**). Overriding `pred` with a cluster-shared LUT mixes heterogeneous encoder distributions and degrades `s_ctx` precision! |
| **`A19`** (generic multi-edit copy LZ, `max_edits=3`) | **RETIRED** (tiny) | `02_code_file.js`: `13` near-hits, est. `45.3 B` (`0.28%`); `echarts_64K`: `78` hits, est. `141.9 B` (`0.22%`). |
| **`A19-P Part 2` (`ParamLZ` match-local bijection)** | **RETIRED / FALSIFIED** | Worse than plain `ParamSplit` on 4/4 JS files: `02_code_file.js +24 B (+0.41%)`, `chart.umd.js +261 B (+0.43%)`, `d3.min.js +386 B (+0.50%)`, `echarts.min.js +1,254 B (+0.46%)` — only `5%–11%` bijection reuse cannot pay the 1-bit flag. |
| **`scoped de Bruijn` JS & `2-char ParamSplit`** | **RETIRED** | Worse than plain `1-char ParamSplit` (`+1.2%` to `+3.3%` on `xz`). |
| **`ParamSplit` on non-JS controls** | **Auto-bypassed** | `02_code_file.js` w/ `xz` `+2.73%`, `app.py +4.01%`, `k8s +1.08%`, `sqlite +1.17%` — always gate by byte trial! |

---

## 6. Side Discovery: `C03 v3b` (`TOO_FAR` Candidate Filter) — VERIFIED WIN!

Diagnosing `results_a15_c03v2_lut.json` revealed `fb_no_cands = 15,825` on `real_1661` because `V2_THETAS[0,1,3,2]` all set `too_far = 4096` **inside the candidate collector**, discarding valid `ml == 3, dist > 4096` matches from `.NET`/SharpZipLib streams into `tag == 3` (`fb_xz`). Keeping `TOO_FAR` only in `pred_base` (NOT in `find()`) was verified in `exp_c03_v3b_cand_toofar.py` (`results_c03_v3b_toofar.json`):
- `drop_toofar_in_cands=False` (exact `C03 v2`): `miss=461,210`, `tag1=278,475`, `tag3=68,837`, `rc=212,756`, `fb_xz=140,444`, **`TOTAL=353,200 B`** (`104.7s`).
- `drop_toofar_in_cands=True` (`C03 v3b`): `miss=461,210` (unchanged), `tag1=296,883` (`+18,408`), **`tag3=50,429` (`-18,408` / `-26.74%`)**, `rc=214,685` (`+1,929`), **`fb_xz=101,864` (`-38,580 B` / `-27.47%`)**, **`TOTAL=316,549 B` (`-36,651 B` / `-10.38%` of trace; `-0.93%` of `3,929,282 B` `c03_v3`; `-0.188%` of `19,450,174 B` full `already_compressed`!)** (`91.5s`, `0` extra header bytes, `0` extra hash-chain steps). Requires a version flag in Rust to preserve `C03 v2`/`v3` backwards compatibility.

---

## 7. Cycle 4 Open Frontier (Gap to `PAQ8PX -8` / `cmix -c`)

- **`02_code_file.js` (`16 KiB`):** **`5,248 B`** (`ParamSplit+A20`) vs **`4,165 B`** (`PAQ8PX -8`) / **`4,243 B`** (`cmix -c`) — still **`+1,083 B` (`+26.0%`)** behind! Closing that gap requires stronger *token/word/AST-boundary + indirect/sparse + larger-order bit-history* context mixing (or a learned-on-the-fly **per-file BWT/LZP/DM/PPM** blend — note `PAQ8PX -8` uses `1.79 GiB` RSS and `1.28 s` on `16 KiB` while `A20` uses `< 20 MiB` and `16.9 ms`!).
- **`dev_all4_10fam` (`173 KiB`):** **`54,454 B`** vs **`46,695 B`** (`PAQ8PX -8`) — gap narrowed to **`+7,759 B` (`+16.6%`)**, with **10/10 wins vs `7zz`, `ZPAQ -m5`, and `prism:max`**, plus **`1/10` outright win vs `PAQ8PX -8` (`09_audio_pcm.wav`)** and **`07_sci_f64.bin` within `+1.59%` @ `0.315 ms`!**
- **Integration handoff:** See [`phase3c2_integration_specs.md`](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/phase3c2_integration_specs.md).
