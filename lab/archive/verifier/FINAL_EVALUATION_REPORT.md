# Prism Archive `RC2` (`b338510`) — Final Independent Release-Gate Evaluation

- **Verifier:** `arch-verifier` (sole `BENCHMARK LOCK`, seal holder, veto authority)
- **Frozen Candidate:** **`RC2 b338510`** (`archive/research`, unpushed; `target/release/prism` SHA-256 `3954400aac089a07133af94364b38fb65d776e930f5a173dae1a3b53f4a32c67`)
- **Superseded Candidate:** `RC1 c9c67f7` — **VETOED** by `arch-verifier` on `G1` (`dev_desktop_perf/large_single_file.bin` `duckdb_arm64` `69,886,944 B`: `prism pack rc=0`, `prism unpack rc=1` `DAG working set 146836173 bytes exceeds cap 134217728 bytes`). Row preserved transparently in `rc1_audit.json`.
- **Host:** Apple M5 Max (`18` cores, `128 GiB` RAM, macOS arm64 APFS, `>= 1.2 TiB` free disk), `HF_HUB_OFFLINE=1`, **zero AI model weights**.
- **Contention Honesty Note:** Background macOS system and managed endpoint daemons (`spotlightknowledged` ~`73%`, `WindowServer` ~`34%`, `duetexpertd` ~`24%`, `MenuBarAgent` ~`16%`, `opendirectoryd` ~`11%`, plus managed endpoint-security/MDM daemons) held host `loadavg1` above `4.0` during `RC2` timed suites (`4.9–46.5`). Every run is strictly flagged `CONTENDED` per protocol: **byte counts and SHA-256 exactness are 100% deterministic and authoritative; timings are provisional** (paired `AB`/`BA` randomized fresh-process comparisons share the same loaded host).

---

## 1. Pre-Registered Victory Gate Verdict Table (`prism-all4-victory-protocol-v1`)

| Gate | Requirement | Measured Result (`RC2 b338510`) | Verdict |
|:---|:---|:---|:---:|
| **G1 Exactness & Safety (VETO)** | `100%` full-manifest SHA-256 exact restore; `0` silent corruption; `0` CRITICAL | `RC2`: `55/55` adversarial PASS, `12/15` Mac fidelity `SUPPORTED_EXACT` (`08_acls` honest drop + `--strict-mac-meta` `rc=1`; `14` rejected; `15` pack failed), `5/5` backward compat, `4/4` `ref_decode_pzx1`, **`11/11` full-manifest eval + `60/60` sealed + `30/30` random-member `exact=True`**. *(RC1 `c9c67f7` vetoed on `duckdb_arm64`!)* | **PASS** *(RC2 only)* |
| **G2 Consistently Smaller (All-Four)** | `P < B` (no ties) `>= 70%` on **each** of `panel_a` & `panel_b`; beat every rival on total, median, cat-mean; `L1SO > 0`, `L1CO > 0` | `panel_a`: **`0/30` (`0.0%`)** vs `B=min(all4)` (`PAQ8PX -8`); `panel_b`: **`0/30` (`0.0%`)** vs `B`. *(vs `7zz_tuned` alone: `25/30` = `83.3%` on `panel_a`, `24/30` = `80.0%` on `panel_b`; vs `ZPAQ -m5`: `20/30` / `18/30`.)* | **FAIL** |
| **G3 Material Size Gain (All-Four)** | `>= 20%` vs `7zz`, `>= 10%` vs `ZPAQ`, `>= 5%` vs `B`, `> 0%` vs `PAQ8PX -8` & `cmix` (CI low `> 0%`) | `panel_a`: `+4.79%` vs `7zz`, `+4.31%` vs `ZPAQ`, **`-49.47%` vs `PAQ8PX -8`** (`CI95=[-60.34, -39.34]`). `panel_b`: `+5.85%` vs `7zz`, `+3.88%` vs `ZPAQ`, **`-48.18%` vs `PAQ8PX -8`** (`CI95=[-54.50, -43.14]`). `panel_a` 3-unit `cmix` spot-check: **`-43.62%` vs `cmix -c`**, `-47.26%` vs `PAQ8PX -8`. | **FAIL** |
| **G4 Faster Extraction** | `sum(T)/sum(T7) <= 0.80`, `med(T7/T) >= 1.25×`, `p95(T/T7) <= 1.10`, quiet host (`loadavg1 <= 4.0`) | `panel_b`: `0.7438`, `1.3504×`, `0.8252` (raw pass, `CONTENDED`). `panel_a`: `0.8219`, `1.2912×`, `0.9221`. `starter_ordinary`: `0.7195×`. `starter_blob`: `0.5360×`. `desk_large_file`: `0.6666×`. `desk_large_folder`: `0.9118×` (`0.4021×` in lower-load RC1 run). **`starter_ac_v3_8m`: `3.508×` slower.** **6 unseen everyday repos (`1,958` files): `10.341×` slower (`7.42s` vs `0.72s`).** | **FAIL / CONTENDED** |
| **G5 Simultaneous Win (All-Four)** | `>= 60%` `P < B AND T < T7` on exact same `artifact_sha256` | `panel_a`: **`0/30` (`0.0%`)** · `panel_b`: **`0/30` (`0.0%`)** · `panel_a_cmix3`: **`0/3` (`0.0%`)**. *(vs `7zz` alone on `panel_a`/`panel_b`: fast AND smaller on majority of tiny 8–24 KiB files.)* | **FAIL** |
| **G6 Desktop Use** | `>= 250 MB/s` large-file, `p95 < 250 ms` random member, `<= 1 GiB` peak dec RSS | Peak dec RSS: max **`469.34 MiB`** (`<= 1 GiB`, **PASS**). Random member (`30/30` SHA-256 exact on `75.5 MB` folder): **`p50 = 21.63 ms`, `p95 = 50.16 ms`, `max = 69.21 ms`** (`< 250 ms`, **PASS**). Large-file throughput (contended): `desk_large_file` **`246.59 MB/s`** (`255.4 MB/s` in `#320`), `desk_large_folder` **`242.86 MB/s`** (`566.69 MB/s` in lower-load RC1 run). | **PARTIAL** *(contended)* |
| **G7 Original Contribution** | `>= 5.0%` retuned ablation on unseen target class at full-archive denominator; not `KILLED_BY_PRIOR_ART` | Sole `SURVIVES_PRELIMINARY_REVIEW` narrow delta: **`A14` / `C03 v3`**. Pinned `RC2` `already_compressed` (`--max-ram 8`): `full=19,450,174 B` vs `no-c03=19,557,077 B` (**`+106,903 B` / `-0.55%`**) and `no-c03-tree=19,643,317 B` (**`+193,143 B` / `-0.98%`**). Pure-doc `>= 100 KB` (`#301`/`#302`): **`-0.56%` to `-1.06%`** full-file vs `indep_v3`. | **NOT MET AT SCALE** |
| **All-Four `cmix` `2×30` Coverage** | `100%` uncensored `60/60` `cmix -c` | Pre-registered `3/60` `panel_a` spot-check completed (`a01`, `a23`, `a26`; cross-checked `rc=0` `RECOMPUTED` by `independent_recompute.py`). Full `2×30` requires `~4–7h`. | **OPEN** (`3/60`) |

---

## 2. Full-Manifest Dev, Starter, Desktop & Unseen Repo Results (`RC2 b338510`)

Every single extraction in `rc2_full_manifest_eval.json` passed **100% independent path/type/size/SHA-256 manifest verification** (`verify_wall_s` timed separately).

| Dataset (`files`, `raw`) | `Prism RC2` | `7zz-fb273` | `vs 7zz` | `ZPAQ -m5` | `Prism med` | `7zz med` | `T/T7` | `MB/s` | `RSS MiB` | `load` |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `desk_large_folder` (`103`, `75.53 MB`) | **`9,059,840`** | `10,341,948` | **`+12.40%`** | `8,413,997` | `311.0 ms` | `341.1 ms` | `0.912×` | `242.9` | `255.2` | `11.5–12.7` |
| `desk_large_single_file` (`1`, `69.89 MB`) | `13,808,032` | `12,937,574` | `-6.73%` | `11,893,892`¹ | **`283.4 ms`** | `425.1 ms` | **`0.667×`** | `246.6` | `232.4` | `12.5–20.1` |
| `starter_ordinary_folder` (`59`, `25.03 MB`) | **`4,311,223`** | `4,871,435` | **`+11.50%`** | `4,074,816` | **`115.0 ms`** | `159.8 ms` | **`0.720×`** | `217.7` | `108.5` | `14.5–16.5` |
| `starter_hard_single_file` (`1`, `2.49 MB`) | **`1,803,736`**² | `2,003,309` | **`+9.96%`** | `1,881,289` | **`28.2 ms`** | `52.7 ms` | **`0.536×`** | `88.2` | `20.6` | `10.5` |
| `starter_already_compressed` (`30`, `26.79 MB`) | **`19,450,174`**³ | `25,023,207` | **`+22.27%`** | `24,928,620` | `972.3 ms` | `277.2 ms` | `3.508×` | `27.6` | `469.3` | `29.2–32.5` |
| *`unseen_01_rust_bstr`* (`88`, `4.84 MB`) | `793,050` | `832,238` | `+4.71%` | `664,108` | `741.2 ms` | `61.3 ms` | `12.097×` | `6.5` | `42.4` | `28.6–31.7` |
| *`unseen_02_js_preact`* (`308`, `1.82 MB`) | `300,339` | `293,247` | `-2.42%` | `234,246` | `2,159.1 ms` | `76.0 ms` | `28.405×` | `0.8` | `29.9` | `39.3–46.3` |
| *`unseen_03_py_rich`* (`550`, `19.95 MB`) | `13,948,144` | `14,476,178` | `+3.65%` | `14,289,747` | `3,077.3 ms` | `332.3 ms` | `9.259×` | `6.5` | `355.8` | `38.9–46.5` |
| *`unseen_04_cpp_re2`* (`138`, `1.67 MB`) | `300,953` | `282,111` | `-6.68%` | `225,374` | `143.0 ms` | `45.1 ms` | `3.170×` | `11.7` | `27.5` | `34.0–34.8` |
| *`unseen_05_java_commons_lang`* (`756`, `11.37 MB`) | `1,118,968` | `1,038,594` | `-7.74%` | `783,323` | `897.7 ms` | `163.1 ms` | `5.503×` | `12.7` | `61.2` | `20.6–26.1` |
| *`unseen_05_spec_openapi`* (`118`, `2.43 MB`) | `211,997` | `208,159` | `-1.84%` | `171,340` | `404.1 ms` | `39.8 ms` | `10.141×` | `6.0` | `23.2` | `35.3–37.5` |
| **6 Unseen Repos Total** (`1,958`, `42.09 MB`) | **`16,673,451`** | **`17,130,527`** | **`+2.67%`** | **`16,368,138`** | **`7,422.2 ms`** | **`717.7 ms`** | **`10.341×`** | **`5.7`** | `<=355.8` | `20.6–46.5` |

*Notes:* ¹`zpaq-m5` on `duckdb_arm64` verified separately in `rc2_verification.json` (`11,893,892 B`, `127.89s` dec, `exact=True`). ²`starter_hard_single_file` beats `PAQ8PX -8` (`1,843,343 B`, **`-2.15%`**) and `ZPAQ -m5` (`-4.12%`). ³`starter_already_compressed` beats `precomp+cjxl+7zz-fb273` (`19,739,064 B`, **`-288,890 B`**); represents **`87%+`** of Starter Trio aggregate win over `7zz-fb273`.

- **Starter Trio EXCLUDING `already_compressed` (`ordinary_folder` + `hard_single_file` = `6,114,959 B`):** `+11.05%` vs `7zz-fb273` (`6,874,744 B`), **`-2.67%` behind `ZPAQ -m5` (`5,956,105 B`)**.
- **Companion `dev_medium_3rival` (`10` intact files, `6.41 MB`, `rc1_audit.json`, `< 32 MiB` identical on `RC2`):** `793,303 B` vs `7zz-fb273` `854,636 B` (`+7.18%`), vs `ZPAQ -m5` `704,098 B` (`-12.67%`); `sum(T)=0.1591s` vs `sum(T7)=0.1652s` (`0.963×`).
- **Companion `all4_calib_v1` (`3` cases, `rc1_audit.json`, `< 32 MiB` identical on `RC2`):** `25,700 B` vs `7zz` `26,804 B` (`+4.12%`), `ZPAQ` `27,141 B` (`+5.31%`), `PAQ8PX -8` `21,591 B` (`-19.03%`), `cmix -c` `22,053 B` (`-16.54%`); `T/T7 = [0.649, 0.749, 0.765]`.

---

## 3. Single-Shot Sealed Unseen Panels (`panel_a` & `panel_b`, `60/60` `exact=True`)

- **Provenance & Leakage:** `60` fresh public-licensed files (`8–24 KiB`/unit, `30` unique `source_id`s × `10` families per panel, `0` AI model weights, 6-gate check against all starter/dev/holdout-v1..v7/pzm-archive sets and cross-panel mutual exclusion; manifest SHA-256 `33360d5566be24e0`, prereg SHA-256 `9b99901d34327d93`).
- **Honest format-composition disclosure:** `panel_a` (`559,053 B`) extensions: `.csv:7, .c:6, .txt:6, .json:4, .h:1, .png:1, .ttf:1, .tz:1, .xml:1, .yml:1, .zig:1`; `panel_b` (`601,425 B`) extensions: `.csv:8, .c:7, .txt:4, .h:2, .md:2, .json:2, .cpp:1, .html:1, .rs:1, .tz:1, .xml:1` (public raw small ELF/WASM URLs 404'd, so `binary_exec`/`binary_misc` skew toward source code + `.png`/`.ttf`).

| Panel | vs Rival | `Prism` | `Rival` | `S_total` | `S_med` | `S_cat` | Wins | `CI95` (cluster boot `B=10k`) | `L1SO` | `L1CO` |
|:---|:---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| **`panel_a`** (`30`) | `7zz_tuned` | `145,041` | `152,337` | `+4.79%` | `+2.42%` | `+5.01%` | `25/30` (`83.3%`) | `[+1.21, +9.11]` | `+5.08%` | `+2.36%` |
| **`panel_a`** (`30`) | `zpaq_m5` | `145,041` | `151,575` | `+4.31%` | `+3.70%` | `+5.54%` | `20/30` (`66.7%`) | `[+0.57, +8.78]` | `+4.07%` | `+2.14%` |
| **`panel_a`** (`30`) | `paq8px_8` (`=B`) | `145,041` | `97,035` | **`-49.47%`** | `-53.06%` | `-52.44%` | **`0/30` (`0.0%`)** | `[-60.34, -39.34]` | `-54.01%` | `-50.91%` |
| **`panel_a`** (`30`) | `7zz_fast` | `145,041` | `164,240` | `+11.69%` | — | — | — | — | — | — |
| **`panel_b`** (`30`) | `7zz_tuned` | `151,765` | `161,203` | `+5.85%` | `+1.56%` | `+5.50%` | `24/30` (`80.0%`) | `[+2.59, +10.07]` | `+6.09%` | `+3.34%` |
| **`panel_b`** (`30`) | `zpaq_m5` | `151,765` | `157,883` | `+3.88%` | `+1.61%` | `+4.83%` | `18/30` (`60.0%`) | `[+0.68, +8.14]` | `+4.29%` | `+2.08%` |
| **`panel_b`** (`30`) | `paq8px_8` (`=B`) | `151,765` | `102,417` | **`-48.18%`** | `-47.41%` | `-52.05%` | **`0/30` (`0.0%`)** | `[-54.50, -43.14]` | `-49.05%` | `-50.20%` |
| **`panel_b`** (`30`) | `7zz_fast` | `151,765` | `172,779` | `+12.16%` | — | — | — | — | — | — |
| **`panel_a` `cmix` (`3`)** | `cmix_v21` | `13,586` | `9,460` | **`-43.62%`** | `-42.88%` | `-43.26%` | **`0/3` (`0.0%`)** | `[-50.99, -35.93]` | `-44.29%` | `-45.93%` |

- **Independent Recomputation Cross-Check:** `independent_recompute.py recompute --compare-scorer` on `panel_a_cmix_spot_check_3`: **`rc=0`, `RECOMPUTED` (zero discrepancy)**, all 5 gates `False`.
- **Worst Sealed Losses:**
  - vs `PAQ8PX -8`: `panel_a/a30_binary_misc_vorbis_comment_c.c` (`4,499` vs `1,491 B`, **`+201.7%`**), `panel_b/b03_json_emoji_data_iamcal.json` (`1,523` vs `710 B`, **`+114.5%`**), `panel_b/b13_sci_numeric_noaa_ch4_monthly.csv` (`5,113` vs `2,658 B`, **`+92.4%`**).
  - vs `7zz_tuned`: `panel_a/a29_binary_misc_fonttools_ttf.ttf` (`8,270` vs `7,072 B`, **`+16.9%`**).

---

## 4. Safety, License, Patent & `unsafe` Caveats

- **Patent awareness (NOT legal FTO):** `US 8,010,510 B1` (`RadixZip`, Google Inc., nominal ~`2028`) covers progressive zero-permutation column sorting (`a06_a12.rs`, `ccst.rs`, `ccst_vl.rs`, `page_ccst.rs`, `cvna_v3.rs`). Mandatory patent counsel review before commercial shipping. Zero-sort `CVN3`, `C03 v3`, `FLC4`, `PzsV7`, `pdf_peel.rs`, and `mac_meta.rs` do NOT use progressive column sorting.
- **Rust `unsafe` accuracy (`#306`):** `8` workspace crates enforce `#![forbid(unsafe_code)]`; pre-existing `unsafe` syntax lives in `prism-lzx` legacy/v7 core, thin `extern "C"` in `prism-ffi`, and no forbid attribute in `prism-wasm`. Zero new external Cargo crates added.
