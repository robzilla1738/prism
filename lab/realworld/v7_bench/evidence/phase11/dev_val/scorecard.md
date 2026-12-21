# Phase 11B.1 Dev + Reclassified `holdout-v5` (`dev-retrospective`) Scorecard

> **Anti-leakage status:** `holdout-v5` (originally frozen & evaluated once at `phase10-checkpoint` `cf63f4a`) is **reclassified as `dev-retrospective`** in Phase 11. Nothing on `holdout-v5` below may be cited as "unseen". Sealed **`holdout-v6`** (`234` files, `5.251 GiB`, `50.1%` ML / `49.9%` ex-ML) was **NOT touched** during this run.

## Environment & Integrity
- **Binary:** `target/w-inmem/inmem_bench` built from `HEAD` `bd352e5f4a6fa9c317bf208b9433c7ae627e75c9` + uncommitted Phase 11A working tree (`v7=1 bwt=0 mt=1 opt=[-lz -lbz2 -lcompression]`, `rustc 1.100.0`).
- **Host:** Apple M5 Max (`18` cores, `128 GiB` RAM, macOS `27.2.1`).
- **Load & Contention:** `load_before={ 3.54 5.50 6.06 }` → `load_after={ 3.32 3.92 4.95 }`, `active_rustc_cargo=0` before & after.
- **BW Ceiling (`--bw-probe-mb 64`):** ST `memcpy` `65.2–70.8 GB/s`, MT(8) `112.8 GB/s`, `rss_floor ≈ 136.8–137.2 MB`.
- **Competitors:** `libzstd 1.6.0` (MT), `libbrotli 1.2.1`, `liblz4 1.11.1`, `liblzma 5.8.5`, `zlib 1.2.12`, `bzip2 1.0.8`, macOS `libcompression` (`LZFSE`).
- **Integrity:** **`0` failures** across all dev CSVs (`57` + Silesia MT), `h5_devretro_fast_all230.csv` (`920/920` `roundtrip_ok=true`), and `h5_devretro_ultra_le8m.csv` (`996/996` `roundtrip_ok=true`).

## 1. Dev 57 + Silesia (`v7:auto` vs `zstd:3`)

| Suite | n | P10 → P11A Size vs `zstd:3` | P10 → P11A Enc MB/s (vs `z3`) | P10 → P11A Dec MB/s (vs `z3`) | sm | j |
| :--- | ---: | :--- | :--- | :--- | ---: | ---: |
| `dev_all57` | 57 | `-13.56%` → `-13.56%` (`82,834,703` vs `95,830,631`, eq `-46.46%`) | `557.0` → `561.8` (`-13.5%` vs `649.3`) | `2,294.4` → `2,298.5` (`+2.4%` vs `2,244.8`) | 52 | `21 → 23` |
| `dev_rw47` | 47 | `-7.26%` → `-7.26%` (`70,378,095` vs `75,887,463`, eq `-47.34%`) | `545.7` → `547.7` (`-14.9%` vs `643.3`) | `2,303.7` → `2,289.6` (`+1.3%` vs `2,260.5`) | 43 | `17 → 18` |
| `dev_extra` | 10 | `-37.54%` → `-37.54%` | `668.1` → `708.2` (`+1.0%` vs `701.2`) | `2,222.8` → `2,372.4` (`+11.6%` vs `2,126.3`) | 9 | `4 → 5` |
| `nontable` | 8 | `-6.32%` → `-6.32%` | `521.1` → `520.3` (`-13.0%` vs `597.8`) | `1,884.4` → `1,989.0` (`+1.1%` vs `1,967.1`) | 8 | `1 → 2` |
| `tables_prod` | 18 | `-82.85%` → `-82.85%` | `697.3` → `695.1` (`-63.3%`) | `1,751.1` → `1,744.7` (`-63.3%`) | 18 | 10 |
| `tables_ctrl` | 6 | `-94.16%` → `-94.16%` | `1,319.3` → `1,304.0` (`+78.8%`) | `2,996.2` → `2,921.3` (`+60.2%`) | 6 | 6 |
| `web_dev` | 8 | `-2.24%` → `-2.24%` | `759.2` → `763.2` (`-6.0%`) | `3,518.1` → `3,356.0` (`+21.1%`) | 7 | 0 |
| `web_hold` | 6 | `-1.19%` → `-1.19%` | `742.7` → `752.7` (`-14.1%`) | `2,816.8` → `2,879.1` (`+8.0%`) | 3 | 0 |
| `silesia` ST | 1 | `-2.85%` → `-2.85%` (`64,237,301` vs `66,123,601`) | `499.6` → `502.1` (`-6.2%` vs `535.2`) | `2,466.9` → `2,447.9` (`+24.7%` vs `1,962.4`) | 1 | 0 |
| `silesia -T8 --mt-dec` | 1 | `-0.27%` → `-0.27%` (`66,032,534` vs `66,209,343`) | `2,741.1` → `2,587.3` (`-0.7%` vs `2,606.7`) | `6,320.4` → `6,201.1` (`+230.3%`, `3.30×`) | 1 | 0 |

## 2. Reclassified `holdout-v5` (`dev-retrospective`, `230` files, `5.363 GiB`) — FAST

### Aggregate Deltas: Phase 10 (`cf63f4a`) → Phase 11A

| Slice | n | Out Bytes P10 → P11A (vs `zstd:3`) | Eq-wt % | Enc MB/s (vs `z3`) | Dec MB/s (vs `z3`) | sm | j | p50 | Worst |
| :--- | ---: | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| **ALL 230** | 230 | `3,491,407,726` → **`3,480,080,355`** (`-9.22%` → **`-9.51%`**) | `+1.95%` → **`-4.73%`** | `893.79` → **`980.85`** (`+17.0%` vs `838.43`) | `1,872.75` → **`2,833.17`** (`+46.7%` vs `1,930.65`) | `105→116` | `14→18` | `+0.09%→-0.03%` | `+294.47%→+33.78%` |
| excl. largest (`hf_mxbai`) | 229 | `2,921,495,174` → **`2,910,167,803`** (`-9.55%` → **`-9.90%`**) | `+1.99%` → **`-4.71%`** | `875.44` → **`948.65`** (`+17.7%` vs `805.89`) | `1,999.50` → **`2,845.75`** (`+44.8%` vs `1,965.86`) | `104→115` | `14→17` | `+0.09%→-0.03%` | `+294.47%→+33.78%` |
| excl. `ml_tensors` (`2.197 GiB`) | 222 | `880,723,405` → **`869,396,034`** (`-3.36%` → **`-4.60%`**) | `+2.46%` → **`-4.46%`** | `619.77` → **`635.22`** (`-20.0%` vs `794.24`) | `2,175.78` → **`2,203.56`** (`-17.5%` vs `2,669.63`) | `97→108` | `8→11` | `+0.12%→+0.05%` | `+294.47%→+33.78%` |
| excl. `audio_pcm` | 218 | `3,484,296,032` → **`3,472,992,182`** (`-9.19%` → **`-9.49%`**) | `-0.06%` → **`-4.04%`** | `893.51` → **`980.55`** (`+16.9%` vs `839.09`) | `1,871.71` → **`2,832.58`** (`+46.6%` vs `1,932.36`) | `97→106` | `10→14` | `+0.09%→+0.05%` | `+225.44%→+33.78%` |
| `ml_tensors` | 8 | `2,610,684,321` → `2,610,684,321` (`-11.04%`) | `-12.26%` | `1,289.50` → **`1,576.00`** (`+80.7%` vs `872.11`) | `1,707.68` → **`3,533.98`** (`+118.2%` vs `1,619.51`) | `8→8` | **`6→7`** | `-10.16%` | `-7.43%` |
| `<= 4 MiB` | 144 | `28,063,605` → `27,918,436` (`-5.88%` → `-6.37%`) | `+4.31%` → **`-3.21%`** | `318.43` → `312.40` (`-49.4%` vs `616.95`) | `1,114.64` → `1,093.35` (`-42.0%` vs `1,885.31`) | `52→59` | `3→5` | `+0.58%→+0.36%` | `+294.47%→+33.78%` |
| `> 4 MiB` | 86 | `3,463,344,121` → `3,452,161,919` (`-9.24%` → `-9.54%`) | `-2.00%` → **`-7.27%`** | `912.86` → `1,005.72` (`+19.5%` vs `841.93`) | `1,887.59` → `2,886.26` (`+49.5%` vs `1,931.18`) | `53→57` | `11→13` | `-1.03%→-1.40%` | `+225.44%→+2.60%` |
| **vs `lzfse:1`** | 230 | `-10.33%` → **`-10.62%`** (`3,893,435,066`) | `-1.23%` → **`-6.80%`** | `980.85` vs `222.57` (**`+340.7%`**, `4.41×`) | `2,833.17` vs `1,487.31` (**`+90.5%`**, `1.90×`) | `135→146` | `50→50` | `-0.70%→-1.18%` | `+281.93%→+21.85%` |
| **vs `lz4:1`** | 230 | **`-22.72%`** (`4,503,327,400`) | `-31.53%` | `980.85` vs `2,481.45` (`-60.5%`) | `2,833.17` vs `15,000.05` (`-81.1%`) | 221 | 0 | `-32.51%` | `+2.70%` |

- **Leave-one-category-out:** Wins **ALL 3 aggregate axes** excluding ANY of `21/22` categories (every single category except `ml_tensors`, where ex-ML is `-4.60%` size / eq `-4.46%` / `-20.0%` enc / `-17.5%` dec vs `zstd:3`).
- **`ml_tensors` (`7/8` strict joint):** `hf_mxbai` flipped to **`j=yes`** (`d 1,264.4 → 2,741.2`, `e 1,063.0 → 1,321.2`). `hf_gpt2` `d 2,107.8 → 5,117.4` (`2.43×`), `hf_msmarco_minilm_l12` `d 1,979.3 → 4,995.9` (`2.52×`), `hf_nomic_embed_v15` `d 1,897.4 → 5,083.5` (`2.68×`), `hf_jina_embed_v2_base` `d 1,313.4 → 2,243.2` (`+71%`, past `z3 1,786.4`; only `e 1,165.8 vs z3 1,290.1` keeps `j=no`).
- **Peak RSS:**
  - **Standalone single-file (`/usr/bin/time -l`, `--bw-probe-mb 0`):** `hf_mxbai_embed_large.safetensors` (`670.3 MB`) `v7:auto` **`2.586 GB`** (`2,586,492,928 B`, `3.86×` raw, down from Phase 10's `6.02 GB`; vs `z3 1.961 GB`); `hf_modernbert_base.safetensors` (`598.6 MB`) `v7:auto` **`2.298 GB`** (`3.84×`; vs `z3 1.756 GB`).
  - **Multi-file sequential `h5_devretro_fast_gt4m` `ru_maxrss`:** **`6.624 GB`** (vs P10 `6.016 GB`, `+608 MB`). Ramp trace shows `hf_wav2vec2` → `3.29 GB`, `hf_modernbert` → `5.81 GB`, `hf_mxbai` `v7:auto` → `6.00 GB`, `hf_mxbai` `lzfse:1` → `6.62 GB` (macOS `libmalloc` `MADV_FREE` page retention across sequential shuffled files). `h5_le4m` = `222.1 MB`, `h5_ultra` = `665.6 MB`.

### Spotlight Files (FAST `v7:auto` P10 → P11A vs `zstd:3`)

| File | P10 → P11A Out B | vs `zstd:3` | P10 → P11A Enc MB/s (`z3`) | P10 → P11A Dec MB/s (`z3`) | j |
| :--- | :--- | ---: | :--- | :--- | :-: |
| `foundry_v111_linux_amd64.tar.gz` | `134,311,703` → `126,521,886` | **`-1.64%`** | `3,053.7 → 2,776.8` (`1,640.1`) | `12,121.3 → 12,607.0` (`30,022.0`) | no |
| `foundry_forge_x86_64` | `42,485,716` → `40,307,203` | **`-3.84%`** | `475.9 → 481.3` (`575.1`) | `1,746.2 → 1,737.0` (`1,804.0`) | no |
| `orc_demo12_zlib.jsn` | `111,426` → `111,426` | **`-98.60%`** | `817.5 → 1,081.9` (`3,274.0`) | `1,972.5 → 2,129.1` (`6,962.3`) | no |
| `orc_date2038.jsonl` | `605,262` → **`1,942`** | **`-98.96%`** | `516.0 → 449.1` (`2,722.4`) | `1,429.9 → 825.4` (`5,590.1`) | no |
| `orc_nulls_snappy.jsonl` | `449,721` → **`876`** | **`-99.77%`** | `384.0 → 913.6` (`2,358.1`) | `939.3 → 1,584.6` (`5,827.4`) | no |
| `orc_test_seek.orc` | `1,898,112` → `1,876,091` | `+2.31%` | `12,629.4 → 1,939.3` (`2,340.6`) | `38,835.7 → 20,050.2` (`49,677.9`) | no |
| `raylib_coin.wav` | `11,057` → **`2,055`** | **`-26.69%`** | — | — | — |
| `raylib_boom.wav` | `5,529` → **`2,055`** | `+2.60%` | — | — | — |
| `raylib_weird.wav` | `15,142` → **`5,221`** | **`-4.59%`** | `179.3 → 439.1` (`763.1`) | `203.7 → 1,098.1` (`1,757.7`) | no |
| `sfml_sidebar.bmp` | `34,762` → **`16,395`** | **`-3.90%`** | `161.5 → 104.4` (`498.5`) | `464.4 → 785.2` (`1,325.4`) | no |
| `sfml_logo_big.bmp` | `105,912` → `100,171` | **`-6.36%`** | `774.4 → 466.1` (`1,312.2`) | `2,728.8 → 993.4` (`3,407.5`) | no |
| `assimp_duckCM.tga` | `56,970` → **`29,297`** | **`-25.83%`** | `671.2 → 443.3` (`2,058.8`) | `2,574.0 → 1,175.8` (`4,027.2`) | no |
| `pb_auxiliary.db` | `3,592` → **`1,316`** | `+2.41%` | `1,624.9 → 2,019.9` (`4,485.5`) | `2,575.7 → 3,040.5` (`12,415.3`) | no |

- **Worst-5 FAST % vs `zstd:3`:** `sqlpage.db` `+33.78%` (`99` vs `74`), `hive_apache_access_2.log` `+18.88%` (`233` vs `196`), `oa_regions.csv` `+15.82%` (`114,650` vs `98,989`), `hive_apache_access.log` `+10.00%` (`99` vs `90`), `pd_drxfcd_g.csv` `+9.03%` (`163,204` vs `149,692`).
- **FAST size regressions P10 → P11A (`7` worse / `22` better):** max `+367 B` (`atuin_arm64`), `+156 B` (`sfml_ball.wav`), `+47 B` (`elixir_src.tar`), rest `<= +2 B`. All negligible.

## 3. Reclassified `holdout-v5` (`dev-retrospective`, `166` files `<= 8 MiB`) — DENSE

> **Measurement caveat (`br:11` decode anomaly):** Inside the single `--rounds 1 --warmup 0` `h5_devretro_ultra_le8m` run, `br:11` decode CPU & wall time slowed **`2.03×`** (`397.76 → 807.13 ms`, `509.53 → 251.10 MB/s`) uniformly across rows `0..960`, while `v7:l8` (`1.00×`), `zstd:19` (`1.01×`), `zstd:22` (`1.00×`), and `br:11` encode (`1.03×`) were unchanged. Side-by-side A/B (`--rounds 3 --warmup 1`) of both `inmem_bench_p10` and `target/w-inmem/inmem_bench` reproduced normal `br:11` decode (`silero_aepyx.wav` `192.9 / 197.3 MB/s`, `age_x86_64` `319.2 / 317.5 MB/s`), proving zero binary/dylib regression. Accordingly, the table below compares `v7` decode against **Phase 10's normal `br:11` (`509.53 MB/s` all, `558.85 MB/s` ex-audio)** alongside raw P11 `br:11` in parentheses.

| Pair & Slice | n | P10 → P11A Size % (Eq-wt %) | P11A Out B vs Base | Enc MB/s | Dec MB/s (vs P10 `br:11` norm; raw P11) | sm | j | Worst % |
| :--- | ---: | :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| `v7:l8` vs `br:11` ALL | 166 | `+1.03%` → `+0.75%` (`+12.72%`) | `57,737,053` vs `57,307,203` | `3.42` vs `1.00` | **`687.52`** (`+34.9%` vs `509.53`; raw `251.10`) | `22→21` | `10→15` | `+98.51%` |
| `v7:l8` vs `br:11` ex-audio | 154 | `+2.78%` → `+2.48%` (`+13.68%`) | `51,318,289` vs `50,074,736` | `3.25` vs `1.02` | **`741.44`** (`+32.7%` vs `558.85`; raw `289.57`) | `16→16` | `6→10` | `+98.51%` |
| `v7:ultra` vs `br:11` ALL | 166 | `-1.26%` → **`-2.66%`** (`+5.41%`) | `55,781,733` vs `57,307,203` | `2.94` vs `1.00` | `228.80` (`-55.1%` vs `509.53`; raw `251.10`) | `54→57` | `14→18` | `+66.67%` |
| `v7:ultra` vs `br:11` ex-audio | 154 | `+0.16%` → **`-1.42%`** (`+5.80%`) | `49,362,969` vs `50,074,736` | `2.80` vs `1.02` | `225.72` (`-59.6%` vs `558.85`; raw `289.57`) | `48→52` | `9→13` | `+66.67%` |
| `v7:l10` vs `br:11` ALL | 166 | `-1.51%` → **`-2.99%`** (`+4.96%`) | `55,590,932` vs `57,307,203` | `2.56` vs `1.00` | `156.58` (`-69.3%` vs `509.53`; raw `251.10`) | `56→60` | `14→17` | `+66.67%` |
| `v7:l10` vs `br:11` ex-audio | 154 | `-0.13%` → **`-1.80%`** (`+5.31%`) | `49,172,168` vs `50,074,736` | `2.43` vs `1.02` | `152.49` (`-72.7%` vs `558.85`; raw `289.57`) | `50→55` | `9→12` | `+66.67%` |
| `v7:ultra` vs `zstd:22` ALL | 166 | `-7.36%` → **`-8.68%`** (`-3.17%`) | `55,781,733` vs `61,084,232` | `2.94` vs `5.51` | `228.80` vs `1,814.32` (`-87.4%`) | `115→125` | 0 | `+50.56%` |
| `v7:ultra` vs `zstd:22` ex-audio | 154 | `-4.52%` → **`-6.02%`** (`-2.38%`) | `49,362,969` vs `52,527,163` | `2.80` vs `5.34` | `225.72` vs `1,931.62` (`-88.3%`) | `106→117` | 0 | `+50.56%` |
| `v7:ultra` vs `zstd:19` ALL | 166 | `-7.38%` → **`-8.69%`** (`-3.23%`) | `55,781,733` vs `61,092,614` | `2.94` vs `6.76` | `228.80` vs `1,792.50` (`-87.2%`) | `116→126` | 0 | `+50.56%` |

- **Dense spotlight (`v7:ultra` P10 → P11A vs `br:11`):**
  - `oa_runways.csv`: `1,228,464 → 1,020,441` (`-0.11% < br:11 1,021,578`; `dec 284.3 → 108.7 MB/s`).
  - `oa_navaids.csv`: `454,374 → 355,972` (`-8.17% < br:11 387,635`; `dec 313.4 → 169.6 MB/s`).
  - `pypdf_fontsampler.pdf`: `1,372,312 → 1,246,067` (`-1.13% < br:11 1,260,339`; `dec 545.7 → 82.1 MB/s`).
  - `cth_rio.geojson`: `661,513 → 635,965` (`-4.46% < br:11 665,687`; `dec 214.7 → 241.1 MB/s`).
  - `cth_lombardy.geojson`: `694,926 → 678,720` (`-6.94% < br:11 729,332`; `dec 214.6 → 248.6 MB/s`).
  - `plotly_2352.min.js`: `1,015,082 → 984,524` (`+1.46%` vs `br:11 970,327`; `dec 154.0 → 167.7 MB/s`).
  - `pb_auxiliary.db`: `3,592 → 1,205` (`+10.75%` vs `br:11 1,088`).
  - `sfml_sidebar.bmp`: `22,554 → 13,244` (`+6.36%` vs `br:11 12,452`, `dec 266.5 → 472.8 MB/s`).
  - `assimp_duckCM.tga`: `38,440 → 28,959` (`+24.52%` vs `br:11 23,257`, `dec 580.7 → 1,073.9 MB/s`).
  - `orc_test_seek.orc`: `1,898,112 → 1,811,445` (`+0.65%` vs `br:11 1,799,706`).
- **Dense size regressions P10 → P11A (`4` worse / `29` better):**
  1. `pypdf_issue604.pdf`: `+13,617 B` (`706,554 → 720,171`, still `-0.39% < br:11 722,976`; known `bwt_cm` hybrid guard gap from `#415`).
  2. `sfml_killdeer.wav`: `+4,009 B` (`35,867 → 39,876`, `+21.25%` vs `br:11 32,887`; 8-bit WAV bailout).
  3. `pglite_postgres.wasm`: `+1,377 B` (`2,071,480 → 2,072,857`, still `-2.65% < br:11 2,129,330`).
  4. `sfml_ball.wav`: `+179 B` (`1,042 → 1,221`).
- **Worst-5 `v7:ultra` vs `br:11`:** `tldr_git_es.md` `+66.67%` (`640` vs `384`), `tldr_git_uk.md` `+65.15%`, `tldr_git_sr.md` `+58.53%`, `tldr_git_fr.md` `+57.82%`, `tldr_git_ja.md` `+55.68%` (tiny `< 1 KB` files).

## 4. Phase 11B.1 Freeze Verdict
- **Zero blockers / zero integrity failures.** Major across-the-board jumps on `dev-retrospective` `holdout-v5`: `ALL 230` now beats `zstd:3` on all 3 aggregate axes (`-9.51%` / eq `-4.73%`, `+17.0%` enc, `+46.7%` dec, `p50 -0.03%`, worst `+33.78%`), `ml_tensors` `7/8` strict joint, standalone `hf_mxbai` peak RSS `6.02 → 2.59 GB`, and `v7:ultra` / `v7:l10` beat `br:11` **even excluding `audio_pcm`** (`-1.42%` / `-1.80%`).
- **Remaining honest gaps (to watch on sealed unseen `holdout-v6`):** ex-ML speed (`-20.0%` enc, `-17.5%` dec vs `zstd:3`), `v7:ultra`/`v7:l10` ST decode (`228.8`/`156.6 MB/s` vs normal `br:11` `509.5 MB/s`), `br:11` transient `2.03×` decode anomaly in `1r+0w` run, and sequential multi-file `gt4m` `ru_maxrss` `6.624 GB`.
