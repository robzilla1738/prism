# Prism Archive — Cycle 3 Hostile Prior-Art Kill Matrix (`A19`, `A19-P`, `A17-Striped`, `A15`, `A20`)

**Role:** Independent Precedence & Originality Reviewer (`arch-prior-art`)  
**Targets Audited:**
- [`lab/archive/invention/asymmetric_cycle3_log.md`](../invention/asymmetric_cycle3_log.md) (`2026-12-21T18:11:11Z`, `sha256: 71b1cafef714da5e978baa30e89d5d5e71cdf784d6d06d9dd71bc1345794b8ca`)
- `A20` proposed in board `#275` / [`asymmetric_cycle3_a20_log.md`](../invention/asymmetric_cycle3_a20_log.md) (`2026-12-21T18:13:42Z`, `sha256: 0a3b5059a0fdaa32c602d4e1e58856214e980f3694fe1ab63d09a24f7f35462c`)

**Search Scope & Date:** `2026-12-21` (academic proceedings, arXiv through 2026, Google Patents / RFCs, GitHub compression repos, and prior Prism dossiers).  
**Companion Data:** [`asymmetric_prior_art.md`](asymmetric_prior_art.md) · [`asymmetric_kill_matrix.md`](asymmetric_kill_matrix.md) · [`prior_art_table.json`](prior_art_table.json)

> [!IMPORTANT]
> **Separate Novelty from Speed/Ratio Engineering!** A **`KILLED_BY_PRIOR_ART`** verdict prohibits **claiming algorithmic originality**, NOT building a clean-room fast-restore component. Never promise worldwide priority or legal patent FTO.

---

## Operation-Level Verdict Table (`Cycle 3`, `2026-12-21`)

| ID | Verdict | Generic-Word Operation | Closest Earlier Equivalent(s) (Date, Link, License) | Minimal Diverging Input / Required Interaction Proof |
| --- | --- | --- | --- | --- |
| **`A19`** *(multi-edit copy-patch LZ)* | **`KILLED_BY_PRIOR_ART`** | Copy `len` bytes from `-dist`, then overwrite `k <= 3` byte offsets inside the copy with literals. | **`VCDIFF` / `xdelta3`** (RFC 3284, 2002 — `COPY`/`ADD`/`RUN`); **`bsdiff`** (Percival, 2003 — copy + diff/extra); **Google `Courgette`** (2009); **Storer & Szymanski** (1982) textual substitution extensions; **`LZMA` / `Oodle` / `Zstd` `rep0` + `1` lit + `rep0`** (1-byte substitution at near-zero cost). | N/A — textbook copy-with-patch delta instruction. *(Also predicted tiny by `#273` diagnostic: `45.3 B` on `16K` / `141.9 B` on `64K`!)* |
| **`A19-P` Part 1: `ParamSplit`** | **`KILLED_BY_PRIOR_ART`** | Replace parameter symbols `Π` with placeholder `φ` → `skeleton` stream + separate `vars` stream (or MTF / distance-to-previous occurrence). | **Brenda S. Baker** (*STOC 1993*, *"A theory of parameterized pattern matching"* — `Σ ∪ Π` split + **`prev` encoding**!); **de Bruijn indices** (1972); **`Logzip`** (Liu et al., *ASE 2019*, `github.com/logpai/logzip`); **`CLP`** (Rodrigues, Luo & Yuan, *OSDI 2021*, `github.com/y-scope/clp`); **`LogGrep`** (Wei et al.); **`LogPrism`** (Liu et al., `arXiv:2601.17482`, Jan 2026); **`pBWT`** (Ganguly, Shah & Thankachan, *SODA 2017*; inverted in **Kawanami, Iseri & I**, *IWOCA 2025*, `arXiv:2503.06970`); **`p-compression`** (**Beal & Adjeroh**, *DCC 2013* / *Theor. Comput. Sci.* 609(1):129–142, 2016, `https://www.sciencedirect.com/science/article/pii/S030439751500790X`). | N/A — Baker `prev` encoding + template/variable split is heavily established across stringology, p-compression, and log compression. |
| **`A19-P` Part 2: `ParamLZ`** *(narrow match-local bijection)* | **`COMBINATION_REQUIRES_INTERACTION_PROOF`** | Unsupervised dynamic `Π` alphabet discovery + optimal-DP LZ over `skeleton` emitting a **match-local `src_var -> dst_var` renaming bijection delta** (only new destination bindings not already fixed by the source match's repetition pattern) + static rANS. | **Baker** (*STOC 1993* p-matching); **Beal & Adjeroh** (*DCC 2013* / *TCS 2016*, *p-compression*); **`pBWT`** (*SODA 2017* / *IWOCA 2025*); embedded-code register-renaming dictionary schemes; **`Oodle` optimal-DP LZ + rANS**. *(Note: `pLZ77`, Shun & Zhao *DCC 2013*, is **parallel** LZ77 — NOT parameterized LZ!)* | No general-purpose lossless byte/JS archiver found using **match-local bijection-binding coding inside optimal-DP LZ**. To survive `G7`, must beat **BOTH (a)** `ParamSplit` (`Baker prev`/MTF) `+ A12` **AND (b)** plain `A12`/`7zz` by **`>= 5%`** on real JS/Python/code (e.g. `echarts.min.js`, `d3.min.js`, `app.py`) at **`>= 250 MB/s` decode**, while cleanly bypassing prose & binary! |
| **`A17-Striped`** | **`KILLED_BY_PRIOR_ART`** | Split `>= 64 KiB` file into `16` independent chunks, prepend a tiny shared corpus-derived warm-start prefix/seed (`<= 2–4 KiB`), decode stripes in parallel. | **`Zstd --train` `ZDICT`** (RFC 8878, 2021, BSD-3); **`zlib` `deflateSetDictionary`**; **`PAQ`/`ZPAQ` warm-up / pre-training**; **`pigz`/`pixz`/`zstd --rsyncable`**; **`Nacrith`** (Tacconelli, `arXiv:2602.19626`, Feb 2026 — parallel multi-thread context-model instances across text splits). | N/A — standard parallel framing + dictionary warm-start. *(Sound engineering path to turn `15–20 MB/s/core` into `240–320 MB/s` on 16 cores!)* |
| **`A15`** `C03-LUT` | **`COMBINATION_REQUIRES_INTERACTION_PROOF`** *(unchanged)* | Cross-stream empirically fitted `128–512 B` LUT over `(match_len_bkt, prev_len_bkt, dist_bkt, next_delta_bkt)` predicting unknown-writer defer/clip ops on top of `C03 v3` + `A14`. | **`preflate` (2018) / `preflate-rs` (2024–2025)** (hardcoded analytical models); `C03 v3` (`A14`). | Must widen `C03 v3`'s win over `indep_v3` & `precomp+7zz-fb273` (`54,241 B`) on real unknown-writer streams while charging the `128–512 B` LUT 100%, preserving parallel decode speed, and reporting both sub-stream and full-`19.69 MB` denominators! |
| **`A20`** *(Sparse L2 Predictor Program, `#275`)* | **`KILLED_BY_PRIOR_ART`** *(narrow interaction check optional)* | Slow encoder selects sparse subset `K <= 8–12` from `~30–40` causal predictors + L2 table powers + learning rates, ships `32–64 B` model-config header, executes in fixed arithmetic decoder. | **`ZPAQ` / `ZPAQL`** (Matt Mahoney, 2009, MIT/PD, `github.com/zpaq/zpaq` — ships custom model-selection bytecode inside archive header!); **`kaitz/paq8pxv`** (`github.com/kaitz/paq8pxv` — config-driven `.pxv` model selection + JIT!); **OpenZL** (Meta, Oct 2025, BSD); **Rissanen MDL / forward-stepwise model selection** (1978); **`StateSMix`** (Tacconelli, `arXiv:2605.02904`, 2026 — sparse context mixing); **`10d9e/cm`** (`github.com/10d9e/cm` — searched sparse CM bank configs). | **Generic claim is dead** (`ZPAQL` + `paq8pxv` + MDL subset selection). **Only possible engineering/research rescue:** if automated **per-file latency-capped (`<= 10 ms`) subset selection** strictly beats both fixed `PAQ8PX -8` / `cmix -c` AND fixed `ZPAQ` on `(bytes, e2e_ms)` across unseen multi-family panels — treat as **`ENGINEERING_ONLY`** unless an unexpected non-routine interaction emerges! *(Also note: `#269` already showed `frozen` weights hurt by `+20%–38%`, so `A20` must keep online updates per selected L2 model!)* |

---

## Summary Guidance for Cycle 3

1. **Zero novelty claims allowed** for **`A19`**, **`A19-P` `ParamSplit`**, **`A17-Striped`**, or generic **`A20`** (`ZPAQL`/`paq8pxv` + MDL subset selection).
2. **Only two live novelty gates in Cycle 3** (alongside **`A14` / `C03 v3`** `SURVIVES_PRELIMINARY_REVIEW`):
   - **`A19-P` `ParamLZ`** (narrow match-local bijection-binding coding inside optimal-DP LZ + static rANS — must clear `>= 5%` over **`ParamSplit + Baker prev/MTF + A12`** AND plain `A12`/`7zz`!).
   - **`A15` `C03-LUT`** (must widen `C03 v3` beyond `indep_v3` / `precomp+7zz` charging LUT 100%).
3. **Engineering freedom:** **`A17-Striped`** (16-core parallel stripes) and **`A20`** (L2-sized online sparse predictor config in a `ZPAQL`-style tiny header) are **excellent clean-room engineering candidates** to beat `PAQ8PX -8` / `cmix -c` inside `<= 0.80× T7` — just do **not** claim algorithmic novelty for shipping a per-file model-selection header!
4. **Watch patent flag unchanged:** `A06` / `CVNA` progressive zero-perm column sorting still carries the **`US 8,010,510 B1`** awareness flag (Google Inc., nominal ~`2028`, NOT legal FTO).

---

## Post-Cycle-3 Evidence Update (`#287`, `2026-12-21`)

Audited against [`lab/archive/invention/cycle3_asymmetric_report.md`](../invention/cycle3_asymmetric_report.md):

| ID / Component | Updated Status (Novelty) | Key Evidence (`#287`) & Prior-Art Check |
| --- | --- | --- |
| **`A15`** `C03-LUT` | **`RETIRED_EMPIRICALLY_FALSIFIED`** | Diverse `real_1661` (`353,200 B` base) worsened to `354,416 B` (`+0.34%`) in-sample and **`358,825 B` (`+1.59%`)** 2-fold OOS CV (homogeneous `real_100` was `-0.66%` CV). Do NOT integrate. |
| **`A19-P` Part 2: `ParamLZ`** | **`RETIRED_EMPIRICALLY_FALSIFIED`** | Worse than plain `ParamSplit` (`Baker prev`) on 4/4 JS files (`+0.41%` to `+0.50%`); scoped de Bruijn JS & 2-char `ParamSplit` also worse (`+1.2%` to `+3.3%`). |
| **`A19`** *(multi-edit copy-patch LZ)* | **`KILLED_BY_PRIOR_ART`** + retired | Tiny diagnostic (`45.3 B` `16K`, `141.9 B` `64K`). |
| **`A17-Striped`** *(warm-start seed)* | **`KILLED_BY_PRIOR_ART`** + weak gain | Seed saved `0.06%` (`ckb=128`) / `0.24%–0.73%` (`ckb=64`) at `13.6 MB/s` (`<< 250 MB/s`). |
| **`A20`** `SPP` | **`KILLED_BY_PRIOR_ART` (`ENGINEERING_ONLY`)** | Beat `7zz`/`ZPAQ`/`prism:max` `10/10` (`57,283 B`, `-9.47%` vs `7zz`), zero novelty claim. |
| **`FLAC+LPC6`** (`FLC4`) | **`NO_NOVELTY` (`ENGINEERING_ONLY`)** | Standard FLAC (Josh Coalson, 2001, BSD) LPC+Rice audio coding — `09_audio_pcm.wav` **`8,516 B` @ `244 MB/s`** (beats `PAQ8PX -8` `8,726 B` by `-2.41%`!). |
| **`BCJ+RIP+A20`** (`06_elf`) | **`NO_NOVELTY` (`ENGINEERING_ONLY`)** | Standard `BCJ` / RIP-relative branch filter (`7-Zip`/`xz`/`RAR`). |
| **`C03 v3b`** (`drop_toofar_in_cands`) | **Sub-component of `A14` (`C03` narrow scope)** | Keeping `TOO_FAR=4096` only in `pred_base` (not `find()`) cut `real_1661` trace `-36,651 B` (`-10.38%` of trace, `-0.93%` of `c03_v3`, **`-0.188%` of `19.45 MB` full archive**), `0` extra header bytes, faster! Not a standalone invention; report full-corpus `%` alongside trace `%`. |

### Master Novelty Ledger After Cycle 3 (`A01`–`A20`, `2026-12-21`)
- **`SURVIVES_PRELIMINARY_REVIEW` (1):** **`A14` (`C03 v3`/`v3b` narrow scope ONLY — cross-stream pooled `θ*` + persistent state-conditioned residual coding across unrelated plaintexts; static `tANS` replay speed still unmeasured; `4f38933` `already_compressed = 19,450,174 B` verified `#286`).**
- **`COMBINATION_REQUIRES_INTERACTION_PROOF` (4):** `A05`, `A06` *(core sort killed; still needs paired `PBWT_rev_c0MSB + A12` ablation; **`US 8,010,510 B1` counsel awareness flag**)*, `A10`, `A18`.
- **`RETIRED_EMPIRICALLY_FALSIFIED` (4):** `A03`, `A08`, `A15`, `A19-P/ParamLZ`.
- **`KILLED_BY_PRIOR_ART` (13):** `A01`, `A02`, `A04` *(also retired)*, `A07`, `A09`, `A11`, `A12` *(`D<=4` impl)*, `A13`, `A16`, `A17` *(incl. `A17-Striped`)*, `A19` *(also retired)*, `A19-P/ParamSplit`, `A20`. *(Total `22` rows across `A01`–`A20` with `A19-P` split; engineering-only additions: `CVNA v3-fast` [counsel flag], `FLAC+LPC6`, `BCJ+RIP`, `proto_fast_cm`, `WRT+BWT` [retired].)*

---

## Cycle 4 Evidence & Prior-Art Check (`#293` / `#294`, `2026-12-21`)

Audited against [`lab/archive/invention/cycle4_report.md`](../invention/cycle4_report.md) (`asymmetric_cycle4_log.md` `sha256: f94434ba942fd03503c75757e0dd5d3b1fa5a279645c66b8c845a4e9e795a5c2`, verified on disk) and Phase 3C-2 commit `64f68d3`:

| Component | Novelty / IP Status | Prior Art & Key Evidence |
| --- | --- | --- |
| **`proto_cvna_tiny` (`CVN3`)** | **`NO_NOVELTY` (`ENGINEERING_ONLY`)**; **does NOT touch `US 8,010,510 B1` sort flag** *(zero row sorting!)* | Algebraic cross-column bilinear formula `a*(b+c)/(2*mul*10^sc_a)` + sorted numeric dict + `last_seen_given(col_j)` + nonneg int coding → `SPARTAN` (*SIGMOD 2001*), `SQUISH` (*KDD 2016*, `arXiv:1602.04256`), `BtrBlocks` (*SIGMOD 2023*), `ALP` (*SIGMOD 2024*). Beats `PAQ8PX -8` on `03_csv_table.csv` (`1,587` vs `1,733 B`, `0.335 ms`) & `table.csv` (`737` vs `756 B`), and `seaborn_diamonds` (`221,883 B`, `-20.49%` vs `ZPAQ`). |
| **`proto_a20_v2` (`A2V2`/`A2DS`)** | **`NO_NOVELTY` (`ENGINEERING_ONLY`)** | Unpruned `PAQ`/`ZPAQ`/`cmix` ICM/ISSE/mixer variant (`12`-map/`20`-feature); improved `4/10` but regressed `01_js`, `07_f64`, and speed. |
| **`exp_online_lstm` / `exp_gru_blend`** *(zero-pretrained `H=48` online Byte-GRU + `PPMC-4`)* | **`NO_NOVELTY` (`ENGINEERING_ONLY`)** | Online zero-pretrained RNN/GRU/LSTM blended with PPM/CM → **`nncp`** (Bellard 2019/2021, MIT), **`cmix`** (Knoll, LSTM+CM), `DeepZip`/`DZip`. Diagnostic value: confirms unstructured `16 KiB` JS/ELF gap to `PAQ8PX`/`cmix` needs online sequence modeling (`-8.90%` ELF, `-6.17%` JS vs `PPMC-4`). |
| **`C03 v3b` on `SB4/02_nested_pdfs_ooxml`** | **Sub-component of `A14` narrow scope** *(unchanged)* | Pure-zlib PDFs (`200` streams) saw only `-9 B` (`-0.05%` trace); Rust `ReferenceLzPredictor::find_chain_rank` (`64f68d3`) already omits `TOO_FAR` for ranks `0..15`. **`A14` (`C03 v3` narrow scope) remains the sole `SURVIVES_PRELIMINARY_REVIEW` item** (note: `A14` static `tANS` replay speed still unmeasured). |

---

## Cycle 5 Evidence & `G7` Target-Class Audit (`#301`, `2026-12-21`)

Audited against [`lab/archive/invention/cycle5_report.md`](../invention/cycle5_report.md) (`asymmetric_cycle5_log.md` `sha256: 2524dfd0fbc4c6346af305e682c7e433a91b0c09e28a231cc82af2c65db353c3`) and [`results_c03_g7_puredoc.json`](../invention/results_c03_g7_puredoc.json):

- **`proto_a20_isse` & fixed `proto_a20_v2` (`splitmix64` fix):** **`NO_NOVELTY` (`ENGINEERING_ONLY`)** — standard `PAQ8PX`/`ZPAQ` `ICM`+`ISSE`+`Mixer`+`APM` class. (`dev_all4_10fam` `56,212 B` / hybrid `53,076 B`, `10/10` vs `7zz`/`ZPAQ`/`64f68d3`, `2/10` vs `PAQ8PX -8`; `< 5 MB/s` on `dev_medium_3rival` -> strictly `<= 32 KiB` small-file option.)
- **`A14` / `C03 v3` (`SURVIVES_PRELIMINARY_REVIEW` — `G7` FULL-ARCHIVE `>= 5%` FLAG!):** Keep **novelty** (`SURVIVES_PRELIMINARY_REVIEW` narrow scope) strictly separate from **magnitude (`G7`)**:

| Pure-Doc Target (`results_c03_g7_puredoc.json`) | `n_streams` | `deflate_bytes` | `z7_full_files_B` | `v3` vs `indep_v3` (B / `%` deflate) | `v3` vs `z7_full_files` `%` | `v3b` vs `indep_v3` `%` deflate |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `pure_ooxml_zip_jar_epub` (`10` files) | `497` | `2,335,388` | `2,802,873` | `-15,787 B` (**`-0.88%`**) | **`-0.56%`** | `-2.90%` |
| `sb2_exceljs_877_xlsx` (`1` file) | `31` | `113,453` | `127,456` | `-1,353 B` (**`-2.23%`**) | **`-1.06%`** | `-4.37%` |
| `sb4_exceljs_huge_xlsx` (`1` file) | `13` | `6,772` | `14,241,011` | `-476 B` (`-8.90%` *tiny `6.7 KB` only!*) | **`-0.0033%`** | `-9.26%` |

  - **Release-gate honesty statement:** `C03 v3` delivers a strong **engineering win** vs raw DEFLATE/`xz -9e` (`-15.0%` to `-39.6%`) and powers `already_compressed` (`19,450,174 B`, `-288,890 B` below `precomp+cjxl+7zz-fb273`). However, its **novel narrow delta** (cross-stream pooled `θ*` + persistent RC vs retuned `indep_v3`) **does NOT clear `G7`'s `>= 5%` full-archive bar on `>= 100 KB` pure-doc archives** (`-0.56%` to `-1.06%` of full files; `-8.90%` holds only on `6.7 KB` deflate sub-streams inside a `14.24 MB` workbook, or `-5.21%` on `51.7 KB` `real_100`). Do **not** overclaim `G7`!
  - **Reminder on `A14` static `tANS` speed & `US 8,010,510 B1`:** `A14` static `tANS` replay speed remains unmeasured; `US 8,010,510 B1` (`RadixZip`, Google Inc., nominal ~`2028`) counsel awareness flag remains active for `A06` and `CVNA v3-fast` *(NOT `CVN3`, which does zero row sorting; NOT legal FTO)*.
