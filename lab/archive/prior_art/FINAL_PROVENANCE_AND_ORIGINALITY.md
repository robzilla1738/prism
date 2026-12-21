# Prism Archive — Final Provenance, Prior-Art & Originality Audit

**Role:** Independent Precedence & Originality Reviewer (`arch-prior-art`)  
**Audit Date & Repo Snapshot:** `2026-12-21` · `pzm-archive` `archive/research` at **`b338510` (`RC2`)** *(baseline `origin/main` `7449e62`; superseded `64f68d3` / `RC1 c9c67f7`)*  
**Exclusive Output Directory:** `pzm-archive/lab/archive/prior_art/` *(zero edits to `crates/` or rival harnesses)*  
**Machine-Readable Index:** [`prior_art_table.json`](prior_art_table.json) (`6` internal Prism crate entries, `78` external prior-art entries, all kill matrices synced, valid JSON)

> [!CAUTION]
> **NO Worldwide Priority or Legal FTO Claim.** This document is a technical precedence, provenance, and licensing audit — **NOT** legal advice, **NOT** a patent freedom-to-operate (FTO) opinion, and **NOT** a guarantee of worldwide priority. Commercial shipping decisions involving flagged patent publications require qualified patent counsel.

---

## 1. Five Strictly Separated Dimensions

Every verdict in this audit keeps five independent questions strictly separate:

1. **Algorithmic Novelty / Precedence** — does the generic-word operation diverge from earlier published papers, repos, RFCs, contest entries, or patents?
2. **Licensing / Provenance** — can clean-room `Apache-2.0` code be written and shipped with zero copyleft/proprietary contamination?
3. **Patent Awareness** — are known active or issued patent publications implicated for counsel review? *(Awareness only — NOT FTO!)*
4. **Implementation Originality** — was the Prism Rust code written cleanly inside `pzm-archive/crates/` without copying/embedding rival source?
5. **Measured Superiority & `G7` Magnitude** — does a component beat rivals on `(bytes, end-to-end decode ms, RSS)` and clear the `>= 5%` incremental full-archive ablation bar?

---

## 2. Executive Verdict Across ALL `41` Candidate Entries (`C01`–`C14`, `B01`–`B04`, `E01`–`E03`, `A01`–`A20`)

*(Note: `41` IDs across 4 batches; **`A14` (`C03-tANS`) extends `C03`**, and `A19-P` splits into `ParamSplit` + `ParamLZ`, giving `40` distinct concepts / `42` matrix rows. Every immutable pre-implementation invention log SHA-256 verified on disk: `invention_log.md` `2dd131c9...`, `asymmetric_invention_log.md` `0f76165a...`, `asymmetric_cycle3_log.md` `71b1cafe...`, `asymmetric_cycle3_a20_log.md` `0a3b5059...`, `asymmetric_cycle4_log.md` `f94434ba...`, `asymmetric_cycle5_log.md` `2524dfd0...`.)*

### 2.1 Sole `SURVIVES_PRELIMINARY_REVIEW` Mechanism (`C03` / `A14`)

- **Exact Surviving Scope (narrow ONLY):** **Cross-stream pooled DEFLATE encoder-model `θ*` clustering + persistent state-conditioned residual coding across unrelated plaintexts** (implemented in `crates/prism-archive/src/c03_replay.rs`, `C03 v3` `env=6/7/8` + `C03\x03`).
- **Explicitly NOT Novel (killed inside `C03`):** Single-stream DEFLATE peeling, per-stream encoder parameter estimation, empirical-histogram canonical Huffman prediction, and canonical CL-RLE are **killed** by **`deus-libri/preflate`** (2018, Apache-2.0), **`microsoft/preflate-rs`** (0.8.0, Apache-2.0 — confirmed isolated per-stream CABAC scopes), **`Precomp`** (0.4.7, Apache-2.0), and **`lifthrasiir/aqueous`** (`aqr-flate`, PD/MIT-0 — archive-global shared dicts + Wasm + `preflate`-derived per-stream reconstruction).
- **Patent Awareness:** Does **NOT** touch `US 8,010,510 B1` (`RadixZip`). Broad precompression patent anchors noted for awareness only: `US 7,502,514 B2` (Smith Micro Software, Inc., Gringeler & Lovato, prov. `2004-11-15`, filed `2005-01-04`, issued `2009-03-10`) and `US 8,717,204` (Realtime Data LLC) — verify with counsel if commercializing.
- **Honest `G7` Magnitude Audit (`#261`, `#284`, `#286`, `#301` — `results_c03_g7_puredoc.json`):**
  - **Strong product win** vs raw DEFLATE/`xz -9e` (`-15.0%` to `-40.9%`) and full `already_compressed` (`19,450,174 B` at `--max-ram 8`, **`-288,890 B` below `precomp+cjxl+7zz-fb273` `19,739,064 B`**, `DeflateRecipes` `cl 29` `1,018,638 -> 826,325 B` = **`-18.88%`**; residual `A_smart` `rc_pers` vs `rc_reset` `-73.86%` to `-81.35%`).
  - **Novel narrow delta (`v3` vs retuned `indep_v3`) does NOT clear `G7`'s `>= 5%` full-archive bar on `>= 100 KB` pure-document collections:**

| Collection / Corpus | Deflate Bytes (`z7` full files) | `v3` vs `indep_v3` (deflate `%`) | `v3` vs `z7` full files `%` | `v3b` vs `indep_v3` (deflate `%`) |
| --- | --- | --- | --- | --- |
| `real_100_zip_ooxml` (`100` streams) | `51,753 B` *(deflate-only)* | `-2,844 B` (**`-5.21%`**) | *(header-heavy tiny set)* | *(see `results_c03_v3b_toofar.json`)* |
| `real_1661_all_already_compressed` | `3,929,282 B` *(deflate-only)* | `-92,348 B` (**`-2.30%`**) | `-0.98%` to `-1.20%` *(`ba4ff0b` `19.69 MB`)* | `-0.93%` (`-36.7 KB`) / `-0.188%` of `19.45 MB` |
| `pure_ooxml_zip_jar_epub` (`10` files, `497` strm) | `2,335,388 B` (`2,802,873 B`) | `-15,787 B` (**`-0.88%`**) | **`-0.56%`** | `-2.90%` |
| `sb2_exceljs_877_xlsx` (`31` strm) | `113,453 B` (`127,456 B`) | `-1,353 B` (**`-2.23%`**) | **`-1.06%`** | `-4.37%` |
| `sb4_exceljs_huge_xlsx` (`13` strm) | `6,772 B` (`14,241,011 B`) | `-476 B` (`-8.90%` *`6.7 KB` only!*) | **`-0.0033%`** | `-9.26%` |

  - **Pinned `RC2 b338510` end-to-end `already_compressed` ablation (`#337`):** `--max-ram 8` `full = 19,450,174 B` vs `no-c03 = 19,557,077 B` (**`-106,903 B` / `-0.55%`** of complete archive) vs `no-c03-tree = 19,643,317 B` (**`-193,143 B` / `-0.98%`** of complete archive).
  - **Open item on `A14`:** Static `P`-way `tANS` replay (`A14`) speed has not yet been benchmarked separately from persistent RC (`c03_replay.rs`).

### 2.2 Complete Verdict Table Across All Batches

**Batch 1 — `C01`–`C14`** ([`candidate_kill_matrix.md`](candidate_kill_matrix.md), [`deep_attack_c09_c03.md`](deep_attack_c09_c03.md)):
- **`SURVIVES_PRELIMINARY_REVIEW` (1):** `C03` *(narrow scope above)*.
- **`COMBINATION_REQUIRES_INTERACTION_PROOF` (5):** `C01` *(SPARTAN/SQUISH/xdelta/prism-lift; zero hits on unrelated folders)*, `C02` *(OpenZL/dict-norm/gap_lengths)*, `C05` *(GF(2) basis — unverified on real binaries)*, `C09` *(**core zero-perm sort `KILLED_BY_PRIOR_ART` by `RadixZip`/`US 8,010,510 B1`/`PBWT`**; narrow `(B, σ, sparse parents)` delta only)*, `C12` *(causal prob DAG)*.
- **`KILLED_BY_PRIOR_ART` (8):** `C04`, `C06`, `C07`, `C08`, `C10` *(retain as diagnostic only)*, `C11`, `C13`, `C14`.

**Batch 2 & 3 — `B01`–`B04`, `E01`–`E03`** ([`deep_attack_c09_c03.md`](deep_attack_c09_c03.md) §§4–5):
- **`B01`:** Falsified (`+70 B`).
- **`B02` (`JSON-CCST`):** `C09` novelty **retracted** (`100%` Dremel-style JSON columnarization: `none 104,775` vs `ccst 104,774`).
- **`B03` (`Page-CCST` SQLite):** `COMBINATION_REQUIRES_INTERACTION_PROOF` (`PBWT` `fwd`/`rev` sweep `3/3` PASS; `-7,748 B` vs `zpaq -m5`; **`US 8,010,510 B1` flag**).
- **`B04a` (`CSV CCST-VL`):** `COMBINATION_REQUIRES_INTERACTION_PROOF` (`PBWT` `fwd`/`rev` `6/6` PASS; **`US 8,010,510 B1` flag**).
- **`E01`, `E02`, `E03`:** Empirically falsified (`+19.9–54.0 KB` vs `zpaq`; `+25%–140%`).

**Phase 3 Asymmetric Cycles 1–5 — `A01`–`A20`** ([`asymmetric_kill_matrix.md`](asymmetric_kill_matrix.md), [`cycle3_kill_matrix.md`](cycle3_kill_matrix.md), `22` rows w/ `A19-P` split):
- **`SURVIVES_PRELIMINARY_REVIEW` (1):** `A14` (`C03-tANS`, narrow scope above; `G7` full-archive `>= 5%` NOT met at scale).
- **`COMBINATION_REQUIRES_INTERACTION_PROOF` (4):** `A05` *(micro-BWT)*, `A06` *(core sort **killed**; blind `v4` hit `1,803,430 B` @ `286.3 MB/s`, still lacks paired fixed-order `PBWT_rev_c0MSB + A12` ablation; **`US 8,010,510 B1` flag**)*, `A10` *(CDTS)*, `A18` *(A-RDC)*.
- **`RETIRED_EMPIRICALLY_FALSIFIED` (4):** `A03` *(`CFSP` lost `+10%–14%` to `A01`, `-1.4%–2.2%` vs `CSSR`)*, `A08` *(`F-SLP-SIMD` `1.5×–7×` larger)*, `A15` *(`C03-LUT` `+1.59%` OOS CV on `real_1661`)*, `A19-P/ParamLZ` *(`+0.41%–0.50%` worse than `ParamSplit`)*.
- **`KILLED_BY_PRIOR_ART` (13):** `A01` *(Rissanen/PST/Brotli)*, `A02` *(CART)*, `A04` *(bzip2/OpenZL; frozen CM weights also retired)*, `A07` *(MST row delta)*, `A09` *(LPC/AR)*, `A11` *(Oodle Kraken/Zstd)*, `A12` *(`D<=4` impl `-0.77%` vs Oodle LZNA `LAM+lolit`)*, `A13` *(BALZ/ROLZ)*, `A16` *(Liao et al. WWW 2016 / zstd `COVER`)*, `A17` *(incl. `A17-Striped` / `ZDICT` / `Nacrith` `arXiv:2602.19626`)*, `A19` *(VCDIFF/bsdiff/Courgette; also retired)*, `A19-P/ParamSplit` *(Baker STOC 1993 / Beal & Adjeroh DCC 2013 & TCS 2016 / `pBWT` / `Logzip` / `CLP` / `LogPrism` `arXiv:2601.17482`)*, `A20` *(`ZPAQL` / `kaitz/paq8pxv` / `OpenZL` / `StateSMix` `arXiv:2605.02904` / `10d9e/cm`)*.

**Additional Integrated / Evaluated Engineering Components (`NO_NOVELTY / ENGINEERING_ONLY`):**
- `CVNA v3-fast` (`cvna_v3.rs`): `ALP` (*SIGMOD 2024*), `BtrBlocks` (*SIGMOD 2023*), `FastLanes` (*PVLDB 2023*), Parquet `DELTA_BINARY_PACKED` + **`US 8,010,510 B1` flag** for progressive zero-perm column sorting.
- `CVN3` (`crates/prism-archive/src/cvna_tiny.rs`, `XFORM_CVNA_TINY = 11`): `SPARTAN` / `SQUISH` / `BtrBlocks` / `ALP` bilinear cross-column formula — **zero row sorting (no `US 8,010,510 B1` flag!)**.
- `FLAC+LPC6` (`wav_flac.rs`, `FLC4`): FLAC (Josh Coalson, 2001, BSD-style spec) LPC+Rice audio coding.
- `BCJ+RIP`: standard `7-Zip`/`xz`/`RAR` branch filter.
- `cm_max.rs`: opt-in comparator only (`--enable-cm-max`, disabled by default).
- `proto_fast_cm.rs`, `proto_a20_v2.rs`, `proto_a20_isse.rs`, `exp_gru_blend.rs` (`nncp`/`cmix`/`PAQ8PX` class): research comparators only.
- Corpus-derived `WRT + BWT`: `Skibiński WRT`/`libbsc`/`bzip2` — empirically retired.

---

## 3. Patent-Awareness Ledger *(NOT Legal FTO)*

| Patent Publication | Assignee & Dates (Verified) | Prism Modules Touching This Area | Modules NOT Touching It |
| --- | --- | --- | --- |
| **`US 8,010,510 B1`** (*"RadixZip"*, Binh Vo & Gurmeet Singh Manku) | Google Inc.; prov. `2007-07-03`, filed `2008-07-02`, issued `2011-08-30` *(nominal ~`2028` — verify exact expiry/maintenance/family with counsel!)* | **Progressive zero-permutation-bit column stable sort:** `a06_a12.rs` (`A06`), `ccst.rs` (`C09`), `ccst_vl.rs` (`B04a`), `page_ccst.rs` (`B03`), and progressive column sort inside `cvna_v3.rs` (`CVNA v3-fast`). **Mandatory patent counsel review before commercial shipping!** | **`c03_replay.rs` (`C03 v3`), `cvna_tiny.rs` (`CVN3`, zero row sorting!), `wav_flac.rs` (`FLC4`), `prism-lzx` (`PzsV7` `BwtCm`/`Audio`/`Fast`), `pdf_peel.rs`, `mac_meta.rs`.** |
| **`US 7,502,514 B2`** (Gringeler & Lovato) | Smith Micro Software, Inc.; prov. `2004-11-15`, filed `2005-01-04`, issued `2009-03-10` *(verify status w/ counsel)* | Broad awareness anchor for precompression / recompression (`c03_replay.rs`, `prism-peel`). | Non-recompression modules. |
| **`US 8,717,204`** | Realtime Data LLC *(verify status w/ counsel)* | Broad awareness anchor for shared-parameter/data-compression claims. | Counsel screening only. |

---

## 4. Dependency, License, `unsafe` & Provenance Audit

### 4.1 Shipped Prism Rust Workspace (`pzm-archive` at `RC2 b338510`, License: `Apache-2.0`)
- **`Cargo.lock` third-party dependencies:** **`0` external crates** (`11` total packages, all local workspace `prism-*` crates!). Diff `7449e62..b338510` on `Cargo.toml`/`Cargo.lock` adds only the local path dep `prism-lzx = { path = "../prism-lzx" }` to `crates/prism-archive/Cargo.toml`. (`64f68d3..b338510` adds `cvna_tiny.rs` and updates `a06_a12.rs`, `lib.rs`, `max_pack.rs`, `xforms.rs`, `tests/max_profile.rs`, and `prism-cli/src/main.rs` — zero dep changes.)
- **Rival source isolation:** ZERO rival code copied or embedded in `crates/`. All rival repos/builds live strictly outside `crates/` in `.archive-rivals/`.
- **Exact `unsafe` audit (verified directly on disk at `b338510` — corrects loose board shorthand):**
  - **8 crates strictly `#![forbid(unsafe_code)]` with ZERO `unsafe` syntax:** `prism-isa`, `prism-vm`, `prism-lift`, `prism-peel`, `prism-archive` *(incl. `a06_a12.rs`, `cvna_v3.rs`, `cvna_tiny.rs`, `wav_flac.rs`, `c03_replay.rs`, `mac_meta.rs`, `ccst.rs`, `ccst_vl.rs`, `page_ccst.rs`)*, `prism-cli`, `prism-vault`, `prism-search`. *(String matches in `prism-archive`/`prism-vault` are error messages/comments like `"unsafe directory component"` or `"no unsafe"`.)*
  - **`prism-lzx`:** All newly added `v7/` research modules (`cm_max.rs`, `bwt_cm.rs`, `audio.rs`, `bcj.rs`, `col_entropy.rs`, `grammar.rs`, `numeric_vec.rs`, `query.rs`, `raster_v2.rs`, `records.rs`, `table_v2.rs`, `tensor.rs`, `text_v2.rs`) are `#![forbid(unsafe_code)]`. **Pre-existing `unsafe` syntax** remains in `prism-lzx/src/{bits,dec,enc,huff,lib}.rs` and `prism-lzx/src/v7/{checksum,dense,entropy,fast,match_finder}.rs` (SIMD/pointer fast paths).
  - **`prism-ffi`:** Confines `unsafe` to thin `extern "C"` pointer-validation wrappers.
  - **`prism-wasm`:** No `#![forbid(unsafe_code)]` attribute; docstring states zero `unsafe` pointer dereferencing.

### 4.2 Benchmark Harness Tools (`lab/archive/rivals/tools_manifest.json`, External Only — NEVER Shipped)
- **Installed via Homebrew / macOS system (external CLI only, zero linking into Prism):** `7zz` `26.06_1` (`LGPL-2.1+ / BSD / PD`), `zpaq` `7.15_1` (`Unlicense / MIT / PD`), `lrzip` `0.7.4` (`GPL-2.0+`), `cjxl`/`djxl` `0.13.0` (`BSD-3`), `flac` `1.5.0` (`BSD-3 / GPL-2+ / LGPL`), `xdelta3` `3.3.0` (`GPL-2+`), `borg` `1.4.5_1` (`BSD-3`), `dwarfs`/`dwarfsextract` `0.15.10` (`GPL-3+`), `precomp` `0.4.7` (`Apache-2.0`), `xz` `5.8.5` (`0BSD / GPL-2+`), `zstd` `1.6.0` (`BSD-3 / GPL-2`), `brotli` `1.2.1` (`MIT`), `restic` `0.20.0` (`BSD-2`), `lz4` `1.11.1` (`BSD-2`), macOS `zip`/`unzip`/`tar`/`bzip2`.
- **Built from source strictly in `.archive-rivals/` (external CLI only, SHA-256 pinned in `tools_manifest.json`):**
  - `paq8px` `v218` (`397df34707fc...`, `GPL-3.0`, 2-line arm64 `std::min<size_t>` patch; external dict confirmed unused in `#278`/`#282`).
  - `cmix` `v21` (`e290217bbf89...`, `GPL-3.0`, unmodified Makefile; 3-arg no-dict call confirmed in `#278`/`#282`).
  - `preflate-rs` `0.8.0` (`4c1c8332eac4...`, `Apache-2.0`, unmodified upstream + standalone `preflate-wrap` v0.2.0 CLI).
- **`OPEN_UNAVAILABLE` (never scored as Prism wins):** `rar` (proprietary), `freearc` (no arm64 macOS build), `lepton_standalone` (covered via `preflate-rs`'s `lepton_jpeg 0.5.9` + `cjxl`), `nncp`/`ts_zip` (excluded — zero-model-weight scope), `xtool` (Windows/Delphi).

---

## 5. Search Scope, Unresolved Overlaps & Limitations

- **Search Date:** `2026-12-21` (academic proceedings, arXiv through late 2026 incl. `arXiv:2503.06970`, `2506.12011`, `2601.17482`, `2602.19626`, `2605.02904`, `2606.23767`, `2610.09913`, `2610.09916`, `2611.22847`, Google Patents/USPTO anchors, `encode.su`, `cbloom`, GitHub, and internal Prism crates `7449e62..b338510`).
- **Sealed Evaluation Cross-Reference (`#337`, `RC2 b338510`):** See [`lab/archive/verifier/FINAL_EVALUATION_REPORT.md`](../verifier/FINAL_EVALUATION_REPORT.md), [`CLAIM_LEDGER.md`](../verifier/CLAIM_LEDGER.md), and [`DECISION_RECORD.md`](../verifier/DECISION_RECORD.md) — `G1` **`PASS`**, `G2`/`G3`/`G5` sealed All-Four **`FAIL`** (loses to `PAQ8PX -8` `0/30` & `0/30` and `cmix -c` `0/3`; full `60/60` `cmix` `OPEN`), `G7` **`NOT_MET_AT_SCALE`**.
- **Unresolved Overlaps:**
  1. `A06` blind delta (`(B, σ, sparse parents)`) vs fixed-order `PBWT_rev_c0MSB + A12` / `RadixZip + A12` ablation remains **unrun**.
  2. Non-English, obscure contest (`encode.su` attachments), closed proprietary codecs (Oodle/RAR internals), and unpublished patent filings cannot be exhaustively ruled out.
  3. **`A14` (`C03 v3`)** static `tANS` decode throughput has not yet been benchmarked independently of persistent RC.
  4. Re-verify exact license clauses for any upstream reference flagged `"check upstream"` in `prior_art_table.json` if ever inspected outside clean-room design.
  5. **No worldwide priority or legal FTO clearance is promised or implied.**
