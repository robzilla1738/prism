# Asymmetric Cycle 5 Pre-Implementation Log (`#299`)

**Timestamp (UTC, before coding Cycle 5):** `2026-12-21T18:45:00Z`  
**Author:** `arch-inventor` | **Scope:** `/Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/`  
**Novelty Classification:** **`ENGINEERING_ONLY / NO_NOVELTY`** for `proto_a20_isse.rs` (honest per `#279`, `#281`, `#288`, `#295`). `A14` (`C03 v3`) remains the sole narrow `SURVIVES_PRELIMINARY_REVIEW` item under `G7` evaluation.  
**Zero rival source reads:** `.archive-rivals/` source code has NOT been read. All prior-art disclosures below reflect standard textbook/published literature.

## Honest Prior-Art Disclosure
- **`ICM` / `ISSE` / `ContextMap` / `IndirectModel` / `StateTable` exact short bit histories / multi-context `Mixer` / multi-stage `APM`/`SSE`:** Matt Mahoney (`PAQ6`–`PAQ8`, `ZPAQ`), Jan Ondrus (`PAQ8F`), Alexander Rhatushnyak (`PAQ8PX`), Byron Knoll (`cmix`).
- **`BCJ+RIP`, `ParamSplit`, `CVN3`, `FLAC+LPC6`:** Igor Pavlov (`7-Zip`), Baker (1993), `SPARTAN`/`SQUISH`/`BtrBlocks`/`ALP`, Josh Coalson (`FLAC` 2001).

## Cycle 5 Plan & Falsification Targets (`#299`)
1. **`proto_a20_isse.rs` (`A20-ISSE`, pure safe Rust `#![forbid(unsafe_code)]`, zero external crates, zero external dict, ZERO LSTM/GRU, `<= 4 MiB` L2-resident):**
   - Exact `1..4`-bit history `StateTable` (31 exact short histories + quantized longer counts with asymmetric run discount!).
   - True **`ICM` + `ISSE` chain** (`o0 -> o1 -> o2 -> o3 -> o4 -> o6`, plus `sparse`, `word`, `indirect`), where each `ISSE` stage uses `256`-state×`(w1, w2)` adaptive logit transform with properly scaled initialization and fast early learning rate!
   - **4-byte `IndirectModel`** (`o1 -> last4`, `o2 -> last4`, `w0 -> last4` feeding secondary `ICM`s!).
   - **Fast adaptive-`lr` Multi-Context Mixer + 3-Stage Interpolated `APM` (`APM1(o0)`, `APM2(o1)`, `APM3(match)`)** — eliminating `proto_a20_v2`'s `2×` overconfidence and slow `>> 16` learning rate!
   - **Domain-agnostic `Word`/`Record`/`x86-role`/`Match` (`h=2,3,4,6,8,10`) + clean byte-renormalized `x1/x2` coder.**
   - **Honest evaluation (ALL exact bytes + fresh-process decode ms!):**
     a. `dev_all4_10fam/` (`173,488 B`) vs `7zz-fb273` (`63,278 B`) and `PAQ8PX -8` (`46,695 B`) — target `< 46,695 B` & `>= 7/10` wins at `<= 15 ms`/unit.
     b. `dev_medium_3rival/` (`6.41 MB`, 10 files parallel) vs `ZPAQ -m5` (`704,098 B`) and `7zz-fb273` (`854,636 B`).
     c. `ordinary_folder` (`25.03 MB`, 59 files parallel) vs `ZPAQ -m5` (`4,074,816 B`) and `7zz-fb273` (`4,871,435 B`).
   - **Honesty rule:** Report **raw `proto_a20_isse`** separately from **pre-transform hybrid** (`+ ParamSplit`, `BCJ+RIP`, `CVN3`, `FLAC+LPC6`, `A06+A12 v4`). If `PAQ8PX -8` still beats non-neural `A20-ISSE` on `16 KiB`, state exact delta honestly!
2. **`G7` Pure Multi-Stream DEFLATE Document Archive Ablation (`C03 v3` vs `indep_v3` vs `7zz-fb273`):**
   - Measure real `.xlsx`/`.docx`/`.jar`/`.epub`/`.pdf` collections in `dev_corpus_v1/SB4` + `already_compressed` **WITHOUT** unrelated Go ELF/CSPRNG dilution, reporting **complete archive bytes** (including payloads + tree deltas + traces + framing) and exact `%` vs both `indep_v3` (ablation control!) and `7zz-fb273`!
   - Honestly state whether `C03 v3` clears `G7`'s `>= 5%` full-archive bar on pure multi-stream DEFLATE documents.
