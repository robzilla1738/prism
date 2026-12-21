# Asymmetric Cycle 4 Pre-Implementation Log (`#290`)

**Timestamp (UTC, before coding Cycle 4):** `2026-12-21T18:31:11Z`  
**Author:** `arch-inventor` | **Scope:** `/Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/`  
**Novelty Classification:** **`ENGINEERING_ONLY / NO_NOVELTY`** (honest per `#279`, `#281`, `#288`).  
**Zero rival source reads:** `.archive-rivals/` source code has NOT been read. All prior-art disclosures below reflect standard textbook/published literature.

## Honest Prior-Art Disclosure
- **Context Mixing / Indirect Context Modeling / `ISSE` / `APM` / `StateMap`:** Matt Mahoney (`PAQ6`–`PAQ8`, `ZPAQ`), Alexander Rhatushnyak (`PAQ8PX`), Byron Knoll (`cmix`), Jan Ondrus (`PAQ8F`), `kaitz/paq8pxv`.
- **x86-64 Instruction Parsing / Branch & Target Filtering:** `7-Zip` `BCJ`/`BCJ2` (Igor Pavlov), `xz` `x86` filter, `PAQ8` `exeModel` / `x86_64` transform, `RAR` `E8E9`/disasm filters.
- **Word / Record / Columnar Contexts:** `PAQ8PX` `textModel`/`recordModel`/`xmlModel`/`sparseModel`, `PPMd` (Shkarin), `OpenZL` (Meta, Oct 2025).
- **Audio LPC+Rice:** `FLAC` (Josh Coalson 2001).
- **Byte-renormalized Range Coding:** Martin (1979), Schindler (1998).

## Cycle 4 Engineering Hypothesis & Targets (`#290`)
Closing the remaining **`+7,759 B`** gap on `dev_all4_10fam/` (`54,454 B` vs `PAQ8PX -8` `46,695 B`) while driving decode time down to **`<= 6–10 ms` on `16–24 KiB`** (`<= 0.65× T7`) and measuring **`ordinary_folder` (`25.03 MB`, 59 files)** 16-core parallel throughput:
1. **`proto_a20_v2.rs` (`SPP v2`, L2-resident `<= 2–4 MiB`/thread, `#![forbid(unsafe_code)]`, zero external crates):**
   - Replace carry-bit `BinEnc`/`BinDec` with byte-renormalized 32-bit range coder.
   - Replace `Vec<Vec<i16>>` double-indirection with flat cache-aligned `i16` mixer arrays (auto-vectorized NEON on Apple Silicon) and keep tables L2-resident (`<= 2–4 MiB` on `16 KiB`–`256 KiB`!) for instant init (`< 0.2 ms`) and zero page-fault stalls.
   - Add:
     - **Indirect Context Model (`ICM`)** + **2-stage `ISSE` chain** (`o0 -> o1 -> o2 -> o3 -> o4 -> o6`, updating bit-history FSM -> learned logit weight/bias!).
     - **Word/Identifier/CamelCase/Delim models** (`w0`, `w1`, `w1+w0`, `w2+w0`, `w_delim` for JS/JSON/HTML/CSV/Python/French prose).
     - **Indirect Byte Model** (`c1 -> last_byte_after[c1]`, `o2 -> last_byte_after[o2]`).
     - **Enhanced Multi-Slot `MatchModel`** (`h=3,5,7,10`, longest + recent, exact mismatch bit + `log_len` context).
     - **Record / Columnar Context Model** (auto-detected `stride` / `\n` line-pos / CSV `col_idx` + `prev_row[col]`!).
     - **x86-64 Role/Opcode Context + Enhanced `BCJ2`-style `x86` Split** (clean-room length-aware x86-64 prefix/opcode/ModRM/SIB/disp/imm byte classifier + `E8/E9/0F8x/RIP-rel` abs transform + split streams OR opcode-role context inside `SPP v2`!).
     - **Structural Markup/JSON/HTML/SQLite contexts** (tag/attr/indent/quote/brace depth + `page_off` mod `4096` + zero-run state).
     - **2-Stage Logistic Mixer + 2-Stage Interpolated `APM`**, fed by encoder-selected sparse subset (`K <= 16`) per file/block.
   - **Pre-registered falsification / honesty checks:**
     - Report exact bytes AND **fresh-process wall-clock decode ms** (including spawn overhead!) vs `7zz-fb273` (`63,278 B`) and `PAQ8PX -8` (`46,695 B`) on all 10 `dev_all4_10fam` workloads + `03_mixed_folder` solid + `10_mixed_folder` solid.
     - Report exact bytes AND 16-core parallel wall-clock decode ms on `ordinary_folder` (`25.03 MB`, 59 files) vs `ZPAQ -m5` (`4,074,816 B`) & `7zz-fb273` (`4,871,435 B`).
     - Never drop a regression or overstate in-process vs fresh-process time!
2. **`G7` Originality Check (`dev_corpus_v1/sb4_hard_compressed_nested`):**
   - Measure `C03 v3b` (`drop_toofar_in_cands=true`) vs `--ablate no-c03` (`indep` + `7zz`) across real multi-stream OOXML/PDF/JAR/EPUB folders in `SB4`, reporting exact full-archive `%` denominators (`G7`).
