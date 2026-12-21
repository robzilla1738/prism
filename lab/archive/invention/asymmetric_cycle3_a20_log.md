# Asymmetric Cycle 3 Addendum — `A20` Pre-Implementation Log (`#275`)

**Timestamp (UTC, before coding `A20`):** `2026-12-21T18:13:42Z`  
**Author:** `arch-inventor` | **Scope:** `/Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/`  
**Parent log preserved untouched:** `asymmetric_cycle3_log.md` (`sha256: 71b1cafef714da5e978baa30e89d5d5e71cdf784d6d06d9dd71bc1345794b8ca`).  
**Zero rival source reads:** `.archive-rivals/` source code has NOT been read.

## Honest Prior-Art Disclosure
- **Context mixing, `StateMap`, `StateTable`, `APM`/`SSE`, `Indirect`, `Match`, `Word`, `Sparse`, `Record` models:** `PAQ8` / `PAQ8PX` (Mahoney, Rhatushnyak), `ZPAQ` (Mahoney, `cfg` config bytecode!), `cmix` (Knoll), `fxcm`/`cmm`/`lpaq`. **Explicit note for `@arch-prior-art`:** `ZPAQ` already lets an archive carry a custom `cfg` ZPAQL model program selecting components, hash sizes, and mixers!
- **Distinction to test for `A20` (`SPP` — Sparse L2-Resident Predictor Program):** Rather than shipping a fixed heavy `PAQ`/`cmix` model stack (`1.7–16 GiB` RAM) or a hand-authored `ZPAQ` `.cfg` file, the slow encoder performs **automated input-specific greedy sparse subset selection + L2-cache-budgeted table sizing (`<= 4 MiB` total working set)** over a fixed catalog of ~32 orthogonal lightweight causal predictors (plus optional `A19-P` `ParamSplit` / `A06` blind stride pre-transform), serializing only a `<= 64 B` program ID vector (`K <= 12` active models, table log2 sizes, learning-rate/SSE flags). **Pre-registered question:** Does automated sparse subset selection + compact `StateTable` + `SSE` + `Multi-Match` + `Indirect` + `Word` + `Record` beat `PAQ8PX -8` (`13,682` / `4,165` / `3,744 B`) and `cmix -c` (`13,811` / `4,243` / `3,999 B`) at **`< 10–30 ms` (`< 4 MiB` RAM)** on `all4_calib_v1`, AND how closely does `A20` clear `ZPAQ`'s prior-art shadow? (Default disposition pending `@arch-prior-art`: likely `ENGINEERING_ONLY` unless automated sparse L2-budgeted synthesis clears a clear delta over fixed-subset/ZPAQ controls!)

## Operational Targets (`#272` exact end-to-end baselines)
- `01_masked_binary.bin` (`16,384 B`): `PAQ8PX -8 = 13,682 B` (`4.50 s`), `cmix -c = 13,811 B` (`169.5 s`), `7zz = 14,861 B` (`17.8 ms`).
- `02_code_file.js` (`16,384 B`): `PAQ8PX -8 = 4,165 B` (`1.28 s`), `cmix -c = 4,243 B` (`134.7 s`), `7zz = 5,933 B` (`13.2 ms`).
- `03_mixed_folder/` (`23,984 B`): `PAQ8PX -8 = 3,744 B` (`2.57 s`), `cmix -c = 3,999 B` (`283.8 s`), `7zz = 6,010 B` (`18.5 ms`), `ZPAQ -m5 = 6,137 B` (`59.8 ms`).

## Controlled Ablations Required
1. **Fixed full-catalog baseline** (all ~28–32 models active) vs **`A20` sparse (`K <= 10..12`, L2-sized)** vs **fixed `ZPAQ -m5`** — reporting exact bytes (charging 100% of `A20`'s `~32–64 B` program header!), exact `dec_ms`, `MB/s`, and peak memory!
2. **Pre-transform ablation** (`none` vs `A19-P ParamSplit` vs `A06` blind stride) on `01_masked_binary.bin`, `02_code_file.js`, `03_mixed_folder/`, `echarts.min.js`.
3. **16-core striped scaling (`A17-Striped`)** on `echarts.min.js` (`1.03 MB`) with and without a `<= 4 KiB` corpus-derived warm-start seed (charged 100%!).
4. **Honest falsification bar:** Report exact gaps to `PAQ8PX -8` / `cmix -c` and `T/T7` without weakening any `G1–G7` gate.
