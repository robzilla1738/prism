# Independent Adversarial Verification of Phase 1 Prototypes (`C03`, `C09`, `C01`)

- **Verifier:** `arch-verifier`
- **Date (UTC):** `2026-12-21`
- **Scope:** Independently re-ran `proto_c03_cross_stream_deflate.py`, `proto_c09_ccst.py`, and `proto_c01_latent_relation.py` with `HF_HUB_OFFLINE=1`; audited byte accounting, edge cases, bit-flips, and retuned prior-art/rival controls (`preflate-rs 0.8.0`, `precomp 0.4.7`, `7zz-256m-fb273`, `zpaq -m5`, `bz2 -9`, `paq8px -5`, and `RadixZip`/`PBWT`). Zero edits to `crates/` or `lab/archive/invention/`.

## Executive Verdicts

| Prototype | Exact Round-Trip | Edge / Bit-Flip | Byte Accounting | Verdict vs Strongest Official Controls |
| :--- | :---: | :---: | :--- | :--- |
| **`C09` `[NON-SRCC]`** (CCST) | **PASS** (incl. shifted/CSPRNG) | **1 BUG:** `empty=b""` crashes (`struct.error` 4 B vs 6 B); bit-flip rejected (`CRC mismatch`); `256 KiB` CSPRNG `+2,187 B` (`+0.83%`) | `66 B` hdr+CRC exact (`B=8, tail=0`); `69 B` (`shift3`) | **Real compression win, NARROW novelty delta.** `C09+delta1` beats raw `paq8px -5`, `zpaq -m5`, `7zz-fb273`, `bz2-9`, `xz-9e`, and `plain_transpose_B8`. On aligned `<f8`, fixed reversed `RadixZip`/`PBWT(c0MSB)` edges `C09` by `17–188 B`; on `+3 B` shifted `blob`, `C09`'s entropy-ordered `σ` crushes fixed `PBWT` by **`-47.9 KB` to `-107.5 KB`**. Flag `US 8,010,510 B1` (nominal term ~2028) for counsel. |
| **`C03`** (Cross-stream DEFLATE sim) | **PASS** (`100/100` real + `20/20` synth reproduced byte-exact) | Parser/reserializer PASS on `empty`, `1 B`, `4 KiB` CSPRNG | Verified exact: `16 + 41192 + 6692 + 8 + 0 + 7110 + 6428 = 61,446 B` (note: separate `p_xz`/`a_xz` framing would add ~`8 B`) | **Loses to `precomp 0.4.7` (`preflate v0.3.5`).** `C03` (`61,446 B`, `G=1` = default `θ[0]`, `25.3%` miss rate) beats `preflate-rs(z=22)` (`71,956 B` + `~1.6 KB` zip hdrs) and its own 10-preset controls, **but LOSES by `+6.6–7.2 KB` (`+12–13%`) to `precomp+xz-9e` (`56,476 B`) and `precomp+7zz-fb273` (`54,241 B`)** even with all `8,022 B` raw ZIP headers included! Real `C03` value requires replacing the 10-preset simulator with a `preflate`-class base simulator. |
| **`C01`** (Latent-relation) | **PASS** (`3,654 B` & `13,494 B` reproduced exact) | `empty` (`70 B`, rej) PASS; bit-flip rejected (`Archive CRC mismatch`); neg control rejected | Full bundle (R, templates, col maps, perms, patches, filenames, per-file CRC32) charged inside `3,654 B` | **Strong domain-specific win** (`3,654 B` vs `zpaq-m5` `9,945 B` [`-63.26%`] and `7zz-64m-fb273` `13,239 B` [`-72.40%`]); **0 hits on real `ordinary_folder/`** (7 CSV/JSON files, `no_unique_key`). |

---

## 1. `C09` Detailed Controls

### 1.1 Edge Cases (`proto_c09_ccst.py`)
- **`empty` (`b""`):** **FAIL** — `_order0_encode_exact(b"")` writes 4 B (`<I`), `_order0_decode_exact` reads 6 B (`<IH`) -> `struct.error`.
- `one_byte`: `30 B` (`+29 B`), `accepted=False, B=1`, PASS.
- `seven_bytes`: `44 B` (`+37 B`), `accepted=False, B=1`, PASS.
- `csprng_256k`: `264,331 B` (`+2,187 B`, `+0.83%`), `accepted=False, B=1`, PASS.
- `blob_shift1` (`65,537 B`): `57,577 B` (`-7,960 B`), `accepted=True, B=8`, PASS.
- `blob_shift5` (`65,541 B`): `57,544 B` (`-7,997 B`), `accepted=True, B=8`, PASS.
- Bit-flip: PASS (`ValueError: CRC mismatch`).

### 1.2 Full `hard_single_file/blob.bin` (`2,490,992 B`, zero `.npy` magic)

| Transform (hdr B) | `xz -9e` | `bz2 -9` | `7zz-256m-fb273` | `zpaq -m5` |
| :--- | ---: | ---: | ---: | ---: |
| `raw` (`0 B`) | `2,000,176` | `2,124,079` | `2,003,301` | `1,881,286` |
| `plain_transpose_B8` (`16 B`) | `1,928,716` | `1,999,460` | `1,930,903` | `1,922,076` *(worse!)* |
| `transpose(8)+delta` | `1,925,296` | — | — | — |
| `transpose(8)+xor` | `1,984,508` | — | — | — |
| `f64_sub+transpose(8)` | `1,907,924` | — | — | — |
| **`C09` (blind CCST, `66 B`)** | **`1,836,586`** | **`1,894,938`** | **`1,835,185`** | **`1,845,548`** |
| **`C09 + delta1` (`66 B`)** | **`1,792,522`** | **`1,870,476`** | **`1,790,315`** | **`1,812,830`** |

*(Wait: `C09+delta1` + `7zz-fb273` = **`1,790,315 B`** = **`-90,971 B` / `-4.84%`** below `zpaq -m5`, **`-151,096 B` / `-7.78%`** below `PZS v7` [`1,941,411 B`], **`-212,986 B` / `-10.63%`** below `7zz-fb273`!)*

### 1.3 `paq8px -5` Check on `blob[80:65616]` (`65,536 B`, 8,192 × `<f8`)
*(Full `2.49 MB` `paq8px -5` is already running inside `arch-rivals` `pid 18733`; avoided duplicating CPU.)*

| Transform (hdr B) | `xz -9e` | `paq8px -5` |
| :--- | ---: | ---: |
| `raw` (`0 B`) | `58,688` | `54,309` |
| `transpose8` (`16 B`) | `55,652` | `52,951` |
| `PBWT_rev_c0MSB` (`16 B`) | `54,824` | `52,674` |
| `C09` (blind, `66 B`) | `54,890` | `52,691` |
| **`C09 + delta1` (`66 B`)** | **`54,142`** | **`52,323`** |

### 1.4 `RadixZip`/`PBWT` Killer Controls (`#199`)

| Dataset | Method (hdr B) | `RLE+O0` | `xz -9e` | `delta1+xz -9e` | `7zz-fb273` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `blob.bin` (`B=8`) | `C09` (`66 B`, `σ=[7,6,5,4,2,3,0,1]`) | `1,959,889` | `1,836,586` | `1,792,522` | `1,835,177` |
| | `PBWT_fwd(0..7)_recency` (`16 B`) | `1,936,157` | `1,888,140` | `1,906,668` | `1,888,047` |
| | `PBWT_rev(7..0)_recency` (`16 B`) | `1,959,661` | `1,836,620` | `1,793,432` | `1,835,157` |
| | **`PBWT_rev(7..0)_c0MSB`** (`16 B`) | `1,959,767` | **`1,836,504`** | **`1,792,412`** | **`1,834,989`** |
| `ccst_drift_4096x9` (`B=9`) | `C09` (`72 B`, `σ=[8,2,7,6,0,4,5,3,1]`) | `22,417` | `21,780` | `21,716` | `21,825` |
| | **`PBWT_rev(8..0)_c0MSB`** (`16 B`) | **`22,395`** | **`21,744`** | **`21,692`** | **`21,789`** |
| **`blob_shift3_stress`** (`B=8`) | **`C09` (`69 B`, `σ=[2,1,0,5,4,6,7,3]`)** | `1,977,339` | **`1,852,761`** | **`1,813,485`** | **`1,852,153`** |
| | `PBWT_fwd(0..7)_recency` (`19 B`) | `1,954,210` | `1,900,635` | `1,925,759` | `1,901,100` |
| | `PBWT_rev(7..0)_recency` (`19 B`) | `1,986,876` | `1,901,867` | `1,920,963` | `1,901,023` |
| | `PBWT_fwd(0..7)_c0MSB` (`19 B`) | `1,985,746` | `1,949,803` | `1,976,279` | `1,951,722` |
| | `PBWT_rev(7..0)_c0MSB` (`19 B`) | `2,002,602` | `1,924,203` | `1,953,007` | `1,923,465` |

*Strictly causal prefix-depth ablation on `blob.bin` (exact inverse PASS):* `no_sort` `1,928,266` (`d1`: `1,926,050`), `[7]` `1,836,566` (`d1`: `1,792,494`), `[7,6]` `1,836,534` (`d1`: `1,792,526`), `[7..1]` `1,836,554` (`d1`: `1,792,462`). *(All wins are strictly causal; non-causal sort of col 7+6 drops to `1,629,964 B` but loses row order and is NOT valid.)*

---

## 2. `C03` Head-to-Head vs `preflate-rs 0.8.0` & `precomp 0.4.7`

Exact same `100` real ZIP/OOXML raw DEFLATE streams (`126,192 B`, `skipped={}`), wrapped losslessly (zero re-compression, `zipfile.testzip() == None`) into a `134,214 B` ZIP (`8,022 B` raw ZIP headers -> `~1,608 B` compressed header overhead):

| Method | Total Bytes | Notes |
| :--- | ---: | :--- |
| `raw_streams + xz-9e` (no ZIP hdrs) | `95,176` | Baseline |
| `raw_zip + xz-9e` | `96,784` | `+1,608 B` compressed ZIP header delta |
| `raw_zip + 7zz-fb273` | `96,812` | |
| `preflate-rs(z=0) + xz-9e` | `92,648` | `EXACT=True` |
| `preflate-rs(z=1) + xz-9e` | `95,392` | `EXACT=True` (zstd=1 inside preflate hurts outer LZMA) |
| `preflate-rs(z=22) + xz-9e` | `71,956` | `EXACT=True` (raw `.pfl` = `75,439 B`; minus `~1.6 KB` hdrs ≈ `~70.3 KB`) |
| **`C03` (10-preset, pooled `G=1`, persistent RC)** | **`61,446`** | `EXACT=True` (**100% of `-1,618 B` vs `θ₀+xz-9e` is persistent RC; `G=1` picked default `θ[0]`!**) |
| **`precomp(0.4.7) + xz-9e`** | **`56,476`** | `EXACT=True` (**`raw_pcf = 1,545,636 B`**; `-5,000` to `-6,600 B` BELOW `C03` even WITH ZIP headers!) |
| **`precomp(0.4.7) + 7zz-fb273`** | **`54,241`** | `EXACT=True` (**`-7,205 B` / `-11.73%` BELOW `C03` even WITH ZIP headers!**) |

---

## 3. `C01` Verification
- `cross_format_units_400rows` (`98,719 B`): `C01 = 3,654 B` (`EXACT=PASS`), `zpaq -m5 = 9,945 B` (`C01 -63.26%`), `7zz-64m-fb273 = 13,239 B` (`C01 -72.40%`).
- `cross_format_neg_control_400rows`: `accepted=False` (`no_shared_relation`), `13,494 B`, `EXACT=PASS`.
- `empty` (`{}`): `accepted=False`, `70 B`, `EXACT=PASS`. Bit-flip: PASS (`Archive CRC mismatch`).
- Real `ordinary_folder/` (7 CSV/JSON files, `9.30 MB`): `accepted=False` (`no_unique_key`, 0 real hits).
