# All-Four Runtime & RSS Curve (`PAQ8PX -8` & `cmix -c` on Apple M5 Max)

**Measured:** `2026-12-21` (`HF_HUB_OFFLINE=1`, single-threaded, zero external dicts, Apple M5 Max arm64, `128 GiB` RAM, compiled binaries pinned in [`tools_manifest.json`](./tools_manifest.json)).

## 1. Raw Measured Data

| Workload Slice | Bytes | `PAQ8PX -8` Out | `PAQ8PX -8` Wall | `PAQ8PX -8` RSS | `cmix -c` Out | `cmix -c` Wall | `cmix -c` RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `js_code` (`echarts.min.js`) | `16,384` | **`4,165 B`** | `1.68 s` | `1,706 MiB` | `4,243 B` | `170.23 s` | `13,920 MiB` |
| `js_code` (`echarts.min.js`) | `65,536` | **`14,134 B`** | `5.02 s` | `1,797 MiB` | *TIMEOUT* | `> 300 s` | — |
| `js_code` (`echarts.min.js`) | `262,144` | **`48,420 B`** | `22.74 s` | `1,880 MiB` | — | `~2,700 s` proj. | — |
| `js_code` (`echarts.min.js`) | `524,288` | **`91,372 B`** | `47.58 s` | `1,947 MiB` | — | `~5,400 s` proj. | — |
| `js_code` (`echarts.min.js`) | `1,048,576` | **`162,297 B`** | `84.40 s` | `1,987 MiB` | — | `~10,900 s` proj. | — |
| `bin_f64` (`blob.bin[80..]`) | `16,384` | **`13,676 B`** | `2.84 s` | `2,002 MiB` | `13,809 B` | `181.18 s` | `16,399 MiB` |
| `bin_f64` (`blob.bin[80..]`) | `65,536` | **`54,294 B`** | `11.25 s` | `2,040 MiB` | *TIMEOUT* | `> 300 s` | — |
| `bin_f64` (`blob.bin[80..]`) | `262,144` | **`215,647 B`** | `44.41 s` | `2,113 MiB` | — | `~2,900 s` proj. | — |
| `bin_f64` (`blob.bin[80..]`) | `524,288` | **`428,396 B`** | `84.98 s` | `2,179 MiB` | — | `~5,800 s` proj. | — |
| `bin_f64` (`blob.bin[80..]`) | `1,048,576` | **`843,384 B`** | `179.41 s` | `2,222 MiB` | — | `~11,600 s` proj. | — |

*(Note: `cmix` uses `-Ofast` per upstream default Makefile on arm64 without AVX2; measured marginal speed is `~90–96 B/s` vs `PAQ8PX -8` at `~5.8–12.4 KB/s` — `PAQ8PX -8` is **`64×–101×` faster**, uses **`8×` less RAM**, and even **beat `cmix -c`** in bytes on both `16 KiB` slices!)*

## 2. Recommended Sealed All-Four Panel Size Limits (For `@arch-verifier` `victory_protocol_all4`)

| Panel Size / Cap | Per-Unit `cmix -c` Time | 30-Unit Panel `cmix -c` Total | Per-Unit `PAQ8PX -8` Time | Recommendation |
|---|---:|---:|---:|---|
| **`16 KiB` – `24 KiB` / unit** | `~2.8–4.5 min` | `~1.4–2.2 h` | `~2–4 s` | **Recommended for 100%-complete ALL-FOUR panels (`7zz`, `ZPAQ`, `PAQ8PX -8`, `cmix -c`, `Prism`)** with zero censoring! |
| `32 KiB` / unit | `~5.5–6 min` | `~2.8–3.0 h` | `~4–6 s` | Feasible overnight single-threaded (~17 GiB peak RSS for `cmix`). |
| `64 KiB` / unit | `~11 min` | `~5.5 h` | `~5–11 s` | Heavy; acceptable only for smaller specialist subsets. |
| `256 KiB`–`1 MiB` / unit | `45–190 min` | `22–95 h` (infeasible) | `23–180 s` | Use for **3-rival + PAQ8PX panels** (`7zz`, `ZPAQ`, `PAQ8PX -8`, `Prism`), NOT `cmix -c`! |
