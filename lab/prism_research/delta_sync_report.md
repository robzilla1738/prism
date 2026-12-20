# Section 6 Prototype — Receiver-Aware PZS v7 Delta Sync Report

- Generated: `2026-12-20T21:13:42Z`
- Protocol: `Gear CDC (min 1 KiB, avg 4 KiB, max 16 KiB), full 32B SHA-256 HAVE manifest + compressed PLAN + PZS v7:auto NEW chunk stream` (100% of upload `HAVE` hashes, download `PLAN`, framing, and CRC32C checksums charged)

| Scenario | Logical B | Chunk Hit % | Up `HAVE` B | Down `PLAN+DATA` B | Total Wire B | Full `v7:auto` B | Full `zstd:3` B | vs `v7:auto` | vs `zstd:3` | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `v7_src_phase4_to_5` | 1,049,979 | 37.4% | 3,400 | 152,606 | **156,006** | 213,700 | 214,944 | -27.0% | -27.4% | YES |
| `v7_src_phase5_to_6` | 1,128,945 | 70.8% | 4,456 | 86,200 | **90,656** | 228,099 | 229,397 | -60.3% | -60.5% | YES |
| `v7_src_phase6_to_7` | 1,157,321 | 72.2% | 4,712 | 82,691 | **87,403** | 234,009 | 235,327 | -62.6% | -62.9% | YES |
| `repo_crates_docs_p6_to_p7` | 3,673,830 | 88.2% | 20,648 | 159,862 | **180,510** | 884,329 | 882,820 | -79.6% | -79.5% | YES |
| `single_table_v2_p6_to_p7` | 147,256 | 100.0% | 552 | 673 | **1,225** | 30,813 | 30,936 | -96.0% | -96.0% | YES |
| `cold_control_empty_to_p7_v7` | 1,157,321 | 0.0% | 8 | 240,162 | **240,170** | 234,009 | 235,327 | +2.6% | +2.1% | YES |
