# Prism roadmap

Prism is a [public source preview](README.md). The immediate compression goal is a single deployable encoder that saves bytes and CPU time across independent workloads. The archive, stream and snapshot products have different success criteria. Track them separately.

## Where the evidence points

| Track | What exists | What would change the conclusion |
|---|---|---|
| General streams | [PZS v1](docs/STREAMS.md) provides bounded blocks and CRC32. The [format 1.2 study](lab/RESULTS-1.2.md) records losses against Zstandard. [LZX v3](lab/realworld/LZX.md) is an opt-in alternative. | Measure the default and candidate on the same diverse files. Preserve integrity checks, bounded memory, latency and fallback costs. |
| Time series | [Table v5](lab/realworld/speed/METHOD.md) matched the earlier Prism frames on 24 inputs. Its joint speed wins over Zstandard 3 were all predictions. | Start with the six observed water-level files. Profile parsing, numeric formatting, column reconstruction and LZX separately. Test irregular sampling, missing fields and unrelated providers. |
| High compression | [Rain and tide study](lab/realworld/production/README.md) reproduced large gains over high settings. The control showed that other backends can compress the transformed columns more tightly. | Measure full round trips with alternative backends and identical transforms. Include the cost of selecting a representation. Keep the raw-input and transformed-input comparisons separate. |
| Text and web assets | [Text v4](lab/realworld/text/README.md) reduced total bytes on the development set and lost on the holdout. | Improve per-file results on unrelated sites, languages, unminified and minified assets. Retain the original losses in the report. |
| Images and other bytes | [Raster v6](lab/realworld/nontable/SOURCES.md) improves some raw images. Zstandard 3 encoded all eight test files faster. | Reduce the cost of trying two representations. Test photos, scans, binaries, audio and already compressed files. Publish expansion, time and fallback rates. |
| Archives | [PZM](SPEC.md) can reconstruct supported containers, export TAR or ZIP and partially read direct chunks. | Validate large mixed archives, full restore costs, metadata fidelity and range requests that still require whole-file reconstruction. |
| Revision storage | [Vault](crates/prism-vault/README.md) supports snapshots, chunk reuse, deltas, verification and archive export. | Compare full project histories at equal retention and restore guarantees. Encryption at rest, multi-writer coordination and remote synchronization remain open. |

## How to evaluate a release candidate

1. Freeze the candidate, baselines, complete input manifests and thresholds before opening a new holdout. The published fixtures are now regression tests. Separate provider, format and time period to expose leakage.
2. Establish correctness with the [verification workflow](.github/workflows/verify.yml), byte comparisons in a separate decoder process, compatibility fixtures, malformed inputs and memory limits. Preserve old readers' ability to reject unsupported frames cleanly.
3. Use the [lab protocols](lab/README.md). Include full frame bytes and every transform. Measure encode and decode separately, peak memory, first output latency and throughput. Test equal thread counts first. Compare native libraries and end-to-end CLI performance separately.
4. Report per-file losses and category summaries on ARM64 and x86-64. Report ties and uncertainty. A single large file can reverse aggregate results. A 10× size and encode claim requires at most one tenth the bytes and one tenth the time against the same baseline on the same input.
5. Obtain independent replication before claiming broad superiority. Keep [security review](SECURITY.md), [release preparation](docs/RELEASING.md) and performance evidence separate.

## Adoption work

- Make version detection, upgrade paths and resource limits explicit for each reader. Extend [cross-decoder tests](web/MATRIX.md) where supported. An independent implementation from the written specification is still a milestone.
- Evaluate checkpointed extraction for stateful container formats. [Token Tape](docs/TOKEN-TAPE.md) records earlier experiments. The [v2 proposal](docs/V2-SPEC.md) is a design document.
- Test actual deployment costs with an opt-in pilot and a rollback path. For Vault, use authorized project histories and preserve confidentiality. For streams, measure bandwidth savings alongside CPU, memory and compatibility.

The [previous roadmap](https://github.com/robzilla1738/prism/blob/33335548e5ba56474d783919e542db241191e12b/ROADMAP.md) preserves the earlier phase history. Use the linked measurements above for current comparisons. The [research prompt](docs/RESEARCH-PROMPT.md) gives an AI coding agent a way to pursue these goals.
