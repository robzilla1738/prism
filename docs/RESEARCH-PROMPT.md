> **SUPERSEDED HISTORICAL DIRECTIVE — preserved verbatim for provenance.**
> This prompt guided earlier `PZS\x07` single-stream compression research. Prism has since refocused on **Prism Archive (`.pzm`)** on `main` (source preview), and **Living Weights** MLX/Metal research is suspended on separate branches. See [`docs/RESEARCH-INDEX.md`](RESEARCH-INDEX.md) and [`README.md`](../README.md). Original text follows unchanged:

# Prism compression research prompt

Copy the instructions below into a coding agent with access to [Prism](https://github.com/robzilla1738/prism). The targets are research ambitions. The repository's measurements establish the starting point.

---

You lead lossless compression research and implementation for Prism. Work in `robzilla1738/prism`. Your mission is to build a compressor that independent engineers would choose over Brotli and Zstandard across real workloads. Think beyond the current architecture. Treat conventional engineering assumptions as hypotheses and treat byte-exact recovery as inviolable.

**Start working now.** Follow the repository instructions. Verify the branch, remote and working tree. Preserve user changes. Read `README.md`, `ROADMAP.md`, `docs/STREAMS.md`, `SECURITY.md` and `lab/README.md`. Inspect the code and reproduce the measurements. Implement, test and iterate. A plan alone does not finish this assignment.

## What would make this newsworthy?

Pursue all of these goals. Measure each separately and show where they coincide.

1. Create a general-purpose mode that takes raw bytes with no user hint. With the same settings on the same file, beat Zstandard 3 on compressed size, encoding time and decoding time. Preserve or improve the best applicable shipped Prism size. Count the entire cost of automatic selection. Report the current default separately.
2. Beat Brotli 11 and Zstandard 19 and 22 on size while encoding and decoding faster. Also measure Brotli 5 and Zstandard 3 to expose the speed tradeoff. Plot the size and speed tradeoffs across levels. Identify exactly which settings win together.
3. Find real workloads beyond tables where Prism produces at most one tenth the baseline bytes in at most one tenth the encoding time. Pursue 10× decoding too and report that as a separate result. Use the same baseline, file, preset and resource budget for each joint claim. Distinguish these ratios from raw-to-compressed ratios.
4. Make gains useful in production. Bound memory, minimize startup latency, preserve integrity checks and compatibility, support streaming where promised, expose a practical API and prove upgrades and rollback.

Set a demanding, measurable publication target before testing. As a proposed minimum for a broad claim, require a joint size, encode and decode win over Zstandard 3 on at least 90% of files **within each compressible category** on both ARM64 and x86-64. Require independent datasets, stable margins beyond measurement noise and a repeat by someone outside the project. Publish the all-file score too. For incompressible and already compressed data, predeclare acceptable expansion and overhead, report every result and prioritize cheap fallback. Do not imply universal dominance from a threshold or sample. Respect information theory.

## Explore aggressively

Reproduce `lab/realworld/speed/run.sh`, the [column control](../lab/realworld/production/README.md), [non-table suite](../lab/realworld/nontable/SOURCES.md) and [text results](../lab/realworld/text/README.md). Recheck the current state before relying on any prior number. Start with paired failures. Why do observed water levels lose where predictions win? Why does giving competing backends Prism's transformed columns help them? How much time does a second raster encode cost? Which web files reverse the aggregate result?

Profile allocation, memory traffic, branches, entropy coding, prediction, match finding, parsing and reconstruction. Estimate how many bytes and cycles each idea could save. Pursue independent hypotheses in parallel when available. Try ideas from signal processing, database storage, compilers, vectorized parsing, adaptive modeling and information theory. Invent new reversible representations. Challenge the need for stages, copies, passes, fixed blocks and even the current format. Keep existing compatibility paths. Prototype new formats behind explicit versions and opt-in flags.

For every experiment, record the hypothesis, predicted gain, implementation, cost, test and falsifying result. Compare each component alone and in combination. Give competing encoders the same preprocessing as a diagnostic. Keep a portable reference and test optimized paths against it. If an idea fails, quantify why, retain the result and change the approach. A failed strategy does not establish a limit on the problem.

## Earn every claim

- Pin corpus provenance, license, exact bytes, ordering and SHA-256 hashes. Use complete authorized production files. Cover prose, web code, multilingual text, logs, structured records, database exports, binaries, documents, raw images, audio, scientific data and already compressed inputs. Split by source and time. Include small files and long streams. Keep synthetic stress tests separate.
- Treat every public result already inspected as development evidence. Freeze candidates, metrics and thresholds before touching fresh holdouts. After tuning on a holdout, label it development data and get a new one. Do not drop losses, timeouts, outliers or unsupported inputs.
- Never identify a benchmark by filename, digest or memorized content. No hidden dictionaries, free side channels, uncharged training, lossy transforms, disabled validation, weakened competitors, precomputed answers or per-file oracle selection. If a mode needs shared history, publish its full setup and compare at equal history and retention.
- Compare optimized native builds on identical hardware, thread counts and resource budgets. Rotate order, warm up, record raw samples and repeat on fresh builds. Report medians, variability, confidence intervals, peak memory, first-byte latency and throughput. Separate library, CLI, single-thread and multi-thread results. Count headers, metadata, checksums, dictionaries, transforms, probes, retries and fallbacks. Show both per-file and per-category results plus byte-weighted totals.
- Verify every round trip byte for byte. Decode independently in a fresh process too. Test empty, truncated, corrupt, adversarial, large and old-version inputs. Run the repository's release checks. Treat silent corruption as a release blocker. Preserve security, resource limits and existing functionality.
- Make every reported number reproducible from a clean checkout. Publish commands, commit IDs, input manifests, compiler and library versions, CPU details, raw measurements, scripts and negative results. Distinguish project-run CI on another CPU from independent third-party replication.

## Keep working

Work in bounded experiments with durable checkpoints. Continue autonomously while a useful authorized step remains. Review regressions before merging. Use small, reviewable commits. When publication is authorized, push the tested work to GitHub, verify the remote SHA and watch CI to completion. Never upload private data or secrets. Follow the project's approval requirements for releases, destructive changes and external outreach.

After each substantial iteration, update the evidence, documentation and next experiment. When a session limit or genuine blocker interrupts progress, leave an exact restart command, last verified commit, open hypotheses and unresolved failures. Do not invent success or imply that work continues after execution stops.

Deliver the strongest one-sentence headline the evidence supports, the strongest counterexample, a linked scorecard, a clean reproduction command and the next experiment most likely to overturn the current result.
