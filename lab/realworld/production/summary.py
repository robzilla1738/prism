"""Validate the complete production run and write summary.md next to raw/."""
import argparse
import csv
from pathlib import Path
from statistics import median
from typing import NamedTuple

TABLE = "table:6"
BASELINES = ("lzx:6", "br:5", "br:11", "zstd:3", "zstd:19", "zstd:22")


class Result(NamedTuple):
    packed: int
    encode: int
    decode: int


def read_run(path, preset=TABLE):
    samples = {codec: {} for codec in (preset, *BASELINES)}
    inputs = set()
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            codec = row["codec"]
            index = int(row["round"])
            if codec not in samples or index in samples[codec]:
                raise ValueError(f"{path}: unexpected or duplicate {codec} round {index}")
            size = int(row["input_bytes"])
            result = Result(int(row["output_bytes"]), int(row["encode_ns"]), int(row["decode_ns"]))
            if size <= 0 or min(result) <= 0:
                raise ValueError(f"{path}: nonpositive size or time")
            inputs.add(size)
            samples[codec][index] = result
    if len(inputs) != 1:
        raise ValueError(f"{path}: expected one input size")

    results = {}
    for codec, rounds in samples.items():
        if rounds.keys() != {0, 1, 2, 3}:
            raise ValueError(f"{path}: expected warmup and three measurements for {codec}")
        if len({r.packed for r in rounds.values()}) != 1:
            raise ValueError(f"{path}: inconsistent output sizes for {codec}")
        results[codec] = Result(
            rounds[0].packed,
            median(rounds[i].encode for i in (1, 2, 3)),
            median(rounds[i].decode for i in (1, 2, 3)),
        )
    return inputs.pop(), results


def wins(table, baseline):
    smaller = table.packed < baseline.packed
    faster = table.encode < baseline.encode
    both_ten = 10 * table.packed <= baseline.packed and 10 * table.encode <= baseline.encode
    return (
        smaller,
        faster,
        table.decode < baseline.decode,
        smaller and faster,
        both_ten,
        both_ten and 10 * table.decode <= baseline.decode,
    )


def report(runs, preset=TABLE):
    yield f"# Prism {preset} on public data"
    yield ""
    yield f"One row per baseline counts files where {preset} wins. Files from the same provider can share a schema."
    yield "Both means smaller and faster to encode on the same file. Both 10× requires at most one tenth"
    yield "the bytes and one tenth the median encode time. All 10× also requires one tenth the median decode time."
    yield "Counts use unrounded values. Ties at 1× are excluded."
    yield ""
    yield "| Baseline | Files | Smaller | Faster encode | Faster decode | Both | Both 10× | All 10× |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for codec in BASELINES:
        comparisons = [wins(r[preset], r[codec]) for _, r in runs.values()]
        counts = " | ".join(str(sum(column)) for column in zip(*comparisons))
        yield f"| {codec} | {len(runs)} | {counts} |"
    yield ""
    high = ("br:11", "zstd:19", "zstd:22")
    yield "## Simultaneous comparisons"
    yield ""
    yield "Each ratio is the least favorable one for Prism across Brotli 11 and Zstandard 19 and 22."
    yield "For example, size uses the smallest baseline output and encode uses the fastest baseline encoder."
    yield "The totals count files that pass against every one of these presets."
    yield ""
    yield "| Input | Prism bytes | Size × | Encode × | Decode × | Both | Both 10× |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    passed = ten = 0
    for name, (_, results) in runs.items():
        table = results[preset]
        best = Result(*(min(results[c][i] for c in high) for i in range(3)))
        both, both_ten, _ = wins(table, best)[3:]
        passed += both
        ten += both_ten
        ratios = " | ".join(f"{b / t:.3f}" for b, t in zip(best, table))
        checks = " | ".join("yes" if ok else "no" for ok in (both, both_ten))
        yield f"| `{name}` | {table.packed:,} | {ratios} | {checks} |"
    yield f"| Total | | | | | {passed}/{len(runs)} | {ten}/{len(runs)} |"
    yield ""
    yield "## Per file"
    yield ""
    yield "Speeds use original decimal MB divided by median seconds over rounds 1–3. Round 0 is warmup."
    yield f"Size × divides baseline output bytes by {preset} bytes. Speed × divides {preset} throughput by"
    yield f"baseline throughput. Values above 1 favor {preset}. Ratios are rounded for display."
    for name, (size, results) in runs.items():
        yield ""
        yield f"### `{name}` ({size:,} bytes)"
        yield ""
        yield "| Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × | Both 10× | All 10× |"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        table = results[preset]
        for codec, row in results.items():
            enc = size * 1000 / row.encode
            dec = size * 1000 / row.decode
            metrics = f"| {codec} | {row.packed:,} | {enc:.2f} | {dec:.2f} |"
            if codec == preset:
                yield f"{metrics} — | — | — | — | — |"
                continue
            ratios = " | ".join(f"{b / t:.3f}" for b, t in zip(row, table))
            checks = " | ".join("yes" if ok else "no" for ok in wins(table, row)[-2:])
            yield f"{metrics} {ratios} | {checks} |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--file", help="Run only this manifest entry")
    parser.add_argument("--preset", choices=(TABLE, "raster:6"), default=TABLE)
    args = parser.parse_args()
    output = args.output
    index = output / "manifest.tsv"
    if not index.exists():
        index = Path(__file__).with_name("manifest.tsv")
    with index.open(newline="") as manifest:
        names = [row["file"] for row in csv.DictReader(manifest, delimiter="\t")]
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected a nonempty manifest with unique filenames")
    if args.file:
        if args.file not in names:
            parser.error("Unknown file")
        names = [args.file]
    runs = {name: read_run(output / "raw" / f"{name}.rounds.csv", args.preset) for name in names}
    summary = output / "summary.md"
    summary.write_text("\n".join(report(runs, args.preset)) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
