"""Validate the raw measurements and regenerate summary.md from one run."""
import csv
from pathlib import Path
from statistics import median
import sys
from typing import NamedTuple

ORDER = ("97c02a8", "current", "zstd:3")


class Result(NamedTuple):
    packed: int
    encode: int
    decode: int


def read_rounds(path, size):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 30:
        raise ValueError(f"{path}: expected three codecs over ten rounds")
    samples = {key: [] for key in ORDER}
    for i, row in enumerate(rows):
        index, position = divmod(i, 3)
        codec = ORDER[(index + position) % 3]
        if int(row["round"]) != index or row["codec"] != codec:
            raise ValueError(f"{path}: invalid rotation at round {index}")
        sample = Result(int(row["output_bytes"]), int(row["encode_ns"]), int(row["decode_ns"]))
        if int(row["input_bytes"]) != size or min(sample) <= 0:
            raise ValueError(f"{path}: invalid measurement at round {index}")
        samples[codec].append(sample)

    medians = {}
    for codec, group in samples.items():
        if len({r.packed for r in group}) != 1:
            raise ValueError(f"{path}: {codec} output length changed")
        medians[codec] = Result(*(median(column) for column in zip(*group[1:])))
    if medians["current"].packed != medians["97c02a8"].packed:
        raise ValueError(f"{path}: Prism output lengths disagree")
    return medians


def read_suite(folder):
    with (folder / "inputs.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r["file"] for r in rows}) != len(rows):
        raise ValueError(f"{folder}: missing or duplicate inputs")
    here = Path(__file__).resolve().parent
    manifest = here.parent / "production/manifest.tsv" if folder.name == "production" else here / "manifest.tsv"
    with manifest.open(newline="") as stream:
        expected = list(csv.DictReader(stream, delimiter="\t"))
    keys = [(r["file"], r["sha256"]) for r in expected]
    if [(r["file"], r["sha256"]) for r in rows] != keys:
        raise ValueError("Inputs differ from the pinned manifest")
    runs = {}
    for i, row in enumerate(rows, start=1):
        size = int(row["bytes"])
        if size <= 0:
            raise ValueError(f"Empty input {row['file']}")
        runs[row["file"]] = (size, read_rounds(folder / f"{i:03}.csv", size))
    return runs


def wins(current, other):
    smaller = current.packed < other.packed
    encode = current.encode < other.encode
    decode = current.decode < other.decode
    ten = 10 * current.packed <= other.packed and 10 * current.encode <= other.encode
    return smaller, encode, decode, encode and decode, smaller and encode, ten


def report(folder):
    runs = read_suite(folder)
    yield f"## {folder.name.capitalize()} ({len(runs)} files)"
    yield ""
    yield "| Baseline | Smaller | Faster encode | Faster decode | Both faster | Smaller + faster encode | Both size and encode ≥10× |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for key in ("97c02a8", "zstd:3"):
        comparisons = [wins(r["current"], r[key]) for _, r in runs.values()]
        counts = " | ".join(str(sum(column)) for column in zip(*comparisons))
        yield f"| {key} | {counts} |"
    yield ""
    yield "| Input | Codec | Bytes | Encode MB/s | Decode MB/s | Size × | Encode × | Decode × |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for name, (size, results) in runs.items():
        current = results["current"]
        for key in ("current", "97c02a8", "zstd:3"):
            r = results[key]
            ratios = "— | — | —" if key == "current" else " | ".join(
                f"{other / new:.3f}" for other, new in zip(r, current)
            )
            enc = size * 1000 / r.encode
            dec = size * 1000 / r.decode
            yield f"| `{name}` | {key} | {r.packed:,} | {enc:.2f} | {dec:.2f} | {ratios} |"
    yield ""


def main(output):
    lines = [
        "# Prism table:6 speed",
        "",
        "Each count is a strict win for current table:6 on one file. The 10× test requires",
        "at most one tenth the bytes and one tenth the median encode time on the same file.",
        "Counts use unrounded values. Both Prism builds must emit identical frames.",
        "",
        "Throughput uses original decimal MB and median time over rounds 1–9, excluding warmup.",
        "Size × divides baseline bytes by current bytes. Encode × and decode × divide current",
        "throughput by baseline throughput. Values above 1 favor current table:6.",
        "",
    ]
    lines.extend(report(output / "production"))
    lines.extend(report(output / "controls"))
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
