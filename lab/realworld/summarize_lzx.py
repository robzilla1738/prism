"""Validate complete rounds and report median speeds in decimal MB/s."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(path):
    samples = defaultdict(dict)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = row.pop("codec")
            index = int(row.pop("round"))
            if index in samples[key]:
                raise ValueError(f"Duplicate sample {key} round {index}")
            samples[key][index] = {k: int(v) for k, v in row.items()}
    inputs = {r["input_bytes"] for group in samples.values() for r in group.values()}
    if len(inputs) != 1:
        raise ValueError("Expected one input size per run")
    size = inputs.pop()
    print(f"\n{path.name} ({size:,} bytes)\n")
    print("| Codec | Bytes | Encode MB/s | Decode MB/s |")
    print("|---|---:|---:|---:|")
    for key, group in samples.items():
        if group.keys() != {0, 1, 2, 3}:
            raise ValueError(f"Expected warmup and three rounds for {key}")
        sizes = {r["output_bytes"] for r in group.values()}
        if len(sizes) != 1:
            raise ValueError(f"Output size changed for {key}")
        enc, dec = [
            size * 1000 / median(group[i][metric] for i in (1, 2, 3))
            for metric in ("encode_ns", "decode_ns")
        ]
        print(f"| {key} | {sizes.pop():,} | {enc:,.1f} | {dec:,.1f} |")


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        summarize(Path(filename))
