"""Hash and benchmark the same bytes. Each file gets a fresh process."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys


def run_suite(binary, output, files):
    with (output / "inputs.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["file", "sha256", "bytes"])
        for index, (path, expected) in enumerate(files, start=1):
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if not data or digest != expected:
                raise ValueError(f"Empty or changed input {path}")
            print(f"Measuring {path}", flush=True)
            result = subprocess.run([binary], input=data, stdout=subprocess.PIPE, check=True)
            (output / f"{index:03}.csv").write_bytes(result.stdout)
            writer.writerow([path.name, digest, len(data)])


if __name__ == "__main__":
    binary, destination, cache, controls = sys.argv[1:]
    output = Path(destination)
    here = Path(__file__).resolve().parent
    for suite, folder, manifest in [
        ("production", cache, here.parent / "production/manifest.tsv"),
        ("controls", controls, here / "manifest.tsv"),
    ]:
        with manifest.open(newline="") as stream:
            files = [(Path(folder) / r["file"], r["sha256"]) for r in csv.DictReader(stream, delimiter="\t")]
        (output / suite).mkdir(exist_ok=True)
        run_suite(binary, output / suite, files)
