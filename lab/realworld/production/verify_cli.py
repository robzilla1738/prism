"""Check the CLI against the exact inputs and recorded library frame sizes."""
import argparse
import csv
import hashlib
import subprocess
from pathlib import Path

from summary import TABLE, read_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--prism", default="target/release/prism")
    args = parser.parse_args()
    print("file,version,compressed_bytes,frame_sha256")
    with Path(__file__).with_name("manifest.tsv").open(newline="") as index:
        for row in csv.DictReader(index, delimiter="\t"):
            name = row["file"]
            data = (args.cache / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"{name}: input digest mismatch")
            size, results = read_run(args.run / "raw" / f"{name}.rounds.csv")
            frame = subprocess.check_output([args.prism, "compress", "--table"], input=data)
            if size != len(data) or len(frame) != results[TABLE].packed:
                raise ValueError(f"{name}: CLI and benchmark sizes differ")
            restored = subprocess.check_output([args.prism, "decompress"], input=frame)
            if restored != data:
                raise ValueError(f"{name}: CLI round trip failed")
            print(f"{name},{frame[3]},{len(frame)},{hashlib.sha256(frame).hexdigest()}")


if __name__ == "__main__":
    main()
