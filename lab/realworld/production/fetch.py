"""Download or verify the exact benchmark inputs, preserving original bytes."""
import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import ZipFile


def download(url, member):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=180) as response:
                data = response.read()
            break
        except HTTPError as error:
            if error.code < 500 or attempt == 2:
                raise
        except (TimeoutError, ConnectionError, IncompleteRead, URLError):
            if attempt == 2:
                raise
    if member == "-":
        return data
    with ZipFile(BytesIO(data)) as archive:
        return archive.read(member)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--file", help="Run only this manifest entry")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.tsv"))
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    def fetch(row):
        path = output / row["file"]
        if path.parent != output:
            raise ValueError(f"Expected a plain filename, got {row['file']}")
        cached = path.exists()
        data = path.read_bytes() if cached else download(row["url"], row["member"])
        digest = hashlib.sha256(data).hexdigest()
        if digest != row["sha256"]:
            raise ValueError(f"{path}: expected {row['sha256']}, got {digest}")
        if not cached:
            with path.open("xb") as stream:
                stream.write(data)
        print(f"{path.name} {len(data)} bytes verified")

    with args.manifest.open(newline="") as manifest:
        rows = list(csv.DictReader(manifest, delimiter="\t"))
        if args.file:
            rows = [row for row in rows if row["file"] == args.file]
            if len(rows) != 1:
                parser.error("Expected one manifest entry")
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(fetch, rows))


if __name__ == "__main__":
    main()
