#!/usr/bin/env python3
"""Download and verify the pinned web benchmark corpus. Usage: fetch_web.py OUT_DIR"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
from urllib.request import urlopen

ASSETS = {
    "bootstrap.bundle.js": ("bs", "dist/js/bootstrap.bundle.js"),
    "bootstrap.bundle.min.js": ("bs", "dist/js/bootstrap.bundle.min.js"),
    "bootstrap.css": ("bs", "dist/css/bootstrap.css"),
    "bootstrap.min.css": ("bs", "dist/css/bootstrap.min.css"),
    "citm_catalog.json": ("sj", "jsonexamples/citm_catalog.json"),
    "three.module.js": ("three", "build/three.module.js"),
    "twitter.json": ("sj", "jsonexamples/twitter.json"),
    "whatwg-html-spec.html": ("wh", "source"),
}


def main(out):
    sources = {}
    hashes = {}
    manifest = Path(__file__).with_name("web_assets_sources.txt")
    for line in manifest.read_text().splitlines():
        fields = line.split()
        if len(fields) == 3:
            key, repo, commit = fields
            slug = repo.split("github.com/")[1][:-4]
            sources[key] = f"https://raw.githubusercontent.com/{slug}/{commit}"
        else:
            digest, path = fields
            hashes[Path(path).name] = digest

    if hashes.keys() != ASSETS.keys():
        raise ValueError("Manifest does not match the web benchmark asset list")
    out.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        key, path = ASSETS[name]
        dest = out / name
        cached = dest.exists()
        if cached:
            data = dest.read_bytes()
        else:
            with urlopen(f"{sources[key]}/{path}", timeout=60) as response:
                data = response.read()
        if sha256(data).hexdigest() != hashes[name]:
            raise ValueError(f"SHA-256 mismatch for {name}")
        if not cached:
            with dest.open("xb") as stream:
                stream.write(data)
        print(f"{name} {len(data)} bytes verified")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, hashes))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
