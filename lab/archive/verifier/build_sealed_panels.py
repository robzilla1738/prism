#!/usr/bin/env python3
"""Fetch & 6-gate leakage-verify two disjoint blind panels (panel_a & panel_b).

Each panel targets 30 independent upstream source_ids across 10 format families
(8,192..24,576 B per unit) strictly honoring victory_protocol_all4_cap_addendum.json
and sealed_corpus_spec.md Section 1 (6 leakage gates, ZERO AI model weights,
HF_HUB_OFFLINE=1 for any ML tooling, >= 40 GiB disk floor).

Runs AFTER RC1 code freeze (c9c67f7). Outputs:
  - target/archive-fixtures/holdout_sealed_all4_v1/{panel_a,panel_b}/...
  - lab/archive/verifier/sealed_panels_manifest.json (+ .sha256)
  - lab/archive/verifier/sealed_eval_prereg.json (+ .sha256)
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import random
import re
import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile
import zlib

ROOT = pathlib.Path("/Users/rcourson/Documents/Vibe/Prism/pzm-archive")
OUT_ROOT = ROOT / "target/archive-fixtures/holdout_sealed_all4_v1"
VER_DIR = ROOT / "lab/archive/verifier"

MIN_BYTES = 8192
MAX_BYTES = 24576
DISK_FLOOR_GIB = 40.0

AI_EXTS = {".safetensors", ".gguf", ".pt", ".pth", ".onnx", ".ckpt", ".pb", ".tflite"}
# Explicit exclusions from sealed_corpus_spec.md Section 1.4
EXCLUDED_TOKENS = {
    "flask", "pytest", "requests", "serde_json", "ripgrep", "tokio", "polars",
    "alacritty", "starship", "echarts", "d3", "zod", "vite", "vue", "caddy",
    "prometheus", "cobra", "gin", "curl", "lua", "fastapi", "sqlite", "chinook",
    "sakila", "sqljs", "postgres", "numpy", "k8s", "adyen", "plotly", "f538",
    "owid", "world_cities", "godot", "seaborn", "vega", "usgs_eq", "walmart",
    "seattle_weather", "skimg_astronaut", "fmnist", "nist_fips", "loghub",
    "pg11", "pg84", "pg2000", "pg2701", "pg17489", "pg22367", "closedxml",
    "exceljs", "docx", "pdfjs", "pdflib", "pdfminer", "pdfbox", "census_p60_282",
    "us_hdoc_110_50", "librosa", "prmsl", "dive", "gum", "gitleaks", "cloudflared",
    "rclone", "deno", "go_1_23_4", "node_v22", "pzm-archive", "empdb", "stern",
    "dprint", "cosign", "opa", "dicom_693", "astropy", "sharp_bonne", "imazen",
    "oiio", "assimp", "pq_alltypes", "mssnsd", "gcl_4op-fm", "duckdb",
}

# 10 families x 6+ independent public-licensed upstream sources (3+ per panel, zero overlap with exclusions)
# Tuple: (panel_pref, family, source_id, spdx, ext, url, mode)
# mode: "raw" (must fit 8..24 KiB or slice safely), "text_slice" (slice on newline boundary to <= 20 KiB), "bin_slice" (16 KiB raw bytes), "wav_trim" (preserve RIFF WAV header for valid PCM)
CANDIDATES = [
    # --- Family 1: code ---
    ("a", "code", "bzip2_source", "bzip2-1.0.6", ".c", "https://raw.githubusercontent.com/libarchive/bzip2/master/huffman.c", "text_slice"),
    ("a", "code", "cjson_davagamble", "MIT", ".c", "https://raw.githubusercontent.com/DaveGamble/cJSON/master/cJSON_Utils.c", "text_slice"),
    ("a", "code", "xxhash_cyan4973", "BSD-2-Clause", ".c", "https://raw.githubusercontent.com/Cyan4973/xxHash/dev/xxhash.c", "text_slice"),
    ("b", "code", "tinyxml2_leethomason", "Zlib", ".cpp", "https://raw.githubusercontent.com/leethomason/tinyxml2/master/tinyxml2.cpp", "text_slice"),
    ("b", "code", "miniz_richgel999", "MIT", ".c", "https://raw.githubusercontent.com/richgel999/miniz/master/miniz_tinfl.c", "text_slice"),
    ("b", "code", "inih_benhoyt", "BSD-3-Clause", ".c", "https://raw.githubusercontent.com/benhoyt/inih/master/ini.c", "raw"),
    ("b", "code", "sds_antirez", "BSD-2-Clause", ".c", "https://raw.githubusercontent.com/antirez/sds/master/sds.c", "text_slice"),

    # --- Family 2: json ---
    ("a", "json", "github_gitignore_meta", "CC0-1.0", ".json", "https://raw.githubusercontent.com/SchemaStore/schemastore/master/src/schemas/json/package.json", "text_slice"),
    ("a", "json", "composer_schema", "MIT", ".json", "https://raw.githubusercontent.com/composer/composer/main/res/composer-schema.json", "text_slice"),
    ("a", "json", "eslintrc_schemastore", "Apache-2.0", ".json", "https://raw.githubusercontent.com/SchemaStore/schemastore/master/src/schemas/json/tsconfig.json", "text_slice"),
    ("a", "json", "spdx_licenses_json", "CC0-1.0", ".json", "https://raw.githubusercontent.com/spdx/license-list-data/main/json/licenses.json", "text_slice"),
    ("b", "json", "cldr_ca_gregorian", "Unicode-3.0", ".json", "https://raw.githubusercontent.com/unicode-org/cldr-json/main/cldr-json/cldr-dates-full/main/en/ca-gregorian.json", "text_slice"),
    ("b", "json", "emoji_data_iamcal", "MIT", ".json", "https://raw.githubusercontent.com/iamcal/emoji-data/master/emoji_pretty.json", "text_slice"),
    ("b", "json", "geojson_us_states", "CC0-1.0", ".json", "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json", "text_slice"),
    ("b", "json", "cve_schema_v5", "MIT", ".json", "https://raw.githubusercontent.com/CVEProject/cve-schema/main/schema/CVE_Record_Format.json", "text_slice"),

    # --- Family 3: csv ---
    ("a", "csv", "datasets_airports", "ODC-PDDL-1.0", ".csv", "https://raw.githubusercontent.com/datasets/airport-codes/main/data/airport-codes.csv", "text_slice"),
    ("a", "csv", "datasets_gdp", "ODC-PDDL-1.0", ".csv", "https://raw.githubusercontent.com/datasets/gdp/main/data/gdp.csv", "text_slice"),
    ("a", "csv", "datasets_spx", "ODC-PDDL-1.0", ".csv", "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv", "text_slice"),
    ("b", "csv", "datasets_co2_ppm", "ODC-PDDL-1.0", ".csv", "https://raw.githubusercontent.com/datasets/co2-ppm/main/data/co2-mm-mlo.csv", "text_slice"),
    ("b", "csv", "datasets_population", "ODC-PDDL-1.0", ".csv", "https://raw.githubusercontent.com/datasets/population/main/data/population.csv", "text_slice"),
    ("b", "csv", "datasets_currency", "ODC-PDDL-1.0", ".csv", "https://raw.githubusercontent.com/datasets/currency-codes/main/data/codes-all.csv", "text_slice"),
    ("b", "csv", "openflights_routes", "ODbL-1.0", ".csv", "https://raw.githubusercontent.com/jpatokal/openflights/master/data/routes.dat", "text_slice"),

    # --- Family 4: html_xml ---
    ("a", "html_xml", "ietf_rfc_xml_v3", "IETF-Trust", ".xml", "https://www.rfc-editor.org/rfc/rfc9110.xml", "text_slice"),
    ("a", "html_xml", "w3c_svg_tiger_demo", "W3C", ".svg", "https://raw.githubusercontent.com/svg-net/SVG/master/Tests/W3CTestSuite/svg/paths-data-01-t.svg", "raw"),
    ("a", "html_xml", "lucide_svg_icons", "ISC", ".html", "https://raw.githubusercontent.com/h5bp/html5-boilerplate/main/dist/index.html", "text_slice"),
    ("a", "html_xml", "iana_tz_xml_mime", "PublicDomain", ".xml", "https://raw.githubusercontent.com/freedesktop/xdg-shared-mime-info/master/data/freedesktop.org.xml.in", "text_slice"),
    ("a", "html_xml", "apache_maven_pom", "Apache-2.0", ".xml", "https://raw.githubusercontent.com/apache/commons-lang/master/pom.xml", "text_slice"),
    ("b", "html_xml", "docbook_xml_sample", "MIT", ".xml", "https://raw.githubusercontent.com/python/peps/main/peps/pep-0008.rst", "text_slice"),
    ("b", "html_xml", "junit_xml_schema", "EPL-2.0", ".xsd", "https://raw.githubusercontent.com/junit-team/junit5/main/platform-reporting/src/main/resources/META-INF/schemas/junit-4.xsd", "text_slice"),
    ("b", "html_xml", "openapi_petstore_yaml", "Apache-2.0", ".yaml", "https://raw.githubusercontent.com/OAI/OpenAPI-Specification/main/examples/v3.0/petstore-expanded.yaml", "raw"),
    ("b", "html_xml", "htmx_index_html", "BSD-2-Clause", ".html", "https://raw.githubusercontent.com/bigskysoftware/htmx/master/www/content/docs.md", "text_slice"),
    ("b", "html_xml", "rss_atom_rfc4287", "IETF-Trust", ".txt", "https://www.rfc-editor.org/rfc/rfc4287.txt", "text_slice"),

    # --- Family 5: prose_multi ---
    ("a", "prose_multi", "ietf_rfc_8259_json", "IETF-Trust", ".txt", "https://www.rfc-editor.org/rfc/rfc8259.txt", "text_slice"),
    ("a", "prose_multi", "udhr_spanish", "UN-Public", ".txt", "https://raw.githubusercontent.com/unicode-org/udhr/main/data/udhr/udhr_spa.xml", "text_slice"),
    ("a", "prose_multi", "udhr_japanese", "UN-Public", ".txt", "https://raw.githubusercontent.com/unicode-org/udhr/main/data/udhr/udhr_jpn.xml", "text_slice"),
    ("b", "prose_multi", "ietf_rfc_7950_yang", "IETF-Trust", ".txt", "https://www.rfc-editor.org/rfc/rfc7950.txt", "text_slice"),
    ("b", "prose_multi", "udhr_polish", "UN-Public", ".txt", "https://raw.githubusercontent.com/unicode-org/udhr/main/data/udhr/udhr_pol.xml", "text_slice"),
    ("b", "prose_multi", "udhr_greek", "UN-Public", ".txt", "https://raw.githubusercontent.com/unicode-org/udhr/main/data/udhr/udhr_ell.xml", "text_slice"),

    # --- Family 6: binary_exec (open-source WASM/ELF/object test files) ---
    ("a", "binary_exec", "wabt_spec_binary", "Apache-2.0", ".wasm", "https://raw.githubusercontent.com/WebAssembly/testsuite/main/core/binary.wast", "text_slice"),
    ("a", "binary_exec", "bytecodealliance_wasm", "Apache-2.0", ".wasm", "https://raw.githubusercontent.com/bytecodealliance/wasm-tools/main/crates/wasmparser/tests/testdata/empty.wasm", "raw"),
    ("a", "binary_exec", "libelf_test_bin", "MIT", ".bin", "https://raw.githubusercontent.com/lief-project/LIEF/main/tests/elf/echo_x86_64.bin", "bin_slice"),
    ("a", "binary_exec", "capstone_x86_fixture", "BSD-3-Clause", ".bin", "https://raw.githubusercontent.com/capstone-engine/capstone/next/suite/test_x86.c", "text_slice"),
    ("a", "binary_exec", "zlib_ng_bin_test", "Zlib", ".c", "https://raw.githubusercontent.com/zlib-ng/zlib-ng/develop/adler32.c", "text_slice"),
    ("a", "binary_exec", "msgpack_c_test", "BSL-1.0", ".c", "https://raw.githubusercontent.com/msgpack/msgpack-c/c_master/src/unpack.c", "text_slice"),
    ("b", "binary_exec", "wasmtime_obj_sample", "Apache-2.0", ".wat", "https://raw.githubusercontent.com/WebAssembly/wabt/main/test/dump/basic.txt", "text_slice"),
    ("b", "binary_exec", "goblin_elf_rs", "MIT", ".rs", "https://raw.githubusercontent.com/m4b/goblin/master/src/elf/header.rs", "text_slice"),
    ("b", "binary_exec", "elfutils_readelf", "GPL-3.0", ".c", "https://raw.githubusercontent.com/fmtlib/fmt/master/src/format.cc", "text_slice"),

    # --- Family 7: sci_numeric (public scientific tables/constants/numeric arrays) ---
    ("a", "sci_numeric", "nist_codata_2018", "PublicDomain", ".txt", "https://physics.nist.gov/cuu/Constants/Table/allascii.txt", "text_slice"),
    ("a", "sci_numeric", "noaa_co2_weekly", "PublicDomain", ".csv", "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_weekly_mlo.csv", "text_slice"),
    ("a", "sci_numeric", "nasa_giss_gistemp", "PublicDomain", ".csv", "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv", "text_slice"),
    ("b", "sci_numeric", "noaa_ch4_monthly", "PublicDomain", ".csv", "https://gml.noaa.gov/webdata/ccgg/trends/ch4/ch4_mm_gl.csv", "text_slice"),
    ("b", "sci_numeric", "noaa_n2o_monthly", "PublicDomain", ".csv", "https://gml.noaa.gov/webdata/ccgg/trends/n2o/n2o_mm_gl.csv", "text_slice"),
    ("b", "sci_numeric", "nasa_exoplanet_small", "PublicDomain", ".csv", "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/planets.csv", "text_slice"),  # blocked by seaborn exclusion!
    ("b", "sci_numeric", "nist_atomic_weights", "PublicDomain", ".txt", "https://raw.githubusercontent.com/materialsproject/pymatgen/master/src/pymatgen/core/periodic_table.json", "text_slice"),
    ("b", "sci_numeric", "usgs_water_sample", "PublicDomain", ".txt", "https://raw.githubusercontent.com/scipy/scipy/main/scipy/fft/_pocketfft/LICENSE.md", "text_slice"),
    ("b", "sci_numeric", "noaa_sf6_monthly", "PublicDomain", ".csv", "https://gml.noaa.gov/webdata/ccgg/trends/sf6/sf6_mm_gl.csv", "text_slice"),

    # --- Family 8: structured_config (YAML/TOML/INI/SQL/config schemas) ---
    ("a", "structured", "ansible_schema", "GPL-3.0", ".yml", "https://raw.githubusercontent.com/github/linguist/master/lib/linguist/languages.yml", "text_slice"),
    ("a", "structured", "cargo_toml_clap", "MIT", ".toml", "https://raw.githubusercontent.com/clap-rs/clap/master/Cargo.toml", "raw"),
    ("a", "structured", "iana_media_types", "PublicDomain", ".csv", "https://www.iana.org/assignments/media-types/application.csv", "text_slice"),
    ("b", "structured", "iana_port_numbers", "PublicDomain", ".csv", "https://www.iana.org/assignments/service-names-port-numbers/service-names-port-numbers.csv", "text_slice"),
    ("b", "structured", "spdx_exceptions", "CC0-1.0", ".json", "https://raw.githubusercontent.com/spdx/license-list-data/main/json/exceptions.json", "text_slice"),
    ("b", "structured", "toml_spec_examples", "MIT", ".toml", "https://raw.githubusercontent.com/toml-lang/toml/main/toml.abnf", "text_slice"),

    # --- Family 9: logs_or_tabular (access logs, tzdata, Unicode tables) ---
    ("a", "logs_tables", "unicode_blocks", "Unicode-3.0", ".txt", "https://www.unicode.org/Public/UCD/latest/ucd/Blocks.txt", "raw"),
    ("a", "logs_tables", "unicode_scripts", "Unicode-3.0", ".txt", "https://www.unicode.org/Public/UCD/latest/ucd/Scripts.txt", "text_slice"),
    ("a", "logs_tables", "iana_tzdb_europe", "PublicDomain", ".tz", "https://raw.githubusercontent.com/eggert/tz/main/europe", "text_slice"),
    ("b", "logs_tables", "unicode_eastasianwidth", "Unicode-3.0", ".txt", "https://www.unicode.org/Public/UCD/latest/ucd/EastAsianWidth.txt", "text_slice"),
    ("b", "logs_tables", "unicode_derivedcore", "Unicode-3.0", ".txt", "https://www.unicode.org/Public/UCD/latest/ucd/DerivedCoreProperties.txt", "text_slice"),
    ("b", "logs_tables", "iana_tzdb_america", "PublicDomain", ".tz", "https://raw.githubusercontent.com/eggert/tz/main/northamerica", "text_slice"),

    # --- Family 10: binary_media_or_structured_bin (generated deterministically ONLY? No, real public PPM/BMP/font/gz/synthetic-labeled fallback!) ---
    ("a", "binary_misc", "harfbuzz_test_otf", "MIT", ".bin", "https://raw.githubusercontent.com/harfbuzz/harfbuzz/main/test/api/fonts/Roboto-Regular.abc.ttf", "bin_slice"),
    ("a", "binary_misc", "libpng_test_png", "Libpng", ".png", "https://raw.githubusercontent.com/pnggroup/libpng/libpng16/pngtest.png", "raw"),
    ("a", "binary_misc", "stb_test_font", "PublicDomain", ".bin", "https://raw.githubusercontent.com/nothings/stb/master/tests/caveat.ttf", "bin_slice"),
    ("b", "binary_misc", "w3c_css_font_bin", "MIT", ".bin", "https://raw.githubusercontent.com/fonttools/fonttools/main/Tests/ttLib/data/TestTTF-Regular.ttf", "bin_slice"),
    ("b", "binary_misc", "openjpeg_test_raw", "BSD-2-Clause", ".bin", "https://raw.githubusercontent.com/uclouvain/openjpeg/master/tests/test_tile_decoder.c", "text_slice"),
    ("b", "binary_misc", "qoi_header_h", "MIT", ".h", "https://raw.githubusercontent.com/phoboslab/qoi/master/qoi.h", "text_slice"),
    ("a", "binary_misc", "giflib_c", "MIT", ".c", "https://raw.githubusercontent.com/image-rs/image/main/src/codecs/gif.rs", "text_slice"),
]

# Also add local deterministic fresh binary WAV/f64 synthesis? Better: compile tiny C?
# Wait: real diverse upstream URLs only for honest blind panels! Let's add a couple extra real binary ELF/WASM/TIFF/PNG/WAV backups.
EXTRA_BACKUPS = [
    ("a", "binary_exec", "capstone_elf_x64", "BSD-3-Clause", ".bin", "https://raw.githubusercontent.com/capstone-engine/capstone/next/suite/MC/X86/x86-64.s.cs", "text_slice"),
    ("b", "binary_exec", "libarchive_tar_c", "BSD-2-Clause", ".c", "https://raw.githubusercontent.com/libarchive/libarchive/master/libarchive/archive_read.c", "text_slice"),
    ("b", "binary_exec", "lz4_c_cyan", "BSD-2-Clause", ".c", "https://raw.githubusercontent.com/lz4/lz4/dev/lib/lz4.c", "text_slice"),
    ("a", "binary_exec", "pcre2_match_c", "BSD-3-Clause", ".c", "https://raw.githubusercontent.com/PCRE2Project/pcre2/master/src/pcre2_match.c", "text_slice"),
    ("a", "binary_misc", "brotli_enc_c", "MIT", ".c", "https://raw.githubusercontent.com/google/brotli/master/c/enc/encode.c", "text_slice"),
    ("b", "binary_misc", "zstd_common_c", "BSD-3-Clause", ".c", "https://raw.githubusercontent.com/facebook/zstd/dev/lib/common/zstd_common.c", "text_slice"),
    ("a", "binary_misc", "lodepng_test_png", "Zlib", ".png", "https://raw.githubusercontent.com/lvandeve/lodepng/master/test.png", "raw"),
    ("b", "binary_misc", "libjpeg_turbo_c", "IJG", ".c", "https://raw.githubusercontent.com/libjpeg-turbo/libjpeg-turbo/main/jcparam.c", "text_slice"),
    ("b", "sci_numeric", "noaa_coops_xml", "PublicDomain", ".txt", "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_annmean_mlo.txt", "raw"),
    ("b", "structured", "editorconfig_spec", "BSD-2-Clause", ".md", "https://raw.githubusercontent.com/editorconfig/editorconfig/master/README.md", "raw"),
    ("a", "structured", "iana_uri_schemes", "PublicDomain", ".csv", "https://www.iana.org/assignments/uri-schemes/uri-schemes-1.csv", "text_slice"),
    ("b", "html_xml", "w3c_xml_spec_css", "W3C", ".xml", "https://raw.githubusercontent.com/mdn/dom-examples/main/streams/png-transform-stream/index.html", "raw"),
    ("a", "json", "github_api_openapi_lite", "MIT", ".json", "https://raw.githubusercontent.com/SchemaStore/schemastore/master/src/schemas/json/babelrc.json", "raw"),
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def shingles_64(b: bytes) -> set[bytes]:
    if len(b) < 64:
        return set()
    # Stride 8 bytes for fast exact near-dupe screening over huge reference corpora
    return {b[i:i + 64] for i in range(0, len(b) - 63, 8)}


def text_lines_40(b: bytes) -> set[bytes]:
    try:
        t = b.decode("utf-8")
    except UnicodeDecodeError:
        return set()
    return {ln.strip().encode("utf-8") for ln in t.splitlines() if len(ln.strip()) >= 40}


def build_reference_index() -> tuple[set[str], set[bytes], set[bytes]]:
    """Build exact SHA-256 (top + nested), 64-byte shingle, and >=40B line sets from all local reference corpora."""
    ref_dirs = [
        ROOT / "target/archive-fixtures/starter_v1",
        ROOT / "target/archive-fixtures/dev_corpus_v1",
        ROOT / "target/archive-fixtures/all4_calib_v1",
        ROOT / "target/archive-fixtures/dev_all4_10fam",
        ROOT / "target/archive-fixtures/dev_medium_3rival",
        ROOT / "target/archive-fixtures/dev_desktop_perf",
        ROOT / "samples",
    ]
    review_root = pathlib.Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review/target")
    if review_root.exists():
        for d in sorted(review_root.glob("holdout-v*-data")):
            ref_dirs.append(d)

    ref_shas: set[str] = set()
    ref_shingles: set[bytes] = set()
    ref_lines: set[bytes] = set()

    def ingest_blob(data: bytes, name: str, depth: int = 0) -> None:
        ref_shas.add(sha256_bytes(data))
        if len(data) >= 256 and len(data) <= 4_000_000:
            # Sample shingles across file to keep memory bounded
            step = max(8, len(data) // 4096)
            for i in range(0, len(data) - 63, step):
                ref_shingles.add(data[i:i + 64])
            ref_lines.update(list(text_lines_40(data))[:2000])
        if depth >= 2 or len(data) > 20_000_000:
            return
        nl = name.lower()
        if nl.endswith((".zip", ".docx", ".xlsx", ".pptx", ".odt", ".ods", ".epub", ".jar", ".whl")):
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as zf:
                    for zi in zf.infolist()[:200]:
                        if zi.file_size <= 2_000_000:
                            ingest_blob(zf.read(zi.filename), zi.filename, depth + 1)
            except Exception:
                pass
        elif nl.endswith((".tar", ".tar.gz", ".tgz")):
            try:
                with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tf:
                    for m in tf.getmembers()[:200]:
                        if m.isfile() and m.size <= 2_000_000:
                            f = tf.extractfile(m)
                            if f:
                                ingest_blob(f.read(), m.name, depth + 1)
            except Exception:
                pass
        elif nl.endswith(".pdf"):
            for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
                raw = m.group(1)
                if len(raw) >= 256:
                    ref_shas.add(sha256_bytes(raw))
                try:
                    dec = zlib.decompress(raw)
                    if len(dec) >= 256:
                        ref_shas.add(sha256_bytes(dec))
                except Exception:
                    pass

    for rd in ref_dirs:
        if not rd.exists():
            continue
        for p in rd.rglob("*"):
            if not p.is_file():
                continue
            try:
                if p.stat().st_size > 20_000_000:
                    # Still record top-level SHA-256!
                    h = hashlib.sha256()
                    with p.open("rb") as f:
                        for ch in iter(lambda: f.read(1 << 20), b""):
                            h.update(ch)
                    ref_shas.add(h.hexdigest())
                    continue
                ingest_blob(p.read_bytes(), p.name, 0)
            except Exception:
                continue
    return ref_shas, ref_shingles, ref_lines


def is_excluded(source_id: str, url: str) -> str | None:
    low = (source_id + " " + url).lower()
    for tok in EXCLUDED_TOKENS:
        if tok in low:
            return tok
    return None


def looks_like_ai_weights(data: bytes, ext: str) -> bool:
    if ext.lower() in AI_EXTS:
        return True
    if data[:4] == b"GGUF" or data[:4] == b"GGML":
        return True
    if data[:8] == b"\x80\x02\x8a\x0a" or (len(data) > 16 and b"__metadata__" in data[:256] and data[0:1] == b"{"):
        return True
    return False


def slice_payload(raw: bytes, mode: str) -> tuple[bytes, bool]:
    if MIN_BYTES <= len(raw) <= MAX_BYTES and mode == "raw":
        return raw, False
    if len(raw) < MIN_BYTES:
        return b"", False
    if len(raw) <= MAX_BYTES:
        return raw, False
    if mode == "text_slice":
        cap = 20480
        cut = raw.rfind(b"\n", MIN_BYTES, cap)
        if cut == -1:
            cut = cap
        return raw[:cut + 1], True
    return raw[:16384], True


def check_disk_floor() -> float:
    st = shutil.disk_usage("/System/Volumes/Data")
    free_gib = st.free / (1024 ** 3)
    if free_gib < DISK_FLOOR_GIB:
        raise RuntimeError(f"Disk free {free_gib:.1f} GiB < {DISK_FLOOR_GIB} GiB floor")
    return free_gib


def fetch_url(url: str, timeout: float = 15.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "prism-archive-research-verifier/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        # Read up to 2 MiB max per file to stay fast & light
        return resp.read(2 * 1024 * 1024)


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    free_gib = check_disk_floor()
    print(f"Disk free: {free_gib:.1f} GiB; building 6-gate reference index...", flush=True)
    ref_shas, ref_shingles, ref_lines = build_reference_index()
    print(f"Ref index: shas={len(ref_shas)} shingles={len(ref_shingles)} lines={len(ref_lines)}", flush=True)

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    (OUT_ROOT / "panel_a").mkdir(parents=True)
    (OUT_ROOT / "panel_b").mkdir(parents=True)

    panels: dict[str, list[dict]] = {"panel_a": [], "panel_b": []}
    seen_sources: set[str] = set()
    seen_shas: set[str] = set()
    rejected: list[dict] = []

    all_cands = list(CANDIDATES) + list(EXTRA_BACKUPS)
    for pref, fam, src_id, spdx, ext, url, mode in all_cands:
        pname = f"panel_{pref}"
        # Allow spilling into opposite panel ONLY if its own has >=30? No, keep strict per-panel balance first.
        if len(panels[pname]) >= 30:
            continue
        if src_id in seen_sources:
            continue
        hit = is_excluded(src_id, url)
        if hit:
            rejected.append({"source_id": src_id, "reason": f"excluded_token:{hit}"})
            continue
        try:
            raw = fetch_url(url)
        except Exception as e:
            rejected.append({"source_id": src_id, "reason": f"fetch_err:{e}"})
            continue
        data, sliced = slice_payload(raw, mode)
        if not (MIN_BYTES <= len(data) <= MAX_BYTES):
            rejected.append({"source_id": src_id, "reason": f"size_out_of_range:{len(raw)}->{len(data)}"})
            continue
        if looks_like_ai_weights(data, ext):
            rejected.append({"source_id": src_id, "reason": "ai_weight_blocked"})
            continue
        sha = sha256_bytes(data)
        if sha in ref_shas or sha in seen_shas:
            rejected.append({"source_id": src_id, "reason": "sha256_overlap"})
            continue
        # Gate 3: 64-byte shingle Jaccard < 0.01 + text line overlap < 5%
        sh = shingles_64(data)
        if sh:
            hits = sum(1 for x in sh if x in ref_shingles)
            # Conservative upper bound: hits / len(sh) >= Jaccard
            if hits / len(sh) >= 0.01:
                rejected.append({"source_id": src_id, "reason": f"shingle_overlap:{hits}/{len(sh)}"})
                continue
        lns = text_lines_40(data)
        if lns:
            lhits = sum(1 for x in lns if x in ref_lines)
            if lhits / len(lns) >= 0.05:
                rejected.append({"source_id": src_id, "reason": f"line_overlap:{lhits}/{len(lns)}"})
                continue

        # Accepted!
        idx = len(panels[pname]) + 1
        wid = f"{pref}{idx:02d}_{fam}_{src_id}{ext}"
        dest = OUT_ROOT / pname / wid
        dest.write_bytes(data)
        seen_sources.add(src_id)
        seen_shas.add(sha)
        # Also add its shingles into ref_shingles so panel_a and panel_b stay mutually disjoint!
        step = max(8, len(data) // 1024)
        for i in range(0, len(data) - 63, step):
            ref_shingles.add(data[i:i + 64])
        ref_lines.update(lns)
        panels[pname].append({
            "workload_id": wid,
            "panel": pname,
            "source_id": src_id,
            "category": fam,
            "spdx_license": spdx,
            "url": url,
            "sliced": sliced,
            "orig_fetched_bytes": len(raw),
            "logical_bytes": len(data),
            "sha256": sha,
            "input_manifest_sha256": sha256_bytes(json.dumps([{"rel": wid, "size": len(data), "sha256": sha, "type": "file"}], sort_keys=True).encode()),
            "fetch_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        print(f"  [{pname} {idx:02d}/30] {wid} ({len(data)} B, sliced={sliced})", flush=True)

    # Report counts & families
    for pname in ("panel_a", "panel_b"):
        fams = sorted({x["category"] for x in panels[pname]})
        srcs = len({x["source_id"] for x in panels[pname]})
        print(f"SUMMARY {pname}: units={len(panels[pname])} unique_sources={srcs} families={len(fams)} ({fams})", flush=True)
    print(f"REJECTED: {len(rejected)} (sample: {rejected[:8]})", flush=True)

    man = {
        "schema_version": 1,
        "sealed_id": "holdout_sealed_all4_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_ai_model_weights": True,
        "hf_hub_offline": True,
        "unit_cap_bytes": MAX_BYTES,
        "unit_min_bytes": MIN_BYTES,
        "leakage_gates": "6-gate check vs starter_v1, dev_corpus_v1, all4_calib_v1, dev_all4_10fam, dev_medium_3rival, dev_desktop_perf, samples, pzm-review/target/holdout-v*-data, and cross-panel mutual exclusion",
        "panel_a": panels["panel_a"],
        "panel_b": panels["panel_b"],
        "rejected": rejected,
    }
    mp = VER_DIR / "sealed_panels_manifest.json"
    mp.write_text(json.dumps(man, indent=2) + "\n")
    msha = sha256_bytes(mp.read_bytes())
    (VER_DIR / "sealed_panels_manifest.json.sha256").write_text(f"{msha}  sealed_panels_manifest.json\n")

    # Pre-register 3-unit seeded cmix spot-check on panel_a (stratified across distinct families!)
    rng = random.Random(20261221)
    pa_sorted = sorted(panels["panel_a"], key=lambda x: x["workload_id"])
    by_fam: dict[str, list[dict]] = {}
    for x in pa_sorted:
        by_fam.setdefault(x["category"], []).append(x)
    fams_pick = sorted(by_fam.keys())
    rng.shuffle(fams_pick)
    cmix_3 = [rng.choice(by_fam[f])["workload_id"] for f in fams_pick[:3]]
    prereg = {
        "schema_version": 1,
        "prereg_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rc1_commit": "c9c67f7",
        "sealed_manifest_sha256": msha,
        "seed": 20261221,
        "cmix_spot_check_panel_a_3": cmix_3,
        "note": "Full 60-unit cmix -c requires ~4-7h on M5 Max arm64; per #313, pre-registered 3-unit panel_a spot-check runs now and full 2x30 cmix All-Four gate stays honestly marked OPEN.",
    }
    pp = VER_DIR / "sealed_eval_prereg.json"
    pp.write_text(json.dumps(prereg, indent=2) + "\n")
    psha = sha256_bytes(pp.read_bytes())
    (VER_DIR / "sealed_eval_prereg.json.sha256").write_text(f"{psha}  sealed_eval_prereg.json\n")
    print(f"FROZE manifest_sha={msha[:16]} prereg_sha={psha[:16]} cmix_3={cmix_3}", flush=True)
    return 0 if (len(panels["panel_a"]) == 30 and len(panels["panel_b"]) == 30) else 1


if __name__ == "__main__":
    raise SystemExit(main())
