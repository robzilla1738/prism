#!/usr/bin/env python3
"""Deterministic fixture builder for the Prism Search scientific benchmark suite.

Uses ONLY:
- Existing dev / reclassified corpora (holdout-v1..v3-data; NEVER holdout-v4, holdout-v5, or holdout-v6!)
- Real git commits from this repo (read-only export via `git archive` into temp dir)
- Valid OOXML (.docx/.xlsx/.pptx), nested .zip, and RFC 5322 .mbox fixtures synthesized
  deterministically via Python stdlib (explicitly tagged synthetic_valid_*).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TARGET_ROOT = REPO_ROOT / "target"
FIXTURE_ROOT = TARGET_ROOT / "w-search-bench" / "tmp" / "search_bench_fixtures"

# Guard: never touch holdout-v4, holdout-v5, or holdout-v6.
FORBIDDEN_MARKERS = ("holdout-v4", "holdout-v5", "holdout-v6")


def check_safe_path(p: Path) -> None:
    s = str(p)
    for m in FORBIDDEN_MARKERS:
        if m in s:
            raise RuntimeError(f"Refusing to touch sealed holdout path: {p}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_dev_file(src: Path, dst: Path) -> dict:
    check_safe_path(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return {
        "name": dst.name,
        "source": str(src.relative_to(REPO_ROOT)),
        "provenance": "reclassified_dev_corpus",
        "bytes": dst.stat().st_size,
        "sha256": sha256_file(dst),
    }


def make_docx(out_path: Path) -> dict:
    paragraphs = [
        "Prism Search Multi-Format Architecture Specification",
        "Section 1: Executive Overview and Lossless Recovery Guarantees.",
        "Every compressed container preserves the original OOXML bytes verbatim with SHA-256 verification.",
        "Section 2: Quarterly Engineering Milestone TOKEN_DOCX_ALPHA_7741.",
        "Incremental vault snapshots avoid re-indexing unchanged FastCDC chunks across revisions.",
        "Section 3: Security Review and Castagnoli CRC32C Integrity Checks.",
    ]
    # Repeat realistic engineering body sections so extraction scales past tiny XML.
    for i in range(1, 200):
        paragraphs.append(
            f"Appendix item {i:03d}: lossless verification run {i * 17} passed all integrity assertions "
            f"for subsystem module_{i % 12} with checksum class CRC32C."
        )
    doc_xml = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>',
    ]
    for p in paragraphs:
        esc = p.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        doc_xml.append(f"<w:p><w:r><w:t>{esc}</w:t></w:r></w:p>")
    doc_xml.append("</w:body></w:document>")

    ct = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("[Content_Types].xml", ct)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", "\n".join(doc_xml))
    return {
        "name": out_path.name,
        "provenance": "synthetic_valid_ooxml",
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "marker": "TOKEN_DOCX_ALPHA_7741",
    }


def make_xlsx(out_path: Path) -> dict:
    shared = [
        "Region",
        "Subsystem",
        "Metric",
        "NorthAmerica",
        "Europe",
        "APAC",
        "VaultEngine",
        "SearchIndex",
        "TOKEN_XLSX_BETA_8832",
    ]
    ss_xml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
    ]
    for s in shared:
        ss_xml.append(f"<si><t>{s}</t></si>")
    ss_xml.append("</sst>")

    sheet_xml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>',
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c></row>',
    ]
    for r in range(2, 502):
        reg = 3 + (r % 3)
        sub = 6 + (r % 2)
        val = (r * 97) % 10000
        sheet_xml.append(
            f'<row r="{r}"><c r="A{r}" t="s"><v>{reg}</v></c>'
            f'<c r="B{r}" t="s"><v>{sub}</v></c>'
            f'<c r="C{r}"><v>{val}</v></c></row>'
        )
    sheet_xml.append(
        '<row r="502"><c r="A502" t="s"><v>8</v></c><c r="C502"><v>424242</v></c></row>'
    )
    sheet_xml.append("</sheetData></worksheet>")

    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheets><sheet name="Metrics" sheetId="1" r:id="rId1" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/></sheets></workbook>'
    )
    ct = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        "</Types>"
    )
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("[Content_Types].xml", ct)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/sharedStrings.xml", "\n".join(ss_xml))
        zf.writestr("xl/worksheets/sheet1.xml", "\n".join(sheet_xml))
    return {
        "name": out_path.name,
        "provenance": "synthetic_valid_ooxml",
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "marker": "TOKEN_XLSX_BETA_8832",
    }


def make_pptx(out_path: Path) -> dict:
    slides = [
        ("Slide 1: Prism Search Overview", "Lossless compression meets native full-text search."),
        ("Slide 2: Unified BWT / FM-Index", "Zero-decompression exact pattern counting in O(|P|)."),
        ("Slide 3: Multi-Revision Vault", "Search every commit without restoring: TOKEN_PPTX_GAMMA_9914."),
        ("Slide 4: Scientific Benchmarks", "Compare honestly against ripgrep, SQLite FTS5, and PyArrow."),
    ]
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/></Types>',
        )
        for idx, (title, body) in enumerate(slides, start=1):
            xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f"<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{title}</a:t></a:r></a:p>"
                f"<a:p><a:r><a:t>{body}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", xml)
    return {
        "name": out_path.name,
        "provenance": "synthetic_valid_ooxml",
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "marker": "TOKEN_PPTX_GAMMA_9914",
    }


def make_mbox(out_path: Path) -> dict:
    parts = []
    for i in range(1, 251):
        extra = " TOKEN_MBOX_DELTA_5521 urgent audit follow-up" if i == 173 else ""
        parts.append(
            f"From alice@example.com Mon Dec 20 12:{i % 60:02d}:00 2026\n"
            f"From: Alice <alice@example.com>\n"
            f"To: Engineering <eng@example.com>\n"
            f"Subject: Build status report #{i:03d}{extra}\n"
            f"Date: Mon, 20 Dec 2026 12:{i % 60:02d}:00 +0000\n"
            f"Message-ID: <msg-{i:03d}@example.com>\n"
            "\n"
            f"Report {i}: snapshot verification passed across {10 + (i % 7)} packs.\n"
            f"Average latency measured at {3.1 + (i % 9) * 0.2:.1f} ms with zero checksum failures.\n"
            "\n"
        )
    out_path.write_text("".join(parts), encoding="utf-8")
    return {
        "name": out_path.name,
        "provenance": "synthetic_valid_mbox",
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "marker": "TOKEN_MBOX_DELTA_5521",
    }


def make_nested_zip(out_path: Path, docs_dir: Path) -> dict:
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w", compression=zipfile.ZIP_DEFLATED) as izf:
        izf.writestr("inner/notes.txt", "Nested archive note with TOKEN_NESTED_ZIP_6630 inside.\n")
        izf.writestr("inner/config.json", json.dumps({"mode": "lossless", "verify": True}))
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bundle/nested.zip", inner_buf.getvalue())
        zf.write(docs_dir / "sample.docx", arcname="bundle/sample.docx")
        zf.writestr("bundle/README.md", "# Nested test archive\nContains inner zip + docx.\n")
    return {
        "name": out_path.name,
        "provenance": "synthetic_valid_nested_zip",
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "marker": "TOKEN_NESTED_ZIP_6630",
    }


def make_jsonl_from_csv(csv_path: Path, jsonl_path: Path) -> dict:
    rows = 0
    with csv_path.open("r", encoding="utf-8", newline="") as cf, jsonl_path.open(
        "w", encoding="utf-8"
    ) as jf:
        reader = csv.DictReader(cf)
        for row in reader:
            jf.write(json.dumps(row, separators=(",", ":")) + "\n")
            rows += 1
    return {
        "name": jsonl_path.name,
        "source": csv_path.name,
        "provenance": "derived_from_seaborn_diamonds_csv",
        "rows": rows,
        "bytes": jsonl_path.stat().st_size,
        "sha256": sha256_file(jsonl_path),
    }


def export_15_commits(repo_out: Path) -> dict:
    """Export 15 real commits from pzm-review (read-only git archive) and build a clean git repo."""
    if repo_out.exists():
        shutil.rmtree(repo_out)
    repo_out.mkdir(parents=True, exist_ok=True)
    work = repo_out / "work"
    git_repo = repo_out / "history.git"
    commits_txt = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "log", "--first-parent", "-n", "15", "--reverse", "--format=%H %s"],
        text=True,
    ).strip().splitlines()
    assert len(commits_txt) == 15, f"expected 15 commits, got {len(commits_txt)}"

    work.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(work)], check=True)
    subprocess.run(["git", "-C", str(work), "config", "user.name", "Prism Bench"], check=True)
    subprocess.run(["git", "-C", str(work), "config", "user.email", "bench@example.com"], check=True)

    exported = []
    # Export a realistic subset (`crates/ docs/ README.md Cargo.toml`) per commit to keep
    # fixture size crisp (~15 commits x ~2-3 MB source+docs) while exercising real diffs.
    paths = ["crates", "docs", "README.md", "Cargo.toml"]
    for idx, line in enumerate(commits_txt):
        sha, subj = line.split(" ", 1)
        # Clear working tree (except .git)
        for child in list(work.iterdir()):
            if child.name == ".git":
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        proc = subprocess.Popen(
            ["git", "-C", str(REPO_ROOT), "archive", "--format=tar", sha, *paths],
            stdout=subprocess.PIPE,
        )
        subprocess.run(["tar", "-xf", "-", "-C", str(work)], stdin=proc.stdout, check=True)
        assert proc.wait() == 0
        # Save exact commit snapshot copy into revisions/<idx:02d> for Prism Vault ingestion.
        rev_dir = repo_out / "revisions" / f"{idx:02d}_{sha[:7]}"
        rev_dir.mkdir(parents=True, exist_ok=True)
        logical_bytes = 0
        file_count = 0
        for p in work.rglob("*"):
            if ".git" in p.parts or not p.is_file():
                continue
            rel = p.relative_to(work)
            dst = rev_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            logical_bytes += p.stat().st_size
            file_count += 1
        subprocess.run(["git", "-C", str(work), "add", "-A"], check=True)
        subprocess.run(
            ["git", "-C", str(work), "commit", "-q", "--allow-empty", "-m", f"rev{idx:02d}: {subj[:60]}"],
            check=True,
        )
        new_sha = subprocess.check_output(
            ["git", "-C", str(work), "rev-parse", "HEAD"], text=True
        ).strip()
        exported.append(
            {
                "seq": idx,
                "orig_sha": sha,
                "bench_git_sha": new_sha,
                "label": f"rev{idx:02d}-{sha[:7]}",
                "file_count": file_count,
                "logical_bytes": logical_bytes,
                "dir": str(rev_dir),
            }
        )
    subprocess.run(["git", "-C", str(work), "gc", "--quiet", "--aggressive"], check=True)
    return {"git_work": str(work), "commits": exported}


def main() -> None:
    if FIXTURE_ROOT.exists():
        shutil.rmtree(FIXTURE_ROOT)
    FIXTURE_ROOT.mkdir(parents=True, exist_ok=True)

    v1 = TARGET_ROOT / "holdout-v1-data"
    v2 = TARGET_ROOT / "holdout-v2-data"
    v3 = TARGET_ROOT / "holdout-v3-data"

    text_dir = FIXTURE_ROOT / "text"
    tables_dir = FIXTURE_ROOT / "tables"
    docs_dir = FIXTURE_ROOT / "docs"
    vault_dir = FIXTURE_ROOT / "vault15"
    for d in (text_dir, tables_dir, docs_dir, vault_dir):
        d.mkdir(parents=True, exist_ok=True)

    manifest: dict = {"text": [], "tables": [], "docs": [], "vault15": {}}

    # Workload A: Multi-MB text / source code / HTML / logs (~17.6 MiB real reclassified files)
    text_sources = [
        v1 / "pg2701_moby_dick.txt",
        v1 / "pg2000_don_quijote_es.txt",
        v3 / "kjv_bible.txt",
        v3 / "llvm_langref.html",
        v3 / "zig013_langref.html",
        v1 / "sqlite_lang_select.html",
        v2 / "mermaid.min.js",
        v3 / "elastic_auth.log",
        v3 / "elastic_state-change.log",
        v1 / "serde_json_de.rs",
        v1 / "go_http_server.go",
        v2 / "curl_http.c",
    ]
    for src in text_sources:
        manifest["text"].append(copy_dev_file(src, text_dir / src.name))

    # Workload B: Multi-MB CSV / JSONL tables
    for src in [
        v1 / "seaborn_diamonds.csv",
        v1 / "usgs_eq_2024_06.csv",
        v2 / "owid_co2_data.csv",
    ]:
        manifest["tables"].append(copy_dev_file(src, tables_dir / src.name))
    manifest["tables"].append(
        make_jsonl_from_csv(tables_dir / "seaborn_diamonds.csv", tables_dir / "seaborn_diamonds.jsonl")
    )

    # Workload D: Multi-format document bundle (real PDF/SQLite/HTML + valid synthetic OOXML/MBOX/ZIP)
    for src in [
        v1 / "nist_fips_197.pdf",
        v3 / "us_hdoc_110_50.pdf",
        v3 / "chinook_sqlite.sqlite",
        v1 / "sqlite_fts5.html",
    ]:
        manifest["docs"].append(copy_dev_file(src, docs_dir / src.name))
    manifest["docs"].append(make_docx(docs_dir / "sample.docx"))
    manifest["docs"].append(make_xlsx(docs_dir / "sample.xlsx"))
    manifest["docs"].append(make_pptx(docs_dir / "sample.pptx"))
    manifest["docs"].append(make_mbox(docs_dir / "sample.mbox"))
    manifest["docs"].append(make_nested_zip(docs_dir / "nested_bundle.zip", docs_dir))

    # Workload C: 15 real commits from pzm-review
    manifest["vault15"] = export_15_commits(vault_dir)

    out_manifest = FIXTURE_ROOT / "manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total_text = sum(x["bytes"] for x in manifest["text"])
    total_tables = sum(x["bytes"] for x in manifest["tables"])
    total_docs = sum(x["bytes"] for x in manifest["docs"])
    total_v15 = sum(c["logical_bytes"] for c in manifest["vault15"]["commits"])
    print(f"Fixtures ready under {FIXTURE_ROOT}")
    print(f"  text:    {len(manifest['text'])} files, {total_text:,} B ({total_text/1e6:.2f} MB)")
    print(f"  tables:  {len(manifest['tables'])} files, {total_tables:,} B ({total_tables/1e6:.2f} MB)")
    print(f"  docs:    {len(manifest['docs'])} files, {total_docs:,} B ({total_docs/1e6:.2f} MB)")
    print(f"  vault15: {len(manifest['vault15']['commits'])} commits, {total_v15:,} B logical ({total_v15/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
