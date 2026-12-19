#!/usr/bin/env python3
"""Build a revision history of an Office/PDF-heavy project for Vault benchmarks.

Each revision is a full directory tree (rev01, rev02, ...) as a user would have
it on disk after editing and re-saving. Office files come from python-docx and
openpyxl (zlib DEFLATE via zipfile), PDFs and ODT from LibreOffice headless,
Python source from this interpreter's standard library, and one .csv.gz from
gzip -9. Usage: make_history.py OUT_DIR [REVISIONS]
"""
import gzip, os, random, shutil, subprocess, sys, sysconfig
from pathlib import Path

import docx
import openpyxl

out = Path(sys.argv[1]); revs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
rng = random.Random(1738)
words = Path(sysconfig.get_paths()["stdlib"], "this.py").read_text().split()
stdlib = Path(sysconfig.get_paths()["stdlib"])
src_files = sorted(p for p in stdlib.glob("*.py") if 20_000 < p.stat().st_size < 120_000)[:24]

def sentence(n=18):
    return " ".join(rng.choice(words) for _ in range(n)).strip("\"'") + "."

paras = [sentence(rng.randint(12, 40)) for _ in range(60)]
rows = [[rng.randint(0, 10_000) for _ in range(12)] for _ in range(400)]
if out.exists():
    shutil.rmtree(out)
for r in range(1, revs + 1):
    d = out / f"rev{r:02d}"; (d / "docs").mkdir(parents=True); (d / "src").mkdir()
    # edit: insert/replace a few paragraphs, change some cells
    for _ in range(3):
        paras.insert(rng.randrange(len(paras)), sentence(rng.randint(12, 40)))
    paras[rng.randrange(len(paras))] = sentence(30)
    for _ in range(40):
        rows[rng.randrange(len(rows))][rng.randrange(12)] = rng.randint(0, 10_000)
    doc = docx.Document(); doc.add_heading(f"Quarterly report, revision {r}", 0)
    for p in paras: doc.add_paragraph(p)
    doc.save(d / "docs/report.docx")
    wb = openpyxl.Workbook(); ws = wb.active
    for row in rows: ws.append(row)
    wb.save(d / "docs/budget.xlsx")
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(d / "docs"),
                    str(d / "docs/report.docx")], check=True, capture_output=True)
    subprocess.run(["soffice", "--headless", "--convert-to", "odt", "--outdir", str(d / "docs"),
                    str(d / "docs/report.docx")], check=True, capture_output=True)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(d / "docs"),
                    str(d / "docs/budget.xlsx")], check=True, capture_output=True)
    csv = "\n".join(",".join(map(str, row)) for row in rows).encode()
    (d / "docs/data.csv.gz").write_bytes(gzip.compress(csv, 9, mtime=0))
    for i, p in enumerate(src_files):
        text = p.read_text(errors="replace")
        if rng.random() < 0.3:
            lines = text.splitlines(True); k = rng.randrange(len(lines))
            lines.insert(k, f"# revision {r} note: {sentence(8)}\n"); text = "".join(lines)
        (d / "src" / p.name).write_text(text)
print(out)
