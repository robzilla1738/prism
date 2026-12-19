#!/usr/bin/env python3
"""Office/PDF-heavy revision history: a thesis-style project re-saved N times.

Per revision: thesis.docx (python-docx, 3 embedded JPEG figures), thesis.pdf
(LibreOffice export of the docx), results.xlsx (openpyxl), talk.pptx
(python-pptx, one JPEG), talk.pdf (LibreOffice export of the pptx). Each
revision inserts and rewrites a few paragraphs, edits ~1% of the cells and one
slide, like a person working on a document for weeks.
Usage: make_office_history.py OUT_DIR [REVISIONS]
"""
import random, shutil, subprocess, sys
from pathlib import Path
import docx, openpyxl
from docx.shared import Inches
from pptx import Presentation
from pptx.util import Inches as PInches

out = Path(sys.argv[1]); revs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
rng = random.Random(20261219)
vocab = ("storage revision measured exact archive document figure table result method chapter "
         "sample baseline experiment variance model signal cohort analysis estimate error bound "
         "the of and a to in we is that for with as on by this are be from at which our it").split()
def sentence(n): return " ".join(rng.choice(vocab) for _ in range(n)).capitalize() + "."
def para(): return " ".join(sentence(rng.randint(8, 22)) for _ in range(rng.randint(2, 6)))

if out.exists(): shutil.rmtree(out)
assets = out / "_assets"; assets.mkdir(parents=True)
figs = []
for i, spec in enumerate(["plasma:fractal", "plasma:green-blue", "plasma:orange-purple", "plasma:fractal"]):
    png = assets / f"f{i}.png"; jpg = assets / f"f{i}.jpg"
    subprocess.run(["convert", "-seed", str(100 + i), "-size", "1200x800", spec, "-blur", "0x2", str(png)], check=True)
    subprocess.run(["convert", str(png), "ppm:" + str(assets / "t.ppm")], check=True)
    subprocess.run(["cjpeg", "-quality", "85", "-optimize", "-outfile", str(jpg), str(assets / "t.ppm")], check=True)
    figs.append(jpg)
chapters = [[para() for _ in range(rng.randint(10, 16))] for _ in range(8)]
grid = [[round(rng.uniform(0, 1000), 3) for _ in range(10)] for _ in range(2000)]
slides = [[sentence(rng.randint(5, 10)) for _ in range(4)] for _ in range(15)]

for r in range(1, revs + 1):
    d = out / f"rev{r:02d}"; d.mkdir()
    for _ in range(rng.randint(1, 3)):
        ch = rng.choice(chapters); ch.insert(rng.randrange(len(ch) + 1), para())
    ch = rng.choice(chapters); ch[rng.randrange(len(ch))] = para()
    for _ in range(200):
        grid[rng.randrange(2000)][rng.randrange(10)] = round(rng.uniform(0, 1000), 3)
    slides[rng.randrange(15)][rng.randrange(4)] = sentence(8)

    doc = docx.Document(); doc.add_heading(f"Thesis draft {r}", 0)
    for ci, ch in enumerate(chapters):
        doc.add_heading(f"Chapter {ci + 1}", 1)
        for pi, p in enumerate(ch):
            doc.add_paragraph(p)
            if ci < 3 and pi == 2:
                doc.add_picture(str(figs[ci]), width=Inches(5))
    doc.save(d / "thesis.docx")
    wb = openpyxl.Workbook(); ws = wb.active
    ws.append([f"col{c}" for c in range(10)])
    for row in grid: ws.append(row)
    wb.save(d / "results.xlsx")
    prs = Presentation()
    for si, lines in enumerate(slides):
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = f"Slide {si + 1}"
        s.placeholders[1].text = "\n".join(lines)
        if si == 3:
            s.shapes.add_picture(str(figs[3]), PInches(5), PInches(4), width=PInches(4))
    prs.save(d / "talk.pptx")
    for f in ("thesis.docx", "talk.pptx"):
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(d), str(d / f)],
                       check=True, capture_output=True)
shutil.rmtree(assets)
print(out)
