#!/usr/bin/env python3
"""Draw lab/realworld/silesia_tar_codecs.svg from silesia_tar_codecs.txt.

Two panels share one y-axis meaning (compression ratio, higher is better):
ratio against single-thread encode speed and against decode speed, both on
log scales. Each codec family is one line through its levels. Stdlib only.

usage: python3 lab/realworld/plot_codecs.py [input.txt] [output.svg]
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "silesia_tar_codecs.txt"
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "silesia_tar_codecs.svg"
RAW = 211_957_760

rows = {}
for line in src.read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    name, size, enc, dec = line.split()[:4]
    rows[name] = (int(size), float(enc), float(dec))

# Single-threaded runs only, so the curves compare like with like.
FAMILIES = [  # (label, colour slot, run names in level order)
    ("Prism", "#257de0", ["prism-1-T1", "prism-3-T1", "prism-6-T1", "prism-9-T1"]),
    ("zstd", "#f47230", [f"zstd-{l}" for l in (1, 3, 6, 9, 12, 15, 19)]),
    ("Brotli", "#00b894", [f"brotli-{q}" for q in (1, 5, 9, 11)]),
    ("gzip", "#f2a600", ["gzip-1", "gzip-6", "gzip-9"]),
    ("xz", "#ee7fac", ["xz-6"]),
]

W, H = 980, 430
PAD_L, PAD_R, PAD_T, PAD_B, GAP = 56, 74, 58, 52, 70
PW = (W - PAD_L - PAD_R - GAP) / 2
PH = H - PAD_T - PAD_B
Y0, Y1 = 2.6, 4.5
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;")


def panel(x0, title, idx, xmin, xmax, ticks):
    out = []
    lx0, lx1 = math.log10(xmin), math.log10(xmax)
    X = lambda v: x0 + (math.log10(v) - lx0) / (lx1 - lx0) * PW
    Y = lambda r: PAD_T + (Y1 - r) / (Y1 - Y0) * PH
    out.append(f'<text x="{x0}" y="{PAD_T - 22}" font-size="14" font-weight="600" fill="{TEXT}">{esc(title)}</text>')
    for r in (3.0, 3.5, 4.0, 4.5):
        out.append(f'<line x1="{x0}" x2="{x0 + PW}" y1="{Y(r):.1f}" y2="{Y(r):.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{x0 - 8}" y="{Y(r) + 4:.1f}" font-size="11" text-anchor="end" fill="{MUTED}">{r:.1f}×</text>')
    for t in ticks:
        out.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{PAD_T}" y2="{PAD_T + PH}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{X(t):.1f}" y="{PAD_T + PH + 16}" font-size="11" text-anchor="middle" fill="{MUTED}">{t:g}</text>')
    out.append(f'<line x1="{x0}" x2="{x0 + PW}" y1="{PAD_T + PH}" y2="{PAD_T + PH}" stroke="#bdbdbd" stroke-width="1"/>')
    out.append(f'<text x="{x0 + PW / 2}" y="{H - 12}" font-size="12" text-anchor="middle" fill="{MUTED}">MB/s, log scale (further right is faster)</text>')
    for label, colour, names in FAMILIES:
        pts = []
        for n in names:
            size, enc, dec = rows[n]
            speed = RAW / (enc if idx == 1 else dec) / 1e6
            pts.append((X(speed), Y(RAW / size), n, speed, RAW / size))
        if len(pts) > 1:
            d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y, *_) in enumerate(pts))
            out.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round"/>')
        for x, y, n, s, r in pts:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{colour}" stroke="#ffffff" stroke-width="2">'
                       f'<title>{esc(n)}: ratio {r:.2f}, {s:.1f} MB/s</title></circle>')
        # Direct label beside the highest-ratio point of each family.
        x, y, *_ = max(pts, key=lambda p: p[4])
        out.append(f'<text x="{x + 8:.1f}" y="{y - 7:.1f}" font-size="12" font-weight="600" fill="{TEXT}">{label}</text>')
    return out


parts = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
    f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
    f'aria-label="Silesia corpus: compression ratio against encode and decode speed for Prism, zstd, Brotli, gzip and xz">',
    f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
    f'<text x="{PAD_L}" y="18" font-size="12" fill="{MUTED}">silesia.tar (212 MB), one thread, wall clock incl. IO. '
    f'Ratio = original / compressed, higher is better. Each line joins one codec\'s levels.</text>',
]
parts += panel(PAD_L, "Ratio vs encode speed", 1, 0.25, 400, [0.3, 1, 3, 10, 30, 100, 300])
parts += panel(PAD_L + PW + GAP, "Ratio vs decode speed", 2, 40, 1000, [50, 100, 200, 500, 1000])
lx = W - PAD_R + 12
for i, (label, colour, _) in enumerate(FAMILIES):
    y = PAD_T + 10 + i * 22
    parts.append(f'<circle cx="{lx}" cy="{y}" r="5" fill="{colour}"/>')
    parts.append(f'<text x="{lx + 10}" y="{y + 4}" font-size="12" fill="{TEXT}">{label}</text>')
parts.append("</svg>")
dst.write_text("\n".join(parts) + "\n")
print(f"wrote {dst}")
