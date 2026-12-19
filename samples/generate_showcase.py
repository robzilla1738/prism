#!/usr/bin/env python3
"""Generate original showcase payloads and freeze them with the v1.0 writer."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import tarfile
import tempfile
import zipfile
import zlib


HERE = Path(__file__).resolve().parent
V1_WRITER = "ecb3893db865f4ba8a82f0944684ee18bd56a8be"
FIXED_MTIME = 1_700_000_000


def stored_deflate(data):
    blocks = []
    for pos in range(0, max(1, len(data)), 65535):
        body = data[pos:pos + 65535]
        n = len(body)
        blocks.append(struct.pack("<BHH", int(pos + n == len(data)), n, n ^ 0xFFFF) + body)
    return b"".join(blocks)


def zlib_stored(data):
    return b"\x78\x01" + stored_deflate(data) + struct.pack(">I", zlib.adler32(data))


def gzip_stored(data):
    header = struct.pack("<BBBBIBB", 0x1F, 0x8B, 8, 0, FIXED_MTIME, 0, 255)
    return header + stored_deflate(data) + struct.pack("<II", zlib.crc32(data), len(data))


def zlib_fixed_literals(data, seed):
    """Fixed Huffman DEFLATE blocks with different literal spans and bit alignments."""
    out = bytearray(b"\x78\x01")
    pending = width = 0

    def put(value, bits):
        nonlocal pending, width
        pending |= value << width
        width += bits
        while width >= 8:
            out.append(pending & 0xFF)
            pending >>= 8
            width -= 8

    def literal(value):
        if value < 144:
            code, bits = 0x30 + value, 8
        elif value < 256:
            code, bits = 0x190 + value - 144, 9
        else:
            assert value == 256  # end of fixed-Huffman block
            code, bits = 0, 7
        put(int(f"{code:0{bits}b}"[::-1], 2), bits)

    pos = 0
    while pos < len(data):
        seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
        end = min(len(data), pos + 15 + (seed >> 16) % 31)
        put(0b010 | int(end == len(data)), 3)
        for value in data[pos:end]:
            literal(value)
        literal(256)
        pos = end
    if width:
        out.append(pending)
    return bytes(out) + struct.pack(">I", zlib.adler32(data))


def panel_pdf():
    # A single page using four physically ordered Form XObjects. They share
    # drawing commands, but have distinct DEFLATE block boundaries and colors.
    # The offsets, lengths, and cross-reference table describe the actual bytes.
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 320 320] /Contents 8 0 R "
        b"/Resources << /XObject << /Tile0 4 0 R /Tile1 5 0 R /Tile2 6 0 R /Tile3 7 0 R >> >> >>",
    ]
    tiles = []
    for y in range(12):
        for x in range(12):
            size = 4 + (x * 3 + y * 5) % 8
            tiles.append(f"{8 + x * 12} {8 + y * 12} {size} {size} re f\n")
    commands = "".join(tiles).encode("ascii")
    draw = []
    for panel, rgb in enumerate(("0.1 0.4 0.6", "0.8 0.5 0.2", "0.4 0.6 0.2", "0.5 0.3 0.7")):
        x0, y0 = (panel % 2) * 160, (panel // 2) * 160
        stream = zlib_fixed_literals(commands, seed=panel + 1)
        objects.append((
            "<< /Type /XObject /Subtype /Form /BBox [0 0 160 160] /Resources << >> "
            f"/Length {len(stream)} /Filter /FlateDecode >>\nstream\n"
        ).encode() + stream + b"\nendstream")
        draw.append(f"q 1 0 0 1 {x0} {y0} cm {rgb} rg /Tile{panel} Do Q\n")
    page_stream = "".join(draw).encode("ascii")
    objects.append(f"<< /Length {len(page_stream)} >>\nstream\n".encode()
                   + page_stream + b"endstream")
    out = bytearray(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


class JpegBits:
    """JPEG MSB-first entropy bytes, with 1-bit padding and 0xFF stuffing."""

    def __init__(self):
        self.payload = bytearray()
        self.pending = self.width = 0

    def put(self, value, bits):
        assert 0 <= value < 1 << bits
        self.pending = (self.pending << bits) | value
        self.width += bits
        while self.width >= 8:
            self.width -= 8
            byte = self.pending >> self.width
            self.pending &= (1 << self.width) - 1
            self.payload.append(byte)
            if byte == 0xFF:
                self.payload.append(0)

    def finish(self):
        padding = -self.width % 8
        self.put((1 << padding) - 1, padding)
        return bytes(self.payload)


def jpeg_segment(marker, data):
    return b"\xff" + bytes([marker]) + struct.pack(">H", len(data) + 2) + data


def jpeg_tiles(progressive):
    # A 512x512 4:2:0 image in both encodings. Each block has a generated
    # DC level and zero AC coefficients, yielding a tiled color field.
    # SOF0 codes DC and EOB together, with long but valid Huffman codes.
    # SOF2 uses one interleaved DC scan and one AC EOB-run scan per component.
    size = 512
    comps = ((1, 2), (2, 1), (3, 1))
    out = bytearray(b"\xff\xd8")
    out += jpeg_segment(0xE0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")
    out += jpeg_segment(0xDB, b"\x00" + bytes([8]) * 64)
    sof = struct.pack(">BHHB", 8, size, size, len(comps))
    out += jpeg_segment(0xC2 if progressive else 0xC0,
                        sof + bytes(v for cid, scale in comps for v in (cid, 17 * scale, 0)))

    def huffman(table, groups):
        lengths = bytearray(16)
        ordered = bytearray()
        codes = {}
        code = last_width = 0
        for width, symbols in groups:
            lengths[width - 1] = len(symbols)
            code <<= width - last_width
            for value in symbols:
                ordered.append(value)
                codes[value] = (code, width)
                code += 1
            last_width = width
        out.extend(jpeg_segment(0xC4, bytes([table]) + lengths + ordered))
        return codes

    dc_codes = huffman(0x00, [(2, [6, 7, 5]), (5, [0, 1, 2, 3, 4, 8])] if progressive
                       else [(16, range(9))])
    # 4096 Y blocks use one EOB run with r=12; 1024 Cb/Cr blocks use r=10.
    ac_codes = huffman(0x10, [(4, [r << 4 for r in range(13)])] if progressive
                       else [(16, [0])])

    def sos(ids, start, end):
        return jpeg_segment(0xDA, bytes([len(ids)])
                            + bytes(v for cid in ids for v in (cid, 0))
                            + bytes([start, end, 0]))

    out += sos([cid for cid, _ in comps], 0, 0 if progressive else 63)
    entropy = JpegBits()
    prev = [0] * len(comps)
    for my in range(size // 16):
        for mx in range(size // 16):
            for cid, scale in comps:
                for dy in range(scale):
                    for dx in range(scale):
                        x, y = mx * scale + dx, my * scale + dy
                        n = ((x + 64 * y + 4096 * cid) * 0x7FEB352D) & 0xFFFFFFFF
                        n = ((n ^ (n >> 15)) * 0x846CA68B) & 0xFFFFFFFF
                        dc = ((n ^ (n >> 16)) % 127) - 63
                        delta = dc - prev[cid - 1]
                        prev[cid - 1] = dc
                        bits = abs(delta).bit_length()
                        entropy.put(*dc_codes[bits])
                        entropy.put(delta if delta >= 0 else delta + (1 << bits) - 1, bits)
                        if not progressive:
                            entropy.put(*ac_codes[0])
    out += entropy.finish()
    if progressive:
        for cid, scale in comps:
            out += sos([cid], 1, 63)
            entropy = JpegBits()
            run_bits = 12 if scale == 2 else 10
            entropy.put(*ac_codes[run_bits << 4])
            entropy.put(0, run_bits)
            out += entropy.finish()
    return bytes(out + b"\xff\xd9")


def sprite_png(indexed):
    width = height = 96
    palette = bytes(c for shade in range(256) for c in (shade, shade, shade))

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    def shade_at(x, y):
        # A nonlinear warp across columns, changing smoothly across rows.
        # This gives the RGB path useful two-dimensional predictor residuals.
        ridge = (x*x*9341 + x*756413) % 251
        return (ridge + 3*y + x*y//23) % 256

    scanlines = bytearray()
    if indexed:
        # The same raster in seven Adam7 passes (the v1 writer stores it raw).
        passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
                  (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
        for x0, y0, dx, dy in passes:
            for y in range(y0, height, dy):
                scanlines.append(0)  # PNG filter None
                scanlines += bytes(shade_at(x, y) for x in range(x0, width, dx))
    else:
        for y in range(height):
            scanlines.append(0)
            for x in range(width):
                scanlines += bytes([shade_at(x, y)]) * 3
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 3 if indexed else 2, 0, 0, int(indexed))
    chunks = [chunk(b"IHDR", ihdr)]
    if indexed:
        chunks.append(chunk(b"PLTE", palette))
    compressed = zlib_stored(scanlines)
    split = len(compressed) // 2
    chunks.extend([chunk(b"IDAT", compressed[:split]), chunk(b"IDAT", compressed[split:]),
                   chunk(b"IEND", b"")])
    return b"\x89PNG\r\n\x1a\n" + b"".join(chunks)


def schedule_docx(revision):
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    paragraph = f"<w:p><w:r><w:t>Workshop schedule revision {revision}</w:t></w:r></w:p>"
    slots = "".join(f"<w:p><w:r><w:t>Bench {i % 7}, calibration slot {i}</w:t></w:r></w:p>"
                    for i in range(120))
    members = {
        "[Content_Types].xml": (
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '</Types>'
        ),
        "_rels/.rels": (
            f'<Relationships xmlns="{rel_ns}"><Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="word/document.xml"/></Relationships>'
        ),
        "word/document.xml": f'<w:document xmlns:w="{w_ns}"><w:body>{paragraph}{slots}</w:body></w:document>',
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, content in members.items():
            info = zipfile.ZipInfo(name, (2023, 11, 14, 22, 13, 20))
            info.create_system = 3  # Unix, independent of generator host
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content.encode(), compress_type=zipfile.ZIP_STORED)
    return buf.getvalue()


def snapshot_tar(members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), FIXED_MTIME, 0o644
            archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def payloads():
    trace = bytearray()
    for i in range(2000):
        record = ('{"tick":%d,"bank":%d,"millivolts":%d,"sample":"workbench"}\n'
                  % (i, i % 11, 500 + i * 19 % 277))
        if len(trace) + len(record) > 65536:
            break
        trace += record.encode("ascii")
    if len(trace) < 65536:
        trace[-1:] = b" " * (65536 - len(trace)) + b"\n"
    mesh = []
    for y in range(33):
        for x in range(33):
            mesh.append(f"v {x} {y} {(x*x + y*y) % 31}\n")
    for y in range(32):
        for x in range(32):
            i = 1 + x + 33 * y
            mesh.append(f"f {i} {i+1} {i+34} {i+33}\n")
    baseline = jpeg_tiles(False)
    return {
        "atlas_panels.pdf": panel_pdf(),
        "contour_mesh.obj": ("# Synthetic contour surface\n" + "".join(mesh)).encode(),
        "grid_sprite_indexed.png": sprite_png(True),
        "grid_sprite_rgb.png": sprite_png(False),
        "kit_snapshot.tar": snapshot_tar([("trace.jsonl", trace), ("readme.txt", b"Fixture kit\n")]),
        "readings_f32.bin": b"".join(struct.pack("<f", (i % 97 - 50) / 8) for i in range(4096)),
        "schedule_a.docx": schedule_docx(1),
        "schedule_b.docx": schedule_docx(2),
        "tiles_baseline_sof0.jpg": baseline,
        "tiles_progressive_sof2.jpg": jpeg_tiles(True),
        "trace.jsonl": bytes(trace),
        "trace_backup.jsonl.gz": gzip_stored(trace),
    }


def build_writer(scratch):
    # Export writer source only. The imported archive is not read, extracted,
    # or provided to any part of the generator.
    code = subprocess.check_output(
        ["git", "archive", V1_WRITER, "Cargo.toml", "Cargo.lock", "crates"], cwd=HERE.parent
    )
    writer = scratch / "writer"
    with tarfile.open(fileobj=io.BytesIO(code)) as archive:
        archive.extractall(writer, filter="data")
    target = scratch / "target"
    subprocess.run(["cargo", "build", "--release", "--locked", "--offline",
                    "--target-dir", target, "-p", "prism-cli"], cwd=writer, check=True)
    return target / "release" / "prism"


def compare_file(path, expected):
    if path.read_bytes() != expected:
        raise SystemExit(f"{path.name}: differs from regenerated bytes")
    print(f"{path.name}: matches")


def verify_payloads(prism, scratch, files, manifest):
    """Validate the checked-in archive without the historical writer or Git."""
    extracted = scratch / "unpacked"
    archive = HERE / "demo_showcase.pzm"
    subprocess.run([prism, "verify", archive], check=True)
    index = json.loads(subprocess.check_output([prism, "inspect", archive, "--json"]))
    expected_index = sorted((name, hashlib.sha256(data).hexdigest(), len(data))
                            for name, data in files.items())
    actual_index = sorted((entry["path"], entry["sha256"], entry["size"])
                          for entry in index["files"])
    if index["file_count"] != len(files) or actual_index != expected_index:
        raise SystemExit("archive index differs from generated paths, lengths or SHA-256 digests")
    subprocess.run([prism, "unpack", archive, extracted], check=True)
    paths = {path.relative_to(extracted).as_posix(): path for path in extracted.rglob("*")}
    if paths.keys() != files.keys():
        raise SystemExit(f"unpacked path mismatch: missing {sorted(files.keys() - paths.keys())}, "
                         f"extra {sorted(paths.keys() - files.keys())}")
    for name in sorted(files):
        path = paths[name]
        if path.is_symlink() or not path.is_file():
            raise SystemExit(f"{name}: expected a regular file")
        compare_file(path, files[name])
    compare_file(HERE / "demo_showcase.sha256", manifest)
    print(f"Verified all {len(files)} generated payloads and their golden SHA-256 manifest.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true", help="compare regenerated files instead of writing")
    actions.add_argument("--verify-payloads", action="store_true",
                         help="check the shipped archive against generated inputs without Git history")
    parser.add_argument("--prism-bin", type=Path,
                        help="current CLI for --verify-payloads; otherwise the pinned v1.0 CLI")
    args = parser.parse_args()
    if args.verify_payloads and not args.prism_bin:
        parser.error("--verify-payloads requires --prism-bin")
    files = payloads()
    manifest = "".join(f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n"
                       for name in sorted(files)).encode("ascii")
    prism = args.prism_bin.resolve() if args.prism_bin else None
    with tempfile.TemporaryDirectory(prefix="prism-showcase-") as tmp:
        scratch = Path(tmp)
        if args.verify_payloads:
            verify_payloads(prism, scratch, files, manifest)
            return
        corpus = scratch / "corpus"
        corpus.mkdir()
        for name, content in files.items():
            (corpus / name).write_bytes(content)
        output = scratch / "demo_showcase.pzm"
        writer = prism or build_writer(scratch)
        subprocess.run([writer, "pack", corpus, output, "--level", "6"], check=True)
        for name, content in [(output.name, output.read_bytes()),
                              ("demo_showcase.sha256", manifest)]:
            path = HERE / name
            if args.check:
                compare_file(path, content)
            else:
                path.write_bytes(content)
                print(f"{name}: SHA-256 {hashlib.sha256(content).hexdigest()}")


if __name__ == "__main__":
    main()
