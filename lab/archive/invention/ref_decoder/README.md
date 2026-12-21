# Prism Archive Reference Decoder (`ref_decode_pzx1.py`)

Minimal, deterministic Python 3 reference decoder and conformance fixture suite for the 4 core Cycle 1–5 wire formats (`#304`). All fixtures are synthetic-only (`0` external/licensed data).

## Run

```bash
python3 /Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/ref_decoder/ref_decode_pzx1.py --verify
```

To regenerate the `.bin` fixtures and `vectors.json` from the standalone safe-Rust encoders in `../bin/` and the `C03 v3` empirical-tree-delta encoder:

```bash
python3 /Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/invention/ref_decoder/generate_vectors.py
```

## Formats & Conformance Vectors

| Vector ID | Format | Source Encoder | Raw (B) | Encoded (B) | SHA-256 (prefix) | What the Vector Exercises |
| --- | --- | --- | ---: | ---: | --- | --- |
| `synth_f64_stride8` | `A6B3` | `../bin/proto_a06_a12_blind enc plain` | `4,099` | `3,098` | `e92d2f066f5e` | `stride=8`, `skip=3`, `zm=1` (`31/512` zero rows), modes `0` (delta+RLE0), `3` (raw), `4` (o0) |
| `synth_csv_64r` | `CVN3` | `../bin/proto_cvna_tiny enc` | `2,228` | `276` | `ad1e13744f1c` | Zero row sorting, `8` cols × `64` rows, `pre=35` header, `suf=9` trailing line, `num` delta (`kind=1`, `sc=0/1`), `cat`, `ndict` |
| `synth_wav_chirp` | `FLC4` | `../bin/proto_wav_flac_lpc4 enc 512` | `4,150` | `2,087` | `c3f5d98a2d69` | `16`-bit mono `16 kHz` PCM chirp (`bs=512`), `44 B` RIFF header + `10 B` trailing `JUNK` chunk |
| `synth_deflate_2s` | `C3V3` | `generate_vectors.py` (`C03 v3` wire) | `717` | `1,871` | `96156d496da9` | `2` raw DEFLATE streams (dynamic Huffman, canonical CL-RLE) sharing persistent 32-bit RC state |

## Notes & Scope Limits

- **Dependencies:** `A6B3`/`A6BR`, `CVN3`/`CVNR`, and `FLC4` decoders are pure Python 3 stdlib. `C3V3` lazily imports sibling `../proto_c03_cross_stream_deflate.py` and `../exp_c03_v3_emp_tree.py` for the shared range coder, package-merge length predictor, and RFC 1951 serializer.
- **`C3V3` fixture size:** `vec_c3v3.bin` stores `payload_hex` and JSON `tokens` inside its `zlib`-compressed metadata blob so this conformance vector isolates and tests the empirical-tree-delta + canonical CL-RLE + persistent RC wire stage directly; it does **not** represent `C03 v3`'s compressed archive size.
- **Corruption rejection:** `--verify` checks exact length + SHA-256, `50%` truncation rejection, and mid-payload `0x5A` bit-flip rejection for all 4 vectors (`4/4 PASS`). Note that `C3V3`'s bare prototype `RangeEncoder.finish()` appends `2` trailing flush bytes (`rc[37..38]` of `39`) that are unconsumed after the final symbol (`rc[0..36]` all reject); production containers wrap streams with integrity checksums.
- **Unexercised decoder branches:** `A6B3` modes `1`, `2`, `5` and `CVN3` `raw` / `num` kinds `2..6` are implemented in `ref_decode_pzx1.py` but not all triggered by the single compact fixture per format.
- **Directory footprint:** `72 KB` total excluding `__pycache__` (`< 100 KB`; `7,332 B` across the four `.bin` fixtures).
