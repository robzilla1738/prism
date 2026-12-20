# Non-tabular benchmark inputs

We selected eight complete files by format and availability before running compression tests. We designated three for development and reserved five for evaluation. This small sample emphasizes raw images. Three files share a source, and one file each represents prose, executable code and an already compressed photo. Report individual results alongside any aggregate. After a result informs tuning, treat that file as development data for later versions.

| Split | File | Bytes | Source and format |
|---|---|---:|---|
| Development | tulips.pgm | 262,159 | [CharLS](https://github.com/team-charls/charls/tree/9c0a42b0d89432dbc4880b1e574711c9559198d8/test/data), 512 × 512 grayscale P5 |
| Development | ordinary.bmp | 391,734 | [OpenCV read/write tests](https://github.com/opencv/opencv_extra/tree/5dad57044cd490f4c39c8be8a0e54b4bdceba798/testdata/highgui/readwrite), 480 × 272 uncompressed 24-bit BMP |
| Development | pg1342.txt | 772,386 | Jane Austen, [Pride and Prejudice](https://www.gutenberg.org/ebooks/1342), public domain in the US, Project Gutenberg UTF-8 edition including header, footer and CRLF endings |
| Holdout | group.pgm | 307,215 | [OpenCV Haar cascade tests](https://github.com/opencv/opencv_extra/tree/5dad57044cd490f4c39c8be8a0e54b4bdceba798/testdata/gpu/haarcascade), 640 × 480 grayscale P5 |
| Holdout | testorig.ppm | 101,484 | [libjpeg-turbo test images](https://github.com/libjpeg-turbo/libjpeg-turbo/tree/a09e1684e478f24a7d37b2413e4e4367b0157541/testimages), 227 × 149 RGB P6 |
| Holdout | QCIF_00.bmp | 76,086 | [OpenCV Python tests](https://github.com/opencv/opencv_extra/tree/5dad57044cd490f4c39c8be8a0e54b4bdceba798/testdata/python/images), first QCIF frame, 176 × 144 uncompressed 24-bit BMP |
| Holdout | sqlite3.exe | 3,734,016 | [SQLite 3.45.3](https://sqlite.org/releaselog/3_45_3.html), Windows x64 command-line program extracted from the official tools ZIP and read solely as bytes |
| Holdout | kodim01.png | 736,501 | First image in Rich Franzen’s [Kodak lossless suite](https://r0k.us/graphics/kodak/), 768 × 512 RGB PNG |

The [manifest](manifest.tsv) records original URLs, the ZIP member where applicable and each benchmark input’s SHA-256. We preserved original bytes including image headers and verified each digest against a second download. Project Gutenberg can revise its text at the same URL. A changed digest identifies a different benchmark input.

## Reproduce

From the repository root, run the shared fetcher with this manifest. The command verifies cached files or downloads missing ones.

```sh
python3 lab/realworld/production/fetch.py target/nontable --manifest lab/realworld/nontable/manifest.tsv
```

## Results for the [3333554 raster preset](https://github.com/robzilla1738/prism/tree/3333554)

The [full report](results/summary.md) includes [raw timings](results/raw) and [versions](results/environment.txt). The opt-in raster preset compresses the original with LZX 6. On a supported image it also splits color planes, predicts neighboring values and compresses the residuals with LZX 6. Both passes and the size decision count toward encode time. It uses ordinary LZX when smaller or tied and on unsupported files. The text, executable and PNG are fallback controls.

On Apple M5 Max, the preset reduced four of five raw images versus ordinary LZX 6. On the held-out `testorig.ppm`, the full frame was 44,636 bytes versus 81,352 for Zstandard 3. Prism encoded that file at 33 MB/s versus 342 MB/s for Zstandard 3. Across all eight files, seven outputs were smaller than Zstandard 3. Zstandard 3 encoded all eight faster. Against Brotli 11, Prism encoded faster on all eight files but produced smaller output on only three. None achieved simultaneous 10× size and encoding gains against any tested baseline. The [table speed study](../speed/METHOD.md) covers a different preset and workload.

Use the [production protocol](../production/README.md) with a fresh output directory and the raster option below. This measures the current checkout. The empty third argument selects every manifest entry. All seven codecs get one warmup and three measured rounds per file with byte verification on every decode.

```sh
bash lab/realworld/production/run.sh target/image-run target/nontable '' --raster
python3 lab/realworld/production/summary.py target/image-run --preset raster:6
```
