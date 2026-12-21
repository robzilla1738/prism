set -eu
.venv/bin/python -u compare.py "${DATA_DIR:-$REPO/target/holdout-v4-data}" 3 >zipnn.csv
"${PRISM_BENCH:-$REPO/target/w-holdout4/inmem_bench_p9}" --rounds 3 --warmup 1 --seed 20261402 --shuffle-files --codecs v7:auto,zstd:3 --manifest tensors.tsv --data-dir "${DATA_DIR:-$REPO/target/holdout-v4-data}" --csv prism.csv --summary prism.md > prism.log 2>&1
.venv/bin/python summary.py
