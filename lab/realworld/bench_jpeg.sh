#!/usr/bin/env bash
# Per-file JPEG recompression: prism pack (one file per archive) vs original
# size and jpegtran -optimize. Every archive is unpacked and compared.
# Usage: bench_jpeg.sh PRISM_BIN JPEG_DIR WORK_DIR [LEVEL]
set -euo pipefail
PRISM=$1; DIR=$2; WORK=$3; LEVEL=${4:-9}
rm -rf "$WORK"; mkdir -p "$WORK"
tot_in=0; tot_out=0; tot_opt=0
printf "%-26s %10s %10s %8s %10s %7s %s\n" file bytes prism saved jpegtran saved ok
for f in "$DIR"/*.jpg; do
  b=$(basename "$f"); in=$(stat -c %s "$f")
  mkdir -p "$WORK/in_$b"; cp "$f" "$WORK/in_$b/"
  t0=$(date +%s.%N)
  "$PRISM" pack "$WORK/in_$b" "$WORK/$b.pzm" --level "$LEVEL" >/dev/null 2>&1 || { echo "$b pack-failed"; continue; }
  t1=$(date +%s.%N)
  out=$(stat -c %s "$WORK/$b.pzm")
  "$PRISM" unpack "$WORK/$b.pzm" "$WORK/out_$b" >/dev/null 2>&1
  t2=$(date +%s.%N)
  cmp -s "$f" "$WORK/out_$b/$b" && ok=ok || ok=FAIL
  opt=$( (jpegtran -optimize -copy all "$f" 2>/dev/null || cat "$f") | wc -c)
  [ "$opt" -gt 0 ] || opt=$in
  printf "%-26s %10d %10d %7.2f%% %10d %6.2f%% %s enc=%.2fs dec=%.2fs\n" "$b" "$in" "$out" \
    "$(echo "100*($in-$out)/$in" | bc -l)" "$opt" "$(echo "100*($in-$opt)/$in" | bc -l)" "$ok" \
    "$(echo "$t1-$t0" | bc -l)" "$(echo "$t2-$t1" | bc -l)"
  tot_in=$((tot_in+in)); tot_out=$((tot_out+out)); tot_opt=$((tot_opt+opt))
done
printf "TOTAL %d -> %d (%.2f%% saved); jpegtran -optimize %d (%.2f%%)\n" "$tot_in" "$tot_out" \
  "$(echo "100*($tot_in-$tot_out)/$tot_in" | bc -l)" "$tot_opt" "$(echo "100*($tot_in-$tot_opt)/$tot_in" | bc -l)"
