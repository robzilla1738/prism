#!/bin/bash
# Compare the Prism stream codec (`prism compress`, .pzs) with gzip, zstd,
# Brotli and xz on one input file, verifying every round trip byte for byte.
#
# usage:
#   lab/realworld/bench_codecs.sh timed INPUT_FILE   # name size enc_s dec_s ok
#   lab/realworld/bench_codecs.sh sizes INPUT_FILE   # one line of sizes (web assets)
#
# Env: PRISM (default target/release/prism), WORK (default a fresh temp dir).
# Timings are wall-clock including file IO, single-threaded unless the name
# says -T4. Run on an otherwise idle machine.
set -u
MODE=$1; IN=$2
PRISM=${PRISM:-$(cd "$(dirname "$0")/../.." && pwd)/target/release/prism}
WORK=${WORK:-$(mktemp -d)}
O=$WORK/o; RT=$WORK/rt
now() { date +%s.%N; }

run() { # name enc_cmd dec_cmd
  local name=$1 enc=$2 dec=$3 s e s2 e2 ok
  s=$(now); bash -c "$enc" || return 1; e=$(now)
  s2=$(now); bash -c "$dec" || return 1; e2=$(now)
  ok=$(cmp -s "$IN" "$RT" && echo ok || echo MISMATCH)
  if [ "$MODE" = timed ]; then
    echo "$name $(stat -c %s "$O") $(echo "$e - $s" | bc) $(echo "$e2 - $s2" | bc) $ok"
  else
    [ "$ok" = ok ] || echo "MISMATCH $name" >&2
    printf ' %9s' "$(stat -c %s "$O")"
  fi
  rm -f "$O" "$RT"
}

if [ "$MODE" = timed ]; then
  for l in 1 6 9; do run gzip-$l "gzip -$l -c $IN > $O" "gzip -dc $O > $RT"; done
  for l in 1 3 6 9 12 15 19; do run zstd-$l "zstd -q -$l -T1 -c $IN > $O" "zstd -q -d -c $O > $RT"; done
  run zstd-19-T4 "zstd -q -19 -T4 -c $IN > $O" "zstd -q -d -c $O > $RT"
  run zstd-22-ultra-long "zstd -q --ultra -22 --long=27 -T4 -c $IN > $O" "zstd -q -d --long=27 -c $O > $RT"
  for q in 1 5 9 11; do run brotli-$q "brotli -q $q -c $IN > $O" "brotli -d -c $O > $RT"; done
  run xz-6 "xz -6 -T1 -c $IN > $O" "xz -dc $O > $RT"
  run xz-9e-T4 "xz -9e -T4 -c $IN > $O" "xz -dc $O > $RT"
  for spec in "1 1" "3 1" "6 1" "9 1" "1 4" "6 4" "9 4"; do
    set -- $spec
    run prism-$1-T$2 "$PRISM compress $IN $O -$1 -T $2 -f >/dev/null 2>&1" "$PRISM decompress $O $RT -f >/dev/null 2>&1"
  done
else
  printf '%-28s %9s' "$(basename "$IN")" "$(stat -c %s "$IN")"
  run gzip-6 "gzip -6 -c $IN > $O" "gzip -dc $O > $RT"
  run gzip-9 "gzip -9 -c $IN > $O" "gzip -dc $O > $RT"
  run br-5 "brotli -q 5 -c $IN > $O" "brotli -d -c $O > $RT"
  run br-11 "brotli -q 11 -c $IN > $O" "brotli -d -c $O > $RT"
  run zstd-3 "zstd -q -3 -c $IN > $O" "zstd -q -d -c $O > $RT"
  run zstd-19 "zstd -q -19 -c $IN > $O" "zstd -q -d -c $O > $RT"
  run xz-9e "xz -9e -c $IN > $O" "xz -dc $O > $RT"
  for l in 1 3 6 9; do
    run pz-$l "$PRISM compress $IN $O -$l -T 1 -f >/dev/null 2>&1" "$PRISM decompress $O $RT -f >/dev/null 2>&1"
  done
  echo
fi
