#!/usr/bin/env bash
# Vault vs restic (max compression) vs tar+xz/zstd on a revision history.
# Usage: bench_history.sh PRISM_BIN HISTORY_DIR WORK_DIR
set -euo pipefail
PRISM=$1; HIST=$2; WORK=$3
rm -rf "$WORK"; mkdir -p "$WORK"
du_b() { du -sb "$1" | cut -f1; }
raw=$(du_b "$HIST")
# Prism Vault
"$PRISM" vault init "$WORK/vault" >/dev/null
t0=$(date +%s.%N)
for r in "$HIST"/rev*; do "$PRISM" vault snapshot "$WORK/vault" "$r" --label "$(basename "$r")" --json > "$WORK/vault_$(basename "$r").json"; done
t1=$(date +%s.%N)
vault=$(du_b "$WORK/vault")
peeled=$(python3 -c 'import json,glob,sys; t=[json.load(open(f)) for f in sorted(glob.glob(sys.argv[1]+"/vault_rev*.json"))]; print(sum(x.get("peeled_files",0) for x in t), sum(x.get("delta_chunks",0) for x in t))' "$WORK")
# restore check of every snapshot
for id in $("$PRISM" vault list "$WORK/vault" --json | python3 -c 'import json,sys; [print(s["id"]) for s in json.load(sys.stdin)["snapshots"]]'); do
  "$PRISM" vault verify "$WORK/vault" "$id" >/dev/null
done
"$PRISM" vault restore "$WORK/vault" HEAD "$WORK/restored" >/dev/null
diff -r "$WORK/restored" "$(ls -d "$HIST"/rev* | tail -1)" >/dev/null && rt=ok || rt=FAIL
# restic
export RESTIC_PASSWORD=bench
restic init -q --repo "$WORK/restic" >/dev/null
t2=$(date +%s.%N)
for r in "$HIST"/rev*; do (cd "$r" && restic -q --repo "$WORK/restic" backup --compression max . >/dev/null); done
t3=$(date +%s.%N)
restic_sz=$(du_b "$WORK/restic")
tar -C "$HIST" -cf "$WORK/all.tar" .
xz -9e -T1 -k -c "$WORK/all.tar" > "$WORK/all.tar.xz"
zstd -q -19 --long=27 -T1 -c "$WORK/all.tar" > "$WORK/all.tar.zst"
"$PRISM" pack "$HIST" "$WORK/all.pzm" --level 9 >/dev/null
printf '%s\n' "raw=$raw" "vault=$vault vault_s=$(echo "$t1-$t0"|bc) peeled/files=$peeled restore=$rt" \
  "restic_max=$restic_sz restic_s=$(echo "$t3-$t2"|bc)" \
  "tar_xz9e=$(stat -c%s "$WORK/all.tar.xz") tar_zstd19long=$(stat -c%s "$WORK/all.tar.zst") prism_pack_l9=$(stat -c%s "$WORK/all.pzm")"
