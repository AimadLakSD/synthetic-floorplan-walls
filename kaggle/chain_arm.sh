#!/bin/sh
# Push one arm notebook, wait (status every 10 min, up to 8 h in the queue), download its output.
#   chain_arm.sh KERNEL_DIR OUT_DIR KEYS_DIR [DELAY_MIN=0]
# KEYS_DIR holds kaggle.json, or access_token + username (the newer kind). DELAY_MIN: wait before the push
# (pushes on different accounts are kept at least 15 minutes apart).
K="${KAGGLE_BIN:-kaggle}"
DIR="$1"; OUT="$2"; H="$3"; DELAY="${4:-0}"
ID="$(grep -o '"id": "[^"]*"' "$DIR/kernel-metadata.json" | cut -d'"' -f4)"
[ -n "$ID" ] || { echo "no id in $DIR/kernel-metadata.json"; exit 1; }
export KAGGLE_CONFIG_DIR="$H"
if [ -f "$H/kaggle.json" ]; then :
elif [ -f "$H/access_token" ] && [ -f "$H/username" ]; then export KAGGLE_API_TOKEN="$H/access_token"
else echo "stop: $H holds neither kaggle.json nor access_token + username"; exit 1; fi
st() { "$K" kernels status "$ID" 2>&1 | grep -oE 'KernelWorkerStatus\.[A-Z]+' | head -1; }
say() { echo "$(date '+%d %b %H:%M') $ID: $*"; }
[ "$DELAY" -gt 0 ] && sleep $((DELAY * 60))
P="$("$K" kernels push -p "$DIR" --accelerator NvidiaTeslaT4 2>&1 | tail -1 | cut -c1-200)"
say "push: $P"
echo "$P" | grep -q "successfully pushed" || { say "stop: push refused"; exit 5; }
sleep 300
q=0; prev=""
while :; do
  s="$(st)"
  [ "$s" != "$prev" ] && say "$s"; prev="$s"
  echo "$s" | grep -qE 'COMPLETE|ERROR|CANCEL' && break
  if echo "$s" | grep -q QUEUED; then q=$((q + 1)); [ $q -ge 48 ] && { say "stop: still QUEUED after 8 hours"; exit 2; }; fi
  sleep 600
done
sleep 60
mkdir -p "$OUT"
"$K" kernels output "$ID" -p "$OUT" > /dev/null 2>&1
find "$OUT" -name results.json | sort | head -12
[ -f "$OUT/NO_GPU.txt" ] && { say "stop: no GPU in that session"; exit 3; }
say "done ($s)"
echo "$s" | grep -q COMPLETE || exit 4
