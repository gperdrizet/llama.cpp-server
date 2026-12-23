#!/usr/bin/env bash
# Four concurrent chat completions against a running q4e server — Scream's headline claim is
# "4 concurrent chats", so this measures exactly that on pyrite's cards.
#
#   bash tools/concurrent4.sh [url]     (default http://127.0.0.1:8210)
#
# Output: results/conc4-<stamp>-{0..3}.json (raw responses) + per-slot token counts + wall time.
set -euo pipefail
URL=${1:-http://127.0.0.1:8210}
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=$HERE/results
mkdir -p "$OUT"
MODEL=$(curl -sf "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
echo "url: $URL  model: $MODEL"
PROMPTS=(
 "Explain how a B-tree index works, with an example. About 150 words."
 "Write a Python function that parses a crontab line into fields, with docstring and three usage examples."
 "Summarize the trade-offs between LSM-trees and B-trees for a write-heavy workload. About 150 words."
 "Write a 60-word explanation of why 0.1+0.2 != 0.3 in floating point, then the correct check using Decimal."
)
STAMP=$(date +%Y%m%d-%H%M%S)
t0=$(date +%s.%N)
pids=()
for i in 0 1 2 3; do
  python3 - "$URL" "$MODEL" "$OUT/conc4-$STAMP-$i.json" "${PROMPTS[$i]}" <<'EOF' &
import json, sys, urllib.request
url, model, out, prompt = sys.argv[1:5]
req = urllib.request.Request(url + "/v1/chat/completions",
    data=json.dumps({"model": model, "temperature": 0, "max_tokens": 256,
                     "messages": [{"role": "user", "content": prompt}]}).encode(),
    headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=600) as r:
    open(out, "wb").write(r.read())
EOF
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
t1=$(date +%s.%N)
awk -v a="$t0" -v b="$t1" 'BEGIN{printf "wall: %.1f s (4 concurrent requests, 256 tokens max each)\n", b-a}'
for i in 0 1 2 3; do
  python3 -c '
import json,sys
d=json.load(open(sys.argv[1])); u=d.get("usage",{})
print("  slot %s: %s completion tokens (%s prompt tokens)" % (sys.argv[1][-4], u.get("completion_tokens","?"), u.get("prompt_tokens","?")))' \
    "$OUT/conc4-$STAMP-$i.json"
done
[ "$fail" = 0 ] || { echo "FAIL: one or more concurrent requests failed"; exit 1; }
