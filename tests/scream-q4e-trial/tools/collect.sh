#!/usr/bin/env bash
# Collect all q4e trial artifacts into one summary — run after the manual test, or let the
# ops agent run it when you report back. Everything it needs is already written by the RUNBOOK steps.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
D=/mnt/fast_scratch/scream-q4e-trial
echo "== trial files (newest first) =="
ls -lt "$HERE/results" "$D/logs" 2>/dev/null | head -30
echo
echo "== bench results (measured vs Scream's published qwen4_35b_q4e) =="
f=$(ls -t "$HERE"/results/q4e-pyrite-*.json 2>/dev/null | head -1)
if [ -z "${f:-}" ]; then echo "  (no bench JSON in $HERE/results yet)"; else
  echo "  file: $f"
  python3 - "$f" <<'EOF'
import json, sys
sys.path.insert(0, "/home/siderealyear/llama.cpp/tests/scream-q4e-trial/Scream-P100/bench")
from bench import REFERENCE
d = json.load(open(sys.argv[1]))
ours = d.get("ours")
ref = REFERENCE.get(ours, {})
rows = []
if "fresh" in d:  rows.append(("fresh",        d["fresh"].get("tok_s"),      ref.get("fresh"),       "tok/s"))
if "edit" in d:
    rows.append(("edit py",   d["edit"].get("py"),          ref.get("edit_py"),    "tok/s"))
    rows.append(("edit md",   d["edit"].get("md"),          ref.get("edit_md"),    "tok/s"))
if "long" in d:
    rows.append(("long read", d["long"].get("read_tok_s"),  ref.get("long_read"),  "tok/s"))
    rows.append(("long write",d["long"].get("write_tok_s"), ref.get("long_write"), "tok/s"))
if "medium" in d:
    meds = ref.get("medium", {})
    for chars in sorted(set(meds) | {int(k) for k in d["medium"]}):
        v = d["medium"].get(str(chars), {})
        rows.append(("medium %dk ch" % (chars // 1000), v.get("tok_s"), meds.get(chars), "tok/s"))
if "image" in d:
    rows.append(("image first", d["image"].get("first_s"),     ref.get("image_first_s"), "s"))
    rows.append(("image write", d["image"].get("write_tok_s"), ref.get("image_write"),   "tok/s"))
print("  ours-reference: %s   (run started %s, finished %s)" % (ours, d.get("started"), d.get("finished")))
print("  %-16s %12s %12s  %s" % ("test", "ours(pyrite)", "theirs", "unit"))
for name, m, t, unit in rows:
    if m is None: continue
    mark = ""
    if t:
        if unit == "s":   mark = "" if m <= t else "  <-- slower than theirs"
        else:             mark = "" if m >= t * 0.98 else "  <-- slower than theirs"
    if t:
        print("  %-16s %12g %12g  %s%s" % (name, m, t, unit, mark))
    else:
        print("  %-16s %12g      -       %s" % (name, m, unit))
EOF
fi
echo
echo "== 4-concurrent results =="
c=$(ls -t "$HERE"/results/conc4-*.json 2>/dev/null | head -4)
[ -n "${c:-}" ] && echo "$c" | sed 's/^/  /' || echo "  (none)"
echo
echo "== server log tail =="
l=$(ls -t "$D"/logs/run-*.log 2>/dev/null | head -1)
[ -n "${l:-}" ] && { echo "  $l:"; tail -5 "$l" | sed 's/^/    /'; } || echo "  (no run log)"
echo
echo "== process/port state =="
pgrep -af 'serve_qwen4|q4e|serve/server.py' || echo "  (no q4e processes)"
ss -tln 2>/dev/null | grep 8210 || echo "  (8210 not listening)"
echo
echo "== card + RAM state =="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
free -g | grep Mem | sed 's/^/  /'
