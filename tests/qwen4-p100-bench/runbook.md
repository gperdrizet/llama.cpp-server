# Qwen4-35B-A3B on 2× P100 — benchmark runbook

Owner-driven execution SOP. Everything here is reproducible from the pinned
sources in this repo; nothing requires edits outside the commands listed.

**Matrix (performance only — intelligence evals are a later phase):**

| Arm | Model | Engine | Level | Port |
|-----|-------|--------|-------|------|
| A | Qwen4-35B-A3B UD-Q4_K_XL | q4e/Strata (pinned `a12ca01`/`c62d5e3`) | engine (`bench/bench.py`) | — |
| B | Qwen4-35B-A3B UD-Q4_K_XL | q4e/Strata, MTP **on** and **off** | serving (`drive.py`) | 8081 |
| C | Qwen4-35B-A3B UD-Q4_K_XL | upstream llama.cpp `server-cuda-v1.1.1` | engine (`llama-bench`) + serving | 8082 |
| D | Qwen3.8-27B UD-Q4_K_M | upstream llama.cpp `server-cuda-v1.1.0` (as sunset) | engine (`llama-bench`, Nov-2026 pattern) + serving | 8083 |

**Warnings, read first:**
- Stopping `scream-q4e` takes down the assistant (Wren runs on it) and any
  in-flight queue job. The owner drives this window; the assistant is not
  available until the engine is back.
- The queue must be paused first or watchers will dispatch jobs at a dead
  endpoint: `~/.openclaw/queue/bin/q pause "qwen4 bench window"`.
- `bench/bench.py` must run **once per fresh engine load** — the expert cache
  adapts, so a second run on the same load reads faster. Reload between arms.
- Arms C/D share the two P100s with nothing else; run them only while
  `scream-q4e` is stopped (engines are mutually exclusive on this box).

## 0. Preflight (any time, no downtime)

```bash
cd ~/llama.cpp/tests/qwen4-p100-bench
# smoke: 2 requests against the live engine, ~seconds of GPU time
python3 drive.py --url http://100.64.0.2:8081/v1 --mode decode --max-tokens 64 \
  --arm smoke --out /tmp/smoke.jsonl
# metrics endpoint sanity
python3 collect_metrics.py scrape --url http://100.64.0.2:8081/metrics/prometheus \
  --out /tmp/m0.json
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
~/.openclaw/queue/bin/q status
```

## 1. Phase 1 — live-service probe (optional, no downtime)

Shares the GPUs with real traffic; label results `production-adjacent`.
Keep it light (concurrency ≤ 4):

```bash
for m in ttft decode context vision; do
  python3 drive.py --url http://100.64.0.2:8081/v1 --mode $m \
    --arm live-probe --host-tag "production-adjacent" \
    --out results/phase1-live.jsonl --summary-out results/phase1-live.md
done
python3 drive.py --url http://100.64.0.2:8081/v1 --mode concurrency --n 4 \
  --arm live-probe --host-tag "production-adjacent" \
  --out results/phase1-live.jsonl --summary-out results/phase1-live.md
```

## 2. Phase 2 window — start

```bash
~/.openclaw/queue/bin/q pause "qwen4 bench window"
docker stop scream-q4e
mkdir -p results/metrics
```

## 3. Arm A — q4e engine-level (`bench.py`, fresh load, run once)

```bash
docker start scream-q4e
# wait for load (36 GB from /mnt/fast_scratch; poll until "loaded")
until curl -sf http://100.64.0.2:8081/v1/models | grep -q '"value": "loaded"'; do
  sleep 10; echo -n .; done; echo
python3 /opt/scream/src/scream-p100/bench/bench.py \
  --strata-dir /opt/scream/src/strata \
  --url http://100.64.0.2:8081 --wait \
  --out results/arm-a-q4e-benchpy.json
docker stop scream-q4e   # back to exclusive for the next arms
```

Note: `/opt/scream/src/strata` is pinned at `c62d5e3` = Strata v0.2.9, exactly
what `bench.py` validates against. If it complains, pass `--any-commit` and
record that you did.

## 4. Arm B — q4e serving-level, MTP on/off

**B1 (MTP on — current profile):**

```bash
docker start scream-q4e
until curl -sf http://100.64.0.2:8081/v1/models | grep -q '"value": "loaded"'; do
  sleep 10; done
python3 collect_metrics.py scrape --url http://100.64.0.2:8081/metrics/prometheus \
  --out results/metrics/b1-before.json
for m in ttft decode context vision; do
  python3 drive.py --url http://100.64.0.2:8081/v1 --mode $m \
    --arm q4e-mtp-on --out results/arm-b-serving.jsonl \
    --summary-out results/arm-b-serving.md
done
python3 drive.py --url http://100.64.0.2:8081/v1 --mode concurrency --n 4 \
  --arm q4e-mtp-on --out results/arm-b-serving.jsonl \
  --summary-out results/arm-b-serving.md
python3 collect_metrics.py scrape --url http://100.64.0.2:8081/metrics/prometheus \
  --out results/metrics/b1-after.json
docker stop scream-q4e
```

**B2 (MTP off):** edit the profile, reload, measure, restore.

```bash
cp /opt/scream/data/profile.json /opt/scream/data/profile.json.bak-mtp-off
python3 - <<'EOF'
import json
p = "/opt/scream/data/profile.json"
d = json.load(open(p))
a = d["args"]
remove = {"--mtp", "nextn", "--draft-vocab", "/opt/scream/engine/data/draft_vocab_sl.bin"}
# remove flag + its value pair
out, i = [], 0
while i < len(a):
    if a[i] in ("--mtp", "--draft-vocab"):
        i += 2; continue
    out.append(a[i]); i += 1
d["args"] = out
json.dump(d, open(p, "w"), indent=2)
print("args now:", out)
EOF
docker start scream-q4e
until curl -sf http://100.64.0.2:8081/v1/models | grep -q '"value": "loaded"'; do
  sleep 10; done
# same drive.py loop as B1, with --arm q4e-mtp-off
python3 collect_metrics.py scrape --url http://100.64.0.2:8081/metrics/prometheus \
  --out results/metrics/b2-before.json
# ...run the B1 loop with --arm q4e-mtp-off...
python3 collect_metrics.py scrape --url http://100.64.0.2:8081/metrics/prometheus \
  --out results/metrics/b2-after.json
docker stop scream-q4e
mv /opt/scream/data/profile.json.bak-mtp-off /opt/scream/data/profile.json  # RESTORE
diff <(python3 -c "import json;print(json.dumps(json.load(open('/opt/scream/data/profile.json'))['args']))") \
     <(git -C ~/llama.cpp show HEAD:tests/qwen4-p100-bench/profile-args-reference.json) || \
  echo "WARNING: profile args differ from reference — inspect before resuming"
```

(`--spec 2 --lookup 15` stay in the MTP-off arm: prompt-lookup drafting is
input-dependent and not the MTP experiment. Record this in the blog.)

## 5. Arm C — Qwen4 on upstream llama.cpp

```bash
docker run -d --name bench-llama-q4 --network llm-network \
  -v /mnt/fast_scratch/llama-models:/models:ro -p 127.0.0.1:8082:8080 \
  ghcr.io/ggml-org/llama.cpp:server-cuda-v1.1.1 \
  -m /models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --host 0.0.0.0 --port 8080 -c 32768 -ngl 99 --split-mode tensor \
  --cache-type-k q8_0 --cache-type-v q8_0
docker logs -f bench-llama-q4   # watch: arch support? OOM?
```

- **If it fails to load** (unknown architecture, or OOM — weights are ~36 GB
  on disk vs 32 GB VRAM total): capture the error to
  `results/arm-c-llama-cpp-FAILURE.txt`. That outcome is itself a blog finding
  ("this is why q4e exists"). Then try the fallbacks below and record each.
- Fallback 1 (smaller context): `-c 8192`. Fallback 2 (partial offload):
  lower `-ngl` until it fits; record the layer count. Fallback 3: none — the
  arm is a documented failure.
- If it loads: same `drive.py` loop as B1 against
  `http://127.0.0.1:8082/v1` with `--arm llama-cpp-qwen4`, plus an
  engine-level sweep:

```bash
docker run --rm --gpus all -v /mnt/fast_scratch/llama-models:/models \
  ghcr.io/ggml-org/llama.cpp:full-cuda \
  -m /models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --output-format jsonl -c 32768 -t 12 --flash-attn on \
  --device CUDA0,CUDA1 --n-gpu-layers -1 --split-mode tensor \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  -npp 1024,2048,4096,8192,16384,32768 -ntg 256 -npl 1 \
  --batch-size 8192 --ubatch-size 1024 > results/arm-c-llama-bench.jsonl
docker rm -f bench-llama-q4
```

## 6. Arm D — Qwen3.8-27B baseline on llama.cpp (Nov-2026 methodology)

Engine-level first (same flags as the `llama-bench-19` container from Nov, so
numbers are comparable to the pre-sunset record):

```bash
docker run --rm --gpus all -v /mnt/fast_scratch/llama-models:/models \
  ghcr.io/ggml-org/llama.cpp:full-cuda \
  -m /models/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --output-format jsonl -c 131072 -t 12 --flash-attn on \
  --device CUDA0,CUDA1 --n-gpu-layers -1 --split-mode tensor \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  -npp 1024,2048,4096,8192,16384,32768,65536,131072 -ntg 256 -npl 1 \
  --batch-size 8192 --ubatch-size 1024 > results/arm-d-llama-bench.jsonl
```

Then serving-level (image = the exact sunset `llama-cuda` image):

```bash
docker run -d --name bench-llama-27b --network llm-network \
  -v /mnt/fast_scratch/llama-models:/models:ro -p 127.0.0.1:8083:8080 \
  ghcr.io/ggml-org/llama.cpp:server-cuda-v1.1.0 \
  -m /models/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --host 0.0.0.0 --port 8080 -c 32768 -ngl 99 --split-mode tensor \
  --cache-type-k q8_0 --cache-type-v q8_0
# drive.py loop vs http://127.0.0.1:8083/v1, --arm llama-cpp-qwen38
docker rm -f bench-llama-27b
```

## 7. Teardown & restore

```bash
docker ps -a --format '{{.Names}}' | grep bench-llama | x -r docker rm -f
docker start scream-q4e
until curl -sf http://100.64.0.2:8081/v1/models | grep -q '"value": "loaded"'; do
  sleep 10; done
curl -s http://100.64.0.2:8081/v1/models | python3 -m json.tool | head -8
~/.openclaw/queue/bin/q resume
~/.openclaw/queue/bin/q render
# confirm LiteLLM router healthy (liveliness needs no auth):
curl -s http://127.0.0.1:8502/health/liveliness; echo
```

If anything looks wrong with the engine, the cutover SOP is §9 of
`tests/scream-q4e-trial/DEPLOY.md`; full redeploy is
`ansible-playbook playbooks/deploy_llm_stack.yml`.

## 8. Results handling

- Raw outputs: `results/*.jsonl`, `results/*.json`, `results/metrics/*.json` —
  commit them (repo convention: `tests/results/` holds raw records).
- Summaries: `results/*.md` — commit; these feed `BLOG-DRAFT.md`.
- Every record carries `arm`, `url`, `model`, `ts` — no manual labeling needed.
- `profile-args-reference.json` records the exact `args` array the MTP-on
  profile had at bench time (commit it before the window starts).
