# RUNBOOK — first q4e run on pyrite (owner runs; ~20 min, production Qwen inference DOWN the whole time)

Prereqs already done (see README.md Status log): engine built, setup complete (`--check` = 0 steps),
models SHA-verified. llama-cuda has **no published host ports** (gateway reaches it over the docker
bridge), so q4e on host port 8210 cannot conflict with anything. Host `:8080` is the optuna
dashboard; `:8180` is taken — hence 8210.

## 1. Stop llama-cuda (production Qwen inference goes down here)

```bash
docker stop llama-cuda
# cards free when both read ~0 MiB:
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
```

## 2. Start q4e (engine load ~5 min per their docs) — MUST include `Q4E_XCHG=host`

> **HARD REQUIREMENT — `Q4E_XCHG=host` in the launch environment. Do not omit it.**
>
> 2026-12-23 11:18: the first run (without it) forked q4e's P2P check, which did a card-to-card
> DMA write. pyrite's kernel cmdline has no `iommu=pt`, so the Intel VT-d IOMMU blocked the peer
> write → `Xid 31` (MMU fault) and `Xid 154` (Node Reboot Required) on **both** P100s → host-wide
> `CUDA_ERROR_UNKNOWN` (999) for every CUDA consumer, llama-cuda included. The engine's own
> `p2p_check` then saw the zeros and died; llama-cuda could not load any model afterwards until
> the host was rebooted (done 12:20). Full post-mortem:
> `results/2026-12-23-q4e-p2p-iommu-cuda-failure.md`.
>
> With `Q4E_XCHG=host`, `p2p_check()` returns before forking (`src/q4e.cu:1643`) and the engine
> sets `p2p=false` (`src/q4e.cu:1829`): no `cudaDeviceEnablePeerAccess`, no peer DMA, exchanges
> through page-locked host memory. Expected cost: ~0–5% (engine's own note: 8.85 vs 9.08 ms per
> exchange step on the author's board; on pyrite the cards are PHB — no true P2P path — so the
> engine would auto-fall-back to host memory here even if P2P were allowed). Do NOT use
> `Q4E_P2P_PROBE=0` / `Q4E_P2P_CHECK=0` instead: they skip the probe but leave `p2p=true`, and
> the main engine would do the same peer DMA and fault the driver again.

Pre-flight (must print `iommu=pt: ABSENT` — if it ever prints PRESENT, phase 2 has happened and
the plain P2P path may be re-evaluated):

```bash
tr ' ' '\n' < /proc/cmdline | grep -q '^iommu=pt$' && echo "iommu=pt: PRESENT" || echo "iommu=pt: ABSENT"
```

```bash
cd /home/siderealyear/llama.cpp/tests/scream-q4e-trial/Scream-P100
mkdir -p /mnt/fast_scratch/scream-q4e-trial/results
Q4E_XCHG=host nohup bash run.sh /mnt/fast_scratch/scream-q4e-trial --port 8210 \
  > /mnt/fast_scratch/scream-q4e-trial/logs/run-$(date +%Y%m%d-%H%M).log 2>&1 &
echo $! > /mnt/fast_scratch/scream-q4e-trial/logs/q4e.pid
```

(Alternative to the env prefix: add `"Q4E_XCHG": "host"` to `profile.json`'s `env` — but the
prefix is easier to audit in the log line. `nohup` preserves the environment, so the variable
reaches the engine.)

The launch log line should show the engine started; a healthy first run prints
`q4e: P2P check (a child process, …)` only **without** the env (with it, `p2p_check` returns
silently) — if you ever see the P2P-check line in a run log, the env did not take; kill and
restart, and do not continue.

Wait for load (poll every ~30 s):

```bash
curl -s http://127.0.0.1:8210/health     # ready when it says "loaded": true
```

## 3. Smoke test (~1 min)

```bash
curl -s http://127.0.0.1:8210/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with exactly: P100 OK"}],"max_tokens":20,"temperature":0}'
```

(Swap `qwen4` for the id shown by `curl -s http://127.0.0.1:8210/v1/models` if the server rejects it.)

## 4. Their benchmark, exactly their reference suite (~6–10 min)

`fresh,edit,long` = the three test groups their published qwen4_35b_q4e numbers use
(fresh 152.65, edit_py 291.15, edit_md 302.95, long_read 1730.9, long_write 127.3 tok/s —
see the `REFERENCE` table in `bench/bench.py`). `--ours auto` compares against it automatically.
**Run once on a freshly loaded engine** — their expert cache adapts, so repeats measure warm state.

```bash
cd /home/siderealyear/llama.cpp/tests/scream-q4e-trial/Scream-P100
python3 bench/bench.py --strata-dir /mnt/fast_scratch/scream-q4e-trial/strata-v0.2.9 \
  --url http://127.0.0.1:8210 --tests fresh,edit,long \
  --out /home/siderealyear/llama.cpp/tests/scream-q4e-trial/results/q4e-pyrite-$(date +%Y%m%d).json
```

## 5. Optional: 4-concurrent-chat test (~2 min, same loaded engine)

```bash
bash /home/siderealyear/llama.cpp/tests/scream-q4e-trial/tools/concurrent4.sh
```

## 6. Stop q4e, verify cards free

```bash
kill "$(cat /mnt/fast_scratch/scream-q4e-trial/logs/q4e.pid)"   # run.sh execs the server: one PID kills the chain
sleep 5
nvidia-smi    # both cards ~0 MiB, no q4e/serve processes
free -g       # RAM back up (engine held ~40 GiB)
```

## 7. Bring llama-cuda back and verify the gateway

```bash
docker start llama-cuda
sleep 20
curl -s http://127.0.0.1:8502/v1/models | python3 -m json.tool | head   # litellm-router: model listed again
```

**Do not stop at the model list.** After the 12:23 incident, `/v1/models` and
`/health/readiness` returned healthy while every model load failed (poisoned CUDA driver).
Verify with a real completion, and check the container log for load errors:

```bash
# real completion through the production path (~5–30 s):
curl -s -m 60 http://127.0.0.1:8502/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Reply with exactly: P100 OK"}],"max_tokens":20,"temperature":0}' | head -c 400
# no load failures in the last minutes of the container log:
docker logs llama-cuda --since 10m 2>&1 | grep -E 'failed to load|invalid device|unknown error' | tail
# devices sane:
docker exec llama-cuda /app/llama-server --list-devices   # both P100s listed, no ggml_cuda_init error
```

All three clean = restored. If the completion errors or the log shows load failures, the cards
are likely in the Xid-154 state again → see phase 2 / the post-mortem doc; a host reboot clears it.

## Expected total: ~15–25 min (stop 0.5, load 5, smoke 1, bench 6–10, cleanup+restore 2–4)

## Phase 2 (only if phase 1 numbers are >~5% under their reference): `iommu=pt` A/B

Not needed unless the `Q4E_XCHG=host` run lands more than ~5% below Scream's published
qwen4_35b_q4e table. Owner-run, in a maintenance window:

```bash
# 1. enable identity-mapped VT-d (one parameter; implies intel_iommu=on):
#    edit /etc/default/grub, append iommu=pt to GRUB_CMDLINE_LINUX_DEFAULT, then:
sudo update-grub
sudo reboot
# 2. verify after boot:
tr ' ' '\n' < /proc/cmdline | grep '^iommu=pt$'
sudo dmesg | grep -iE 'DMAR|Dmar' | head   # IOMMU reporting passthrough
nvidia-smi
# 3. re-run the trial WITHOUT Q4E_XCHG=host (plain run.sh, everything else identical),
#    same steps 1–7. The engine auto-benchmarks P2P vs host memory at load and prints which it
#    chose — capture that line; on PHB topology it may still pick host memory.
```

**Production re-verification is mandatory after this reboot** — with `iommu=pt`, peer DMA works,
and llama-cuda may silently switch from host-staged tensor copies to P2P. That changes the
llama-cuda baseline *and* the nightly optuna study's regime. After reboot:

```bash
# step 7's full verification (models list + real completion + --list-devices + log grep), then:
# optuna study sanity: let one nightly window run (or run a short manual study slice) and
# confirm per-step tok/s is in the historical band before trusting it again.
systemctl --user status llama-bench-nightly.timer
ls -t /home/siderealyear/llama.cpp/tests/results/llama-server-optuna-bench/nightly/ | head -3
```

Risks accepted by `iommu=pt` (documented for the decision): DMA-identity mapping removes IOMMU
confinement for DMA devices (practically negligible on this box: no Thunderbolt, no untrusted
hot-pluggable devices — it is the long-standing standard x86 GPU-P2P setting); one reboot;
GRUB typo failure mode is recoverable from the GRUB menu at boot.

## Notes for the analysis write-up
- **Bench ran with `Q4E_XCHG=host`** (mandatory while pyrite has no `iommu=pt`). Scream's
  published qwen4_35b_q4e numbers were measured with P2P enabled on their board, so the fair
  bar is "within ~5%", not "beats them". If we land worse than that, phase 2 is the follow-up.
- Bench ran at stock 125 W (no `Q4E_READ_POWER` env set).
- `profile.json` = 4-chat profile (matches their reference conditions); single-threaded bench hits it one conversation at a time.
- If we later want their `medium`/`image` numbers or warm-cache behavior: reload the engine (steps 2–4) and rerun — a second same-day load is cheap once kernels are cached in `~/.cache/sassfix`/driver.
- All artifacts: `results/` (this dir), `/mnt/fast_scratch/scream-q4e-trial/logs/`, Strata server log goes to the run log from step 2.
