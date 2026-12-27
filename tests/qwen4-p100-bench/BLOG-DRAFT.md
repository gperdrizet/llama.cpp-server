# A 35B MoE on 2016 GPUs — running Qwen4-35B-A3B on two second-hand Tesla P100s

> DRAFT skeleton. Setup facts are real (verified 2026-12-27); every results
> table fills from `results/*.md` after the bench window. Tone target:
> practical write-up for people with old hardware and new-model itch.

## The idea

Qwen4-35B-A3B is a mixture-of-experts model: 35B total parameters, ~3B active
per token. That makes it *interesting* on old hardware — the compute per token
is small even though the weights are not. Two Tesla P100s (2016, 16 GB each,
bought for next to nothing) give us 32 GB of VRAM: enough to hold a Q4
quantization of the whole model if the engine is smart about memory.

This post: the stack that makes it work (Strata + the q4e P100-tuned engine,
MTP speculative decoding, a CPU vision sidecar), what it actually performs
like, and how to reproduce all of it from a pinned ansible repo.

## The hardware

| Component | Spec |
|-----------|------|
| GPUs | 2× Tesla P100-PCIE-16GB, PCIe Gen3, PHB topology (no NVLink) |
| CPU | 2× Xeon Bronze 3106 |
| RAM | 96 GB DDR4 |
| Driver | 580.196.11 |
| Model storage | local NVMe scratch (`/mnt/fast_scratch`) |

Pascal is old: no tensor cores, no bf16, and upstream projects have largely
moved on. That constraint is the whole point — everything below is tuned for
it.

## The stack

```
promptlyapi.com → gatekeeper nginx → model-gateway-api → LiteLLM router (pyrite)
                                                          │
                                          docker llm-network
                                                          ▼
                                     scream-q4e: Strata (c62d5e3, v0.2.9)
                                                  serving q4e (a12ca01)
                                                  Qwen4-35B-A3B UD-Q4_K_XL
```

- **Engine**: q4e — a llama.cpp-lineage engine specialized for P100s
  (`scream-p100` repo, deployed by ansible; `inference_engine: scream` in
  `inventory/host_vars/pyrite.yml`).
- **Serving**: Strata v0.2.9 — OpenAI-compatible server, llama.cpp-compatible
  `/metrics`, plus its own: MTP draft acceptance, request counters.
- **Speculative decoding**: MTP (multi-token-prediction) "nextn" drafting with
  a small draft vocab, `--spec 2`, plus prompt-lookup drafting (`--lookup 15`).
  Production acceptance rate: **64.5%** (875,607 / 1,357,129 drafts, first
  four days).
- **Memory management**: tiered KV cache (`Q4E_KV_KEEP_TIER_MIB`,
  `Q4E_KV_MIN_CACHE`), host exchange (`Q4E_XCHG=host`), expert-cache tuning
  knobs (`Q4E_PF_*`, `Q4E_SELR`). Resident footprint: ~31 GB of 32 GB.
- **Vision**: `strata-vision` sidecar on CPU with an F16 mmproj — image input
  without touching the P100s' VRAM budget.
- **Model**: Qwen4-35B-A3B UD-Q4_K_XL (Unsloth dynamic quant), sharded GGUF,
  ~36 GB on disk, 786k max context (serving slots at 32k).

## Setup (reproduce it)

Everything lives in [gperdrizet/llama.cpp-server](https://github.com/gperdrizet/llama.cpp-server):

1. Hardware: two P100s in a PCIe box, driver installed, model GGUFs on fast
   local storage.
2. `inventory/host_vars/pyrite.yml`: set `inference_engine: scream`.
3. `ansible-playbook playbooks/deploy_llm_stack.yml` — builds the pinned
   engine + Strata (commits in `/opt/scream/src/*.sha`), writes the serving
   profile (`/opt/scream/data/profile.json`), starts the container.
4. LiteLLM routes `Qwen4-35B-A3B` → `http://scream-q4e:8080/v1`.
5. Manual cutover SOP (if you're flipping engines by hand): §9 of
   `tests/scream-q4e-trial/DEPLOY.md`.

The serving profile is the interesting artifact — it's where the P100 tuning
lives (drafting mode, spec width, KV tiers, expert-cache switches). Full
listing in `profile-args-reference.json` in this directory.

## Methodology

- **Arms**: A) q4e engine-level (repo's `bench/bench.py`: fresh/edit/long/
  medium/image tests), B) q4e serving-level with MTP on vs off, C) the same
  Qwen4 GGUF on upstream llama.cpp v1.1.1, D) Qwen3.8-27B on llama.cpp
  v1.1.0 (the pre-sunset baseline, Nov-2026 methodology reused).
- **Serving driver** (`drive.py`): identical across arms — temperature 0,
  warmup excluded, TTFT from streamed first delta, decode rate excludes the
  first token, token counts from API usage when available. Scaling sweeps
  additionally calibrate chars/token per engine from the API's usage field
  and average several unique prompts per depth.
- **Caveats we state up front**: q4e's expert cache adapts within a session
  (engine-level bench runs once per fresh load); repeated prompts hit the KV
  prefix cache (a feature — production runs ~93% cached — but context-mode
  numbers are cold only on the first pass at each depth); upstream arms may
  not fit 36 GB of weights in 32 GB of VRAM (a failure there is a finding,
  not a bug); Pascal has no FA2/tensor-core paths that modern CUDA stacks
  assume; the model reasons by default (`reasoning_content` deltas) — the
  driver counts reasoning tokens as decoded work and reports
  time-to-first-content separately.

## Results

### Engine-level: q4e (`bench.py`, fresh load)

_TBD from `results/arm-a-q4e-benchpy.json`_

### Serving-level: q4e, MTP on vs off

_TBD from `results/arm-b-serving.md` + `results/metrics/b*-*.json` (acceptance
under load, cache hit rate)_

### The comparison: same model on upstream llama.cpp

_TBD — including the load outcome if it fails (arch support / VRAM fit)_

### Baseline: Qwen3.8-27B on llama.cpp (Nov-2026 methodology)

_TBD from `results/arm-d-llama-bench.jsonl`; compare against the pre-sunset
record in `tests/results/`_

### Scaling: how rates move with context length

_Figures from `results/scaling-curves.png` — prefill and decode panels, one
line per arm, mean±sd across the prompts at each depth._

TBD — two questions, two sets of curves:

1. **Rate vs context length**: prompt-preprocessing and generation tok/s as
   prompts grow from 1k to 131k tokens, per model×engine. Prompts are slices
   of the pinned Strata checkout (the same corpus as the engine-level medium
   test); chars/token is calibrated per engine from the API's usage field
   (3.885 measured on q4e/Qwen4 — the 3.3 rule of thumb would have been 15%
   off); every prompt is a unique slice, so prefill is cold by construction
   and the engine's own counters confirm it (`cached_frac` ≈ 0 at every
   point). Decode is measured *at* each depth, so the attention cost over a
   growing KV cache is in the curve.
2. **Does the max-context setting change rates?** Same prompts (deterministic
   slices → byte-identical across runs) at server launch contexts of
   32k/128k/256k/512k on q4e and 32k/128k on llama.cpp. Flat curves mean the
   setting only buys memory headroom; shifting curves mean the engine's
   memory planning leaks into per-token speed. TBD which — and whether the
   production 786k setting costs anything at shallow depths.

### Production telemetry (first four days, real traffic)

| Metric | Value |
|--------|-------|
| Requests | 2,076 |
| MTP draft acceptance | 64.5% |
| Mean decode | ~131 tok/s |
| Prompt processing | ~1,817 tok/s |
| KV-cache hit rate | ~93% of prompt tokens |

## What we learned

_TBD — expect: what MTP is worth on Pascal, where the 36 GB/32 GB tension
lands, whether upstream can run the model at all, and what the expert cache
buys._

## Reproduce

```bash
git clone git@github.com:gperdrizet/llama.cpp-server.git && cd llama.cpp-server
# hardware + pins per README; then:
cd tests/qwen4-p100-bench && cat runbook.md
```

Raw data for every number in this post is committed under
`tests/qwen4-p100-bench/results/`.
