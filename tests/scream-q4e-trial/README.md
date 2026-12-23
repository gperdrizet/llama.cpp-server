# Scream-P100 / q4e trial — Qwen4-35B-A3B on pyrite's 2× P100

**Goal:** measure whether [`Megla123/Scream-P100`](https://github.com/Megla123/Scream-P100)'s
`q4e` engine (claims 153 tok/s write / 2,067 tok/s prefill on 2× Tesla P100 16 GB for
Qwen4-35B-A3B UD-Q4_K_XL, ~3.6× llama.cpp) beats our tuned llama.cpp stack **on pyrite**,
before any rollout decision. Owner go-ahead 2026-12-23. This directory is the experiment
sandbox + documentation; nothing here touches the ansible-deployed production stack.

## Layout

| Path | What |
| --- | --- |
| `Scream-P100/` | clone, pinned at commit `a12ca01790c3176618a7e6858b3c08edcbede786` (2026-12-23 12:22 +0100). Do not pull; re-pin deliberately. |
| `build-q4e-*.log` | engine build logs (nvcc 12.8, sm_60) |
| `/mnt/fast_scratch/scream-q4e-trial/` | their `DATA` dir: Strata v0.2.9 + venv, model dir (symlinks/hardlinks into `/mnt/fast_scratch/llama-models`), `profile.json`, logs. Kept **outside** the repo (tens of GB). |
| `results/` | our benchmark outputs (below) |

## Host facts (verified 2026-12-23)

- pyrite: 2× Tesla P100-PCIE-16GB, sm_60, compute-only, **nvidia-smi indices 0 and 1** (no
  other GPUs on this box — setup.sh auto-detects `0,1`; earlier note of a GTX 1070 at index 0
  was for a different host and is not true here); 251 GiB RAM (≈124 GiB avail with
  llama-cuda loaded); CUDA `/usr/local/cuda-12.8` (12.x required — CUDA 13 dropped sm_60);
  g++-13 present. `/mnt/fast_scratch` 856 GB free.
- Baseline: our nightly optuna study `tests/config/llama-server-optuna-bench/Qwen4-35B-A3B.json`
  (self-advancing rotation, hold at 40 complete trials) tunes the llama.cpp deployment we'd be replacing.
- Our Qwen4 files in `/mnt/fast_scratch/llama-models/UD-Q4_K_M/` are **K_M**; Scream wants
  **UD-Q4_K_XL** at unsloth revision `400b9113…`. Shard-2 is claimed byte-identical across
  their Qwen4 quants; ours hashes to see (see Status). Shard-1 must be downloaded (~24.7 GB).
- `mmproj-F16.gguf` we already hold **matches their pinned projector SHA-256 exactly**
  (`3805de49…be77ac6`).

## Provenance & security audit (done before any build/run)

Repo: created 2026-11-12, active daily, MIT, 283 commits, ~20 distinct contributors with
independent hardware ports (M40/P40/P5000/Titan Xp/Kepler/4×P100). Server layer is
[Niko1221/Strata](https://github.com/Niko1221/Strata) pinned `v0.2.9` = `c62d5e3a15b4…`;
llama.cpp pinned `3cf03257f219…` (headers only, ggml **not** built).
- Engines (q4e etc.): **no network stack at all** (no `sys/socket`/curl; the q4e engine is a
  stdin/stdout subprocess; only the ink2 engine listens, on an AF_UNIX local socket).
- No telemetry/miner/obfuscation strings found; base64 hits are vision image-decode.
- `setup.sh` downloads only from pinned HuggingFace revisions with SHA-256 verification of
  every file; `HF_TOKEN` (if set) goes only to HF. No committed executables (data tables only).
- GitHub Actions: none in-repo (only FUNDING.yml). Strata's venv pip-deps are the residual
  supply-chain surface (same class as any Python service).
- Default server bind is `127.0.0.1`. Run it behind our normal tailspace like everything else.

## Plan

1. **Build** q4e: `CUDA=/usr/local/cuda-12.8 BENCH=1 bash engine-q4e/build.sh`
   (BENCH=1 also builds `build/pf_bench`, their prefill microbench — usable without loading
   the full server). ~10 min, ~3 GB RAM, no GPU use. ✅/⏳ see Status.
2. **Setup** (no cards needed): 
   ```bash
   D=/mnt/fast_scratch/scream-q4e-trial
   cd tests/scream-q4e-trial/Scream-P100
   CUDA=/usr/local/cuda-12.8 bash setup.sh $D --model qwen4_35b --models /mnt/fast_scratch/llama-models/UD-Q4_K_XL   # CUDA= is required: the vision build needs nvcc and it's not on the default PATH
   ```
   Clones Strata v0.2.9 + venv, downloads/verifies K_XL shards (hard-links our shard-2/mmproj
   when hashes match), writes `profile.json` (4-chat) + `profile-one.json` (1-chat, faster prefill).
   `--check` first to dry-run.
3. **Offline engine check** (needs cards, no production conflict if run in the nightly window):
   `q4e --model <shard1> --prompts … --dump … --greedy N` — compare first-token logits vs our
   llama.cpp server's logits (they publish KL-vs-llama.cpp; we compute our own).
4. **Bench in the nightly window** (22:30–01:00, `llama-bench-nightly` already stops
   `llama-cuda`): run their `bench/bench.py` + our own harness —
   metrics that decide the rollout: prefill tok/s at 30k+ prompts (our agents' pattern),
   decode tok/s (temp 0), code-edit tasks, 4-way concurrency, RSS/held RAM, fan/power at
   125 W stock (we will NOT set `Q4E_READ_POWER=185`; that's their opt-in and ours to test later).
5. **Quality gate**: our eval prompts through q4e vs tuned llama.cpp preset at temp 0; any
   regression → no switch. Note: their numbers include MTP+DFlash2 drafting; our optuna study
   explores llama.cpp's spec-decode too — compare like-for-like (drafting on both sides).
6. **If it wins**: add q4e's OpenAI-compatible API (`run.sh --host 127.0.0.1 --port <p>`) as a
   second litellm-router backend in the ansible repo (owner-approved playbook run), canary via
   promptly API, keep llama-cuda as instant rollback. Test streaming + tool-calling + 4-slot
   behavior against our gateway contract first; single-maintainer 6-week-old project.

## Rollout-blocker notes

- q4e holds ~40 GiB RAM once loaded (their own figure); co-exists with llama-cuda's ~70–85 GiB
  only if the nightly bench has released the cards. Not designed to share cards with llama-cuda.
- Our ansible stack (`llama_router_presets`, litellm templates) is untouched by this trial; any
  deployment change goes through the repo playbook as usual.
- Do not set power-limit env vars (`Q4E_READ_POWER`) on pyrite without owner sign-off.

## Status log

| Date | Step | Result |
| --- | --- | --- |
| 2026-12-23 | security audit of repo | clean (see above); cloned at `a12ca017` |
| 2026-12-23 | env check | CUDA 12.8 ✅, g++-13 ✅, RAM/disk ✅, mmproj SHA ✅ match |
| 2026-12-23 | q4e build (BENCH=1) | ⏳ compiling q4e.cu (12–20 min first pass, sassfix after), log `build-q4e-20261223.log` |
| 2026-12-23 | staged models dir `/mnt/fast_scratch/llama-models/UD-Q4_K_XL/` | shard-2 + mmproj hard-linked under pinned names; shard-1 (24.7 GB) pre-downloaded to setup.sh's `.part` name from pinned rev `400b9113` |
| 2026-12-23 | setup.sh pass 1 | ✅ all model SHA-256 checks passed (shard-1 verified from pre-download — zero re-download), Strata v0.2.9 pinned, tokenizer extracted (vocab 248320, eos 248046); ❌ exit 1 only at the vision-encoder build: `nvcc` not on default PATH. Fix: re-run with `CUDA=/usr/local/cuda-12.8` (setup is idempotent, skips done steps) |
| 2026-12-23 | setup.sh pass 2 (with CUDA) | ✅ **complete — `--check` shows 0 steps to do.** Strata v0.2.9 pinned, Qwen4 teach-in, all model SHAs ok, tokenizer, MTP-in-GGUF, strata-vision built, `profile.json` (4-chat) + `profile-one.json` (1-chat) written |
| 2026-12-23 | runbook + tooling staged, owner runs it | `RUNBOOK.md` (owner-run: stop llama-cuda → q4e on 127.0.0.1:8210 → smoke → `bench.py --tests fresh,edit,long` = their exact qwen4 reference suite → `tools/concurrent4.sh` → restore) + `tools/concurrent4.sh` (4 parallel completions) + `tools/collect.sh` (one-command artifact dump; its parser is verified against `bench.py`'s real output schema + REFERENCE table). Owner runs the test manually — the ops agent's own model runs through llama-cuda, so it can't stay alive while the cards are taken. llama-cuda has no published host ports (docker-bridge only), so 8210 cannot conflict; host :8080 is the optuna dashboard, :8180 taken |
| 2026-12-23 | shard-2 hash check vs their `419b9385…` | ✅ **exact match** — our `UD-Q4_K_M-00002` is byte-identical to their pinned UD-Q4_K_XL shard-2; only shard-1 (24.7 GB) needs downloading |
| 2026-12-23 | run 1 attempt — **driver poisoned** | engine died at load: q4e's forked P2P check did card-to-card DMA with no `iommu=pt` on the kernel cmdline → VT-d IOMMU blocked the write → `Xid 31` + `Xid 154` (Node Reboot Required) on both P100s → host-wide `CUDA_ERROR_UNKNOWN` (999); llama-cuda couldn't load any model afterwards. Post-mortem: `results/2026-12-23-q4e-p2p-iommu-cuda-failure.md`. Owner rebooted pyrite 12:20; production verified healthy (real completion through :8502) |
| 2026-12-23 | RUNBOOK hardened for retry | step 2: `Q4E_XCHG=host` now a HARD requirement (verified: `p2p_check()` no-ops at `q4e.cu:1643` and `p2p=false` at `q4e.cu:1829`, so the peer-DMA path at `q4e.cu:2101` is unreachable; `Q4E_P2P_PROBE/CHECK=0` explicitly forbidden as substitutes) + pre-flight cmdline check; step 7: real completion + log grep + `--list-devices` (the 12:23 incident showed `/v1/models`/readiness stay green with a dead driver); new phase-2 section: `iommu=pt` GRUB A/B + post-reboot production/optuna re-verification, only if the host-exchange run lands >~5% under their reference |
| 2026-12-23 | run 2 — **✅ full suite completed clean** | `Q4E_XCHG=host` verified live (engine log: `exchange through page-locked host memory`, zero P2P-check lines — tripwire held). Load 196.9 s, 4 slots, 467 MB free on cards. vs their published qwen4_35b_q4e: fresh 150.33 (−1.5%), edit_py 312.75 (+7.4%), edit_md 331.05 (+9.3%), long_read 2188.9 (+26.5%), long_write 133.5 (+4.9) tok/s — host-memory exchanges cost nothing measurable on this PHB board. concurrent4: 4×256 tok, per-conversation 55–71 tok/s, ~222 tok/s aggregate. q4e stopped clean; llama-cuda restored, no load errors, cards 14.5/13.4 GB at idle. Artifacts: `results/q4e-pyrite-20261223.json`, `results/conc4-20261223-145420-{0..3}.json`. **Phase 2 (`iommu=pt`) not needed** unless a repeat run contradicts this |
