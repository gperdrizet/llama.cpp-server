# qwen4-p100-bench — Qwen4-35B-A3B on 2× Tesla P100

Performance benchmark suite for the blog + repro guide: **Qwen4-35B-A3B
(UD-Q4_K_XL) served by Strata/q4e on two 2016-era P100s**, compared against
upstream llama.cpp (same model, and the sunset Qwen3.8-27B baseline).

Performance only. Intelligence/quality evals are a deliberately later phase.

## Files

| File | What |
|------|------|
| `runbook.md` | **The SOP.** Owner-driven, phase by phase, with exact commands. |
| `drive.py` | Serving-level driver for any OpenAI-compatible endpoint (TTFT, decode, context prefill, concurrency, vision). Stdlib only. Identical methodology across arms. |
| `collect_metrics.py` | Scrape/diff `llamacpp:*` + `strata:*` counters (MTP acceptance, cache hit rate, throughput). |
| `BLOG-DRAFT.md` | Blog skeleton with setup facts filled in; results tables TBD. |
| `profile-args-reference.json` | Exact q4e profile `args` at bench time (commit before the window). |
| `results/` | Raw JSONL/JSON + markdown summaries (committed, repo convention). |

Engine-level numbers for the q4e arm come from the repo's own
`../../bench/bench.py` (Screan-P100 suite, validated against Strata v0.2.9 =
the pinned `c62d5e3`); upstream arms use `llama-bench` from the
`ghcr.io/ggml-org/llama.cpp:full-cuda` image with the Nov-2026 flag pattern
(comparable to the pre-sunset record in `../results/`).

## Matrix

| Arm | Model | Engine | Level |
|-----|-------|--------|-------|
| A | Qwen4-35B-A3B | q4e/Strata | engine (`bench.py`: fresh/edit/long/medium/image) |
| B | Qwen4-35B-A3B | q4e/Strata, MTP on + off | serving (`drive.py`) |
| C | Qwen4-35B-A3B | upstream llama.cpp v1.1.1 | engine + serving (failure is a finding) |
| D | Qwen3.8-27B | upstream llama.cpp v1.1.0 | engine + serving (baseline) |

## Quick start

```bash
cd ~/llama.cpp/tests/qwen4-p100-bench
python3 drive.py --url http://100.64.0.2:8081/v1 --mode decode --max-tokens 32 --arm smoke
```

Then follow `runbook.md`. Phase 1 (live probe) needs no downtime; Phase 2
(arms A–D) needs the engine stopped — the assistant goes down with it, so the
owner drives that window.

## Hardware (for the spec sheet)

- 2× Tesla P100-PCIE-16GB (PCIe, PHB topology — no NVLink), driver 580.196.11
- 2× Xeon Bronze 3106, 96 GB DDR4
- Model: `/mnt/fast_scratch/llama-models/UD-Q4_K_XL/` (sharded GGUF, ~36 GB
  on disk; q4e resident ~31 GB of the 32 GB VRAM)
- Pins: engine `a12ca01`, Strata `c62d5e3` (v0.2.9), llama fork `3cf0325`
  (see `/opt/scream/src/*.sha` and `inventory/host_vars/pyrite.yml`)
