# Inkling-2-Mini — architectural constraints (2026-12-01)

Measured on build `ghcr.io/ggml-org/llama.cpp:server-cuda-v1.1.0`, architecture
`inkling2_loop`, 131072 ctx, dual-GPU `--split-mode layer` (`--device CUDA0,CUDA1`,
`--n-gpu-layers -1`, main-gpu 0). Evidence: trial JSONs in `runs/` (study
`Inkling-2-Mini-optuna-std`, objective v1 — archived 2026-12-01 in
`.archive/20261201-pre-clean-tarball-of-std-study-db-and-runs.tgz` when the std
artifacts were cleared so the canonical study starts clean) plus the 2026-12-01
`n-cpu-moe` probe
run (logs under `/tmp/cpu-moe-probes/`).

## ubatch is capped low by compute-buffer VRAM → slow prompt preprocessing

- `--ubatch-size 512` (moe=0): hard load failure in both of its trial launches —
  `ggml_backend_cuda_buffer_type_alloc_buffer: allocating 20293.67 MiB on device 0:
  cudaMalloc failed: out of memory` → `failed to allocate compute pp buffers`
  (trial-0011). The compute/pp buffer reservation scales with ubatch and does not
  fit beside the 131k context + resident model weights.
- `--ubatch-size 256` loads (prompt ~68–70 t/s, trials 36) but some runs hung in
  the generation stream (`finish_reason=None`, wall ≈ 550 s, trials at ubatch 256).
  Usable, not stable.
- `--ubatch-size 128` is the reliable ceiling: prompt ~73–80 t/s across ~22 ok runs.
  Production preset (batch 512 / ubatch 128, KV f16/q4_0, flash-attn on) measured
  12.91 ms/token → 32k-token prompt ≈ 7 min; the 39,325-token probe prompt took
  507.6 s (77.5 t/s).

Consequence: the model cannot use large ubatches for prompt preprocessing, so
prompt evaluation stays slow by construction (small ubatch × many passes) rather
than being a tunable away.

## Split modes

- `--split-mode tensor`: `LLAMA_SPLIT_MODE_TENSOR not implemented for architecture
  'inkling2_loop'` — hard arch rejection; will not change on retry.
- `--split-mode row`: `device CUDA0 does not support split buffers` — the CUDA
  backend cannot do row-split offload.
- Only `layer` (and default/no split) work. The study config pins `layer`.

## `--n-cpu-moe`

- `8` and `16`: model never loads. The MoE override sets tensor buft overrides, so
  `common_fit_params` aborts auto-rebalance (`tensor_buft_overrides already set by
  user, abort`) and the 9.08 GiB compute-buffer reservation then OOMs on CUDA0
  (probe P0/P1/P6, 2026-12-01; every moe=8/16 trial in this study also failed to load).
- `24`: loads only at ubatch ≤ 128, but is far slower than moe=0 — prompt
  ~15–26 t/s vs ~73–80, generation ~2.7–11 t/s vs up to ~32 t/s (trials 3, 16, 18,
  37). Offloading experts to CPU is a loss, not an option.
- Verdict: axis removed from the v2 config; the model effectively runs with
  `--n-cpu-moe 0`.

## Config / study status

- The updated config (`tests/config/llama-server-optuna-bench/Inkling-2-Mini.json`)
  drops `--n-cpu-moe` entirely and `--ubatch-size 512`; the canonical study name
  is `Inkling-2-Mini-optuna` (the transient `-v2` suffix was dropped 2026-12-01
  when the std-study artifacts were archived and cleared, so this study is the
  one kept for posterity).
- The v1 std study (objective v1) cannot be resumed under the v1.1 harness
  (objective-version check fails) — its DB and run JSONs survive only in the
  `.archive/` tarball above, for their measured fields. v1 objective values are
  not comparable to v1.1.
