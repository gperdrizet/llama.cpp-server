# results/

Raw benchmark outputs. Commit everything that lands here (repo convention:
`tests/results/` holds raw records; see `../results/` for the pre-sunset
baseline studies).

Naming:

- `arm-a-q4e-benchpy.json` — engine-level, repo `bench/bench.py` output
- `arm-b-serving.jsonl` / `arm-b-serving.md` — q4e serving (MTP on; `-off`
  variants use `arm-b-serving-mtp-off.*`)
- `arm-c-*` — Qwen4 on upstream llama.cpp (engine `llama-bench` jsonl,
  serving jsonl/md; `arm-c-llama-cpp-FAILURE.txt` if the arm fails to load)
- `arm-d-*` — Qwen3.8-27B baseline (same pattern)
- `phase1-live.*` — production-adjacent live probe (no downtime)
- `metrics/{arm}-before.json` / `-after.json` — `collect_metrics.py` snapshots

Every `drive.py` record carries `ts`, `url`, `model`, `arm` — no manual
labeling. Summaries (`*.md`) feed `BLOG-DRAFT.md`.
