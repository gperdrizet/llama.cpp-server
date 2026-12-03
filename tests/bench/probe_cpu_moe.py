#!/usr/bin/env python3
"""Probe llama-server v1.1.0 MoE-CPU-offload behavior on pyrite (2x P100).

For each probe cell: launch the bench container (same image/mounts/devices
as the study), ntg=64 (catches load OOMs AND mid-forward OOMs), capture the
FULL server log, then move on. Production llama-cuda is stopped first and
restored in a finally block.

Usage: .venv/bin/python tests/bench/probe_cpu_moe.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import llama_server_lib as LLM  # noqa: E402
import paths  # noqa: E402

CONFIG = json.loads(Path(
    "/home/siderealyear/llama.cpp/tests/config/llama-server-optuna-bench/"
    "Inkling-2-Mini.json").read_text())
CONFIG["stop_production"] = True
CONFIG.setdefault("models_path", str(paths.REPO_ROOT / "models"))
PROMPT = "/home/siderealyear/llama.cpp/tests/prompts/qwen3_8_27b_v1.txt"
MODEL = "Inkling-2-Mini-UD-Q4_K_XL.gguf"
OUT = Path("/tmp/cpu-moe-probes")
OUT.mkdir(exist_ok=True)

FIXED = CONFIG["fixed"]
BASE = {
    "--flash-attn": "on",
    "--cache-type-k": "f16",
    "--cache-type-v": "q4_0",
    "--batch-size": "512",
    "--ubatch-size": "128",
    "--threads": "24",
    "--threads-batch": "18",
}

PROBES = [
    # (label, extra cell overrides)
    ("P0-moe16-layer",        {"--split-mode": "layer",  "--n-cpu-moe": "16"}),
    ("P5-moe0-layer",         {"--split-mode": "layer",  "--n-cpu-moe": "0"}),
    ("P1-moe16-nosplit",      {"--n-cpu-moe": "16"}),
    ("P6-moe16-none",         {"--split-mode": "none",   "--n-cpu-moe": "16"}),
    ("P2-moe16-tensor",       {"--split-mode": "tensor", "--n-cpu-moe": "16"}),
    ("P3-moe16-row",          {"--split-mode": "row",    "--n-cpu-moe": "16"}),
    ("P4-moe16-layer-ngl24",  {"--split-mode": "layer",  "--n-cpu-moe": "16",
                               "--n-gpu-layers": "24"}),
]


def main():
    stopped = LLM.stop_production_containers(CONFIG)
    try:
        for i, (label, extra) in enumerate(PROBES):
            cell = dict(FIXED)
            cell.update(BASE)
            cell.update(extra)
            print(f"===== {label}: {extra}", flush=True)
            t0 = time.time()
            res = LLM.run_bench_launch(CONFIG, cell, {}, PROMPT,
                                       launch_id=9000 + i, model_file=MODEL,
                                       ntg=64)
            dt = time.time() - t0
            log = res.get("server_log") or ""
            (OUT / f"{label}.log").write_text(log)
            (OUT / f"{label}.meta.json").write_text(json.dumps({
                "label": label, "cell": cell, "status": res.get("status"),
                "error": res.get("error"), "elapsed_s": round(dt, 1),
                "response": res.get("response"),
            }, indent=1))
            print(f"  status={res.get('status')} elapsed={dt:.0f}s "
                  f"log={len(log)}B -> {OUT}/{label}.log", flush=True)
            if res.get("error"):
                print(f"  error: {str(res.get('error'))[:200]}", flush=True)
    finally:
        LLM.restore_production_containers(stopped)
        print("production restored", flush=True)


if __name__ == "__main__":
    main()
