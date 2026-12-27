#!/usr/bin/env python3
"""Plot context-scaling curves from drive.py --mode scaling records.

Reads one or more JSONL files (globs expanded by the shell), keeps `scaling`
records, groups them by `arm`, and averages across the prompts at each nominal
depth. Two panels:

  left:  prompt prefill (read) tok/s  vs context length
  right: decode tok/s                 vs context length

x-axis is ACTUAL prompt tokens (from the API usage field), log2-scaled.
Error bars are the std-dev across the prompts at that depth (that's the
"averaged across multiple prompts" requirement). One line per arm — name arms
so the label carries model+engine+max-context, e.g. q4e-qwen4-ctx786k.

Usage:
  python3 plot_scaling.py results/scaling-*.jsonl \
      --out results/scaling-curves.png --csv results/scaling-summary.csv
"""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(paths):
    recs = []
    for p in paths:
        with open(p) as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError as e:
                    sys.exit(f"{p}:{i}: bad JSON: {e}")
                if r.get("mode") == "scaling":
                    recs.append(r)
    if not recs:
        sys.exit("no scaling records found in the inputs")
    return recs


def aggregate(recs):
    """{(arm, depth_nominal): aggregated stats}, sorted by (arm, depth)."""
    g = defaultdict(list)
    for r in recs:
        g[(r.get("arm") or "?", r["depth_nominal"])].append(r)
    out = []
    for (arm, d), rs in sorted(g.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        def stats(key, fmt="{:.1f}"):
            vals = [r[key] for r in rs if r.get(key) is not None]
            if not vals:
                return None, None
            mean = statistics.mean(vals)
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            return mean, sd
        toks, _ = stats("prompt_tokens_api")
        pre, pre_sd = stats("prefill_tps")
        dec, dec_sd = stats("decode_tps")
        pre_m, pre_m_sd = stats("prefill_tps_metrics")
        dec_m, dec_m_sd = stats("decode_tps_metrics")
        cmax = max((r.get("cached_frac") or 0) for r in rs)
        out.append({
            "arm": arm, "depth_nominal": d, "n": len(rs),
            "tokens_mean": toks,
            "prefill_tps": pre, "prefill_tps_sd": pre_sd,
            "decode_tps": dec, "decode_tps_sd": dec_sd,
            "prefill_tps_metrics": pre_m, "prefill_tps_metrics_sd": pre_m_sd,
            "decode_tps_metrics": dec_m, "decode_tps_metrics_sd": dec_m_sd,
            "cached_frac_max": cmax,
        })
    return out


def panel(ax, rows, ykey, sdkey, ylabel, title):
    arms = sorted({r["arm"] for r in rows})
    for arm in arms:
        pts = [r for r in rows if r["arm"] == arm and r.get(ykey) is not None]
        if not pts:
            continue
        xs = [r["tokens_mean"] for r in pts]
        ys = [r[ykey] for r in pts]
        es = [r.get(sdkey) or 0 for r in pts]
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=arm)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("prompt tokens (actual)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+", help="JSONL files with scaling records")
    ap.add_argument("--out", default="scaling-curves.png")
    ap.add_argument("--csv", default=None, help="also write aggregated CSV here")
    ap.add_argument("--metrics", action="store_true",
                    help="plot engine-reported rates (prefill/decode_tps_metrics) "
                         "instead of client-side ones")
    args = ap.parse_args()

    rows = aggregate(load(args.inputs))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    if args.metrics:
        panel(a1, rows, "prefill_tps_metrics", "prefill_tps_metrics_sd",
              "prefill tok/s (engine-reported)", "Prompt preprocessing vs context")
        panel(a2, rows, "decode_tps_metrics", "decode_tps_metrics_sd",
              "decode tok/s (engine-reported)", "Generation rate vs context")
        suffix = "-metrics"
    else:
        panel(a1, rows, "prefill_tps", "prefill_tps_sd",
              "prefill tok/s (client-side)", "Prompt preprocessing vs context")
        panel(a2, rows, "decode_tps", "decode_tps_sd",
              "decode tok/s (client-side)", "Generation rate vs context")
        suffix = ""
    fig.suptitle("Context scaling — mean±sd across prompts per depth")
    fig.tight_layout()
    out = args.out if suffix == "" else \
        args.out.replace(".png", f"{suffix}.png")
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")

    if args.csv:
        cols = ["arm", "depth_nominal", "n", "tokens_mean",
                "prefill_tps", "prefill_tps_sd", "decode_tps", "decode_tps_sd",
                "prefill_tps_metrics", "decode_tps_metrics", "cached_frac_max"]
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"wrote {args.csv} ({len(rows)} rows)")

    contaminated = [r for r in rows if r["cached_frac_max"] > 0.05]
    if contaminated:
        print("WARNING: contaminated points (cached_frac > 5%):", file=sys.stderr)
        for r in contaminated:
            print(f"  arm={r['arm']} depth={r['depth_nominal']} "
                  f"cached_frac_max={r['cached_frac_max']:.2%}", file=sys.stderr)


if __name__ == "__main__":
    main()
