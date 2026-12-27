#!/usr/bin/env python3
"""Scrape and diff engine metrics (llamacpp:* / strata:* counters).

Works against any llama.cpp-compatible /metrics endpoint:
  - Strata/q4e:  http://100.64.0.2:8081/metrics/prometheus
  - llama-server: http://127.0.0.1:8082/metrics  (needs --port ... --metrics on server)

Usage:
  python3 collect_metrics.py scrape --url URL --out before.json
  ... run the bench ...
  python3 collect_metrics.py scrape --url URL --out after.json
  python3 collect_metrics.py diff --before before.json --after after.json

diff computes wall-clock-derived rates plus the counters that matter for the
blog: MTP draft acceptance, KV-cache hit rate, prompt/decode throughput.
Stdlib only.
"""
import argparse, json, sys, urllib.request
from datetime import datetime, timezone

KEEP_PREFIXES = ("llamacpp:", "strata:")


def scrape(url: str, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = r.read().decode("utf-8", "replace")
    vals = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, val = line.partition(" ")
        if not name.startswith(KEEP_PREFIXES):
            continue
        if name.endswith(("_bucket", "_created", "_sum")) or "_bucket" in name:
            continue
        try:
            vals[name] = float(val)
        except ValueError:
            continue
    return {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "url": url, "values": vals}


def load(path):
    with open(path) as f:
        return json.load(f)


def diff(before: dict, after: dict) -> dict:
    t0 = datetime.fromisoformat(before["ts"])
    t1 = datetime.fromisoformat(after["ts"])
    wall = (t1 - t0).total_seconds()
    b, a = before["values"], after["values"]

    def d(name):
        return a.get(name, 0.0) - b.get(name, 0.0)

    out = {"window_s": round(wall, 1), "deltas": {}}
    interesting = [
        "llamacpp:prompt_tokens_total", "llamacpp:prompt_tokens_cached_total",
        "llamacpp:prompt_seconds_total", "llamacpp:tokens_predicted_total",
        "llamacpp:tokens_predicted_seconds_total",
        "llamacpp:requests_processing", "llamacpp:requests_deferred",
        "strata:requests_total", "strata:drafts_offered_total",
        "strata:drafts_accepted_total", "strata:model_loaded",
    ]
    for name in interesting:
        if name in a or name in b:
            out["deltas"][name] = round(d(name), 2)

    derived = {}
    dp = d("llamacpp:prompt_tokens_total")
    dc = d("llamacpp:prompt_tokens_cached_total")
    dtok = d("llamacpp:tokens_predicted_total")
    doff = d("strata:drafts_offered_total")
    dacc = d("strata:drafts_accepted_total")
    if wall > 0:
        if dtok:
            derived["decode_tps_wall"] = round(dtok / wall, 1)
        if dp + dc > 0:
            derived["cache_hit_pct"] = round(100.0 * dc / (dp + dc), 1)
        if dp:
            derived["prompt_tps_wall"] = round(dp / wall, 1)
    if doff > 0:
        derived["mtp_accept_pct"] = round(100.0 * dacc / doff, 1)
    out["derived"] = derived
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("scrape")
    p1.add_argument("--url", required=True)
    p1.add_argument("--out", required=True)
    p2 = sub.add_parser("diff")
    p2.add_argument("--before", required=True)
    p2.add_argument("--after", required=True)
    args = ap.parse_args()

    if args.cmd == "scrape":
        snap = scrape(args.url)
        with open(args.out, "w") as f:
            json.dump(snap, f, indent=1)
        print(f"scraped {len(snap['values'])} metrics -> {args.out}")
    else:
        result = diff(load(args.before), load(args.after))
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
