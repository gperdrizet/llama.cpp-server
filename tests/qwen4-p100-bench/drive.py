#!/usr/bin/env python3
"""Serving-level benchmark driver for the qwen4-p100 matrix.

Drives ANY OpenAI-compatible /v1 endpoint (Strata/q4e, llama-server) the exact
same way, so every arm of the matrix is measured identically:

  ttft         time-to-first-token at increasing prompt depths (streaming)
  decode       decode tok/s over a fixed completion length
  context      prefill/read speed at deep contexts (TTFT-dominated)
  scaling      context-scaling sweep: prefill + decode rate vs prompt depth,
               N unique prompts per depth (averaged), chars/token calibrated
               per engine from the API's own usage field
  concurrency  N parallel streaming requests; p50/p95 TTFT + aggregate tok/s
  vision       image prompt: time-to-first-answer-token + decode rate

Examples:
  python3 drive.py --url http://100.64.0.2:8081/v1 --mode decode --arm q4e-mtp-on
  python3 drive.py --url http://127.0.0.1:8082/v1 --mode context --depths 32768,131072
  python3 drive.py --url http://100.64.0.2:8081/v1 --mode concurrency --n 4
  python3 drive.py --url http://100.64.0.2:8081/v1 --mode scaling \
      --depths 1024,4096,16384,65536 --prompts-per-depth 3 --max-tokens 64 \
      --metrics-url http://100.64.0.2:8081/metrics/prometheus --arm q4e-ctx786k

Fairness conventions (kept identical across arms):
  - temperature 0, fixed max_tokens per mode
  - one warmup request per invocation, excluded from results
  - token counts taken from the API `usage` field when present, else SSE
    chunk counting (recorded per-request as `counted`)
  - prompt depths are APPROXIMATE: chars = 4 * tokens (the exact char count
    is recorded; per-engine tokenization differs slightly) — except in
    `scaling` mode, which calibrates chars/token per engine from the API's
    own usage field and records actual token counts per request
  - decode rate excludes the first token (it is inside TTFT):
        rate = (n_tokens - 1) / (t_last_delta - t_first_delta)

Stdlib only. Fails loudly: no retries, no silent skips.
"""
import argparse, json, statistics, struct, sys, time, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

BASE_PARAGRAPH = (
    "The quick brown fox jumps over the lazy dog while two Tesla P100 graphics "
    "cards hum in a rack somewhere in a home laboratory. "
)

# scaling mode ----------------------------------------------------------------
# Same instruction suffix bench.py's medium test uses ("answer only with: OK",
# Slovenian — the engine's draft vocabulary was tuned on it).
SCALING_INSTRUCTION = "\n\nOdgovori samo z: V redu."
# Chars at the corpus tail reserved for the calibration probe; real prompts
# never read it, so the probe cannot warm the prefix cache under them.
RESERVED_TAIL = 200_000
METRIC_KEYS = (
    "llamacpp:prompt_seconds_total",
    "llamacpp:prompt_tokens_total",
    "llamacpp:prompt_tokens_cached_total",
    "llamacpp:tokens_predicted_seconds_total",
    "llamacpp:tokens_predicted_total",
)


def load_corpus(root: str) -> str:
    """docs/*.md + src/**/*.cpp in path order, each under a '=== path ===' line.

    Byte-identical construction to bench/bench.py's corpus(), so scaling
    numbers are comparable with the engine-level medium test. The checkout is
    pinned (Strata v0.2.9 = c62d5e3); bench.py validates that itself.
    """
    from pathlib import Path
    root = Path(root)
    key = lambda p: p.parts  # noqa: E731
    files = (sorted(root.glob("docs/*.md"), key=key)
             + sorted(root.glob("src/**/*.cpp"), key=key))
    if not files:
        sys.exit(f"no corpus files under {root} (expected docs/*.md + src/**/*.cpp)")
    parts = []
    for f in files:
        t = f.read_text(encoding="utf-8", errors="replace")
        parts.append(f"\n\n=== {f.relative_to(root).as_posix()} ===\n{t}")
    return "".join(parts)


def scrape_metrics(metrics_url: str):
    """{counter: value} for METRIC_KEYS present in the scrape; None on failure."""
    try:
        with urllib.request.urlopen(metrics_url, timeout=30) as r:
            text = r.read().decode("utf-8", "replace")
    except Exception as e:
        print(f"metrics scrape failed ({e}) — continuing without engine metrics",
              file=sys.stderr)
        return None
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, val = line.rpartition(" ")
        base = name.split("{")[0]
        if base in METRIC_KEYS:
            try:
                out[base] = float(val)
            except ValueError:
                pass
    return out


def calibrate_chars_per_token(url, model, corpus, api_key, timeout):
    """One probe request from the reserved tail region -> measured chars/token.

    Uses the endpoint's own tokenizer via usage.prompt_tokens, so depth grids
    land close to nominal on every engine without shipping a tokenizer.
    """
    probe = corpus[len(corpus) - RESERVED_TAIL:
                   len(corpus) - RESERVED_TAIL + 50_000]
    m = one_request(url, model, [{"role": "user", "content": probe}],
                    1, api_key, timeout)
    pt = m["prompt_tokens_api"]
    if not pt:
        sys.exit("calibration failed: endpoint returned no usage.prompt_tokens "
                 "(scaling needs it; or pass --no-calibrate --chars-per-token)")
    cpt = len(probe) / pt
    print(f"calibration: {len(probe)} chars -> {pt} tokens = {cpt:.3f} chars/token",
          file=sys.stderr)
    return cpt


def build_prompt(approx_tokens: int) -> str:
    """Deterministic prompt of ~approx_tokens tokens (4 chars/token estimate)."""
    target_chars = approx_tokens * 4
    out = []
    n = 0
    while n < target_chars:
        seg = f"[{len(out)}] " + BASE_PARAGRAPH
        out.append(seg)
        n += len(seg)
    return "".join(out)


def tiny_png(w: int = 96, h: int = 96) -> str:
    """Two-colour checkerboard PNG as a data URI (same trick as bench/bench.py)."""
    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # 8-bit RGB
    raw = b""
    for y in range(h):
        row = b"\x00"
        for x in range(w):
            red = ((x // 12) + (y // 12)) % 2 == 0
            row += b"\xff\x00\x00" if red else b"\x00\x00\xff"
        raw += row
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    import base64
    return "data:image/png;base64," + base64.b64encode(png).decode()


def post_sse(url: str, payload: dict, api_key: str | None, timeout: float):
    """POST a chat completion with stream=True; yield (event, data) tuples.

    Handles reasoning models: deltas may carry `content` and/or
    `reasoning_content`. Events: 'first_any' (first delta of any kind),
    'first_content', 'delta', 'done'. Raises on transport failure.
    """
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json",
                 **({"Authorization": "***" + api_key} if api_key else {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        t_any = t_content = t_last = None
        n_any = n_content = n_reason = 0
        usage = None
        for raw_line in resp:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                txt = delta.get("content")
                rsn = delta.get("reasoning_content")
                if txt or rsn:
                    now = time.monotonic()
                    t_last = now
                    n_any += 1
                    if t_any is None:
                        t_any = now
                        yield ("first_any", {"t": now})
                    if txt:
                        n_content += 1
                        if t_content is None:
                            t_content = now
                            yield ("first_content", {"t": now})
                    if rsn:
                        n_reason += 1
                    yield ("delta", {"t": now, "text": txt or ""})
        yield ("done", {"t_any": t_any, "t_content": t_content, "t_last": t_last,
                        "n_any": n_any, "n_content": n_content,
                        "n_reason": n_reason, "usage": usage})


def chat_payload(model, messages, max_tokens, temperature=0.0, stream=True):
    p = {"model": model, "messages": messages,
         "max_tokens": max_tokens, "temperature": temperature,
         "stream": stream}
    if stream:
        p["stream_options"] = {"include_usage": True}
    return p


def one_request(url, model, messages, max_tokens, api_key, timeout):
    """Single streaming request -> metrics dict. Raises on failure.

    Reasoning-aware: ttft_s is time to the FIRST delta of any kind
    (reasoning counts — it is decoded work); ttft_content_s is time to the
    first visible-content delta. decode_tps covers all tokens (reasoning +
    content), excluding the first (it is inside ttft).
    """
    t0 = time.monotonic()
    t_any = t_content = t_last = None
    n_any = n_content = n_reason = 0
    usage = None
    for ev, d in post_sse(url, chat_payload(model, messages, max_tokens),
                          api_key, timeout):
        if ev == "first_any":
            t_any = d["t"]
        elif ev == "first_content":
            t_content = d["t"]
        elif ev == "delta":
            t_last = d["t"]
        elif ev == "done":
            (t_any, t_content, t_last, n_any, n_content, n_reason, usage) = (
                d["t_any"], d["t_content"], d["t_last"],
                d["n_any"], d["n_content"], d["n_reason"], d["usage"])
    if t_any is None:
        raise RuntimeError("stream produced no deltas (content or reasoning)")
    comp = None
    counted = False
    if usage and usage.get("completion_tokens"):
        comp = usage["completion_tokens"]
    else:
        comp = n_any
        counted = True
    prompt_tok = usage.get("prompt_tokens") if usage else None
    return {
        "ttft_s": round(t_any - t0, 4),
        "ttft_content_s": round(t_content - t0, 4) if t_content else None,
        "e2e_s": round(t_last - t0, 4),
        "completion_tokens": comp,
        "content_tokens": n_content,
        "reasoning_tokens": n_reason,
        "counted": counted,
        "prompt_tokens_api": prompt_tok,
        "decode_tps": round((comp - 1) / (t_last - t_any), 2)
                     if comp and comp > 1 and t_last and t_last > t_any else None,
    }


def warmup(url, model, api_key, timeout):
    try:
        one_request(url, model, [{"role": "user",
                    "content": "Say ok."}], 64, api_key, timeout)
        print("warmup: ok (excluded from results)", file=sys.stderr)
    except Exception as e:
        print(f"warmup FAILED (continuing): {e}", file=sys.stderr)


def make_record(args, mode, **kw):
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "mode": mode, "url": args.url, "model": args.model,
           "arm": args.arm, "host": args.host_tag or ""}
    rec.update(kw)
    return rec


def run_mode(args):
    url = args.url.rstrip("/") + "/chat/completions"
    msgs = lambda text: [{"role": "user", "content": text}]
    recs = []
    warmup(args.url.rstrip("/") + "/chat/completions", args.model,
           args.api_key, args.timeout)

    if args.mode in ("ttft", "context"):
        depths = [int(x) for x in args.depths.split(",")]
        for d in depths:
            prompt = build_prompt(d)
            m = one_request(url, args.model, msgs(prompt),
                            args.max_tokens, args.api_key, args.timeout)
            rec = make_record(args, args.mode, depth_tokens_approx=d,
                              prompt_chars=len(prompt), **m)
            if args.mode == "context" and m["prompt_tokens_api"]:
                rec["prefill_tps"] = round(
                    m["prompt_tokens_api"] / m["ttft_s"], 1)
            recs.append(rec)
            print(json.dumps(rec), file=sys.stderr)

    elif args.mode == "decode":
        prompt = build_prompt(2048)
        m = one_request(url, args.model, msgs(prompt),
                        args.max_tokens, args.api_key, args.timeout)
        recs.append(make_record(args, "decode", prompt_chars=len(prompt), **m))
        print(json.dumps(recs[-1]), file=sys.stderr)

    elif args.mode == "concurrency":
        prompt = build_prompt(2048)
        def worker(i):
            return one_request(url, args.model, msgs(prompt),
                               args.max_tokens, args.api_key, args.timeout)
        with ThreadPoolExecutor(max_workers=args.n) as ex:
            results = list(ex.map(worker, range(args.n)))
        ttfts = sorted(r["ttft_s"] for r in results)
        rates = [r["decode_tps"] for r in results if r["decode_tps"]]
        agg = sum(r["completion_tokens"] for r in results) / \
              max(r["e2e_s"] for r in results)
        def pct(p):
            k = (len(ttfts) - 1) * p
            f = int(k)
            return round(ttfts[f] + (ttfts[min(f + 1, len(ttfts) - 1)] - ttfts[f])
                         * (k - f), 3)
        recs.append(make_record(args, "concurrency", n=args.n,
                                ttft_p50=pct(0.5), ttft_p95=pct(0.95),
                                mean_decode_tps=round(statistics.mean(rates), 2)
                                if rates else None,
                                aggregate_tps=round(agg, 2),
                                per_stream=results))
        print(json.dumps(recs[-1]), file=sys.stderr)

    elif args.mode == "vision":
        content = [{"type": "text",
                    "text": "What two colours is the checkerboard? One word."}]
        content.append({"type": "image_url",
                        "image_url": {"url": tiny_png()}})
        m = one_request(url, args.model, [{"role": "user", "content": content}],
                        args.max_tokens, args.api_key, args.timeout)
        recs.append(make_record(args, "vision", **m))
        print(json.dumps(recs[-1]), file=sys.stderr)

    elif args.mode == "scaling":
        depths = [int(x) for x in args.depths.split(",")]
        corpus = load_corpus(args.corpus_dir)
        usable = len(corpus) - RESERVED_TAIL
        cpt = args.chars_per_token
        if not args.no_calibrate:
            cpt = calibrate_chars_per_token(url, args.model, corpus,
                                            args.api_key, args.timeout)
        used_skips = set()
        for d in depths:
            chars = int(d * cpt)
            if chars + len(SCALING_INSTRUCTION) > usable:
                sys.exit(f"depth {d} needs ~{chars} chars; usable corpus region "
                         f"is {usable} chars (max depth ~{int(usable / cpt)})")
            for k in range(args.prompts_per_depth):
                # deterministic unique skip per (depth, prompt); collisions
                # advance by a prime stride. Unique text => no prefix-cache
                # reuse between prompts (cold prefill by construction).
                span = usable - chars
                skip = (d * 1000003 + k * 999983) % span
                while skip in used_skips:
                    skip = (skip + 7919) % span
                used_skips.add(skip)
                text = corpus[skip:skip + chars] + SCALING_INSTRUCTION
                mb = scrape_metrics(args.metrics_url) if args.metrics_url else None
                m = one_request(url, args.model, msgs(text), args.max_tokens,
                                args.api_key, args.timeout)
                rec = make_record(args, "scaling", depth_nominal=d, prompt_idx=k,
                                  skip=skip, prompt_chars=len(text),
                                  chars_per_token=round(cpt, 4),
                                  corpus_dir=args.corpus_dir, **m)
                if m["prompt_tokens_api"]:
                    rec["prefill_tps"] = round(
                        m["prompt_tokens_api"] / m["ttft_s"], 1)
                ma = scrape_metrics(args.metrics_url) if args.metrics_url else None
                if mb and ma:
                    dsec = (ma.get("llamacpp:prompt_seconds_total", 0.0)
                            - mb.get("llamacpp:prompt_seconds_total", 0.0))
                    dtok = (ma.get("llamacpp:prompt_tokens_total", 0.0)
                            - mb.get("llamacpp:prompt_tokens_total", 0.0))
                    dcach = (ma.get("llamacpp:prompt_tokens_cached_total", 0.0)
                             - mb.get("llamacpp:prompt_tokens_cached_total", 0.0))
                    psec = (ma.get("llamacpp:tokens_predicted_seconds_total", 0.0)
                            - mb.get("llamacpp:tokens_predicted_seconds_total", 0.0))
                    ptok = (ma.get("llamacpp:tokens_predicted_total", 0.0)
                            - mb.get("llamacpp:tokens_predicted_total", 0.0))
                    rec["metrics_delta"] = {
                        "prompt_seconds": round(dsec, 3),
                        "prompt_tokens": int(dtok),
                        "prompt_tokens_cached": int(dcach),
                        "predicted_seconds": round(psec, 3),
                        "predicted_tokens": int(ptok),
                    }
                    if dsec > 0 and dtok > 0:
                        rec["prefill_tps_metrics"] = round(dtok / dsec, 1)
                    if psec > 0 and ptok > 0:
                        rec["decode_tps_metrics"] = round(ptok / psec, 1)
                    if m["prompt_tokens_api"]:
                        rec["cached_frac"] = round(
                            dcach / m["prompt_tokens_api"], 4)
                        if rec["cached_frac"] > 0.05:
                            print(f"WARNING depth {d} prompt {k}: "
                                  f"{rec['cached_frac']:.0%} of the prompt came "
                                  f"from cache — point is contaminated, rerun "
                                  f"after an engine reload", file=sys.stderr)
                recs.append(rec)
                print(json.dumps(rec), file=sys.stderr)

    return recs


def summarize(args, recs):
    lines = [f"## {args.mode} @ {args.url} (arm: {args.arm or 'unset'})", ""]
    if args.mode == "scaling":
        by_depth = {}
        for r in recs:
            by_depth.setdefault(r["depth_nominal"], []).append(r)
        hdr = ["depth (nominal)", "n", "actual tokens mean±sd",
               "prefill tps mean±sd", "decode tps mean±sd", "ttft_s mean",
               "cached_frac max"]
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("|" + "---|" * len(hdr))
        for d in sorted(by_depth):
            rs = by_depth[d]

            def ms(key):
                vals = [r[key] for r in rs if r.get(key) is not None]
                if not vals:
                    return "-"
                if len(vals) == 1:
                    return f"{vals[0]}"
                return f"{statistics.mean(vals):.1f}±{statistics.pstdev(vals):.1f}"

            toks = [r["prompt_tokens_api"] for r in rs if r.get("prompt_tokens_api")]
            ttfts = [r["ttft_s"] for r in rs if r.get("ttft_s") is not None]
            cmax = max((r.get("cached_frac") or 0) for r in rs)
            tok_s = (f"{statistics.mean(toks):.0f}±{statistics.pstdev(toks):.0f}"
                     if len(toks) > 1 else (f"{toks[0]:.0f}" if toks else "-"))
            ttft_s = f"{statistics.mean(ttfts):.2f}" if ttfts else "-"
            row = [str(d), str(len(rs)), tok_s, ms("prefill_tps"),
                   ms("decode_tps"), ttft_s, f"{cmax:.2%}"]
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)
    hdr = ["depth/approx", "ttft_s", "ttft_content_s", "decode_tps",
           "prefill_tps", "e2e_s", "completion_tokens", "reasoning_tokens"]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "---|" * len(hdr))
    for r in recs:
        if r["mode"] == "concurrency":
            lines.append(f"| n={r['n']} p50/p95 ttft "
                         f"{r['ttft_p50']}/{r['ttft_p95']}s | | | "
                         f"mean {r['mean_decode_tps']} | | "
                         f"agg {r['aggregate_tps']} tps | |")
            continue
        lines.append("| " + " | ".join(str(r.get(k) if r.get(k) is not None
                             else "-") for k in
                             ("depth_tokens_approx", "ttft_s", "ttft_content_s",
                              "decode_tps", "prefill_tps", "e2e_s",
                              "completion_tokens", "reasoning_tokens"))
                     + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", required=True, help="OpenAI base, e.g. http://host:8081/v1")
    ap.add_argument("--model", default=None,
                    help="model id (default: first from /v1/models)")
    ap.add_argument("--mode", required=True,
                    choices=("ttft", "decode", "context", "scaling",
                             "concurrency", "vision"))
    ap.add_argument("--depths", default="512,2048,8192",
                    help="comma-separated approx token depths (ttft/context/scaling)")
    ap.add_argument("--n", type=int, default=4, help="concurrency width")
    ap.add_argument("--prompts-per-depth", type=int, default=3,
                    help="scaling: unique prompts per depth (averaged)")
    ap.add_argument("--corpus-dir", default="/opt/scream/src/strata",
                    help="scaling: text corpus root (docs/*.md + src/**/*.cpp)")
    ap.add_argument("--chars-per-token", type=float, default=3.3,
                    help="scaling: fallback ratio when --no-calibrate")
    ap.add_argument("--no-calibrate", action="store_true",
                    help="scaling: skip the probe request, use --chars-per-token")
    ap.add_argument("--metrics-url", default=None,
                    help="scaling: prometheus endpoint for per-request engine "
                         "metric deltas (coldness check + engine-side rates)")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--arm", default=None, help="label stored in every record")
    ap.add_argument("--host-tag", default=None, help="free-form host/engine note")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--out", default=None, help="write JSONL here (else stdout)")
    ap.add_argument("--summary-out", default=None, help="write markdown summary")
    args = ap.parse_args()

    if args.model is None:
        with urllib.request.urlopen(args.url.rstrip("/") + "/models",
                                    timeout=30) as r:
            data = json.loads(r.read())
        args.model = data["data"][0]["id"]
        print(f"model auto-detected: {args.model}", file=sys.stderr)

    recs = run_mode(args)
    text = "\n".join(json.dumps(r) for r in recs)
    if args.out:
        with open(args.out, "a") as f:
            f.write(text + "\n")
        print(f"wrote {len(recs)} records -> {args.out}", file=sys.stderr)
    else:
        print(text)
    summary = summarize(args, recs)
    print(summary)
    if args.summary_out:
        with open(args.summary_out, "a") as f:
            f.write(summary + "\n\n")


if __name__ == "__main__":
    main()
