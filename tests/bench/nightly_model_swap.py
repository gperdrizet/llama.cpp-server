#!/usr/bin/env python3
'''One-shot model pointer swap for the nightly optuna bench.

Rotates which model's study the nightly run chugs through: edits the
nightly config's `study_config` to point at a new model's study config.
Built for a one-shot systemd user timer in the small hours (e.g. swap
from model A's 5-night window to model B at 00:30, before the 01:00
bench trigger), so the switch happens unattended.

Safety: the nightly config is backed up to `<config>.bak-<utc stamp>`
before the edit, the new study config is validated (exists relative to
the repo root, is valid JSON), and the write is atomic (tmp + rename).
Every swap is appended to `model-swap.log` in the nightly results dir
and printed to stdout (the journal).

Usage:
    nightly_model_swap.py <nightly_config> <new_study_config_relpath>
        <nightly_config>         e.g. tests/config/llama-server-optuna-bench/nightly.json
        <new_study_config_relpath>  repo-relative, e.g.
        tests/config/llama-server-optuna-bench/Qwen3.8-27B.json
        Force-swap the pointer to <new_study_config_relpath> (no hold check).

    nightly_model_swap.py --hold <hold_rel> <nightly_config> <new_study_config_relpath>
        Swap only if the held study (the one the pointer currently names) has
        reached its COMPLETE bar; otherwise leave the pointer alone and log a
        hold (for a one-shot "retry next fire" timer).

    nightly_model_swap.py --rotate <nightly_config> <chain_1> <chain_2> ...
        Self-advancing rotation. Read the pointer, find it in the chain, and
        advance to the NEXT link only if the current study has reached its
        COMPLETE bar. If the current study is the last link, no-op (rotation
        complete). Designed for a DAILY timer: it re-checks every fire and
        keeps holding until the bar is met, so a slow model never strands the
        rotation (a one-shot --hold timer with no retry dies silently when its
        date is missed).

Exit codes: 0 = swapped (or a deliberate no-op/hold); 1 = validation failure
(config NOT touched).

The COMPLETE bar for a study is `hold_release_at` in its study config, falling
back to `n_trials` (so a config without hold_release_at keeps the old
"all n_trials COMPLETE" semantics). `hold_release_at` lets a model yield the
GPU once it has enough data to be meaningfully tuned, instead of the full
n_trials — the pruned trials stay in the study DB as a record of the space's
edges.
'''

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NIGHTLY_LOGDIR = (REPO_ROOT / "tests" / "results" /
                  "llama-server-optuna-bench" / "nightly")


def held_study_done(hold_rel: str) -> int:
    '''Return the COMPLETE trial count of the held study (the study the
    nightly config currently points at).'''
    hold_cfg_path = (REPO_ROOT / hold_rel).resolve()
    hold_cfg = json.loads(hold_cfg_path.read_text())
    # same DB location the bench tool itself uses
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from llama_server_optuna_bench import default_db_path
    db_path = Path(hold_cfg.get("storage",
                                str(default_db_path(hold_cfg))))
    if not db_path.is_file():
        return 0
    import sqlite3
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        (n,) = db.execute(
            "SELECT COUNT(*) FROM trials WHERE state = 'COMPLETE'"
        ).fetchone()
    finally:
        db.close()
    return n


def release_bar(study_rel: str) -> int:
    '''The COMPLETE count at which a study yields the GPU: `hold_release_at`
    in its config, falling back to `n_trials` (old all-of-n_trials semantics).'''
    cfg = json.loads((REPO_ROOT / study_rel).resolve().read_text())
    return int(cfg.get("hold_release_at", cfg.get("n_trials", 100)))


def _do_swap(cfg_path: Path, new_study_rel: str, logline) -> int:
    '''Validate `new_study_rel`, back up `cfg_path`, atomically point the
    nightly config at `new_study_rel`. Returns 0 (swapped, or an idempotent
    no-op when already there) or 1 (validation failure — config untouched).
    Hold/rotation decisions belong to the caller; this is the mechanical
    pointer change.'''
    new_study_path = (REPO_ROOT / new_study_rel).resolve()
    if not new_study_path.is_file():
        logline(f"ABORT: new study config not found (repo-relative "
                f"{new_study_rel!r} -> {new_study_path})")
        return 1
    try:
        new_study = json.loads(new_study_path.read_text())
    except json.JSONDecodeError as e:
        logline(f"ABORT: new study config is not valid JSON: {e}")
        return 1
    if not new_study.get("model_name") and not new_study.get("study_name"):
        logline("ABORT: new study config has neither model_name nor study_name")
        return 1

    cfg = json.loads(cfg_path.read_text())
    old = cfg.get("study_config")
    if old == new_study_rel:
        logline(f"no-op: nightly config already points at {new_study_rel} "
                f"(model={new_study.get('model_name')}); nothing to do")
        return 0

    backup = cfg_path.with_name(
        f"{cfg_path.name}.bak-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
    backup.write_text(cfg_path.read_text())
    logline(f"backup -> {backup}")

    cfg["study_config"] = new_study_rel
    fd, tmp = tempfile.mkstemp(dir=str(cfg_path.parent),
                               prefix=f".{cfg_path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=4)
            f.write("\n")
        os.replace(tmp, cfg_path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    logline(f"SWAP OK: study_config {old!r} -> {new_study_rel!r} "
            f"(model={new_study.get('model_name')}, "
            f"study={new_study.get('study_name')})")
    return 0


def _rotate(cfg_path: Path, chain, logline) -> int:
    '''Advance the pointer one link along `chain` when the current study has
    reached its COMPLETE bar. Re-checks every call (daily timer), so a slow
    model keeps holding — and never strands the rotation — until it finishes.'''
    cfg = json.loads(cfg_path.read_text())
    current = cfg.get("study_config")
    if current not in chain:
        logline(f"ROTATE no-op: current pointer {current!r} is not in the "
                f"chain {chain}; nothing to do (check nightly.json)")
        return 0
    idx = chain.index(current)
    if idx == len(chain) - 1:
        logline(f"ROTATE: current {current!r} is the LAST link in the chain; "
                f"rotation complete, nothing to do")
        return 0
    next_rel = chain[idx + 1]
    done = held_study_done(current)
    need = release_bar(current)
    if done < need:
        logline(f"ROTATE hold: {current!r} only {done}/{need} COMPLETE; keeping "
                f"it pointed and will re-check on the next fire")
        return 0
    logline(f"ROTATE released: {current!r} has {done}/{need} COMPLETE; "
            f"advancing to {next_rel!r}")
    return _do_swap(cfg_path, next_rel, logline)


def main() -> int:
    args = sys.argv[1:]
    now = datetime.now().astimezone()

    def logline(msg: str) -> None:
        line = f"[{now:%Y-%m-%d %H:%M:%S %Z}] {msg}"
        print(line, flush=True)
        try:
            NIGHTLY_LOGDIR.mkdir(parents=True, exist_ok=True)
            with open(NIGHTLY_LOGDIR / "model-swap.log", "a",
                      encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError as e:
            print(f"(could not append model-swap.log: {e})", file=sys.stderr)

    if not args:
        print(__doc__, file=sys.stderr)
        return 1

    if args[0] == "--rotate":
        if len(args) < 3:
            print(__doc__, file=sys.stderr)
            return 1
        cfg_path = Path(args[1]).expanduser().resolve()
        chain = args[2:]
        if not cfg_path.is_file():
            logline(f"ABORT: nightly config not found: {cfg_path}")
            return 1
        return _rotate(cfg_path, chain, logline)

    if args[0] == "--hold":
        if len(args) != 4:
            print(__doc__, file=sys.stderr)
            return 1
        hold_rel, cfg_path, new_study_rel = args[1:]
        cfg_path = Path(cfg_path).expanduser().resolve()
        if not cfg_path.is_file():
            logline(f"ABORT: nightly config not found: {cfg_path}")
            return 1
        cfg = json.loads(cfg_path.read_text())
        old = cfg.get("study_config")
        if old != hold_rel:
            logline(f"HOLD no-op: nightly config points at {old!r}, not the "
                    f"held {hold_rel!r}; not my rotation to perform")
            return 0
        done = held_study_done(hold_rel)
        need = release_bar(hold_rel)
        if done < need:
            logline(f"HOLD: {hold_rel!r} study only {done}/{need} COMPLETE; "
                    f"keeping it pointed and NOT swapping (will retry next "
                    f"fire)")
            return 0
        logline(f"HOLD released: {hold_rel!r} has {done}/{need} COMPLETE")
        return _do_swap(cfg_path, new_study_rel, logline)

    # plain force-swap: nightly_model_swap.py <nightly_config> <new_rel>
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        return 1
    cfg_path, new_study_rel = args
    cfg_path = Path(cfg_path).expanduser().resolve()
    if not cfg_path.is_file():
        logline(f"ABORT: nightly config not found: {cfg_path}")
        return 1
    return _do_swap(cfg_path, new_study_rel, logline)


if __name__ == "__main__":
    sys.exit(main())
