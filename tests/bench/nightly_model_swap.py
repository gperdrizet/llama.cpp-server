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

Exit codes: 0 = swapped (or already pointing there — idempotent);
1 = validation failure (config NOT touched).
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


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 1
    cfg_path = Path(sys.argv[1]).expanduser().resolve()
    new_study_rel = sys.argv[2]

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

    if not cfg_path.is_file():
        logline(f"ABORT: nightly config not found: {cfg_path}")
        return 1
    cfg = json.loads(cfg_path.read_text())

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


if __name__ == "__main__":
    sys.exit(main())
