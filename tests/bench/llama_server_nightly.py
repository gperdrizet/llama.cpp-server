#!/usr/bin/env python3
'''Unattended nightly wrapper for llama-server-optuna-bench.

Lets a study's search space be "chugged through" in the middle of the night
without anyone sitting on the terminal:

  * The systemd USER timer fires every day at 23:30 local
    (~/.config/systemd/user/llama-bench-nightly.timer; linger is on, so it
    fires without a login session).
  * This wrapper first verifies the night is SAFE for a GPU takeover:
      - local time is inside `start_window` (so a late trigger after a
        reboot or suspend cannot take production down at 9am);
      - no other nightly run holds the lock (flock on
        /tmp/llama-bench-nightly.lock);
      - docker is reachable;
      - the production container(s) (from the study config) are RUNNING —
        if they are down, someone is on the GPU or the node is in a bad
        state, so tonight is skipped;
      - no `llmsrvbench-*` container is already running;
      - enough time remains before the deadline
        deadline = min(now + budget_hours, next hard_deadline).
  * It then runs the bench tool with `--deadline`. The tool stops
    production, resumes the study from the per-model SQLite db, runs
    trials until the deadline (no new trial starts past it), writes
    summary.json, and RESTORES THE PRODUCTION CONTAINERS in a finally —
    on a clean finish, on the deadline stop, AND on any crash.
  * Finally the wrapper verifies production is actually back up and writes
    a status file for the morning review.

Artifacts (all under tests/results/llama-server-optuna-bench/nightly/):
  * YYYY-MM-DD.log         — full stdout of the night's bench run + the
                             wrapper's own skip/verdict lines
  * YYYY-MM-DD.status.json — structured outcome (skipped? exit code,
                             deadline, trial counts, production restored?)

Exit codes: 0 = ran to the deadline OR skipped for a recorded reason;
1 = the bench finished but the wrapper could NOT verify that the
production containers are running (the log says why — start them
manually); 2 = configuration/usage error. systemd surfaces the 1 case as
a failed unit.

Manual use:
  .venv/bin/python tests/bench/llama_server_nightly.py --dry-run
      everything is checked and the planned run is printed, but nothing is
      touched (no log file, no containers).
  .venv/bin/python tests/bench/llama_server_nightly.py --force
      ignore the start window (to test the pipeline during the day); the
      production-must-be-running checks are NOT relaxed.
'''

import argparse
import fcntl
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH = REPO_ROOT / "tests" / "bench" / "llama_server_optuna_bench.py"
NIGHTLY_LOGDIR = (REPO_ROOT / "tests" / "results" /
                  "llama-server-optuna-bench" / "nightly")
LOCK_PATH = Path("/tmp/llama-bench-nightly.lock")
BENCH_CONTAINER_PREFIX = "llmsrvbench-"


def parse_hhmm(spec: str):
    '''"HH:MM" -> (hour, minute), validated.'''
    try:
        h, m = str(spec).split(":")
        h, m = int(h), int(m)
    except (ValueError, AttributeError):
        raise ValueError(f"bad HH:MM value: {spec!r}")
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"bad HH:MM value: {spec!r}")
    return h, m


def in_window(now: datetime, start: str, end: str) -> bool:
    '''True if local time is inside [start, end); the window may span
    midnight (e.g. 22:30 -> 01:00).'''
    s = parse_hhmm(start)
    e = parse_hhmm(end)
    cur = (now.hour, now.minute)
    if s <= e:
        return s <= cur < e
    return cur >= s or cur < e


def next_occurrence(spec: str, now: datetime) -> datetime:
    '''Next occurrence of local "HH:MM" strictly after `now` (today if
    still ahead, otherwise tomorrow).'''
    h, m = parse_hhmm(spec)
    cand = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if cand <= now:
        cand += timedelta(days=1)
    return cand


def docker_state():
    '''docker-py client + {container_name: status} for all containers, or
    (None, None) when docker is unreachable.'''
    try:
        import docker
        client = docker.from_env()
        names = {c.name: c.status for c in client.containers.list(all=True)}
        return client, names
    except Exception:
        return None, None


def study_trial_count(study_cfg: dict, db_path: Path):
    '''Number of trials in the study's db, or None (no db / no study yet).'''
    if not db_path.is_file():
        return None
    try:
        import optuna
        storage = optuna.storages.RDBStorage(f"sqlite:///{db_path}")
        study_name = (study_cfg.get("study_name")
                      or f"{study_cfg['model_name']}-optuna")
        if study_name not in optuna.study.get_all_study_names(storage):
            return None
        return len(optuna.load_study(study_name=study_name,
                                     storage=storage).trials)
    except Exception:
        return None


class Night:
    '''Holds the parsed plan + the log file (None in --dry-run mode).'''

    def __init__(self, cfg: dict, now: datetime, dry_run: bool):
        self.now = now
        self.dry_run = dry_run
        self.studycfg = json.loads(Path(cfg["study_config"]).read_text())
        self.window = cfg.get("start_window", ["22:30", "01:00"])
        self.budget_h = float(cfg.get("budget_hours", 4.5))
        self.hard_deadline = cfg.get("hard_deadline")
        self.min_remaining_h = float(cfg.get("min_remaining_hours", 2))

        self.log_path = NIGHTLY_LOGDIR / f"{now:%Y-%m-%d}.log"
        self.status_path = NIGHTLY_LOGDIR / f"{now:%Y-%m-%d}.status.json"
        self.log = None
        if not dry_run:
            NIGHTLY_LOGDIR.mkdir(parents=True, exist_ok=True)
            self.log = open(self.log_path, "a", encoding="utf-8")

    def logline(self, msg: str) -> None:
        line = f"[{datetime.now().astimezone():%Y-%m-%d %H:%M:%S %Z}] {msg}"
        print(line, flush=True)
        if self.log is not None:
            self.log.write(line + "\n")
            self.log.flush()

    def plan_deadline(self):
        '''deadline = min(now + budget, next hard_deadline).'''
        deadline = self.now + timedelta(hours=self.budget_h)
        if self.hard_deadline:
            deadline = min(deadline, next_occurrence(self.hard_deadline,
                                                     self.now))
        return deadline

    def finish_status(self, **fields) -> None:
        if self.log is None:
            return  # --dry-run: no files at all
        status = {
            "date": f"{self.now:%Y-%m-%d}",
            "study_config": self.studycfg.get("study_name"),
            "log": str(self.log_path),
            "ended_at": datetime.now().astimezone().isoformat(),
        }
        status.update(fields)
        self.log.close()
        self.status_path.write_text(json.dumps(status, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, required=True,
                        help="nightly config JSON (study_config, start_window, "
                             "budget_hours, hard_deadline, min_remaining_hours)")
    parser.add_argument("--dry-run", action="store_true",
                        help="check everything and print the plan; touch "
                             "nothing, write no files")
    parser.add_argument("--force", action="store_true",
                        help="ignore the start window (the production-"
                             "must-be-running checks still apply)")
    args = parser.parse_args()

    cfg_path = Path(args.config).expanduser().resolve()
    if not cfg_path.is_file():
        print(f"config not found: {cfg_path}", file=sys.stderr)
        return 2
    cfg = json.loads(cfg_path.read_text())

    study_cfg_path = (REPO_ROOT / cfg["study_config"]).resolve()
    if not study_cfg_path.is_file():
        print(f"study_config not found: {study_cfg_path}", file=sys.stderr)
        return 2
    venv_python = REPO_ROOT / ".venv" / "bin" / "python"
    if not venv_python.is_file():
        print(f"venv python not found: {venv_python}", file=sys.stderr)
        return 2

    now = datetime.now().astimezone()
    night = Night(cfg, now, dry_run=args.dry_run)
    studycfg = night.studycfg
    prod_names = studycfg.get("production_containers", ["llama-cuda"])

    def skip(reason: str) -> int:
        night.finish_status(skipped=True, reason=reason)
        night.logline(f"SKIP: {reason}")
        return 0

    # 1. start window — the guard against a late trigger after reboot/suspend
    if not args.force and not in_window(now, night.window[0], night.window[1]):
        return skip(f"local time {now:%H:%M} is outside start_window "
                    f"[{night.window[0]}, {night.window[1]})")

    # 2. single nightly run at a time
    lock = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, OSError):
        return skip("another nightly bench run holds the lock "
                    f"({LOCK_PATH})")

    # 3. docker reachable + production RUNNING + no bench already on the GPU
    client, states = docker_state()
    if client is None:
        return skip("docker unreachable; not touching the GPU")
    down = [n for n in prod_names if states.get(n) != "running"]
    if down:
        return skip(f"production container(s) not running: "
                    f"{ {n: states.get(n, 'absent') for n in down} } — "
                    f"someone may be on the GPU or the node is in a bad "
                    f"state; leaving it alone")
    if any(name.startswith(BENCH_CONTAINER_PREFIX) and st == "running"
           for name, st in states.items()):
        return skip("an llmsrvbench-* container is already running")

    # 4. deadline math
    deadline = night.plan_deadline()
    remaining = deadline - now
    if remaining < timedelta(hours=night.min_remaining_h):
        return skip(f"only {remaining / timedelta(hours=1):.1f} h left "
                    f"before deadline {deadline:%Y-%m-%d %H:%M} (< "
                    f"min_remaining_hours {night.min_remaining_h:g}); "
                    f"not worth taking production down")

    night.logline(
        f"nightly bench starting: study={studycfg.get('study_name')} "
        f"config={study_cfg_path} window=[{night.window[0]},"
        f"{night.window[1]}) budget={night.budget_h:g}h "
        f"hard_deadline={night.hard_deadline} "
        f"deadline={deadline:%Y-%m-%d %H:%M} "
        f"production={prod_names} force={args.force} dry_run={args.dry_run}")

    if args.dry_run:
        import importlib.util
        spec = importlib.util.spec_from_file_location("llama_server_optuna_bench", BENCH)
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        db_path = bench.default_db_path(studycfg)
        would_run = [str(venv_python), str(BENCH), "--config",
                    str(study_cfg_path), "--deadline", "…"]
        night.logline(f"dry run: would run {would_run}")
        night.logline(f"dry run: db={db_path} (trials so far: "
                      f"{study_trial_count(studycfg, db_path)})  "
                      f"output={bench.default_output_dir(studycfg)}")
        night.logline("dry run: nothing was touched")
        return 0

    # 5. run the bench with the wall-clock deadline
    import importlib.util
    spec = importlib.util.spec_from_file_location("llama_server_optuna_bench", BENCH)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    db_path = bench.default_db_path(studycfg)
    n_before = study_trial_count(studycfg, db_path)

    cmd = [str(venv_python), str(BENCH),
           "--config", str(study_cfg_path),
           "--deadline", deadline.strftime("%Y-%m-%dT%H:%M")]
    # NB: do NOT wrap this in `with night.log:`. That context manager closes
    # the file the instant subprocess.run() returns, so the "nightly bench
    # done" logline and finish_status() below then crash with "I/O operation
    # on closed file" — the bug that made every run night show as a failed
    # systemd unit even though the bench itself succeeded. finish_status()
    # closes the log on both the success and the not-restored paths.
    night.log.write(f"\n$ {' '.join(cmd)}\n"
                    f"  started {now:%Y-%m-%d %H:%M:%S}  "
                    f"n_trials_before={n_before}\n\n")
    night.log.flush()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT),
                          stdout=night.log, stderr=subprocess.STDOUT)
    rc = proc.returncode
    n_after = study_trial_count(studycfg, db_path)

    # 6. the wrapper's safety net: production MUST be back. The bench tool's
    #    finally already restores on clean finish, deadline stop, and crash —
    #    this catches the uncatchable case (a hard kill, e.g. OOM-kill or
    #    power blip, that skipped the finally).
    _client, states = docker_state()
    prod_running = (states is not None
                    and all(states.get(n) == "running" for n in prod_names))
    if not prod_running:
        night.logline(
            f"!! PRODUCTION NOT RESTORED: states={states} — start it "
            f"manually: docker start {' '.join(prod_names)}")
        night.finish_status(skipped=False, exit_code=rc,
                            deadline=f"{deadline:%Y-%m-%dT%H:%M}",
                            n_trials_before=n_before,
                            n_trials_after=n_after,
                            production_restored=False)
        return 1

    night.logline(
        f"nightly bench done: bench exit={rc} trials {n_before} -> {n_after} "
        f"production restored")
    night.finish_status(skipped=False, exit_code=rc,
                        deadline=f"{deadline:%Y-%m-%dT%H:%M}",
                        n_trials_before=n_before,
                        n_trials_after=n_after,
                        production_restored=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
