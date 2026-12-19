"""The host side of gpuq: run ROOT/gpuq/pending one job at a time, in byte order of name (python3 runner.py ROOT FLOOR_GIB).

A job is NAME.json, a `contract.Job` (`gpuq run`, `pipeline`, ...); every secrets/NAME (`gpuq secret set`) is set
in its environment as NAME.
It waits until MemAvailable reaches FLOOR_GIB plus its `mem_gib`, moves to running/, runs niced and lands in done/
(exit 0) or failed/, its exit code in queue.log and its output in logs/NAME.log. A job that lands in failed/ halts
the queue (HALTED holds the reason; `gpuq resume` removes it), so a fault that repeats cannot run through every job behind it.
The job runs in a process group of its own under a wrapper outside it, which records the job's
exit code and then empties the group (`stop`: TERM, then KILL after GPUQ_GRACE seconds) before it exits, so the next
job starts only once nothing of this one runs, with or without a runner. A job with `timeout_s` runs under `timeout`,
inside its group: TERM after that many seconds, KILL after GPUQ_GRACE, rc 124 (137 if KILLed). The runner never kills a job: one it finds in
running/ when it starts is waited on if alive and failed with the reason if not, so a runner can be stopped and
restarted under a running job.
Stdlib only: the host's python3 runs it, not a venv.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from contextlib import suppress
from datetime import datetime
from pathlib import Path

try:
  from contract import Job  # on the host: uploaded beside this file
except ImportError:  # imported as tiny_gpuq.runner (the tests)
  from tiny_gpuq.contract import Job

POLL = float(os.environ.get("GPUQ_POLL", "60"))
# `stop PGID` returns once the group has no member: TERM, then KILL after GPUQ_GRACE seconds. A pgid with members is never reused.
STOP = """stop() {
  kill -TERM -- -"$1"; t=$((SECONDS + ${GPUQ_GRACE:-30}))
  while kill -0 -- -"$1"; do [ $SECONDS -lt $t ] || kill -KILL -- -"$1"; sleep 0.1; done
} 2>/dev/null"""
# $0: running/NAME.rc. `set -m` starts the job in a group of its own; NAME.pid is "WRAPPER JOB_PGID". KILL alone ends the wrapper.
WRAPPER = (
  STOP
  + '''
set -m; nice -n 10 timeout -k "${GPUQ_GRACE:-30}" "${GPUQ_TIMEOUT:-0}" "$@" & job=$!; set +m; trap "" TERM
{ echo "$$ $job" > "${0%rc}pid.tmp" && mv "${0%rc}pid.tmp" "${0%rc}pid"; } || { echo "gpuq: no pid file, so the job is stopped" >&2; stop "$job"; }
wait "$job"; echo $? > "$0"; stop "$job"'''
)


def note(q: Path, text: str) -> None:
  with (q / "queue.log").open("a") as log:
    log.write(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {text}\n")


def available_gib() -> float:
  with suppress(OSError):
    return next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")) / 2**20
  return float("inf")  # no /proc/meminfo: not a Linux host


def alive(pid: int, name: str) -> bool:
  """Whether `pid` is still NAME's wrapper (its $0, followed by the job's argv, is running/NAME.rc) and not a zombie: a pid can be reused."""
  ps = subprocess.run(["ps", "-ww", "-o", "stat=,args=", "-p", str(pid)], capture_output=True, text=True).stdout.split(None, 1)
  return len(ps) == 2 and "Z" not in ps[0] and f"running/{name}.rc " in ps[1]


def need_gib(job: Path) -> float:
  with suppress(OSError, ValueError, AttributeError):
    return float(json.loads(job.read_text()).get("mem_gib", 0))
  return 0.0  # unreadable: let launch fail it with the reason


def should_run(q: Path, job: Job) -> bool:
  if not job.after:
    return True
  previous = q / "done" / f"{job.after}.json"
  if not previous.is_file():
    raise ValueError(f"missing completed predecessor {job.after}")
  if (q / "done" / f"{job.after}.skipped").exists():
    return False
  if not job.gate:
    return True
  path = (q.parent / job.gate).resolve(strict=True)
  if not path.is_relative_to(q.parent.resolve() / "runs") or not path.is_file():
    raise ValueError("invalid gate location")
  decision = json.loads(path.read_text())["passed"]
  if not isinstance(decision, bool):
    raise ValueError("expected a boolean passed field")
  return decision


def launch(q: Path, root: Path, job: Path) -> subprocess.Popen[bytes]:
  """Start a job in running/ under the wrapper, which writes NAME.pid, then NAME.rc, and exits once the job's group is empty."""
  env = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
  spec = Job.from_json(job.read_text())
  cwd = root / "code" / spec.commit
  argv = [os.path.expanduser(a) for a in (spec.python, "-u", *spec.argv)]
  secrets = {p.name: p.read_text() for p in (q / "secrets").iterdir() if re.fullmatch(r"[A-Z_][A-Z0-9_]*", p.name)}  # read at start
  env = {**env, **secrets, "PYTHONPATH": os.pathsep.join((str(cwd), str(q / "runtime"))), "GPUQ_TIMEOUT": str(spec.timeout_s), **spec.env}
  progress = q / "progress"
  progress.mkdir(exist_ok=True)
  dest = progress / f"{job.stem}.json"
  dest.unlink(missing_ok=True)
  env["GPUQ_PROGRESS"] = str(dest)
  boot = Path("/proc/sys/kernel/random/boot_id")
  start = dict(boot=boot.read_text().strip() if boot.exists() else "", digest=hashlib.sha256(job.read_bytes()).hexdigest())
  (progress / f"{job.stem}.start").write_text(json.dumps(start))
  running = q / "running"
  for stale in (".rc", ".pid"):  # a runner that died while filing a released job's earlier run
    (running / f"{job.stem}{stale}").unlink(missing_ok=True)
  with (q / "logs" / f"{job.stem}.log").open("ab") as log:
    proc = subprocess.Popen(
      ["bash", "-c", WRAPPER, str(running / f"{job.stem}.rc"), *argv],
      cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )  # fmt: skip
  return proc


def finish(q: Path, job: Path, why: str) -> None:
  """File a job that is no longer running under its exit code; `why` explains a job that left none."""
  rc_file, pid_file = (q / "running" / f"{job.stem}{suffix}" for suffix in (".rc", ".pid"))
  rc = rc_file.read_text().strip() if rc_file.exists() else ""
  if not rc:
    with (q / "logs" / f"{job.stem}.log").open("a") as log:
      log.write(f"\ngpuq: {why}\n")
  # Keep the running job recoverable until the halt is persisted, including if logging or filing fails.
  if rc != "0":
    halt = f"HALT after {job.stem} rc={rc or 'none'}; gpuq resume starts the queue again"
    (q / "HALTED").write_text(halt + "\n")
    note(q, halt)
  job.rename(ended := q / ("done" if rc == "0" else "failed") / job.name)
  ended.touch()  # status lists the latest ends by this
  rc_file.unlink(missing_ok=True)
  pid_file.unlink(missing_ok=True)
  note(q, f"END {job.stem} rc={rc or 'none'}" + ("" if rc else f" ({why})"))


def settle(q: Path, job: Path) -> None:
  """File a job whose wrapper this runner saw exit, once the job's group is empty: a KILLed wrapper could not empty it."""
  pid_file = q / "running" / f"{job.stem}.pid"
  if pid_file.exists():
    subprocess.run(["bash", "-c", STOP + '\nstop "$1"', "stop", pid_file.read_text().split()[-1]], check=False)
  finish(q, job, "it recorded no exit code (its wrapper was killed, or the rc file could not be written)")


def main() -> None:
  root, floor = Path(sys.argv[1]).expanduser(), float(sys.argv[2])
  q = root / "gpuq"
  for folder in ("pending", "running", "done", "failed", "hold", "logs", "secrets"):
    (q / folder).mkdir(parents=True, exist_ok=True)
  (q / "secrets").chmod(0o700)
  lock = (q / "runner.lock").open("w")
  try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError:
    raise SystemExit("gpuq: another runner holds runner.lock") from None
  with suppress(OSError):
    os.setsid()  # outlive the ssh session that started it
  (q / "runner.batch").write_text(f"{os.getpid()}\n")
  (q / "runner.pid").write_text(f"{os.getpid()}\n")
  note(q, f"RUNNER start pid={os.getpid()} floor={floor:g}GiB")
  for job in sorted(p for p in (q / "running").iterdir() if p.suffix == ".json"):
    pid_file = q / "running" / f"{job.stem}.pid"
    if not pid_file.exists():
      finish(q, job, "found in running/ with no pid: not started by this runner")
      continue
    pid = int(pid_file.read_text().split()[0])
    if not alive(pid, job.stem):  # its group's pgid may be someone else's by now
      # Record evidence for an explicit recover command. No automatic retries.
      meta = q / "progress" / f"{job.stem}.start"
      boot = Path("/proc/sys/kernel/random/boot_id")
      rc = q / "running" / f"{job.stem}.rc"
      if meta.exists() and boot.exists() and (not rc.exists() or rc.read_text().strip() in ("", "143", "137")):
        with suppress(ValueError, OSError):
          data = json.loads(meta.read_text())
          if isinstance(data, dict) and data.get("boot") and data["boot"] != boot.read_text().strip():
            data["interrupted"] = True
            meta.write_text(json.dumps(data))
      finish(q, job, "died while no runner watched it")
      continue
    note(q, f"ADOPT {job.stem} pid={pid}")
    while alive(pid, job.stem):
      time.sleep(POLL)
    settle(q, job)
  waiting = ""
  while True:
    if (q / "HALTED").exists():
      time.sleep(POLL)
      continue
    jobs = sorted(p for p in (q / "pending").iterdir() if p.suffix == ".json" and not p.name.startswith("."))
    if not jobs:
      time.sleep(POLL)
      continue
    job, need = jobs[0], floor + need_gib(jobs[0])
    if (have := available_gib()) < need:
      if waiting != job.name:
        note(q, f"WAIT {job.stem} needs {need:g} GiB available, has {have:.1f}")
        waiting = job.name
      time.sleep(POLL)
      continue
    waiting, running = "", q / "running" / job.name
    try:
      job.rename(running)
    except FileNotFoundError:
      continue  # held or renamed meanwhile
    note(q, f"START {job.stem}")
    try:
      if not should_run(q, Job.from_json(running.read_text())):
        skipped = q / "done" / f"{job.stem}.skipped"
        skipped.touch()
        running.rename(q / "done" / job.name)
        note(q, f"SKIP {job.stem} gate closed")
        continue
      proc = launch(q, root, running)
    except (OSError, ValueError, KeyError, TypeError) as error:
      finish(q, running, f"could not start: {error!r}")
      continue
    proc.wait()
    settle(q, running)


if __name__ == "__main__":
  main()
