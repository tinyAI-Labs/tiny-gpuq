"""A short host-side inspection. Executed via python3 stdin. No project or GPU library imports."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any

STATES = ("running", "pending", "failed", "done", "hold")


def text(path: Path) -> str:
  with suppress(FileNotFoundError):
    return path.read_text().strip()
  return ""


def snapshot(q: Path, name: str) -> dict[str, Any]:
  jobs = {k: sorted(p.stem for p in (q / k).glob("*.json") if not p.name.startswith(".")) for k in STATES}
  if not name:
    name = next(iter(jobs["running"] or jobs["pending"]), "")
  if name and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
    raise ValueError("invalid job name")
  state = next((k for k in STATES if name in jobs[k]), "unknown" if name else "idle")
  if state == "done" and (q / "done" / f"{name}.skipped").exists():
    state = "skipped"
  pid = text(q / "runner.pid")
  alive = pid.isdigit() and "runner.py" in subprocess.run(["ps", "-ww", "-o", "args=", "-p", pid], capture_output=True, text=True).stdout
  info: dict[str, Any] = dict(
    job=name or None,
    state=state,
    runner=bool(alive),
    halt=text(q / "HALTED") or None,
    running=jobs["running"],
    pending=len(jobs["pending"]),
    next=next(iter(jobs["pending"]), None),
  )
  with suppress(OSError, subprocess.TimeoutExpired):
    gpu = subprocess.run(
      ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
      capture_output=True,
      text=True,
      timeout=4,
    )
    if gpu.returncode == 0:
      info["gpu"] = [dict(zip(("temp_c", "util_pct", "watts"), line.split(", "))) for line in gpu.stdout.splitlines()]
  with suppress(OSError, subprocess.TimeoutExpired):
    apps = subprocess.run(
      ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True, text=True, timeout=4
    )
    if apps.returncode == 0:
      info["compute"] = [line.split(", ", 1)[-1].split("/")[-1] for line in apps.stdout.splitlines()]
  with suppress(OSError, StopIteration):
    info["available_gib"] = round(
      next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")) / 2**20, 1
    )
  with suppress(OSError):
    info["uptime_s"] = int(float(Path("/proc/uptime").read_text().split()[0]))
  if not name or state == "unknown":
    return info
  boot = text(Path("/proc/sys/kernel/random/boot_id"))
  meta = json.loads(text(q / "progress" / f"{name}.start") or "{}")
  info["rebooted"] = bool(boot and meta.get("boot") and boot != meta["boot"])
  record = json.loads(text(q / "progress" / f"{name}.json") or "{}")
  if record:
    info.update({k: record[k] for k in ("step", "total", "run_url", "checkpoint") if k in record})
    info["age_s"] = max(0, int(time.time() - record["updated"]))
    rate = record["step"] - record["first"]
    if rate > 0 and state == "running" and not info["rebooted"]:
      info["eta_s"] = max(0, round((record["total"] - record["step"]) * (record["updated"] - record["start"]) / rate))
  return info


def recover(q: Path, info: dict[str, Any], apply: bool) -> None:
  name = info["job"]

  def check(ok: bool, reason: str) -> None:
    if not ok:
      raise ValueError(reason)

  check(bool(name) and info["state"] == "failed", "expected a failed job after runner reconciliation")
  check(info["rebooted"], "no host reboot recorded since launch")
  check(not info["running"] and (not info["next"] or name < info["next"]), "another job is running or earlier in the queue")
  halt = text(q / "HALTED")
  check(halt.startswith(f"HALT after {name} rc=") and halt == info["halt"], "halt belongs to another job or has cleared")
  job = q / "failed" / f"{name}.json"
  meta = json.loads((q / "progress" / f"{name}.start").read_text())
  check(meta.get("interrupted") is True, "the runner did not find an interrupted job")
  check(hashlib.sha256(job.read_bytes()).hexdigest() == meta["digest"], "job definition changed")
  cp = info.get("checkpoint")
  if not isinstance(cp, dict):
    raise ValueError("no resumable checkpoint recorded")
  check(0 < cp["step"] <= info["step"] < info["total"], "no resumable checkpoint recorded")
  root = q.parent.resolve()
  file = (root / cp["path"]).resolve(strict=True)
  check(file.is_relative_to(root / "runs") and file.is_file(), "checkpoint outside runs/")
  h = hashlib.sha256()
  with file.open("rb") as stream:
    for block in iter(lambda: stream.read(2**20), b""):
      h.update(block)
  check(h.hexdigest() == cp["sha256"], "checkpoint changed")
  info["recoverable"] = True
  if apply:
    check(info["runner"], "start the runner first")
    check(text(q / "HALTED") == halt and job.exists(), "queue changed")
    check(not any((q / "running").glob("*.json")) and not any(p.stem <= name for p in (q / "pending").glob("*.json")), "queue changed")
    check(hashlib.sha256(job.read_bytes()).hexdigest() == meta["digest"], "job definition changed")
    target = q / "pending" / job.name
    check(not target.exists(), "name already pending")
    job.rename(target)
    with (q / "queue.log").open("a") as log:
      log.write(f"{datetime.now().astimezone().isoformat(timespec='seconds')} RECOVER {name} step={cp['step']}\n")
    (q / "HALTED").unlink()
    info.update(state="pending", halt=None, pending=info["pending"] + 1, next=name)


if __name__ == "__main__":
  try:
    action, job = sys.argv[1:]
    queue = Path.cwd()
    result = snapshot(queue, job)
    if action != "watch":
      recover(queue, result, action == "apply")
    print(json.dumps(result))
  except (OSError, ValueError, TypeError, KeyError) as error:
    raise SystemExit(f"gpuq: {error}") from None
