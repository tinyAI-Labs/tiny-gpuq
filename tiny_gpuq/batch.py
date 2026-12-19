"""Small ordered groups of ordinary gpuq run jobs. No templating or client-side approval loops."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from tiny_gpuq.contract import NAME, Job, path_problem


def parse(plan: Any, make: Callable[[argparse.Namespace], Job], flags: argparse.Namespace) -> list[Job]:
  if not isinstance(plan, list) or not plan:
    raise ValueError("the plan must be a nonempty JSON list")
  jobs: list[Job] = []
  produced: set[str] = set()
  for row in plan:
    if not isinstance(row, dict) or set(row) - {"name", "argv", "mem", "timeout", "when"}:
      raise ValueError("unknown batch fields")
    name = row.get("name")
    if not isinstance(name, str) or not NAME.fullmatch(name) or (jobs and name <= jobs[-1].name):
      raise ValueError("use unique job names in strictly increasing order")
    argv = row.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
      raise ValueError(f"{name} needs a nonempty argv array of strings")
    gate = row.get("when")
    if gate is not None and (not isinstance(gate, str) or path_problem(gate) or gate not in produced):
      raise ValueError(f"{name} needs an earlier declared output for its gate")
    if any(type(row[k]) is not int or row[k] < 0 for k in ("mem", "timeout") if k in row):
      raise ValueError("mem and timeout must be nonnegative integers")
    args = argparse.Namespace(**(vars(flags) | row))
    job = make(args)
    for p in job.outputs:
      if p.rel in produced:
        raise ValueError(f"duplicate output {p.rel}")
      produced.add(p.rel)
    jobs.append(replace(job, after=jobs[-1].name if jobs else None, gate=gate))
  return jobs


def submit(host: Any, flags: argparse.Namespace) -> None:
  if flags.upload or flags.follow or flags.name:
    raise SystemExit("gpuq: batch uses names in the plan and watch for monitoring, without uploads")
  try:
    plan = json.loads(sys.stdin.read() if str(flags.plan) == "-" else flags.plan.read_text())
  except (OSError, ValueError) as error:
    raise SystemExit(f"gpuq: {error}") from None
  publish(host, prepare(host, flags, plan), dry_run=flags.dry_run)


def prepare(host: Any, flags: argparse.Namespace, plan: Any) -> list[Job]:
  from tiny_gpuq.__main__ import build_job, host_home

  try:
    home = host_home(host)
    return parse(plan, lambda a: build_job(host, "run", a, home=home), flags)
  except (OSError, ValueError) as error:
    raise SystemExit(f"gpuq: {error}") from None


def publish(host: Any, jobs: list[Job], *, dry_run: bool = False) -> None:
  from tiny_gpuq.__main__ import UP, code, host_problems, queue

  outputs: set[str] = set()
  for job in jobs:
    if job.commit != jobs[0].commit:
      raise SystemExit("gpuq: HEAD changed during batch preparation")
    known = replace(job, inputs=tuple(p for p in job.inputs if p.rel not in outputs))
    if issues := host_problems(host, known, False):
      raise SystemExit(f"gpuq: {job.name}: {', '.join(issues)}")
    outputs.update(p.rel for p in job.outputs)
  if dry_run:
    print(json.dumps([{"name": j.name, "commit": j.commit, "after": j.after, "when": j.gate} for j in jobs]))
    return
  # A pre-contract runner would ignore an unknown gate. Never publish to it.
  host.run(
    f'cd {host.q} && {UP} && cmp -s runner.batch runner.pid || {{ echo "gpuq: start a batch-capable runner first" >&2; exit 1; }}',
    what="runner version",
  )
  code(host, jobs[0].commit)
  for job in jobs:
    queue(host, job)
