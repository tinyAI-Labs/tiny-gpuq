"""A gpuq job as a contract: the path spec, host paths and the Job that is pending/NAME.json. Stdlib only: the host's runner imports it."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
ENV = re.compile(r"[A-Z_][A-Z0-9_]*")  # an environment variable's name
COMMIT = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


def path_problem(rel: str) -> str | None:
  """Why `rel` breaks the path spec (POSIX, relative, no `~`, `..`, `.` or empty part, no trailing `/`), or None."""
  if not rel:
    return "a path is empty"
  if rel.startswith(("/", "~")):
    return f"{rel}: paths are relative to the host root (no leading / or ~)"
  if any(part in ("", ".", "..") for part in rel.split("/")):
    return f"{rel}: a relative path has no empty, '.' or '..' part, and no trailing /"
  return None


def is_host(rel: str, areas: Sequence[str]) -> bool:
  """Whether `rel` names a path under the host root: it has a `/` and its first part is one of the host's areas."""
  return "/" in rel and rel.split("/", 1)[0] in areas


@dataclass(frozen=True)
class HostPath:
  rel: str
  role: Literal["input", "output"]

  def __post_init__(self) -> None:
    if problem := path_problem(self.rel):
      raise ValueError(problem)


@dataclass(frozen=True)
class Job:
  """pending/NAME.json, and nothing else: `run` as `python -u ARGV` at `commit` in ROOT/code/COMMIT, with `env` set."""

  name: str
  recipe: str
  commit: str
  python: str
  argv: tuple[str, ...]
  inputs: tuple[HostPath, ...]
  outputs: tuple[HostPath, ...]
  env: Mapping[str, str]
  mem_gib: float
  timeout_s: int
  delete: Mapping[str, Any] | None = field(default=None)  # a queued delete's spec, read by delete.py at its turn

  after: str | None = None
  gate: str | None = None

  def problems(self, cap_gib: float, recipes: Collection[str]) -> list[str]:
    """Every way this job is not runnable as written, all at once."""
    return [
      text
      for bad, text in (
        (not NAME.fullmatch(self.name), f"job names are letters, digits, '.', '_' and '-': {self.name!r}"),
        (self.recipe not in recipes, f"no recipe {self.recipe!r}; there are {', '.join(sorted(recipes))}"),
        (not COMMIT.fullmatch(self.commit), f"commit is a full Git object ID: {self.commit!r}"),
        (any(not ENV.fullmatch(k) for k in self.env), f"env names are A-Z, 0-9 and _: {sorted(k for k in self.env if not ENV.fullmatch(k))}"),
        (not 0 <= self.mem_gib <= cap_gib, f"memory {self.mem_gib:g} GiB is outside 0..{cap_gib:g} (the host's cap)"),
        (self.timeout_s < 0, f"timeout {self.timeout_s} s is negative (0 is no limit)"),
      )
      if bad
    ]

  def to_json(self) -> str:
    return json.dumps({k: v for k, v in asdict(self).items() if v is not None or k not in ("after", "gate")}, indent=1)

  @classmethod
  def from_json(cls, text: str) -> Job:
    data = json.loads(text)
    names = {f.name for f in fields(cls)}
    if missing := names - {"delete", "after", "gate"} - data.keys():
      raise ValueError(f"job is missing {sorted(missing)}: written by an older gpuq, or by hand")
    if unknown := data.keys() - names:
      raise ValueError(f"job has unknown keys {sorted(unknown)}")
    if (after := data.get("after")) is not None and (not NAME.fullmatch(after) or after >= data["name"]):
      raise ValueError("expected an earlier job")
    if (gate := data.get("gate")) is not None and (not after or not gate.startswith("runs/") or path_problem(gate)):
      raise ValueError("invalid batch gate")
    paths = {k: tuple(HostPath(**p) for p in data[k]) for k in ("inputs", "outputs")}
    return cls(**data | paths | {"argv": tuple(data["argv"])})
