"""What a gpuq job can be: one recipe per kind of job, and the resolver that turns its arguments into host paths."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from tiny_gpuq.contract import HostPath, is_host

HOSTLIKE = ("/home/", "/root/", "~/")  # an absolute host path someone copied: refused, the spec is relative


@dataclass(frozen=True)
class Recipe:
  module: tuple[str, ...]  # what comes before the caller's arguments: ("-m", "pytest"); () for `run`
  mem_gib: float | None  # GiB beyond the host floor; None: the host's cap
  timeout_s: int  # 0: no limit
  outputs: tuple[str, ...]  # flags whose values the job writes (under runs/); every other host path is read
  resumes: bool  # an output that exists is allowed: the job picks up where it stopped
  online: bool  # may reach the Hugging Face Hub (HF_HUB_OFFLINE=0)
  fixed: tuple[str, ...] = ()  # the arguments when the caller gives none
  writes: str = "runs"  # the area its outputs lie in


OUT = ("--out", "--output", "--output-dir")
FETCH_MODEL = "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))"  # stable across hub CLIs
RECIPES = {
  "run": Recipe((), 4, 0, OUT, False, False),
  "test": Recipe(("-m", "pytest"), 2, 3600, (), False, False, ("-m", "not slow", "-q")),
  "pip": Recipe(("-m", "pip"), 0, 1800, (), False, True),
  "fetch-model": Recipe(("-c", FETCH_MODEL), 0, 3600, (), False, True),
  "delete": Recipe((), 0, 0, (), False, False),  # queued by `gpuq delete --queue`, never typed
}


def resolve(
  args: Sequence[str], recipe: Recipe, areas: Sequence[str], root: str
) -> tuple[tuple[str, ...], tuple[HostPath, ...], tuple[HostPath, ...]]:
  """Rewrite every host path among `args` (`runs/x`, `--flag=runs/x`) to ROOT/path; return argv, inputs and outputs.

  A host path is one whose first part is an area. It is an output when its flag is one of the recipe's outputs, and an
  output lies under runs/. Everything else is passed as given."""
  argv: list[str] = []
  paths: dict[str, list[HostPath]] = {"input": [], "output": []}
  flag = ""
  for arg in args:
    head, eq, value = arg.partition("=") if arg.startswith("--") else ("", "", arg)
    if value.startswith(HOSTLIKE) or (value.startswith("/") and is_host(value.lstrip("/"), areas)):
      raise ValueError(f"{value}: host paths are relative to the host root, like runs/x")
    if (head and not eq) or not is_host(value, areas):
      argv.append(arg)
      flag = head if head and not eq else ""
      continue
    path = HostPath(value, "output" if (head or flag) in recipe.outputs else "input")
    if path.role == "output" and not value.startswith(f"{recipe.writes}/"):
      raise ValueError(f"{value}: this job writes under {recipe.writes}/ only")
    paths[path.role].append(path)
    argv.append(f"{head}={root}/{value}" if eq else f"{root}/{value}")
    flag = ""
  return tuple(argv), tuple(paths["input"]), tuple(paths["output"])
