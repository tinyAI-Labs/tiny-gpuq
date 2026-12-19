"""Delete paths under a host's ROOT: the host half of `gpuq delete` (stdlib only, python >= 3.12).

Run by path from the uploaded helper, `python3 -I ROOT/code/DIGEST/delete.py ROOT`, with the spec as JSON on stdin.
  {"paths": [...], "recursive": bool, "dry_run": bool, "venv": PATH}
or as a queued job with `--job NAME`, the spec under "delete" in running/NAME.json.
Every path is checked before any is deleted, and one refusal refuses them all. A path must lie below ROOT with no symlink on
the way, and must not overlap gpuq/ (the queue and its secrets), data/ (the dataset store's), the venv, the code of a queued
job, or a path that a pending, held or running job (other than this one) or its plan names. A folder needs "recursive". A
symlink is unlinked, never followed. Exit 0 done, 1 refused, 2 some paths could not be deleted.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import sys
from collections.abc import Iterator
from datetime import datetime
from typing import Any

CONTROL = re.compile(r"[\x00-\x1f\x7f]")
TOKEN = re.compile(r"(?<![\w.\-/])(?:~(?=/|$)|/).*")  # a path or --option=PATH in a decoded JSON string


class Refused(Exception):
  pass


def overlap(a: str, b: str) -> bool:
  return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def expand(path: str) -> str:
  return os.path.normpath(os.environ.get("HOME", "") + path[1:] if path == "~" or path.startswith("~/") else path)


def relative(root: str, arg: str) -> str:
  """ARG relative to ROOT; refused when it is the root, outside it, or has an empty, `.`, `..` or control-character component."""
  plain = "not a plain path below the root (empty, '.', '..', '//', a trailing '/' or a control character)"
  if any(c in ("", ".", "..") or CONTROL.search(c) for c in (arg.removeprefix("/")).split("/")):
    raise Refused(plain)
  path = expand(arg) if arg.startswith(("~", "/")) else arg
  if path.startswith("/"):
    if not path.startswith(root + "/"):
      raise Refused(f"outside {root}")
    path = path[len(root) + 1 :]
  if not path or any(c in ("", ".", "..") for c in path.split("/")):
    raise Refused(plain)
  return path


def queued(root: str, skip: str = "") -> str:
  """The text of every pending, held and running job but `skip`, and of each plan one names; an unreadable queue refuses."""
  q, texts = f"{root}/gpuq", []
  try:
    for folder in ("pending", "running", "hold"):
      texts += [open(f"{q}/{folder}/{n}").read() for n in sorted(os.listdir(f"{q}/{folder}")) if n.endswith(".json") and n != f"{skip}.json"]
    plans = sorted({p for t in texts for p in re.findall(r"plans/[0-9a-f]+[.]json", t)})
    return "".join(texts + [open(f"{q}/{p}").read() for p in plans])
  except OSError as error:
    raise Refused(f"the queue cannot be read: {error}") from error


def guarded(root: str, venv: str, busy: str) -> list[str]:
  """Absolute paths nothing may overlap: gpuq's folder, the store's, the venv, a queued job's code and every path its text names."""
  guard, decoder = [f"{root}/gpuq", f"{root}/data", expand(venv)], json.JSONDecoder()
  while busy.strip():  # `queued` concatenates JSON documents
    try:
      document, end = decoder.raw_decode(busy.lstrip())
    except ValueError as error:
      raise Refused(f"cannot parse queue JSON: {error}") from error
    busy, stack = busy.lstrip()[end:], [document]
    while stack:
      value = stack.pop()
      if isinstance(value, dict):
        if isinstance(commit := value.get("commit"), str) and re.fullmatch(r"[0-9a-f]+", commit):
          guard.append(f"{root}/code/{commit}")
        stack.extend(value.values())
      elif isinstance(value, list):
        stack.extend(value)
      elif isinstance(value, str):
        guard.extend(expand(t) for t in TOKEN.findall(value))
  return guard


def walk(path: str, st: os.stat_result) -> Iterator[os.stat_result]:
  """PATH and everything under it, never following a link."""
  yield st
  if stat.S_ISDIR(st.st_mode):
    with os.scandir(path) as entries:
      for entry in entries:
        yield from walk(entry.path, entry.stat(follow_symlinks=False))


def check(root: str, arg: str, recursive: bool, guard: list[str]) -> dict[str, Any]:
  """What deleting ARG means: {"path", "full", "parent", "id", "kind", "bytes"}; Refused, or FileNotFoundError when it is absent."""
  rel = relative(root, arg)
  full = f"{root}/{rel}"
  if why := next((g for g in guard if overlap(full, g)), None):
    raise Refused(f"overlaps {why} (gpuq's own files, the store, the venv, queued code, or a path a queued job names)")
  parent = os.lstat(root)
  for part in rel.split("/")[:-1]:
    root += "/" + part
    if stat.S_ISLNK((parent := os.lstat(root)).st_mode):
      raise Refused("a symlink on the way")
  leaf = os.lstat(full)
  kind = "link" if stat.S_ISLNK(leaf.st_mode) else "dir" if stat.S_ISDIR(leaf.st_mode) else "file"
  if kind == "dir" and not recursive:
    raise Refused("a folder: deleting it needs -r")
  size = sum(st.st_blocks * 512 for st in walk(full, leaf))
  return {"path": rel, "full": full, "parent": (parent.st_dev, parent.st_ino), "id": (leaf.st_dev, leaf.st_ino), "kind": kind, "bytes": size}


def delete(entry: dict[str, Any]) -> str | None:
  """Delete one checked entry through its parent's descriptor, if both are still what was checked; None when done, else why not."""
  folder, name = os.path.split(entry["full"])
  try:
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
  except OSError as error:
    return f"changed since it was checked: {error}"
  try:
    here, leaf = os.fstat(fd), os.lstat(name, dir_fd=fd)
    if (here.st_dev, here.st_ino) != entry["parent"] or (leaf.st_dev, leaf.st_ino) != entry["id"]:
      return "changed since it was checked"
    if stat.S_ISDIR(leaf.st_mode):
      errors: list[str] = []
      shutil.rmtree(name, dir_fd=fd, onexc=lambda f, p, x: errors.append(f"{p}: {x}"))
      return "; ".join(errors[:3]) or None
    os.unlink(name, dir_fd=fd)
  except FileNotFoundError:
    return None
  except OSError as error:
    return str(error)
  finally:
    os.close(fd)
  return None


def run(root: str, spec: dict[str, Any], busy: str) -> int:
  try:
    guard = guarded(root, spec.get("venv", "/nonexistent"), busy)
  except Refused as error:
    print(f"refused: {error}; nothing was deleted")
    return 1
  entries: dict[str, dict[str, Any]] = {}
  refusals = []
  for arg in spec["paths"]:
    try:
      entry = check(root, arg, bool(spec.get("recursive")), guard)
      entries.setdefault(entry["full"], entry)  # one entry per path, however it was spelled
    except FileNotFoundError:
      print(f"absent   {arg}")
    except Refused as error:
      refusals.append(f"{arg}: {error}")
  fulls = list(entries)
  entries = {f: e for f, e in entries.items() if not any(f.startswith(g + "/") for g in fulls)}  # inside another one named
  for e in entries.values():
    print(f"{'would' if spec.get('dry_run') else 'delete':8} {e['kind']:4} {e['bytes']:>16,} {e['path']}")
  for line in refusals:
    print("refused", line)
  if refusals or spec.get("dry_run"):
    print("refused: nothing was deleted" if refusals else "dry run: nothing was deleted")
    return 1 if refusals else 0
  failed = {e["path"]: why for e in entries.values() if (why := delete(e))}
  for path, why in failed.items():
    print("failed", path, why)
  done = [e for e in entries.values() if e["path"] not in failed]
  freed = sum(e["bytes"] for e in done)
  if done:
    with open(f"{root}/gpuq/queue.log", "a") as log:
      log.write(f"{datetime.now().astimezone().strftime('%FT%T%z')} DELETE n={len(done)} bytes={freed} {' '.join(e['path'] for e in done)}\n")
  print(f"deleted {len(done)} of {len(entries)} paths, {freed:,} bytes")
  return 2 if failed else 0


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("root")
  parser.add_argument("--job", default="", help="a queued delete: the spec is under 'delete' in running/JOB.json")
  args = parser.parse_args(argv)
  if sys.version_info < (3, 12):
    print("gpuq delete needs python >= 3.12 (shutil.rmtree through a directory descriptor)")
    return 1
  root = expand(args.root)
  if os.path.realpath(root) != root:  # the guards compare spellings, so a linked root would blind them
    print(f"refused: {root} is not its own real path ({os.path.realpath(root)})")
    return 1
  try:
    spec = json.load(open(f"{root}/gpuq/running/{args.job}.json"))["delete"] if args.job else json.load(sys.stdin)
    busy = queued(root, args.job)
  except (Refused, OSError, KeyError, ValueError) as error:
    print(f"refused: {error!r}; nothing was deleted")
    return 1
  return run(root, spec, busy)


if __name__ == "__main__":
  sys.exit(main())
