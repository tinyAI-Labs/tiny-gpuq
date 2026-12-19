"""Sent to the host on stdin. The client holds both job names throughout."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def rename(q: Path, name: str, new: str) -> None:
  source = next((p for folder in ("pending", "hold") if (p := q / folder / f"{name}.json").exists()), None)
  if source is None:
    raise SystemExit(f"gpuq: no pending or held job {name}")
  job = json.loads(source.read_text())
  if job.get("delete") is not None:
    raise SystemExit(f"gpuq: cannot rename {name}: queued deletion is tied to its queue position")
  if parent := job.get("after"):
    raise SystemExit(f"gpuq: cannot rename {name}: depends on {parent}")
  # A batch's first job has no 'after' of its own. Also check held and
  # failed successors, since release can return either to the pending queue.
  for folder in ("pending", "hold", "running", "failed"):
    for path in (q / folder).glob("*.json"):
      if json.loads(path.read_text()).get("after") == name:
        raise SystemExit(f"gpuq: cannot rename {name}: {path.stem} depends on it")

  # Race the runner for the source before publishing the replacement.
  # If we lose, never put a second runnable copy into the queue.
  stage = q / "locks" / new
  updated = stage / "new"
  original = stage / "original"
  try:
    updated.write_text(json.dumps(dict(job, name=new), indent=1))
    source.rename(original)
    try:
      updated.rename(source.with_name(new + ".json"))
    except OSError:
      original.rename(source)
      raise
    original.unlink()
  finally:
    updated.unlink(missing_ok=True)


if __name__ == "__main__":
  try:
    rename(Path.cwd(), sys.argv[1], sys.argv[2])
  except (OSError, ValueError) as error:
    raise SystemExit(f"gpuq: rename refused: {error}") from error
