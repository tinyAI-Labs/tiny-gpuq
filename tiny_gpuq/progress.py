"""Optional stdlib progress reports for a training loop. Safe to call outside gpuq."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any


def report(step: int, total: int, *, run_url: str | None = None, checkpoint: Path | None = None) -> None:
  """Publish a completed step. Passing a checkpoint opts into explicit recovery of this exact job."""
  if not (dest := os.environ.get("GPUQ_PROGRESS")):
    return
  if not 0 <= step <= total or total <= 0:
    raise ValueError("invalid training progress")
  path = Path(dest)
  previous: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
  now = time.time()
  if not previous or previous["step"] > step:
    previous = {"start": now, "first": step}
  if run_url:
    previous["run_url"] = run_url
  if checkpoint is not None:
    file = checkpoint.resolve(strict=True)
    root = path.parents[2].resolve()
    rel = file.relative_to(root)
    if rel.parts[0] != "runs" or not file.is_file() or file.stat().st_size == 0:
      raise ValueError("checkpoint must be a nonempty file under runs/")
    with file.open("rb") as stream:
      digest = hashlib.file_digest(stream, "sha256").hexdigest()
    previous["checkpoint"] = {"path": str(rel), "sha256": digest, "step": step}
  tmp = path.with_suffix(".tmp")
  tmp.write_text(json.dumps(dict(previous, step=step, total=total, updated=now)))
  tmp.replace(path)
