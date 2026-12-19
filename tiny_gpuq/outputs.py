"""Small, fixed reads on the host. Sent over stdin like snapshot.py."""

import json
import re
import sys
from pathlib import Path

LIMIT = 8192


def read(q: Path, action: str, job: str, count: int) -> dict:
  if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", job):
    raise ValueError("invalid job")
  if action == "logs" and 1 <= count <= 100:
    path = q / "logs" / f"{job}.log"
    if path.resolve(strict=True) != path or not path.is_file():
      raise ValueError("invalid log")
    with path.open("rb") as stream:
      offset = max(0, stream.seek(0, 2) - LIMIT)
      stream.seek(offset)
      lines = stream.read(LIMIT).splitlines(keepends=True)
    return {"text": b"".join(lines[-count:]).decode(errors="replace"), "truncated": bool(offset or len(lines) > count)}
  if action != "results" or count < 0:
    raise ValueError("invalid request")
  record = json.loads((q / "done" / f"{job}.json").read_bytes())
  if (q / "done" / f"{job}.skipped").exists():
    raise ValueError("job skipped")
  path = q.parent / record["outputs"][count]["rel"]
  if path.is_dir():
    path /= "metrics.json"
  if path.suffix != ".json" or not path.is_relative_to(q.parent / "runs") or path.resolve(strict=True) != path or not path.is_file():
    raise ValueError("invalid result")
  with path.open("rb") as stream:
    data = stream.read(LIMIT + 1)
  if len(data) > LIMIT:
    raise ValueError("result too large")
  return {"result": json.loads(data)}


if __name__ == "__main__":
  try:
    print(json.dumps(read(Path.cwd(), sys.argv[1], sys.argv[2], int(sys.argv[3])), allow_nan=False))
  except (OSError, ValueError, TypeError, IndexError, KeyError, RecursionError):
    raise SystemExit("gpuq: log or JSON result unavailable") from None
