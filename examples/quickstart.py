"""Start a dedicated queue, train a digit classifier and fetch the results."""

import argparse
import json
import os
import secrets
import shlex
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
target = parser.add_mutually_exclusive_group(required=True)
target.add_argument("--host", help="SSH alias or user@hostname")
target.add_argument("--local", action="store_true", help="run on this machine")
parser.add_argument("--sweep", action="store_true", help="compare three learning rates")
args = parser.parse_args()

os.chdir(Path(__file__).resolve().parents[1])
if subprocess.run(["git", "diff", "--quiet", "HEAD"]).returncode:
  sys.exit("Start from a clean Git checkout. Jobs run the committed version.")
# Use a fresh queue even if the user already has a runner on this machine.
demo = Path("back") / f"digits-{secrets.token_hex(4)}"
demo.mkdir(parents=True)
root = f"~/.local/share/tiny-gpuq-examples/{demo.name}" if args.host else str(demo.resolve() / "host")
config = demo / "host.json"
config.write_text(json.dumps({"ssh": args.host, "root": root, "floor_gib": 0, "poll_s": 1}))
os.environ["GPUQ_HOST"] = str(config.resolve())
os.environ["GPUQ_POLL"] = "1"  # client waits on a local queue
print(f"Target {args.host or 'local'}   Queue {root}\nexport GPUQ_HOST={config}", flush=True)


def gpuq(*command):
  print("$ python3 -m tiny_gpuq", shlex.join(command), flush=True)
  subprocess.run([sys.executable, "-m", "tiny_gpuq", *command], check=True)


try:
  gpuq("setup")
  if args.sweep:
    gpuq("batch", "--mem", "0", "examples/sweep.json")
    gpuq("watch", "04_compare", "--follow", "--interval", "5", "--timeout", "300")
    gpuq("logs", "01_baseline")
  else:
    gpuq("run", "--mem", "0", "--name", "digits", "examples/digits.py", "--out", "runs/digits.json")
    gpuq("wait", "digits", "--timeout", "180")
    gpuq("logs", "digits")
  gpuq("fetch", "runs", str(demo))
  gpuq("runner", "stop")
  if args.sweep:
    if not (demo / "runs/ranking.json").exists():
      sys.exit("Baseline missed the 75% gate. Remaining jobs were skipped.")
    gpuq("logs", "04_compare")
  print(f"Results saved in {demo}/runs")
except (KeyboardInterrupt, subprocess.CalledProcessError):
  sys.exit(f"Check the connection and queue with python3 -m tiny_gpuq status --host {config}")
