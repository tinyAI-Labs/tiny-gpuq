"""Rank the final validation results from a digits sweep."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("models", nargs="+", type=Path)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

results = []
for path in args.models:
  state = json.loads(path.read_text())
  results.append({"model": path.name, "rate": state["rate"], **state["history"][-1]})
results.sort(key=lambda result: (-result["accuracy"], result["loss"]))

print("Learning rate   Accuracy    Loss")
for row in results:
  print(f"{row['rate']:13g}   {row['accuracy']:8.1%}   {row['loss']:.3f}")
print("Best validation result", results[0]["model"])
args.out.write_text(json.dumps(results, indent=2) + "\n")
