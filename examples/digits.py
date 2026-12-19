"""Learn noisy seven-segment digits with a tiny radial basis function network."""

import argparse
import json
import math
import random
from pathlib import Path
from time import perf_counter

from tiny_gpuq.progress import report

# Each 5x7 display can move inside the 8x8 image. No image library or data files.
SEGMENTS = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg")
DISPLAY = ("aaaaa", "f...b", "f...b", "ggggg", "e...c", "e...c", "ddddd")
NOISE = 0.06
POSITIONS = 8  # four horizontal shifts times two vertical shifts


def images(seed, count, *, training=False):
  rng = random.Random(seed)
  for n in range(count):
    label = n % 10
    x, y = rng.randrange(4), rng.randrange(2)
    lit = {(y + i) * 8 + x + j for i, row in enumerate(DISPLAY) for j, part in enumerate(row) if part in SEGMENTS[label]}
    pixels = [int((i in lit) != (rng.random() < NOISE)) for i in range(64)]
    # The generator gives us the position during training only.
    yield pixels, (POSITIONS * label + 4 * y + x if training else label)


def train_one(model, pixels, unit, rate):
  # Each hidden unit learns a prototype from noisy observations of one digit at one position.
  center = model[unit]
  for i, pixel in enumerate(pixels):
    center[i] += rate * (pixel - center[i])


def bitmap(pixels):
  # Threshold the learned pixels and pack them so XOR counts differences quickly.
  return sum(1 << i for i, value in enumerate(pixels) if value >= 0.5)


def predict(centers, pixels):
  # A pixel mismatch is less likely than a match. Combine all possible positions for each digit.
  image = bitmap(pixels)
  responses = [(NOISE / (1 - NOISE)) ** (image ^ center).bit_count() for center in centers]
  scores = [sum(responses[i : i + POSITIONS]) for i in range(0, len(responses), POSITIONS)]
  total = sum(scores)
  return [s / total for s in scores]


def evaluate(model, validation):
  centers = [bitmap(row) for row in model]
  correct, loss = 0, 0.0
  for pixels, label in validation:
    probs = predict(centers, pixels)
    correct += probs.index(max(probs)) == label
    loss -= math.log(probs[label])
  return correct / len(validation), loss / len(validation)


def train(out, epochs, rate):
  start = perf_counter()
  validation = list(images(2, 300))
  model = [[0.0] * 64 for _ in range(10 * POSITIONS)]
  state = {"format": "rbf-v1", "epoch": 0, "rate": rate, "model": model, "history": []}
  if out.exists():
    state = json.loads(out.read_text())
    if state.get("format") != "rbf-v1" or state["rate"] != rate or state["epoch"] > epochs:
      raise ValueError("use a fresh output for different settings")
    print(f"Resuming after epoch {state['epoch']}")
  out.parent.mkdir(parents=True, exist_ok=True)
  for epoch in range(state["epoch"] + 1, epochs + 1):
    # Seed by epoch so every rate and resumed run sees the same sequence of new images.
    for pixels, unit in images(100 + epoch, 1200, training=True):
      train_one(state["model"], pixels, unit, rate)
    accuracy, loss = evaluate(state["model"], validation)
    print(f"Epoch {epoch:2}/{epochs}   validation loss {loss:.3f}   accuracy {accuracy:.1%}")
    state["history"].append({"accuracy": accuracy, "loss": loss})
    state.update(epoch=epoch, passed=accuracy >= 0.75)
    temporary = out.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, allow_nan=False))
    temporary.replace(out)
    report(epoch, epochs, checkpoint=out)

  print(f"Training, validation and checkpoints took {perf_counter() - start:.2f}s")
  pixels, label = validation[42]
  probs = predict([bitmap(row) for row in state["model"]], pixels)
  for i in range(0, 64, 8):
    print("".join("##" if p else "  " for p in pixels[i : i + 8]))
  print(f"Prediction {probs.index(max(probs))}   actual {label}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--epochs", type=int, default=10)
  parser.add_argument("--rate", type=float, default=0.03)
  args = parser.parse_args()
  if args.epochs < 1 or not 0 < args.rate <= 1:
    parser.error("use positive epochs and a learning rate in (0, 1]")
  train(args.out, args.epochs, args.rate)
