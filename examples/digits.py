"""Learn noisy seven-segment digits with a small 64 → 32 → 10 neural network."""

import argparse
import json
import math
import random
from pathlib import Path

from tiny_gpuq.progress import report

# Each 5x7 display can move inside the 8x8 image. No image library or data files.
SEGMENTS = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg")
DISPLAY = ("aaaaa", "f...b", "f...b", "ggggg", "e...c", "e...c", "ddddd")


def images(seed, count):
  rng = random.Random(seed)
  for n in range(count):
    label = n % 10
    x, y = rng.randrange(4), rng.randrange(2)
    lit = {(y + i) * 8 + x + j for i, row in enumerate(DISPLAY) for j, part in enumerate(row) if part in SEGMENTS[label]}
    pixels = [int((i in lit) != (rng.random() < 0.06)) for i in range(64)]
    yield pixels, label


def layer(rng, inputs, outputs):
  # Each row ends with a bias. Its input is always 1.
  return [[rng.gauss(0, math.sqrt(2 / inputs)) for _ in range(inputs)] + [0.0] for _ in range(outputs)]


def forward(model, pixels):
  hidden, output = model
  activations = [max(0.0, math.sumprod(row, pixels + [1])) for row in hidden]
  logits = [math.sumprod(row, activations + [1]) for row in output]
  peak = max(logits)
  weights = [math.exp(score - peak) for score in logits]
  total = sum(weights)
  return activations, [w / total for w in weights]


def train_one(model, pixels, label, rate):
  hidden, output = model
  activations, errors = forward(model, pixels)
  errors[label] -= 1  # softmax cross-entropy gradient
  active_pixels = [i for i, x in enumerate(pixels) if x] + [64]
  for j, value in enumerate(activations):
    if value > 0:  # derivative of ReLU
      delta = rate * sum(row[j] * e for row, e in zip(output, errors))
      for i in active_pixels:
        hidden[j][i] -= delta
  for row, error in zip(output, errors):
    for j, value in enumerate(activations + [1]):
      row[j] -= rate * error * value


def evaluate(model, validation):
  correct, loss = 0, 0.0
  for pixels, label in validation:
    _, probs = forward(model, pixels)
    correct += probs.index(max(probs)) == label
    loss -= math.log(max(probs[label], 1e-300))
  return correct / len(validation), loss / len(validation)


def train(out, epochs, rate):
  # The same training set, validation set and starting weights for every rate.
  samples = list(images(1, 1200))
  validation = list(images(2, 300))
  rng = random.Random(3)
  state = {"epoch": 0, "rate": rate, "model": [layer(rng, 64, 32), layer(rng, 32, 10)], "history": []}
  if out.exists():
    state = json.loads(out.read_text())
    if state["rate"] != rate or state["epoch"] > epochs:
      raise ValueError("use a fresh output for different settings")
    print(f"Resuming after epoch {state['epoch']}")
  out.parent.mkdir(parents=True, exist_ok=True)
  for epoch in range(state["epoch"] + 1, epochs + 1):
    order = samples.copy()
    random.Random(epoch).shuffle(order)  # reproducible even after a restart
    for pixels, label in order:
      train_one(state["model"], pixels, label, rate)
    accuracy, loss = evaluate(state["model"], validation)
    print(f"Epoch {epoch:2}/{epochs}   validation loss {loss:.3f}   accuracy {accuracy:.1%}")
    state["history"].append({"accuracy": accuracy, "loss": loss})
    state.update(epoch=epoch, passed=accuracy >= 0.75)
    temporary = out.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, allow_nan=False))
    temporary.replace(out)
    report(epoch, epochs, checkpoint=out)

  pixels, label = validation[42]
  _, probs = forward(state["model"], pixels)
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
