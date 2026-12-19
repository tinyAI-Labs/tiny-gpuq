"""Small deterministic checks for the zero-dependency digits example."""

import json
import random

import pytest

from examples import digits


def test_one_gradient_step_reduces_the_loss_of_one_digit():
  rng = random.Random(3)
  model = [digits.layer(rng, 64, 32), digits.layer(rng, 32, 10)]
  example = next(digits.images(1, 1))
  _, before = digits.evaluate(model, [example])
  digits.train_one(model, *example, rate=0.01)
  assert digits.evaluate(model, [example])[1] < before


def test_resume_preserves_training_order_and_weights(tmp_path, monkeypatch):
  monkeypatch.delenv("GPUQ_PROGRESS", raising=False)
  generate = digits.images
  monkeypatch.setattr(digits, "images", lambda seed, count: generate(seed, 50))
  straight, resumed = tmp_path / "full.json", tmp_path / "resume.json"
  digits.train(straight, 2, 0.03)
  digits.train(resumed, 1, 0.03)
  digits.train(resumed, 2, 0.03)
  assert straight.read_bytes() == resumed.read_bytes()
  assert json.loads(straight.read_text())["epoch"] == 2
  with pytest.raises(ValueError, match="fresh output"):
    digits.train(resumed, 3, 0.1)
