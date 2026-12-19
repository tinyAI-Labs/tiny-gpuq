"""Small deterministic checks for the zero-dependency digits example."""

import hashlib
import json

import pytest

from examples import digits


def test_original_validation_images_and_labels_are_unchanged():
  data = bytes(b for pixels, label in digits.images(2, 300) for b in pixels + [label])
  assert hashlib.sha256(data).hexdigest() == "d86365e7b47c25d13b962382ce45d683f09340c173a75f121421f7b14fc67411"


def test_update_and_prediction_use_all_positions_of_the_digit():
  model = [[0.0] * 64 for _ in range(80)]
  pixels = [1] * 64
  digits.train_one(model, pixels, 7 * 8 + 5, 0.75)
  assert model[61] == [0.75] * 64
  assert sum(any(row) for row in model) == 1
  scores = digits.predict([digits.bitmap(row) for row in model], pixels)
  assert len(scores) == 10 and sum(scores) == pytest.approx(1)
  assert scores.index(max(scores)) == 7


def test_resume_preserves_training_order_and_weights(tmp_path, monkeypatch):
  monkeypatch.delenv("GPUQ_PROGRESS", raising=False)
  straight, resumed = tmp_path / "full.json", tmp_path / "resume.json"
  digits.train(straight, 4, 0.03)
  digits.train(resumed, 2, 0.03)
  digits.train(resumed, 4, 0.03)
  assert straight.read_bytes() == resumed.read_bytes()
  state = json.loads(straight.read_text())
  assert state["epoch"] == 4 and state["passed"]
  assert state["history"][-1]["accuracy"] >= 0.93
  with pytest.raises(ValueError, match="fresh output"):
    digits.train(resumed, 4, 0.1)
  resumed.write_text('{"epoch": 1, "rate": 0.03, "model": []}')
  with pytest.raises(ValueError, match="fresh output"):
    digits.train(resumed, 4, 0.03)
