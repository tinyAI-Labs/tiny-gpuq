from __future__ import annotations

import hashlib
import json
import time

import pytest

from tiny_gpuq.__main__ import Host, TransportError, main
from tiny_gpuq.progress import report
from tiny_gpuq.snapshot import recover, snapshot


@pytest.fixture
def interrupted(tmp_path, monkeypatch):
  q = tmp_path / "gpuq"
  for d in ("failed", "progress", "pending", "running"):
    (q / d).mkdir(parents=True)
  f = tmp_path / "runs/ckpt"
  f.parent.mkdir()
  f.write_bytes(b"weights")
  job = q / "failed/01.json"
  job.write_text('{"name":"01"}')
  (q / "HALTED").write_text("HALT after 01 rc=143; stopped")
  (q / "progress/01.start").write_text(json.dumps(dict(digest=hashlib.sha256(job.read_bytes()).hexdigest(), boot="old", interrupted=True)))
  monkeypatch.setenv("GPUQ_PROGRESS", str(q / "progress/01.json"))
  report(2, 9, checkpoint=f, run_url="https://wandb.ai/run")
  report(3, 9)
  info = snapshot(q, "01")
  info.update(runner=True, rebooted=True)
  return q, info


def test_recover_checks_then_retries_once(interrupted):
  q, info = interrupted
  assert info["step"] == 3 and info["checkpoint"]["step"] == 2
  recover(q, info, False)
  assert (q / "failed/01.json").is_file() and (q / "HALTED").exists()
  recover(q, info, True)
  assert not (q / "HALTED").exists() and (q / "pending/01.json").is_file()
  assert "RECOVER 01 step=2" in (q / "queue.log").read_text()
  with pytest.raises(ValueError):
    recover(q, info, True)


@pytest.mark.parametrize(
  "reason", ["unrelated", "same_boot", "ordinary", "corrupt", "spec", "runner", "earlier", "active", "missing", "outside"]
)
def test_failed_recovery_is_read_only(interrupted, reason):
  q, info = interrupted
  if reason == "unrelated":
    (q / "HALTED").write_text("HALT after 02 rc=143; stopped")
  elif reason == "same_boot":
    info["rebooted"] = False
  elif reason == "ordinary":
    (q / "progress/01.start").write_text("{}")
  elif reason == "corrupt":
    (q.parent / "runs/ckpt").write_bytes(b"changed")
  elif reason == "spec":
    (q / "failed/01.json").write_text("{}")
  elif reason == "runner":
    info["runner"] = False
  elif reason == "earlier":
    info["next"] = "00"
  elif reason == "active":
    info["running"] = ["other"]
  elif reason == "missing":
    del info["checkpoint"]
  else:
    info["checkpoint"]["path"] = "gpuq/HALTED"
  with pytest.raises(ValueError):
    recover(q, info, True)
  assert (q / "failed/01.json").exists() and (q / "HALTED").exists() and not list((q / "pending").iterdir())


def test_progress_rejects_external_and_empty_files(interrupted):
  q, info = interrupted
  with pytest.raises(ValueError):
    report(4, 9, checkpoint=q / "HALTED")
  with pytest.raises(ValueError):
    report(11, 9)
  file = q.parent / "runs/ckpt"
  file.write_bytes(b"")
  with pytest.raises(ValueError):
    report(5, 9, checkpoint=file)
  assert snapshot(q, "01")["step"] == 3


def test_reconnect_reads_only(monkeypatch, capfd):
  def attempt(*args, **kwargs):
    item = next(responses)
    if isinstance(item, BaseException):
      raise item
    return json.dumps(item)

  monkeypatch.setenv("GPUQ_HOST", "testbox")
  responses = iter([TransportError("lost"), dict(job="a", state="done"), TransportError("lost")])
  monkeypatch.setattr(Host, "run", attempt)
  monkeypatch.setattr(time, "sleep", lambda s: None)
  main(["watch", "--json", "--follow", "a"])
  assert json.loads(capfd.readouterr().out)["state"] == "done"
  with pytest.raises(TransportError):
    main(["recover", "a"])


def test_cli_watch_no_queue_secrets(tmp_path, capfd):
  q = tmp_path / "gpuq"
  (q / "running").mkdir(parents=True)
  (q / "running/job.json").write_text('{"env":{"PASSWORD":"never-print"}}')
  config = tmp_path / "host.json"
  config.write_text(json.dumps({"ssh": None, "root": str(tmp_path)}))
  main(["watch", "--host", str(config), "--json"])
  out = capfd.readouterr().out
  assert json.loads(out)["job"] == "job" and "never-print" not in out
