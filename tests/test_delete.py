"""`gpuq delete`: the host half (gpuq/delete.py) against a fake root, and one run through the client."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import pytest

from tiny_gpuq import delete
from tiny_gpuq.__main__ import main


@pytest.fixture
def root(tmp_path: Path) -> Path:
  (tmp_path / "root/gpuq").mkdir(parents=True)
  return tmp_path.resolve() / "root"


def put(path: Path, text: str = "x") -> Path:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(text)
  return path


def go(root: Path, *paths: str, busy: str = "", **spec: Any) -> int:
  return delete.run(str(root), {"paths": list(paths), "venv": str(root / "venv"), **spec}, busy)


def test_a_file_goes_a_folder_only_with_recursive(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
  f, keep = put(root / "runs/a/f.bin", "x" * 5000), put(root / "runs/keep")
  assert go(root, "runs/a/f.bin") == 0 and not f.exists() and keep.exists()
  put(root / "runs/a/g")
  assert go(root, "runs/a") == 1 and (root / "runs/a/g").exists()
  assert "needs -r" in capsys.readouterr().out
  assert go(root, "runs/a", recursive=True) == 0 and not (root / "runs/a").exists() and keep.exists()
  assert "DELETE n=1" in (root / "gpuq/queue.log").read_text()


def test_a_dry_run_lists_and_deletes_nothing(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
  put(root / "runs/a/f", "x" * 9000)
  assert go(root, "runs/a", recursive=True, dry_run=True) == 0
  assert "would    dir" in capsys.readouterr().out and (root / "runs/a/f").exists()


def test_one_refusal_refuses_the_whole_batch(root: Path) -> None:
  a, b = put(root / "runs/a"), put(root / "runs/b/f")
  assert go(root, "runs/a", "runs/b") == 1  # runs/b is a folder without -r
  assert a.exists() and b.exists()


def test_a_symlink_is_unlinked_and_never_followed(root: Path, tmp_path: Path) -> None:
  outside = put(tmp_path / "outside/f")
  (root / "runs").mkdir()
  (root / "runs/link").symlink_to(outside.parent)
  assert go(root, "runs/link", recursive=True) == 0
  assert not (root / "runs/link").is_symlink() and outside.exists()
  (root / "runs/via").symlink_to(outside.parent)
  assert go(root, "runs/via/f") == 1 and outside.exists()  # a symlink on the way


@pytest.mark.parametrize("arg", ["", ".", "..", "../x", "a/../../x", "/etc", "a//b", "runs/", "~/elsewhere", "runs/a\nb", "runs/./a"])
def test_a_path_not_plainly_below_the_root_is_refused(root: Path, arg: str) -> None:
  put(root / "runs/a/f")
  assert go(root, arg, recursive=True) == 1 and (root / "runs/a/f").exists()


def test_the_root_and_its_own_folders_are_refused(root: Path) -> None:
  put(root / "gpuq/secrets/KEY")
  put(root / "data/set/f")
  put(root / "venv/bin/python")
  for arg in (str(root), "gpuq", "gpuq/secrets/KEY", "data/set", "venv"):
    assert go(root, arg, recursive=True) == 1
  assert (root / "gpuq/secrets/KEY").exists() and (root / "data/set/f").exists() and (root / "venv/bin/python").exists()


@pytest.mark.parametrize("name", ["a b", "it's", 'a"b'])
def test_what_a_queued_job_names_or_runs_from_is_refused(root: Path, name: str) -> None:
  victim, code = put(root / "runs" / name), put(root / "code/abc12345/x.py")
  busy = json.dumps({"commit": "abc12345"}) + json.dumps({"nested": {"argv": [f"--input={victim}"]}})
  assert go(root, str(victim), busy=busy) == 1 and victim.exists()
  assert go(root, "code/abc12345", recursive=True, busy=busy) == 1 and code.exists()
  assert go(root, "runs/x", busy='{"argv": [') == 1  # a queue that does not parse refuses


def test_queued_skips_only_its_own_job(root: Path) -> None:
  for folder in ("pending", "running", "hold"):
    (root / "gpuq" / folder).mkdir()
  put(root / "gpuq/running/me.json", '{"argv": ["/mine"]}')
  put(root / "gpuq/pending/other.json", '{"argv": ["/theirs"]}')
  assert "/mine" not in delete.queued(str(root), "me") and "/theirs" in delete.queued(str(root), "me")


def test_a_root_reached_through_a_symlink_is_refused(root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  (tmp_path / "link").symlink_to(root)
  put(root / "runs/a")
  monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"paths": ["runs/a"]})))
  assert delete.main([str(tmp_path / "link")]) == 1 and (root / "runs/a").exists()


def test_the_client_deletes_on_the_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
  root = tmp_path.resolve() / "host"
  for folder in ("pending", "running", "hold"):
    (root / "gpuq" / folder).mkdir(parents=True)
  config = tmp_path / "local.json"
  config.write_text(json.dumps({"ssh": None, "root": str(root), "venv": str(tmp_path / "venv")}))
  put(root / "runs/gone/f")
  put(root / "runs/busy/f")
  put(root / "gpuq/pending/10_job.json", json.dumps({"commit": "0", "argv": [str(root / "runs/busy")]}))
  main(["delete", "--host", str(config), "-r", "runs/gone"])
  assert not (root / "runs/gone").exists()
  with pytest.raises(SystemExit, match="delete failed"):
    main(["delete", "--host", str(config), "-r", "runs/busy"])
  assert (root / "runs/busy/f").exists() and os.path.exists(tmp_path / "state/gpuq/commands.log")
