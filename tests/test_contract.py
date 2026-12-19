"""gpuq's job contract and resolvers, without a host."""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path

import pytest

import tiny_gpuq.__main__ as gpuq_main
from tiny_gpuq.__main__ import default_host, dirty, job_env, job_name
from tiny_gpuq.contract import HostPath, Job, is_host, path_problem
from tiny_gpuq.recipes import RECIPES, resolve

AREAS = ("runs", "data", "datasets", "uploads")


@pytest.mark.parametrize("rel", ["/abs/x", "~/x", "runs/../x", "runs//x", "runs/x/", "", "./runs/x"])
def test_path_spec_refuses(rel: str) -> None:
  assert path_problem(rel)
  with pytest.raises(ValueError):
    HostPath(rel, "input")


def test_path_spec_accepts_and_the_first_part_decides_where_a_path_lives() -> None:
  assert path_problem("runs/owx/ckpt/epoch_13") is None
  assert is_host("runs/owx/x.json", AREAS) and not is_host("examples/x.py", AREAS)
  assert not is_host("runs", AREAS)  # a bare word is a string, not a path


def test_job_lists_every_problem_at_once() -> None:
  job = Job("bad name", "nope", "xyz", "py", (), (), (), {"lower": "1"}, 99.0, -1)
  assert len(job.problems(cap_gib=14, recipes=("run",))) == 6


def test_job_round_trips_and_refuses_an_old_shape() -> None:
  job = Job("1215-143000_x", "run", "d1f34858" * 5, "py", ("x.py",), (HostPath("runs/a", "input"),), (), {"A": "1"}, 1.0, 0)
  assert Job.from_json(job.to_json()) == job and not job.problems(cap_gib=14, recipes=("run",))
  with pytest.raises(ValueError, match="recipe"):
    Job.from_json('{"commit": "d1f34858", "python": "py", "argv": [], "env": {}, "mem_gib": 0}')
  with pytest.raises(ValueError, match="surprise"):
    Job.from_json(job.to_json()[:-1] + ', "surprise": 1}')


def test_resolve_maps_host_paths_and_keeps_everything_else() -> None:
  args = ["s.py", "--checkpoint", "runs/m/e13", "--output=runs/m/o.json", "--group", "runs", "--re", "/a/b/"]
  argv, ins, outs = resolve(args, RECIPES["run"], AREAS, "~/jobs")
  assert argv == ("s.py", "--checkpoint", "~/jobs/runs/m/e13", "--output=~/jobs/runs/m/o.json", "--group", "runs", "--re", "/a/b/")
  assert ins == (HostPath("runs/m/e13", "input"),) and outs == (HostPath("runs/m/o.json", "output"),)


def test_resolve_refuses_an_output_outside_runs_and_an_absolute_host_path() -> None:
  with pytest.raises(ValueError, match="runs/"):
    resolve(["--out", "data/x"], RECIPES["run"], AREAS, "~/jobs")
  with pytest.raises(ValueError, match="relative"):
    resolve(["--checkpoint", "/home/tiny/jobs/runs/x"], RECIPES["run"], AREAS, "~/jobs")
  with pytest.raises(ValueError, match="relative"):
    resolve(["--checkpoint", "runs/a/../b"], RECIPES["run"], AREAS, "~/jobs")


def test_every_recipe_has_its_defaults() -> None:
  assert RECIPES["pip"].online and RECIPES["fetch-model"].online and not RECIPES["run"].online
  assert RECIPES["test"].timeout_s == 3600 and RECIPES["test"].fixed == ("-m", "not slow", "-q")


def test_dirty_names_changed_tracked_files_only(tmp_path: Path) -> None:
  git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
  subprocess.run([*git, "init", "-q"], check=True)
  (tmp_path / "a.py").write_text("1")
  subprocess.run([*git, "add", "a.py"], check=True)
  subprocess.run([*git, "commit", "-qm", "a"], check=True)
  (tmp_path / "new.py").write_text("untracked")
  assert dirty(tmp_path) == []
  (tmp_path / "a.py").write_text("2")
  assert dirty(tmp_path) == ["a.py"]


def test_job_names_sort_by_time_and_carry_a_slug() -> None:
  assert job_name("Scale Train.py", datetime(2026, 12, 15, 14, 30, 5)) == "1215-143005.000_scale_train"
  assert job_name("x", datetime(2026, 12, 15, 14, 30, 5)) < job_name("x", datetime(2026, 12, 15, 14, 30, 5, 2000))  # one script, one second


def test_job_env_layers_host_recipe_flags_and_env() -> None:
  host = {"HF_HUB_OFFLINE": "1", "TQDM_DISABLE": "1", "HF_HOME": "data/hf"}
  assert job_env(host, RECIPES["run"], "~/jobs", None, None, []) == {**host, "HF_HOME": "~/jobs/data/hf"}
  assert job_env(host, RECIPES["fetch-model"], "~/jobs", None, None, [])["HF_HUB_OFFLINE"] == "0"
  env = job_env(host, RECIPES["run"], "~/jobs", "g", "runs/m/hf", ["A=1"])
  assert env["WANDB_RUN_GROUP"] == "g" and env["HF_HOME"] == "~/jobs/runs/m/hf" and env["A"] == "1"
  for bad in (["A=1", "A=2"], ["BARE"]):
    with pytest.raises(SystemExit):
      job_env(host, RECIPES["run"], "~/jobs", None, None, bad)


def test_the_host_is_gpuq_host_or_the_only_host_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  (tmp_path / "hosts").mkdir()
  (tmp_path / "hosts/box1.json").write_text("{}")
  monkeypatch.setattr(gpuq_main, "hosts", lambda: tmp_path / "hosts")
  monkeypatch.delenv("GPUQ_HOST", raising=False)
  assert default_host() == "box1"
  monkeypatch.setenv("GPUQ_HOST", "box")
  assert default_host() == "box"
  monkeypatch.delenv("GPUQ_HOST")
  (tmp_path / "hosts/other.json").write_text("{}")
  with pytest.raises(SystemExit, match="box1, other"):
    default_host()


def test_gpuq_flags_written_with_an_equals_sign_stay_gpuq_s() -> None:
  import argparse

  flags = argparse.ArgumentParser(add_help=False)
  flags.add_argument("--name")
  flags.add_argument("--follow", action="store_true")
  assert gpuq_main.job_args(["run", "--name=foo", "--follow", "x.py", "--name=bar"], ["run"], [flags]) == [
    "run", "--name=foo", "--follow", "--", "x.py", "--name=bar",
  ]  # fmt: skip


def test_fetch_model_downloads_through_the_stable_api() -> None:
  assert "snapshot_download" in " ".join(RECIPES["fetch-model"].module)


@pytest.mark.parametrize("poll", [0, -1, True, "2", 0.1])
def test_host_rejects_bad_poll_interval(tmp_path, poll):
  import json

  settings = tmp_path / "host.json"
  settings.write_text(json.dumps({"ssh": None, "poll_s": poll}))
  with pytest.raises(SystemExit, match="poll_s"):
    gpuq_main.Host(str(settings), False)


def test_runner_poll_override_is_opt_in(tmp_path, capsys):
  settings = tmp_path / "host.json"
  settings.write_text('{"ssh":"box"}')
  gpuq_main.main(["runner", "start", "--print", "--host", str(settings)])
  assert "GPUQ_POLL=" not in capsys.readouterr().out
  settings.write_text('{"ssh":"box","poll_s":1}')
  gpuq_main.main(["runner", "start", "--print", "--host", str(settings)])
  assert "GPUQ_POLL=1 nohup" in capsys.readouterr().out
