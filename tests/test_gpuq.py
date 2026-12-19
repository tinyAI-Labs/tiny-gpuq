"""gpuq end to end against a local host (`"ssh": null`): the real client scripts and the real runner, in a temp root."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from tiny_gpuq.__main__ import main


def wait(condition: Callable[[], bool], seconds: float = 30) -> None:
  end = time.monotonic() + seconds
  while not condition():
    if time.monotonic() > end:
      raise AssertionError("timed out")
    time.sleep(0.1)


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Callable[..., None], Path]]:
  monkeypatch.setenv("GPUQ_POLL", "0.1")
  monkeypatch.setenv("GPUQ_GRACE", "3")
  monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
  venv = tmp_path / "venv"
  (venv / "bin").mkdir(parents=True)
  (venv / "bin/python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')  # this interpreter, with its site-packages
  (venv / "bin/python").chmod(0o755)
  root = tmp_path / "host"
  config = tmp_path / "local.json"
  config.write_text(json.dumps({"ssh": None, "root": str(root), "venv": str(venv), "floor_gib": 0, "cap_gib": 16}))

  def gpuq(*argv: str) -> None:
    main([argv[0], "--host", str(config), *argv[1:]])

  gpuq("setup")
  gpuq.config = config  # type: ignore[attr-defined]
  yield gpuq, root / "gpuq"
  gpuq("runner", "stop")
  for pid_file in (root / "gpuq/running").glob("*.pid"):
    for pid in pid_file.read_text().split():
      subprocess.run(["kill", "-KILL", f"-{pid}"], check=False)


def ended(q: Path, line: str) -> bool:
  return any(text.endswith(line) for text in (q / "queue.log").read_text().splitlines())


def gone(pid: int) -> bool:
  return subprocess.run(["kill", "-0", str(pid)], capture_output=True).returncode != 0


def wrapper(q: Path, name: str) -> str:
  return (q / f"running/{name}.pid").read_text().split()[0]


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def experiment(tmp_path, monkeypatch):
  # Run from an unrelated Git project without the queue's source or any ML stack.
  monkeypatch.chdir(tmp_path)
  git = ["git", "-c", "user.email=test@example.com", "-c", "user.name=test", "-c", "commit.gpgsign=false"]
  subprocess.run([*git, "init", "-q"], check=True)
  (tmp_path / "train.py").write_text("print('experiment')\n")
  subprocess.run([*git, "add", "train.py"], check=True)
  subprocess.run([*git, "commit", "-qm", "fixture"], check=True)


def together(gpuq: Callable[..., None], commands: list[list[str]]) -> list[int]:
  """Run gpuq commands at once, each in a process of its own; their exit codes."""
  head, env = [sys.executable, "-m", "tiny_gpuq"], {**os.environ, "PYTHONPATH": str(ROOT)}
  config = ["--host", str(gpuq.config)]  # type: ignore[attr-defined]
  procs = [subprocess.Popen([*head, argv[0], *config, *argv[1:]], cwd=Path.cwd(), env=env, stdout=subprocess.DEVNULL) for argv in commands]
  return [proc.wait() for proc in procs]


PROBE = """import subprocess, sys
for pid in sys.argv[1:]:  # the next job sees whether a leftover still runs
  s = subprocess.run(['ps', '-o', 'stat=', '-p', pid], capture_output=True, text=True).stdout.strip()
  print('leftover', bool(s) and 'Z' not in s)"""


def test_jobs_run_in_order_and_cancel_release(host: tuple[Callable[..., None], Path], capfd: pytest.CaptureFixture[str]) -> None:
  gpuq, q = host
  gpuq(
    "run", "--commit", "HEAD", "--name", "10_ok", "--env", "GREETING=hello", "--", "-c", "import os; print(os.environ['GREETING'], os.getcwd())"
  )
  wait(lambda: (q / "done/10_ok.json").exists())
  sha = json.loads((q / "done/10_ok.json").read_text())["commit"]
  assert f"hello {q.parent / 'code' / sha}" in (q / "logs/10_ok.log").read_text()  # in the copy of the commit
  assert (q.parent / "code" / sha / "train.py").exists()
  assert ended(q, "END 10_ok rc=0")

  gpuq("run", "--commit", "HEAD", "--name", "20_fail", "--", "-c", "raise SystemExit(3)")
  wait(lambda: (q / "failed/20_fail.json").exists())
  assert ended(q, "END 20_fail rc=3")
  gpuq("resume")  # a failure halts the queue
  gpuq("release", "20_fail")  # a failed job can be queued again
  wait(lambda: (q / "queue.log").read_text().count("END 20_fail rc=3") == 2)
  gpuq("resume")

  gpuq("run", "--commit", "HEAD", "--name", "25_orphan", "--", "-c", "import subprocess; print(subprocess.Popen(['sleep', '60']).pid)")
  wait(lambda: (q / "done/25_orphan.json").exists())
  wait(lambda: gone(int((q / "logs/25_orphan.log").read_text().split()[0])))  # what a job leaves behind is stopped with it
  gpuq(
    "run",
    "--commit",
    "HEAD",
    "--name",
    "27_oom",
    "--",
    "-c",
    "import subprocess, time; print(subprocess.Popen(['sleep', '60']).pid, flush=True); time.sleep(60)",
  )
  wait(lambda: (q / "running/27_oom.pid").exists() and (q / "logs/27_oom.log").read_text().strip() != "")
  subprocess.run(["kill", "-KILL", wrapper(q, "27_oom")], check=True)  # the wrapper, as a stray kill -9 would
  wait(lambda: (q / "failed/27_oom.json").exists())
  gpuq("resume")
  wait(lambda: gone(int((q / "logs/27_oom.log").read_text().split()[0])))  # the runner stops what the wrapper could not

  gpuq("run", "--commit", "HEAD", "--name", "30_sleep", "--", "-c", "import time; time.sleep(120)")
  gpuq("run", "--commit", "HEAD", "--name", "40_next", "--", "-c", "print('next')")
  wait(lambda: (q / "running/30_sleep.pid").exists())
  gpuq("cancel", "40_next")
  assert (q / "hold/40_next.json").exists()
  gpuq("status")
  status = capfd.readouterr().out
  assert f"runner   pid {(q / 'runner.pid').read_text().strip()}\n" in status and "running  30_sleep  pid " in status
  gpuq("cancel", "30_sleep")
  wait(lambda: (q / "failed/30_sleep.json").exists())
  assert ended(q, "END 30_sleep rc=143")
  gpuq("resume")
  time.sleep(0.5)
  assert (q / "hold/40_next.json").exists() and not (q / "logs/40_next.log").exists()  # held jobs never start
  gpuq("release", "40_next")
  wait(lambda: (q / "done/40_next.json").exists())

  with pytest.raises(SystemExit, match="exists in done/"):
    gpuq("run", "--commit", "HEAD", "--name", "10_ok", "--", "-c", "pass")
  with pytest.raises(SystemExit, match="host's cap"):
    gpuq("run", "--commit", "HEAD", "--name", "60_big", "--mem", "17", "--", "-c", "pass")
  with pytest.raises(SystemExit, match="names 0 jobs"):
    gpuq("cancel", "99_missing")


def test_runner_restart_adopts_live_jobs_and_marks_dead_jobs_failed(
  host: tuple[Callable[..., None], Path], capfd: pytest.CaptureFixture[str]
) -> None:
  gpuq, q = host
  release = q.parent / "release-adopted-job"
  slow = "import os, subprocess, time; print(subprocess.Popen(['sleep', '60']).pid, flush=True)"
  slow += f"\nwhile not os.path.exists({str(release)!r}): time.sleep(0.05)\nprint('survived')"
  gpuq("run", "--commit", "HEAD", "--name", "10_slow", "--", "-c", slow)
  wait(lambda: (q / "running/10_slow.pid").exists())
  gpuq("runner", "stop")
  gpuq("runner", "start")
  wait(lambda: "ADOPT 10_slow" in (q / "queue.log").read_text())
  release.touch()
  wait(lambda: (q / "done/10_slow.json").exists())
  assert "ADOPT 10_slow" in (q / "queue.log").read_text() and "survived" in (q / "logs/10_slow.log").read_text()
  wait(lambda: gone(int((q / "logs/10_slow.log").read_text().split()[0])))  # an adopted job's leftovers are stopped with it too

  gpuq("runner", "stop")
  gpuq("run", "--commit", "HEAD", "--name", "40_a", "--", "-c", "pass")
  capfd.readouterr()
  gpuq("status")
  assert "RUNNER STOPPED: 1 job(s) pending" in capfd.readouterr().out
  with pytest.raises(SystemExit, match="rename"):
    gpuq("rename", "40_a", "10_slow")  # names are unique across every queue folder, as in submit
  assert (q / "pending/40_a.json").exists() and "survived" in (q / "logs/10_slow.log").read_text()
  gpuq("rename", "40_a", "05_a")
  assert (q / "pending/05_a.json").exists() and not (q / "pending/40_a.json").exists()
  gpuq("cancel", "05_a")
  # the runner and its job both died, and the job's pid now names someone else's process group, or a zombie
  # (the stranger's args name 20_dead.rc's wrapper: a longer name's, not 20_dead's)
  stranger = subprocess.Popen(["sh", "-c", "sleep 60", f"{q}/running/20_dead.rc.rc", "x"], start_new_session=True)
  zombie = subprocess.Popen(["true"])
  for name, pid in (("20_dead", stranger.pid), ("25_zombie", zombie.pid), ("35_nopid", None)):
    (q / f"running/{name}.json").write_text((q / "hold/05_a.json").read_text())
    if pid:
      (q / f"running/{name}.pid").write_text(f"{pid} {pid}\n")
  with pytest.raises(SystemExit, match="cancel"):
    gpuq("cancel", "20_dead")
  assert stranger.poll() is None and "is not 20_dead" in capfd.readouterr().err
  # a runner that died between moving a job to running/ and recording its pid: the job is failed, with the reason
  subprocess.Popen(["python3", str(q / "runner.py"), str(q.parent), "0"], start_new_session=True)
  wait(lambda: all((q / f"failed/{job}").exists() for job in ("20_dead.json", "25_zombie.json", "35_nopid.json")))
  assert ended(q, "END 20_dead rc=none (died while no runner watched it)") and ended(
    q, "END 25_zombie rc=none (died while no runner watched it)"
  )
  assert stranger.poll() is None
  stranger.kill()
  stranger.wait()
  zombie.wait()
  assert ended(q, "END 35_nopid rc=none (found in running/ with no pid: not started by this runner)")
  wait(lambda: ended(q, "END 35_nopid rc=none (found in running/ with no pid: not started by this runner)"))
  gpuq("runner", "stop")
  assert together(gpuq, [["runner", "start"]] * 4) == [0] * 4  # one runner, and each start reports it
  capfd.readouterr()
  gpuq("runner", "start")  # idempotent
  assert "runner already running" in capfd.readouterr().out
  second = subprocess.run(["python3", str(q / "runner.py"), str(q.parent), "0"], capture_output=True, text=True)
  assert second.returncode and "another runner" in second.stderr


def test_a_job_that_ends_while_no_runner_watches_leaves_nothing_behind(host: tuple[Callable[..., None], Path], tmp_path: Path) -> None:
  gpuq, q = host
  flag = tmp_path / "flag"
  leave = "import os, subprocess, time; print(subprocess.Popen(['sleep', '60']).pid, flush=True)"
  leave += f"\nwhile not os.path.exists({str(flag)!r}): time.sleep(0.05)"
  gpuq("run", "--commit", "HEAD", "--name", "10_leave", "--", "-c", leave)
  wait(lambda: (q / "running/10_leave.pid").exists() and (q / "logs/10_leave.log").read_text().strip() != "")
  child, pid = int((q / "logs/10_leave.log").read_text().split()[0]), int(wrapper(q, "10_leave"))
  gpuq("runner", "stop")
  flag.touch()
  wait(lambda: gone(pid))  # the job ended while no runner watched it
  gpuq("run", "--commit", "HEAD", "--name", "20_next", "--", "-c", PROBE, str(child))
  gpuq("runner", "start")
  wait(lambda: (q / "done/20_next.json").exists())
  assert ended(q, "END 10_leave rc=0") and "leftover False" in (q / "logs/20_next.log").read_text()


def test_a_timeout_stops_a_hung_job_and_one_ignoring_term_dies_after_the_grace(host: tuple[Callable[..., None], Path]) -> None:
  gpuq, q = host
  hung = "import signal, sys, time; signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); time.sleep(120)"  # exits 0 on TERM: still a failure
  gpuq("run", "--commit", "HEAD", "--name", "10_hung", "--timeout", "2", "--", "-c", hung)
  deaf = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)"
  gpuq("run", "--commit", "HEAD", "--name", "15_deaf", "--timeout", "1", "--", "-c", deaf)
  gpuq("run", "--commit", "HEAD", "--name", "20_next", "--", "-c", "print('next')")
  wait(lambda: (q / "failed/10_hung.json").exists())
  assert ended(q, "END 10_hung rc=124")
  assert json.loads((q / "failed/10_hung.json").read_text())["timeout_s"] == 2
  gpuq("resume")
  wait(lambda: (q / "failed/15_deaf.json").exists())  # ignores TERM: KILLed after GPUQ_GRACE (3 s)
  assert ended(q, "END 15_deaf rc=137")
  gpuq("resume")
  wait(lambda: (q / "done/20_next.json").exists())  # the queue goes on after resume


def test_missing_commit_is_refused_before_queueing(host):
  gpuq, q = host
  with pytest.raises(SystemExit, match="no commit"):
    gpuq("run", "--commit", "does-not-exist", "train.py")
  assert not list((q / "pending").glob("*.json"))


def test_fetch_logs_and_print(host: tuple[Callable[..., None], Path], tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
  gpuq, q = host
  (q.parent / "runs/r1").mkdir(parents=True)
  (q.parent / "runs/r1/verdict.json").write_text('{"go": true}')
  (q.parent / "runs/r1/checkpoint.pt").write_text("big")
  gpuq("fetch", "runs/r1", str(tmp_path / "back"), "--exclude", "*.pt")
  assert (tmp_path / "back/r1/verdict.json").read_text() == '{"go": true}' and not (tmp_path / "back/r1/checkpoint.pt").exists()
  gpuq("run", "--commit", "HEAD", "--name", "10_echo", "--", "-c", "print('line one')")
  wait(lambda: (q / "done/10_echo.json").exists())
  capfd.readouterr()
  gpuq("logs", "10_echo")
  assert "line one" in capfd.readouterr().out
  with pytest.raises(SystemExit, match="names 0 jobs"):
    gpuq("logs", "15_unknown")
  with pytest.raises(SystemExit, match="fetch failed"):
    gpuq("fetch", "runs/missing", str(tmp_path / "none"))
  gpuq("cancel", "10_missing", "--print")  # printed, not run: no error for a missing job
  assert capfd.readouterr().out.startswith("[local]$ cd ")
  logged = (Path(os.environ["XDG_STATE_HOME"]) / "gpuq/commands.log").read_text()
  assert "tail -n 50" in logged and "10_missing" not in logged


def test_the_next_job_starts_once_nothing_of_the_last_one_runs(host: tuple[Callable[..., None], Path]) -> None:
  gpuq, q = host
  slow = "trap 'sleep 1.5; exit' TERM; while :; do sleep 0.1; done"  # takes 1.5 s to stop
  deaf = "trap '' TERM; sleep 60"  # never stops for TERM: KILLed after GPUQ_GRACE (3 s)
  leave = f"import subprocess; print(*(subprocess.Popen(['sh', '-c', s]).pid for s in {[slow, deaf]!r}), flush=True)"
  gpuq("runner", "stop")
  (q / "running/05_nopid.pid.tmp").mkdir()  # its pid file cannot be written: then the job is stopped, not left unreachable
  gpuq("run", "--commit", "HEAD", "--name", "05_nopid", "--", "-c", "import time; time.sleep(60)")
  gpuq("run", "--commit", "HEAD", "--name", "10_leave", "--", "-c", leave)
  gpuq(
    "run",
    "--commit",
    "HEAD",
    "--name",
    "20_next",
    "--",
    "-c",
    f"import sys; sys.argv[1:] = open({str(q / 'logs/10_leave.log')!r}).readline().split()\n{PROBE}",
  )
  gpuq("runner", "start")
  wait(lambda: (q / "failed/05_nopid.json").exists())
  gpuq("resume")
  wait(lambda: (q / "done/20_next.json").exists())
  assert (q / "logs/20_next.log").read_text().splitlines() == ["leftover False", "leftover False"]
  assert ended(q, "END 05_nopid rc=143") and "gpuq: no pid file, so the job is stopped" in (q / "logs/05_nopid.log").read_text()


def test_concurrent_submits_take_a_name_once_and_upload_a_commit_once(host: tuple[Callable[..., None], Path]) -> None:
  gpuq, q = host
  gpuq("runner", "stop")

  def submits(names: list[str]) -> list[int]:
    return together(gpuq, [["run", "--commit", "HEAD", "--name", name, "--", "-c", f"print({i})"] for i, name in enumerate(names)])

  won = [i for i, rc in enumerate(submits(["10_same"] * 6)) if rc == 0]
  assert len(won) == 1 and json.loads((q / "pending/10_same.json").read_text())["argv"] == ["-c", f"print({won[0]})"]
  sha = json.loads((q / "pending/10_same.json").read_text())["commit"]
  subprocess.run(["rm", "-rf", str(q.parent / "code" / sha)], check=True)
  assert submits([f"2{i}_upload" for i in range(4)]) == [0] * 4  # each uploads the commit
  assert sorted(p.name for p in (q.parent / "code").iterdir()) == [sha] and not list((q.parent / "code" / sha).glob(f".{sha}.*"))
  assert (q.parent / "code" / sha / "train.py").read_bytes() == subprocess.check_output(["git", "show", f"{sha}:train.py"], cwd=Path.cwd())
  assert not list((q / "locks").iterdir()) and len(list((q / "pending").iterdir())) == 5  # no lock or temp file left


def test_inspect_reads_under_the_root_and_refuses_anything_else_before_it_runs(
  host: tuple[Callable[..., None], Path], capfd: pytest.CaptureFixture[str]
) -> None:
  gpuq, q = host
  (q.parent / "runs/r1/panels").mkdir(parents=True)
  for i in range(3):
    (q.parent / f"runs/r1/panels/p{i}.json").write_text('{"go": true}' if i else '{"go": false}')
  (q.parent / "plan.json").write_text('{"arms": [{"name": "a"}]}')
  capfd.readouterr()
  gpuq("inspect", "--", "grep", "-rc", "--include=*.json", '"go": true', "runs/r1/panels")
  assert sorted(capfd.readouterr().out.split()) == [f"runs/r1/panels/p{i}.json:{int(i > 0)}" for i in range(3)]
  gpuq("inspect", "--", "jq", "-r", ".arms[] | .name", "plan.json")
  assert capfd.readouterr().out == "a\n"
  gpuq("inspect", "--print", "--", "cat", "/proc/meminfo", "$(touch pwned)")  # printed, not run; the one file outside the root
  assert "cat /proc/meminfo '$(touch pwned)'" in capfd.readouterr().out
  with pytest.raises(SystemExit, match="inspect failed"):
    gpuq("inspect", "--", "cat", "$(touch pwned)", "`touch pwned`")
  assert not (q.parent / "pwned").exists()
  logged = (Path(os.environ["XDG_STATE_HOME"]) / "gpuq/commands.log").read_text()
  refused = [
    ["rm", "-rf", "runs"],  # not a read-only tool
    ["/bin/cat", "plan.json"],
    ["cat", "plan.json", ">", "plan2.json"],  # a shell operator: there is no shell
    ["cat", "plan.json", ";", "rm", "plan.json"],
    ["grep", "-r", "x", "2>err"],
    ["cat", "/etc/passwd"],  # outside the root
    ["cat", "../outside"],
    ["ls", "runs/../.."],
    ["grep", "-f/etc/passwd", "plan.json"],
    ["find", "runs", "-delete"],  # find's actions write or run things
    ["find", "runs", "-exec", "rm", "{}", ";"],
  ]
  for argv in refused:
    with pytest.raises(SystemExit, match="gpuq: inspect"):
      gpuq("inspect", "--", *argv)
  assert (Path(os.environ["XDG_STATE_HOME"]) / "gpuq/commands.log").read_text() == logged  # nothing ran on the host
  assert (q.parent / "plan.json").exists() and (q.parent / "runs/r1/panels/p0.json").exists() and not (q.parent / "plan2.json").exists()


def test_inspect_refuses_indirect_paths_and_long_option_abbreviations_before_ssh(tmp_path, monkeypatch):
  from tiny_gpuq.__main__ import Host, inspect

  root = tmp_path / "root"
  root.mkdir()
  (root / "paths0").write_bytes(b"/etc\0")
  host = Host("box1", False)
  host.root = str(root)
  monkeypatch.setattr(host, "run", lambda *a, **kw: pytest.fail("an unchecked filename list reached the host"))
  for tool in ("find", "wc", "du"):
    for length in range(1, len("files0-from") + 1):
      option = "--" + "files0-from"[:length]
      for args in ([option, "paths0"], [option + "=paths0"], [option, "-"], ["--", option, "paths0"]):
        with pytest.raises(SystemExit, match="inspect refuses"):
          inspect(host, [tool, *args])
    with pytest.raises(SystemExit, match="inspect refuses"):
      inspect(host, [tool, "-files0-from", "paths0"])


def test_runner_status_uses_full_command_when_ps_truncates_output(tmp_path: Path) -> None:
  from tiny_gpuq.__main__ import UP

  (tmp_path / "runner.pid").write_text("123\n")
  ps = tmp_path / "ps"
  ps.write_text('#!/bin/sh\ncase " $* " in *" -ww "*) echo "python3 /long/host/path/gpuq/runner.py";; *) echo "python3 /long/host/pa";; esac\n')
  ps.chmod(0o755)
  result = subprocess.run(["bash", "-c", UP], cwd=tmp_path, env=os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}"})
  assert result.returncode == 0, "a truncated ps command must not hide a running queue"


def test_a_failed_job_halts_the_queue_until_resume(host: tuple[Callable[..., None], Path], capfd: pytest.CaptureFixture[str]) -> None:
  gpuq, q = host
  gpuq("runner", "stop")
  gpuq("run", "--commit", "HEAD", "--name", "10_fault", "--", "-c", "raise SystemExit(1)")
  gpuq("run", "--commit", "HEAD", "--name", "20_next", "--", "-c", "print('next')")
  gpuq("runner", "start")
  wait(lambda: (q / "failed/10_fault.json").exists())
  time.sleep(0.5)  # ten polls: the second job would have started
  assert (q / "pending/20_next.json").exists() and not (q / "logs/20_next.log").exists()
  assert "HALT after 10_fault rc=1" in (q / "queue.log").read_text()
  capfd.readouterr()
  gpuq("status")
  assert "HALTED" in capfd.readouterr().out
  gpuq("runner", "stop")
  gpuq("runner", "start")  # a restart does not forget it
  time.sleep(0.5)
  assert (q / "pending/20_next.json").exists()
  gpuq("resume")
  wait(lambda: (q / "done/20_next.json").exists())
  assert "RESUME" in (q / "queue.log").read_text()


def test_ssh_carries_timeouts_and_tells_a_dead_connection_from_a_failed_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  config = tmp_path / "remote.json"
  config.write_text(json.dumps({"ssh": "box1", "root": "~/jobs"}))
  monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
  calls: list[list[str]] = []

  def fake(code: int) -> Callable[..., subprocess.CompletedProcess[bytes]]:
    def run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
      calls.append(argv)
      return subprocess.CompletedProcess(argv, code, b"")

    return run

  monkeypatch.setattr("tiny_gpuq.__main__.subprocess.run", fake(255))
  with pytest.raises(SystemExit, match=r"ssh to box1 failed \(exit 255\).*not the command"):
    main(["status", "--host", str(config)])
  assert calls[0][:8] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30", "box1"]
  monkeypatch.setattr("tiny_gpuq.__main__.subprocess.run", fake(3))
  with pytest.raises(SystemExit) as error:
    main(["status", "--host", str(config)])
  assert "status failed on box1 (exit 3)" in str(error.value) and "ssh to" not in str(error.value)


def test_wait_show_and_status_report_what_became_of_a_job(
  host: tuple[Callable[..., None], Path], tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
  gpuq, q = host
  gpuq("run", "--commit", "HEAD", "--name", "10_ok", "--env", "A=b", "--mem", "3", "--", "-c", "print('fine')")
  gpuq("wait", "10_ok")  # returns once it is in done/
  gpuq("run", "--commit", "HEAD", "--name", "20_bad", "--", "-c", "raise SystemExit(4)")
  with pytest.raises(SystemExit, match="wait failed"):
    gpuq("wait", "20_bad")
  with pytest.raises(SystemExit, match="names 0 jobs"):
    gpuq("wait", "99_unknown")
  gpuq("resume")
  gpuq("runner", "stop")
  gpuq("run", "--commit", "HEAD", "--name", "30_pending", "train.py")
  capfd.readouterr()
  gpuq("show", "10_ok")
  shown = capfd.readouterr().out
  assert '"mem_gib": 3.0' in shown and '"A": "b"' in shown and '"commit"' in shown and "print('fine')" in shown
  gpuq("show", "30_pending")
  assert "train.py" in capfd.readouterr().out
  with pytest.raises(SystemExit, match="names 0 jobs"):
    gpuq("show", "99_unknown")
  gpuq("status")
  status = capfd.readouterr().out
  assert "done     10_ok" in status and "failed   20_bad" in status


def test_wait_gives_up_after_its_timeout_and_submit_refuses_a_bad_env(
  host: tuple[Callable[..., None], Path], capfd: pytest.CaptureFixture[str]
) -> None:
  gpuq, q = host
  gpuq("runner", "stop")
  gpuq("run", "--commit", "HEAD", "--name", "10_slow", "--", "-c", "import time; time.sleep(60)")
  capfd.readouterr()
  with pytest.raises(SystemExit, match="wait failed"):
    gpuq("wait", "10_slow", "--timeout", "1")
  assert "10_slow is still queued or running after 1s" in capfd.readouterr().err
  for extra, why in ((["--env", "A=1", "--env", "A=2"], "twice"), (["--env", "BARE"], "KEY=VALUE"), (["--timeout", "-1"], "timeout")):
    with pytest.raises(SystemExit, match=why):
      gpuq("run", "--commit", "HEAD", "--name", "10_bad", *extra, "--", "-c", "pass")
  assert not (q / "pending/10_bad.json").exists() and "SUBMIT 10_bad" not in (q / "queue.log").read_text()  # refused before anything is queued
  gpuq("cancel", "10_slow")
  gpuq("runner", "start")


def test_an_old_shape_job_fails_with_the_reason_and_halts(host: tuple[Callable[..., None], Path]) -> None:
  gpuq, q = host
  (q / "pending/10_old.json").write_text(json.dumps({"commit": "d1f34858", "python": "python3", "argv": [], "env": {}, "mem_gib": 0}))
  wait(lambda: (q / "failed/10_old.json").exists())
  assert (q / "HALTED").exists() and "recipe" in (q / "queue.log").read_text().splitlines()[-1]


def test_run_refuses_a_missing_input_and_an_existing_output_with_every_problem_and_writes_nothing(
  host: tuple[Callable[..., None], Path],
) -> None:
  gpuq, q = host
  (q.parent / "runs").mkdir(exist_ok=True)
  (q.parent / "runs/exists.json").write_text("{}")
  codes = sorted((q.parent / "code").iterdir())
  with pytest.raises(SystemExit) as refused:
    gpuq("run", "--commit", "HEAD", "--name", "10_x", "--", "-c", "pass", "--checkpoint", "runs/none", "--output", "runs/exists.json")
  assert "runs/none" in str(refused.value) and "runs/exists.json" in str(refused.value)
  assert not (q / "pending/10_x.json").exists() and "SUBMIT 10_x" not in (q / "queue.log").read_text()
  assert sorted((q.parent / "code").iterdir()) == codes


def test_run_resolves_host_paths_and_host_env_into_the_job(host: tuple[Callable[..., None], Path], capfd: pytest.CaptureFixture[str]) -> None:
  gpuq, q = host
  gpuq("runner", "stop")
  (q.parent / "runs/m").mkdir(parents=True)
  gpuq("run", "--commit", "HEAD", "--wandb", "g", "--", "-c", "pass", "--checkpoint", "runs/m")
  job = json.loads(next((q / "pending").glob("*.json")).read_text())
  assert job["recipe"] == "run" and job["argv"][-1] == f"{q.parent}/runs/m" and job["inputs"] == [{"rel": "runs/m", "role": "input"}]
  assert job["env"]["HF_HUB_OFFLINE"] == "1" and job["env"]["WANDB_RUN_GROUP"] == "g" and job["mem_gib"] == 4


def test_every_recipe_queues_its_module_and_its_defaults(host: tuple[Callable[..., None], Path]) -> None:
  gpuq, q = host
  gpuq("runner", "stop")

  def queued(*argv: str) -> dict:
    gpuq(*argv[:-1] if argv[-1] == "" else argv)
    newest = max((q / "pending").glob("*.json"), key=lambda p: p.stat().st_mtime_ns)
    job = json.loads(newest.read_text())
    newest.unlink()
    return job

  assert queued("test", "--commit", "HEAD", "")["argv"] == ["-m", "pytest", "-m", "not slow", "-q"]
  assert queued("test", "--commit", "HEAD", "tests")["argv"] == ["-m", "pytest", "tests"]
  pip = queued("pip", "--commit", "HEAD", "install", "pyarrow")
  assert pip["argv"] == ["-m", "pip", "install", "pyarrow"] and pip["env"]["HF_HUB_OFFLINE"] == "0"
  assert queued("fetch-model", "--commit", "HEAD", "example/mmBERT-small")["argv"][-1] == "example/mmBERT-small"


def test_follow_prints_the_log_fetches_outputs_and_exits_with_the_result(
  host: tuple[Callable[..., None], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
  gpuq, q = host
  monkeypatch.chdir(tmp_path)
  write = "import pathlib, sys; p = pathlib.Path(sys.argv[2]); p.parent.mkdir(parents=True); p.write_text('x'); print('hello from the job')"
  capfd.readouterr()
  gpuq("run", "--commit", "HEAD", "--follow", "--", "-c", write, "--output", "runs/f/out.txt")
  assert "hello from the job" in capfd.readouterr().out and (tmp_path / "back/runs/f/out.txt").read_text() == "x"
  with pytest.raises(SystemExit) as failed:
    gpuq("run", "--commit", "HEAD", "--follow", "--", "-c", "raise SystemExit(3)")
  assert failed.value.code == 1
  gpuq("resume")


def test_a_job_is_named_by_any_unique_part_of_its_name_or_is_the_last_one(
  host: tuple[Callable[..., None], Path], monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
  gpuq, q = host
  gpuq("run", "--commit", "HEAD", "--name", "1215-100000.000_first", "--", "-c", "print('first')")
  gpuq("wait", "first")
  gpuq("run", "--commit", "HEAD", "--name", "1215-100001.000_scale_a", "--", "-c", "print('second')")
  gpuq("wait")  # the last job sent
  capfd.readouterr()
  gpuq("logs")
  assert "second" in capfd.readouterr().out
  gpuq("logs", "first")
  assert "first" in capfd.readouterr().out
  gpuq("runner", "stop")
  gpuq("run", "--commit", "HEAD", "--name", "1215-100002.000_scale_b", "--", "-c", "pass")
  with pytest.raises(SystemExit, match="(?s)scale_a.*scale_b"):
    gpuq("cancel", "scale")
  gpuq("cancel", "scale_b")
  assert (q / "hold/1215-100002.000_scale_b.json").exists()
  monkeypatch.setenv("GPUQ_HOST", str(gpuq.config))  # type: ignore[attr-defined]
  capfd.readouterr()
  main([])
  assert "done     1215-100001.000_scale_a" in capfd.readouterr().out


def test_a_host_root_under_home_reaches_the_job_absolute_in_every_argument_form(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("HOME", str(tmp_path))
  monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
  config = tmp_path / "home.json"
  config.write_text(json.dumps({"ssh": None, "root": "~/hostroot", "venv": sys.executable.rsplit("/bin/", 1)[0], "floor_gib": 0, "cap_gib": 16}))
  (tmp_path / "hostroot/gpuq/pending").mkdir(parents=True)
  for folder in ("running", "hold", "done", "failed", "logs"):
    (tmp_path / "hostroot/gpuq" / folder).mkdir()
  main(["run", "--host", str(config), "--commit", "HEAD", "--name", "10_home", "--", "-c", "pass", "--out=runs/a", "--output", "runs/b"])
  argv = json.loads((tmp_path / "hostroot/gpuq/pending/10_home.json").read_text())["argv"]
  assert argv[-3:] == [f"--out={tmp_path}/hostroot/runs/a", "--output", f"{tmp_path}/hostroot/runs/b"], argv


def test_a_path_cannot_run_a_command_on_the_host(host: tuple[Callable[..., None], Path]) -> None:
  gpuq, q = host
  with pytest.raises(SystemExit, match="does not exist"):
    gpuq("run", "--commit", "HEAD", "--", "-c", "pass", f"runs/$(touch {q.parent}/pwned)")
  assert not (q.parent / "pwned").exists()


def test_follow_fetches_only_what_a_job_wrote_under_runs(
  host: tuple[Callable[..., None], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  gpuq, q = host
  monkeypatch.chdir(tmp_path)
  (q.parent / "data/inputs").mkdir(parents=True)
  gpuq("run", "--commit", "HEAD", "--follow", "-c", "pass", "data/inputs")
  assert not (tmp_path / "back/data").exists()


def test_the_hand_made_runner_s_sh_jobs_are_no_longer_special(host: tuple[Callable[..., None], Path]) -> None:
  gpuq, q = host
  (q / "done/55_old.sh").write_text("true\n")
  gpuq("run", "--commit", "HEAD", "--name", "55_old", "--", "-c", "pass")
  wait(lambda: (q / "done/55_old.json").exists())


def test_failure_halt_survives_interruption_while_filing(host, monkeypatch):
  from tiny_gpuq import runner as runner_module

  gpuq, q = host
  gpuq("runner", "stop")
  gpuq("run", "--commit", "HEAD", "--name", "20_next", "--", "-c", "print('next')")
  job = q / "running/10_fault.json"
  job.write_text("{}")
  (q / "running/10_fault.rc").write_text("1")
  rename = Path.rename

  def interrupted(path, target):
    result = rename(path, target)
    if path == job:
      raise OSError("interrupted after filing the failure")
    return result

  with monkeypatch.context() as patch:
    patch.setattr(Path, "rename", interrupted)
    with pytest.raises(OSError, match="interrupted"):
      runner_module.finish(q, job, "")
  assert (q / "failed/10_fault.json").exists()
  assert (q / "HALTED").exists()
  gpuq("runner", "start")
  time.sleep(0.5)
  assert (q / "pending/20_next.json").exists()
  assert not (q / "logs/20_next.log").exists()
  gpuq("resume")
  wait(lambda: (q / "done/20_next.json").exists())


def test_a_secret_set_once_reaches_every_job_and_nothing_else(
  host: tuple[Callable[..., None], Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
  import hashlib
  import io

  gpuq, q = host
  value = "sk-test-0123456789abcdef"
  monkeypatch.setattr("sys.stdin", io.StringIO(value + "\n"))
  gpuq("secret", "set", "OPENAI_API_KEY")
  assert (q / "secrets/OPENAI_API_KEY").read_text() == value and (q / "secrets/OPENAI_API_KEY").stat().st_mode & 0o777 == 0o600
  assert (q / "secrets").stat().st_mode & 0o777 == 0o700
  gpuq("secret", "list")
  assert "OPENAI_API_KEY" in capfd.readouterr().out and value not in (tmp_path / "state/gpuq/commands.log").read_text()
  gpuq("secret", "show", "OPENAI_API_KEY")
  assert capfd.readouterr().out == value  # exactly the value, no newline: it goes into a pipe
  printing = "import os, hashlib; print('key', hashlib.sha256(os.environ.get('OPENAI_API_KEY', '').encode()).hexdigest())"
  for name in ("10_key", "11_key"):  # no flag on submit: every job gets it
    gpuq("run", "--commit", "HEAD", "--name", name, "--", "-c", printing)
  wait(lambda: (q / "done/11_key.json").exists())
  for name in ("10_key", "11_key"):
    assert f"key {hashlib.sha256(value.encode()).hexdigest()}" in (q / f"logs/{name}.log").read_text()
  for log in (q / "done/10_key.json", tmp_path / "state/gpuq/commands.log", q / "queue.log"):
    assert value not in log.read_text()
  with pytest.raises(SystemExit, match="environment variable"):
    gpuq("secret", "set", "../evil")

  gpuq("secret", "rm", "OPENAI_API_KEY")
  gpuq("run", "--commit", "HEAD", "--name", "20_nokey", "--", "-c", printing)
  wait(lambda: (q / "done/20_nokey.json").exists())
  assert f"key {hashlib.sha256(b'').hexdigest()}" in (q / "logs/20_nokey.log").read_text()


def test_secret_set_drops_only_the_one_newline_a_line_adds(host: tuple[Callable[..., None], Path], monkeypatch: pytest.MonkeyPatch) -> None:
  import io

  gpuq, q = host
  monkeypatch.setattr("sys.stdin", io.StringIO("one line\n"))
  gpuq("secret", "set", "SINGLE")
  assert (q / "secrets/SINGLE").read_text() == "one line"
  monkeypatch.setattr("sys.stdin", io.StringIO("keeps its own\n\n"))
  gpuq("secret", "set", "KEEPS")
  assert (q / "secrets/KEEPS").read_text() == "keeps its own\n"  # a value's own trailing newline is its content


def test_a_queued_delete_runs_in_queue_order_and_checks_again_at_its_turn(host: tuple[Callable[..., None], Path]) -> None:
  gpuq, q = host
  root = q.parent
  (root / "runs/b").mkdir(parents=True)
  gpuq("delete", "--queue", "05_dry", "--dry-run", "-r", "runs/b")  # a dry run: nothing queued
  assert not (q / "pending/05_dry.json").exists() and (root / "runs/b").exists()

  write = "import pathlib, time; time.sleep(1); pathlib.Path('../../runs/a').mkdir(parents=True); pathlib.Path('../../runs/a/f').write_text('x')"
  gpuq("run", "--commit", "HEAD", "--name", "10_write", "--", "-c", write)
  gpuq("delete", "--queue", "20_rm", "-r", "runs/b", "runs/a")  # runs/a does not exist yet: the job ahead writes it
  wait(lambda: (q / "done/20_rm.json").exists())
  assert not (root / "runs/a").exists() and not (root / "runs/b").exists()  # it ran after 10_write, not at submit
  assert "DELETE n=2" in (q / "queue.log").read_text()

  (root / "runs/c").mkdir()
  gpuq("runner", "stop")
  gpuq("delete", "--queue", "30_rm", "-r", "runs/c")
  with pytest.raises(SystemExit):
    gpuq("rename", "30_rm", "01_rm")
  assert (q / "pending/30_rm.json").is_file()
  gpuq("run", "--commit", "HEAD", "--name", "40_reads", "--", "-c", "pass", str(root / "runs/c"))  # queued after the delete, but it names runs/c
  gpuq("runner", "start")
  wait(lambda: (q / "failed/30_rm.json").exists())
  assert (root / "runs/c").exists() and "overlaps" in (q / "logs/30_rm.log").read_text()

  with pytest.raises(SystemExit, match="delete failed"):  # refused now: nothing is queued
    gpuq("delete", "--queue", "50_rm", "-r", "runs/c")
  assert not (q / "pending/50_rm.json").exists()


def test_setup_reuses_the_existing_environment(host, capfd):
  gpuq, q = host
  python = q.parent.parent / "venv/bin/python"
  original = python.read_bytes()
  gpuq("setup")
  assert python.read_bytes() == original and "venv present" in capfd.readouterr().out


def test_watch_records_training_progress_without_log_scraping(host, capfd):
  gpuq, q = host
  gpuq("run", "--commit", "HEAD", "--name", "10_signal", "-c", "from tiny_gpuq.progress import report; report(4, 9); report(9, 9)")
  wait(lambda: (q / "done/10_signal.json").exists())
  capfd.readouterr()
  gpuq("watch", "--json", "10_signal")
  row = json.loads(capfd.readouterr().out)
  assert (row["state"], row["step"], row["total"]) == ("done", 9, 9)


@pytest.mark.parametrize("passed", [True, False, "invalid"])
def test_batch_only_runs_approved_followups(host, tmp_path, capfd, passed):
  gpuq, q = host
  plan = tmp_path / "plan.json"
  (q.parent / "runs").mkdir(exist_ok=True)
  code = "import json,sys;json.dump({'passed':" + repr(passed) + "},open(sys.argv[2],'w'))"
  jobs = [
    dict(name="01_eval", argv=["-c", code, "--out", "runs/decision.json"]),
    dict(name="02_train", argv=["-c", "print('training')", "runs/decision.json"], when="runs/decision.json"),
    dict(name="03_score", argv=["-c", "print('scoring')"]),
  ]
  plan.write_text(json.dumps(jobs))
  gpuq("batch", "--commit", "HEAD", "--dry-run", str(plan))
  assert not list((q / "pending").iterdir()) and not (q.parent / "runs/decision.json").exists()
  gpuq("batch", "--commit", "HEAD", "--wandb", "test-group", str(plan))
  if passed == "invalid":
    wait(lambda: (q / "failed/02_train.json").exists())
    assert (q / "HALTED").exists() and (q / "pending/03_score.json").exists()
  else:
    wait(lambda: (q / "done/03_score.json").exists())
    for name in ("02_train", "03_score"):
      assert (q / f"logs/{name}.log").exists() is passed
      capfd.readouterr()
      gpuq("watch", name, "--json")
      assert json.loads(capfd.readouterr().out)["state"] == ("done" if passed else "skipped")
    assert json.loads((q / "done/02_train.json").read_text())["env"]["WANDB_RUN_GROUP"] == "test-group"


def test_invalid_batch_never_starts_earlier_jobs(host, tmp_path):
  gpuq, q = host
  plan = tmp_path / "batch.json"
  first = dict(name="01_eval", argv=["-c", "pass"])
  for extra in (dict(name="01_eval"), dict(when="runs/unknown"), dict(mem=99), dict(timeout=-1), dict(other=4), dict(argv=["runs/missing"])):
    plan.write_text(json.dumps([first, dict(name="02_fit", argv=["-c", "pass"]) | extra]))
    with pytest.raises(SystemExit):
      gpuq("batch", "--commit", "HEAD", str(plan))
  assert not (q / "logs/01_eval.log").exists() and not list((q / "pending").iterdir())


def test_fetch_exact_receipts_and_legacy_submit(host, tmp_path):
  gpuq, q = host
  gpuq("submit", "--commit", "HEAD", "--name", "10_legacy", "--mem-gib", "2", "--", "-c", "print('ok')")
  wait(lambda: (q / "done/10_legacy.json").exists())
  assert json.loads((q / "done/10_legacy.json").read_text())["mem_gib"] == 2
  result = q.parent / "runs/final"
  result.mkdir(parents=True, exist_ok=True)
  for filename in ("score.json", "fit.json", "weights.pt"):
    (result / filename).write_text("ok")
  dest = tmp_path / "back"
  gpuq("fetch", "runs/final", str(dest), "--only", "score.json", "--only", "fit.json")
  assert {p.name for p in (dest / "final").iterdir()} == {"fit.json", "score.json"}
  for bad in ("..", "../secret", "*.json", "--help"):
    with pytest.raises(SystemExit):
      gpuq("fetch", "runs/final", str(dest), "--only=" + bad)


def test_batch_refuses_runner_without_gate_support(host, tmp_path):
  gpuq, q = host
  plan = tmp_path / "batch.json"
  plan.write_text(json.dumps([{"name": "01_eval", "argv": ["-c", "pass"]}]))
  (q / "runner.batch").unlink()
  with pytest.raises(SystemExit, match="runner version"):
    gpuq("batch", "--commit", "HEAD", str(plan))
  assert not (q / "logs/01_eval.log").exists() and not list((q / "pending").iterdir())


def test_reboot_reconciles_then_restores_exact_checkpoint(host, capfd, monkeypatch):
  gpuq, q = host
  # The first attempt has an intact saved step but no surviving wrapper.
  gpuq("runner", "stop")
  # macOS has no Linux boot marker. Substitute just its location in the two uploaded scripts.
  if not Path("/proc/sys/kernel/random/boot_id").exists():
    marker = q / "simulated_boot_id"
    marker.write_text("new-boot")
    read = Path.read_bytes

    def uploaded(path):
      raw = read(path)
      if path.name in ("runner.py", "snapshot.py"):
        return raw.replace(b"/proc/sys/kernel/random/boot_id", os.fsencode(marker))
      return raw

    monkeypatch.setattr(Path, "read_bytes", uploaded)
  name = "01_resume"
  code = """from pathlib import Path
import os
from tiny_gpuq.progress import report
file=Path(os.environ["GPUQ_PROGRESS"]).parents[2]/"runs"/"saved"
assert file.read_text()=="step 5"
report(10,10)
print("restored",file.read_text())
"""
  gpuq("run", "--commit", "HEAD", "--name", name, "-c", code)
  from hashlib import sha256

  from tiny_gpuq.progress import report

  job = q / f"running/{name}.json"
  (q / f"pending/{name}.json").rename(job)
  (q / f"running/{name}.pid").write_text("99999999 99999999\n")
  (q / f"running/{name}.rc").write_text("143")
  directory = q / "progress"
  directory.mkdir(exist_ok=True)
  (directory / f"{name}.start").write_text(json.dumps({"boot": "old", "digest": sha256(job.read_bytes()).hexdigest()}))
  checkpoint = q.parent / "runs/saved"
  checkpoint.parent.mkdir(exist_ok=True)
  checkpoint.write_text("step 5")
  with pytest.MonkeyPatch.context() as patch:
    patch.setenv("GPUQ_PROGRESS", str(directory / f"{name}.json"))
    report(5, 10, checkpoint=checkpoint)
  gpuq("runner", "start")
  wait(lambda: (q / f"failed/{name}.json").exists())
  capfd.readouterr()
  gpuq("recover", name, "--dry-run", "--json")
  assert json.loads(capfd.readouterr().out)["recoverable"]
  assert (q / "HALTED").exists()
  gpuq("recover", name)
  wait(lambda: (q / f"done/{name}.json").exists())
  assert "restored step 5" in (q / f"logs/{name}.log").read_text()
  assert json.loads((directory / f"{name}.json").read_text())["step"] == 10
  assert "RECOVER 01_resume step=5" in (q / "queue.log").read_text()


def test_piped_batch_reads_plan_before_first_host_call(host, monkeypatch, capfd):
  import io

  import tiny_gpuq.__main__ as cli

  gpuq, q = host
  stream = io.StringIO(json.dumps([{"name": "check", "argv": ["-c", "print(1)"]}]))
  monkeypatch.setattr(sys, "stdin", stream)
  original = cli.host_home

  def home(client):
    assert stream.read() == ""
    return original(client)

  monkeypatch.setattr(cli, "host_home", home)
  capfd.readouterr()
  gpuq("batch", "--commit", "HEAD", "--dry-run", "-")
  assert json.loads(capfd.readouterr().out)[0]["name"] == "check"
  assert not list((q / "pending").iterdir())


def test_rename_cannot_break_batch_dependencies(host, tmp_path):
  gpuq, q = host
  (q / "HALTED").write_text("test")
  plan = tmp_path / "batch.json"
  plan.write_text(json.dumps([dict(name=n, argv=["-c", "pass"]) for n in ("10_first", "20_middle", "30_last")]))
  gpuq("batch", "--commit", "HEAD", str(plan))
  gpuq("cancel", "20_middle")
  paths = [q / "pending/10_first.json", q / "hold/20_middle.json", q / "pending/30_last.json"]
  original = [p.read_bytes() for p in paths]
  for p in paths:
    with pytest.raises(SystemExit, match="rename"):
      gpuq("rename", p.stem, "05_moved")
    assert [p.read_bytes() for p in paths] == original
    assert not list(q.glob("*/05_moved.json"))
  gpuq("release", "20_middle")
  gpuq("resume")
  wait(lambda: (q / "done/30_last.json").exists())


def test_rename_updates_standalone_spec_and_respects_concurrent_submission(host):
  gpuq, q = host
  (q / "HALTED").write_text("test")
  gpuq("run", "--commit", "HEAD", "--name", "10_alone", "--", "-c", "pass")
  original = json.loads((q / "pending/10_alone.json").read_text())
  lock = q / "locks/10_alone"
  lock.mkdir()
  with pytest.raises(SystemExit, match="rename"):
    gpuq("rename", "10_alone", "05_moved")
  lock.rmdir()
  gpuq("rename", "10_alone", "05_moved")
  assert json.loads((q / "pending/05_moved.json").read_text()) == dict(original, name="05_moved")


def test_help_needs_no_host(tmp_path, monkeypatch, capsys):
  monkeypatch.delenv("GPUQ_HOST", raising=False)
  monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
  for command in ("run", "submit", "test", "pip", "fetch-model"):
    with pytest.raises(SystemExit) as result:
      main([command, "--help"])
    assert result.value.code == 0
    assert "--host" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [[], {"ssh": ""}, {"ssh": False}, {"ssh": "-V"}])
def test_bad_host_does_not_fall_back_to_local_execution(tmp_path, bad):
  config = tmp_path / "host.json"
  config.write_text(json.dumps(bad))
  with pytest.raises(SystemExit, match="gpuq: "):
    main(["status", "--host", str(config)])
