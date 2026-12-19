"""Talk to the installed CLI over real MCP stdio, with a disposable local queue."""

import asyncio
import json
import subprocess
import sys

import pytest

mcp = pytest.importorskip("mcp")


def connect(tmp, *args, mode="auto"):
  params = mcp.StdioServerParameters(
    command=sys.executable,
    args=["-I", "-m", "tiny_gpuq", "mcp", "--host", str(tmp / "local.json"), *args],
    cwd=tmp,
    env={"XDG_STATE_HOME": str(tmp / "state")},
  )
  return mcp.Client(params, mode=mode, read_timeout_seconds=15)


@pytest.fixture
def queue(tmp_path):
  root = tmp_path / "host"
  (tmp_path / "local.json").write_text(json.dumps({"ssh": None, "root": str(root), "floor_gib": 0}))
  for folder in ("pending", "hold", "progress", "logs", "done"):
    (root / "gpuq" / folder).mkdir(parents=True)
  (root / "runs").mkdir()
  return root / "gpuq"


@pytest.mark.parametrize("mode", ["legacy", "2026-07-28"])
def test_read_only(tmp_path, queue, mode):
  (queue / "pending/train.json").write_text('{"env":{"TOKEN":"private"}}')
  (queue / "progress/train.json").write_text('{"step":4,"total":10,"first":1,"updated":1}')
  (queue / "logs/train.log").write_bytes(b"old\n" + b"x" * 30000 + b"\nlast\xff\n")

  async def check():
    async with connect(tmp_path, mode=mode) as client:
      tools = (await client.list_tools()).tools
      assert {t.name for t in tools} == {"gpuq_status", "gpuq_logs", "gpuq_results"}
      assert all(t.annotations.read_only_hint for t in tools)
      status = (await client.call_tool("gpuq_status", {})).structured_content
      assert (status["job"], status["state"], status["step"], status["total"]) == ("train", "pending", 4, 10)
      assert "private" not in str(status)
      for tool, args in [
        ("gpuq_cancel", {"job": "train"}),
        ("gpuq_status", {"host": "other"}),
        ("gpuq_submit", {}),
        ("gpuq_recover", {"job": "train"}),
        ("gpuq_logs", {"job": "../train"}),
        ("gpuq_logs", {"job": "train", "lines": 101}),
        ("gpuq_status", {"job": "x; touch unexpected"}),
        ("gpuq_results", {"job": "train"}),
      ]:
        assert (await client.call_tool(tool, args)).is_error
      tail = (await client.call_tool("gpuq_logs", {"job": "train", "lines": 1})).structured_content
      assert tail["text"].strip() == "last�"
      tail = (await client.call_tool("gpuq_logs", {"job": "train"})).structured_content
      assert tail["truncated"] and len(tail["text"]) <= 8192
      (queue / "logs/train.log").unlink()
      (queue / "logs/train.log").symlink_to(queue / "pending/train.json")
      assert (await client.call_tool("gpuq_logs", {"job": "train"})).is_error

  asyncio.run(check())
  assert (queue / "pending/train.json").exists()
  assert not (queue / "unexpected").exists()


def test_declared_results_only(tmp_path, queue):
  runs = queue.parent / "runs"
  result = runs / "score.json"
  (queue / "done/train.json").write_text('{"outputs":[{"rel":"runs/score.json"}]}')
  secret = queue.parent / "private.json"
  secret.write_text('{"secret":"never return this"}')

  async def check():
    async with connect(tmp_path) as client:
      result.symlink_to(secret)
      for bad in (None, b"not-json", b"[]" + b" " * 30000, b'{"value":NaN}'):
        if bad:
          result.unlink()
          result.write_bytes(bad)
        reply = await client.call_tool("gpuq_results", {"job": "train"})
        assert reply.is_error and "never return this" not in str(reply)
      result.write_text('{"accuracy":0.95}')
      reply = await client.call_tool("gpuq_results", {"job": "train"})
      assert reply.structured_content["result"] == {"accuracy": 0.95}
      result.unlink()
      result.mkdir()
      (result / "metrics.json").write_text('{"accuracy":0.97}')
      assert (await client.call_tool("gpuq_results", {"job": "train"})).structured_content["result"]["accuracy"] == 0.97
      (queue / "done/train.skipped").touch()
      assert (await client.call_tool("gpuq_results", {"job": "train"})).is_error

  asyncio.run(check())


def test_exact_control(tmp_path, queue):
  (queue / "pending/train.json").write_text("{}")
  (queue / "pending/train2.json").write_text("{}")

  async def check():
    async with connect(tmp_path, "--allow-control", "train") as client:
      tools = {t.name for t in (await client.list_tools()).tools}
      assert {"gpuq_cancel", "gpuq_recover"} <= tools and "gpuq_submit" not in tools
      for job in ("tra", "train2"):
        assert (await client.call_tool("gpuq_cancel", {"job": job})).is_error
      assert (await client.call_tool("gpuq_cancel", {"job": "train", "dry_run": True})).is_error
      assert (await client.call_tool("gpuq_recover", {"job": "train"})).is_error
      assert not (await client.call_tool("gpuq_cancel", {"job": "train"})).is_error

  asyncio.run(check())
  assert (queue / "hold/train.json").exists() and (queue / "pending/train2.json").exists()


def test_pinned_batch(tmp_path, queue, monkeypatch):
  monkeypatch.setenv("GPUQ_POLL", "0.1")
  monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
  cli = [sys.executable, "-I", "-m", "tiny_gpuq"]
  host = ["--host", str(tmp_path / "local.json")]
  git = ["git", "-c", "user.email=test@example.com", "-c", "user.name=Test", "-c", "commit.gpgsign=false"]
  subprocess.run([*git, "init", "-q"], cwd=tmp_path, check=True)
  (tmp_path / "demo.py").write_text("""import sys, pathlib
pathlib.Path(sys.argv[2]).write_text('{"passed":true}')
""")
  plan = tmp_path / "plan.json"
  plan.write_text(
    json.dumps(
      [
        {"name": "a", "argv": ["demo.py", "--out", "runs/a.json"]},
        {"name": "b", "argv": ["demo.py", "--out", "runs/b.json"], "when": "runs/a.json"},
      ]
    )
  )
  subprocess.run([*git, "add", "plan.json", "demo.py"], cwd=tmp_path, check=True)
  subprocess.run([*git, "commit", "-qm", "example"], cwd=tmp_path, check=True)
  sha = subprocess.check_output([*git, "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()
  plan.write_text("[]")
  (tmp_path / "demo.py").write_text("raise SystemExit(1)")
  subprocess.run([*git, "commit", "-qam", "changed"], cwd=tmp_path, check=True)
  bad = subprocess.run([*cli, "mcp", *host, "--allow-plan", "HEAD:plan.json"], cwd=tmp_path, capture_output=True, timeout=10)
  assert bad.returncode and b"full commit" in bad.stderr

  async def check():
    async with connect(tmp_path, "--allow-plan", f"{sha}:plan.json") as client:
      tools = {t.name for t in (await client.list_tools()).tools}
      assert "gpuq_cancel" not in tools and "gpuq_recover" not in tools
      assert (await client.call_tool("gpuq_submit", {"argv": ["other.py"]})).is_error
      reply = await client.call_tool("gpuq_submit", {})
      assert reply.structured_content == {"queued": ["a", "b"], "commit": sha}
      assert (await client.call_tool("gpuq_submit", {})).is_error
      async with asyncio.timeout(25):
        while (await client.call_tool("gpuq_status", {"job": "b"})).structured_content["state"] != "done":
          await asyncio.sleep(0.25)
      assert (await client.call_tool("gpuq_results", {"job": "b"})).structured_content == {"result": {"passed": True}}

  subprocess.run([*cli, "setup", *host], check=True)
  try:
    asyncio.run(check())
  finally:
    subprocess.run([*cli, "runner", *host, "stop"], check=True)
