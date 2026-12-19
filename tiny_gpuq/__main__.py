"""Queue Python jobs from your Git repository on a workstation over SSH."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import posixpath
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import IO, Any

from tiny_gpuq.contract import NAME, Job
from tiny_gpuq.recipes import RECIPES, Recipe, resolve

HERE = Path(__file__).resolve().parent
SECRET = re.compile(r"[A-Z_][A-Z0-9_]*")  # an environment variable's name
QUEUE = ("pending", "running", "done", "failed", "hold", "logs", "plans", "locks", "secrets")
SSH = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30"]  # never prompt, never hang on a dead link
TOOLS = ("ls", "find", "cat", "head", "tail", "wc", "grep", "jq", "du", "stat")  # none writes; find's actions are refused
WRITES = re.compile(r"-(delete|exec|execdir|ok|okdir|fprint0?|fprintf|fls)")
DEFAULTS: dict[str, Any] = {"root": "~/.local/share/tiny-gpuq", "floor_gib": 4, "cap_gib": 1e9, "areas": ["runs", "data", "uploads"], "env": {}}


def hosts() -> Path:
  return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "tiny-gpuq" / "hosts"


def project() -> Path:
  proc = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
  if proc.returncode:
    raise SystemExit("gpuq: run this command inside the Git repository containing your job")
  return Path(proc.stdout.rstrip("\n"))


def revision(ref: str) -> str:
  rev = subprocess.run(["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"], cwd=project(), capture_output=True, text=True)
  if rev.returncode:
    raise SystemExit(f"gpuq: no commit {ref!r} in the current repository")
  return rev.stdout.strip()


def quote(path: str) -> str:
  """A host path for a script, `~` expanded on the host."""
  if path == "~" or path.startswith("~/"):
    return '"$HOME"' + (f"/{shlex.quote(path[2:])}" if path[2:] else "")
  return shlex.quote(path)


def note(word: str) -> str:
  return f'echo "$(date +%FT%T%z) {word}" >> queue.log'


def checked(name: str) -> str:
  if not NAME.fullmatch(name):
    raise SystemExit(f"gpuq: job names are letters, digits, '.', '_' and '-': {name!r}")
  return name


def claim(name: str, related: str | None = None) -> str:
  """Script lines that hold NAME until the script exits (mkdir is atomic), or fail when a job has it in any queue folder."""
  # Serialize publishing a child with renaming its predecessor, including
  # the gap between the first two submissions of a batch.
  link = ""
  if related:
    related = checked(related)
    link = (
      f"mkdir locks/{related} || exit 1\ntrap 'rmdir locks/{related} locks/{name}' EXIT\n"
      f"test -e pending/{related}.json || test -e running/{related}.json || test -e hold/{related}.json || "
      f"test -e done/{related}.json || test -e failed/{related}.json || "
      f"{{ echo 'gpuq: missing related job {related}' >&2; exit 1; }}\n"
    )
  return (
    f"mkdir -p locks && mkdir locks/{name} 2>/dev/null || {{ echo 'gpuq: another gpuq command is taking the name {name} "
    f"(or one died doing so: then rmdir gpuq/locks/{name})' >&2; exit 1; }}\ntrap 'rmdir locks/{name}' EXIT\n{link}"
    f"for d in pending running hold done failed; do if [ -e $d/{name}.json ]; then echo 'gpuq: job {name} exists in '$d/ >&2; exit 1; fi; done"
  )


def env_name(name: str) -> str:
  if not SECRET.fullmatch(name):
    raise SystemExit(f"gpuq: a secret is named like an environment variable (A-Z, 0-9, _): {name!r}")
  return name


def put(path: str) -> str:
  """A script that writes its stdin to `path` (a quoted host path) at once: a reader sees the old file or the whole new one."""
  return f"cat > {path}.$$.tmp && mv {path}.$$.tmp {path} || {{ rm -f {path}.$$.tmp; exit 1; }}"


class TransportError(SystemExit):
  """A disconnected SSH session. Only read-only operations may be retried."""


class Host:
  quiet = False  # reserve stdout for a protocol client

  def __init__(self, name: str, show: bool) -> None:
    explicit = name.endswith(".json")
    file = Path(name) if explicit else hosts() / f"{checked(name)}.json"
    try:
      settings = json.loads(file.read_text()) if explicit or file.exists() else {}
    except (OSError, ValueError) as exc:
      raise SystemExit(f"gpuq: cannot read host settings: {exc}") from exc
    if not isinstance(settings, dict):
      raise SystemExit("gpuq: expected a JSON object for host settings")
    if explicit and "ssh" not in settings:
      raise SystemExit("gpuq: host JSON needs ssh (an alias, or null for local execution)")
    self.config: dict[str, Any] = DEFAULTS | {"ssh": name} | settings
    if "poll_s" in settings and (type(settings["poll_s"]) is not int or not 1 <= settings["poll_s"] <= 3600):
      raise SystemExit("gpuq: poll_s must be an integer from 1 to 3600 seconds")
    alias = self.config["ssh"]
    if alias is not None and (not isinstance(alias, str) or not alias or alias.startswith("-") or any(c.isspace() for c in alias)):
      raise SystemExit("gpuq: ssh must be an alias or null for local execution")
    self.config.setdefault("venv", self.config["root"] + "/venv")
    self.show, self.root = show, self.config["root"]
    self.q = quote(self.root + "/gpuq")

  @classmethod
  def local(cls, root: str | Path) -> Host:
    """The host this process runs on, its gpuq root at ROOT/gpuq: for a caller already on the host."""
    host = cls.__new__(cls)
    host.config, host.show, host.root = DEFAULTS | {"ssh": None, "root": str(root)}, False, str(root)
    host.config["venv"] = host.root + "/venv"
    host.q = quote(host.root + "/gpuq")
    return host

  def run(
    self,
    script: str,
    stdin: bytes | IO[bytes] | None = None,
    stdout: IO[bytes] | None = None,
    what: str = "",
    capture: bool = False,
    tty: bool = False,
  ) -> str:
    """Run one script on the host (`ssh: null` runs it here); what it printed when captured. A failure exits. `tty` lets Ctrl-C reach it."""
    where = self.config["ssh"] or "local"
    if self.show:
      print(f"[{where}]$ {script}")
      return ""
    log = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "gpuq/commands.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as stream:
      stream.write(f"{datetime.now().astimezone().isoformat(timespec='seconds')} [{where}] {script}\n")
    argv = ["ssh", *SSH, *(["-t"] if tty else []), where, "bash -c " + shlex.quote(script)] if self.config["ssh"] else ["bash", "-c", script]
    # Never let a noninteractive SSH probe drain the caller’s input stream.
    feed: dict[str, Any] = {"input": stdin} if isinstance(stdin, bytes) else {"stdin": stdin if tty or stdin is not None else subprocess.DEVNULL}
    if self.quiet and stdout is None:
      stdout = subprocess.DEVNULL
    result = subprocess.run(argv, **feed, stdout=subprocess.PIPE if capture else stdout)
    if result.returncode == 255 and self.config["ssh"]:
      raise TransportError(f"gpuq: ssh to {where} failed (exit 255): the connection or login failed, not the command")
    if result.returncode:
      raise SystemExit(f"gpuq: {what or 'command'} failed on {where} (exit {result.returncode})")
    return result.stdout.decode() if capture else ""


def default_host() -> str:
  """GPUQ_HOST, else the one host ~/.config/tiny-gpuq/hosts/ describes."""
  if name := os.environ.get("GPUQ_HOST"):
    return name
  names = sorted(p.stem for p in hosts().glob("*.json"))
  if len(names) != 1:
    raise SystemExit(f"gpuq: name the host with --host or GPUQ_HOST; ~/.config/tiny-gpuq/hosts/ has {', '.join(names) or 'none'}")
  return names[0]


def dirty(repo: Path) -> list[str]:
  """Tracked files changed against HEAD: a job runs the commit, so it would not see them."""
  out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo, capture_output=True, text=True, check=True).stdout
  return [line[3:] for line in out.splitlines()]


def job_name(slug: str, now: datetime) -> str:
  """MMDD-HHMMSS.mmm_slug: the queue runs in name order, so jobs run in the order they were sent."""
  words = re.sub(r"[^a-z0-9]+", "_", Path(slug).stem.lower() if "/" in slug or slug.endswith(".py") else slug.lower()).strip("_")
  return f"{now:%m%d-%H%M%S}.{now.microsecond // 1000:03d}_{words[:40] or 'job'}"


def job_env(host_env: Mapping[str, str], recipe: Recipe, root: str, wandb: str | None, hf: str | None, extra: Sequence[str]) -> dict[str, str]:
  """The host's env, HF_HOME under the root, offline unless the recipe goes online, then --wandb, --hf and --env."""
  pairs = dict(e.split("=", 1) for e in extra if e.find("=") > 0)
  if len(pairs) != len(extra):  # last-wins would shadow a repeated key without a word
    raise SystemExit(f"gpuq: --env is KEY=VALUE, no key given twice: {list(extra)}")
  env = {**host_env, "HF_HUB_OFFLINE": "0" if recipe.online else host_env.get("HF_HUB_OFFLINE", "1")}
  if hf or "HF_HOME" in env:
    env["HF_HOME"] = f"{root}/{hf or env['HF_HOME']}"
  if wandb:
    env |= {"WANDB_RUN_GROUP": wandb}
  return env | pairs


def code(host: Host, commit: str) -> str:
  """Stage a Git commit under ROOT/code by its full object ID and return that ID."""
  sha = revision(commit)
  codes, folder = quote(f"{host.root}/code"), quote(f"{host.root}/code/{sha}")
  if host.run(f"if [ -d {folder} ]; then echo present; fi", capture=True).strip() != "present":
    archive = None if host.show else subprocess.Popen(["git", "archive", sha], cwd=project(), stdout=subprocess.PIPE)
    # a temp folder of its own; when another submit published the commit meanwhile, mv fails or puts this one inside it
    unpack = f'mkdir -p {codes} && p=$(mktemp -d {codes}/.{sha}.XXXXXX) && trap \'rm -rf "$p"\' EXIT && tar -x -C "$p" && '
    unpack += f'{{ mv "$p" {folder} 2>/dev/null; [ -d {folder} ]; }} && rm -rf {folder}/"${{p##*/}}"'
    host.run(unpack, archive.stdout if archive else None, what="code upload")
    if archive and archive.wait():
      raise SystemExit(f"gpuq: git archive {sha} failed")
  return sha


def job_args(argv: list[str], recipes: Sequence[str], parsers: Sequence[argparse.ArgumentParser]) -> list[str]:
  """argv with `--` where a recipe command's gpuq flags end, so the job's own flags (`--adapter`) reach the job untouched."""
  if not argv or argv[0] not in recipes:
    return argv
  takes = {o: a.nargs != 0 for p in parsers for a in p._actions for o in a.option_strings}

  def past_flags(i: int) -> int:
    while i < len(argv) and (flag := argv[i].partition("=")) and flag[0] in takes:
      i += 1 if flag[1] else 1 + takes[flag[0]]
    return i

  i = past_flags(1)
  return argv if argv[i : i + 1] in (["--"], ["--help"], ["-h"]) else [*argv[:i], "--", *argv[i:]]


def slug(recipe: str, given: Sequence[str]) -> str:
  """What a job's default name calls it: the script or module `run` runs, else the recipe."""
  if recipe != "run" or not given:
    return recipe
  return {"-c": "code", "-m": given[1] if len(given) > 1 else "module"}.get(given[0], given[0])


def host_home(host: Host) -> str:
  """The host root as the host spells it, absolute: a job reads `--out=PATH` and plans as they are, with no `~` expanded."""
  return host.run(f"cd {quote(host.root)} && pwd -P", capture=True, what="root").strip() or host.root


def build_job(host: Host, recipe: str, args: argparse.Namespace, *, home: str | None = None) -> Job:
  """The Job a recipe command describes, with every default filled in and every problem it can see here refused at once."""
  cook = RECIPES[recipe]
  given = list(args.argv[1:] if args.argv[:1] == ["--"] else args.argv) or list(cook.fixed)
  if args.commit is None and (changed := dirty(project())):
    raise SystemExit(f"gpuq: a job runs HEAD, which lacks your changes to {', '.join(changed)}: commit them, or name --commit")
  sha = revision(args.commit or "HEAD")
  for local in args.upload:
    data = Path(local).read_bytes()
    given.append(f"uploads/{hashlib.sha256(data).hexdigest()}{Path(local).suffix}")
  home = home or host_home(host)
  try:
    argv, inputs, outputs = resolve(given, cook, host.config["areas"], home)
  except ValueError as error:
    raise SystemExit(f"gpuq: {error}") from None
  mem = args.mem if args.mem is not None else host.config["cap_gib"] if cook.mem_gib is None else cook.mem_gib
  env = job_env(host.config["env"], cook, home, args.wandb, args.hf, args.env)
  name, python = args.name or job_name(slug(recipe, given), datetime.now()), host.config["venv"] + "/bin/python"
  timeout = cook.timeout_s if args.timeout is None else args.timeout
  job = Job(name, recipe, sha, python, (*cook.module, *argv), inputs, outputs, env, mem, timeout)
  if problems := job.problems(host.config["cap_gib"], RECIPES):
    raise SystemExit("gpuq: " + "\ngpuq: ".join(problems))
  return job


def host_problems(host: Host, job: Job, resumes: bool) -> list[str]:
  """What the host says against the job, in one round trip: inputs missing, outputs present, its name taken."""

  def say(path: str, test: str, text: str) -> str:  # every path quoted, in the test and in the message: a path is data, never shell
    return f"[ -e {quote(host.root + '/' + path)} ] {test} echo {shlex.quote(text)}"

  checks = [say(p.rel, "||", f"input {p.rel} does not exist") for p in job.inputs if not p.rel.startswith("uploads/")]
  if not resumes:
    checks += [say(p.rel, "&&", f"output {p.rel} exists (a new run writes a new folder)") for p in job.outputs]
  checks.append(f'for d in pending running hold done failed; do [ -e {host.q}/$d/{job.name}.json ] && echo "job {job.name} exists in $d/"; done')
  return host.run("\n".join([*checks, "true"]), capture=True, what="check").splitlines()


def enqueue(host: Host, job: Job, uploads: Sequence[str] = ()) -> None:
  """Queue a built job once the host has nothing against it: code, uploads and plan first, then the recipe's own check."""
  cook = RECIPES[job.recipe]
  if problems := host_problems(host, job, cook.resumes):
    raise SystemExit("gpuq: " + "\ngpuq: ".join(problems))
  code(host, job.commit)
  for local in uploads:
    data = Path(local).read_bytes()
    target = quote(f"{host.root}/uploads/{hashlib.sha256(data).hexdigest()}{Path(local).suffix}")
    host.run(f"mkdir -p {quote(host.root + '/uploads')} && {put(target)}", data, what="upload")
  queue(host, job)


def queue(host: Host, job: Job) -> None:
  """Write pending/NAME.json."""
  if problems := job.problems(host.config["cap_gib"], RECIPES):
    raise SystemExit("gpuq: " + "\ngpuq: ".join(problems))
  name, sha = job.name, job.commit
  script = f"cd {host.q} || exit 1\n{claim(name, job.after)}\n{put(f'pending/{name}.json')}\n{note(f'SUBMIT {name} commit={sha}')}"
  host.run(script, job.to_json().encode(), what="submit")
  if not host.quiet:
    print(f"queued {name} at {sha}")


def delete(host: Host, args: argparse.Namespace) -> None:
  """Send the installed helper independently of the caller's repository."""
  helper = (HERE / "delete.py").read_bytes()
  sha = hashlib.sha256(helper).hexdigest()
  folder = quote(f"{host.root}/code/{sha}")
  host.run(f"mkdir -p {folder} && {put(folder + '/delete.py')}", helper, what="upload delete helper")
  spec = {"paths": args.paths, "recursive": args.recursive, "dry_run": args.dry_run, "venv": host.config["venv"]}
  script = f"{host.root}/code/{sha}/delete.py"
  now = spec | {"dry_run": True} if args.queue else spec
  host.run(f"exec nice -n 10 python3 -I {quote(script)} {quote(host.root)}", json.dumps(now).encode(), what="delete")
  if args.queue and not args.dry_run:
    queue(host, Job(checked(args.queue), "delete", sha, "python3", ("-I", script, host.root, "--job", args.queue), (), (), {}, 0.0, 0, spec))


def secret(host: Host, action: str, name: str) -> None:
  """Set once (from stdin, or a prompt on a terminal), show, list or remove a secret on the host: ROOT/gpuq/secrets/NAME,
  mode 600, which every job then gets as environment variable NAME. The value travels on ssh's stdin and stdout, never in a
  script, so neither commands.log nor the host's process list sees it. `show` writes it with no newline, for a pipe."""
  folder = f"mkdir -p {host.q}/secrets && chmod 700 {host.q}/secrets && cd {host.q}/secrets || exit 1"
  if action == "list":
    host.run(f'{folder}\nfor f in *; do [ -e "$f" ] && echo "$f  $(date -r "$f" +%F)"; done; true', what="secret list")
    return
  name = env_name(name)
  if action == "rm":
    host.run(f"{folder}\nrm {name} && cd .. && {note(f'SECRET rm {name}')}", what="secret rm")
    return
  if action == "show":
    host.run(f"{folder}\ncat {name}", stdout=sys.stdout.buffer, what="secret show")
    return
  value = getpass.getpass(f"{name}: ") if sys.stdin.isatty() else sys.stdin.read().removesuffix("\n")  # only the line's own newline
  if not value:
    raise SystemExit(f"gpuq: secret {name} is empty")
  host.run(f"{folder}\numask 077\n{put(name)}\ncd .. && {note(f'SECRET set {name}')}", value.encode(), what="secret set")
  print(f"secret {name} set")


def venv(host: Host) -> None:
  """Create an empty environment or use the configured interpreter."""
  path = quote(host.config["venv"])
  host.run(f'if [ -x {path}/bin/python ]; then echo "venv present"; else python3 -m venv {path}; fi', what="venv")


def inspect(host: Host, argv: list[str]) -> None:
  """`cd ROOT && TOOL ARGS...` with every argument quoted, so no shell reads it, and none naming a path outside ROOT."""
  if not argv or argv[0] not in TOOLS:
    raise SystemExit(f"gpuq: inspect runs one of {', '.join(TOOLS)}, not {argv[:1]}")
  for a in argv[1:]:
    option = a.lstrip("-").split("=", 1)[0] if a.startswith("-") else ""
    indirect = argv[0] in ("find", "wc", "du") and bool(option) and "files0-from".startswith(option)
    outside = a.startswith("/") and a != "/proc/meminfo" or "../" in a or a == ".." or a.endswith("/..") or a.startswith("-") and "/" in a
    if outside or indirect or re.match(r"\d*[<>|;&]", a) or argv[0] == "find" and WRITES.fullmatch(a):
      raise SystemExit(f"gpuq: inspect refuses {a!r}: no shell operators, find actions or paths outside {host.root} (give paths relative to it)")
  host.run(f"cd {quote(host.root)} && {shlex.join(argv)}", what="inspect")


def move(host: Host, name: str, sources: tuple[str, ...], target: str, word: str, new: str = "") -> None:
  """Move a job between queue folders (a rename when `target` is empty)."""
  name, new = checked(name), checked(new or name)
  if new != name:
    script_text = f"cd {host.q} || exit 1\n{claim(new, name)}\npython3 -I - {name} {new} && {note(f'RENAME {name} as {new}')}"
    host.run(script_text, (HERE / "rename.py").read_bytes(), what="rename")
    return
  script = [f"cd {host.q} || exit 1"]
  for source in sources:
    move = f"mv {source}/{name}.json {target or source}/{name}.json && {note(f'{word} {name}')}"
    script.append(f"if [ -e {source}/{name}.json ]; then {move}; exit $?; fi")
  if word == "CANCEL":  # not pending: TERM the running job's process group, once NAME.pid's wrapper pid shows the job's wrapper
    mine = f'ps -ww -o args= -p "$pid" | grep -qF "running/{name}.rc " || {{ echo "gpuq: pid $pid is not {name}" >&2; exit 1; }}'
    kill = f'read -r pid job < running/{name}.pid && {{ {mine}; }} && kill -TERM -- -"$job" && {note(f"CANCEL {name} pid=$pid")}'
    script.append(f"if [ -e running/{name}.pid ]; then {kill}; exit $?; fi")
  running = " (nor running with a pid: it may be starting)" if word == "CANCEL" else ""
  script.append(f"echo 'gpuq: no job {name} in {' or '.join(sources)}/{running}' >&2; exit 1")
  host.run("\n".join(script), what=word.lower())


UP = 'pid=$(cat runner.pid 2>/dev/null) && ps -ww -o args= -p "$pid" | grep -q "runner[.]py"'
RUNNER = f"up=1; if {UP}; then echo \"runner   pid $pid\"; else up=; echo 'runner   STOPPED'; fi"
STATUS = (
  f"cd @Q || exit 1\n{RUNNER}\n[ -e HALTED ] && sed 's/^/HALTED   /' HALTED\n"
  + r"""for f in running/*.json; do
  [ -e "$f" ] || continue; n=$(basename "${f%.*}"); p=$(cut -d' ' -f1 "running/$n.pid" 2>/dev/null)
  echo "running  $n  pid ${p:-?}  elapsed $(ps -o etime= -p "${p:-0}" 2>/dev/null | tr -d ' ')"
  tail -n 5 "logs/$n.log" 2>/dev/null | cut -c1-200 | sed 's/^/    /'
done
LC_ALL=C ls pending | grep -E '^[^.].*[.]json$' | sed 's/^/pending  /'
LC_ALL=C ls hold | sed 's/^/held     /'
for d in failed done; do ls -t $d | grep -E '[.]json$' | head -n 3 | while read -r f; do printf '%-8s %s\n' $d "${f%.json}"; done; done
tail -n 8 queue.log 2>/dev/null | sed 's/^/log      /'
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/gpu      /'
awk '/MemAvailable/ {printf "host     %.1f GiB available\n", $2 / 1048576}' /proc/meminfo 2>/dev/null
n=$(LC_ALL=C ls pending | grep -cE '^[^.].*[.]json$')
if [ -z "$up" ] && [ "$n" -gt 0 ]; then echo "RUNNER STOPPED: $n job(s) pending and nothing runs them (gpuq runner start)"; fi; true"""
)


def reference(host: Host, ref: str | None) -> str:
  """The job `ref` names: its exact name, else the one job whose name contains it; without one, the last job sent."""
  if host.show:
    return checked(ref or "LAST")
  last = "grep ' SUBMIT ' queue.log 2>/dev/null | tail -n 1 | cut -d' ' -f3"
  listing = f'cd {host.q} || exit 1\necho "$({last})"\nfor d in pending running hold done failed; do ls $d; done\ntrue'
  last, *files = host.run(listing, capture=True, what="names").split("\n")
  names = [f.removesuffix(".json") for f in files if f.endswith(".json")]  # running/ also holds a job's .pid and .rc
  matches = [last] if ref is None else [ref] if ref in names else sorted({n for n in names if n and ref in n})
  if len(matches) != 1 or not matches[0]:
    raise SystemExit(f"gpuq: {ref!r} names {len(matches)} jobs" + "".join(f"\n  {n}" for n in matches) if ref else "gpuq: no job has run yet")
  return checked(matches[0])


def wait(host: Host, name: str, timeout: int) -> None:
  """Poll on the host until NAME leaves pending/ and running/ (or --timeout passes): exit 0 in done/, nonzero otherwise."""
  limit = check = ""
  if timeout > 0:
    limit = f"end=$((SECONDS + {timeout}))\n"
    check = f'[ $SECONDS -ge $end ] && {{ echo "gpuq: {name} is still queued or running after {timeout}s (gpuq status)" >&2; exit 1; }}; '
  script = f"""cd {host.q} || exit 1
{limit}while [ -e pending/{name}.json ] || [ -e running/{name}.json ]; do {check}sleep ${{GPUQ_POLL:-10}}; done
if [ -e done/{name}.json ]; then echo '{name} done'; exit 0; fi
if [ -e failed/{name}.json ]; then echo 'gpuq: {name} failed (gpuq logs {name})' >&2; exit 1; fi
echo 'gpuq: no job {name} waiting, running or ended (held, or never queued)' >&2; exit 1"""
  host.run(script, what="wait")


def show(host: Host, name: str) -> None:
  """A job's JSON wherever it is, and the plan file its argv names."""
  script = f"""cd {host.q} || exit 1
for d in pending running hold done failed; do
  f=$d/{name}.json
  if [ -e $f ]; then
    echo "# $f"; cat $f; echo
    p=$(grep -o 'plans/[0-9a-f]*[.]json' $f | head -n 1)
    if [ -n "$p" ]; then echo "# $p"; cat $p; echo; fi
    exit 0
  fi
done
echo 'gpuq: no job {name}' >&2; exit 1"""
  host.run(script, what="show")


def fetch(host: Host, path: str, dest: Path, excludes: Sequence[str] = (), only: Sequence[str] = ()) -> None:
  """Copy a host file or folder (relative to the host root) into `dest`."""
  source = path if path.split("/")[0] in ("", "~") else f"{host.root}/{path}"
  parent, base = posixpath.split(source.rstrip("/"))
  if only and (not base or base in (".", "..") or excludes or any(not NAME.fullmatch(name) for name in only)):
    raise SystemExit("gpuq: --only requires simple basenames and cannot be combined with --exclude")
  members = shlex.join([f"{base}/{name}" for name in only] or [base])
  if only:
    files = " && ".join(f"[ -f {quote(source.rstrip('/') + '/' + name)} ]" for name in only)
    host.run(files, what="check selected files")
  dest.mkdir(parents=True, exist_ok=True)
  untar = None if host.show else subprocess.Popen(["tar", "-x", "-C", str(dest)], stdin=subprocess.PIPE)
  leave = "".join(f" --exclude={shlex.quote(p)}" for p in excludes)
  try:
    host.run(f"tar -c -C {quote(parent)}{leave} -f - -- {members}", stdout=untar.stdin if untar else None, what="fetch")
  finally:  # a failed fetch ends the local tar too
    if untar and untar.stdin:
      untar.stdin.close()
  if untar and untar.wait():
    raise SystemExit("gpuq: unpacking the fetched files failed")


def follow(host: Host, job: Job) -> None:
  """Print the job's log as it grows until it ends, fetch what it wrote to ./back/, and exit 1 unless it is in done/."""
  name, log = job.name, f"logs/{job.name}.log"
  show = f'[ -e {log} ] && s=$(wc -c < {log}) && [ "$s" -gt "$o" ] && tail -c +$((o + 1)) {log} | head -c $((s - o)) && o=$s'
  script = f"""cd {host.q} || exit 1
o=0
while [ -e pending/{name}.json ] || [ -e running/{name}.json ]; do {show}; sleep ${{GPUQ_POLL:-10}}; done
{show}; [ -e done/{name}.json ]"""
  try:
    host.run(script, what="follow")
    failed = ""
  except SystemExit as error:
    failed = f"{error}: {name} did not end in done/ (gpuq logs {name})"
  for out in (o for o in job.outputs if o.rel.startswith("runs/")):  # a run's results, never a shared layer like data/normalized
    with suppress(SystemExit):  # a job that failed may not have written it
      fetch(host, out.rel, Path("back") / posixpath.dirname(out.rel))
  if failed:
    print(failed, file=sys.stderr)
    raise SystemExit(1)


def runner(host: Host, action: str) -> None:
  if action == "start":
    poll = f"GPUQ_POLL={host.config['poll_s']} " if "poll_s" in host.config else ""
    script = [
      f"mkdir -p {' '.join(f'{host.q}/{d}' for d in QUEUE)} && cd {host.q} || exit 1",
      f"if {UP}; then echo runner already running, pid $pid; exit 0; fi",
      put("runner.py"),
      f"({poll}nohup python3 runner.py {quote(host.root)} {host.config['floor_gib']} >> runner.log 2>&1 < /dev/null &)",
      f"for i in $(seq 20); do {UP} && break; sleep 0.5; done; {UP} && echo runner started, pid $pid",
    ]
    contract = f"mkdir -p {host.q} && cd {host.q} && {put('contract.py')}"  # the runner imports it; a running one has it loaded
    runtime = f"{host.q}/runtime/tiny_gpuq"
    host.run(f"mkdir -p {runtime} && {put(runtime + '/progress.py')}", (HERE / "progress.py").read_bytes(), what="progress helper")
    host.run(contract, (HERE / "contract.py").read_bytes(), what="runner start")
    host.run("\n".join(script), (HERE / "runner.py").read_bytes(), what="runner start")
  elif action == "stop":
    stop = f'kill "$pid" && rm runner.pid && {note("RUNNER stop pid=$pid")}'
    host.run(f"cd {host.q} && if {UP}; then {stop}; else echo runner not running; fi", what="runner stop")
  else:
    host.run(f"cd {host.q} && {RUNNER}\ntail -n 5 runner.log 2>/dev/null; true", what="runner status")


def probe(host: Host, script: str, *args: str) -> dict[str, Any]:
  command = f"cd {host.q} && python3 -I - {shlex.join(args)}"
  raw = host.run(command, (HERE / script).read_bytes(), capture=True, what=args[0])
  if host.quiet and len(raw) > 65536:
    raise ValueError("oversized tool response")
  return {} if host.show else json.loads(raw)


def observe(host: Host, args: argparse.Namespace) -> None:
  watching = args.command == "watch"
  action = "watch" if watching else "check" if args.dry_run else "apply"
  name = checked(args.name) if args.name else ""
  follow = watching and args.follow
  if follow and (args.interval <= 0 or args.timeout < 0):
    raise SystemExit("gpuq: require positive interval and nonnegative timeout")
  start = time.monotonic()
  while True:
    elapsed = time.monotonic() - start
    if follow and args.timeout and elapsed >= args.timeout:
      raise SystemExit("gpuq: watch timed out")
    try:
      info = probe(host, "snapshot.py", action, name)
      if host.show:
        return
    except TransportError:
      if not follow:
        raise
      print("gpuq: disconnected, retrying watch", file=sys.stderr)
    else:
      print(json.dumps(info, separators=(",", ":")) if args.json else " ".join(f"{k}={v}" for k, v in info.items() if v is not None), flush=True)
      if not follow:
        return
      if not name and info["job"]:
        name = checked(info["job"])
      if info["state"] in ("done", "skipped", "idle"):
        return
      if info["state"] not in ("pending", "running") or info["halt"] or not info["runner"]:
        raise SystemExit(1)
    time.sleep(min(args.interval, args.timeout - elapsed) if args.timeout else args.interval)


def main(argv: list[str] | None = None) -> None:
  common = argparse.ArgumentParser(add_help=False)
  common.add_argument(
    "--host",
    help="an ssh alias (settings from ~/.config/tiny-gpuq/hosts/ALIAS.json if present) or a host .json; default GPUQ_HOST, else the one host file",
  )
  common.add_argument("--print", dest="show", action="store_true", help="print the host commands instead of running them")
  parser = argparse.ArgumentParser(prog="gpuq", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  commands = parser.add_subparsers(dest="command", required=True)
  mcp = commands.add_parser("mcp", help="serve one queue over stdio (optional MCP extra, read-only by default)")
  mcp.add_argument("--host", required=True, help="fixed SSH alias or host .json")
  mcp.add_argument("--allow-plan", metavar="COMMIT:PATH", help="allow submission of one batch plan at a full Git commit in this repository")
  mcp.add_argument(
    "--allow-control", action="append", default=[], metavar="JOB", help="allow cancel and recovery for this exact name (repeatable)"
  )
  watch = commands.add_parser("watch", parents=[common], help="one compact queue and GPU snapshot, optionally follow with reconnect")
  watch.add_argument("name", nargs="?", help="exact name, default running or first pending")
  watch.add_argument("--json", action="store_true")
  watch.add_argument("--follow", "-f", action="store_true")
  watch.add_argument("--interval", type=int, default=30)
  watch.add_argument("--timeout", type=int, default=0)
  recover = commands.add_parser("recover", parents=[common], help="verify an interrupted job and retry from its declared checkpoint")
  recover.add_argument("name", help="exact name of the failed job")
  recover.add_argument("--json", action="store_true")
  recover.add_argument("--dry-run", action="store_true")
  commands.add_parser("status", parents=[common], help="runner, running job and its log tail, pending, held, recent ends, GPU and memory")
  commands.add_parser("resume", parents=[common], help="start the queue again after a failed job halted it")
  flags = argparse.ArgumentParser(add_help=False)  # every recipe's: gpuq's own flags come before the job's arguments
  flags.add_argument("--name", help="default MMDD-HHMMSS.mmm_<script>: the queue runs in name order")
  flags.add_argument("--commit", help="default HEAD, refused while tracked files have changes it lacks")
  flags.add_argument("--mem", "--mem-gib", type=float, help="GiB the job needs beyond the host floor before it starts (default: the recipe's)")
  flags.add_argument("--timeout", type=int, metavar="SECONDS", help="stop the job after it, TERM then KILL, and fail it (default: the recipe's)")
  flags.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
  flags.add_argument("--wandb", metavar="GROUP", help="log to W&B under GROUP")
  flags.add_argument("--hf", metavar="DIR", help="HF_HOME, a host path (default: the host's)")
  flags.add_argument(
    "--follow", action="store_true", help="print the job's log until it ends, fetch its outputs to ./back/, exit 1 if it failed"
  )
  flags.add_argument("--upload", action="append", default=[], metavar="FILE", help="send a local file; the job gets uploads/SHA256.EXT")
  batch = commands.add_parser("batch", parents=[common, flags], help="submit ordered run jobs with shared defaults and boolean result gates")
  batch.add_argument("plan", type=Path, help="JSON file or - for stdin")
  batch.add_argument("--dry-run", action="store_true")
  helps = {
    "run": "SCRIPT.py | -m MODULE | -c CODE, then its arguments",
    "test": "pytest [ARGS] (default: the fast suite)",
    "pip": "pip ARGS in the host's venv (online)",
    "fetch-model": "REPO: download a Hugging Face repo into HF_HOME (online)",
  }
  for recipe, text in helps.items():
    commands.add_parser(recipe, aliases=["submit"] if recipe == "run" else [], parents=[common, flags], help=text).add_argument(
      "argv", nargs=argparse.REMAINDER
    )
  waiting = commands.add_parser("wait", parents=[common], help="block until the job ends: exit 0 if it is in done/, nonzero if in failed/")
  waiting.add_argument("name", nargs="?", help="any unique part of its name (default: the last job)")
  waiting.add_argument(
    "--timeout", type=int, default=0, metavar="SECONDS", help="give up, nonzero, if the job is still queued or running after it"
  )
  commands.add_parser("show", parents=[common], help="the job's JSON and its plan").add_argument("name", nargs="?")
  logs = commands.add_parser("logs", parents=[common], help="the tail of a job's log")
  logs.add_argument("name", nargs="?")
  logs.add_argument("-n", type=int, default=50)
  logs.add_argument("-f", dest="follow", action="store_true")
  for verb, text in (("cancel", "pending -> hold; running -> TERM its process group"), ("release", "hold or failed -> pending")):
    commands.add_parser(verb, parents=[common], help=text).add_argument("name", help="any unique part of its name")
  rename = commands.add_parser("rename", parents=[common], help="rename a standalone pending or held job, which reorders the queue")
  rename.add_argument("name")
  rename.add_argument("new")
  fetching = commands.add_parser("fetch", parents=[common], help="copy a host file or folder (relative to the host root) here")
  fetching.add_argument("path")
  fetching.add_argument("dest", nargs="?", default=".", type=Path)
  fetching.add_argument("--only", action="append", default=[], metavar="BASENAME", help="fetch only this entry from the folder (repeatable)")
  fetching.add_argument("--exclude", action="append", default=[], help="a tar pattern to leave out, e.g. '*.pt'")
  rm = commands.add_parser("delete", parents=[common], fromfile_prefix_chars="@", help="delete files under the host root (folders with -r)")
  rm.add_argument("paths", nargs="+", help="relative to the host root, or @FILE with one path per line")
  rm.add_argument("-r", "--recursive", action="store_true", help="also delete folders, with everything in them")
  rm.add_argument("-n", "--dry-run", action="store_true", help="only list what would be deleted")
  rm.add_argument("--queue", metavar="NAME", help="check now, delete as job NAME when the queue reaches it")
  keys = commands.add_parser(
    "secret", parents=[common], help="set once (stdin or a prompt), show, list or rm a key every job gets as env var NAME"
  )
  keys.add_argument("action", choices=("set", "show", "list", "rm"))
  keys.add_argument("name", nargs="?", default="")
  look = commands.add_parser("inspect", parents=[common], help=f"run a read-only tool in the host root: {', '.join(TOOLS)}")
  look.add_argument("argv", nargs=argparse.REMAINDER, help="-- grep -rc --include=*.json PATTERN runs/x/panels")
  commands.add_parser("setup", parents=[common], help="prepare host directories, an empty venv and the runner")
  control = commands.add_parser("runner", parents=[common], help="start, stop or show the host's runner")
  control.add_argument("action", choices=("start", "stop", "status"))
  given = list(sys.argv[1:] if argv is None else argv) or ["status"]  # bare `gpuq` is status
  if given[0] == "submit":
    given = ["run", *given[1:]]
  args = parser.parse_args(job_args(given, list(helps), [common, flags]))
  if args.command == "mcp":
    try:
      from tiny_gpuq.mcp_server import serve
    except ModuleNotFoundError as error:
      if error.name != "mcp":
        raise
      raise SystemExit("gpuq: install the MCP extra from your checkout with python -m pip install '.[mcp]'") from None
    return serve(Host(args.host, False), args.allow_plan, args.allow_control, flags.parse_args([]))
  host = Host(args.host or default_host(), args.show)
  if args.command in ("watch", "recover"):
    observe(host, args)
  elif args.command == "batch":
    from tiny_gpuq.batch import submit

    submit(host, args)
  elif args.command == "status":
    host.run(STATUS.replace("@Q", host.q), what="status")
  elif args.command == "resume":
    host.run(f"cd {host.q} && if [ -e HALTED ]; then rm HALTED && {note('RESUME')}; else echo 'the queue is not halted'; fi", what="resume")
  elif args.command in helps:
    recipe = args.command
    enqueue(host, job := build_job(host, recipe, args), args.upload)
    if args.follow:
      follow(host, job)
  elif args.command == "wait":
    wait(host, reference(host, args.name), args.timeout)
  elif args.command == "show":
    show(host, reference(host, args.name))
  elif args.command == "logs":
    host.run(f"tail -n {args.n} {'-f ' if args.follow else ''}{host.q}/logs/{reference(host, args.name)}.log", what="logs", tty=args.follow)
  elif args.command == "delete":
    delete(host, args)
  elif args.command == "secret":
    secret(host, args.action, args.name)
  elif args.command == "inspect":
    inspect(host, args.argv[1:] if args.argv[:1] == ["--"] else args.argv)
  elif args.command == "cancel":
    move(host, reference(host, args.name), ("pending",), "hold", "CANCEL")
  elif args.command == "release":
    move(host, reference(host, args.name), ("hold", "failed"), "pending", "RELEASE")
  elif args.command == "rename":
    move(host, args.name, ("pending", "hold"), "", "RENAME", args.new)
  elif args.command == "fetch":
    fetch(host, args.path, args.dest, args.exclude, args.only)
  elif args.command == "setup":
    host.run(
      """python3 -I -c 'import sys; sys.exit(0 if sys.version_info >= (3,12) else "gpuq needs python3 >= 3.12 on the host")'""",
      what="host Python",
    )
    host.run(
      f"mkdir -p {' '.join(f'{host.q}/{d}' for d in QUEUE)} {quote(host.root + '/code')} {quote(host.root + '/runs')}", what="queue folders"
    )
    venv(host)
    runner(host, "start")
  else:
    runner(host, args.action)


if __name__ == "__main__":
  main()
