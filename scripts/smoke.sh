#!/usr/bin/env bash
# Test an installed wheel with a separate Git project and disposable queue.
set -euo pipefail
cd "$(dirname "$0")/.."
alias_name=""
if [[ $# == 2 && $1 == --host && $2 =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  alias_name=$2
elif [[ $# != 0 ]]; then
  echo "usage: $0 [--host SSH_ALIAS]" >&2
  exit 2
fi
tmp=$(mktemp -d)
tmp=$(cd "$tmp" && pwd -P)
unset PYTHONPATH
export XDG_CONFIG_HOME="$tmp/config" XDG_STATE_HOME="$tmp/state"
export GPUQ_HOST="$tmp/local.json" GPUQ_POLL=0.1
started=false
remote_root=""
# SSH only allocates and removes the scratch directory. All queue operations
# use the wheel's CLI, with no access to the user's configured queue roots.
remote() {
  ssh -o BatchMode=yes -o ConnectTimeout=15 "$alias_name" "$@"
}
cleanup() {
  if $started; then
    "$tmp/client/bin/gpuq" runner stop || { echo "Check scratch host settings in $GPUQ_HOST" >&2; return 1; }
  fi
  if [[ $remote_root =~ ^/tmp/tiny-gpuq-smoke\.[A-Za-z0-9]{10}$ ]]; then
    remote "rm -rf -- '$remote_root'"
  fi
  rm -rf "$tmp"
}
trap cleanup EXIT
uv build --quiet --out-dir "$tmp/dist"
uv venv --quiet --python "${PYTHON:-3.13}" "$tmp/client"
uv pip install --quiet --python "$tmp/client/bin/python" --no-deps "$tmp"/dist/*.whl
"$tmp/client/bin/python" - "$tmp/dist" <<'PY'
from email import message_from_bytes
from pathlib import Path
import sys
import tarfile
import zipfile

dist = Path(sys.argv[1])
source, = dist.glob("*.tar.gz")
wheel, = dist.glob("*.whl")
license_text = Path("LICENSE").read_bytes()
with tarfile.open(source) as archive:
    member, = [name for name in archive.getnames() if name.split("/", 1)[-1] == "LICENSE"]
    assert archive.extractfile(member).read() == license_text
with zipfile.ZipFile(wheel) as archive:
    name, = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
    metadata = message_from_bytes(archive.read(name))
    assert metadata["License-Expression"] == "Apache-2.0"
    assert metadata["License-File"] == "LICENSE"
    assert archive.read(name.removesuffix("METADATA") + "licenses/LICENSE") == license_text
PY
export PATH="$tmp/client/bin:$PATH"
cd "$tmp"
# A plain wheel requires no SDK. Only the optional subcommand should ask for it.
if gpuq mcp --host "$GPUQ_HOST" </dev/null >mcp.out 2>mcp.err; then exit 1; fi
test ! -s mcp.out
grep -Fq '.[mcp]' mcp.err
if [[ -n $alias_name ]]; then
  remote_root=$(remote 'mktemp -d /tmp/tiny-gpuq-smoke.XXXXXXXXXX')
  [[ $remote_root =~ ^/tmp/tiny-gpuq-smoke\.[A-Za-z0-9]{10}$ ]] || exit 1
fi
python - "$alias_name" "${remote_root:-$tmp/host}" > local.json <<'PY'
import json
import sys
print(json.dumps({"ssh": sys.argv[1] or None, "root": sys.argv[2], "floor_gib": 0}))
PY
gpuq setup
started=true
git init -q example
cd example
cat > demo.py <<'PY'
from pathlib import Path
import sys
from tiny_gpuq.progress import report

Path(sys.argv[2]).write_text("success")
report(1, 1)
PY
git add demo.py
git -c user.email=example@example.org -c user.name=Example -c commit.gpgsign=false commit -qm demo
gpuq submit --name smoke --mem 0 --timeout 30 demo.py --out runs/result.txt
gpuq wait smoke --timeout 90
gpuq fetch runs/result.txt back
test "$(cat back/result.txt)" = success
gpuq watch smoke --json > state.json
gpuq fetch gpuq/done/smoke.json back
python - <<'PY'
from pathlib import Path
import json
import subprocess

job = json.loads(Path("back/smoke.json").read_text())
assert job["commit"] == subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
state = json.loads(Path("state.json").read_text())
assert state["state"] == "done" and state["step"] == state["total"] == 1, state
print("Verified commit, job state, progress and fetched output")
PY
