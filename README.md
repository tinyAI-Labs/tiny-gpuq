# tiny-gpuq

Queue Python jobs on a workstation over SSH. Submit a committed revision, disconnect your laptop, then check progress and fetch the results when you reconnect.

[Try it locally](#quickstart) · [Connect a workstation](docs/hosts.md) · [Copy the demo commands](examples/README.md#inside-the-recording) · [Connect an AI assistant](docs/mcp.md)

![Terminal recording of gpuq queuing three training jobs over SSH, comparing validation accuracy and fetching the results. The best run scored 94.3% on synthetic digits.](docs/assets/sweep.gif)

*Real SSH session with waits shortened. [Replay at original speed](examples/README.md#inside-the-recording).*

## Quickstart

Train a tiny neural network on noisy digits. **Python 3.12+, no third-party Python packages, dataset downloads or GPU required.**

```sh
git clone https://github.com/tinyAI-Labs/tiny-gpuq.git
cd tiny-gpuq
python3 examples/quickstart.py --local
```

Local runs need Bash, tar, Git and GNU `timeout`. [Missing a command?](docs/hosts.md#if-something-goes-wrong)

Have a remote machine? Use its SSH nickname or `user@host`. [New to SSH? Connect your first workstation](docs/hosts.md).

```sh
python3 examples/quickstart.py --host workstation
```

The demo sets up its own queue, prints each command, trains for ten epochs, shows a prediction and fetches the model into `back/`. Then it stops its runner.

Try three learning rates with `--sweep`. [SSH setup and example details](examples/README.md) · [Operations guide](docs/operations.md)

## Install from a checkout

For your own jobs, install the CLI once on your laptop. Run the commands below from the `tiny-gpuq` directory you cloned above.

Use Python 3.12+ on both machines. The client needs Git, SSH and tar. The host needs Bash, tar, Python with venv support, and standard Unix utilities including GNU `timeout`. GPU monitoring uses `nvidia-smi` when available.

```sh
python3 -m venv ~/.venvs/tiny-gpuq
~/.venvs/tiny-gpuq/bin/python -m pip install .
export PATH="$HOME/.venvs/tiny-gpuq/bin:$PATH"
gpuq --help
```

The distribution is `tiny-gpuq`. Run it as `gpuq` or `python -m tiny_gpuq`. If another program already provides `gpuq`, use `~/.venvs/tiny-gpuq/bin/python -m tiny_gpuq`.

The CLI and remote runner have no third-party Python dependencies. [Optional MCP support](docs/mcp.md) lets an assistant check progress, read log tails and compare results. It starts read-only.

## Add a host

A host is the computer that runs your jobs. If `ssh workstation` already works without prompting, use that same name below. Otherwise, [set up SSH first](docs/hosts.md).

The quickstart stops its own runner. For a reusable queue, run these commands on your laptop.

```sh
export GPUQ_HOST=workstation
gpuq setup
gpuq status
```

Look for `runner` followed by a process ID. Setup creates the queue and a Python environment under `~/.local/share/tiny-gpuq` on the host. The export lasts for this terminal session. [Save a default or add a second host](docs/hosts.md#5-save-a-default-or-add-another-host).

## Submit a job

Try this in the clean `tiny-gpuq` checkout. It prints the remote computer's name.

```sh
gpuq run --mem 0 --follow -c 'import socket; print("Hello from", socket.gethostname())'
```

The runner checks for new work every 60 seconds by default. To change it, set `poll_s` (1–3600 seconds) in the host JSON before starting the runner. Give each submission a unique name, or omit `--name` to generate one.

Next, switch to your own project's Git directory. Submitting a job copies the committed files to the host. Check that they are safe to share. If your project has a committed requirements file and training script, install dependencies on the host, then submit the job. Here `train.py` accepts an output directory via `--out`.

```sh
gpuq pip --follow install -r requirements.txt
gpuq run --name 02_train --mem 8 --timeout 7200 train.py --out runs/experiment
gpuq watch 02_train --json
gpuq logs 02_train
gpuq wait 02_train && gpuq fetch runs/experiment
```

- Place queue options before the script or module. `submit` is an alias for `run`.
- By default the CLI archives the current project's HEAD and refuses tracked edits. Use `--commit REF` to choose another revision. Untracked files are excluded. The host caches each archive under its full Git commit ID.
- Jobs start at the repository root. Arguments under `data/`, `uploads/` and `runs/` resolve against the host root. Use `--out`, `--output` or `--output-dir` to declare a fresh output under `runs/`. The `--follow` option retrieves declared results under `./back/`.
- On Linux, `--mem 8` waits for 8 GiB of available system memory above the configured floor. It does not reserve GPU memory or enforce a runtime limit.
- To publish progress, call `from tiny_gpuq.progress import report` and then `report(step, total)` in your job. Setup stages the helper on the host.

## Queue batches

Save a JSON array as `plan.json`. Names must increase in lexical order. This example runs training only if the check writes a JSON object with `"passed": true`.

```json
[
  {"name": "10_check", "argv": ["check.py", "--out", "runs/check.json"]},
  {"name": "20_train", "when": "runs/check.json", "argv": ["train.py", "--out", "runs/model"]}
]
```

```sh
gpuq batch --dry-run plan.json
gpuq batch plan.json
gpuq watch --follow
```

A false gate skips that job and its downstream jobs. A failed job halts the queue. Inspect `gpuq status` and `gpuq logs NAME` before using `gpuq resume`. Checkpoint-aware jobs also support `gpuq recover NAME --dry-run`.

## Host settings and trust

Use `gpuq status --host workstation` to override `GPUQ_HOST` for one command. With neither set, gpuq uses the only saved host if there is exactly one.

Optional settings live on your laptop, for example in `~/.config/tiny-gpuq/hosts/workstation.json`. The `root` path and memory floor apply on the host. See [host setup and troubleshooting](docs/hosts.md).

```json
{"ssh": "workstation", "root": "~/.local/share/tiny-gpuq", "floor_gib": 4}
```

Set `"ssh": null` for local execution. Use an absolute, dedicated root for a local test.

Use one trusted account per queue. Jobs execute arbitrary code with that account's privileges and share its queue secrets, environment and files. Only submit repositories you trust. Keep credentials out of Git, job arguments and `--env`, which can be logged. Use `gpuq secret --help` for host-managed values.

## Development

```sh
uv venv --python 3.13
uv pip install -e '.[test]' ruff
.venv/bin/python -m pytest -q
.venv/bin/ruff check tiny_gpuq tests examples
./scripts/smoke.sh
```

To include the MCP tests, install with `uv pip install -e '.[test,mcp]'`. They connect a real client over stdio to a temporary local queue.

The smoke test builds a wheel, installs it in a temporary environment and runs a separate Git project's job on a disposable local queue. For a trusted SSH workstation, run `./scripts/smoke.sh --host workstation`. It creates a new scratch directory under `/tmp`, starts a separate runner, checks the commit, progress and fetched output, then stops the runner and removes the scratch directory.

## Contributing

See the [contribution guide](CONTRIBUTING.md) and [code of conduct](CODE_OF_CONDUCT.md). Report potential vulnerabilities through the [security policy](SECURITY.md). Maintainers can follow the [release checklist](docs/release.md).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
