# Operating a queue

[Connect a workstation](hosts.md) · [Save or switch hosts](hosts.md#5-save-a-default-or-add-another-host) · [Troubleshooting](hosts.md#if-something-goes-wrong)

## Find a job

Use the same host you selected for setup. `gpuq watch --json` gives a snapshot for automation. Include a name to check a particular job, even after it finishes.

| Command | Use |
| --- | --- |
| `gpuq status` | Check runner health, pending jobs and recent exits |
| `gpuq watch NAME --follow` | Monitor progress and reconnect after a dropped connection |
| `gpuq show NAME` | Inspect the saved job definition, commit and arguments |
| `gpuq logs NAME -n 100` | Read the last 100 log lines |
| `gpuq wait NAME --timeout 900` | Wait up to 15 minutes without cancelling the job |
| `gpuq fetch runs/model ./results --only metrics.json` | Retrieve one file from a result directory |

The client can disconnect after submission. The runner needs an account that permits processes to survive SSH logout. If nothing starts, check `gpuq runner status`, the halt reason in `gpuq status`, and available memory. The runner waits for the first job in name order even when a smaller job would fit.

## Interruptions and retries

- `gpuq cancel NAME` holds a pending job or terminates a running job's process group. Stopping the runner itself leaves an active job running.
- `gpuq release NAME` returns a held or failed definition to pending. Check for partial outputs first. A retry executes the same command against the same host files.
- `gpuq resume` clears the queue halt. It does not retry the failed job. Resolve a failed prerequisite before resuming its dependents.
- `gpuq rename OLD NEW` changes the order of standalone pending or held jobs. Batch dependencies and queued deletions prevent renaming.

## Report progress and recover after a reboot

The host stages a Python helper for jobs. For example, after writing a checkpoint under a declared output directory, call the following from the training loop.

```python
from tiny_gpuq.progress import report

report(step, total_steps, checkpoint=output_dir / "last.pt")
```

Pass a completed, nonempty file under `runs/`. The helper hashes the entire file each time you pass it. Between checkpoints, call `report(step, total_steps)`. Your script must detect and load its own saved state when the original command runs again.

After a Linux host reboot, start the runner and allow it to reconcile interrupted work. Leave the failure halt in place while checking eligibility.

```sh
gpuq runner start
gpuq watch NAME --json
gpuq recover NAME --dry-run
```

If the check succeeds and the job can restart safely, `gpuq recover NAME` verifies the saved definition, checkpoint hash and queue order again, then requeues the job and clears its halt. An ordinary training error needs manual investigation.

## Working with multiple projects

The host caches a Git archive for each commit. Jobs on the same commit reuse a working directory. Write mutable results under unique `runs/` paths. Pin your project's dependencies and keep projects with incompatible environments in separate queue roots. Each root has its own runner, so two roots can run jobs at the same time.

The Git archive can include large tracked files. Check its contents before sending it to a new host. Transfer external inputs separately. `--upload FILE` appends the uploaded file's path to the Python arguments. Normal jobs default to `HF_HUB_OFFLINE=1`. The `pip` and `fetch-model` commands allow online downloads, and `fetch-model` needs `huggingface_hub` in the host environment.
