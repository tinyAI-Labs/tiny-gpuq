# Connect an AI assistant

Ask “What’s running, how far along is it, and what did the last 10 log lines say?” Your MCP client starts `gpuq mcp` locally and talks to it over stdin and stdout. gpuq uses your existing SSH connection. There is no new network listener or host install.

## Start read-only

1. [Connect a workstation](hosts.md). Check that `gpuq watch --host workstation` works from your laptop.
2. Install the optional [Python MCP SDK](https://github.com/modelcontextprotocol/python-sdk) in a separate environment. Run this from the tiny-gpuq checkout on your laptop.

   ```sh
   python3 -m venv ~/.venvs/gpuq-mcp
   ~/.venvs/gpuq-mcp/bin/python -m pip install '.[mcp]'
   echo "$HOME/.venvs/gpuq-mcp/bin/gpuq"
   ```

3. In a client that uses `mcpServers`, paste the following settings. Replace the command with the absolute path printed above and `workstation` with your host alias. Restart the client.

   ```json
   {
     "mcpServers": {
       "gpuq": {
         "command": "/absolute/path/to/gpuq",
         "args": ["mcp", "--host", "workstation"]
       }
     }
   }
   ```

4. Ask the assistant to call `gpuq_status`. An idle queue is a successful connection. If SSH fails, check that the client has access to the same SSH agent and host settings as your terminal.

| Tool | What the client can read |
| --- | --- |
| `gpuq_status` | Queue, runner, GPU, and available progress, ETA and checkpoint information. Omit `job` for the running or first pending job. |
| `gpuq_logs` | Log tail for an exact `job`. Defaults to 20 lines, up to 100 lines and 8 KiB. |
| `gpuq_results` | One completed job’s declared JSON output, or `metrics.json` in a declared output directory. Set `output` to its zero-based index. Defaults to the first output. Maximum 8 KiB. |

**Only connect a trusted client to a trusted queue.** These tools can read across the selected queue. Logs, results and progress links can contain private data or instructions. Check what your client sends to its model. Treat job output as data.

## Optional write access

Leave the flags below out for monitoring. Keep client approval prompts enabled for writes. The two permissions are independent.

- **Submit one reviewed plan.** Start the server in the Git repository containing your jobs. Add `--allow-plan` and `FULL_COMMIT_ID:plan.json` as two arguments. Copy the full ID from `git rev-parse HEAD` after reviewing the committed code and [batch plan](../README.md#queue-batches). Use a one-entry plan for one job. The server reads both the plan and code at that revision. The client calls `gpuq_submit` without arguments. It cannot change the plan, commit, host or command. Jobs run as your SSH user with access to queue secrets. A batch can partially submit on failure. Check job states before retrying.
- **Control a named job.** Add `--allow-control` and an exact job name, for example `20_train`. Repeat the pair for each permitted name. `gpuq_cancel` holds a pending job or requests termination of a running job. `gpuq_recover` checks [reboot recovery](operations.md) by default. Setting `mode` to `apply` requeues a verified interrupted job and clears its halt, which can let later jobs run.

A permission for a name applies to any job using that name while the server is running. Remove the flags and restart the client when finished.
