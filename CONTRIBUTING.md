# Contributing to tiny-gpuq

Small fixes, documentation improvements and reproducible bug reports are welcome. Read the [code of conduct](CODE_OF_CONDUCT.md) before participating. Use the [security policy](SECURITY.md) for sensitive reports.

## Reproduce a problem

Include the client and host OS, Python versions, the command, and what you expected and observed. Prefer a small example with a disposable local queue. Replace private names, paths and data with synthetic values. Job definitions, command history and logs can contain credentials. Review every excerpt before sharing it.

## Test a change

Follow [Development](README.md#development) to set up a checkout. The tests create temporary queues and Git repositories. No account, SSH host or GPU is required for the local suite. A local host needs Bash, tar, Git, Python with venv support and GNU `timeout`.

```sh
.venv/bin/python -m pytest -q
.venv/bin/ruff check tiny_gpuq tests
.venv/bin/ruff format --check tiny_gpuq tests
./scripts/smoke.sh
```

Use a dedicated test host for the optional SSH smoke test. Never test queue control or deletion on a shared production queue.

## Send a pull request

- Explain the problem and the smallest way to reproduce it. Add a regression test for behavior changes.
- Keep the client and runner usable with the Python standard library. Explain any proposed new dependency.
- Document changes to CLI flags, exit codes, job formats and existing queues. For runner changes, include failure and restart behavior.
- Run the checks above and list anything you could not verify.
- Submit only material you can contribute under [Apache-2.0](LICENSE). Identify any third-party code and preserve its notices.

Use a GitHub no-reply address before committing if you want to keep your email private.
