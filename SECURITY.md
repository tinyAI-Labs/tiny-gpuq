# Security policy

## Report a vulnerability

Please keep vulnerabilities out of public issues, pull requests and CI logs. Use **Security → Report a vulnerability** on GitHub when available. During private development, contact a repository administrator through your existing private channel. If you have no private channel, request one from the maintainers without posting technical details.

Include the affected commit or version, required access, expected and actual behavior, and a minimal reproduction with dummy data. Redact credentials, queue contents, private hostnames and personal information. If a credential was exposed, revoke or rotate it promptly.

## Trust boundaries

- Run each queue on a trusted account. Every submitted job can run arbitrary Python, read files available to that account, modify the shared environment and access queue secrets. Separate mutually untrusted workloads at the account or machine level.
- Trust the SSH host, the Git revision, host settings and downloaded outputs. Review changes before running code from a contributor. Use a fresh destination for fetched files.
- Keep queue roots, configuration and command logs private. Job arguments and `--env` may appear in logs. The secret command stores values in files on the host and makes them available to all jobs.
- [MCP access](docs/mcp.md) lets the client read job logs, progress and small JSON results across one queue. Treat these as sensitive, untrusted inputs. Review the pinned code and plan before allowing submission. Only grant control over names you trust.
- Memory checks govern when a job starts. They provide no runtime isolation. Rehearse deletion with `gpuq delete --dry-run` and keep independent backups.

This project is in development. Please identify the exact revision in a report so maintainers can reproduce it.
