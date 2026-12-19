# Connect your first workstation

Your **laptop** is where you type commands. The **host** is the computer that runs your jobs. SSH gives your laptop a secure login to the host. A **runner** is the background process that picks up jobs there.

**Already able to run `ssh workstation` without a password prompt?** Skip to [check the connection](#3-check-the-connection). Use your own SSH name wherever you see `workstation`.

**Only have one computer?** Run `python3 examples/quickstart.py --local` from the cloned repository. No SSH setup is needed.

## 1. Find the host's address and username

On the **Linux workstation**, open a terminal and run these two commands.

```sh
whoami
hostname -I
```

The first prints your username. The second may show several addresses. Use the one reachable from your laptop over your network or VPN. For a managed machine, ask the administrator for the login name, address, SSH port and host key fingerprint.

The examples use `alex` and `192.0.2.10` as placeholders. **Replace both** with your own values. The remaining steps run on your **laptop**.

## 2. Give the connection a short name

Create the SSH settings directory if needed. Open the config file in a text editor.

```sh
mkdir -p ~/.ssh
nano ~/.ssh/config
```

Add this block above any `Host *` defaults. Keep existing entries and choose a new nickname if `workstation` is taken.

```text
Host workstation
    HostName 192.0.2.10
    User alex
```

If your administrator gave you a custom port, add an indented `Port 2222` line with that number. In nano, press Ctrl+O, Enter, then Ctrl+X.

Check the first connection. This runs a single command and returns to your laptop.

```sh
ssh workstation whoami
```

On first login, compare the fingerprint with the one from the administrator or the workstation console before accepting. For an ED25519 host key, run `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub` on that console. If the fingerprints differ, stop and check the address and key with the machine owner. [OpenSSH explains host key checks](https://man.openbsd.org/ssh#VERIFYING_HOST_KEYS).

<details>
<summary>SSH asks for a password every time</summary>

gpuq connects without interactive prompts. Use your existing SSH key if you have one. To check for public keys, run `ls ~/.ssh/*.pub`. If you need a new key, run `ssh-keygen -t ed25519`, choose a passphrase and keep the default filename only if it is unused. Never overwrite an existing key.

For a machine you administer that accepts password login, install the **public** key once. Adjust the filename if you used a different key.

```sh
ssh-copy-id -i ~/.ssh/id_ed25519.pub workstation
```

If `ssh-copy-id` is unavailable or password login is disabled, ask the administrator to install the contents of the `.pub` file for your account. Keep the private key on your laptop. If your key has a passphrase, use `ssh-add ~/.ssh/id_ed25519` with your running SSH agent. See [Ubuntu's SSH key guide](https://ubuntu.com/server/docs/how-to/security/openssh-server/).

</details>

## 3. Check the connection

```sh
ssh -o BatchMode=yes workstation 'whoami && python3 --version && command -v timeout'
```

Look for your host username, Python 3.12 or newer and a path such as `/usr/bin/timeout`. The command should finish without asking a question. This is the [same SSH mode](https://man.openbsd.org/ssh_config#BatchMode) gpuq uses.

From the cloned `tiny-gpuq` directory, you can now try the demo.

```sh
python3 examples/quickstart.py --host workstation
```

The demo creates its own queue and stops it when done. Continue below for a queue you can reuse.

## 4. Start your regular queue

[Install the CLI on your laptop](../README.md#install-from-a-checkout) once. Run these commands from the clean `tiny-gpuq` checkout.

```sh
export GPUQ_HOST=workstation
gpuq setup
gpuq status
gpuq run --mem 0 --follow -c 'import socket; print("Hello from", socket.gethostname())'
```

Look for `runner started` or `runner already running`, then `Hello from` and the remote computer's name. It may take up to a minute for the runner to notice your job. The computer's own name can differ from its SSH nickname.

Setup creates the job environment and queue under `~/.local/share/tiny-gpuq` on the host. Your laptop sends the current Git commit when you submit a job. **Only submit a repository you trust and are allowed to copy to this host.** Run commands from your own project's Git directory when you're ready to [train your model](../README.md#submit-a-job).

## 5. Save a default or add another host

The export above lasts for this terminal session. For an automatic default, save a small file on your laptop. This example creates `workstation.json` and refuses to overwrite an existing file.

```sh
hosts="${XDG_CONFIG_HOME:-$HOME/.config}/tiny-gpuq/hosts"
mkdir -p "$hosts"
( set -C; printf '%s\n' '{"ssh":"workstation"}' > "$hosts/workstation.json" )
unset GPUQ_HOST
gpuq status --host workstation
```

The filename without `.json` is the gpuq name. The `ssh` value is the SSH nickname or a destination such as `alex@192.0.2.10`. The quickstart accepts an SSH destination directly. For regular CLI commands, use the saved name.

- **One saved host** — `gpuq status` selects it automatically.
- **Second host** — repeat the SSH steps with another nickname, such as `lab`, then run `gpuq setup --host lab`. To store its settings, create `lab.json` with `{"ssh":"lab"}`.
- **Multiple saved hosts** — use `export GPUQ_HOST=workstation` for the session. Override it once with `gpuq status --host lab`.
- **New terminal** — if `gpuq` is missing, run `export PATH="$HOME/.venvs/tiny-gpuq/bin:$PATH"` again. You can put this line in `~/.zshrc` or `~/.bashrc` for future sessions.

## If something goes wrong

**Mac missing `timeout` for the local demo?** If you use Homebrew, [install GNU coreutils](https://formulae.brew.sh/formula/coreutils) and make the tools available in this terminal.

```sh
brew install coreutils
export PATH="$(brew --prefix coreutils)/libexec/gnubin:$PATH"
command -v timeout
```

For remote jobs, `timeout` needs to be on the workstation.

| What you see | First thing to try |
| --- | --- |
| Could not resolve hostname | Run `ssh -G workstation` and check the expanded hostname and user. |
| Connection timed out or refused | Check the network or VPN, SSH service and port with the host owner. |
| Permission denied | Check the username and public key, then repeat step 3. |
| Python too old, missing venv or timeout | Check the host's `python3`, venv support and GNU coreutils. On Ubuntu, the venv package is usually `python3-venv`. |
| `gpuq: name the host` | Add `--host workstation` after the subcommand or set `GPUQ_HOST`. |
| Runner stopped after a reboot | Run `gpuq runner start`, then `gpuq status`. Check [recovery instructions](operations.md#report-progress-and-recover-after-a-reboot) before retrying jobs. |
| Job pending for more than a minute | Check `gpuq status` for a halt, earlier work or insufficient available memory. |
