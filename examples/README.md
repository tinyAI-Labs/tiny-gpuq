# A first training run

From a clean Git checkout, run `python3 examples/quickstart.py --local`. The client and job use Python 3.12+ and its standard library. The runner needs Bash, tar, GNU `timeout` and Python with `venv` support.

## Use an SSH workstation

1. Set up key-based SSH access to a trusted machine. Use an existing SSH alias or replace `workstation` below with `user@hostname`. Check the host fingerprint on first login.
2. Run these commands from the checkout on your laptop.

```sh
ssh workstation true
ssh -o BatchMode=yes workstation 'python3 --version && command -v timeout'
python3 examples/quickstart.py --host workstation
```

The script calls `gpuq setup` to create the environment and start the runner. Each run gets a new directory under `~/.local/share/tiny-gpuq-examples/` on the remote host. The script prints that path and saves the host settings and results under `back/digits-*/` locally. No SSH settings are changed.

## Try a sweep

```sh
python3 examples/quickstart.py --host workstation --sweep
```

[The plan](sweep.json) trains a baseline. If it reaches 75% validation accuracy, two more jobs try different learning rates with identical data and initialization. [The final job](compare.py) ranks all three in `runs/ranking.json`.

[The model](digits.py) learns shifted, noisy 8×8 images of seven-segment digits. Each epoch saves weights and validation metrics to one JSON checkpoint and reports progress to the queue. Accuracy is measured on 300 synthetic examples. The demo uses the CPU.

If interrupted, use the printed `export GPUQ_HOST=...` line from the checkout. Run `python3 -m tiny_gpuq status` to inspect the queue. Once the jobs finish, run `python3 -m tiny_gpuq fetch runs back/recovered` and `python3 -m tiny_gpuq runner stop`. Completed demo directories remain available for inspection.
