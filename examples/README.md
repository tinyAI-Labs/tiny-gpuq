# A first training run

From a clean Git checkout, run `python3 examples/quickstart.py --local`. The client and job use Python 3.12+ and its standard library. The runner needs Bash, tar, GNU `timeout` and Python with `venv` support.

## Use an SSH workstation

[First time connecting? Follow the SSH setup guide](../docs/hosts.md). If SSH already works without prompts, run this from your laptop. Replace `workstation` with your SSH nickname or `user@hostname`.

```sh
python3 examples/quickstart.py --host workstation
```

The script calls `gpuq setup` to create the environment and start the runner. Each run gets a new directory under `~/.local/share/tiny-gpuq-examples/` on the remote host. The script prints that path and saves the host settings and results under `back/digits-*/` locally. No SSH settings are changed. To keep a runner available for your own projects, [set up a regular queue](../docs/hosts.md#4-start-your-regular-queue).

## Try a sweep

```sh
python3 examples/quickstart.py --host workstation --sweep
```

[The plan](sweep.json) trains a baseline. If it reaches 75% validation accuracy, two more jobs try different learning rates with identical data and initialization. [The final job](compare.py) ranks all three in `runs/ranking.json`.

[The model](digits.py) learns shifted, noisy 8×8 images of seven-segment digits. Each epoch saves weights and validation metrics to one JSON checkpoint and reports progress to the queue. Accuracy is measured on 300 synthetic examples. The demo uses the CPU.

**How it learns.** During training, the generator tells the network the digit and its position. It learns one pattern per digit at each of eight positions from 1,200 fresh noisy images per epoch. At prediction time it sees only the pixels. It compares them with all 80 learned patterns and combines the scores for each digit. Each pixel has a 6% chance of flipping, so two digits can produce the same image.

If interrupted, use the printed `export GPUQ_HOST=...` line from the checkout. Run `python3 -m tiny_gpuq status` to inspect the queue. Once the jobs finish, run `python3 -m tiny_gpuq fetch runs back/recovered` and `python3 -m tiny_gpuq runner stop`. Completed demo directories remain available for inspection.

## Inside the recording

The [README demo](../docs/assets/sweep.gif) shows the commands behind a sweep. With [the CLI installed](../README.md#install-from-a-checkout), run them from a clean checkout. Replace `workstation` with your SSH alias. Use a fresh queue and an empty local destination because `gpuq fetch runs` copies the whole results directory.

```sh
export GPUQ_HOST=workstation
gpuq setup
gpuq batch examples/sweep.json
gpuq wait 04_compare
gpuq logs 04_compare
gpuq fetch runs && ls runs
```

The first job passed the gate. The three runs scored 94.3%, 43.7% and 93.0% on the same synthetic digits. The final job ranked them and wrote `ranking.json`. You'll find it alongside the three model checkpoints in `runs/`.

The animation highlights commands and shortens waiting times. For the original terminal output and timing, play the [recording](../docs/assets/sweep.cast) from the repository root with `asciinema play docs/assets/sweep.cast`. The demo itself requires no recorder.
