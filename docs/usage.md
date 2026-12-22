[Back to the README](../README.md)

# Usage

## Install

The Docker image is the easiest way: it has PyTorch with CUDA, Playwright's Chromium and the Tesseract data.

```bash
docker build -t qwop-agent .
docker run --rm qwop-agent --help
```

Without Docker (Python 3.12):

```bash
pip install -e ".[train]"            # add ",dev" for pytest and ruff
playwright install --with-deps chromium
# Tesseract's English data, e.g. "apt install tesseract-ocr-eng" on Debian/Ubuntu,
# then point TESSDATA_PREFIX at the tessdata folder if tesserocr cannot find it.
```

## Quick start

Watch the trained agent run one race and save it as a GIF:

```bash
docker run --rm --shm-size 2g -v "$PWD:/work" -w /work qwop-agent \
  evaluate model/qwop-ppo.zip --gif race.gif
```

```text
race 1: finished 100 m in 200.2 s (finish screen: 20) (reward 145.3)
best: finished 100 m in 200.2 s (finish screen: 20)
GIF saved to race.gif (4.1 MB, 400px, every 4 step(s))
```

Locally you can watch it in a real window at normal speed with
`qwop-agent evaluate model/qwop-ppo.zip --headed --realtime`.

Other commands:

```bash
qwop-agent random --episodes 3                 # random keys: checks the browser and the game work
qwop-agent train --n-envs 8 --max-hours 6      # train; checkpoints and logs go to runs/qwop-ppo
qwop-agent train --resume runs/qwop-ppo/checkpoints/qwop_ppo_100000_steps.zip
qwop-agent compare early.zip trained.zip --gif compare.gif
qwop-agent plot runs/qwop-ppo                  # learning curve PNG
tensorboard --logdir runs/qwop-ppo/logs        # live training curves
```

Training stops by itself once the agent has finished 100 m three times (`--stop-after-finishes`).

The original commands still work and map onto the new ones:

| Old command | Now does |
| --- | --- |
| `python main.py` | `qwop-agent train`, then one race |
| `python main.py --train False --model_path M` | one race with model `M` (default `model/qwop-ppo.zip`) |
| `python main.py --test_env True` | random keys until you stop it |
| `--model_save_path P` | also copies the trained model to `P` |
| `--chrome_driver_path` | accepted and ignored; Playwright brings its own browser |

## Reproduce the results

These are the commands behind the [published numbers](results.md) (Docker, one RTX 4080, 12 CPU threads for the browsers). The
races are deterministic, but PPO with 8 parallel browsers is not bit-for-bit reproducible, so expect the same
ballpark rather than the same seconds.

```bash
docker build -t qwop-agent .
RUN="docker run --rm --gpus all --cpuset-cpus 16-27 --memory 12g --shm-size 3g -v $PWD/runs:/runs -v $PWD:/work -w /work qwop-agent"

# Main run: stopped by itself after 22 minutes (3 finishes)
$RUN train --run-dir /runs/ppo-main --n-envs 8 --max-hours 5.5 --checkpoint-every 100000

# Evaluate, record the best race and export the small policy file shipped in model/
$RUN evaluate /runs/ppo-main/final_model.zip --episodes 3 --export-policy model/qwop-ppo.zip
$RUN evaluate model/qwop-ppo.zip --gif docs/images/best-run.gif --gif-speed 4 \
  --label "PPO after 22 min of training, 4x speed"

# "Early training": a short run with the same settings, checkpoint at 5,000 steps
$RUN train --run-dir /runs/early --n-envs 8 --timesteps 15000 --checkpoint-every 5000 --stop-after-finishes 99
$RUN compare /runs/early/checkpoints/qwop_ppo_5000_steps.zip model/qwop-ppo.zip \
  --labels "5,000 steps (2 min of training)" "118,000 steps (22 min)" --gif docs/images/early-vs-trained.gif

$RUN plot /runs/ppo-main --out docs/images/learning-curve.png
```

`model/qwop-ppo.zip` holds only the policy network (6.9 MB). The full training checkpoints also carry the
optimiser state (21 MB each), which `--resume` needs; they are not in the repository.
