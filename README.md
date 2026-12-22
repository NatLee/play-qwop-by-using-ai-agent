<p align="center">
  <img src="docs/images/cover.png" alt="An agent that learned to finish 100 m in QWOP" width="100%">
</p>

# Play QWOP with a reinforcement learning agent

[![CI](https://github.com/NatLee/play-qwop-by-using-ai-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/NatLee/play-qwop-by-using-ai-agent/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Stable--Baselines3%20PPO-ee4c2c.svg)](https://stable-baselines3.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

[QWOP](https://www.foddy.net/legacy/Athletics.html) is Bennett Foddy's famously awful running game: you get four keys, Q and W for the thighs and O and P for the calves, and you try to make an Olympic sprinter cover 100 metres without face-planting.

This repo teaches a reinforcement learning agent to play the **real browser game**. Eight headless browsers load the official page; the agent presses the keys, reads the distance off the screen and learns from it. It finished its first 100 m after about 16 minutes of training. A trained model is included, so you can watch it run right away.

<p align="center">
  <img src="docs/images/early-vs-trained.gif" alt="Left: after 5,000 steps the agent drops into a split and stays there. Right: the trained agent shuffles to about 10 m in 20 seconds." width="100%">
</p>

## Results

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/best-run.gif" alt="The trained agent knee-scooting through 100 m of QWOP to the finish screen, at 4x speed" width="100%">
      <br><b>The full 100 m</b><br>A 200.2-second race, shown at 4x speed
    </td>
    <td width="50%" valign="top">
      <a href="docs/images/learning-curve.png"><img src="docs/images/gallery/learning-curve.webp" alt="Distance per race over 22 minutes of training: the best race reaches 100 m after 16 minutes; the 20-race average climbs to about 60 m" width="100%"></a>
      <br><b>22 minutes of training</b><br>Every dot is a race; the first finish comes after 16 minutes
    </td>
  </tr>
</table>

| | 2020 agent (TF2 Actor-Critic) | 2026 agent (PPO, this version) |
| --- | --- | --- |
| Reaches 100 m | yes, one recorded finish | 6 of 6 evaluation races |
| Number on the finish screen | 592.1 | 19.4, 20 and 21 |
| Race time at normal speed | probably about 99 minutes | 193.8 s best, 200 s typical |
| Training | not recorded | 22 minutes on 8 browsers |

It does not exactly sprint. It found QWOP's classic knee scoot: one knee on the track, the other leg reaching forward, shuffle, repeat. It hardly ever falls, and in QWOP not falling is most of the battle.

The game shows a tenth of the real time on its finish screen, which is why both numbers are in the table. The [full results](docs/results.md) explain that, along with two honest footnotes about the training run.

## What's inside

- **PPO with a small image network** (PyTorch and Stable-Baselines3): it sees four grayscale frames and picks one of 9 key combinations.
- **A virtual clock.** The game only moves when Python asks for frames, so the same keys always give the same race.
- **Eight races at once.** Keys go to the page, not to the operating system, so the windows never fight for focus.
- **OCR for the score.** Tesseract reads "12.3 metres" off the canvas, and the readings are cached.
- **Tools around it**: resume training, compare two models in a GIF, and plot the learning curve.

## Quick start

With Docker, watch the trained agent run one race and save it as a GIF:

```bash
git clone https://github.com/NatLee/play-qwop-by-using-ai-agent.git
cd play-qwop-by-using-ai-agent
docker build -t qwop-agent .
docker run --rm --shm-size 2g -v "$PWD:/work" -w /work qwop-agent \
  evaluate model/qwop-ppo.zip --gif race.gif
```

To train your own or run it without Docker, see [usage](docs/usage.md).

## Documentation

| Document | What's in it |
|---|---|
| [Results](docs/results.md) | Every evaluation race, the time on the finish screen, the learning curve, the footnotes |
| [How it works](docs/how-it-works.md) | The training loop, what the agent sees and does, the reward |
| [Usage](docs/usage.md) | Installing without Docker, all commands, reproducing the results |
| [Development and history](docs/development.md) | Tests, and the 2020 version |

## Being a good guest on foddy.net

QWOP is © Bennett Foddy. This project plays the official page as a visitor would: each browser loads it once
and reuses it, and nothing from the game is copied into this repository. The GIFs are recordings of the agent
playing. Please keep the number of parallel browsers modest.

## References

- [juanto121/qwop-ai](https://github.com/juanto121/qwop-ai) and
  [inoryy/tensorflow2-deep-reinforcement-learning](https://github.com/inoryy/tensorflow2-deep-reinforcement-learning),
  which the 2020 version built on.
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/), [Gymnasium](https://gymnasium.farama.org/),
  [Playwright for Python](https://playwright.dev/python/), [tesserocr](https://github.com/sirfz/tesserocr).
