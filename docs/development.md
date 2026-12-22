[Back to the README](../README.md)

# Development and history

## Development

```bash
pip install -e ".[train,dev]" && playwright install --with-deps --only-shell chromium
ruff check . && ruff format --check .
pytest
```

The tests never load the real game. The environment is tested against a fake page and a fake distance reader,
the browser plumbing against a tiny local WebGL page, OCR against rendered text and the original finish
screenshot, and PPO training, checkpoints, GIFs and the learning curve end to end on the fake game.

## History

The first version (2020) used TensorFlow 2 with an Actor-Critic agent, Selenium with a bundled chromedriver, and
`pynput` pressing keys at the operating system level, so only one game could run at a time and the browser had
to keep focus. It did reach the end of the track, in 592.1 seconds:

<img src="goal.png" alt="The 2020 agent's finish screen: 100 metres in 592.1 seconds" width="420">

The 2026 rewrite keeps the idea (pixels in, keys out, distance as the reward) and replaces everything around it:
PyTorch and Stable-Baselines3 PPO, a Gymnasium environment, Playwright with keys sent to the page, a virtual
clock, several browsers in parallel, checkpoints, TensorBoard and GIF recording.
