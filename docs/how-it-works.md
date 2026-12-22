[Back to the README](../README.md)

# How it works

```mermaid
flowchart LR
    subgraph trainer["Trainer (GPU)"]
        PPO["PPO + CNN policy<br/>Stable-Baselines3"]
    end
    subgraph envs["8 environments (processes)"]
        ENV["QWOPEnv<br/>Gymnasium"]
        READ["Distance reader<br/>Tesseract OCR + cache"]
    end
    subgraph browser["Chromium via Playwright"]
        CLOCK["clock.js<br/>virtual time"]
        GAME["Official QWOP page<br/>foddy.net"]
    end
    PPO -- "keys to hold" --> ENV
    ENV -- "key down / key up" --> GAME
    ENV -- "run 6 frames" --> CLOCK
    CLOCK -- "drives frames" --> GAME
    GAME -- "canvas crops" --> ENV
    ENV --> READ
    READ -- "metres" --> ENV
    ENV -- "84x84 frame, reward" --> PPO
```

- **The game.** Every environment opens `https://www.foddy.net/legacy/Athletics.html` once (the old
  `/Athletics.html` address redirects there) and reuses that page for every race. A restart is the R key, not a
  reload. Nothing from the game is stored in this repository.
- **Time is ours.** `qwop_agent/clock.js` replaces the browser's `requestAnimationFrame` and `performance.now()`
  before the page loads. The game only moves when Python asks for frames, so one step is always exactly 6 frames
  (0.1 s of game time), no matter how busy the machine is, and a fast machine plays faster than real time.
  Replaying the same keys gives the same race, frame for frame. Frames between observations skip their WebGL draw
  calls (the physics still runs), which makes stepping about 40% faster without changing the race.
- **Actions.** 9 key combinations: thighs (nothing, Q or W) times calves (nothing, O or P). The keys stay held
  until the agent picks something else.
- **Observation.** A grayscale 84x84 crop around the runner; the trainer stacks the last 4.
- **Reading the distance.** Tesseract reads the "12.3 metres" text at the top. The engine stays loaded
  (tesserocr, about 15 ms per read) and results are cached by the exact pixels, so most steps cost a dictionary
  lookup. A reading that jumps more than 2 m in one step is treated as a misread and ignored.
- **End of a race.** A light grey panel in the middle of the screen means the race is over. The dark bar on that
  panel says "12.3 metres" after a fall and "101 metres in 19.4 seconds" after a finish. The finish screen can show
  up while the score at the top still says 99.x m, so the panel decides.

## Reward shaping

| Term | Value | Why |
| --- | --- | --- |
| Progress | +1 per metre gained, -1 per metre lost | The main signal. Over a race it adds up to the distance. |
| Time | -0.002 per step | Standing still is never free, and faster is better. |
| Fall | -2 once | Falling ends the race. Kept small, or the agent learns to freeze. |
| Finish | +50 once | Reaching 100 m. |

A race is also cut short (without the fall penalty) after 12 s of game time without gaining 0.5 m, or after 15
minutes of game time.
