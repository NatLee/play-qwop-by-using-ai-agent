[Back to the README](../README.md)

# Results

<p align="center">
  <img src="images/best-run.gif" alt="The trained agent knee-scooting through 100 m of QWOP to the finish screen, at 4x speed" width="560">
</p>

**It finishes.** The trained agent ran the full 100 m in every evaluation race: 3 out of 3 when it always takes
its most likely action (193.8, 200.2 and 210.4 seconds) and 3 out of 3 when it samples actions the way it does
during training (233 to 244 seconds). Its best race took **193.8 seconds**, and the game's own finish screen said
"101 metres in 19.4 seconds" (more on that number below). The GIF above, at 4x speed, is a 200.2-second race.

It does not exactly sprint. It found QWOP's classic knee scoot: one knee on the track, the other leg reaching
forward, shuffle, repeat. That is about 0.5 m/s, but it hardly ever falls, and in QWOP not falling is most of
the battle.

| | 2020 agent (TF2 Actor-Critic) | 2026 agent (PPO, this version) |
| --- | --- | --- |
| Reaches 100 m | yes, one recorded finish | 6 of 6 evaluation races |
| Number on the finish screen | 592.1 | 19.4, 20 and 21 |
| Race time at normal speed | probably about 99 minutes (see below) | 193.8 s best, 200 s typical |
| Training | not recorded | 22 minutes on 8 browsers |

**About the time on the finish screen.** The HTML5 game adds up the race time in seconds but shows
`Math.round(seconds) / 10` on the finish screen, so the number there is a tenth of the real time. This
project runs the game at exactly 60 frames per game second, so 193.8 s is what you would wait watching it at
normal speed. If the 2020 run saw the same screen, its 592.1 means roughly 99 minutes; there is no way to check
that now. To compare with your own best run, compare the numbers on the finish screens: 19.4 is the one to beat.

## From flailing to finishing

<p align="center">
  <img src="images/early-vs-trained.gif" alt="Left: after 5,000 steps the agent drops into a split and stays there. Right: the trained agent shuffles to about 10 m in 20 seconds." width="100%">
</p>

The first 20 seconds of a race. Left: the same training recipe after 5,000 steps (about 2 minutes) drops into a
split at 0.6 m and stays there until the race is cut short. Right: the trained agent is at 9.9 m. The left agent
comes from a separate short run with the same settings and seed, because the main run's first checkpoint
(100,000 steps) was saved after the agent could already run.

## Learning curve

<p align="center">
  <img src="images/learning-curve.png" alt="Distance per race over 22 minutes of training: the best race reaches 100 m after 16 minutes; the 20-race average climbs to about 60 m" width="100%">
</p>

| Minutes of training | What happened |
| --- | --- |
| 1.4 | best race so far: 8.4 m |
| 4 | 16.2 m |
| 7.3 | first race past 50 m (56.6 m, cut off by the 300 s race limit of that build) |
| 16 | first finish, in 286 s of game time |
| 22 | third finish, in 260 s; training stops by itself (`--stop-after-finishes 3`) |

The run took 22 minutes and 117,608 agent steps (174 races) with 8 browsers sharing 12 CPU threads and the
network on an RTX 4080, at about 90 agent steps (9 seconds of game time) per second. In the last 50 training
races, 10 reached the end of the track and 14 fell within the first 10 m; training samples random actions, so it
falls more often than the evaluation runs above.

Two honest footnotes about that run. It used a slightly earlier build that judged a finish by the score at the
top of the screen (100 m or more) and stopped every race after 300 s. Besides the 3 counted finishes, 7 races
ended between 99.5 and 99.9 m. Those were most likely finishes too (the finish screen can appear before the
score reaches 100), but that build booked them as falls, with a 2-point penalty instead of the 50-point bonus.
And 12 slow races were cut off at 300 s. Both were fixed right after: the end screen now decides, and races may
last 15 minutes. The three races with the most likely actions ran on the fixed version; the three sampled
races ran on an in-between build that ended a race as soon as the score reached 100 m.
