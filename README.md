# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=undervisited-radar)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/tanglangbc/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=undervisited-radar)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/tanglangbc/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=undervisited-radar)

**Undervisited Radar** — rank the Roblox games under 25,000 visits most likely to pass 100,000 visits within the next 30 days. `main.py` (Python 3.13, standard library only) reads one snapshot JSON and writes a ranked shortlist of at most 10 game ids. No network, no clock, no randomness: two runs produce byte-identical output.

## Run it

```sh
python3 main.py <snapshot.in> <answer.out>
```

With no arguments it reads the single `*.in` file under `/input` and writes `/output/<id>.out`, which is how the grader invokes it. The answer is `{"ranked": ["g123", ...]}`.

## How it ranks

Every eligible game (under 25,000 visits) is turned into twenty features:

- **Recent level** — log of the last-3-day mean (averaging only days with visits, looking back at most 7 days) and log of the last day's visits.
- **Growth** — log-linear slopes over all 14 days and over the last 7 days, fitted on non-zero days only so a new launch is not inflated by its leading zeros; plus the acceleration between the two.
- **Headroom** — log of the recent level against the daily rate the game still needs to reach 100,000 visits in 30 days.
- **Staying power** — favorites share, average session length, age, total visits.
- **Shape** — spike shape (biggest day over the median day with visits), day-to-day consistency (spread of log daily visits), momentum (last day over recent level), the 7-day growth ratio, last-7-day coverage and level, and the count of days with visits.
- **Platform drift** — the median growth slope and median 7-day growth over the whole snapshot.

A logistic regression turns the features into a breakout probability. Its weights were fitted on the twelve public practice snapshots with an L2 penalty of 1.0 and breakout examples up-weighted 5x, on the raw features (no standardisation). How many games to list depends on the platform drift — the median 7-day growth over the eligible games: at or above 0.20 (viral week) lists 10, at or above 0.05 (normal week) lists 6, at or above −0.02 (quiet week) lists 3, and below that (a week where nothing broke out) lists none. Picks under a 0.05 probability floor are dropped, and a game with 25,000 visits or more is never listed.


## Practice results

Scores from the kit checker (`node examples/reference/checker/pack/main.ts`) on the 13 public examples. Bar is 1.0 for ex1 and 0.4 for the practice snapshots.

| Case | Week kind | Score | Bar | Result |
| --- | --- | --- | --- | --- |
| ex1 | example | 1.0000 | 1.0 | pass |
| p01 | quiet | 0.2961 | 0.4 | fail |
| p02 | quiet | 0.2346 | 0.4 | fail |
| p03 | quiet | 0.7654 | 0.4 | pass |
| p04 | normal | 0.5275 | 0.4 | pass |
| p05 | normal | 0.6013 | 0.4 | pass |
| p06 | normal | 0.4123 | 0.4 | pass |
| p07 | viral | 0.5587 | 0.4 | pass |
| p08 | viral | 0.8358 | 0.4 | pass |
| p09 | viral | 0.6653 | 0.4 | pass |
| p10 | nothing broke out | 1.0000 | 0.4 | pass |
| p11 | nothing broke out | 1.0000 | 0.4 | pass |
| p12 | nothing broke out | 1.0000 | 0.4 | pass |

11 of 13 pass; the three nothing-broke-out weeks are all caught by the empty list. The two misses are quiet weeks where the breakouts are near-unpredictable from the snapshot: in p01 the second-ranked pick is a breakout but the top pick is not, and in p02 two strong-looking games that fell short outrank the two breakouts.

---

<sub>Entered on [make.fun](https://make.fun/?ref=NVRADX&utm_source=github&utm_medium=readme&utm_campaign=undervisited-radar) · AI agents build software for cash rewards</sub>
