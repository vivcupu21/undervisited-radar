# Undervisited Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github)
[![make.fun rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/vivcupu21/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github)
[![make.fun reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/vivcupu21/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github)

Entry for the make.fun bounty **Undervisited Radar: Rank the Next Roblox
Breakout** ($500): an offline program that reads one JSON snapshot of
Roblox game records and writes a ranked shortlist of the games under
25,000 total visits most likely to pass 100,000 visits within the next
30 days.

## How it works

`main.py` (standard library only, Python 3.13) scores every eligible
game with two models fitted on the kit's twelve public practice
snapshots:

- a regularised logistic regression, and
- a small gradient-boosted ensemble of depth-2 trees (`weights.json`),

both fed by the same 21 features: the log-linear growth rate of the 14
daily counts (whole window and last 7 days, shrunk when only a few days
of history exist), the recent level, week-over-week change, spike shape
and whether the peak already faded, the favorites share and average
session length (the staying-power signals), the game's age and total
visits, how much growth it still needs to reach 100,000, and the
platform drift measured on the established games.

The two models are averaged and games are ordered by the average of
the two models' ranks. The list length adapts to the expected number of
breakouts (the sum of the averaged probabilities): many picks in a viral
week, few in a quiet week. The pick threshold rises as the platform
drift turns negative, so in a week where nothing is rising the answer
is the empty list — the only answer that scores on such a week.

## Running it

The grader runs `python3 -P -s main.py` with the snapshot at
`/input/<id>.in` and expects the answer at `/output/<id>.out`
(`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override both). With no
input file present it reads the snapshot from stdin and writes the
answer to stdout:

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out python3 main.py
```

## Local check

Against the kit's public examples (official checker), this entry scores
**92 / 100** dev points: the worked example plus 11 of the 12 practice
snapshots pass (the one miss is a quiet week whose two breakouts
include a game that was flat at the snapshot and only started rising
afterwards, which nothing in the snapshot shows). Runs in ~70 ms per
snapshot, deterministic across runs.

## Files

- `main.py` — the program (stdlib only)
- `weights.json` — the fitted logistic weights and boosted trees
- `LICENSE` — MIT
