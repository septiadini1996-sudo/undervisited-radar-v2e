# Undervisited Radar v2e

[![make.fun · Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/septiadini1996-sudo/undervisited-radar-v2e/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/septiadini1996-sudo/undervisited-radar-v2e/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A make.fun entry for **Undervisited Radar — rank the next breakout**: each week it reads one
snapshot of a games platform and ranks the under-visited games (fewer than 25,000 visits)
most likely to reach 100,000 visits within 30 days.

## How it works

- **Features (24 per game).** Level, growth and shape of the 14-day visit series
  (slope, relative slope, recent vs. early level, last-day ratio, volatility, spike
  ratio), engagement (favorites ratio, session length), age and current visits, plus
  *relative-week* features: each game's visits, slope, favorites and recent level as
  percentiles of its own week, the week's mean eligible-game slope, the fraction of
  games growing, and the platform drift.
- **Platform drift.** Measured on the established games (25,000+ visits), the platform
  baseline: the regression slope of their combined daily visits over the snapshot
  window, scaled to a half-window change relative to their mean daily level.
- **Model.** A hand-rolled gradient-boosted ensemble (220 trees, depth 3, learning
  rate 0.1, min-leaf 20) trained in probability space with squared loss on the 12
  practice snapshots; the trees are shipped as data in `weights.json` and evaluated
  by a dependency-free interpreter, so the entry runs on the bare Python 3.13
  standard library.
- **Dead-week gate.** When the platform drift falls to −0.05 or below, the week is
  too weak for anything to break out and the entry returns an empty list — the only
  passing answer when nothing breaks out.
- **List policy.** Picks clear a confidence cutoff (theta 0.10 / rho 0.30 against the
  top score, with a 0.15 minimum top score); the list's length is capped by the
  week's expected breakout count — the summed breakout probabilities, corrected for
  platform drift — up to the 10-pick maximum.

## Validation

On the 12 practice snapshots: leave-one-kind-out **96/96** (quiet 24/24, normal 24/24,
viral 24/24, none 24/24), and a local dev grade of **100 with 13/13 tests passed**.
The program is deterministic: two runs write byte-identical outputs.

## Run

`main.py` reads every `<id>.in` snapshot from the input directory and writes
`<id>.out` answers (`{"ranked": [...]}`) to the output directory. The directories
come from `--input`/`--output` arguments, the `MAKEFUN_INPUT_DIR` /
`MAKEFUN_OUTPUT_DIR` environment variables, or `/input` and `/output` by default.
Retrain with `python3 train.py` (leave-one-kind-out validation, then the final fit
that writes `weights.json`).
