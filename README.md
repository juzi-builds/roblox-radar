# Undervisited Radar: Rank the Next Roblox Breakout

Predicts which undervisited Roblox games (under 25,000 visits) will break out
(reach 100,000 visits within 30 days) and outputs a ranked list of up to 10.

## Model

116 per-game features (spike-winsorized levels/slopes with slope-evidence
t-statistics, launch-cohort retention/growth, trajectory shape, quality,
mechanistic 30-day projections, week-drift signals) feed a soup of six
gradient-boosted regressors on log future visits, trained with sample weights
that emphasize games near the breakout threshold. Each model converts to a
breakout probability through a lognormal residual; the averaged probability is
Platt-calibrated per age band (<=4d, 5-14d, 15d+). A week-kind posterior (LDA
over platform-drift signals) shapes the breakout-count distribution, and the
list length maximizes the exact expected contest utility (expected score +
pass probability at the 0.2/0.4/0.6 bars, weighted equally since the hidden
bars are assigned evenly across week kinds), computed by enumerating hit
patterns over the top 10.

This revision adds a gated list-length floor: when aggregate established-game
drift is depressed (<1.0) while overall drift is up (>1.05) and the
nothing-week posterior is low (<0.10) — a regime where the eligible pool
surges while established games fade, and the count model systematically
underpredicts breakouts — the chosen list is extended by one pick (up to 6).
The revision was selected over the previous version by leave-one-snapshot-out
and grouped (train-8/test-4) cross-validation, with no practice case dropping
below a bar the previous version passes.

## Usage

`main.py` reads each `/input/<id>.in` JSON snapshot and writes
`/output/<id>.out` with `{"ranked": [...]}` (at most 10 eligible game ids).
Python 3 standard library only; deterministic; no network.
