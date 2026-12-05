# Undervisited Radar — Roblox breakout forecaster

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". Reads one snapshot from `/input/<id>.in` and writes a ranked list
of at most 10 game ids (visits < 25,000) predicted to pass 100,000 visits
within 30 days to `/output/<id>.out`.

Approach: per-game features from the 14-day daily series (spike-winsorized
levels and slopes, quality signals from favorites/session length, launch and
age effects, mechanistic 30-day projections with week-drift-scaled growth and
quality/week-dependent decay), scored by an ensemble of ridge regression on
log future visits and logistic regression, Platt-calibrated. The list length
is chosen by maximizing expected contest utility (score + pass probability at
the 0.2/0.4/0.6 bars) under a seeded Monte Carlo over breakout outcomes, which
also produces empty lists in weeks where nothing is likely to break out.

Pure Python standard library, deterministic.
