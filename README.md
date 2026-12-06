# Undervisited Radar — Roblox breakout forecaster

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". Reads one snapshot from `/input/<id>.in` and writes a ranked list
of at most 10 game ids (visits < 25,000) predicted to pass 100,000 visits
within 30 days to `/output/<id>.out`.

Approach: per-game features from the 14-day daily series (spike-winsorized
levels and slopes with slope-evidence t-statistics, quality signals from
favorites/session length, launch and age effects, mechanistic 30-day
projections with week-drift-scaled growth and quality/week-dependent decay)
feed a soup of three gradient-boosted regressors on log future visits; each
converts to a breakout probability through a lognormal residual, and the
averaged probability is Platt-calibrated. A week-kind posterior (LDA over
platform-drift signals: nothing/quiet/normal/viral) shapes the
breakout-count distribution, and the list length maximizes expected contest
utility (score + pass probability at the 0.2/0.4/0.6 bars) under a
stratified antithetic Monte Carlo, which also produces empty lists in weeks
where nothing is likely to break out.

Pure Python standard library, deterministic.
