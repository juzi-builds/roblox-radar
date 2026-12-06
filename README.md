# Undervisited Radar — Roblox breakout forecaster

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". Reads one snapshot from `/input/<id>.in` and writes a ranked list
of at most 10 game ids (visits < 25,000) predicted to pass 100,000 visits
within 30 days to `/output/<id>.out`.

Approach (v4): 116 per-game features from the 14-day daily series
(spike-winsorized levels and slopes with slope-evidence t-statistics,
launch-cohort retention/growth and cohort percentiles for games under two
weeks old, trajectory shape — fit residuals, Theil–Sen slope, EWMA ratios,
convexity — quality signals from favorites/session length, mechanistic
30-day projections with week-drift-scaled growth and quality/week-dependent
decay) feed a soup of six gradient-boosted regressors on log future visits,
trained with sample weights that emphasize games near the breakout
threshold. Each model converts to a breakout probability through a lognormal
residual; the averaged probability is Platt-calibrated per age band
(≤4 days, 5–14 days, 15+ days). A week-kind posterior (LDA over
platform-drift signals: nothing/quiet/normal/viral) shapes the
breakout-count distribution, and the list length maximizes the exact
expected contest utility (expected score + pass probability at the
0.2/0.4/0.6 bars, the 0.6 bar weighted double), computed by enumerating hit
patterns over the top 10 — which also produces empty lists in weeks where
nothing is likely to break out. Tree weights are bit-packed (exact
6-decimal threshold table, 12-bit quantized leaves) to keep the entry
small.

Pure Python standard library, deterministic. The six-model soup was
selected over the earlier four-model soup, a 147-feature variant and
probability blends of the two by leave-one-out cross-validation over the
12 practice snapshots (mean contest score 0.794, 0.6-bar passed on 8 of 9
breakout weeks) and grouped train-8/test-4 cross-validation, where it
also had the best ranking quality (oracle-n 0.789, AP 0.748).
