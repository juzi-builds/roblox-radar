"""Undervisited Radar: rank Roblox games likely to break out within 30 days.

Reads a snapshot JSON from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Pure standard library, deterministic.

Model (v5): 116 per-game features (spike-winsorized levels/slopes with
slope-evidence t-statistics, launch-cohort retention/growth, trajectory
shape and acceleration, quality, mechanistic 30-day projections, week-drift
signals) feed a soup of six gradient-boosted regressors on log future visits,
trained on the practice snapshots augmented with synthetic snapshots from a
fitted generative simulator (archetype trajectories, quality-dependent growth
episodes, week-kind drift), with synthetic rows down-weighted by kind and by
simulator-fidelity slices, and sample weights that emphasize games near the
breakout threshold. Each model converts to a breakout probability through a
lognormal residual; the averaged probability is Platt-calibrated per age band
(<=4d, 5-14d, 15d+). A week-kind posterior (LDA over platform-drift signals)
shapes the breakout-count distribution, and the list length maximizes the
exact expected contest utility (expected score + pass probability at the
0.2/0.4/0.6 bars, the 0.6 bar weighted double), computed by enumerating hit
patterns over the top 10. A gated floor extends a 5-pick list to 6 when
aggregate established-game drift contradicts an eligible-pool surge and the
model's expected breakout count falls well short of the count distribution's
mean. The configuration was selected over the previous version by
leave-one-snapshot-out and grouped (train-8/test-4) cross-validation.
"""
import bisect
import json
import math
import os
import sys

# ---- trained constants (offline training on the 12 practice snapshots) ----
LDA_MU = [1.005452, 1.119379, -0.001004, 0.14172]
LDA_SD = [0.135549, 0.187867, 0.018201, 0.094394]
LDA_MEANS = [
    [-1.111545, -0.981231, -1.217497, -1.100563],
    [-0.482063, -0.679433, -0.404929, -0.704028],
    [0.021991, 0.116527, 0.110084, 0.409112],
    [1.571616, 1.544137, 1.512342, 1.395479],
]
LDA_COVINV = [
    [67.455423, 3.888994, -24.739469, -13.644298],
    [3.888994, 16.033354, 5.173943, -3.861189],
    [-24.739469, 5.173943, 73.654755, -11.844089],
    [-13.644298, -3.861189, -11.844089, 22.226018],
]
LDA_PRIOR = [0.117647, 0.352941, 0.176471, 0.352941]
KIND_RANGES = [(0, 0), (2, 4), (4, 8), (11, 18)]
I_FRACG = 46


# ---- feature extraction ----
def _med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _slope_fit(vals):
    """(slope, fitted log-level at last day) of log(v+1) on day index."""
    n = len(vals)
    if n < 2:
        return 0.0, math.log(vals[0] + 1.0) if vals else 0.0
    ys = [math.log(v + 1.0) for v in vals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    sl = sum((i - mx) * (ys[i] - my) for i in range(n)) / den if den else 0.0
    return sl, my + sl * ((n - 1) - mx)


def _slope(vals):
    return _slope_fit(vals)[0]


def _proj(level, g, half_life, days=30):
    if level <= 0:
        return 0.0
    decay = 0.5 ** (1.0 / half_life) if half_life < 900 else 1.0
    total = 0.0
    cum = 0.0
    dpow = 1.0
    for _ in range(days):
        cum += g * dpow
        total += level * math.exp(min(cum, 12.0))
        dpow *= decay
    return total


def _g_required(level, need_total, days=30):
    if level <= 0:
        return 0.6
    lo, hi = -0.3, 0.8
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _proj(level, mid, 999.0, days) < need_total:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def active_series(g):
    d = [float(x) for x in g.get("daily_visits") or []]
    if not d:
        return [0.0]
    dsr = int(g.get("days_since_release") or len(d))
    n = min(len(d), max(dsr, 1))
    return d[len(d) - n:]


def winsorize(a):
    out = []
    for i, v in enumerate(a):
        prev = a[max(0, i - 7):i]
        cap = 3.0 * _med(prev) + 30.0 if len(prev) >= 3 else float("inf")
        out.append(min(v, cap))
    return out


def week_features(games):
    def drift(gs):
        rs = []
        for g in gs:
            d = g.get("daily_visits") or []
            if len(d) >= 14:
                f = _mean(d[:7])
                l = _mean(d[7:14])
                if f > 20:
                    rs.append(l / f)
        return _med(rs) if rs else 1.0

    est = [g for g in games if (g.get("visits") or 0) >= 25000]
    elig = [g for g in games if (g.get("visits") or 0) < 25000]
    sls = [_slope(active_series(g)) for g in est]
    return {"drift_est": drift(est), "drift_elig": drift(elig),
            "drift_all": drift(games), "sl_est": _med(sls) if sls else 0.0}


FEATURE_NAMES = [
    "log_r_med3", "log_r_min3", "log_r_med7", "log_r_base", "log_r_last1",
    "log_r_med3_raw",
    "sl_w", "sl_recent_w", "sl_early_w", "accel_w", "endpoint_g", "sl_shrunk",
    "log_spike", "last_over_max", "days_since_max", "top_share7", "spike_mass",
    "frac_up7", "logdiff_std",
    "fav", "sess", "log_sess", "quality",
    "sl_x_quality", "sl_x_fav", "sl_x_sess",
    "log_dsr", "dsr_old_hinge", "is_new", "launch_r", "launch_sl", "launch_x_drift",
    "proj_h4", "proj_h10", "proj_wq", "g_margin", "g_margin_wq", "g_margin_q",
    "log_visits", "log_need",
    "pct_r_med3", "pct_sl", "pct_margin",
    "drift_est_c", "drift_elig_c", "sl_est", "frac_growers", "top5_margin",
    "sl_x_drift", "margin_x_drift", "quality_x_drift",
    "last1_over_med3", "level_x_quality", "proj_h4_w", "accel5",
    "launch_level_pct", "launch_decline", "margin_lowq_drift",
    "riser_q", "riser_level",
    "slope_t", "sl_evidence", "proj_ev", "margin_ev",
]


def game_features(g, wk):
    a = active_series(g)
    aw = winsorize(a)
    n = len(a)
    visits = float(g.get("visits") or 0)
    favs = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0.0)
    dsr = float(g.get("days_since_release") or n)
    need_total = max(100000.0 - visits, 1.0)
    need_daily = need_total / 30.0

    last3w = aw[-3:]
    last7w = aw[-7:]
    med3 = _med(last3w)
    min3 = min(last3w)
    med7 = _med(last7w)
    med_all_raw = _med(a)
    base = _med(aw[:-3]) if n > 3 else _med(aw)
    last1w = aw[-1]
    mx = max(a)
    imx = a.index(mx)

    def lr(x):
        return math.log(max(x, 0.0) / need_daily + 0.005)

    sl_w, fit_end = _slope_fit(aw)
    if n >= 4:
        ys = [math.log(v + 1.0) for v in aw]
        mx_ = (n - 1) / 2.0
        my_ = sum(ys) / n
        resid = [ys[i] - (my_ + sl_w * (i - mx_)) for i in range(n)]
        rs = math.sqrt(sum(r * r for r in resid) / max(n - 2, 1))
        sxx = sum((i - mx_) ** 2 for i in range(n))
        t_stat = sl_w / (rs / math.sqrt(sxx)) if rs > 1e-9 else 0.0
    else:
        t_stat = 0.0
    slope_t = math.copysign(math.log1p(abs(t_stat)), t_stat)
    sl_evidence = sl_w * (t_stat * t_stat) / (t_stat * t_stat + 16.0)
    sl_recent = _slope(aw[-7:]) if n >= 3 else sl_w
    sl_early = _slope(aw[:-7]) if n > 8 else sl_w
    accel = sl_recent - sl_early
    if n >= 4:
        endpoint_g = math.log((med3 + 1.0) / (_mean(aw[:3]) + 1.0)) / max(n - 3, 1)
    else:
        endpoint_g = sl_w
    sl_shrunk = sl_w * n / (n + 4.0)

    log_spike = math.log(mx / max(med_all_raw, 1.0) + 0.05)
    last_over_max = a[-1] / mx if mx > 0 else 0.0
    days_since_max = float(n - 1 - imx)
    top_share7 = mx / max(sum(a[-7:]), 1.0)
    spike_mass = sum(max(0.0, a[i] - aw[i]) for i in range(max(0, n - 7), n)) / max(sum(a[-7:]), 1.0)
    if len(last7w) >= 2:
        ups = sum(1 for i in range(1, len(last7w)) if last7w[i] > last7w[i - 1])
        frac_up7 = ups / (len(last7w) - 1)
    else:
        frac_up7 = 0.5
    if n >= 3:
        diffs = [math.log(aw[i] + 1.0) - math.log(aw[i - 1] + 1.0) for i in range(1, n)]
        md = _mean(diffs)
        logdiff_std = math.sqrt(_mean([(x - md) ** 2 for x in diffs]))
    else:
        logdiff_std = 0.3

    fav = favs / max(visits, 1.0)
    quality = fav * 10.0 + sess / 20.0
    qn = 1.0 / (1.0 + math.exp(-(quality - 1.2)))

    is_new = 1.0 if dsr < 14 else 0.0
    launch_r = math.log(a[0] / need_daily + 0.005) if is_new else 0.0
    launch_sl = sl_shrunk if is_new else 0.0
    drift_est_c = wk["drift_est"] - 1.0
    drift_elig_c = wk["drift_elig"] - 1.0
    launch_x_drift = launch_r * drift_est_c * 5.0 if is_new else 0.0
    log_dsr = math.log(max(dsr, 1.0))
    dsr_old_hinge = max(0.0, math.log(max(dsr, 1.0) / 60.0))

    level_fit = math.exp(fit_end) - 1.0
    if n <= 2:
        level = _mean(aw)
    else:
        ratio = max(0.5, min(2.0, (level_fit + 1.0) / (med3 + 1.0)))
        level = med3 * math.sqrt(ratio)
    g_clip = max(-0.12, min(0.4, sl_shrunk))
    g_eff = max(-0.15, min(0.45, g_clip * (1.0 + 2.0 * drift_est_c)))
    h_wq = max(3.0, min(25.0, 3.0 + 35.0 * drift_est_c + 8.0 * qn))
    proj_h4 = math.log(_proj(level, g_clip, 4.0) / need_total + 0.005)
    proj_h10 = math.log(_proj(level, g_clip, 10.0) / need_total + 0.005)
    proj_wq = math.log(_proj(level, g_eff, h_wq) / need_total + 0.005)
    g_req = _g_required(level, need_total)
    g_margin = g_clip - g_req
    g_margin_wq = g_eff - g_req
    g_margin_q = g_margin * quality

    f = {
        "log_r_med3": lr(med3), "log_r_min3": lr(min3), "log_r_med7": lr(med7),
        "log_r_base": lr(base), "log_r_last1": lr(last1w),
        "log_r_med3_raw": lr(_med(a[-3:])),
        "sl_w": sl_w, "sl_recent_w": sl_recent, "sl_early_w": sl_early,
        "accel_w": accel, "endpoint_g": endpoint_g, "sl_shrunk": sl_shrunk,
        "log_spike": log_spike, "last_over_max": last_over_max,
        "days_since_max": days_since_max, "top_share7": top_share7,
        "spike_mass": spike_mass,
        "frac_up7": frac_up7, "logdiff_std": logdiff_std,
        "fav": fav, "sess": sess, "log_sess": math.log(sess + 1.0),
        "quality": quality,
        "sl_x_quality": sl_shrunk * quality, "sl_x_fav": sl_shrunk * fav * 10.0,
        "sl_x_sess": sl_shrunk * sess / 10.0,
        "log_dsr": log_dsr, "dsr_old_hinge": dsr_old_hinge,
        "is_new": is_new, "launch_r": launch_r, "launch_sl": launch_sl,
        "launch_x_drift": launch_x_drift,
        "proj_h4": proj_h4, "proj_h10": proj_h10, "proj_wq": proj_wq,
        "g_margin": g_margin, "g_margin_wq": g_margin_wq, "g_margin_q": g_margin_q,
        "log_visits": math.log(visits + 10.0), "log_need": math.log(need_total),
        "pct_r_med3": 0.0, "pct_sl": 0.0, "pct_margin": 0.0,
        "drift_est_c": drift_est_c, "drift_elig_c": drift_elig_c,
        "sl_est": wk["sl_est"], "frac_growers": 0.0, "top5_margin": 0.0,
        "sl_x_drift": sl_shrunk * drift_est_c * 5.0,
        "margin_x_drift": g_margin * drift_est_c * 5.0,
        "quality_x_drift": quality * drift_est_c * 5.0,
        "last1_over_med3": math.log((last1w + 1.0) / (med3 + 1.0)),
        "level_x_quality": lr(med7) * qn,
        "proj_h4_w": math.log(_proj(level, g_eff, 4.0) / need_total + 0.005),
        "accel5": (_slope(aw[-5:]) - _slope(aw[-10:-5])) if n >= 8 else 0.0,
        "launch_level_pct": 0.0,
        "launch_decline": math.log((a[-1] + 1.0) / (a[0] + 1.0)) if is_new else 0.0,
        "margin_lowq_drift": g_margin_wq * (1.0 - qn) * drift_est_c * 5.0,
        "riser_q": qn * drift_est_c * 5.0 * (1.0 - min(max(sl_shrunk, 0.0) / 0.15, 1.0)),
        "riser_level": qn * drift_est_c * 5.0 * (1.0 - min(max(sl_shrunk, 0.0) / 0.15, 1.0)) * max(0.0, lr(med3) + 3.0),
        "slope_t": slope_t,
        "sl_evidence": sl_evidence,
        "proj_ev": math.log(_proj(level, max(-0.15, min(0.45, sl_evidence * (1.0 + 2.0 * drift_est_c))), h_wq) / need_total + 0.005),
        "margin_ev": max(-0.15, min(0.45, sl_evidence * (1.0 + 2.0 * drift_est_c))) - g_req,
    }
    return [f[k] for k in FEATURE_NAMES], f


def snapshot_matrix(games):
    wk = week_features(games)
    elig = [g for g in games if (g.get("visits") or 0) < 25000]
    rows, dicts = [], []
    for g in elig:
        r, fd = game_features(g, wk)
        rows.append(r)
        dicts.append(fd)
    idx = {k: i for i, k in enumerate(FEATURE_NAMES)}

    def pct(key):
        vals = sorted(d[key] for d in dicts)
        m = len(vals)
        return {id(d): (bisect.bisect_right(vals, d[key]) / m if m else 0.5) for d in dicts}

    p_r, p_s, p_m = pct("log_r_med3"), pct("sl_shrunk"), pct("g_margin_wq")
    margins = sorted((d["g_margin_wq"] for d in dicts), reverse=True)
    top5 = _mean(margins[:5]) if margins else 0.0
    frac_g = _mean([1.0 if d["sl_w"] > 0.1 else 0.0 for d in dicts]) if dicts else 0.0
    new_levels = sorted(active_series(g)[0] for g in elig
                        if float(g.get("days_since_release") or 99) < 14)
    for r, d, g in zip(rows, dicts, elig):
        r[idx["pct_r_med3"]] = p_r[id(d)]
        r[idx["pct_sl"]] = p_s[id(d)]
        r[idx["pct_margin"]] = p_m[id(d)]
        r[idx["frac_growers"]] = frac_g
        r[idx["top5_margin"]] = top5
        if float(g.get("days_since_release") or 99) < 14 and new_levels:
            r[idx["launch_level_pct"]] = bisect.bisect_right(new_levels, active_series(g)[0]) / len(new_levels)
    return elig, rows, wk


# ---- v3 feature additions (launch / trajectory / week blocks) ----
def _quantile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    i = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return sorted_vals[i]


def week_features3(games):
    wk = week_features(games)
    est = [g for g in games if (g.get("visits") or 0) >= 25000]
    elig = [g for g in games if (g.get("visits") or 0) < 25000]

    def drifts(gs):
        rs = []
        for g in gs:
            d = g.get("daily_visits") or []
            if len(d) >= 14:
                f = _mean(d[:7]); l = _mean(d[7:14])
                if f > 20:
                    rs.append(l / f)
        return sorted(rs)

    de = drifts(est)
    elig_slopes = sorted(_slope(active_series(g)) for g in elig)
    est_slopes = sorted(_slope(active_series(g)) for g in est)
    new_games = [g for g in elig if float(g.get("days_since_release") or 99) <= 7]
    new_day1 = sorted(active_series(g)[0] for g in new_games)
    wk.update({
        "drift_est_p25": _quantile(de, 0.25), "drift_est_p75": _quantile(de, 0.75),
        "sl_elig_p75": _quantile(elig_slopes, 0.75),
        "sl_est_p75": _quantile(est_slopes, 0.75),
        "frac_elig_grow15": _mean([1.0 if s > 0.15 else 0.0 for s in elig_slopes]) if elig_slopes else 0.0,
        "frac_new7": len(new_games) / max(len(elig), 1),
        "new_day1_med": _med(new_day1) if new_day1 else 0.0,
        "n_new7": float(len(new_games)),
    })
    return wk


V3_NAMES = [
    "L_is4", "L_is57", "L_is814",
    "L_log_day1", "L_log_last", "L_log_mean",
    "L_ret_last", "L_ret_min", "L_g2", "L_g_last", "L_slope_raw",
    "L_slope_x_sess", "L_slope_x_fav",
    "L_fav_shrunk", "L_fav_x_level", "L_sess_x_level", "L_sess_x_growth",
    "L_pace", "L_proj_q", "L_proj_sess",
    "L_day1_over_cohort", "L_spike",
    "L_pct_level", "L_pct_sess", "L_pct_fav", "L_pct_growth",
    "T_resid_std", "T_r2", "T_theilsen", "T_ewma_ratio",
    "T_g_last3", "T_g_last2", "T_convex", "T_incr_abs",
    "T_level_x_slope", "T_smooth_growth", "T_rebound", "T_drawdown", "T_up_run",
    "T_pct_g_last3", "T_pct_theilsen",
    "W_drift_p25_c", "W_drift_p75_c", "W_sl_elig_p75", "W_frac_grow15",
    "W_frac_new7", "W_new_day1_med_log",
    "X_slev_x_driftelig", "X_glast3_x_drift", "X_quality_x_driftelig",
    "X_launch_x_driftelig", "X_level_x_driftelig",
]
FEATURE_NAMES3 = FEATURE_NAMES + V3_NAMES
_IDX3 = {k: i for i, k in enumerate(FEATURE_NAMES3)}


def _theil_sen(ys):
    n = len(ys)
    if n < 3:
        return 0.0
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((ys[j] - ys[i]) / (j - i))
    return _med(slopes)


def _ewma(vals, halflife):
    if not vals:
        return 0.0
    a = 1.0 - 0.5 ** (1.0 / halflife)
    e = vals[0]
    for v in vals[1:]:
        e = a * v + (1 - a) * e
    return e


def game_features3(g, wk):
    a = active_series(g)
    aw = winsorize(a)
    n = len(a)
    visits = float(g.get("visits") or 0)
    favs = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0.0)
    dsr = float(g.get("days_since_release") or n)
    need_total = max(100000.0 - visits, 1.0)
    need_daily = need_total / 30.0
    drift_est_c = wk["drift_est"] - 1.0
    drift_elig_c = wk["drift_elig"] - 1.0

    def lr(x):
        return math.log(max(x, 0.0) / need_daily + 0.005)

    is4 = 1.0 if dsr <= 4 else 0.0
    is57 = 1.0 if 5 <= dsr <= 7 else 0.0
    is814 = 1.0 if 8 <= dsr <= 14 else 0.0
    launch = 1.0 if dsr <= 14 else 0.0
    day1 = a[0]
    last = a[-1]
    mean_a = _mean(a)
    fav_shrunk = (favs + 25.0) / (visits + 500.0)
    sl_raw, _ = _slope_fit(aw)
    sl_launch = sl_raw * (n / (n + 1.5)) if launch else 0.0
    ret_last = math.log((last + 1.0) / (day1 + 1.0)) if launch else 0.0
    ret_min = math.log((min(a) + 1.0) / (day1 + 1.0)) if launch else 0.0
    g2 = math.log((a[1] + 1.0) / (a[0] + 1.0)) if (launch and n >= 2) else 0.0
    g_last = math.log((a[-1] + 1.0) / (a[-2] + 1.0)) if (launch and n >= 2) else 0.0
    pace = math.log(visits / max(dsr, 1.0) / need_daily + 0.005) if launch else 0.0
    g_l = max(-0.15, min(0.5, sl_launch * (0.6 + sess / 40.0) * (1.0 + 1.5 * drift_est_c)))
    h_l = max(3.0, min(30.0, 4.0 + sess * 0.7 + 20.0 * drift_est_c))
    proj_q = math.log(_proj(max(last, 1.0), g_l, h_l) / need_total + 0.005) if launch else 0.0
    g_s = max(-0.05, min(0.45, -0.02 + sess * 0.006 + fav_shrunk * 1.2 + drift_est_c * 0.25))
    proj_sess = math.log(_proj(max(mean_a, 1.0), g_s, h_l) / need_total + 0.005) if launch else 0.0
    day1_over_cohort = math.log((day1 + 1.0) / (wk.get("new_day1_med", 0.0) + 1.0)) if launch else 0.0
    spike = math.log(max(a) / max(mean_a, 1.0) + 0.05) if launch else 0.0

    ys = [math.log(v + 1.0) for v in aw]
    sl_w, _ = _slope_fit(aw)
    if n >= 4:
        mx_ = (n - 1) / 2.0
        my_ = sum(ys) / n
        resid = [ys[i] - (my_ + sl_w * (i - mx_)) for i in range(n)]
        resid_std = math.sqrt(sum(r * r for r in resid) / max(n - 2, 1))
        ss_tot = sum((y - my_) ** 2 for y in ys)
        r2 = 1.0 - sum(r * r for r in resid) / ss_tot if ss_tot > 1e-9 else 0.0
        xs = [i - mx_ for i in range(n)]
        s2 = sum(x * x for x in xs); s3 = sum(x ** 3 for x in xs); s4 = sum(x ** 4 for x in xs)
        sy = sum(ys); sxy = sum(x * y for x, y in zip(xs, ys)); sx2y = sum(x * x * y for x, y in zip(xs, ys))
        det = s4 * n - s2 * s2
        convex = (n * sx2y - s2 * sy) / det if abs(det) > 1e-9 else 0.0
        convex *= 10.0
    else:
        resid_std, r2, convex = 0.3, 0.0, 0.0
    ts = _theil_sen(ys)
    ewma_ratio = math.log((_ewma(aw, 2.0) + 1.0) / (_ewma(aw, 7.0) + 1.0))
    if n >= 6:
        g_last3 = math.log((_mean(aw[-3:]) + 1.0) / (_mean(aw[-6:-3]) + 1.0)) / 3.0
    elif n >= 2:
        g_last3 = sl_w
    else:
        g_last3 = 0.0
    if n >= 4:
        g_last2 = math.log((_mean(aw[-2:]) + 1.0) / (_mean(aw[-4:-2]) + 1.0)) / 2.0
    else:
        g_last2 = g_last3
    med3 = _med(aw[-3:])
    base = _med(aw[:-3]) if n > 3 else _med(aw)
    incr_abs = (med3 - base) / need_daily
    sl_shrunk = sl_w * n / (n + 4.0)
    if n >= 4:
        mx_ = (n - 1) / 2.0
        my_ = sum(ys) / n
        resid = [ys[i] - (my_ + sl_w * (i - mx_)) for i in range(n)]
        rs = math.sqrt(sum(r * r for r in resid) / max(n - 2, 1))
        sxx = sum((i - mx_) ** 2 for i in range(n))
        t_stat = sl_w / (rs / math.sqrt(sxx)) if rs > 1e-9 else 0.0
    else:
        t_stat = 0.0
    sl_evidence = sl_w * (t_stat * t_stat) / (t_stat * t_stat + 16.0)
    smooth_growth = max(-2.0, min(2.0, sl_evidence / (resid_std + 0.08)))
    rebound = math.log((med3 + 1.0) / (min(aw[-7:]) + 1.0))
    drawdown = math.log((max(aw[-7:]) + 1.0) / (aw[-1] + 1.0))
    up_run = 0
    cur = 0
    for i in range(1, len(aw)):
        if aw[i] > aw[i - 1]:
            cur += 1
            up_run = max(up_run, cur)
        else:
            cur = 0
    up_run = min(up_run, 7) / 7.0
    quality = favs / max(visits, 1.0) * 10.0 + sess / 20.0

    return [
        is4, is57, is814,
        lr(day1) * launch, lr(last) * launch, lr(mean_a) * launch,
        ret_last, ret_min, g2, g_last, sl_launch,
        sl_launch * sess / 10.0, sl_launch * fav_shrunk * 10.0,
        fav_shrunk * launch, fav_shrunk * lr(mean_a) * launch,
        math.log(sess + 1.0) * lr(mean_a) * launch, sess / 10.0 * sl_launch,
        pace, proj_q, proj_sess,
        day1_over_cohort, spike,
        0.0, 0.0, 0.0, 0.0,
        resid_std, r2, ts, ewma_ratio,
        g_last3, g_last2, convex, incr_abs,
        lr(med3) * sl_evidence, smooth_growth, rebound, drawdown, up_run,
        0.0, 0.0,
        wk.get("drift_est_p25", 1.0) - 1.0, wk.get("drift_est_p75", 1.0) - 1.0,
        wk.get("sl_elig_p75", 0.0), wk.get("frac_elig_grow15", 0.0),
        wk.get("frac_new7", 0.0), math.log(wk.get("new_day1_med", 0.0) + 1.0),
        sl_evidence * drift_elig_c * 5.0, g_last3 * drift_est_c * 5.0,
        quality * drift_elig_c * 5.0,
        sl_launch * drift_elig_c * 5.0, lr(med3) * drift_elig_c * 5.0,
    ]


def snapshot_matrix3(games):
    wk = week_features3(games)
    elig, rows2, _ = snapshot_matrix(games)
    rows = []
    for g, r2 in zip(elig, rows2):
        rows.append(list(r2) + game_features3(g, wk))
    idx = _IDX3

    def pct_of(vals, v):
        return bisect.bisect_right(vals, v) / len(vals) if vals else 0.5

    cohort = [(g, r) for g, r in zip(elig, rows) if float(g.get("days_since_release") or 99) <= 7]
    if cohort:
        c_level = sorted(active_series(g)[-1] for g, _ in cohort)
        c_sess = sorted(float(g.get("avg_session_min") or 0.0) for g, _ in cohort)
        c_fav = sorted((float(g.get("favorites") or 0) + 25.0) / (float(g.get("visits") or 0) + 500.0) for g, _ in cohort)
        c_growth = sorted(r[idx["L_slope_raw"]] for _, r in cohort)
        for g, r in cohort:
            r[idx["L_pct_level"]] = pct_of(c_level, active_series(g)[-1])
            r[idx["L_pct_sess"]] = pct_of(c_sess, float(g.get("avg_session_min") or 0.0))
            r[idx["L_pct_fav"]] = pct_of(c_fav, (float(g.get("favorites") or 0) + 25.0) / (float(g.get("visits") or 0) + 500.0))
            r[idx["L_pct_growth"]] = pct_of(c_growth, r[idx["L_slope_raw"]])
    g3 = sorted(r[idx["T_g_last3"]] for r in rows)
    tsv = sorted(r[idx["T_theilsen"]] for r in rows)
    for r in rows:
        r[idx["T_pct_g_last3"]] = pct_of(g3, r[idx["T_g_last3"]])
        r[idx["T_pct_theilsen"]] = pct_of(tsv, r[idx["T_theilsen"]])
    return elig, rows, wk


# ---- GBM soup (bit-packed trees: exact 6dp threshold table, 12-bit leaves) ----
GBM_META = [(8.288704, 0.06, 0.57335, 250), (8.288704, 0.06, 0.57066, 250), (8.288704, 0.06, 0.572335, 250), (8.288704, 0.06, 0.572801, 250), (8.288704, 0.06, 0.57468, 250), (8.401039, 0.06, 0.573021, 250)]
PLATT_BANDS = [(1.266756, 0.562835), (1.441001, 0.556401), (1.058244, 0.499589)]  # (a, b) for dsr <= 4, 5..14, 15+
_TREE_B85 = (
    "c-oYC1yoeu_b>NOlS9J*k`f9?%OE1%ASEgosHlKofC1_k7={`ehR&f|=`iT-?rscP0f~9z_xJv9y|vz3FYdZ?=AN_mIeYKV-sf}n"
    "ouOrBz;Gha4D9rbNG=W(1`6ZhW=C_<(NeP@so)S8BPR<312ZRvm4z7sfkHq=G@72Bl?e`IWu`$=GqM2y6$}Q0f=DC?g&^PvDk>x#"
    "4u?XaFfJ|{Mn+a9Gz!jvhBC85KnQ?9(y_53n7bRkLk7p_Qj_7oXIcCE;U|Hd`MGS%k%;sW_K|${ggR8-32kcM1~e;*cJTl?7mLg}"
    "=9-A5U(KM+{e|dVM*N<kj>v%RWYE`jad)jEl6sMcX-uEesA~qOx4+Xb7yN)me1|R7@HFqC;u@KX{o#2e*4`%i&k^v56b^DA;_DXo"
    "$p~Y{E_ExJe;eNoO`U|}m#L@XP-Ww&@iO>&D8j!SKK=`tJOe!*f&E^D`FJC1dg0sku#PF1Z#8_J2wzx*9c;o^=aIW@$R!+g<1%u3"
    "leWsAV|;HCx;jFiHAy`<&62o?u8Bcpc*9$BkwJOzGGBOB6(XV-ei(!ZX@Qe>5#Dk1$N7k4Uu1SUf?R|giAU@N(d?yDCpOcj9Mhh3"
    "m4UlW3}umwb9mN-TGspxn(_da&`DVP_3V2&DtMk4i~4ThNE|QQe?93|<^tg33j}&Z{sJoM!CwWa&)0r*1Jm~t@1|V%CKbpySPLxr"
    "L7JRXe}OC8K<*B>aRS!jS$_0Gqx~T9;v4csA}OMYl6cWsz8t1r6EERp$w9d$`J&55D)=@aB?zeR2R89w5fQRp1^eW-8v-2jXN%1t"
    "kJ(~w|CC5Oe`r*N2j+D5y`l4e=o$lofDN!X2>5#Sl&6gQt5d&9fkun@s&=<VuX$rJ_;VdNErk}w(<B^0%0%N#_rk!0Rp4h7cp43S"
    "=|Sc7K|*67<XNC;6Ch*&;Y6S#3<$shjkYJxid<SlflzPY<YiP2@bi802O#e&F!})qJcP`*(l<212Yu)ZOB6abL^=X^hsx*%enMNT"
    "pp)5<&~K25ZSd!3Fw+YR@&&uff#V^7*ad86068VVUM4W!0{rR$T8e>@HXvge@Sg_qI)RKrXjKzPRqK8Ee|wjtuqI*h<=3QEI7-;#"
    "Ff|+p+&z5Dd^iEJSnP$ZP{8NfC#T_Lpri}f-2mpQfXO}}Iv2Kh1P(+)#s=xB>Ia#k*XcH<si{I!87Ox^G&Lcb`dcvl#xzi2zh>Kg"
    "bzUX$;*tEkG+wMg{)6<XM4;@hB3@=dK39H1DMI^?8PRg}YP0R&oA7WT+#49^2QmoYOfN7ZnM&`;oX0SY?qsN>pJ7ZwFEUQkpU?*|"
    "hp<$#<gx{`kD@DC>cwg~@t86G2%&~^b&B)GbqRg2+FqgAsdKYOE-4LX$m>%7y*qV|@<6#MgOumc5fREwd7ubT+LV0-3Kl5^SINu6"
    ";OBlX&}->C(9}d7HbwiZ7_q*AiW>ocw1Qq4h@}r;Wi|MD6dd!0eLVyZ`yl&KkeMT<(;0=rAK<DtbSn|!p8(nW3K{K(OqM~aPr(m0"
    "kd10ceFP+Z1?(7yY>z=!gCQ09kX-`g;}|?C5n5V{EGHwsuEQc$ktdm`%q#|cDL5Pg39}wK*PIGANUX~wVL$AEiBZ7R5U^GP$z1`;"
    "2*4QYSD{VzMAmpEPq8{>0=CrgpaeK7M3KCK{wJOn!~LLz^}v|bfJ1T*IPC{k^jM6|a@4mnQrhuZj_DNIUu~F?U#RXi*q>V3v=7kC"
    "P5P8WnhhVuKVkGOVRTE|G*LCEN-v2oKWM13d+8`ci~kN~779cRQ&UC*|5QK*PR}eivL<+Qu5NQ4hG5$#;NOoSc_q;Kf^o3NCji*V"
    "IkS-sT`lLYY@dNf_@a*|P(iuO{@uu?3F`Vq_~|5Kv60Sqmj3IW!0vCvbR0T+68&qL_sa&){xnlk$#>{Z1?|8Aa%2egeHJ+#jPjX6"
    "mXJ`(e#lR&$Q&~L$^zoB1<_W6AbBEk`xyRgAWl9Dc+DZB2-K%Ux?hVl!Fa~DVutc%mieY>=wKNljEvm=hUy(c?aZFf&p>YFvTl8+"
    "Psu?x^dPGJP`|yA<D>AbaIW-q)L;tw%O*|wI^VBN{_i`yKH<P-H!%8cK)*(_>im*Yi^4BYU^Wy8n+Dc8pefNn;RZk)=L<DUN&#nU"
    "fuxtm&pO`(URsF-Td$R*0hLB;&&oa4H^A*Fh21E~d;~PC6^u&*O5bF<OwIz{<zT_pElbZlpeX@J$N<V00Z-j9<AW!Dhv3d(2n^>f"
    "*X>Ea)k;^>#QxnA6}f{f=tus+Ar?XqRqN<qZSY@d@ZJyb;&1Su2e5($mZ4%~Od`B*3ziy<3j2xh^QPXbL3$n|+5#7-!+rn*!$8;|"
    "P#*|n1p-S(t9q5!$FqP0;Sk+Z?qseIo^0+l=0e6frc~Y~#!oZ_w2{=uG#%7C(a`iY$oCb<(GC#344K&jHfCW12f*?M@Mj;0Y(@C~"
    "24W9@ja?vV8<^Y$zU%?hYmkXOAp0BS^A7N7m1cDumVXR<TLUO_vwj1~hd|C2(6s|u`2iH}0PR13lpR>>3edO>94<j9)BE;;*m2nJ"
    "-vCAR-~_C&9z~fIzXufj0;*Oa6s66ZK+h=bf9U<stp8bQFyC<(?ffUO5C^vBpvouEg+pL<4zLHVbpz33@ULr#wn^ArFf2U;8Tbt{"
    "`g;3Z1NX9MA3PsA1bzonAd9rKEV;ZDqU&!$enP%ifrGVd!8kB$A6h#MS?AAX_GGW3tz<1S4yyo$WM*v^t`(^KTn0i9Eh183A985h"
    "*4Z;VfQ4+}r#~>>4dMr3eLWm2M24v-nv4Q^|7`l|HuT&!D?abS_bpf>8M4v|_L2~-HNe^sux?xYPfQ=Q^AxCz274yJqIh_vcOm%k"
    "7*V_q-yMgIPC{`Z3?-G&ntbT*X~@w5I2Qz6`V2|<2^szY`8EdmlMG3Thpg>FBDWx;fe6wTg{Po|4|J6S)6m^@SaSz;Zz8I9nS0rv"
    "$vcQXHVd)5!IDtRHd+lI@j-r^q{ris>D{RMQRJ6x>e)5gwMmBUSo-Wzru=w`hVQh58OS^y*lh)ha)2tW-b<fNjxV>!M*9OfS5gar"
    "EzSPB{!Tr<z|sfiv`j=!AHu&H(L74uU4@9r1v)K;O6ZD?SlTD(jz0l0Tj0VL@Kt1*;X7?R^$6?;k|>hN9mmzi{YmjB$AD1jSs#%#"
    "kuO%o1fiumAn_aM)ecS`g5Q#XU!jnWVxY4E%)$DKB@!T`oshb8RNNwDcMUR72?@`HlFQ*Koo6$P5e-Z5z5p<;12}pcE|(Jn%%6a9"
    "gYX<2!}4Ab(6-7MU#oZ0EL$3f9;u+64WgfmX8g#|2t9%Rg6<*<Y3pVD@X&~QAfyXS$(ezEKT;^qL)N4-EKf4bSHpL=5T!Hlm|etH"
    "31WMNeI|gRW*Pb0mzuo8J{T=ow<tv35F|JzKK%L}2+)nu&s82%%fNQ3hpTK$MPHbV0YaW^1b`X3LpQbtfrubr#~0k*hfq-s`+R{!"
    "HS@%TT^MO&kE~J%&MSw6`OD0fupX34q-XQ|JU9TmO4w2kSU0ygz4jy%f??e);8Yqzb23}?ocPQy`j}kNj(o)acleh^SSL2A2^zNp"
    "8}UQT7K+WzAS;Jp-kZ>YGGKHCk~;yPj7LP~gCTL?ViKcg1iX0>n4Cd%-)w%g8V~$F0#CHb7or85Bw}PHJ_5Nb?5jTjzX@Q91Z;c-"
    "h6;iCU;D^_uG<}<rbYf2v%V@GR;g6rWKy?!ATwml*G{g4dY<Gzoc>)rD?>tUVHbUdD}Y~vXY#u->03O<vCx1&=;e&BK<G06@ia%p"
    "9>+#J&CCa`g9Y@D3P{~=uzVAoBtxQ-8K@H5xQ44}#y--d)$s<d(fqH^{#%HkHJZb3G=6(DRom2iIQnI8U|S^gypL$4KqhZ7Z;D_!"
    "R|j`APd%Uax$v`tBBAFxrM}8WDNU($SXHh8QR{yRhByaF$cIo3(awnFsZQQ4O$B2<0~w7#jSu)C3*0&Ze18D=Y%pvI+$jW$+rg-I"
    "Fq#CJ*?`n#KvR>T9f#nQA7r%{%vk}Js)3#npm>S8p9uS6S?N(N*6y-50#H&gI|U$>0U!Fn^=OXPQ0UAo`1}2z*CdBj8}bCO67ZJ~"
    "8)JdR6mYs6`0@j?Gz@x{A`)V$ll(Y|EfC@`B;I&z1*ntX{tDJw7buPU0?mg&cOO8hC_@H-1Rt;|3p`qZ{v2nFN(SSd$tHb|TkY#j"
    "LvAiw7L$Nxj)H$y1Ho;>^rrzg!aTu_W?--w@J$49{$Ou9*Qa1)$0-mO2@G8LDjsUSCy;w)3X>=7&${UeO!WeD>A=ARu$m7E&Vi)I"
    "L-%b0WLK^S(S1jdVEs^fJi38;fMr%TO}aN19B%@~%XxD4AakjZH6r+@6OwM;7zqTjN0A`y>5%9afJnRg2NK~A4<CS0{krxg1eiz$"
    "76Ji6GMMlL|1R4P*mgel0>0nv@d7^G+VcmJ0)WH?=(i*w<rE+c{(Tk5+M=$=MRopUrmBtyPAWhj0yy>+nEM8h=E0EfKzk{$-~(CT"
    "1IjCau~{IX3mA`}tD0b?3a?`HpF$F*kpDT`KJEaOtB|%|K*BVv>HtC>hIsA4a=!tdO^A@Kzen2EFCg(Z5VQ>hu0bfr(tl31|I9k}"
    "1br*PxDBuk2h0Bo&eQ=FA>dRsI9v+&6hRB3z!)OXNdz0?z~CPc$_kVts%RJZ&mswZ%s<xYdyU%T5b?zvfBGP!UttZriJn|5N$6rb"
    "Jk!XHUs@I1lLVlkG#?h42==xkj;A5J-N5&F>H}Xerya5_pFy)pI|R~8J!%IU!3LTE)KV!h^EmJ~YG?}xu>Wa%>JZAe$KA)WPu&df"
    "V2Y#flpW&#$ys{KN51A_h<>UUup18a)<gZetZ;amx=F_6Qh1afBrX$7{s}hiLqGmO{3<~1_AydQiS;U)i6iQkLz*};dZmJPGZH<}"
    "&mPps-d4-!*9Q;(1P+=fVQOG~yFkDxB-1Yv(cPkaS|^?~Y1}v{-q45{**i0nATae?^kW^@_8-xVPwZ=hz+e;I;VyVE53Y8C2ZfNt"
    "R;i#@V@l^9p_LS_Rb$6dB&;lL0d`0&3fq4s0$Z!?jxDkd!BP*r!M<o4Q|f+Buk<JI8`k785gX;{idA}*jMe+@k2TG@kF|liU{!7t"
    "uou?4lz85tmDZHDu}kA!*qR$Y*dl`vEK7zDmRG_P>m2Kf6*;esHRT;w%HI@GddIMd<>jcsns~-ymCj~k_Zc#=U*iI>PlSxImK>hg"
    "A;xhffgFs|WI-i1X)z!BG5rI!Jt7#(#pRFfkBY?}j^VLMn?Be+uURD>8+xT$o)PT*(k86t?R;#~*HrBFR3i4C6A4Q*V2mZhgR$iQ"
    "%XRu+4<5CD+Zp$L%0(HS?W{faINg}tr3^-s_sQg=%N{l4%}tLh9`5A*BeKT{rMG(OR$Du}Pd+$G>7<B|tI4OeyC)v+$tmPbGWiPG"
    "J!SN0oBU7D=Ir6GBQkmOh_dhrnLJA-*N|&d$oso0WQyn!MG<A?RkwG?S87)&6UizcXDO1Wy_>z{-BXV%f7PmZc+~D6y;mX6Zjv{5"
    "Df<7<ZXNyG?r&1$YAGw8kliU0S1G+`wdB>)!;{(B*}qQwRd(0CmOMNA^Mw4R_phHPDP)SsG5ITbb^mDh@?Wb@_K#{kQYedIXDH_G"
    "?w%a?QZPC>Od^wa7s-dylrM_D;~ENr|D0ZS-y|QpoSxQFRw0v<LQ}|Ox6>N(GMViDPcnIRb@P~fdgZTeM>XWoeeydB94Y(c;{%Tk"
    "ikp7}vN^kY^nVFj?SCTnSK9qwKgoa5o+X=~QqbMcKBn|281Ej}l6xu9`RmWo{wX=7cJ}Dxr1oF=Q+E&d)y>^q@_R}Yj!v+Dg$~Kb"
    "|C~~cf8|bz$L{K1(<nfmx*hkX^lqMzr#e%Pj^2~quhf!{JWjt{>Fp&Sz4K71q<DUs@-KAc<12rmKKOb{QF8Q$g8b(G3HhXFzxRmZ"
    "q00W`$-5fz|HoBJiS<{Co16dkmMLCPvbC0yMgJmrbaLo^I@|j<gRg%4i?ut&h|NRyzqlOkx_MmbJ)#U!P}w{=CMVC%l2494lV?`{"
    "8czx8?%|1whss|p+!86t@Hcm7$g_v<-_6eK?;hSdrQo@L=t5DHvbn$Oad~#OclDhl`DrbA|McV*B~T~(?kVJy-PQkY>fwI{<^Ooi"
    "{*Bn5zy5sx+fDh~oRDjGC?W8eAya%f@i?W(9MyQ#&Qf}(9y7C}N94m(-qqPdN;qo&#`KTJ>GJ*|+5Mz8Wt6;2o~>OysytSq3{vEe"
    "JT^CHkB(0M=JnypyZ7YY-c^s9X-aAw-aW0IO(7p1exdBzUGmWtkImYBvWI&OFL`!%{|ZHW@4tDqIZKi8Ag3&n-yD4*@AqyV9Z~?^"
    "|9{BGqkqYSqS%9y`kRz4Wm{3es{Knao5vI{$-R`uqn850G37(an4{AxvlKs%C<H;CT|K>Wdb+yvcQuM-yT@eS*}ogm<L@ro|K+ay"
    "Y?+d)f76?MbXZFX@zGx*A*XB}ZJ*Tk{zdUJ1<uhUin+X$oH#u4@Sp(sriQW$cMrEu6Uno^hev;vlJ`$k$i21uKgksTQhHB#!C?m#"
    "Q$dS-f_kuaj%B`&L#;_6oO&3OYSq2UEU%tAF*kbPqb`3pr+>@meNI@#JWVh>)z^|`$47l4LezqJ7(-`jXE7;PMluQB8dOj%hv!L)"
    "64X;wbpsiP9lWeGtZC#mx78BSOsR68g8cdZoRkGw6-xVO%kZaEXfx8i_nO$uTMl-pK`T7nCTIdd3ep1p?pK0!p$<a}xuy~p`Sxv`"
    ">Lj+RHYq`qpKr?dRK0xH;sQe9!LzSy_>m6Y2UAQKIru#8p<ExdXd74?<uirf^0E`RaTLLIDi2XH%aynW^qoB^^O~|nPbiAp(cF~d"
    "pjm(fJVOtxh}tzUtMOg7Nv+QcCq9s)E@|4)c(SmD4c+3qrE{g#7Q{GmS?9NGNp&~AXm}kqL6YB<Vkk%;B`bsL()@-i?BANCc<V6A"
    "QTl?`DkjW^XYcXIt#BGd^EC>UNvYp@Kc=*rH(+Vdp^QNkc%pe<GJmO8eS#zjv2;hi?;~B?R+ElX50WdMgYsXxS!YET&)+ZFM{5vw"
    "sW6T{@=#T6<`Ea}uD(?0sJN}~l1ALEzPs&<+Pa1qS~>mQB0~<DPE{R^(0e6kZpz-XySNa!q3JGX$N;yhh|8~l_iH5aK+9--oA>xH"
    "SFquIw@2RF22%waL`!w?l^ov`^K7I2(0sW#Rxab>GcQjm@d$#Rf!dFi9p^cN3TlfFn+l4r_>9iopgT-*tjKet`*ooFl9ne^nnTgB"
    "v^$zxCmYG`qn&oU%g$l?wNi@BqBWuNLA(t0nuUhUS3}_-hD>{uF%N3+YDs1!Q7yiaHM{ygTfmq31N*DXxg*dIJ$Rxpd*Q2_Vl}k!"
    "3ULi}ks-vL$Y-7M&R^Q?{wcE1nG?j{b;iK|2zFn7B=gKqJ)uw~(h1f*rEG(0H?;oL_LA_F(=@s@|2}h2$5$-N#I*2(qN?z=8*@5t"
    "mf5kYA++x<Mzb&*4ZZG9EE5sbnYd>{8*dvJ+r{~O{A^`X?8=>{5vI^9Q;{EI!#bC%)MT!kM_-{5lbpz<t9o4FDYS31_8P<EnD0_2"
    "SD(9Ls~<zn5e!yqMGG6igd>;`77Rr8@l?gcUIcjFz(@4MvlcJ0lrt(an5MudNs$)>#6m?L*02A-CCk7gu!en6QBJC1udO34+FXiP"
    "(6;WUot=stX*Zj*Yqb4-^ogT%oL&RpZ2wfx9}{{-7<FeZoLa6^3gbF3Rc|6E;Z$_;O%BWKb~<Qx^}05pkI&BitS^Bx#dt2W_vWrE"
    "jSz9u@)mXT^li6qo$~$kx<>8AL!hu+#;*CaK)Bc&*6xQnMN6EIMzTn)^e89itjK&jzDDmT6{!Tmql6<&e>Jby3)Fkjvv=1oY0I&p"
    "62LeYuMWG`Sn=QPMPtnPu2{sQrOly-6D>RpwjVS@ZWiOjmwl}Z9}J&;dp}RgaMJb0#qSl5p9VCk#l3pn^X<7aKk**zM0CaQw?zBW"
    "n7!dBAq7Q@uh^hnh2jI}xZ?$vH%4HJk?K-J9L}9&|JhAZC*%u^7n7Bx)cRmVi|VudwT4{mr$Dsp*Qh3#p0h$leXh8ZdW_MPR<D9?"
    "bjdYeeUX@#MtSgS>{s>dnSPGEmHr)3xA{I`ZOynuk->i8_uKBc>t32q%dImSHA@ZA#KK2`@p^69H^;a_-8fU*HDBrLI%m{nz}HNc"
    "HZL3s5?Z-pt_mL|jXy%hwg|sCsd%pKMpEpRcp-JnH(v8#t2^yd9E-6{QOL-&k)73TZne)Or?!ti6{$WI8vT&qaM`TJ>SuRGU}xqL"
    "N_VW<G)Ptw7Ein#<V|#kki!o0cMBQwhT*B&f)=|JiZ#u#-1R97Hfi&twl_#Kv7>U>Qctz|Icn#xu40j6%H-paW&#lu7}At?>ScEr"
    "(!?{04yiUHVyr~v(DokXR(Le8tvbKIsE|J4{Y0IP9MVT!C72DuH0*vQFcj_J$-U$%F~rw|;JmBL;@?`XGAl}YVu<u=`6ylFtvXRJ"
    "tIUy#OwET0g2T{l)Sv75C=*POF6pFM;(p&p{(+1eHCA-2DUOJk!_dmz+gkGb57hgbbZW6V3O3$l+bn9b6&Yu|`#<uN=*3f06y_pB"
    "Q85$hzWle|Va9J{5LO!yO`$``W#qP}f=cXb`R%QT3CU<VXPOCY6$b}X)Uz;EWs%zcXDam$b*W;GHfGI`_$Lne{IpBK*|MiDX&lH_"
    "Ie!&K(HH75iGO+|q^z^8-;w0U4*5Fgq&d93r;bb%5iwXiVnnnp0u`@(ipGQ<s=k<)kY|$-6xX|qW-ff#=l@uEa-vau6lSYeV&^4w"
    "Ll|KGWcuj`i(TLAGtaElLK)Ia%I)M!7~}5`kjmpJOH1hr(IJ%h1{y@O7#0{g;wnO1odo$^78QoQN!`+BF8Xee=q_n!)$p&3HaXgx"
    "jq=l0^5<4wo$HIY%S3_v!^X_QT=<gUVSR6;c(!b6_Bg#_D+jb9@79;!HimtZ+V;%4Inb@SmtHM~?!KCMQ;e-#FbY!`?|84Qz5*JG"
    "7Zy=m*wU*yH!I7m*w|%3+bz^J$8%=aX}z8AA9zIM@4S+yQ<IIQ=bp7?M|uNU(&iPR*f{C#*JUi&ACoWEM5V6rJygB;o_6-SO?{v7"
    "heN!yTDGzMl6)quNyRfXCyzn%J5u+p^6na5h`DiKz;YY0vR&Z96^D|5mM04>P@<wxPoJ<M1FQb;)Iz&xSE^~E%RI4j86o=*_tQRl"
    "Kx3T)bUmE+Z*_^t;5N=u3h(vXQ*)6uv@P>xNiiy0R@J<ved!F*(>wKTPm&P;CMPuAd*OTbpv+?V=@PoVivQ8iI3Ygy{sk+HlYB9$"
    "5_18|u92T%DPwsQE^U_%V3|wP%4NF@Gn1TdZ|c8Qcy&c7!>!Fe-tl70*=Jr6EY5;~5{iQyk8Dx8!s&5ylPu-!1rg5{D(rW)wjV(Q"
    "Rbh{*SamT>mm@8Z6Frr}-G-ltgxC8=@n&kCP|ZF8C8mq%CI5)@N78ray=vvXXwk8<^vU$jc%{sh=JUL$>&6C;gz7s>E}lKF$^g4>"
    "HGZptzsTp(yE-QdYtV!l%-zfww57{gc%l7co2biemz2q*v$J$7(9)}YEG&|jE|HW}0MT0vk04zVv^{rkvRgqV`9AGJs{MdjK;Ucl"
    "6p`;S$~uj{N|lo3!w=seoda@JSNcA;E9~Q89mH7cd|9VD>*mo*5)N`AbQ-@?Z3ftapBiZN3FDnYDl+XCpSBzmUdh;AjW?&dxXsPb"
    "P)B#EU)cJkMu-e5Y`0>$!KUePMI7`bPJ!jK>w5>8s6JYba`S03-_RzDpyVcr7cIGSLH0(Wj&rT$?W?PCElfJ!U&?tGWN1lBGBkFP"
    "R9BYD4u4<Pd6(<o$t0;ZSL5=0CqII$%d}p${u?b+_A?Pp;{WvNfKOGaS%MyJt_rMj=foNhGz&a#%b+JDBg^=$9VHbLXrl~bM7m+G"
    "sZ5pG%jzL=EnoauvFvdvQ~j?6SJu=X4}3<)X6Xp*_gQqY(8N6Pie0cOd@8J=cV_HhH8owCc{25#wUt9S^Z@FkZY-mueO>xQzg;ly"
    "5;SjEy<A(=BHu?d_<t0o>^t)6<(P9rcHZjpLm#(khBf6=bh*G`&6<fe_8o#cUEu`_E^kaax()Hio-577$>hngLuw0^90viaQm<=G"
    "jVtr+wnI}B-t##T(CR~SP=oH#916vn7zzE6FH4WVFc)}H)2oHy5=XEmzp3ugE)J7ZbpuK*kBqm-T6uyN#k&@=<u$i+fam1w+GM=%"
    "(q(eqMy6TKiG3$PC+@zN;q%7ScD`n!w$tc6@Z3s(%E_OZzesOdAwOFu5P;yW^%Q0aWpEfx*527VQ3VaW_PK7j_v&cK^_?#46pKDR"
    "#3AT{V;!Ya%~j~mK927-t)2Op%44@0Ljbh}<ki0uwU~8!E0=zfq<gpOyx0AKWLn7pD>EJcY`C?y`U8IEw=+90r@EUzxO69WL5RY;"
    "K+v|35mHW@n~m3V6@p>l{&=~K*7>^Zs#S?~{R8Fx7RgXwbp=&sj;{v6LGFefW4H_obqQmj5S|oUBRlUFbp@w>?}PW3+6VfGxS)FI"
    "GcG(1a-3V=RgLq-ozil+pzk?Wabr?2E3%AsF(Vv>+9Q_<gT93DtR{v@u{VL*T*5LPBvZkJ3sEmkWFOjP<ppT&aqx)|0^v@vy6;hA"
    "RELIb*#XRN4FVe_oK0dB2nKb7PWUa3Bu-X?eRBtWxervI%90EVCh~<^(I#Gl99_knj@Qh6#j1mi>@mVtnTKJOPL-MI58A{^aH`<q"
    "t3EhKw>rIXo4?zR$T;;19}QkOm4vtx>nWXbqa66bbvs%RX=UN*sKs2Kt9OgWX00r!;Hd+uuWZCV%hZsdw(JKAU%(gHcDCg22%n*A"
    "^|ZMUl?Y`H4idI;E)5mZ#S>+(qO3;G{lxenG+XMRk1i%aM~d!D2NBg1h)$}7?QB17&~_6Y(e{7ZSavvI+xK2pFw0q$h6&-fww^vp"
    ";OU#(XQ5Ad|8l(W<1y4onA+T{zTv5PHNm0e>?PHdo{*hL9on{_$&slhmsI`ds=`;~t*_;_NSV~J`CU?P)P-*(eV9KLPz{pp<BD~("
    "x8%Z)swOX75);sgj8I_tX?cyp$+pu{s_o$}w|t<vQG$pIR*E8lG1r8x0t}D|HByfg=RG|ho1+G8ALyP<O7W7>i$xM$@ezW}y8eEs"
    "QX@0L<<{z;ui|dGRY!sC+%EyWjq5|}pI9~Bs1&=WQ7G!m4@g(2bOOEfJf?RnDwxx0Id@rJcl9-0op$z$&|Yne(Q#8#yC@EADY#68"
    "wv|%t&#Au76UY|bsGyZ*`p^)>Ef6l(^f5jHsw7xx`BeAQy+<9F7Q%umdIsMl4(Wa7(DS>muHQbA3;iG=@j%zf%{k<11B-Xsd4d>="
    "Z5*2fuTc0kRJYb(%c5HK??6cpt!BS3i3R^ia1HKvK5(36*mK*6w9ZSxPkA2bKMEQry}_<Ns)*B+deUn#$ocA<s<}|$^6T9}nJHf9"
    "!Iws{J%Tz%_syhp&J`9!+V2>ayOId19z>UeQ3+nOF#}CUATEQ60Z8u->rAvUsM7}OFLWkeGY=8rVV1crlJe|4X*>%XXJ}$fZ1?PY"
    "mAG9LDHNs5(x})S;brjUR*S_x^2&mO&f6n6XK(qTtw7w%YdqBV*%+?YWcvyAb&jz#>)7XNJrZW(@-p#$Cc<pd?w!Nk@X^JrXSkor"
    ">D-uCkjuSo>8!^>-lz((9bA`8!+ep%>48;t#10-_A#aZ-<_bA%EM%4Zz`bk<lUjeQe!nTajbr8U*Y^UE3`PbCO-B4CMoY|piBr^K"
    "(MPphEvKJSo03d&7^#Of|JJ6=g!eW7zW%@eui7;10(u}?y&V1R`Vm3>?*uds!{2AKL?PVtmXB->qy>C9a){3ko`y~p{$pQGd7Ecr"
    "r$h3a8p+-tQV&+MdyXQgd#A8zAo)#R+)m`9K9Q8^%CV$5k$VyLkv|}NK@j)*B8E;AEaXe(^jDSdHxJ}TqrIxcPX(JiL>opBc_$y3"
    "&#aB2mCd*NNo=ulQZ=}<XkNMZwR#dN&(U)7`mSE|bY(GB?+y9nO@ay^?mgk2fzsgQ*mW`RV8vU~<>Cq0c!cB?cZd-c3$Hias@^4e"
    "ht6RlvDwgd1et;Q6wUPn$pGGys&zD%YG9RZv%eRw=r&XCBzM1TSyS6nTN%I-FneWJ;qw#tCi=WqZ?DVGvXuuFMtI}~;#3`EuWs8c"
    "A%LB#*gh!TLxYu$MQEpwc${^~grD~dH@OZX=Uer@mRzxMPiaJd%UqR>0cU<6aZvc$Vz@jryvbQrL}>D+gx`#p8qtl~$%z)8NmM{r"
    "M$}5}-y%-uaRi~*yE*i1c5&bd6yN4j)~saox}>FEDE(SkuS}WR<o3-uW?x|+?Ta!mwCBoTMly`u-qJddidx{onIfmsK}SU5lRisx"
    "nuohKhPEjOq`(n(UIM{4T=$AXR{hHW1<s}7ISpc%v~V!WP0AB%0ZH<?NtampiD^RhG-)ZdbLjQ@dp%xiGh>%_aWn6Q^Tkbl_4c%n"
    "(jw*OTw}$1<s{`&9PWGlQy4$zt6c90W4K{nIi9yt4)xZKa};xVvk=Z@`PIN*bB<c7AXLIhOQY3^&T70xHL#r%4RHz=ls^-%HLM$@"
    "l`SOoe5U3~eZH)Xm5kx4&IUqOKFjiU*YqnF*688@rhX|7VGX?Yb9;MHc33dZAhGE1)}$+Kj<xTX`Aj9Kn50rcvtdPMJp7-us0RP0"
    "bfI9h>?oa<tj@Dia8n`K){$#CQbS6N^<ieapP8|uco)4SLYvFX-#$}(wncT#IE4Eh`K9?sd-VaMEKkEt!^xhrcX^ERAE0Y!_p;~e"
    "jO%V`B^C!7*;`8-gA1=!nSEay2X<d$X=hi7vs)zG(9es_5XNXOT-uG7ESb8HrDg&>x0LN5NNXH4JJxck_sq5$$9C+!N612X(u7kz"
    "^MrRQskz)bzQ^FOfoq#bNq+v1u++_4&RFSa<}ST=Hv?*n2V2r6oYm&qrX+|>*(}dib;6HEW`8o=f~9(F->Unn>ps6I_6JwNw{(}N"
    "rQlzPy7yhMp!2DDaLA)??tIU3Z(brrbUBuqcvlQN*~?~Fv&HaTk-PZ7H)Bnzr-*s_hGJsW!IJcNk7KE4K#9Z?FP_#!OQ*3io!}u&"
    "L1uAwqo<(MwKG=nc-%_(GGVn#L8I?A;lejH;@Ahdp}j{9%^b{%9Vhhb9kSF+_OLv;sDr72B|T$d$bjAxfsWt{%8O@uDh#RY1Y%?t"
    "dSi+F=jro%a(hnBCU_~)l_c2KFJ3NL*j8nxycIwT@9|ZNW^Tw4JnSq*oSE3GD{XGS{x10Bj5+aLyo<6K1DE*5FX1M+P2-TNjI5sD"
    "1l8)q@<|<IEd^|#Wzv0wqM7s3*wMw9=FW38ijYy)+6X<U1W`mNXjAcZd_GgP={V;3z74;=VS}WHgn!a9RNF%WW&N&vSY;ug%rZon"
    "&hVTcd|J}zCI7)Q>%|XE^8`-%<QuOUp!Wk_F3toEuAV0=plv>Cs(0uLd4HrgO^8MMv)tecm8H*CLoV(5sQxWVcZM+(Ze?+hQ%{}X"
    "6B_VUm$#r$<-fm_vg8eG@`tyvQ>s|H<d2rjKA2#W9EAgWE&<cO6C6_EqH-LEs{D+)ox48jUSYqPsO=Hk{d`MLhU6fog(Ju&M2u<o"
    "K8<}D-(3hRZ<7bVsc43nk9u(ZD=DT!{WQfm5o&qpw#6gOoRjwxwDTeYcD8I_{r;1eBG86|H*uq2PRlb$&H+?V{Q=WQMog`1hZ#g3"
    "j2`lq%3(~F>C$CkFhWjx<}g+{iU{I_!{QknYE9eJLkLiLFGnwWdv_UTP9cmO=qv3*N@BqH#%C3435v%nDh<)mYNuE64Uf@dc4>Oi"
    "@xSG48(slwvP<5)+7I2D;K6P!o+C}|xWb=b7}F(a`-7glWuU#=512d*xue7N1f_!9quV8lf#%Qnp9tAL3=_TH7X_WWr5Kvgm;6_e"
    "*M%S4@wH!BlDHwS_U!C7epz``RQ%i)pR`V&D|}DGIo1$P`YHbS#S=7br{^|H;%a$*oU?#ycdxge%C9?^HB+b0L}@rvtPOk0aT%y@"
    "$adxZg>A_NTy)euh_<qeN?)JY*l+&0CneTVnr4CtDUom>342A@ysTa79_^X!0ijAGJGk|*b<K=@*}az4)CZ0L9&Tk5f7LktP4GSG"
    "e>&`b%H30vE8lMPWVz({#8x(52IT-5lXZ&!X(#4iRyA<;p@LfQ>of;inHTNXS#kZM8!vOElB6P13IwH#9e}4ijTn>gv*yIy*N?iK"
    "MkO=_P<O5kz;Tx0;r%3w#I01m1u@^{(#uZELG)o}1@d!iaexZ8yD+_Q@)Mn-s+^Tr$br5Db3>y2v=ux{<i?Ru%8Jb9j_`OthxNgw"
    "JMW~jN_r#bW9iVe-4#=MFJKp$M<3~t&M@zd4*lq|%eNQX-FEh98`s3YR%D|)ADlJJA4A)v?9(E|Mf~Y2&9HAVL3hs}IrbL49C-O*"
    "RVG7(n9jx*vGzGX?eqDRB5G-{E^_|TnYW2v&B7S?pYx$2Z_Hi&@7KRCV*oXNYgq&*<m#6i@Hq=%IeAEJ_mdPH*e}E^t5zDZ#k7kU"
    "--L&Zz{QFSePtB;!zRbe28x%@sCB=2!X#^pA8`8)>eR%HwU^r1uuN7myC+{+V26)pb%*nA{(1nai*ej#c2a*3W<C&SD=ckVBGQi6"
    ")W)~GaAMOtB+=!1zDbj%P;9m~t}FPl8kY0N^0^gVr>CD6y&hJ33h4y2^R@>~O;^*IH`2gHNSRGBTX?(pTdKa^lWw2B#K=gwU8HB0"
    "L$SDuT;jhPYQ4cOi+fEs?5nEwB73GYSA#RlS=W2_(<B>O_vLEBf<6oI(=ja0KH<9e<X2e#M46NF8Il~*GAg6YLQm-K(_=pW*3YtZ"
    "Zp_z>YSN~l#`)OVou!vv(J|Q!l_<7RY+q@}kDC#R!Y>RGfeVJ>Rt9_*-`sI3C9-lsQde*YEJ^VKmz3E1fiPWk+qk*Rr7j3>2{Yk&"
    "nAAqn3ggA7j?yN>%-b^3+A<TK#v)nxqTe_bI?0$13O=egYPL7M)t>atmAQ)D33yg(RCHGIT=&_wv)4l|UtLI5)L>h*;;C);qJd?7"
    "kiY(uN{3!Y*0$txsqr;q2~HlGRvzNYt8A?+?Ys9MNPdfyRDKF7SB@KpwBq-)1jBplo*`V;)Rm?)E@_E|RUg>+-65TQad1gTyS9Dl"
    "A?NO|XmkIuhnJ4*-bUl5CWiaxHrfqe8Z|9Glu=}M_pZ-8c)6#LB>(yRF&JsY$!}7)^0z3B7abDyaZs^9X3z~g2>knl>HAa@L6$r^"
    "_u#vt7P~$ey1O|FNPD-mK0CC7ofiLH(F_TKI)z5_S$(w2jWoD+h8<o=2n*#Ms#^t#4pI5Q1;a_cf8;UcRuI;!%_x3Gwe(I;Wa{iy"
    "c&-lycc99$WB=rOzbZ73uwXT#yF_zOJ~~C0g~Og%&}+?a*k6;RZ4@XutR77DFoECS0T)Os3l6(qH(=O%f=tdmu<JXxjbQU4Y1_4l"
    "m#Zx@ow<R;yYbBw4Z(vAo_GqQ7p}nTS*p4;=%myH1GAC02d<uPGlHiEH!@X(A!4K-Sntw_PCRxsb`?No=p;TbwC83n6Fx<9^ijCA"
    "vhXtU`d;t0KVEK4;%&aP_gR+)!82p@W?W^Dj8|~-#6A{nvs6iD2%a&S!G`V(K~<VpX@_9x5|Mf#wB??RKjVn`4)pT%hrG-v`wzIA"
    "O+qv`UE)cLcuA~0hn<@UOZpzO$($BmSY=JvJV30F*c>d394Dlu;^bUPuBG!Cyqw#4^kKpa5_-sYG%3U3V)QycqDgIuAzt9r0?yO|"
    "Eeu!bql05I-EIgA7s67BsdQ3>S~6IB#`5W7T=Xv+y1{g+f$FAs-)HLjd|62>jYj=d@q>lUB-~edUe0q5c>-VANsdtoJWDAST4d}q"
    "{qPWIenM!Tp6#>=j7=;vc;+a1fuSa7>Q84_q+IWug`XU*jaJU7^ji0m9KR+p((6~j^>z0qg!Rp(oJJm+sJuWq$tT%f-9`N_3wFIC"
    "(vj&YDSKuY^|0Z<L_Zqp1kbu%GwEE2>4hTbpKl1ZhfmVATriYf&I%el#xfWeO?5|(+*^n?e=c&pJ1#LY`@Qvt@I_wjC!SiU3f?#c"
    "+<;UcFW5-!GBHKx#kQoyP{Atava2g1B<r-!lyalo^NHh~=x6y@*`SVp6j>O?o1XY&R55Mu-AuaA5?P`xI~gx3Vx>2fg|)w`9l|om"
    "$5Hm;{X&oNT#3Qkcg|d1QMSsb&&_M@Hz>yl7Amo{^rgXKSF-BT>q(at<O;v#t9r@3kZ}oAG;$IycicF~D#ZtL4iq<vrZ#Lk-|JM<"
    "*88$yn9r8&8lR4D_=R{!fs1jD%nFsn9UhV8wk1C{TSItppWBD=h{f{6Oh<^9&1A$E>B)Xa*@-~m!=5jlV=p}w3@d6rYW#`q;}D3w"
    "s2zC8b^D+(X%2QKSFMzm7^C(gHZCiZuHx?AW)hyb8sFZYA;E}&c7JSAyg9Xoh|?L#m~L#LN}X1j>8+X+@X&vxyB_uGtGF8jW`I!e"
    ")JR!}x%(iknwB+Mx$%ZR7J9#Au-QD)xtzu}F(cH-nJeDTtNPgh&NxYkc#v)O>3yxU=F{XNv9N0C9CPV<=SJoSFmJ>PZtBg^&7=yK"
    "WHy30f4(!Q_K+AcxQnPp4Om>Z<G>Iju8JtRUT+mOQY($5n;FOEYfX1~k)-UbF$VeXy7X<$%=vJ`3rgtV6=nMhn@-KL%Rb;!PQwz7"
    "tCF@F0n(-2RiC*zf4?T#J9JdPu)0w>=9$T4+)cbqsQaEN1p0Gh*`S?SYt8#|n|89^J|PF^BbJ4u@OcJx8Jz86kG^ue)1%ulOy;qD"
    "G1EHq^H-Vd$0~y6)BY<NjhdIP8UN?+r?RY%-nTwY6#XO^R}L#1XS0m5XfG?V93B~*>Mm@zurszcyKKif`Fc7v#3179MUSXH#4e>1"
    "o7g$!tTZC83i}XI1?jKe7+ct=C-m8b^t>_XUk|#SUeTr6{mP}~ebGO$?oai^ij5X<q)3buchr#QTuyuwL_1073{p=F1kPQfLxx!S"
    "R(U?x&s007z{<`P?N?_Ksh8Otpw);YjtfY|ikcVm&tGcPlD^I<xRMakM0NJec0;>sI7GOM{e!D{UTXb!Mj9zoPWl@gC`lGYYq9$^"
    "cOFx_J|m!ZdYfp=EHbF(<kZwlCE}?nc0<6uJ|xo9kO%gR69em<=pV7T5jLN<+5sCeODw}XUh+ZItM7l<!erpM7YMr8>xNG0YB@Hs"
    "K5wa3XR7gZh|bu-b1!6)K6~F|cjOcFPw6?UY?Gnosp0x&Ly#LYbd{+~<>oaG-gJM?r*B1MZ1LY>&6u0?Nga-R{`4bGMFUvX0NTKF"
    "g}Fm=_(oITFlujw+=3o}F;aC^$dkWwNu~<q2G!_?u03yVmr#tPLqE3n_BmVpJgrohJ67Enm`BiytvR({_u0zt>Ps}S;j0`T_ylHJ"
    "3V|9tRQUCSCY?>pO@5Xy%L3|*@*I36@|iM+Bg7UH%Q~)yNA?5@$%m;cOk$QiGPt5>_7+asZ)nH0#6nSBei<<-@%Va>=d2=Bf;A*<"
    "h+xx3?;it`Lj77x^VF{Zbt|nCBf6~HnJ-JzeZ{NZdvmeH4@V`XI$Q5;i$HS3viN(cFGs+5b82v5S?7|xuMQXygWrm_ItO<dcmhmy"
    "n#)pN`k;xQmZqTVX!P?O>lkgf-nYb+F<~1H{xwtWYYl1O{siQzWt>(b6HDY(ezn+vM7<NWG}xS7sJ>+3<r|*S&ZRru16Va`&@9iF"
    "y2MeoPt7=-$pYeU(fGn!*ICOFmmy6bX_${QX<f@0x4^{S(Vl8ZlhoYM%|(3#Sy>{OZ<xyQhwrV0NwM%V#r`><VjaG7vpo3?B-U&#"
    "Crsu(Kj}tB4YZ%930xQUGJdu{tkg<?mbw<HSwz{dCT>EnLGkK1QF$Kkca|?}+(c*f+t+<Q@duwN)@@>{Q)LG3xVn5g&#uA<>e@7^"
    ")jTXu)-QT4m@23Sb^tpqn4m|nA?XB5-Iz0bVwY?Ol{zl}Ql`qih!ebd&*s*Pz;3qb(P>$m`|t8w-4Id@G!SJDeoy7jINDw2J7J|H"
    "8u66ndv|ZW7LwO(3||b&Sl<+2d8r<fK~3jx!+_&&%D9F?hUn`l+e8>pwpthl&HZZV`Fxlq1dOB;l;jgPFP`H#zW|z@V`VoB_iOST"
    "Is*XpaRE$P6*A|#Vsb4^p5NB=(c6wveOu&nUXE9YUG=?P)pHJ84Y1mo6`9o}%k8?CHwQ*nz~PYo^Xzp*6pi{Qb@2FoCPt1g+7}Jw"
    "zU5Hy=l5;JU;eJHiuEhOKR0$YrlXbdrW+}IUx-FJ6yFMST>rr<H&0R<i#Q7bBjQD_0*fn|4VJN40nv`~G{5jf=6IOzjpz5@cioIE"
    "5CM}isdU6Rug8x}rIR4Kek({kQbE?DqdoocZKLO~n<bB4XyIC&-qVG@IIok_&&k}Lb~E>&a81!rF&KM)gvgMpcPF{XTD&c4!Se;b"
    "a#4DMR9pn8j`Kx&_GjGE$rihaQRP4p*l*uZq=st3JG_~`v-&(|{4U1h%i)3%R0}h^@9c}Lt8<m3`5o(TXv$|FVGbX?zda@<)Gm!i"
    "di%)CmXmV*)iqRciGud(Y$dTiPo9c(p#{X9^rzt%^+yIaN*5OFTg<7%BO0U?3=CC$#mB5;IKjr9Ygozo2jaAUn2h%Mq^@fOQ)QmL"
    "I~-+@u+!K1;E$KLx@f*E`WdTeBb%veyOI#wM9=9hZfY5(p<7XQ=8{RM7&EDJ)~ei`0$_~S;W?7eofrXe3<okSf-jX&Um0<(B=%e="
    "m=us8Zi2HYhORrOMQTy`A8%6M*r(=TD_7eWMsl53*Dz^~V56bZoQYe1dG<WjMeC`_m!d`9vM@QHVkb8N9dqSE$2hy`G3O=_G1SCR"
    "FLEE(2;~Uo-yY&Koa;is<#iO*m7>yff3`i2v^ry5DDcE{Z`yH{t)s+j<;D+(j~|Ol?iGaJs7ufgGDWKz^69_*!evSYK++PcnGSs7"
    "oRJ)S=s49d3lqhaWT+P(iy4bh>T__<tBy9=kSd}y3!@=Sluy+p_CNe{3n!4~Pxvj?Xn4m;M55n9EovpHe1u6=%u<mzBqjK8cGm2k"
    "Si9PM((A9Lr&hD{l`_?Q>T377FW$^wN|ZRSYy%OJs{W+=ZhY)9v`_HfLAJ9E31Xa<MiMZyW-&l#2D?en3^@6-q()Mu3cg>r;mXR*"
    "jjXRax%N(eHN1=Ja-^#$&}b?aj4*VjY_Ldu&?|y+mL*28;O2AUeIfkQLfpt)niu@J@ARQLRZR4Wj`VJ%oV);F^%o~Qewj<LAO%Ao"
    "DQ-;wEi=5BLRKi7(?v&|FH7%%da2Xc^XJzxp(5stFuo>M7FXvF&dpycTVN}_QJgj_80NXse!9W-v$iH9XX>fU>KDO`r<tBopU~8y"
    "dQ1#eaj__S%Vpe?N<5h1u<9FAP6&9*c*glvAxz`bN__+_=Vej_NRONoQe?I0<erxT2Ao_T2Lj&aNUe!tMYU`1&JYq4P{nfqo9lzB"
    "Qgp@y7DbHyehU|d;a*mF5;uQdA=SvqawYn!p{yWUT#YY0f>A+XM20z!M*4zRCu15tS9;xZPgm97{N9GXHr1W05`6(haN<28YnE<%"
    "^L^{Gc!&vL+JO$__~yB^g8?)x{$vcjRF8Y?m9(Nuh<rt00%_5FXKk0<BUZioLA6Q!z-@JwHPNSjgd2IHukb?R?R*8_vb34#@mo+-"
    "e?UDn=ebVNS)%=`fLD4^Qd;ZW%n>fqqJduD`9!J&KE6c;R<Roj)%p9XN5u>P)VXO1noTA>tXxQ*je@9H22R9Kk<fQvlLpY8OHEI+"
    "JrZ{~#TtnmH|wfL7CporDVX|jcwP5mh8dSC{0hxVM#*Q;FP#sMr~b&sS(m&FIe$LYPV2c{s06psZR+?J+LmVYuS4rR1@_8&k%VjS"
    "WuDsxcN{`j<4IK}kyAmDH$EqS2{e`Bqea?Gs^Ejj@fNX*o*-N%UiFHoA70+9xw8jnXF=M~i@e4`;=D{NBqg?kqmG~#$M`c!G@79j"
    "BZo3Jdo$%7#zpY@i61?YH<0_koF944NHsq!X<q+*fpnC1o=;h+DPrggi<hlx-g-Mb4c3{}XU62FIDoaY(Gq?%*0Q9j0ujX2f#ns_"
    "`tD9vn$C7<BFN@vVM#kOF1wE$ZC5knBsH8Z-?uRZ&=j%v+lDc0OT<Z)CTp=-eAKCYMwI^<3A#OEZx;?j7G`4zCemB?4;9frtygZm"
    "eJZwbpW}xAN`Ldu{B;`+!-+Ti2C?p3ssn_ky+K66ioNsFEdtKDJCZBatY6Vd5+>v2^A3KUc9QB9B3%mYttum~r;Ls;gLtJEK%v<g"
    "LVTiIIol1U=TQiC89hat2#Y2k;xa$w_!`ccFL;ZD`p3#yD3;OSY%FeT`{-SwW1b@#D0=Sr0D;(90eaP@JkhW_pY8z-tNOH(4f2kC"
    "wTz4`qSs97>+SK4jt(yuGaVnor>xcC$B_-R1?R5W^_jA=;s%?bQHe^rUD=lQ_mwEsi?eic{sj#x+`}G_QJ+o=UwAMbwbzs6U5!%p"
    "<a@gcp1I{eWBZaMJawxSz4V=aN>KGzk6u?dBslfbDy_gX+Dh~?%u~2s`eJ`+nHn*K>LG^((53FIZhz0_iA>B;0twfxWc#|^c*a$f"
    "i|>1wT5LYFMTqX3rkAyYxV>c7g_13#7n7-07tr%j$&0a|P1TUzo$AaR^c}4d+>`9U)obvGLMsy;&%KPIm|?T9p*q&3%z#z}5{DF)"
    "*(;53v#!f=MKlWWNo`4`Qom8l4ULl5&w*%`?T|RaUhaI$X(ZUj2kpU9KIGc!=t`ujfAWDp)YN5vM)e3F7(xZkjq8&h7hM-pZzH@-"
    "M~gLy>(VRZ&bIBGQx`Uc5(@oeXy{bMb<}sxZBRiv9z@t>d}Q?n1T<-1_wjQsA-PP_;y=77pjOD2mq}4zu`d<zR@3Pcs8_G^qw?)8"
    ")qw^-B_z;A@*CNEf8k(_)efU&F%hDnv#+=oDdrzWOKVZF(?p{~+N+N;?~q%1{q}k+a}ZTJqH5Q$th}f`*#C}TD~eW`jfw-*vz2}~"
    "5#J|0K;>hi<9~MJO+U?6QH$nz#>-LpwA6Kvm&<D2GF}k`t<`qH{?RWD*@syiv=}ukqw7}6cc?(A?SMmEonSSUZ;tlOLI{Ma&fka6"
    "7BhVDGJHATSCN~sT-D5w%8QW-y5*T=I;GPw%;d9}OZ7!YfiL0%Q5~hm8p+8bSLn!MA^EmCrpEH}4Tor~h_&Z~r`b%j#Sx>gMYwON"
    "*XK$PVx7lsT|CPsh4j@Tdg_TrNadB(h?FXUjuJ>}7Cvv5oRudAG!793>eXhVuQ>U1nIdRfA#fHTrAsJ4OvltmM#QtpU4JoT$@I17"
    "f8)TcADVC+r@x>>x?w?wih(q2l$3(LMUmV{2^AHC-bg{g0%^9<f`x*Tqd`DW>0Hp=Iaqu@&+{kT{cv}$D_ga7QGbJ6Yl#k;p%LEw"
    "nL;`~xS!U=r8ZKRoA?=>@}p`Pl)rKM%9P<fk$Zw0RA1d!b{5v^)6Lh_xVd6%Y?>bo*~|h{zsPIm7Mywr^vUW3EBD<%TlM%Lu|wDY"
    "$6M1<g1PS;&clgzZ3(e?i79as>Ab#85-+fi)C=0v^gP+YUwPE8=nZ1gCbSp8k^3eI&nSPAX#d*zz$gvjW=q=|^b3~)6B(n{c&E=h"
    "Xf9W?cupY=Mct*$OaMk%x#nguF#5YT5ctSXjC1Xgf^>NYS0MRhLJcc<?Y`-D%t3C_)ZPAM?{gm9PvR!;-ZkYFds&nY=HC=LRo0s1"
    "et~V#)#JOCCTEb?f-*M;829h4U(ng2r%QHMBSr0|B|q!&zHsBg<(yX3xQ?5G#r?^|uJos->0P|L`Yp1Anv`&wYE<qqqH`qr8|2l~"
    "GcgYGb$^JIyy94PrEfr3_GClvtpFhn&Zbe{ubyo6?uz#N=Q2{>;{1YoRW@vZ51l(g!mkCf;3U8+LBXWQ-Druq!W%Dc`P2%20$y3v"
    "<AVH$G<or136cVar!Tor`z^hCd>`VGVzdMVDXd+M<oNICtMHe&2cB0z3B96<L0bPy=?x`(K<{>+;6hT4jxb8>x@z3h{DyC*&m9B|"
    "oK9C2(bE7WxU{u!NlUs8BwyoXSG8Y!drqq5Cf30>-^Y6Ybn?q0>%JjTy>_<mwjSl!x5~n&2?TSOOb4lM)e_+L6)OKJNt1tiNnv(A"
    "0;*!?t_ctDytv%Og$vrykem~|4pcSgx!IP+2NU|3NN<0RL~i|*J#+fkDWKL(Wlp~So`hvRrM5F?-T_}}$NZ;wLrGCRB4&<DR#-wT"
    "Yx{nAcI%*{u}FRNDi#F3ju(=a=KQc!SC#rb^&6iA7mq`o1Qsshy}~Z3YR<mLYq5P=ty}7{R@ZNH->XPF3$wU;*LvCC@Ti@W=f5T!"
    "pz*l1KdDFW4@eXa>mRKao3N64ulfj?G=90U>W|-}`J`(?duT<Xl;G|8?w69|eOPbRSNvSOxXO&wh2ivT(L?3e*wg|z)h?XXbQmZe"
    "nwm^b=pH&f(EMI~;>w5Hs987lJ8Y?EzNmUQ6nDJ+2!9B7em|({4zAIcynFgBP4pkq%CA>yS^F{wj!J9iYAEcwpEy)4ELrxAsgKQ6"
    "ACXQ72(~j#`~9yl)uaIK=%C?e-4oHP{VoKiTFk*`X?@96cSU&{c}<0zi|@({B-ZBU|0*pVE(lw5kS_AP@euA2n#ij}ad7^0TcRN3"
    "Xe^ORz1o4@J5J`cR<dx&4AK_{rX`y5mAYI`Qd{J8)V(94)w?Ri3lNeyb!CJ5EZ~lYg}3Txw8wc@uNeBp^WZZ#uLE_jzPWZUS@|4h"
    "q|90f-VboFkSjiu)XtZVEBstm0c*SY_dV~YVqO2Fweee*C3qxQ(nZmH`Jyo|w>&QMnC=f%ToXojAG+R<up8l8i?GSPvgiw{`UWWY"
    "?^n8@A(|~POw6lAKTGO@mzNWf?Xq{ZkSUtOmffmryjPB6nEKxp;M*az_UzjSRSfOh32~hNI^GB8!|Pf>6%PRCq+o0s&JFrbpvT%8"
    "JXPIqd>%<nJ#YwyNx|N48u5#DzvE-e+!tljfLnaLYGv|9z76&b-1dZf*n_#!Av(=<gPnsX*CFX9QQRWg+^!-Cewppx99SbY<&z)}"
    "4qns^iv^k&+}RQmdBy2bN?pHTRFV2V>EihnVKoP}Jt;n?|Mawc0Z6p)qkb+V`{`>|9I|>=@6Llxnb^kXEQ!93zN7?mUvd6mtr(wn"
    "_k*{{oBP!@Bzs@;)->@!Yk{S!)ylc&{_(20<V$-ea)a6U_{=+Fy5!DAT$=>T{l8~}KlN=G$c~qvH~LLk$_;9R+2I?TXvmOQKNsbP"
    "lI#jjpse2w_5}=(ye4w>AGjo)>JD}5Z@n|e`=!IW#R?A09B7_Nd_w>Qfl^&>hgW{%MW1cR0qU#V5Pb9BB_S?+^r=TL_;~&Sg_BEO"
    "30i;Y;z*1r`C;xV`lK?eTW_-bE)!cP7TS_NKNRN}Ei6>yaPGUg2v4X2n`vCqHHC}{nP{FC%aLT<vm2^1bII~al5YermZa@$+~#lf"
    "ddk<iN0`XX)rHfNg}>RKDl5P8?F--e55lonul};A2Ny2iv4$6nS5?GmKJi*FJ}r>U#m?b3cFpiT<PY3f=#;i(KS1#TvVlhoS)gD7"
    "ieBTFt@;Mk@*M=rUp^L<tW<k~-H_S_S_yN!iim5m`A=%jV?K%fN=@L_*^>YNYn;em5#~`~+Zuu=gj%<mXxqGNEk2p~qfpjj6Jkn;"
    "iCYSPq!1pR$fnH2Nrs>Q01`B}52<>F*S<SfQSsJUMe5&k%Efa<pQ+cKVzUOgsXCy<k=*|r1;$%aG3SisU*FzEKXdx!h*B~Kzx=cp"
    "|J-2aeWPM;LgT>W@I(DEdzPy5Y#iumD!c4ry!?WkX?WrYp5(go8DZF&bY1nZc$U8RD`v?{DJMOnBqw+MIZGK};-4T{jX({&r)W8U"
    "xFDNZ96YrGHW@zja9X)dY;rr+Yg84Di@rr8*2*0`lwU41yYEM<GBeuz!4!X?2!52^I~ygj#Sq|{z3&&+`3yRKb=pqb%S-*Z=`CqT"
    "rDaBnZC7BjUj`31jb8m2<55&U(#B+S@N|3XF3NTC2M$$*wbJs;0`{D{R`ckUEVZrX^QJj}0viQiQD=rtx7%d;PmI<+6Bc))ZPjlT"
    "2Ss@l$hUr;Cw_YRSp@mrzi7m)WHU`GR>e?*3Y^RKA-SjLU|bn46m#RnL-I%k`yzD_SQBdAFPM=(Zzv<0&DR5S=Lo6P%(LM!+l9B4"
    "p9^hbHHbWrkr+bXt#SPFYfA7<ewggU{G!zFlRTA2wVZ!IQBNg*LXA@wJ-5ILuRRNY2R@~(#^tC`Cg09<>FEPw3dd5r-k0Ta{bca?"
    "bwmLvlc64?uU+_>7o>c%a}^@jFUE~tGF?3E9PZYY+lU+t2C;FJj-0oy^@?JDq)Odqk9bIw4uA|C#+HW@X9inYZF7CQ)N#rQpCWD~"
    "OKA!kUAq`nS7{utOkniO>zAv&28GScPw!~3op?k~<r6e7yHkWF|J<WY(PmkynC)fDc^^fKhvX3<c(o6+N#V*D7cyT%0N8V7bai$?"
    "t64y@gn8%b{d+&B%%V(IT!nj|H+GVrj}>=$t@IkOth5@{(j)FWk<Q0Jj7A`(s|g%CdEFYZ_GpdodyQrLmv^>HdFzg#HI2`uO-63E"
    "9_G~1fqx4ES>}JZGjAZ8hY{v65udrDjLez$HuFrnnoK{qJwBf-Jb-SAG^%*`X?lNg=@7U>S$Gf^{pLF=&jj;V)A%A`61aqW*yHyl"
    "A7f4p`|tyL2yUOAZW)oAuxEayUpMglLwfqqxHKG0pJ!HP9iE4US74ZO!uZuHL_<z<(Cxfy-%(vQxR_Mvg`Vb5p@-ulX2)(!a!IDJ"
    "-+uW`)`NB@(>Iyw%4GfxLMaOWv_x;E64*Ka^icpZZcqPs*2v_IN8`1b(d*N5Z*xG68A7j|4?Y%f#POSgnm2hv$q0{pFkwL{)^%3y"
    "kX>eVydX`q!6b*yDIas-v-Y_f56d_ay%4p+(u`wwA4@?u-Ulr7W48*A#!;p8tBxbHom)5YS9YowpfalIF-cWPBUdFp1S41H(WQBL"
    "%u9_IbfJ#2bu?az_y{sK<)z$<iyx(;*-VM10Cy~>97kuQVi9HO=1;b%iH;F~e-G=)<>;3}xrXLke5atOv>dw5_?8>z%eUCh%4sia"
    "k_@13&R%MfVhVPJe}CYvNS+>6i2C*o!gB%bfZ!DPZbG1CKI|f%<sos=r8q$beyx~;=*iSRz^u9)n`mq8AnU&X>7_n0e%r_<E%Cb&"
    "0eGcB_cn8bG$sJTf0)67bi)_B5tkG(-lv<Ai<xN#1hc!@zx$w~R(!daV4N?E!aIy{^AyN`++{(8v1-t#Z4ljvQUGs04LWM*kY3Jc"
    "*$tlHUN93J3h&p*|K&F4(}QHzYljEWSw2Ok=1@uI-{W|CEvm>@#4R+Sfi~;8F7tw&oYlLJ@d}VK_^H6UHz&j;v$gw_OWTlA=_Q)D"
    "nVyQ;!Gjo5Qg#85J}*|iSpj&)E6phSaC2-ysjJfeib%o9(Zf0o$0*w^S9Tc3>T>&pz1S&vL!P@4o0johM-IoKvy0sAx@eZ-selEQ"
    "QQ*7#lPH}2+j>q<8`68z<9qwGJ3f<^4s0Ll7O&E7W0AYiA2DlWp13RW<)ovge6t*+o^E61`>3a`&0{Lfj}7Am%^{;fa0A(#EyrmZ"
    "2&%!w3<?CSI5zy`@g&%jUv9elO~Cx;nh2bDA>-(_823mGW7L!nYx#slZrHb<+b_=8J<KaeDFjqKUzd4$iw;$Pl^r9D$#rtSZV23@"
    "LH|d=Bn3Wzm2}xE`FdO_hxuiW<IrD!_s3e=?HbC5npnTYp!R$Q3<@N_7~B0G?$~pDU4WYK1h9iD2W-fclaV+*rqBcCsEo<$i!H+l"
    "s`LGj4U0A)Uzn&>7xrotaAcJEykM@ME$)ubH=P;aAN_D_ls^_yQcL4h_F<v2x9jUWOwo=uQ<05`$wHHLpJc_Su3p+z<YDxue3C*<"
    "=(JpWRykF-hoyfFf+}t(2%%EzvFqzv6Ze|)uQpjdF5U!>&%}-&U|Ixb+<UnB_BbcJP4mtiOtRp~bA#_EPY9_3*uVToDp62(Q-s%f"
    "Z1qLAOVoLe0V7#0Vlc~ogTlI=N$dR1>Ndhs;05&SV~cNFB3E-KeweJn#f7L@hf*zD0>_E)DAjcI^0(66UlSmt<%(wQ)DMf~7WY%<"
    "P(jvikSo%!50Tw}$ppuHpkpr9^F}KY=7}$%iH^@|B0V+oq`3LtZ)Q12V0ta&JDx)LX2@s{LcSv5&22fK<hpH6axAayP!^6mY7%r#"
    "vj4h~z83W5H?sU#bE=@_BJci$tpukw)Oj1b4mV)6VZyW)1@@S7x$4roq~nys_f^dczXR5;*9vp6_{nnVY}4-7Sln+WAA<G^9g(EZ"
    "Y}??voG`%P;?j0T3kW2|k=yt0Qh{{(K1-HuMgh@k$Wl_h$Ob5yel|VT)}9^V_GbfHw}=U7d<?pk6<v=^MZV)|HLNv4UVVd&jz@`K"
    "Fp~CT1GT$5L(TRhPs$GT*7D|={#@UaFv?F618|k13T^A9@K0iBj0csXV!qccdC97!@i%bXDL+3w0<^)DO>g@6Jm=UkfA<#x<A5Gy"
    "pBvhQ{uCh{Z34|_$s#z87uE#E^&G4+0m-G#9%sCC(c-BXU?S8#V!}!GLC7qPe2J+k0`LKJ+77MHT>2A=n1kvR84vVNbJ}$N7^R>e"
    "60SGuFn+~N@+Jv_EDtx0?YLv+US_XqpxeI2fFGH6)nZOz)yTnSAK$`&rx-r3P}|Q&P#hFPf}9N&5UB*%Eu8?qDsX-bd3e!+L1Ly~"
    "I62y;mU?=ODCjSnbT(d9O_E}PD`evDO#>V1Poc}Vh*vO0DEgCzonbD&VN?%mv+3D{)J&G7B4!!mLj)qZYsmlZ;x3O8$JpoNi4bsk"
    "+o_obOe96>6NSb;ksu00@lPKPM(RbWvGe4lDxneNydWK9??;QpjInb&f$IWstl|cTB2;d&lSlwz`Pb9^?!;eGXzOEW)g&d1>i!@S"
    "u;~)I_ExS+i^%?_IsII7mjYf}wx#UObFI6$Y5&=WTqeWG)BDf$l>doyyoz2<xpMG?QeWMKWg7#J<eJC1HB=UUJnUh_p0IT;qC0(#"
    "?D5|*UW{>k*ke{qbo@Wwm^P0U4%JC^XNrb&_O=Y?xEnHX(I_KzTISgGXTIa&IB%x_Y~k&#c~Ue#B<Lhd0dQt0c~BO(QfLviDkxJG"
    "os+ZIVrq-yk?YV(8lR+T6rL-wzV!De-kNx@FR%F`33+3*$VF}`ur+`hU~Vy5vCM#*%E?FhId+fLMdDQNNBKzGqVS<T{HWuTSPy0O"
    "z%p9vbLQp`4|%HcL$~997g;n;GY3L<c#v}s33Ad`;J6SFeyG=M(J1HXZu7YN^~aN8OT^3*;HA^gU$2L+^T$vsTXaS^GJeTSVo*vy"
    "qfB!x3(91-q-NHZf!Y<y*=n-n_bj>0b^)8HPZA8cI_7*D$FfXx@lE<+hn%7yO7lpm%z!>Fh1$1-t9H(ReJ#r{a2J?kD!=IXE@iX>"
    "oLP%EQH9Na{z_l8Mzh~9yhufLkcfL7Eesjci>H){jzm%rex;1SD+s<lpXI|Bb%kIXkwwwJDA^_uL&DEGPTX~Jsav|!DVnfwGi}o@"
    "rKTYX0N*=7vT582&tB?IP)IMWSMk8)%Wy@6D^<CisNG2rp)W7C362!|PMuOqdsbZ;b?vUnFmE>H2khs$))KAx@#F~6cem@lneCoY"
    "9w#5xDB)ASwMH&YS8L{pCN~fiqSMH8_5W&G;ii<}!|`DB)fwHc4)1ODs4LC#wX@)Hcn!Bh&zT3^IqJ~P6qD*W@&)DTaZb77o1Wxv"
    "`H^c<9pCWd)?@RZfloXg+bHgxaCn_H7t3dkHB>OEfNe`M9=~HOX^v~^UeY`b8t-$OSuLpM^87mpjZA0~xHY%?BfAD_JZ}rvyx>+M"
    "!wPO>96KHF6r0?l6U|L=@R@Gt5xJ@?@5y##(iG(lY?h_%JXVVSC5L(JiP0f@Ep-`z9U>k-cixMyTj8AhEhwL+04MjUi{tWWDa~*B"
    "&{ONE>Z8WO4tMn{m_JQ!Nx@J(Q>M{vz}MAMr3ur8O6j$>nM^$d)g^YcuRx-XF=tQrcyOopGs=Gs|5^p2x&={Po7{Y6$a>bO+rxys"
    "aPNMGt#e0YFXo-MlbQ=OotcI8>ccrgx_a{v$F%a<AFP2Nu5aC0PSO;}o7*F0namD?U3%!q%NdY%*pW`$!*kU4w-K!#v(q0LEkBwL"
    "Yq?b_RFVcD7rq$1`-@PKEtNTKzzU-CH%1*SpB!E{-MvUp4w5slt^d6Wo_b;uo?}sPc}nq_)bTjR(n>-ofG#jpwiv8Di&qk@@?TOY"
    "oIKRis*)S?kuQA@pOFQX8GwdXL1!-GKr{6-C=-*2h83{{uX@w4yG&KH91gU_BI%O7EM>*E+tokUW&|);y9s{O(yc(7eICg<Wf*K{"
    "&t=Nq69m1p6XD?9mil+fsES$mBPJnvcq100v3IHc<vgpd>EG4nP)=9&8ajW>oi)dJ$`g&4S~eL$=tHRqo>OdKZ+sQEQLG5^G9CGb"
    "lPLrthF&5(;EnjNQF19yrEt=H)xhj8ze4~1zAV=GQ)S%LrQ;$BK+rdE88{dA8z<`yF_E!_`8D^3Lk!<B{eqk9lj)8IR}VX)#AC9S"
    "gUGsCCi8Mmd~;&WxzT030J0oNkWN47_M&<{cGn`ERl!(IH3_~T4q|1&9NHYxk?p(#Uq4KVJ~pOBW<)extjucZ4V>hvIY<ljn62HY"
    "3C9}ZPKF0B@iFbCMDdSK<d`nS(=Pe$fe}uA(8noJ8vjP&?S?D6mz;`V{T_GkdT@w0yX%@Gyupp|7`n`;PG=7F#TSTiF0z{!zNySm"
    "$#*k^cmwpIIp5sR-a6z&j~$lQolxO;2`t&cNUKEu@LBw--i?^~m}$<moxdibctBc(q$kKt7&d;GWGj$wGH=<j`>~j^o3Oc>RhGcS"
    "Zps{a0I82r@;p|wU0;m?!(YoDPv+4i%jP`i=;jO?4qOrY2vIPT=S>F0%@pHsj=Hz*3_A6qx(3c8Z}@Atn~&-)65#yI0234!#dhmi"
    "%~fP~Bpyy?aZ(LMu<9=|2(1D!ca@Mn{V2m^3i+bv@N0QeEGGw~;k39?fEuHk6PX-IT~4Yq6i2@MOL^j;#Ve}>I-+D}^h~JbvVOxn"
    "VrnEG8JBP|xwV|O#@(||83IHL7XuG=H>Gu5k@-Q9bP`~2JDL$#0OSdSX~$59$xTfeQ!Yic&;or3<!?QwSdrYOP>Y;7b@&YS&C?JP"
    "yL*xd&*40iohcx@gdKhcl|EwVpgEXC#K7lJwGS_$U$B1j)vL?MP5b9IlTAnaCavfO+KoK%DYc6Z7|wqoG_g$7HLOuHJ|w5PSrLkR"
    "9^$t{Y&{DEFXik74w^!Um5)3)%Sn4JCjAIcN;GIP@Mj@EWLK|cW;FJx9jwSc!s>D==@KC~hm$+(U|_r@W3(Z~Sqd-#J*SS3gBSR{"
    "rEOHgkJTg(pM-q(Mpk^Cem8+jX&|wI2zr0wEyGySO#9+|6lVf+XZda4`&Mh&hNmC^Nh;n)6rlGX{-r&#Gbn)X?Ej=Wt<qF~k)S%R"
    "?Yq1K8a8ggf6_N$KUL;(SwyqYYRVfb%;KM%<_6<FLY~fmcD$agI+;@SK$9<NP|I{k7A89v@h=z=Z);2?4p}z_V7L35jM*+pJU!2)"
    "?_ONE;i&3Nb19JZwrdYo91gv7PXdrVaG+47r>=cKi=U;j^O88(*PVVPrW$eoIg*U9(Y&zV#*O@K;2ZJ+afDBquhe;e0V#h9icL3M"
    "8~362@0z3&QeB9-4aTohZ><A?P5*FWccXosR5<tyoi>ew?3!2oqhVR}>wZkO`(aAop`wo%ZcUIs_bLCnVHm?pbIVBRMsCE*y#2se"
    "4SKM_JL88$meqmrvp44D_W09#Q0*dvq%Zhs&-!>dN|zaL;9VHt#2o0#O7po`W`cQmCYA*!s!x&PQ#zQ?gyY@WMHL$Ro`#S#{sy;i"
    "@mo+eC;C=(yzYl7q6T{LiSsf%W}z(KEgjQ)ac4P8QiltB?=yu<pUM7)``M30TK-XpG&S>Y=hEN>swOqUs&+?{RMLx*jq^y&37W{m"
    "oTg&FbaeT-QI;3cSt*|PBO{i>*?@m+KU{?kaIezud2iimIhp0QTE*2;eBnbA|G?M!?-X*su*&wraums7f66R@IZDsKlTBEuQcw|j"
    "V+6KDIeF^P%Yb8GO8hdigo3RMxHaQZ!qMr*49yzr>#*-(jd9zhT0>FN$eTUGbTRapm)^gA%&{dqWqk2uHQP3Z5b0<<f_9yeAYAKY"
    "FC2!Z&3Uc`9&<9k-Wp?Z#by1ucX#`03rjO+<2o>4zVQT~IggLMo=)d4p?uw#;2a692*D)qp$Gjh^VmqSS`Ky(!N+RHFzK9P4{8=D"
    "x<&x8S??iL9`z&m7R?gvSA)p@t1g&;a;>_(x=sBYSS`JUlFS_aa?(2D(w*jy<m_?-)vV2b7Lz?@mJBpK&jKH>653J~0Ex$`#{_oa"
    "nlxFQh<ilodpx5)Vb>t8nHMw=)V%b}a=#YD_2Bd@w<*Sp`S27wbAOC?%(SQD`Bc6$(C_I{{OsspDeFe@Os(gr(@5f5%FBCz|BS(t"
    "3gLy<z^nW?US|72TMZ9gS?H88AXqd$HkX|v&RXyj&{8zvhRgn{=T-0D0yl=DgHLEKZN|Pfa)S=h{xZ9(@+Q&&muTYoW^PNL3-l}0"
    "Ojac-Dj9pUnIPj{Q|pYvud)Xcpzt*G)j^%|ZrMX6Q->Ngw1r+9zVRS6CL{vu$9eqgSL0?&jLXoA05e*nrLl~z5%1dNu;<P_Ww<>{"
    "dFvXr82<W!d#oX~e8ZjRv6asKG6;y4v4yc}27ko9QQn1tgyA2A*I<`EH=Mw=Je?8C!eGNgFCs5rtkO^R4{h{SftHy_6V0W0{G`Ds"
    "xM?HW!`cs(mt!z^$N0o+mW7!ujh9_U0H>1(Fe~=T!G=k8ym&J1f;mTRmfW^V%Tz2tIZmni4Dm#PDd-y|zfsf>Pud(OteCVYw=4Oz"
    "I8*IA?Ow^=)_sLemC8#phSY6b*}D?(F$^?yyhNFGwfS@1VBGH0lq~hrW9Hug%JIVUUz$snzrdb%Sx$c}=Cn49A&I~4*yh|6BwsWR"
    "h#SYfK0n2OVUm3=;mZBqh?n857XilSsA#~Kta}lQYV$eM@P`kgW6tONyNH*KuzpucOx?gWd7vw`<O}z1cf~V=T?^VZ*s6}De)}XY"
    "#Wz>XH(pJb?$5zFe9yBU!L}sPH}0v9^BSH?!@5;qY&;{ywD7GY*KY#yb9t`x@Co1*^Nr!<pS4EKdT54M?0AcJSY*xtu)VYl_vLVk"
    "R7{y!&!qDziX9V459AM@GsZk}65}JKzT>nu^wu6O>>ym>YdEbBTrhD+38HWzw&nechSjStDdVBwH{gM2Ik_+7%Ysp7Hl)XgQR7aA"
    "E)K0fS@tMG)J5-%)!~MH3;q7jw^tb1KX03mfF5fY7oOaN_NxRsJYjoNVPg7t<)&Ar0)=Kd$t#_x?tc91y(;6p*G_HrOi=!elQbiI"
    "^$=yW1}r|3Ip*GYQI~@S)0I6gqpa#&cw9|>3ow~M%~i)TQb+8A(c~vXMy!0qceaEY6=-rMwQwVR=Xw(yg4eZkWu>sOy90)G8e4(b"
    "^UYD8`WtDD#<2&Dg^Q8gpK`f|mKFarS3YYL9dHvVFc!G%%k{x|H6QJ7H_82uo!Jf1nbVti-l*u>^wCR^mY+FgHr-P1H8E*yc6O#O"
    "{)GEKyv=<}9^n#JUM9({Z^8O_H3RJsLGE|LKK8&tnVS=TFK>zf-+ncI8O-Vzo7;GvaExy&IAr22mR2vBeb;Cqa>lGagwLMI|9JzJ"
    "EJB?;jLJ1h<RcsNU3)ry9bI8fGT#V^xJ8)yY{-4umR=~IMZ@+^dbS@;akjfDl#eUh;E4hZ)}b56sXu%_BORO2U*+;R%&CQYMDZCp"
    "oGt%G7CUgoWPMpr%-Ox?(%gRZ+#G*xaX8f|%&;IYm!THRwp1HXEO%~UnwCN7dsen2K@+}@nKFr!CJ>)Z<7CD#gZ%{@7d*y4&TLv5"
    "%agMN&6~GYm_g_9LQzKLlf<)K1pq_W8Ee8j2IKMu-agM*;%JdiTxN?!juDc5ubaQZ-tojgLhv|3bHzyJ$`QT;g6~HJjsXr<XCF*9"
    "bUV(m=%xnXM%4tE>$iwk|7$`Uhf$U0h*ud3Rw&ul-IGd~!{7S~t|!V*^lgh++F$DSwQE*Bo3*uJ%k<%5d&{-FgjFF)p2kEyp*$mF"
    "YF8T$b$6VKhx6YyN-jf5ra$hZ)hxK-W#UH3nEWOdQ6!|54cE|~i(ap-ZGKum^$;+-9CELoDdNj&miMf;4GFe^jl~mUBp}0yO#TQ^"
    "&5g|QS!14TOrZ314DJ2)a~G!V$;*)MNB%nJmY73L9h^94xjLqB9QVv?Wi5x+o=sNha2GfXQWu6Czxni#_vrfxBCs60XON!pH<S4T"
    "_RpWK?M!6FUh~#@Ct$?*6fdKyf&z)lC%wfC-X<nxDIX4!HEZZT)62rbsM`_ye=G<$krcPuX?{iAFybc%$FB`3i!hf)<pa#(DEoFP"
    "-(yRxmT4}T_$0D<ly@#ln?ugd&=VYk$qUryd~`%9YgvM>@VHN>wKZD4nVkuAeOlUHXGVZOVjcF~RR0rM83+M;NANO()`HSOe~RZF"
    "36HJ)mRJj{XtP8&V>a=u^WM3yJ{kvn!o&qOTPnjXS>C<j3xLzuS1%z}WuDAYeCLUg#!NTZ0mPhe;c}LmR{P8z;mW3(#KFWo`2tON"
    "?rH_QHW_TXJU9#b9$WVnO4}jr&L0#EH0P$cxpNlGFN)5`!n<F000|o4At*sAd6CgAsjUY}!=1U|T`LhabeGz>OmLh)Rx+SN{;<%c"
    "D+=0j4;UV8{?r@gKL;>;{9R4G{5s65P>~~6N^88S3xN-WV7Pg0O&)c!Uh9g6Eq%;l|MF7z0Gj>VdPxt>IrcNyg|+_6$y%IHmx$9p"
    "f=Kg_{0~ff@1&*Nq5~IPXK4A}uZb5rA=Aszcfc6NYrZ@=tS>@O)fazxFPG(F4!WZ6UkH(C%v`$Ie%vx$_&;McnOslJX1Ndd{b`v&"
    "O&fZ^_bIrgXXQ2Lk%=$>Dk6eTA_x5^*;>zGE77doSWo4_iOjec=s4^1Q4_{kZlJN{{DNbVqSl{8TU$53E)4i*4{xU1uR^nz5|M_k"
    "gx@D9ywxamSWZW^z<bq$o}~j6ZuUPL6*-VyEZFpn(-#z>e)`L?c^2916Gf2h$l=;Z4*!tqn$CJ?DRRLX8_Z&voakJ3=ju`7446b`"
    "K-fDMVt!y$m|vN%nIaF0j}YG*QowcB35ntIlL|m0n(z%3^*kCotBHSutr6h(cq$IB_bUCCos5DjdUl=Kuxq6I7^lKC<l&k>vB>Ml"
    "79W+8WhI%IvV4Iym{h0CdTTQ_=iDNz{81I&x%jvVy}}!Jn_q|-Pj{#{>7i2)s3I#UplF6Q<)ZWtS0!S)`QF3pKjgGQqj#jfI?`cn"
    "Fhajsoh8%UECz5bVq7eE4v1(fi=Uw7b@GKE!=E5LT2W6;2w$p`wk?qj5`@jP%E{M;XCE1V<MA2<!Z*(_Ii!tltxR5R9hqH+t#ae+"
    "yob9?vJE`PHjIh@Q<pz1V|<L6&ukmPJMjw4+Peckxed|%{A2!o7zbIb@C8!R*fTyZqj59B8fn2hop{1of8wQ-T$u|#h^<MD|9jqh"
    "FV9Iuop}4x?$EtFWhTjGI?Acjg`+i@<5Rde7S$=`9Z(fJDFT~YOq&e<z9f~<mtahTw>gzJwOtC@dVd_a!MdP;9{1|vtYCZdZDlA!"
    "d27Gs+oA~s;&XUoY5!Lg<TV`3)a?+2yAdII&gjUEFtuB<+_r>IFh#cHrT*Be9d?~{F^?-)mpdVHUazKS*&1b*#1_9c-;9MqMNeAJ"
    "7BBv)UJ2c2T{5R%S7UX9Ayl#8WMq;U-v3wrm|Eh*VjQ*Y$+tkj*&?SosRNd0wE9zwR8ji08Gt6#+YBWdEuu2V8+1OU4c<Xkl2LVf"
    "^}U|(-QDSTnz8Rn=RgC#igX=>5$tKHCA&Drjx@AA4D5DbR_B`?fV+XRB6g1`dh|&ySCeHM5EJ~s%sQmf0-@<Q_hsXOou<=(7*bzU"
    "wLf{s>pkr+zEPt{p}65c$BdA=4AzC8t(oGYA@<p0dMwo#uN29lfEKCW)=;>4OXP;b6E*$58!X6oFRZwBT6N9@DSBvAsU$l+TfuM{"
    "Q7~INPf&f9GjA}v+@ulGkyD^kS}nW!oGgEg^nqo5^&##lk!2qjMxK@|KQUar3WbL$CIDy++!%!i#_*qBkN(lxT%e=#M!Zuoes+3Q"
    "mc$J>eB_=tAYH#t3;`#%235H6Go4y3@FQMLqN3hM#IWD&WZEi8Frn4)=W)kAkv5*cikH9bTHjyG<UE3z4aqy6%jr&Ol<FkdBTcV@"
    "a=Ka=D>U>%-i)iP;iM2=U<0rSH@!6yK8ztB<pa)u82k6c3#A$_tQA$2Hz+5JRuy)vFudkYyxXm+@qb-KZA=LNW>Os-3xcP>M=U$$"
    "U++Z8`lKl51FE&G!XQDn5js1UA59$fD$X4JtSNW=(NLaeuGBaC&sXCIR0HW(1m~!U-c@(o(<JE3f_!_VC>OcPmTHWfDM1>Ff>4I{"
    "nfB@Mu3#skNh2OyFeegy^GgH%5^8w;XeF3nvKQL*443KDWC%m#GFX?37(CzIq|Qdr1{*Iphi#foEsN0itLu8_NpxP1>)ujSC6`IP"
    "#cg=u?#29WA}N=>by<g^9x{_985!H^x<<q+-knL71dt*pM?X>@Fg@ei8R|bhR`Hk%d|?N`D2BumZ!hk2$xMiN{vw_p?Cs7+jv8L1"
    "7`S7poanjQi9r>$at++6$CDO@h?iuyByPV0u&S`>uZ<SxTt77I{?u?5bkpaaJ`$q-AJ0ES!d$$oWdJ51QIgzNII}o2?WM3$8uJp2"
    "Vox+`%%ME*ftV=kF9=bM$67X05QCe!;0JDYw?5Br#tDbH{uU^r16{<BD;x85d(nFHYSeAuZ-#;a8`)=5M;{`~>Qibx?2BL0DVmGc"
    "TXHjfuZ9@;hF@0moMmY)uu4z0GA4gGuRd=*0vkP2Bpz$bRL2wMi<wby_zL^X+g#|Agy>z{?A76trBbP*&HM}HZai$n?7+ryC|T$+"
    "s(IXZYZ~UzGY<ME4|>Jw?Q5dMx)c7M?5~IXt2O5Hj?ng{2_8qr0;WI7p`N{A88|y{1hqA%dJZU6_Z38~{36hP9Q*STx|F~NDI7-k"
    "p~hm2&lvAr1-*XLXXE_M|9;`mFHq_qig(ipt8NLLYpkeijqwJhfGTMbSBxU_FQc{zk!^5bDM4Lq1MWbpf^LuWgKGm2za_AQt5XLZ"
    "hLQo(tHqd7XUMHtFZyr|w_xLXv`4!)jEC!`A`bB{hr+7N)m8^k6p(Y1D<u_(v^;c}d!%UqB#Q*w31a1a%5{P!j8sN&$Ng`OS9f>J"
    "(BpmSyq$+cvCt{fiAhJ4FldPcn|<h{{2$-M+t@{;QO7Zqn^w~qY4^2<A8q*n<BLvrrsxMGBD*pa9s{dWxhHPJRQQ8R%x7@wukb|a"
    "%^w<Derbd~1(L4jm>%^{(2TGaXp5Rry^U<Jyvt84(65Cg@u;bjzxj)s8~!>p*rd4xc15^1%0<<LYFW!IZKm81vF8Qs==FHSR?gNV"
    "C)i08g5AN0A%w&ymD4;|*=zEJyw4?2UOpoXTflzA0FUCI47`s0;E#jEfoZhZt#ue{_iFlQqrq;lW^}}X#SF_ncZyO-W>kM)r0}OD"
    "=J(5SHz>0PCu64>yAtvlOv6tL&6|~>isevT7#Yq(4X8wEhDh>E;a;-@>V4#aOiNH=TyhXJsZF`E1JzfEb;%~)D?Hx0!;%_F-zsd("
    "9cBtNvy_D;<^yYivM9uTvaBm!xs&xB=rlWudtuv6l9&QcL8O18(<~y7vW+vI;MDv=v=gC6{h=HVopP#1%ky=m)fnfyuv;5+rw&&`"
    "R~QwM&G9rsgAIFZe^OFP<ka=u+4erHZl5fx{%3()Q!2pXjI${7tQ)3Nv5|!I=uL__K#;a;zsOQX6AP(P9B6Zx)G8%cc1@dhhIIj_"
    "A}s8}K-es!<QJc%((`?b+L@deSh3q4pRVe$@<Txz?E^R4p$*WU-7kPWRyRs%WF0@?=EO5ZK6AhE{>@+Q2te`GFt*#xgNMuqb2#Lq"
    "e*Ugv78Fp5qOpA{v|odi-S7yj#Eo$xbHkf+K+`4jQBt{hnG!=ljOt&FmY?kTej(^}uj0>VW(4;d#genxhJ1KjPxd}%&4Iad<`@EX"
    "AxdFU;N#kHI46K_oQ;`z$iRIGX7UQpvr$jhe7rw~Dx@G>82*r=j&`sxE{{g|egVogBYBDoJzRZ9*gfP>jH=34%g{lNzKlM$ZG5xZ"
    "T5;Z8rdRG|DIkOci|0lMY`7jzQ}O$Tm-H=IUyr9)_K9HfOI^mvbne1$`D>ZF3=iy_PX60UmiSp}dk6ccdg|Uqx>0#kFRRJ4YwEK4"
    "bf&8wr?VQ{zlK_|m=k;R?lbsPM+>`nHsuefmwl01SBQnW@R8?bEU40#i-<@^>VOf1oE*kkUVVay>CN-}VnjGAi+S5E0ctMcGzQLm"
    "bNuzvQlyA&*QtvOFgc?Z+iK$V-UWxBWprwyQ|+1gCC1JC%@-4utFN-OdYWS0rwh9AH9!M9K!U;;@_-d0f%_#?5;_}SGb%&H-o*B#"
    "uvl|Z+;=g-6qGXHX#exkq8Dw=ARgH1yj~r8^p#LAG_S^lay-!En995KhAuNh9?%>;+i55khM>f@_E(B~8Bsd&2)jRO+2g|3&lI&s"
    "=a;?4W|$F3(57cEYI)f7XO_u1KUq@WJ)V5U8Jvw`jgIf7%pwx;C)f2Ogv(eLb?HB{#pleAC*?TnJg8Bvk17$jKNCtuSQYa^qVld_"
    "YTok?pO?(47*`b&KhCD>HjngXv*j`Z^&aa+z@}2nkC#Ul4^3Imh9)S+u~%-zi(vdBVy7kE-R1I%kqP72*%2?eeWHcRv~B+AMi_mF"
    "3H13*CgKvzsK38TZr(K-xef4Fl?K?ozx$BI()L){EsTGN8r<YLOq#x~FHdq?V1@R4b)g!3%@aKyW7vgy|M(x9TRqC7&Wv6?Sf-g-"
    "HR>R%*I8a`oMFsu`i`FXB?9Y5uiV`yQSMv3zZUTpzPATc0ZCyPGqRBm;Jc#Vp+p7c?elJCa9HqYjCTcktyGJdCnLIbMNZo_ffJ#}"
    "#IVsDDkL;`JZq*tUhWQaRXc^!{Bg{<qi`%?LQQlNZ_ZM<CBwK^0JO>fd)0YWNs(PLkMh@Rtx}zlS~wbh=W{&LFb=xy=)xY+@l+4M"
    "kw`vz>r;@506kSa*q;?VdmCupK`#w8|L)d=pz>JNU1YLYHPJ#5M4HI#Ua^*OBaSP%=-b1BwQ%hbNA$z*gmY<;d(*A_=6KqZ!w;X}"
    "ncHy2eAe9bW4HTF!l%mT4ihN$Lnm@!AZIf=cs^bUo)y%>$=4J1UDwRiiM!R<&Xahe7PCIxnU>lDP|xNb`Ec(c0tU-G_&B<L*xY7o"
    "HmG+HSq9skg!I})nuE@n)`#?(VD&+4HFQA>&diz|sGgwr$Alfv!tsG1{DscB;%g#78Cfm%7?l-2$&nio{b8d?5Ct?iWyB%jrpqk8"
    "V6x5kN0(OQOXt3e2>71TXW8`JA5)t|{DqkLY!2;|HkpNBj7n5=u%u4T^2xlV$-grByO4}*G1<kIMuj>L-*m}pgUG{gB$2wph~(Qp"
    ";~9J3<X7-<G52*V97+3;F^l*j%>CNNzwXkiZGkg+g38%FFEQg5?xGtr!B6%3z!X`}DAAr6)Ix2|Hhm@<Nqt_(_;vgjihvWyqGK`s"
    "!V@htB6A<GOlw6wFc@Hm%GZ#EMO&|C){iPt1d;N)YG(dVbH?sq;E?<+Ind>ZlYiIU58R@c?|^QCrY0wwrdjCQiTT!hk6&0wFDS6I"
    "{pRvBf4ob|HEC?4xh%3CJk8Q1e>O3ahJi4rZ#O(|;AwTY4|u+-D)Dumq?R!AdlDX;pxgL7Qj`hrGl~r{Kl-AlG~o}daxJRpsxB8`"
    "&^ciiTCeRVBr21LhBdR(^}xW2%<oqj)qQ5`PPJp9S?w%32R&w}*r#<U`wz=VLKc9`29+c>%5TZ+XcTr4=Q>uh`uB~bTM-|hVJ!bt"
    "w`7qI+2;;|X|P1d^kO)t7CYxa@!s=-wtltlS=^`VkzZG*))(pRLLPIXg<+RS7wC{P?Zz1rrT5~RhVOyMZSJ*>!0-wg5SN^`Z#b!%"
    "Db`B}K0B9{s7L;4vVT=!(`n*R$+KdsW!i<hzbp&bF{_3m7E?Soxu<SfeOxJ>*yf!Z)NI>7@!|ertp>79>_GYOK@*d5k58WE-*lfZ"
    "n~*z|X9F<oU#C=uAZ^`U%&XQ8zvkkrhleDJL<psZLxIfU1PVU0?H6_9R~!#EGTPR4)8FN7J2eezQqvLZq)LeT$ed8}%&&&9T?<@d"
    "mlC_{_qsUO|9zv*5#;+B+TyUWt+reijj79ndT)ft%fU=dvHS%k`%E-6*l;awn44I+xQeVj6id7AQyB(x=S+j#xkk~><-aYMwiBCd"
    "knaKI@!wECp>(35Q$2{OugQEZ`e>Q+Cm!kEuzx1x(_tgfIh?QEw<yqU#sryaVzU3f<Y>3m?V(#4(XQ#6l^{nS<s-KICU_yK{egrr"
    "n{p`0aHjm8$@(h(!xQtLH^2aLQ=0)kc|HBF7YciYljc=B^Tf!y67VGh;l;<W(*AS8U$Y}uT$J%Y>OnUJwRqIASXRh8doaG+4XRZQ"
    "t?!ZVR%DGmF<szEQE9(uJdEwrvGaAeWVQO;HX}pTRlx?Uk6#g_TAij+z>5L><^0(he*!M{BS_eM?<BkL9ve;1)FqmvDM~8x%;(+e"
    "Vji{;GK>$rT8FJ2doC8u{osi18$VS;F1_C*_HKOt8Ci}FNxbN}9VkKNXG*<d{oN-F-P7H;WOA)MYU+f<7NaLiSK^w`D}QTz&6sfE"
    "*3E4D{OFhlA$9!zVXSitij|t_`_A3*EgIm>kl5kK=78Q?tmCrDK6|c}#V~}WA*wBO2OND4I%t0pgy(_8(VMN{?+KQz$a$ZZvVf2="
    "fvBoxd<W?RXGIOD#KqhBH(!Db*tKl((pvgF8B{Wldx<ZZ$A2+koTuXJo*=@7?2d{}hEt!ZjTmna${VBeq_px{FJb>aAy7i7dmn3M"
    "Z0IaIj4HA*Td5mJC$4EuXW)#vccKIj>L1QzZq=jtk0*#77>ze>r=~t^`IsG%%62V+y#xVQl$p!m=$Ebq-}ccycQGm)Q%BqhLKVg<"
    "9Zn!nJ4wTFJFw`8*X(FlVbmzp_7Sq7J3sw5VCo~3c!!;<iZg1F;@fCiPo!;u7Y??Oqx^I;cZa3e2@Yi9Wo@G}ZOBD4vhb;<$hTH("
    "hVEVcCXw3FCmtc>8>0u4vB8ckxpc%SRg&*?9>+r6o2W+4@;S35IViFz9YN@Ch1K3Ao>7GO5b)LDL)K;NLK0T}R8EQ)ZW_}Io?!?i"
    "lj1p>Kf)2#C1t<6SrHkyX?s(r1=^(;IIaH2FAMPR-6pbaSxP@~%S+PtTyt_T`R^qHCH5sFr`qNV<c=j7gN(T83#4tgU%1zs>m|Qd"
    "hLYZjIeIy=Af~vCvLsQ$lZN1NS6QHe&O23rRA1PWXOJsvF_|jBz3YSz0vNY!7{Lf1=SOH>{TY~nO6p(U-9<Ra#ujZ)v;5pUl&ILq"
    "d>V@NdU!hf(19+LIXwvc&$KxukC{2EeDoIfbSHM)2;gy${oikr*h1b=#!I@9bR!L_Gl&WAh@1J{V4oH+W&vIsJq+x`gZYSCWn7ex"
    "U|&njS1?niy#C=ASbuc$jGXTDjc)RJYQk3{SJ)JXHcDGOmMuGk@3M8c3GU`tI`B`z@!O;ZH3F$`WZWs{`>MP96<E7B-0~bMA>k?L"
    "d(pqt!We!?1q<q^ntL*T2iVZLpIR%@*}WxUanxk-fSWoiam+VhQ^Se88?C6)P|r5u`s9_Y&;`OMIN<O`hDu2Eh!R@0LWO-v25fh{"
    "iuXQ&9|0eqtc13WrkX}OnS|X(6met0$GQia?R>WrNF53`f85VEM=<d+d>ep=B?gjy$Vo4Mie4+@_hVrCWQjjfrP-M81@u$fFS-*Y"
    "%@V;s<?)dfB<goK^9>~{h>ql*WiI1CZ;yAMGe5*D&~J9x(y4t}IG%;eOP4&^tlTW#0QjyT)-kG&jEQ*`6kG;GMG#PQ4c&{<U+z9R"
    "3MLG(H+?ap#(&VI;Zeq!gyt`K;XfKgt8|1Dn{a{{=L4Ar9m0oB=2ksC_&SsJTOXJ!hy91FL}Af}fDikPx1tWKE&;fam^Xgt`*XlX"
    "xO`SP{P>23MthF69+}xhJIPr<Dn<7-B}o08WEPwMKJ@+$Ey$1s4psjk{sqW<lJh(#$&&I?)|ELRw9m@4<%keS4;4B7j4wRF?r}f)"
    "N`v{Cq6LH}AjfWRlzc$hayHL4?Gk2}ZKaubd5$RJnpE7?-|nEA)`RoX;y;L^_3b;OS()C(`@^s_J2FGclKsu4H=|J|(yzIx6jNmA"
    "`mpzr39vKJT1r<(eU8l0-uSEls_KqUK;#o^<$LlQQPEzbLdUyz07iloly~)E+nL{Z*zn<rnXjCuwL3c+*>}Z~t;%T1>j^5Zfwmj3"
    "mId0P6zAx*e73-Q-o>jkH@8zJ`5O#21ESgNnBWL^)~wbepTduwRP0I(tgcbn8xiW$QX@fFeap!<L+8HB{on>*WY$9!hg=n6<($?R"
    "y@GR2nwvkL`zB@rFrW>DG{3%RblGmP!(U&kx2eeq4|+U@ZAWfKwq9sQ!J|}no=qoJXZqiwOBe#`g2UtgGdMXv&noNyOEX7geo9QZ"
    "91IqbQV&@4NZP}Ef)?>2SM&6Buif7t*3IBF6}=r3l^Y5S>Hnf6d|COj+N;-*%eGUB>ScQpRGW>R{dkj~+IYiTO?md<Q4O{sD7wI|"
    "(ennbXY$9Qh^Jsf-_gC;CjX}O>#=;Ts^9>bylJT13+K&WuCG9XrUFM_;V8`&v;6Yww^wifK94%{L1pmGj)%3>pO36_0BiAg7aXTE"
    "8!ahn<ouXxsc4Jwwn)6%1Sqb2DAwMEd=m$S`2Ofg3;UftBmh-x1ciab-;UPLY8FhNu)RwDnfEPs!v~`yZEdBjQ&iiq9SWMCpL?Bl"
    "SQOl_qSrE<6VHg%{UL+@>qOD~cjq))ZM^}G_pIkan^%yxZh7p~VphwXMNvv;W=$4j_nRAgGRU*1miW?Wd)8R23wc@E`ByhY{FcYU"
    "ynG-ayTt=Ds$^obHREzty2*>Q(T~u<79Kdd46#FH6O4t^X3zzb!-wurNqI*<h-jwF$oVE&NzX&eS?`Uop2J9n3t(;#ea0~S58QqC"
    "Et;Hfx>@hiufaTd30UgRx2SlJ_s560On+loOy=(A=g|cp7jN8~?*M7V^SUa3Y9T*mpBfQMKSO7p!I<!s(r#;i^ogHJ%KvUO*Yip|"
    "uQUR7<Rn(o?3A1FB|{o;&7*v$;KSoO@Eb$%Oj%Xc=~(@YvT;{2)utO<xqC9<ry`8h7bMxg6g>GE@{<wy<|Rt+;IB2GS2y@zzqCD5"
    "hBE$nrhPILpamX8`K3IY;vkSX&iaJV8pmVd-Q7~$C7t3-J^0krJE53$FSZ|sa!IRJTbz;dx^wHcq_opAb7tto#Dds8_a6Q-+A!sU"
    "R&+&J^je|E`b(cllSzJUNcx3>-!yWSV^n1!GvY4w=P(rZ>eq=1XseCc18;vnMUti$%<$$e2Rm;y8SdLcbeZ;>B;zPF)1Y;Di2@i?"
    "%BFr){b6LVN%MFV(Rk|&_aJ79>wc3{x=!c`V<E_FU?2Gb9feg>-G6AP@|f@Vb3;NjW*-{2e<o{sJ2^M6Y45c%Wj-<!gV7g-dQBms"
    "y*(3Lquxax4Sl1nm3n4BXO5Se<n9oLZ_4-=Q*`&TmIn1!<MVr=-J8|UE9*MNHxQvmfIl~BrOz67I79Jtz&Aaz?@*K!^RLolYDZ~$"
    "?*rILQ1RYXqm_BnAAg&6)O;T*chNHpOihhveJn%^{1;DJTOPV!;sJ#Euxjq0zW=2Zqade8Q1rKQYbQ0D2be=C*L^3K`15ijsTf^p"
    "+VXSmGmT9j${{b-$s!F_eJ9P+g%d}>!VDc?@U--yN&IIsGu%tWc3?ESmNSFDv&b69QTKkV$*h9mE_#>fM1mH%*vJdxTR337{W+Td"
    "GC2c|Pi9Rw^LZyfKAW^g&zYFgMWzZgnteIo{ezS`TaFZ7$XNpUG}?@vt!yH)`M<0P!DRA|!a6%W54s{dZ8A>ti9I)BJ;Gb$Tf@$n"
    "9-sL(^Uu~jb-OVDhmVd+fQ?E0Gb8f|*KX}2^w1D)raeo+Fn})0rWoC5A1;2ITbko(4FkFBHl;F!8QF#{{m!(Io=hr1r^*4?R!*|A"
    "u?Igm=+$0pa^ZeB>W)Ei`y{@Mzp2>2AodVijcN{Tz~&>E#VN)z6No-A-2X28{{kll*!k>vLD}PlO*RGC>2&~TJBCyI`VHT4#a|y_"
    "ItWZWXX@Yg8$FI&p2Di%B|IX#8~#G3gaZ2gM94jkkqEFepz5h0IzB$b4`IO60P~O6mMvvF5WiB6LAGq34^Y2{Wn$l<=LYP^+chf("
    "9Nhup1He64!qa)}MF$9YseDQPVcZ|JQ)25UdGsMV6;fX&=>0d7OYFBh0yNj|=Q=62t@TU&3QoUgsb<Cr;7Te4^tIvtq94nL8$*y)"
    "$MqhVZvy+*ew*e%^;H+<s|A)pLp|_cpOwC;Z6HJJUx6W@=U-PIkecY_f%p$1{r^}>WInt--`lOC0@wqQRe|^M*xW(K_l-jGF`2g2"
    "Ahl3IL{C0Qj%55J|4e!$TT@*PLfi?mJZ~|*C@$c_f8wxLhgooe^W}T;cP!OwzE786<6V3B>%!pmA^pMLi(4SZ0iInOndk$>2lBpQ"
    "4=3-Vz_8#RDq6T96n_dRy%tWH<<nobLjXRG220#v)RVmy21Ws-+xMfXY4KffRUqt7-K=C`sbBt;As=Ky{{K$El4A)s;=P}J9|ATz"
    "e{22>+CSlNn*<QNH?kPbaiHNVA1@$2uR(x;@O(L#pv^sq2l|8KFFNV(DF=9l`A<8qzrw6r8}Q5I1crrKRKTeB{Bx&WNAQHAww?Re"
    "d`(oB2CiPdYhYJGK?B5mkMVs}0HDAtpF95f+f%Cqj$8yJfW0|>Xy|s;l^h`G_whMkJQQK!xu11qAZ11#Okf2it~@~ro&l=by(wR0"
    "@VVX{1D4K!6D;iWX~aaLe-ixLy6uOp7atq2{>Fv^ykSO0gPnrGK4LnckYgd+eMt&rdjgQgieX&`HoFnVVD49y&#geB-^0wWwl^|;"
    "T@*kEHo0hRfCj?kx(T4_+ovOTK<=MR-A#4bXMvRkAkuf3CVc;2G*=G}S_RB}41%ZHr6I}N_W$Ny`GWx#GCr%b$^d{I1D-kRbKeuH"
    "_s^$&9X8%tH({M^{}J?g@?$yeDZ}D5K(w9Y^w)&UZ+?Fw{~=6X5eoP3D*#mN82f8U3`l(oHXiA12W`SYmqQ<OpWi~(gqC}s)gRz@"
    "$RA)F7w~J{8U&xLSEvb!8}vUSzs=|XZf54CWV=s)=w;dY-&#Fjp!prc@5$89zhPYh;pEjo3TUTZ!k+7WHibz9;O_zd|G&{Yd;qrJ"
    "VpPKfBA=fBy8XYS?M2!2Nki>*==phl3(`Iru%Ck=KTLQZ34EMeHkbc<W8-yWdl}*Xo_~J1e*T99c%ulc8DRgB!p6LX^ErDeFr)mz"
    "HQ7xd>|w#+{o{D#{rz8LW9{JwO1?5g;N>@GYNNjE@E-%lUFtPgCH6cvN?@Wx;OM~z2=4uZ&3@yJ!M#7p{d<9?ZT~ZhU-aG08UD7-"
    "!wTR;lVRYwlqDcxP~o>6{RTJ`Bv2h}v4X{&f$+k40=^6K>%!(6w7XS=Tr<E;ir`Hfds`A|)k7cv-5$(e!kL2vD0AHX`8r10T@9SR"
    "_cxC$5c&n^YeN~p!F&8)T30TbR_5Vf?pPqd!SBZdWKkU;{>|lki=9aRLDf$mDX0|++y)+bpP{cI)oLO1uc+mj5Ct4Jd8yt4ka|8+"
    "pw4?3+Oofq{oj@~7#7|iJBAiZFkYzCV6audJe^-6Je&r$2I0e(wYQ4`5}l4iUlRlmws$|b^+JKLTyw^<%voTkH+35>z?%<l7%XTY"
    "I7tQ8d;sQ_xx@ee{9HcV{1q}E=%WOWA)ov?x$K4DuS&jPcRk`)WQ>iz7`|RI6yS_`{}Y@){pWgU+n@p#-W<#+OJH8~gNIiGpzLuY"
    "2I$*VSfIvDr2e76)T?F+5Lx8IK->#Bf>N3fWFYNzxb(rN%oSip-XFOQK%Suips<<inIqTrdGZ}TnTWjvj(M>0zfURvO$vTyLVgmm"
    "pP+Zj4z5LVS|6{K0IoxS5lrmh8Fu4)pH0d*15#Z%L|wv#L#dq#{>R&ZSm0l7-UdG3dOO@2cw_8k`Wf~gk5pjSzua@^zd;b14eS{0"
    "srB;{AX9vU?8Dl*e7?^Upb>O_V0wV^)uFSOACB6$5d"
)


def _load_gbms(blob, meta, nfeat):
    import base64
    import struct
    import zlib

    data = zlib.decompress(base64.b85decode(blob))
    counts = data[:nfeat]
    pos = nfeat

    def varint():
        nonlocal pos
        v = s = 0
        while True:
            b = data[pos]
            pos += 1
            v |= (b & 127) << s
            if b < 128:
                return v
            s += 7

    thr = []
    for c in counts:
        if not c:
            thr.append(())
            continue
        v = varint()
        cur = (v >> 1) if v % 2 == 0 else -((v + 1) >> 1)
        tab = [cur / 1e6]
        for _ in range(c - 1):
            cur += varint() + 1
            tab.append(cur / 1e6)
        thr.append(tab)
    thr_bits = [max(1, (len(t) - 1).bit_length()) if t else 0 for t in thr]
    feat_bits = max(1, (nfeat - 1).bit_length())
    scales = []
    for _, _, _, n in meta:
        nb = (n + 24) // 25
        scales.append(struct.unpack_from("<%df" % nb, data, pos))
        pos += 4 * nb
    acc = nbits = 0

    def get(n):
        nonlocal acc, nbits, pos
        while nbits < n:
            acc |= data[pos] << nbits
            pos += 1
            nbits += 8
        v = acc & ((1 << n) - 1)
        acc >>= n
        nbits -= n
        return v

    total_trees = sum(n for *_, n in meta)
    masks = [get(7) for _ in range(total_trees)]
    nint = sum(bin(m).count("1") for m in masks)
    feats = [get(feat_bits) for _ in range(nint)]
    thridx = [get(thr_bits[f]) for f in feats]

    def present_of(mk):
        present = [False] * 15
        present[0] = True
        for k in range(15):
            if present[k] and k < 7 and (mk >> k) & 1:
                present[2 * k + 1] = present[2 * k + 2] = True
        return present

    presents = [present_of(m) for m in masks]
    nleaf = 0
    for mk, pr in zip(masks, presents):
        for k in range(15):
            if pr[k] and not (k < 7 and (mk >> k) & 1):
                nleaf += 1
    leaf_q = []
    for _ in range(nleaf):
        q = get(12)
        leaf_q.append(q - 4096 if q >= 2048 else q)

    models = []
    fi = li = ti = 0
    for mi, (base, lr, sigma, n) in enumerate(meta):
        trees = []
        for tj in range(n):
            mk = masks[ti]
            pr = presents[ti]
            scale = scales[mi][tj // 25]
            feat = [-1] * 15
            thr_v = [0.0] * 15
            val = [0.0] * 15
            for k in range(15):
                if not pr[k]:
                    continue
                if k < 7 and (mk >> k) & 1:
                    f = feats[fi]
                    feat[k] = f
                    thr_v[k] = thr[f][thridx[fi]]
                    fi += 1
                else:
                    val[k] = leaf_q[li] * scale
                    li += 1
            trees.append((feat, thr_v, val))
            ti += 1
        models.append((base, lr, sigma, trees))
    return models


GBMS = _load_gbms(_TREE_B85, GBM_META, len(FEATURE_NAMES3))


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_probs(games):
    elig, rows, wk = snapshot_matrix3(games)
    probs = []
    for gi, g in enumerate(elig):
        row = rows[gi]
        need = max(100000.0 - float(g.get("visits") or 0), 1.0)
        log_need = math.log(need + 10.0)
        p = 0.0
        for base, lr, sigma, trees in GBMS:
            raw = base
            for feat, thr_v, val in trees:
                k = 0
                while feat[k] >= 0:
                    k = 2 * k + 1 if row[feat[k]] <= thr_v[k] else 2 * k + 2
                raw += lr * val[k]
            p += _phi((raw - log_need) / sigma)
        p /= len(GBMS)
        dsr = float(g.get("days_since_release") or 99)
        a, b = PLATT_BANDS[0] if dsr <= 4 else (PLATT_BANDS[1] if dsr <= 14 else PLATT_BANDS[2])
        pc = min(max(p, 1e-6), 1 - 1e-6)
        z = a * math.log(pc / (1 - pc)) + b
        probs.append(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z)))))
    return elig, probs, wk, rows


def kind_posterior(wk, rows):
    frac_g = rows[0][I_FRACG] if rows else 0.0
    x = [wk["drift_est"], wk["drift_elig"], wk["sl_est"], frac_g]
    z = [(x[i] - LDA_MU[i]) / LDA_SD[i] for i in range(4)]
    ll = []
    for k in range(4):
        d = [z[i] - LDA_MEANS[k][i] for i in range(4)]
        q = 0.0
        for i in range(4):
            for j in range(4):
                q += d[i] * LDA_COVINV[i][j] * d[j]
        ll.append(-0.5 * q + math.log(max(LDA_PRIOR[k], 1e-9)))
    m = max(ll)
    e = [math.exp(v - m) for v in ll]
    tot = sum(e)
    return [0.8 * (v / tot) + 0.2 * LDA_PRIOR[k] for k, v in enumerate(e)]


# ---- exact list-length policy ----
RANK_W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
CUM_W = []
_s = 0.0
for _w in RANK_W:
    _s += _w
    CUM_W.append(_s)
# NUM[n][mask]: sum of RANK_W[r] for set bits r < n
NUM = [[0.0] * 1024 for _ in range(11)]
for _m in range(1024):
    _s = 0.0
    for _i in range(10):
        if _m >> _i & 1:
            _s += RANK_W[_i]
        NUM[_i + 1][_m] = _s
POP = [bin(m).count("1") for m in range(1024)]


def _pb_dist(probs, tmax=60):
    dist = [0.0] * (tmax + 1)
    dist[0] = 1.0
    for p in probs:
        for t in range(tmax, 0, -1):
            dist[t] = dist[t] * (1 - p) + dist[t - 1] * p
        dist[0] *= (1 - p)
    return dist


def _t_distribution(probs, post, tmax=60):
    dist = _pb_dist(probs, tmax)
    f = [0.0] * (tmax + 1)
    for k, (lo, hi) in enumerate(KIND_RANGES):
        base = 0.10 / (tmax + 1)
        add = 0.90 / (hi - lo + 1)
        for t in range(tmax + 1):
            f[t] += post[k] * (base + (add if lo <= t <= hi else 0.0))
    alpha = 0.75 * min(1.0, len(probs) / 100.0)
    td = [dist[t] * (f[t] ** alpha) for t in range(tmax + 1)]
    tot = sum(td)
    return [v / tot for v in td] if tot > 0 else dist


def _u_of_score(sc):
    pw = ((1.0 if sc >= 0.2 else 0.0) + (1.0 if sc >= 0.4 else 0.0)
          + (1.0 if sc >= 0.6 else 0.0)) / 3.0
    return sc + pw


def choose_list(ids, probs, post):
    order = sorted(range(len(ids)), key=lambda i: (-probs[i], ids[i]))
    sids = [ids[i] for i in order]
    pr = [probs[i] for i in order]
    td = _t_distribution(pr, post)
    if td[0] > 0.5:
        return []
    n_top = min(10, len(pr))
    top = pr[:n_top]
    rest_pb = _pb_dist(pr[n_top:60])
    tail_pb = _pb_dist(pr[60:])
    conv = [0.0] * 61
    for i, a in enumerate(rest_pb):
        if a == 0.0:
            continue
        for j, b in enumerate(tail_pb):
            if i + j <= 60:
                conv[i + j] += a * b
    rest_pb = conv
    mp = [1.0]
    for p in top:
        mp = [v * (1 - p) for v in mp] + [v * p for v in mp]
    nmask = len(mp)
    # group masks by popcount: S[n][k][c] = sum over masks with popcount c of
    # mp[m] * u(NUM[n][m] / CUM_W[k]); W[c] = total mp mass at popcount c
    S = [[[0.0] * 11 for _ in range(10)] for _ in range(11)]
    W = [0.0] * 11
    for m in range(nmask):
        c = POP[m]
        W[c] += mp[m]
        for n in range(1, 11):
            num = NUM[min(n, n_top)][m]
            Sn = S[n]
            for k in range(10):
                Sn[k][c] += mp[m] * _u_of_score(num / CUM_W[k])
    utils = [0.0] * 11
    for t in range(61):
        w_t = td[t]
        if w_t <= 0:
            continue
        if t == 0:
            utils[0] += w_t * 2.0
            continue
        denom = 0.0
        for c in range(11):
            r = t - c
            if 0 <= r <= 60:
                denom += W[c] * rest_pb[r]
        if denom <= 0:
            continue
        inv = w_t / denom
        tcap = min(t, 10)
        for n in range(1, 11):
            k = max(n, tcap) - 1
            Snk = S[n][k]
            s = 0.0
            for c in range(11):
                r = t - c
                if 0 <= r <= 60:
                    s += Snk[c] * rest_pb[r]
            utils[n] += inv * s
    best_n = max(range(11), key=lambda n: utils[n])
    return sids[:best_n]


def _agg_drift(games, established):
    f = l = 0.0
    for g in games:
        v = g.get("visits") or 0
        if established and v < 25000:
            continue
        dd = g.get("daily_visits") or []
        if len(dd) >= 14:
            f += sum(dd[:7])
            l += sum(dd[7:14])
    return l / f if f > 0 else 1.0


def _floor_extend(games, ids, probs, post, picks):
    if len(picks) >= 6 or post[0] >= 0.10:
        return picks
    if _agg_drift(games, True) >= 1.0 or _agg_drift(games, False) <= 1.05:
        return picks
    order = sorted(range(len(ids)), key=lambda i: (-probs[i], ids[i]))
    return [ids[i] for i in order[:min(6, len(picks) + 1)]]


def solve(games):
    elig, probs, wk, rows = breakout_probs(games)
    if not elig:
        return []
    post = kind_posterior(wk, rows)
    ids = [g.get("id") for g in elig]
    picks = choose_list(ids, probs, post)
    return _floor_extend(games, ids, probs, post, picks)


def run_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8-sig") as fh:
        data = json.load(fh)
    games = data.get("games") or []
    ranked = solve(games)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


def main(argv):
    if len(argv) >= 3:
        run_file(argv[1], argv[2])
        return
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    names = []
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        stem = name[:-3]
        run_file(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main(sys.argv)
