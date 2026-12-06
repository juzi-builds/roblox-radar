"""Undervisited Radar: rank Roblox games likely to break out within 30 days.

Reads a snapshot JSON from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Pure standard library, deterministic.

Model (v3): 116 per-game features (spike-winsorized levels/slopes with
slope-evidence t-statistics, launch-cohort retention/growth, trajectory
shape, quality, mechanistic 30-day projections, week-drift signals) feed a
soup of four gradient-boosted regressors on log future visits, trained with
sample weights that emphasize games near the breakout threshold. Each model
converts to a breakout probability through a lognormal residual; the averaged
probability is Platt-calibrated per age band (<=4d, 5-14d, 15d+). A week-kind
posterior (LDA over platform-drift signals) shapes the breakout-count
distribution, and the list length maximizes the exact expected contest
utility (expected score + pass probability at the 0.2/0.4/0.6 bars, the 0.6
bar weighted double), computed by enumerating hit patterns over the top 10.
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
GBM_META = [(8.288704, 0.06, 0.57335, 250), (8.288704, 0.06, 0.57066, 250), (8.288704, 0.06, 0.572335, 250), (8.401039, 0.06, 0.573021, 250)]
PLATT_BANDS = [(1.259068, 0.520266), (1.393211, 0.520266), (1.052035, 0.503252)]  # (a, b) for dsr <= 4, 5..14, 15+
_TREE_B85 = (
    "c-n-wby!qU_b<+w9=aQ)qy(j50BMkJ6#*3m5fKyt6$D|1p>yb#ZcsX;8>G7hqy;6VVea_8_jmvK-RFMiInSQG*I9eTXRW=?+Hfig"
    "MtUeYl8%G|&cc9X20@q^=*j4bNs-iWA}9c*V5A`>rDSBHp{4+VAYc$BIXO8E4J8CjONE3ZDCq!z2nq#*iQsSm0*1q2L_}~H6b6An"
    "pv;U2GIAO+3IvRr3_?r?27w4nNLm^=b${y?cyx*^{WI)nfo^yh7S#8=vw=Q+=no_(hIIJ^5g5Zg6HmULMVkK?KDY`$`a$g5L(|;H"
    "+P4l*8AP0BP=CuHZX6-r+ag~r+J;1KL01~tIu4NuZPcX!u!1zY!FKYxNLXYlBR&}3u*-TmL6vnt+=b`Z!}decXJOb?;<*H5#WZrd"
    "0=5|r52%Dq|3!TM0lAof9xX$CeGrX<u=>v=ezmaaDA><+=*bRjeF<^Ujab1Dr;pRs1Tan?&O+8F$a7|icbjiC#=*0EU|so$kOEkR"
    "A1tQ^9$5-I4S|Ps!te)hOb6X(KSXXN9AAQ%NQCc)kQ`<bCwGuu_Emrm+9@icsq#uCD}!jmXQ4e0a-ZhOW7*<NTKWO}li>#`7KIz2"
    "V6W)EKvfIq5`*|&0!n@o`?k6Z((aW07qqqq<nM!47l>p1!HI%@BuaQw`I2v8`4-sos0R(ac|PA76>pa)^1yZjsUbkiFtCFKl|+Fz"
    "YoOoU4#I#e?M1`|ecYqpLK!ztbt8tMOJ`(l!9dU-P-zIzpnt_y!P?+3EMKH@F%JwHx0Ql^Zvt24km5v=p-f1E;UNx`v=01^0bRuc"
    "^#jO)A#ivc7{36t?*M^WKtvSq9R~zqfHv#PHzm$p;Xt?#aOo102mJQ<`~@gz04Bcx!KdJ*F7nnk*r+dgahc@zKfK?Au8&oajr@jm"
    ")j(!*!QsEaGkc)lb)al-P>3I>uM)Tz1ETtXoh%@)3^>dNraOVZ13+gfFwqTUtpeqF;H+XuO*@FF$>+}h^(jlGOJOdQ*brW0EMrJu"
    "Ze%=R9bjK&$8h5L<8SYV1HSjZIgEb>%KCtVKfq!QFgpaq=0lgyK_ju?sZnyGmQiY=)YfZ3vBZI~#J@tx|I7oa13<t2l6<n%xx|tP"
    "mcK~ii^!Ewu-Jh#R&+!nUt&fkGy#aZzpme5y&3?D@Bv1KfviB#k3nGKRysMFrhsCevX`Qo{0CJEWefWyc@Rw)Z8dE^eTrNQf1B78"
    "M<jQvK!!iioHPV&8suJ>6IeKRCRl*q6#n1KIRV0i@DPZEdH4h`;rU1JG*3O2B)FVfq>o=62h|M|F#L@M;pRyHmclpxAQL7)+g%{<"
    "EcnV7&;brQ<pXUv1)UCok7K}BKO|%JV7tlSfF$r?19);6JX-;-y#jq{1plc8w?u+7*FfK=!FyBS^-%CkC|OD}q`V1HiAOYSLL=7^"
    "m)Xed9Ez4MSVuajRcKQ*1@&bglpF)hjR6~F;QTe9A`qCOYvA5tNTy4aLGw4u1)|FBPs)JvVq_WtpbQ|wA5z=`Oqq??eI5YK`-7?m"
    "Or{nXTe_$S<MaaKd@5;QBX|D>^sI@rJB23ol;n>u)ftYw6GyhPM-tPBto9bF-zFi-9V8==mj6Sl`41`htO`7Gb#1kcF3E>!32nTB"
    "C0;6;1`YTI0sDE^{^UZ|D><rren7&Pm_qVt`g3VomSI=3@Z~l#zXkG!L(YRE_<RCo?kwfs)$8?t*pBC^Q_8j=`&FbPCy0qL<kkXW"
    "J{0LYhbT)!uKFXstt0aA<ZD0Sr=9TbMtB+;o<Br!_6L4h$LYO@hzTUViX!{FOcIKv>Mo^NYM+OUR={z1#NIFD;23g$;bvhLVmF^|"
    "cZ)nV579aRuk}YB`5>kzVL1^jnVZPbRLc4tl7wmHt^Mo15kOZDXhf?~wdUrEOno)55Dwtxfq*4w@gE>+nmyboB^9*L1f;lJyy^WA"
    "EV~vDIy(lcbw3kMYpL*3Bm~z5O2`1pKV&=4E&x82pd$S}G^jlZNXi1L3PCu%lUM$yp#9S@D8@&;A5Fg7MOM(k9=(q!8b+L9;6KCQ"
    "HJg-wyJ3GbV1r*^rN3amPoPDuv}2`+xMbMSE;KzBiTe%r_aQ!PM4&I=-N8SJaofPiIDi`kT7rR`U|>aeU9<YZbPkZj6Q*&+`k5t+"
    "EthqJrkHAxI{o?z)jC5o@de3u;{8}i<_36c4Sc>2#IAyW90Gq9pd%;1>K}mMP;?jE?+A!L0sb5SDSJTt26%o0JaY)-{sIRjF%(_^"
    "zcv8EmYgHt^C^(G3-s-S*S3M;eV}I>NZp49Pk~QY!1af~&@m7{4Lv#n2<k>>pkvh}iHAVZU!Z0kOwiJ?1N`YgZcIT5oc~9D-98Y?"
    "{==W57z66bLl%#LYV&|Y&_+KHI|XalfOpSA7ek?$VTj;g;K}!U0<Em8d_%B8$QWn~NChvGF3{#*uj1SM5cV59+C(3U0j>2RHaYTX"
    "&<r)C)pRXBpfS+}%b)j(<bSUM;io1+<^0*-fuFg+?*L%BAA}u+4h=A_MN!PfkYp8+2jr61c2h3y(P0a2Z|y?c@Zhyx&|n(8s}a~3"
    "12(NoKgA6}dar=$SkS->s3Z|q?Nbc;dI2xpgdI#nCubp;Fp9EjNMj-7XdZli0$L1#p!4D5+u&bQU~DmQ^e%WZ7@oEZ{&5be9+`(6"
    "Y(hJ}6AvaM2Ul5F1E_sM$giSVlbYx!Yhe?<h_AEcSPUYwAK5aAsNW-A*dU!bWXmn5E=&|^-69SA0bara2VFo(9#Eq;C|hT6ac8~`"
    "$Wur!0(Mo0p9DA*oO0w1!2@dHQ8@aze4y9F_X}sw4B5puAZ{1*a~Ejfou}9$?IE6ko`YLe5?H!fze)dQ9N{j%;mf<hTW?kx$i31G"
    "B>w_=_kd<kLBBo&f5XAC8{j;YAAfQnc(NBf<41O|0UoIaM`T0rm9W&_8`-7ss2xO12Pi^3FAi9`1SO2Z@-P&uhao`sI#Xhk=4FRi"
    "&=BiF2>D_x)mMr($N@5)u0_-z3yEw2!umj|c|Raq=aQ8Lh%EfIrCQj*F1-8)EbailTL#}-WB3t7(YT5@@*~FYGmOUGYF_5X|KSR>"
    "pBVxLX~b#e%S|a|p?Z}g<oASQZ_ma7VXyuKfwDBlOm|0t$Pi%P543j-CL$X5tp~?+u*KnSPjoXx*GPsIRDy8<q6=koCzV2(xop2r"
    "PC(lQg8M5PNukh!O{$L11pN3~<H+mVpuMP+c1XfLbiyCLP|UyZ15rH&_1S?GBti3MV6%zvvU%8Y3KcpM*0BuC{y_FW?66r+1dh%@"
    "m+JW2v0Uv!aiTL{f&4Xw^=-g^2AE3&{xkq%#lX_vV?<EjqwnE{B>_@tNAIgJqUpN>;N)J(q!zZ%XG{ToY-?lO-8d=V@haf&=(WOr"
    "=FDBTi+D)T8RcqL0}#H-aWT(Wb;#J?!*lYJa=QxLd<3f80nOsUF`p@jlDk>PYe=TPl4LYr58fd8|IY(<;UOC&r@u)24@qkFhz~L3"
    "t3JRUZ}`nbt?cWi*HgJFS-!KzvbC`L2t?c%<qa3;6>boVk(pEaZdSbk#B2hDa~`z_PAUW!F#X^!P@H{Io(_tu1G3tHMqkjE9MJA1"
    ";I|E6b3wQj(0(zfv<DQ^1F9+~Nl$@%KLySCgV#$zd27H*Eif<vl&%mDM?nwAfm;3^=feqrkW0sz(9KxJu5ieY1<;Yl+50rRbW8jU"
    "uoeV_`hr`=!S&l<Ogin~GpeX@aH8JS8qh4U*8plV_iF(<PJ#X*fY3dKjR1><kn=Uj?`f)-&!9vnyur|mu9q!_VGoz@AJ+gypQfik"
    "nXiLPacI!@4q&tt@Jj|^0zlINB;T)qglGU~5pI0Q>4z%dIU#(N2Z6;*;ADmn4p?R)<k&JuZ0$h^*%o{sNsgs#B_5$&5X%r5%m+=k"
    "1Jjjkd57S|bnr$L=&TpKz77O4#H4|HGQqK(Kosfv88|Wk7BK={>jpOzfC4{*l3rombNzumrweaj>&bvO@O2eP2?G4lu>4^#p?l5Q"
    "C9cXx_Wq_JsvZXW27;y<fW==x+7hTP3$}R(R8|2~3qVjGFda!&GebudQ9~6lhX|ZQ{I@PwuY*(4DZCG%1z(V1glfJC&R++6FF+If"
    "C<w1E&>+8RP{JQjHwIeR0E!s|&((s)%K_gKNKp(ZE(++40<|T8Lbt&odjO$`mmC0uichHHNkcT-o8*JKJqhr{QpU3(aN<04Erqhw"
    "7E3*0`d6)rbv6(vDldeFCxZri;1~1YgMMHukvM$_x+f9MI0homhPIN7AXmzPA1{KBkYl?*(97R?S9am-hpa=i$HX15@6@YGV;sMk"
    "$}M~)8l}RtVxmEVEfD`cGYpobd6sIm92Vmbu8D-UA49&L!T%N^&c|3bYe;6!i91h867ZC3Rir!7lq16oA#DuZP3-<du!wJ<QR5Wm"
    "M(EH15Of93_K$}5cgkHg3#QEKwT%k4wlPl}Ui*>6Id{bOwV7q_j4w2dX|$c}^Z<0S1X}L}ofLzUyM#mDP00w@P|8T&t3^#C(@<ih"
    "MW`{Q7}W5!NK})$C#u9e3`IQh0rj?fN~YhDT;?qJ7s}v86e<SoijsNv8Kt=ufHKT^hO&e>qvRh2qHb^W$*_H(l-ZEkL#<5rp&Ctn"
    "Q6<`8DB3Jv)O8^=$|>Fz#d}j7HRQb@bJvnwripC=^{l)drTVB4mC}%odXOH4dg_pdA{o&`;bEaD{QvN~`u`?gP5;Ipp2vhAfx6J!"
    "bm4XNXW@WAjKv@0@#lBE8u2?jUJ72G_~UcD*Ck=Ke&yEGv~Y|+IZy2+u;6R)S4{_(ULN>V{0<(kfcH$DJm15A8rWGl{d<nb@0=3^"
    "U*ho#czh$iDHVTwAde@oo)Z)iB(J-<Unn%K6E@=Izb+6suLgGp@dsC43jfr~dwDe-pL@vT7k2PF2L%29Z@13>Gal~{_?ie3FY%s)"
    "jq8Nfn<o7F)#>HJ!ooi%{waIn*@RzM_<f15AN=R%Wh$P)a)EEauOFWu-1%qq<?(rwS1Lgm>IcExgM-V9K>|jXrzv>+!7~1Ip72M|"
    "chN{d@YB^D&mH`!^VL-oK?)w95}u03yInQnSMhkyPoMGY>pK_tD}{fyoj2mckMZsVI8u-C7bjkS2yXrh$j-w0`Tr2KrvFClAGha!"
    "{KWr5djW5JML_pB_kyq@V0>`VgdZeC=bu04$5;5&riJs%%clSEUwL|YuJ0Ti;5`UYIKM>wV>-oOe7YhS|IU*TkAwAprV)U=a=REz"
    "9o)IZ&-JFBpL^gv6`JtpURU)BgM;{UcQ5&Bg6CJM|A7vFq3{ptlZGpTlJheH@;k?u_{)Lg!E=I#^2f86?v4LbKA!*AyPf}J<~siT"
    "oFHrGzoFXt_kLjEAI}_NIKIGN4*t`3dO-;B!R0x@wFN@pKK;Qj?|9w%Z+5#Y5Losuy$CTrCRpwDWT)%kzC3<#ec>OBgxtd)H~q^;"
    "JpQ!t`T`*p2@68bpL#VAUJ^E5q!Km~obXydKR;JUy}mPeioZ-ISa^DY_gdIFz+bp8Tr~}z<4@=C90tW}G!n{{iF{+WK6aI6c}FDU"
    "c4-F1R0ZQ6@`hZr1!SI~Pxwp@e3{9fbo&#(WN93-rL?nE<9NcCB^0PEVOTs&>8oC;t3pCNj!<v_o4iV6#zykd68lsz8W!{9NmNuC"
    "sL)<-M{-bUW%dRjG8XiE^TwI6t^zdsFJI9PH}mFQelh!zw?^`GnLbs6w%L}3%X{N^G(a^?UFb9OIKeW%WDbZOCYV$VH17F8n}XXm"
    ";B)?o?a;|1IK6k8dcdGix{?*;HB)u4E)mOhv?m$$^X3}?ouJP5)HQu7WWq{Z!MTV>Bl<VHbz$kDZQfNlHEb!neA)?&!y(L@M~(_I"
    "0;XrSXGWpaGugET6)JebJ|7?`THhTy>+qztRFziRky4DxvGUr(^U2J_C=QyxA%FF7;jYoNT6?DJksbg=EynrcWvgI`78B|TC9BV+"
    ")<{tuWfHFT4*z23F9HsgS$&yrn~4#7N>VK>q!oTdTFS#ZJ#aEJy6d!2{OuYvBzlx(QP86CG$!g$P=85u?P%hrVgd#2ibECENjBub"
    "wO`prLq56(dKn}4+NV9MMKM#HqSuF`oYY19kdbFALW0KcJ(u35-pbv!L(8=1Nws#bDDR9-D=GF`n(AC1v3ez9%lM}M?gV0}#v0j1"
    "%GsM50}AL{G@GLd)>Qd;z=J@vaVEr9(6+z6bsOGjU8uNv_8MypAIb6_$1U{O6edm@gb%884H+_HF>T_r_C0T1f*cKPxo0{;awZ&d"
    "50H|LF|M*X{F!Jy3GUHe>(&#4#Ms5L2;oa^b1f887Rusn;!T_MZkDjrBa_c|x{JT$q+dD>o5jWa>`i+a#ZRiUDb25cT4ll2l@u}o"
    "*M0|)7d^R=`!r2qWX_7`;5}c(^e>g^`$K*G;8<K=MRu@G+(s<bbGLc{$(FpiB$f1e2T@osOJE4pGy285AmmDS$p<S<kzrK_hJH<V"
    "QKu|6SVx*>RX|TN5ckMwHt^*iHG84GlQ!McAY`pY7z?+v#Pd@y?q^2I4BFj>M8k=~?{)5QOO*^<hbGxhFUKVxJ<NwQw|-e>V#&$>"
    "R`IW}TLfEB+o=b8NtsE&&odjr`2Ec#u1ux+nhDKQ&d7aNBl_flYa9Gl><Mj<M-QiAkeAgr+`v_tFRd!*`gi+vU#18`!z6X88ovgM"
    "B>ff^H%(rP^~u{iv5H)TUdvZ3C(Xq0_Op?yjgG)(zv@MaMXW1?9=SY^Mv!^0J$M!$zqbi_e3mQ`Uacs4`nn_AU~WDpx6y*;H+n3Z"
    "Ra?kXSw%)+T!=cs>A|ptAF=l5r#246AGdKsJTJ6rgJ7aMrkmjM1ly|GuT&}L9E@?z{zm&TjaI5w5heUM6mMS0`;eYzJMiE;BHbZw"
    "mg-k}k8&L5_7vB&R^sVcx{Y4fjLY1Al);-r+*T3l|E~PC`&y0$YxKhx>qX?e45Cb(X$~*Viw6=U-8G*)(tL)^d>StrY7;ER6W4QF"
    "{=+2q?leU8Rsz!oJh3Xt-+86md^i26U4gTl%_B&Ox$%wU#LPMbX3|{K0>}NriY58`2#?G3p|fE33@L~C^E?+P&B-h~gLiw;(LBSi"
    "iy5qLBQFMW1H%4r2Or>g9KKE_yWP-OxnHLyqa)r65t+8D%1iL^Nc3&ki;ts9)G^8R;l4|(V}~YJySj>0h;*%gdum;_kl^5lerZoV"
    "`G(|0G(6~FjvC%Z5&2sdwjlT|N^=PU+p?XX_sJRWpsFC5@w+gyWihjrrM)x6h_aGNK3{wOXpzb@Z8_Ul4pKm<S?YQB!M>`Y2F3Re"
    "#+lR294PI?l_gU7#u$C=B%Wx@B78maa8=yIzOXddZQ6oy&rm<U6%}9R8-{s2#1g`s%DN__M;__wy5fu&Wik^F$9!L9aKzDrLJ2|*"
    ";i2^oP|k?%&L#6u#TxLfjM|E@8~#2nKS89!x|PBvmC2MnaC^S07*~s}gHX`7P9JvL3udr3B8yF~4NDb7`OQq2(?FLpHO;Fsktn+*"
    "05bDrjuUpt%&8l+S~za7*Yn;n0q-iiaL>e9fd``NahQa)1FLJW=u?SXY5!7UykrLbYNkGW3D!G}cgz>EW^Ap@jR;jsbiL)Fc%cz$"
    "5JpL1yNrGLfQI5p)h1Gjt2!+O8;s#FJcS|Ko%dNT*Jz4htck5Ko_lg>wK-MHt%^TfWtJ6qgD{Rd*bN#CHLpug{>~hz{N1-oxEVHu"
    "qKxz!R!O6~fx_3>F+t4LGSpizA+2YbB7HBOf|lWjkrjtnYvdSMWY`QA>S|L~e5cRpkzy=&Fb@LzoLV@YCA(J-19Mp4%b`0w5f(5H"
    "zR$&y&d)<;R+vB#ja40SOapTYg*-cBzlMo;xfL)eNi8b%+E^Dc!^$O*8!cto!>WQdf21Fz(}t6<7%je+`Rs8ns5tO`B0HtgZ}F#P"
    "B7C!^#i{|#PBJtf6Mv(fLzFBFzjwT%=!7&lL`!0Pw1_D5cy0SuUTBCjW-F<W#-|Mz^w6ub*lX`f+d6r3k*E3;?%xr^i1q1o4C%Cz"
    "{#X)Oi2Y1D@`7FS<yV2N&W1a3h5LRUTAGZO%wo^a<D-~H?eA(wv^BE%hk=ZtMlhGQuH8>ideYx3i3*G~F2ADH9~*xsdVUUz7%nxb"
    "htKrgo83Ma5nipxGYyk-OA_4Q&*Ukzt><~IBOIvmlhmR0&>-FV`b>~bAbjW!ib1~C!c%y(YYFz7QaCz{108og%vFw8^ZSx@0nMq0"
    "#&vP2HdXak8hg{K=H#mF&nuQikQ$5y>vPkz?2EOUtn@ETz4f*4{ZS{62w{0P@mUjOL?iSid-y&L$;ZOINN14>ExQ|5mDicDlFT?U"
    "k(*|+ZG9#)(-VKcWW6vx&QwYCPtNIi@BDC|hfkA3s%*+zEcB^*EZSN$5!t9~nA9h5%JVu&@(Jx5^%8`MBg_Dk#WAd+>6`Z3<JCxC"
    "mTZFUho-OmbPx?ih)@RCTQPyz57fGwLq%pEF5aqS+v|N{S&jL0^T4=%Kf-af!djiWUeMjR40LF~o)gpmoCRcFQx2b#BvcKeTF7TL"
    "8QlrAz_l0c*AxQVF%u63-g4^?RNCH%4<XY$9d1U>^vK}Eukj<li7Dq$SIyfmFY|Y@UrXc>%C50pKXxng>~R*i&vV`~GJo{mpFKC8"
    "*qXc{$=+GPG)*qBwo+ykR)5c<VKhVCc|_RyIx&yK@J5w5#6fgw&DK0o@{dhlswuC^Q5Fj7NHe&{PC8dY<4~q1wZa!ggnDCsi&Wji"
    "CP{NB^`%N_a91vmF|r?RC_66n{6s^iV?%R}`b9GFK>WmEH_X!_$;0#WOTo7ldUsX2waiw2?hE&k5?kx(CB0d2u80e&5nQ5%{E>z8"
    "HVK@Db4TbUy{1r7o*h5}%o&Bj6re2Qxu2H8P+G?UOwcCxBS9xWonN?(Kt-0ajy3P{9)nsJw-F0VIAw>k5{sOoRbQ}agmc7c51WJ3"
    "v#@I}JPjn6mmj&ED0Dk?N*!x?0{Fj-|FRK{UcrQVU6c7PR?7CRIy;+Q6Rl6EX55)pE_9<`qvaxNRnp9aOkVjYSDI;zA^uNO%JGED"
    "q%d7MRGrU6<&wF{K-c6Tu!6%tccn1YgM(0Fht8BMmGVT0F&=5DRUE|Qu*%M_^me3**a(e9nvjZYN)7F)5Lh~{8$J??;84|7DH-z!"
    "HS=&pj;m%oQIRb;1vR>=aNAy#V23qmseLOHuIFKbg4NOtuxXml?HXYi(SS+2bhG3Tjx=SgpP<UgxIyBuFM9#>bJ=H&w95`&uyWpB"
    "ojq?lTJkW20@0+YXuM42xlH-o{D4d_!?k&j#8!FlB<=n0m)sN!6x=1;u1%QLV-Imv@bBBVt_S~&z3w_R6wpIYBeObc;FNR9`giM+"
    "c?R>|Gl9>N+lZ?|{-OBWLl5mA<je=86gu%?jEg;s8F@F}`MBDZJm(gt7foLm((jtL*p`{>>yZ<FDSEw`QGdio(W?FF9^fjUw%5Ej"
    "gY9GgAmRMwMjf48Cym4QzAc|MSR6B4H`cw;l@-FKVMozvouMQ=w5K`Yqi!o`JxZ?|FjyTWNOp&*n^9-CN`z6mIhDCDnZ=fIV-PI@"
    "r|R_UP2bCZDo=xX|1xyg&U!vd+996trPf7Bic__1#Z%5qQf7&=QzK2dgt4DZL4k&9I1m|GV>{#**dB)_!wvd)6iBC6S4hus!r#4&"
    "s)5MOOCrLD6AVjT6tZ(vmx<G~XM5TU8nm29fg94HEv!i`_a&akN6t<~=RD20mq_6@``%ne#xI$Z1;H)+818@`7F=2M35n<RiY&Gy"
    "FB7(<CjPkSi)1_qyvNeqIQ$&tou&ruzAtW=l-OQL<fqr${VOMyNcUBW4Rc2{qlqV<<-RCFyUM;^;LXorM^Xfj`p~}gaJMapN9tU|"
    "TU;7-5S{j}c;t(rtD-fjj^+DuO-r(^@qTIk3e+@gEYW_L9EQm$wok|j*Wm~^q`a>FLRKkLf<#jkL9t^~H4QX;(qG!`xf?fs_FaF-"
    "Iz#vdqu{n=Oi~_?c^UX{bDK}!tsUK0<It}w$4~%)Tkji}-;1#$1w-xM)^Lf3STFwAWd3s-)GiHf!1To0REoHgt?)NSaXP8;zf>81"
    "eUDI+l_to*(X6Phdm1=1l+$j8uXCB}!{-^<H9jSqB+i{o<R>2_V}x}j{Y*wq`T3%J0)+#m_)tb6KCbb?v)mF!p2@vay^(Q2bxrYo"
    "N({IaPqmaU=1S3U^ypj)E^SB*b_RB=;EO+;6w-e#EAkyDqW`puRQF;`h?noBOPGgSGy|<mo3dr!jF=``j>M6I+&WjlDd^|xUP`Vd"
    "fxd1IYE6}k0)EXjF{f9nepxIwIrUuRJ+@nNpSm<tDuN?i_;|9S?NhWCXGTQ*#$tKbPq=lI_`XHPD=Wpm9Nt%=ei$=kA?_e|E&5f{"
    "#{L5nkM7={naMJdPfc>2N0*AJ>w2}>XQ*znfUnk_@nj$4oL>`4C8YdFM<T^Amt0(}%=ERCf>7Hfhm`K5&!(JH#cdusY{AHPtpuJy"
    "lVErv;!q0Z?=`;<EFG4l)iY`c>`@BOkk<Agt04BYlow@v4<%MzM?^TB-|e4Pff5}Oqk15#;t8aPM_o)5+L}f^Dk34Hg8Vh@z0Y;t"
    "h3|5`cFwAPgWI!6(&vfPd@!EQZnL+$;{H(s)DWU;=n)-jW^Kb+%7IWjc`vFIqZ9C*<3fga)q;&|D92l<TbhCXy46Q@<#@{^&g<QR"
    "T&(1?Kf}Mi6W~{{wKR{CluppfSiALFp!b@_3sPj1Cl9weYhcJz&xu}M<<p^x3e7oM(6}ApHg8fGs2pmPx2EE&IAc)Ev;VI*?PnmC"
    "P)?s&oILSWmUxmkyz6U+#l`Xxhr-hR?$hr3D$hjnaZ`_1m>Jrd%!*fVJSnE1e5Ra{csr{jK$*<IR+t)Tm-i&ouu#Ha&m@_Wno9f|"
    "X#nNfr8Ukhk1Bvdl_Rz4Jsp{9S|Z<<)lk(&%KKKQfvT7YNfFKfPt#Bhh}~GlhLO-1!k~)DJCDAmTbRq>_lL?u#U{VSgrIO(=)yZo"
    "4uqYLU!M_+_^l<3uW&s4Cz-axP)!BQ7Q}I7MX7`7l^Y|X5ifHM8oF^=;XP+fIU_Cjl*G-ENvuj@0iE&5Z{3I2Tk&H%ax$?~MCsMf"
    "a5PXHnCUz_gLPEHvxZA+V1Hy(Gpm@2^2+_h{ARCIdbMVK%~TAj`;?pRm#By^<I*Y7#9{=3_8^@r)mDO+>1^MYl?TiC^v(_aA?JHX"
    "A`!SX=6E%oGMq#%Qbv9w(in@0{h%zOr2s%5i`)Lhz81}nACY-DXX}ki;bUgj5aTtMATCpd-+HrFASAsTPf^w+gcX^zt`^W_RlQ2%"
    "|Ed3+{i)6n^Co!SGR-j2|M{~KGfEkz8KO}$?x-kw!`c4pwht*Lgzpfur)U?wJmJZLJe$!JnWGIYM9rI#GEbQwM5G%{l$!dld6Tj4"
    "A2Df*UIW-x&FBs4V@>BS8%PN^Va>Y3&b9sh#oq4XCQ?n!15&+r8Z-fYildU|<Mn<YHIhMg4<;E&S#umR#G#`$k6^1baYOe<HIKwo"
    "E%j#uj-4|sh&M!+MN$oTLMXDWHHU00XIATkCJXj-92be!<s(^Z=PfT<#f@Kom+ntJScLS>>%3&+d5wa8a2ikU(RBM>y~>QbdRhT9"
    "jkY|GcuB)Y2EODFE)ve|pJ%sKdVFYUt|TTE?xHL@8hdLm@E%D`=i2krszkB2yg7fBJ)Ca+eT|@-RQjpo{OU^luf)rX1D!HrR0#+1"
    "$a+OXgv?usrHl8^Hsn@aRyA)mhpA@gGKJLYO`bky)JTEKQ&J%_^vl=8a?GSNRw|<fjl|p<G`wQf0i$C!M!joai~z6^dv*7Sb$+vI"
    "{r=oq@P!Vq1(~vqA=Js5@ie1{$0@2u@~N{d|H50NFda`@rA})~l9csCA=KmEhu<aH5miDxEahzdl9>&*kvn~LA-ZteHtVf(nXGVR"
    "D2KP3RYeV!AzWb&`FJscS-e-+jfvJj;icJ(<+&RE2TI!QOG2{F40XEF(1lh=R7a>M&dpkP=8ion<;?Hp%aA&u{akCm=*JHydn1q2"
    "I8wTQO|(0U4~N`N>@|4WBNmb!t-{VD`$$fW|3RH%r{>udcXfIoPy9I#+s2rtXrPxscJJ}cyDMwRBv1kiR)&s7P)bhZzM`w;weC;V"
    "spBtY*I!0-Q<n+wQkqEeqwaX&lGt^}v3}_y{HHD%*bnbQMrg&grx#OF%FV|51rfy9s_fE=Z(T*IJQ7f9Q=u>5VcUTy8<Hv=)mdY{"
    "#n={Z*~1lO$t*^(*^s*4h^KGhi8(pREV;h#g2_w;md50!V-WR^wK&n;5mrhi_Cb$5^bf)$RZKSmnm8Z6HbUingXkniBtM%7E{z*w"
    "A6%JMqF?`{Gyhm$_8=%pV}<@wMMkH>cvbvAH+|JtXIkCag=DjzH(bp7mtC~p>OM93q7u>6v=YvJ?TrW3TMIdc)M*>U6px2n8dFFa"
    "#bS`Ayo{zt1mOd%dTMPXozN^}_F-KW%2R<PTifucrcD``lCbL~9kY;n(FdRP-&~K4rk<rG_c5}ocQi3t#zfgtlk3Q6N(W@ox-HTc"
    "bYe5_N04vu2of9R=euYeQ@Ew`MFj=L*kuCPht!Ou7bf-^#{;&8A-bIb8_&2zq+RdUTMFM_L2vB((&=}yGF8x}qg`#KElqFKC??w*"
    "tJ)Xn(cVg=rZRn^Mq0wfPsE^&!&wJ$I`-9P64i3G0<0>Ti^ZP}OM(-ubTLl9#_GA~>9yas_F;b0&VYly+)Ec}2BCfiYM}00iIyg-"
    "-0qc;QhfDk!?do2>RFa%yy}FY@QN~t^-5lyga=%`3`4eHQ5tUhKv?#!utV9{WIfMgzu1WYdppV$BO5102xW&&hdGW1>-(LEujr;p"
    "{FgFzckH~fVmlDLe`gY{q2wrrc-$>qN}7ZAQ$%Ao!N&2XwQucRrB!}r`nI>a^=DXG{-T9KSj5wIyCW|lmI@Q)^wf;q)+|QG$?bmJ"
    "7Or67SUue)aVrZ|Zr5HlA5L3gMGL-GlcK2L4oa>11dI4=Rai`hv{)c*_CU1oeK8U%Qgs&uk7(5h*eHM)3QJ++E{R^mVX1|KsMnRA"
    "NV1#JHd}0UWIH0NK+bi~ud!M&zs!hYv$K+Zc<Z3WA49}wxnrPQ28NLK^{8;LiS~RXI~Y*(yTQ-3ge}s%<t8tA{|2K!5ty=>dtR8D"
    "12bw!p$GXr>s40}k|q7+htFvYf>9mvEP6+2ox?E{HSjFvUOR_U`b>L+|4Y5wA2iB{SbuBg`M$+ME&0PEUmJBI4aiAH${DREMf;R="
    "FqA_8OsDOsGJ9UKAuHFRQcpQUfOU36Rs6O4OfrwtpOKIq8)`hIF;D_fPh%2c0cmRfs%#tRw7xi4fRj0c!{gazGGe+wA4B3L2<JG5"
    "|3EX8I|-frb<>uq4dN}tYD+n8T{bb3iqkUHV+<JjLAf2udFc8~PayF5C%gGt-lC-<2%{+{nj|FhVQii+5s{KF#_itMSpF<q8XQ>3"
    "dx;43(D`c~k-)%XUz2>LFgsb3UZa<JZ;3d0L9j2amNhe<3WI0zCy3*_lK=9BF5Y?Z6b+*R7Wr?8+Ur}oz8&(p*YLB1hMq*dobW-h"
    "iPw<|GQc5GI013?^cg@!UFlv2m^Yi7HGU=1k)4`wpfbal*~kqguCd!QZleF>K2u5%7-=;Wh#}9v;1Fi7yep^pr<BhyBg2qGMkU+Z"
    "DW6lI-R&!6vzGq8hK$Co8h1%E;jKv=J5>QlDda^PhR30k_(41~W1s9BLB(8ZT9+@OA>G%gDdX$ZCELZs1*Go=lZN(Vg&;<#=p<)D"
    "?`3h}<^hq(948@V_5ihKN}}%~J`L0<I)^Q_Kp|PQWMQDrjEBm441PhlZ9%nPLm3dBx0EFC_r^Mri*i)9+|U!vmOP^@dfks?2D}H("
    "cOXejYwi1omW9B5-^j5bf$y>*rKQR_`4^AnU$k>+*~C0PNFOCP6#wa%<oC&dJB2qWlK57-u%hWP`L+cQX-2dnclR!lU{GX`9CQBz"
    "qKDj!^i^qZXdwY4E}N`dhmiOe!!CWCRi<Ywpb*L^X3l2sVQczAp(Rx%oOlbr@=Fng=fo(3PK+Xb^i(<MJ~JW^{gai;mh(txu(dLW"
    "TEYdQofP>61@0z6>a3|H+Q>oE5J5I9H+2;K1n(QuBZ<ljuG9L>`BYfm?zbMqhzNB<G&FFV#yPCnOmS-a%G4>?LYP*Tljxl5KKquX"
    ">59zMD|_|;4TDz{*VOXMIP49CIZcJbNGUM<9P-E)PrJskP%x-Pmpall)+(AZR4YfE*!jnEoMK0|S;z3IDt|B$x$_`hS|1%FeK<;t"
    "#yXIWE`0jIh%z9T)gbTzc@M)|D$1)8fsRy%2>X^=uTn8+i#y~9evJ}T7qG1Fdgymyx!Oh)RBlki;(^q05snvW4S#MDvXTupS9<s`"
    "%BbPF>szv_+azj+dA~A?6U(=JNHZYmj#55~MwHUp>;W$;bQv8LF${N;+y4sQRJTAYT7X0hP%ZIpln9K@T|*os1BoN?7IlqBgI|zU"
    "`ZjalREA<B?%5Zy>+*@dm49x!6fHVJjifWtIP3hv;b@R&$*kj`TRZzYzbL3pasR!!Lx}lAzU|FCU&?N(pQhG@)UT?FN}6GcmX$S9"
    "GPS0+K`VTbzg3AlB^(WCeS;+J4f#Z(i;A`Av+BYa_xWok5f4PCd|%oko)3Qg^8L$%0FEh7NmZqTgg0B9Rk-KIQZsi<JJwq(ltE83"
    "sNRxRw+*8qsRqVGYxrjs(IE^T(viWER9N|fa-J!o?u>FAr_Kq#vy*1LD3V)R(@cjXRly*grc}h-iQ+umm40OFBgxe9+|<xySvul+"
    "#(TA#oyN<c(FqOGKRTg^p*Pkl_J&BN*QHXoh)f157Ok21*|h~^()pD#0Q%8=y)|w!-QEEtu7HijY~m-!dWQ2$asGE450|gGvGY&A"
    "FIq$s!D|B^E3XE;2f8Y!$zw6jA_1z=LiCui&n#50geZTpl{BBWhN=yfI)e;jH%w}!{M2iUVxLd7Wt1zxp4!Bgi;C@|soSV-oUm%E"
    "WK%y$q<qU+V?yZ?uR|za!|0-Na0S-1wrA~T_lFX{$ftYMs_bLRB|@j-K%OJJKzjz1lc-Yqnj$z`Xeo5Bp#sXJ&5w*8hCnet0rqXR"
    "wH()5j5iSX)rGQu86<m8byF7_8P32o1o9}y#K^diHcA_cprWUFXySwAZybT*xyOEl8=P@hETx4z$25(AJI{jZF=<lkV_^&t4Kp#t"
    "eJy|9tPjt37t`Y@Sm63~mDJ_oPit)09!fxnscrRrxDC0f{2soNGyrfh_uZ*X&ECpBFc_A3BO|Qi5m{L&X~sfhwn3?Q_m-}2Ob2+V"
    "{FS8|o7O2h5M?eL#7E1W=@U#!em}ICh~r0}sFDR;7&4UaMzk*Dq)+>&&n^O5Wr8Sanj}j_ddd<>6gI|Oji=p`9Ru=!`NQ7|8-VXs"
    "xRSSL5Ixt=$ZJKncMGE}<Ave;FqsldbjMA#Y-+~Syp4tjoycrkV~!hrw<-5FnyZ+<!!|<6=jaj?zQ`$=VT;+tAG1Slu=%nx=?U23"
    "IyiZgALCf~U(qpQ{q7lX!t8bQNXc}B(H)gl`~qjQnySjC%nVp9UTgI;kz2PK<=<JvZ+_vrtE8^QcdPlncS}I16TNtxVPW{H!SU3#"
    "eZg~cqq*-hoI>6oa6ezMD`#I+79{v@b2}P*EtWGU1^2utJ}3;F=Oe*xTRiX&Y666B5l<a`(6w<*PUIIcXwa#pv?Jvyil?;pA^uC8"
    "jhH|SLeqs2%IxD2|GTRjD;!=*({06Q@CL$RJZjgZeGB#$^X{zxE=fV&CUydBBbO=`d{a3Y&$7RvGv=+pt+h!(n3Y2v5{+zClK>$}"
    "Y7F)TC#*cikW>A%l{nj;Q>7v%o#?}aqhg7cBfvXLi<vJ3x0&UtLna<jfwwhGnmeeuRi`r$IxO$<sO0VnFVbq>eMEAN3LDeO`ieN("
    "ICqV$w8S)s#t(kY{*jSkiDMTLiS>Fk`HVB!P2~ZOIKOvcL?rL6NDZZ=IZ8@zJf(j43gEQ@%pMtQZ?G}8BuI9cln|TwRmU5+JJ+kf"
    "W=zG3a#OGaR^@!88MWE8K!h1((mn35H9c4_Ziq<DG~$=-lr2#5hDea<b6dvEGqPAqavLZh$tbELh-K1wMw-^D`QEH;07vRe`S?EX"
    "#s-f09%mN2hQ1-LJ5B%5XZ{sWT4kS9ZK`;3hJ?Nx)Yi)&ZoQHo%2t4O{KN|PmMUVAPMO}1ku*7QVv&Yg&>v^~#^wR(d;1|r9(7&L"
    "cTUQa8r3>MDI%cVW{qxcHX^zbMGiV?Bg-HW5IKquNZNqBQ99seH(N7nr{-g7eUFfAnR}h^>a|%!w~^VACYj@p7;j&U45P(6TU-kb"
    "48h3g8Vrp<^-V4o!=#yz*R9E%4DVoKC9pE=E4HK5$yMd|b&!X8_oatttMTt+KJf*cdB>3vG45{b;K05nj>UR{FNV3O!B&D=>^iJ+"
    "I$$Rn4ixkRz?#ul50^lN{a=f)FLQs#7=Da(JoZBc@C!34LKKBfML8%<24Dye>{nIOL(%dWjhc~X9<M3Q?P@H0p8f0UT9i~eJ}Zyn"
    "x@kDbIf-4E^B|RQl_h2dF*gU}2V^pte0!}_ARA@=fp>NT34x4#wkc-h>$(UT?bg|6wsvKY4H=(ltU93|tsGtjYjX+mbH(fY(pn#8"
    "?#VEAwd6#=Oot58w7ztPnIT}LbYw&zh@(UnQ6wvZ(qEWY`T-XpKJWu$sl@7=P0J6~=1K$OXh|725MW<R=JnDM9}tgecHyf{L*^Fu"
    "fvR<H)mBw>Sn|^;qfl7)3JexIgS<)T>eN3d2PiA=N#s?UvV$<l4B&<IFC!xF4P^MypHaV1R(eUJEpG7Ht~<=Hf=*80m9Vi4aG_2#"
    "oM`;(7l*9tK1Ju<6{=U)wr_2n{3`UZwTy^q+;zNLKN9CNJ@g>)_0D7X`R4Tw>tuuG*JbGCdV}_Q6<dnov+^YE#=rhu(jvsGjV{Tl"
    "SEiJoimXTXM_i)HFLxIp?0o%{%SY?l-}aN#N$&Z9%U#0EKe6YX$qQ<;6&_b>D|9jVdJ7K;G)Yyr$?I`{a_J@$N`0TV-Y~JC9AT}f"
    "7v(m$18T$rPv^*V2T%TR)$z~u*x2i+;ibyVueeR+u$EU(Wj`*9sq#5~x+fgsGWl^T6|Gg&I}i+dx`0{%Lsg}loHarplejfRc^xT0"
    "uSu)hj=J?Tv{G5roAG(Na(!&_Z=gH$kayJVC^+oDtz)8EQ&}H3{^cD=Lo#&iWA|Z7q|L6+3#c60qP%Ff*Xba<&}%EHd;Q|aEOXT&"
    ">xCSVR5%~=Ptl6x7g*&eC8qXXqBlp`#+pxU<*iNWcy^9cKY(5@dozcS9e@8D&jJ!P30JARkh5}YI#9iJ-2AY4ki6}v?Zv(Ysi)<N"
    "p}mV+|1GZ+$AcAjStC}|U0y{;T6gMN(HNSRswY74)a^xg+1uM^Z-ap;xi+0B=d7=v{C2;oZ(RJSkzvYhYk2cf58b>tCd0%3q3^3A"
    "IkdhJef!G;m41~oPlI<~A9$FZc*WPdU6VU^PsOy4%9Q(@a|s{M>3^8W9fDLSn5o{CST$7Cua~p%^tDtF#L3bgc64vaKAWxmoh0jZ"
    "aeei+{AFH!NEY9~tPJN$RUiI?PtUvFB+LT`MV-r!pXQQbCqUa6zHgwoKi0kbwnmD!_vz5&)H!7xt(#7Y+xqpuPN|N_L7_rf^`XqJ"
    "nPr#xA;m^9x97V^d$rgfQk6e6<gZ+m81Uf9V*{@4Z(1jw#&HUZ4_$tzcB262U+|hUe+}GMx|Xm0-A%t6#1N+s5S78V{0x<u1#7;-"
    "CBr1@uUIeT6|ZJl!-Oe~jta##c1}B9z+7aB=Ed}w`Xvs-5f&7cN6VgQX*s#6Zz|_K_!tGdyM48@w+7Z--k_W2yd)3gVb&B!gH0+w"
    "ol}ndKhT_z71C%Okv!}%cHCD{XNs5Dk#~Ql(bT&zOKS`&eq8zMdYH5}g4(#Fy{?7r@NjE%K>Y3}$>y3lJw37j+~d1m^}GntJ_fA|"
    "8G&RuC*$U0(N@D=&wFF&5+x0ylTRFj=e&Y0L}T^VxL5Vdjh0q-%%dZ{rEH_{imF46Aq{_zXjYt3l{@t>@xCR^Bz07MlVr_u%#@zA"
    "3g=tVO`G38&M`LriqgEAxUd3u7zsy64u9JOy(716VBM}LA8qP<09#)UQjzjnnr&saEqPn2^43Oz3#XX(0MSgco7UD`6Yg`!((pYN"
    "ZC*FU%&vRdG{EO5;vMCWz_cta2RlXKc~}~^EJdh?TqQjO^WDLUaTol{7v{F;o2v8!!R@m3AKPzBPN*osLVm3;DoG;5uZxk_PO7D|"
    "U=)@WE#bN+gYu5<WlWY9*;ur)^oO%2TDstd>2tBhyMfe(RS<D>AOpO2p@HRGX_4k0s{zrA9l6t7zm@Qi)wt5JR42GgfUa}xDHarn"
    "DTl2nmcIBp)m45mt0KVhmyGuOK3d{2x@p~991^calv-`dbt&rVsVCdwf$;u#`{Rwnn&5gJrf#oE8~spxQ;12x2DlCXunDJd96V;9"
    "aZ^83%FCkYlS*l`Y*g*l8yz95uJ<cVp>m+7V9y`qEq?3n??XU)^G^HPSH@`yTy2{DnQq%&A2eJPJwnQOcdyuH>mhEEp)ZwPt}Ez$"
    "SpEJ6`MHp&-SSR~>3M#ulFwaC=+0#xC6KD6@a94e!wBC_ZCC2QSdmd2aX9Za=5;z&)XA?i(r7A{#~0b32Lut_JFe%yPC{vWm3bdG"
    "Z;rufs#db#rCe-j_~2b1szwIGNEpu{@nN}?-rdV*Le~CPG*<$0PZq79EqDhq#mk_{`%0vTJ??w+B)Tlzp%)B?i(;+3j;2F}Z#ve4"
    ">$Vj>;TMvsuLA2E51p<WjVs>LqK`^GwG9N}RXPlf4St4;_1+BPUA%+m5+SK^_W_7Bx!%po2JMcaySo(?c1~)q$;M9wK8QIx#@GB@"
    "4t$!6pXI8c6|NOs(R!%x3z#b*SG>}uYyPA%&eAQ`r2rbhf8^SD%Tsd(x9BAsY_OF^D}{rQOeH<Ho6lzO2GMef=-nd0BXzmvhc76G"
    "Zj%kQiA&*|v$pZtVxAwWO%dB#fpvq&FWklR8bTu4!(R3IP1G@mNL08(q;A(^rH$!W@18z^e_t+)en3mX>cLRbkfL5kCS9?~5cuWr"
    "6T7*G@a)y?6QwzA6b5spn52_e-r;$!;1l8T&B^_`%RaDM3*g&#+O#)b2*P&X=M=)~=M=yBV{<<I!S`IAD-eq<m>wzA!gpm=qZNqH"
    "<wR@Vq!`yp+TLmB1j!x9b1_~iT^DJm=%5z7bL4VmYEHDFad{)It|~xesux(>63XwzYA)|x<2#*ZIV{jsyuO4VV#q)LIzW0DhZj4j"
    "p8axnyY6N`*-7fJpW(F{SyKa8r8yQsQt@aAEp=gLh@sR~v%BNdK$%gomN(`^FfN&byZ&odA`|8i7FX(@8y@M8-8X+Wuc_R;R&vLB"
    "-Rnd@eC-1BqX}!Q2F^8a+G~uYpYnJZdPm?v>ta(&U0Wpk9LX;Qz)4mw&GV2ruP%n&Q}Kf_h2<IRohwmOMfNsyIny_FleV&}RIH-M"
    "%H8<&CdhL?BDDC$tz`Fj)2Oe#)0Zm87yA8idd&i2jtsWc8q`Yhyw&hLB(-qKZm)9AU2v!(dP;lCDzEX4!nnMDL;0KnnUdt*VEdoD"
    "GAll`6FkUI;gz86+oTugJ^}JfnK1sT4=8roo8n`U`pxsHZTlboIvV2zT&_;m!-?&`p_9)p+umoe;P0Sq=iFOI6-AI03U)L@5L$#%"
    "HhKvDDX04jNKtk$SYI|6O#Vi0p{^7E9F#`d>>Bv(QGF+B$Nys4Z|ts&%!Oi4&CwZ)Ai4PW;~advqdNzc^5VwTd>6kG&co386V(3X"
    "o}*$I0(CqH2zR)@ww0jfZccCN+q-!+aMrt+1g}s*Ql@={SYDaPHXE7*4{*KC$!nTjFtWL>aP7iGu<xTP@15?cYUB-(WiO)lnI%GU"
    "=ns>C4qap1X82)nQ`mz>W}x^?`xJk9tS74?M}u9tefhOWiii)GWJ&BF-T1~(msVdgX{GpXN-6pH>y9k;uWXazERJ)rkmJJh+wHE~"
    "*@{n{%OKlbbqBv;0dAEW7t}23p2e4#-KOZcpu^xOkypxO;+Ioj<eB!Q!GfB2?E7<biaC-m6pNp3hTkc}#^zKLQBP6B7~NJz{kWw6"
    "ZsYv=#pE31$T{*7Me47FyC5^I%_71L5j~B6+>ehKa76CSiBSP1!5`kc{C!;O<(S%h!rE6uir+LodQ+ruZXEvSiEs(!M<qvToq3|?"
    "b&6Z=YARx$%j|U|w!iDwokTrUQhOy2f62MGoB-`|BL(%cB`wPi3eJ!;-^90xT#BD6y5F!p!%8|jN6DMo_86yU#`B1{%X&Sh?G(>n"
    "n?4fDpKN@*q9#IR`zz6<5d2Bkl*}SDZ-ZH~K|wW7rJdrp0F!z3AWcXAR~@U(EiwJtC2cP+;Xc*pLK06-hVTuNI*>W;FWT2Xt|{Ox"
    "1Bk`lc67CCXRVqZ9)7oQ*pY|VbXTkNX$RgqefzHIY~ybItu(*Y-O^8A8<ck4B~LnM7WZAP&UXsiC-egjG{j@T@+!%9?li+DRK<MT"
    ">h_z!Q71}0;eRs}R9A2Njj(^>Dyay<H`ZVwKewPw-0%DqWS0xC_#hoM7k?u%y}GtAa|^1arjnU=<rR|~gb~oJ`oA%FIb>0@gA44U"
    "u%<4qQM$%U#kR90>$sr${I~HPIv3y>QK4LUNJ}`<CGhrv`3soUiBieA^MzKD&?{|*%f9&5q57cx`FyH4DJpg!&+7q}tM>XdccvZN"
    "_g#*;w{N?EF>k*5ynm&z+UMx4aOuI=`fV&^mcw`d&-)3AAfddEN(XiH?eywX(K&KS5#h?z+EVXr8#}mX&#zUll#AT2p}2E#lpW<A"
    "!QjG;8%gqDV16L2y5asu-krQilNDYYFWA@|jx^=|;K42nk-})zLT|YlueQ~QY{U+kcXG>}r)5@X^~p+Bgx|@OJ`$5f*40a->22Gc"
    "%=Suit4bl4nnEs8&0O3ej?%-t=Y4Q&_kk4CrLP)$9ZK8d(ILIkw%b|e;O=otkVoTvn&Y-y5B?RkoL-k@uYu|(3ffN^#k+%=;xxL&"
    "ROL>=3rUid<+mDdN1U@zTVE`wlbq9T*DQzYZSQotld{#mKnI2YF$iuncyNjKU{dyR;%={d*wI=p)<h*8353*LZqYA%sF>3B-5flv"
    "zWMeK*WK<WILYF>%L-NVZjbxePo}J5>u`@(yWbujDp#jo1S*jJ390>iGxXwMuN@5i0rvfLei^ooA7HpUy`VCD^OW3Ra_jCvy;vtd"
    ")<ajrgVpCDZ#xl1LhZp_h5uC$oB%SpH~;`2b01L@r5-Pe7iBpbb~>jhLh&9w`co7|kzuzjM~I>*Ui5S*$}#t@Z-x;<^eB~zLWm4w"
    "*Z2SZ!mqK{!`ts#znRDQOie(y^|@>x;Tezi+6|_i3<JFMzzo<HHTJf7oKqZ<*o0|a7o*`{RMss{zIX3#!mVu1Fs72|=Vrh>9)D~Q"
    "O#;!!V#pcgzg|Q}U%;o5sH{UV@l5a0tkUU2?ilHk#@t@FJdozHMtmJ5V=~f@=#rw6r0C3yW+=;dy3x*~%-!r7j+%C+qN^tmOAMA-"
    "TV>@3b2<{@g1z$xOwYxPKx$^$tnb-Vp`<_VS?2}z?uu{`ldy-JQY|R5x+Q99^y@iI*DCDh;*{@${2Os8EB9EL|4|xG4;9qECoRWc"
    "=VqkT%fiJ*?V3(Y)M`jE&viLh{(PBr*%MYA0sU%z$UT%#i=ZwP9(fp@pxl#Xs<8rKIx69{YKE6-ey@z698px#L@X(Kw(YD%JNE%}"
    "DD&Fg0+v_#stKec?jVX97XPkL&}SYKsi~q{k~&Doy)nJ?Q=EMZy!dpEJ3i<JvzHH;WbUtGo9EEj$|d%&Yf1pi9g<!?iB8oa=DyB("
    "GVyI%FI#HlR*&CR5D5U?*vkAASIPD}rRlFNc}utR@#l}&m!w`YQ5t(-XB&qc+k@9D5GL}{+B5jzAM~$*mw5t8wFA+5G&avxdy)Qf"
    "I9^ra!YIL!xchSqEnIT*4)z1e<Jy_CnQ;Kzqku9c=}s{S8-6RuG_Xqjefr}g(4sL%NY}y6MB4w?*Y!gI(UB^G@TSOVk@8UK^UUs`"
    "8O6&4RP?dBFqn)Qpm4TYGN5kT;qF`Eqii8XUzz*ep-NVjLT*|md|D=<?B5QVE|Z`b8%Wtt9}lHJD4*gyi)NfqH7|G9NHtmmt@Sqo"
    "dV#`5pxsD0P-*2&rO#}>mRcG2j1S=YYX{uJl`+%ma!=_)tlRPV%QH)PL;1juEiIZ>ZA<o@QV>!Wt?cjlYg^EUYrzYZDjP{o=C28Y"
    "SB>Q4Bf>HO(2KkN^*Hz#T!&=U>mgAmi-pSGE1RsFH_p>4Js@DHDBw@TbrEH!g|EJm`)i>gA4A)(jh^rsp{Y~<w@Mr!E6zYOwXIfP"
    "<nv4-T+nrt;|^F?y-qKE_Is&Ve4CKtfbk0wPDxY673qyrsJ*Rp4R*V#{+lheEWrAT+ZXN!9stsyd+H=V-Jv{CtsmftaqW(_s@HxA"
    "w(Gx;C8PGt%IEwqNR4=CZ{u7z<@rcD;#|g$CCDyYp0Y?=t4@8xAl|^ZWLhB7*E`M)9^V%MAr+D@{nb;6KYeHc+f<5nvXbBy5dIN_"
    "f#gPhB-%1WmNxWSld+nu*BjHoQY%UnnYj-B?Sj}?x!-cq8j6)dy}lK~JPZ%oO_GjyU{t5LTm0_oXskPi1xzq+wUlBZ4#Ku&@1<}7"
    "_{?E-9vBKoqZ--*oU-X-Cm<Dw%DP--Gu)5FUz$A|$Mg8Ab&^A|DARAP(y5G`6tZiY=QC@_UzJ*&>x?oH4{x=!ZnACnBaQZ{F3#j4"
    "j==*fH?EW=mz(U<>1Ul+MXo(zS$UJc2iBL{ZVR6Ms-PU(rD81^%dGg`aY)ToSe-N~*YdQc_!QCmvr}$9a;bf?sEiGKPi7p!b#<e8"
    "2}oYVLuo|?YTo!tgC&2bDcx_*^9k8WDJE5@<M&G)WY!bcp9H9RcYc8m-Ofa@axrP>o^452tBVWAgje1?N11&#de2NhIAk;5Nu^oN"
    "f1DZ6OhFygw<yGD4U_}NYdzNKZZCQBV}f^!CN4Xt^PgrQ_sk0ZDU7dYk_T?V)uSXfQm)vv_tVUl+umz)h1V5=j3mq9HT$r*mbxjE"
    ")R?n*x+)RnR@C|OhPeHXv$ikKEn^-9UuUuE>c>HWKZPulS@5XjeQr~U2lzD(0iV|){Xd%Z)$g$IstfEB)+mo5q+?^>N`9&r8f7r0"
    "rd0Q0&BRs6gV=p}xsJpbn)*R^i{2TN{!){vmg)Twtav<8w3$PP#a$I0XNmGvWrIz|J73Hr<hyN{C;MOI+miClfK<&UO%Io||M2p3"
    "6gDXoq|$|t_TmW}#$P6BkOPu92iL7f6Lp5DjnJWFC<*x7xQ}somSQ&*>DD=;J~Ya>B_+oRvG*rBG<sG|5>5{sL-vmXt$i3<16JF{"
    "(M?kX|AO7zln=D(SlfM`vJSyU-9_RDR((cDiIg*mNA(+*UI};Q`pA?GU$sUwO6a%4a!JQQ0DP+@HKoBu+VT!^|JVS}ji3%-UwpuW"
    "225EZ?A2`^e^vVSj1+Lu+p#oQpcLma;O+Xy6lR>PAY(C}rXG<@2OVUfnZEeT3<+-I{<b#x^#M>rM^}s!{i)iqoRhO77WEtZ+Tv-b"
    "LK`Z2e=U4G&HA35?kuFu2U5&oH>JBzP6kQDutY3nPg2TN705|SfN3LEx%jpqu_I@xafL}4OCV?Jr?_Gzy2kRKRp?-d(#>;7*V*`f"
    "%<G2$?>B-{sCU~&0V2p6GO&f0AWM_1Ql1APgBM)-b{$?J)aznjMMn^#;telGaQKP*@^P|pFm2MJgRdTO^WTI5CP0O0raOMl>PWa)"
    "O+HhT9k+S*hD*X_3?+74==&`4{sGvfNb(sAZ}%7bC-){*X>(2msUO)FBUestE=PyU1~UJ&n!CDsN1$+v$lq3TLE`0jZ;I=Yr3F{5"
    "v5MXp86yYi=j-V&V!@4ZF)Ab>=dY8OtR}@h(a@*Sw2$6P{yxrc3l-iLnsCp$v%&3)<u3b*aEgS4)7EKILVEYp9`$bxv|8@dK(F_8"
    "?K@VlL{zu+iIkp;x+O75H)qH-c-q;z&SuE95{mry5Vq~CDo2(`m`VFQhJx8>E><TdMoapmDRD9|Ue;J(F1Iv8ZZ%YS7Lj}(&-y%)"
    "J{*|QV+LoMD=bO~`T(PDy7@7l(rMb!@7MWHQA?c^WfFw48fUbs91PKx^^W)6f@%x5#@SWc4-4JL{>grD^wKFmYN)B4Q0CL?e9>|u"
    "`%Wpe?9OZO&&AM5+46>}d^QD}yNKy)%PQ;sD1`pnh`Yel>L7IE@?aC9!x=2s^DOFzg5JD)@mKs()Btt0-8z6HGj9p`m}rl**mB4p"
    "cHSWEdm-KS=t?90%|{VjC+@CSRMBtRZFS-4K1C_lsi!fKZ8}>y`o_&4T6zP_(?$x9HQV>@f;ruq<mm1r(1f&Yb=vEGM{8=+zX!IK"
    "TCck@*o8S1KLj<qhvV|`NQ=6YdJQEGhA8o^jUPc%HyqxMtUX|{Rzul)3MsTlZoC$g6Vr-1Q$(CWeVwiQe}&zsOw{WzMW!|5W1-r1"
    "rOpn)YV;@()*5gN&$;jmfry7(#k$m03f@j=bkug8F=t7v5joL0$Hv#eIqlK-jD@S5`z>5=%l7R)obZty)>R0zTzR|?ZKR-8vk21("
    "Q;<9mVd0#MI*HQ=Foxg?J=x_0wr+cjIq!=O4wM}XLi$uv;^m6!OjLy-#T~;xa}sZmK%KPcpVdB!_n}$GZ1N{T-ICK3b0{yuWr%gN"
    "eFn3Ny9?-xr|DY_h@&Jw^bdIFlz}jNo_DJP(5{el2RlJvYUBBi@8OeU(L<l`t881^9Rr%nKb<>M)?XL9wa2=R&hUG5lupH>3~dH3"
    "AY2;&%)6-!Bu+Y1%$Ubt%eBB5780zGDR^JPM0AfQyDb6Z`XjJ+(c86Sm1n?YRlh?XrO3DC-WWu<Xcrvn7YV>K(s#3@y=E(Kqp$qL"
    "w5NZN5BY<MA*-K2rUr>~-aC0;s~DSrIuym;H=3-)xS~vye#*DkxW%8yRC;v?p`~-=S!vIn{6VcE)*VaQxok?1g}rG(YG|%;xs=)("
    ">)|-zF~<}?1VL^ez`w_DUix9Q&{R1>)gTse$K2S0#AkdI(+rEMLZP0z_4%}Au+ar&?B83G^w_w3Tw@^<bFKh_3VzWD?M5QO71rjV"
    "?ee|h9gF#hEPrUD_|S($s5IW?uTkuN8^S4>ya(5bFi6)h{`(_%@Vk9SE$$j?O!ZGgYNiiTGpK<#*&`P{8<|lC%lQ9;Dkei=>6P0o"
    "gE$qfhw}8?%9lJj(R59aIX-1CiPkj%$fVtuOW~V0WaZ&8(ST8xKEwL%;MVDUT=ox%O3C1_t15Fj?kQx-4#tmnml&~=k4{8quTFNK"
    "YWbuV%()hmVhlTF`6wNY!Yd`Al->D8hb{kQ3e|U~j*D^*n#k-QDOG14Uegxbe(7vF#-2~4FTa=Cu8MhhWxo=ju(-sa1_d`7zg&#i"
    "5`o-Pdufc)v0xhF5r@}|KcT6@(hpkhsN6NoqxnJbTK0qwI9E~paq}=3&rXrhN4Y@R>bC>4sHXO@T+*@u1XjC`g{Q+@Wy6e&V<DSz"
    "Ozo~z?4WzFo)zoWPqI>YG8lb)djVOvva)l8w?oAxFQWCa-re7f(fh5bwxxuJ<vZ3V=&(k_O8l;B_~DUh@_VUjG0z5h#_g+iPVJ{Q"
    "jYh3mmNlGB>tsrV{{f%JQI+2DePf-9C0V<fqKNiWqrfX`gw^s=ZzGNNVX(VGkd2GOF4ra=pTTYc5st=k_cMI!va91_jjLhAyuP1B"
    "A$Sc3kDnm7?O0b^eDXjfH8-9Q=E(;FfVM`NR?#6%UHPO8lb})GmkI2(&&VCQ@)no3mY<-z(PJ?^Tb`RbxSOgvbY&R&$Eki$GLpiJ"
    "_C%&qj{)HXZC7h^<l`o4ehy^cFaXxRUK1=AXltrmB%H7!rG;UW{l#nM;amdu!{0%>N|^P1^VmjN*}p`X#b&(|B<UPg0(GGOVq<m+"
    "_T#8;nCEWTh&%G{>wa+BvwF-VrWvHW=vwIgbD{GI^d%<FNtbx+?P*E=L#55)wlCehxkzP@ce2$#M!U%M^HW}|4%uXK1KgVFrblvQ"
    "0@t<*74C`7nke-J$VBqxd7j+Kx>q^KXgE-P(%t<bV&Lzr&D@6J8yKL>2Z<?Ks1NQQH%FqD<387dw;nQ~LkpJbT?->w4@8t4Z|YIY"
    "OQTaAMh2ve5R4Pi@M@T>%angP2Kj}HK4>ah979=FGz=TaPi%*)X>3*boRgo=n~)yYa!(nHm{T6_#v6t46Wu=eta|xmDt*wG@_Zl&"
    "R8SBlJ!rfcf8m+7?q)o2I#r1|pOO^w>)-rL?W9z2-e7JQyM0Q{vnURgixKU|Dmx8y)%yL#H2f<53HVa|u6La(w;Ca2t(kO4Us3zU"
    "2zu9U_pM-l#<+QDC;S94F<^I(wrkro_L9lMn@V6jtZsd&6MPE}Q<PsCg1EaaSFms`!z+GK1d9qI9f$S4C76DK?3=+heK9}cEp6Fe"
    "IQ-_-g-C{W9D7e0o~xeuTGUyNQ+i0`RWU<GzPiw-Fo(ToCvC8E@pjsY@C#YkoI=AtRwYq1c7Z=4I_ZXPNPUMTJLDT&z2?_Uj^P}X"
    "8YC+xRI9u%Om>^)*v0v3SrLWBHGVkNtQ(~Je(E9LC{W{8Wok|%#cNfcx&&|XNAN~Ul=Nb1e_Hx(^c~U|T|07Ep^+t4Uj654vh<eF"
    "^R?yavvDqF)10nJY^CrRiFI^5jlCxd#UIJ8+2!n=h|`(iWExT@G#ur%{X+0^FCNQH=)@Ese}9CgZqu%Wc(Iv(1M2Vg1hG|mQ|X~4"
    "L8FK>QP$sp2P5#58pf5oi2zw2->~eQk;}E8_jqiSbL~O<i;+$q!TN)3UrHagWSDwwP<gq}iSC=1oIp@!$jYt~{C1!Ob?=5OF;PxF"
    "Yxvghy4(QDfIR%XiVZ<$6LJ?~clsa68x`(v@O5O5pmKq%#Zin8P92T{OrIL>eN;VG8K_+|c*eHthWS~|qU{U@bt@{Z;57I16VBdT"
    "&4hWK+Q|OH#4-R6<$RTGZ@suYMgJdW{PC)6<20&P!OO_P9QcMw1)%Kz-P~$b|J8oc$q=D>Qd*`@Y(12$3tV@|K?)S%HvU~dZRw+S"
    "L=7`c`p%8YmKmA0eW^I(&Q*y{%zsiJcy#ffHc@1B*vdKom7*~0`&<V2{i%BA&($j6>)^9e7p{xhy;tCoq#m-FGc~f~=ubo@#e`;U"
    "b>=8Qfw;{ofsWJjo+PUvN3GaBvCiMCRo9|+1)y#I5Tve|s+sk=1$;lSdqg~o=t2bPU))w>MQB~J_Y9@_-$`4((8qcu5(sKe-wTNU"
    "vrzJd-WiPb1NN?@;boo<#B$))aI^j05zfMrm$_!|bcRDQ9PL-ZE|c9_d60B77-iX-#;l|0KTVzzInPT~CArtl@OWV&-?N{XvXG~P"
    "yH+4Y+Ly4i8i$Py;7kg-xte+s>+9TtueT(Bc&fa!$J>40>7AhCKtDSyN*8PIw6N4};jQ^MvCne~Uo(M{%%~-dDlX=<f2IqDaOnZN"
    "eUn&{PxDasX{`aea-zWHdok2~K@n5df5vZ<TT9WV5_i>Hj~;aHj74wjM+D81@YZQv6v|cz%DGXadBuLwAl@3;%!?^yq8kfM(_fBq"
    "Ua&)`PZDT-49D?_m(+>&j)v=#yl=KyUmQ&P&NtN*APxsLXNJ8S{#R6_r-G^OFm%chy;%!@LJs(z`rGi%2|VPsP`MDQx{v5TW9L{}"
    "t^5tIMJpsn4$^9IUArrRQ;n~83^w!huKuzXDx9;=+N1(pMUiph6oPfCECr!QJs%;_e(~$(1f+2Sc&uYP2`9iToSn`2qvIVIOGas^"
    "om(9#x8m+o^DBEa6%~FenQYRt(%a|gL=By-CzA?3`LzA+$diO-?AJeSTR?KCA=SqrVp#lcL4a41^JMAztN7&6@_gM7%@SzmuN2S&"
    "LLLuyX0+aBh0?==h%|fB32jC3Q*tj<2+naPgnIoHT<b2m354ZgK-~VgIeG?#@x3`X_I%%2Nxlhx5#G15Kb|)!yX4*eo5uEjJ(%ia"
    "^vxN@O;_HXG1zjgf?mhnXODbvizzBr3{SJzdZH!2%&(ETQp*D0{(?Tg2EB5ZBjxfSU(pao>W~%qTVwl0^B1conP>x&OEd>ov}wL6"
    "KkdVjKS}ywsb>nb9ROEf2P@2$3Qf(92q$vi+X}!o#uoO*=<S_bqQDnL+-EpWSk?MwFuKd;waPv4D$ctnnq8CS=CDW%cXE1N?WJT^"
    "yI?9_@LAtvt@hEoBsrJ{I>}VrrC37KtI@I5uqT4F6+N6eMh<(}B{n+s*1i5CA>HU%s;Lt($OIFyy0SmwP}mf@s_t4$PvS32^1(W)"
    "S2d4c;?O&SZP_NpYcx;hq`!byOX*2IM?JpUk3$&FX(H8KBJ6PrC2SUzbe6Do8KIer^v<HBhbF0x_nTRyNkZ|x6<7EI)zMPbxGJjI"
    "DVAQyfkM6X;ZX7;4wWZz|Hm9@h2X{Mcf0ha(MEMzDlo`U<mugMy|H$mf(JzQ1w;BO2xwYQsOw%MuEJ8i-<%K5Q5d+qayr#wNPJ;X"
    "+1gbAY-ur#;pRvg(m|KsR7g9S-jRr5!?*@06-&Yd8Vqs&qk_q~oJhR^gD~>bq7<op)0Y;9<4Mbksdep?JR{hukk>dI?Jj+qYG#pl"
    "kb$zbBCzXvpFj|tEs#sXgd5?!FNl{L^H5)PTK0^uTuQDKUg--ASz|G9QFuXkPmw>CSFX_}JiJXQSuF^)-9sph-uPXoWLJdZ*ZYRY"
    "aq3@#UmfnbJ0Mc}A+GaXK&*bC?nz~x|3<AuV2O}cb)OWMTFxv)$@Y$IFD6%7nS3lxZjq1nc<T0}PlW@XznU#i#!<h&mxoz)H8+u;"
    "h4bgcHgEf#l){c)r*e<T!dD|V6CyPlezbmqijGHs@8d^yS8;!I5SswIm@0L}Jo62_NjEA>ZVgjemCe6`1{iRV`k?D0(9|cpKeJ_q"
    "z&aHKA(%BBSVsR=ikRKtp7ciVA8Fq8Xvcx9*<SVDTe+0!@}v1tvCpervk<O#XAV9w>QW8c@Y}uq1Ezf_flKsL+<criAfDS6$Bxyb"
    "oH1sjA7RD`SF}5w0A{SY0jXjG`w71AWtwDYyyJtrr#77N)lcd1SjQhsqNFcb0}u{JWSiusHH>utR@5XZ*}?H3SNo+FL;kGvj*ZP)"
    "AJ1-@?%M-SYKC03`QpVEGnd?f^E2@S<*ri8-Iog?>0+-PmCjonh~K7EJ7*j<VEPYi)eRck)PG?q2{KPhIqDl^5C&eDSqm<?77Hcc"
    "D+B6aIa<bR4=6ty=QSSqk2WWQ_iM9%yaC?!;dK{|S;bIGmJW0CwIGHm-x7rw3gO}%;8qS*r4BCC)BX6e{WerZjz+8JX705?ikUBU"
    "9`*OoHESw5?^s&#?Xjm=@NYRf=rL9#@MdR1`gIaIuf%)RFP#$FBClKf8VUVxa@?N^@9&AJ3xtj1eANxF+C;HzkJ94&Aa6nr*USUw"
    ";T^{P^5-jU+r3u_C7W;8y`I$OD9-}>jb7*uVN1f`N<k!PQs<T)dEqnGvqMswx(0}cWXlL+3C#KagYQ~Ry_fI09K>?4NS#njez2y%"
    "0JrYwYo~WY3L*h}9O);)ZB4P+SS#obo!?)>T*RcK{m3>?QRhO~YFW*NWs3U+n*&RJ(-=mtwc8g3NtJqIPbB4Fw$ihBez!SivEsP#"
    "?A6)GpQ6y7`$Jckm=dUL%O*5;N}2p3l>WJJP0P{s3SEJlZrQm980cpg#fj(iI5r3{v|3%qffu=fx+mF$*Z7!~v3GeZEspw(Cvpa#"
    "z_KAS)MpTcr)BB^>!G<9OR&=;qVN_F-^j5lMPI1mY(Zga<6YldLe~>v)0vt}=Cu68zV9oP_&E0EI9qesq-fA~Y!EDf#2eBap$nLR"
    "@sgGVbhMx9`65i~ewHQ!Wn;{y?9ONNz?`@mlnmP&oT0&%efPaIir=G%1X_JK-=B9r5PE6)CTZ+OZ9w=OO5MA7_Tg5sWgEqIsBw|v"
    "^(%+Vau!TBr-mq%#n|Z}iyKrdbPmYwR!%}P(^a0+51y`Twb%dK$q&H0lFy72>B%iO3S!k-k8WjOh>Z8y`yx$4rDB4<>Eo1G06BM)"
    "g$WmWv#Mz$V#W7cs%|_8>5>)HDJ38DnSbRu@(L;I+oL@V-;k$JZJt9rd2Ph_dV^j}m1NFbwaJY(0hlk@uR1>Z>mWn1y$NaXFLi3a"
    "?b}dDz#vX*G*!<%bRFIRPBf?qI;4@pq5o-iYv0+W)2vnUROG|R90C3_BW^UTC!fUrJ91?<HvKby{pU>c-&Xo}V_%2db=F>3eR5f#"
    "nj+%s(p7a;ES~}Q^?(m{_zkeUyf3qq=k^^+D*AkQx)5Vo%+Z&f>NQ$;iId&PtsgcLjQM0JmmOZBq>G+{VS1NLf`E=vy7M{B{v7i1"
    "@<m7y>T)N9RH~&t+L}FzF)T@Y>#MXkhiIHdP{R2i6VY@YakdnrH;USn`+KD3ElNH14iLj5iKxWscC;T?U};ca3>?-wq7WZdtvJdb"
    "^zHF;TQ^ue@s8i*ePVv9X&Z2D);2wR4^nWMxWqiVGaCEcI<v~BHNmPWkPoJq=xfXR1}1=+(D=+yXnZcm7b8$i-O^f+6ce_{;TmpC"
    "+MY^O6Pc_WbtArj6oM!o6sIaXq`%hl)$`}NB(1MN{|`YD=x+"
)


def _load_gbms():
    import base64
    import struct
    import zlib

    data = zlib.decompress(base64.b85decode(_TREE_B85))
    nfeat = len(FEATURE_NAMES3)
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
    for _, _, _, n in GBM_META:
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

    total_trees = sum(n for *_, n in GBM_META)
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
    for mi, (base, lr, sigma, n) in enumerate(GBM_META):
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


GBMS = _load_gbms()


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
          + 2.0 * (1.0 if sc >= 0.6 else 0.0)) / 4.0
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


def solve(games):
    elig, probs, wk, rows = breakout_probs(games)
    if not elig:
        return []
    post = kind_posterior(wk, rows)
    ids = [g.get("id") for g in elig]
    return choose_list(ids, probs, post)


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
