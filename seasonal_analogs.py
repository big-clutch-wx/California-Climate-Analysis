"""
seasonal_analogs.py - past seasons whose climate drivers best match a chosen state, and what
California precipitation did in them. The UI is seasonal_mode.py.

A season is named by the year its last month falls in (Dec 2024-Feb 2025 is DJF 2025; Oct 2024-Apr
2025 is the 2025 wet season).
"""

import numpy as np
import pandas as pd

MON = "JFMAMJJASOND"
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
WY_JUL = "Jul-Jun water year"
WY_OCT = "Oct-Sep water year"
CUSTOM = "Custom months"
WINDOWS = {WY_JUL: [7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6],
           WY_OCT: [10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9]}
WET_SEASON = WY_JUL                       # kept for older callers


def month_span(start, end):
    """Months from start to end inclusive, going round the end of the year (Nov-Mar = 11,12,1,2,3)."""
    n = (end - start) % 12 + 1
    return [(start + i - 1) % 12 + 1 for i in range(n)]


def span_name(months):
    if len(months) == 1:
        return MONTH_NAMES[months[0] - 1]
    if len(months) <= 6:
        return "".join(MON[m - 1] for m in months)
    return f"{MONTH_NAMES[months[0] - 1]}-{MONTH_NAMES[months[-1] - 1]}"


# drivers that make sense as a season mean (MJO and the category-only indices are left out)
DRIVERS = ["enso", "pdo", "soi", "qbo", "pna", "ao", "nao", "epo", "wpo", "aleu", "goa", "wcr", "eamt", "npj", "jlat"]
DEFAULT_DRIVERS = ["enso", "pdo", "qbo"]
NORMAL = (1991, 2020)


def wraps(months):
    return months[0] > months[-1]


def season_of(dates, months):
    """Season year of each date (NaN outside the window)."""
    idx = pd.DatetimeIndex(dates)
    m = idx.month.to_numpy()
    inside = np.isin(m, months)
    y = idx.year.to_numpy().astype(float)
    if wraps(months):
        y = np.where(m >= months[0], y + 1, y)
    return np.where(inside, y, np.nan)


def season_span(months, year):
    """First and last day of one season."""
    y0 = year - 1 if wraps(months) else year
    start = pd.Timestamp(year=y0, month=months[0], day=1)
    end = pd.Timestamp(year=year, month=months[-1], day=1) + pd.offsets.MonthEnd(0)
    return start, end


def season_label(months, year):
    s, e = season_span(months, year)
    if len(months) == 1:
        return f"{s:%b %Y}"
    return f"{s:%b %Y}-{e:%b %Y}" if s.year != e.year else f"{s:%b}-{e:%b %Y}"


def driver_seasons(ix, keys, months, min_cover=0.8):
    """Season-mean value of each driver: DataFrame indexed by season year, one column per key."""
    cols = {}
    for k in keys:
        s = ix.values.get(k)
        if s is None or s.empty:
            continue
        s = s[np.isfinite(s.to_numpy(dtype=float))]
        sy = season_of(s.index, months)
        df = pd.DataFrame({"v": s.to_numpy(dtype=float), "y": sy}).dropna()
        g = df.groupby("y")["v"].agg(["mean", "count"])
        ndays = np.array([(season_span(months, int(y))[1] - season_span(months, int(y))[0]).days + 1
                          for y in g.index])
        g = g[g["count"] >= min_cover * ndays]
        cols[k] = g["mean"]
    out = pd.DataFrame(cols)
    out.index = out.index.astype(int)
    return out.sort_index()


def latest_values(ix, keys, days=30):
    """A starting point for the target: monthly indices' last value, daily ones' mean of the last
    `days` days."""
    import oscillations as osc
    out = {}
    for k in keys:
        s = ix.values.get(k)
        if s is None or s.empty:
            continue
        if osc.REGISTRY[k].freq == "monthly":
            out[k] = float(s.iloc[-1])
        else:
            out[k] = float(s[s.index > s.index[-1] - pd.Timedelta(days=days)].mean())
    return out


def precip_seasons(daily, months, min_cover=0.9):
    """Regional precipitation per season: total (in), filled for a few missing days by the season's
    own daily mean, and each month's total. daily: frame with column p indexed by day."""
    p = daily["p"]
    sy = season_of(p.index, months)
    df = pd.DataFrame({"p": p.to_numpy(dtype=float), "y": sy, "m": p.index.month}).dropna(subset=["y"])
    df["ok"] = np.isfinite(df["p"])
    g = df.groupby("y").agg(n=("p", "size"), ok=("ok", "sum"), tot=("p", "sum"))
    full = np.array([(season_span(months, int(y))[1] - season_span(months, int(y))[0]).days + 1
                     for y in g.index])
    good = (g["n"] >= full) & (g["ok"] >= min_cover * full)
    total = (g["tot"] * full / g["ok"].clip(lower=1))[good]
    total.index = total.index.astype(int)
    mon = df[df["y"].isin(total.index)].groupby(["y", "m"])["p"].mean().unstack() \
        * pd.Series({m: pd.Timestamp(2001, m, 1).days_in_month for m in range(1, 13)})
    mon.index = mon.index.astype(int)
    return total.sort_index(), mon.reindex(columns=months)


def standardize(drv):
    mu, sd = drv.mean(), drv.std(ddof=1).replace(0, np.nan)
    return mu, sd


def find_analogs(drv, target, k=8, exclude=()):
    """Closest seasons to the target: each driver is scaled by its own spread across seasons, and
    the distance is the root-mean-square difference. drv: seasons x drivers (complete rows only)."""
    keys = [c for c in drv.columns if c in target]
    d = drv[keys].dropna()
    d = d[~d.index.isin(list(exclude))]
    if d.empty or not keys:
        return pd.DataFrame(columns=["distance"] + keys)
    mu, sd = standardize(drv[keys].dropna())
    t = np.array([target[c] for c in keys], dtype=float)
    zs = (d - mu) / sd
    zt = (t - mu.to_numpy()) / sd.to_numpy()
    dist = np.sqrt(((zs - zt) ** 2).mean(axis=1))
    out = d.copy()
    out.insert(0, "distance", dist)
    return out.sort_values("distance").head(k)


def adjust_trend(total, detrend):
    """Season totals with the linear trend removed (kept at its level in the middle of the normal
    period), so a composite is not wetter or drier just because its years are early or late."""
    if not detrend or len(total) < 10:
        return total
    y = total.index.to_numpy(dtype=float)
    b = np.polyfit(y, total.to_numpy(dtype=float), 1)[0]
    mid = (NORMAL[0] + NORMAL[1]) / 2
    return total - b * (y - mid)


def normal_of(total):
    base = total[(total.index >= NORMAL[0]) & (total.index <= NORMAL[1])]
    if len(base) < 15:
        base = total
    return float(base.mean())


def composite(total, years, n_rand=5000, seed=0):
    """% of normal of the mean over `years`, and how it compares with random sets of as many
    seasons: the share of random sets that are drier, and a two-sided p-value."""
    years = [y for y in years if y in total.index]
    normal = normal_of(total)
    if not years or normal <= 0:
        return dict(pct=np.nan, normal=normal, n=0, frac_drier=np.nan, p=np.nan, per_year={})
    r = float(total.loc[years].mean() / normal)
    rng = np.random.default_rng(seed)
    pool = total.to_numpy(dtype=float)
    k = len(years)
    rand = np.array([pool[rng.choice(len(pool), k, replace=False)].mean() for _ in range(n_rand)]) / normal
    frac = float((rand < r).mean())
    p = float(min(1.0, 2 * min(frac, 1 - frac + 1.0 / n_rand)))
    return dict(pct=100 * r, normal=normal, n=k, frac_drier=frac, p=p,
                per_year={y: 100 * float(total.loc[y] / normal) for y in years},
                rand_lo=100 * float(np.percentile(rand, 5)), rand_hi=100 * float(np.percentile(rand, 95)))


def confidence_label(p, n):
    if not np.isfinite(p) or n < 3:
        return "too few seasons to say"
    if p < 0.05:
        return "strong (fewer than 1 in 20 random sets of seasons are this far from normal)"
    if p < 0.2:
        return "some (random sets of seasons get this far from normal fairly often)"
    return "weak (no different from a random set of seasons)"


def hindcast(drv, total, k):
    """Leave-one-out check of the method with these drivers: each past season is 'forecast' from
    its analogs among the other seasons. Returns the correlation between forecast and actual % of
    normal, the share of seasons with the right side of normal, and the number of seasons."""
    years = [y for y in drv.dropna().index if y in total.index]
    if len(years) < 15:
        return np.nan, np.nan, len(years)
    d = drv.loc[years].dropna()
    tot = total.loc[d.index]
    normal = normal_of(total)
    fc, ac = [], []
    for y in d.index:
        a = find_analogs(d, d.loc[y].to_dict(), k=k, exclude=(y,))
        if len(a) == 0:
            continue
        fc.append(tot.loc[a.index].mean() / normal)
        ac.append(tot.loc[y] / normal)
    fc, ac = np.array(fc), np.array(ac)
    if len(fc) < 10 or np.std(fc) == 0:
        return np.nan, np.nan, len(fc)
    r = float(np.corrcoef(fc, ac)[0, 1])
    hit = float(((fc >= 1) == (ac >= 1)).mean())
    return r, hit, len(fc)


def station_composite(monthly, months, years, min_normal_years=15, max_missing=3):
    """% of normal at each station for the mean of `years`, from the long monthly table
    (station_id, y, m, total, n). A season counts at a station only when every month in it is
    nearly complete (at most `max_missing` missing days)."""
    m = monthly[monthly["m"].isin(months)].copy()
    dim = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    m = m[m["n"] >= dim[m["m"].to_numpy()] - max_missing]
    m["sy"] = m["y"] + ((m["m"] >= months[0]) & wraps(months)).astype(int)
    g = m.groupby(["station_id", "sy"]).agg(tot=("total", "sum"), nm=("m", "size"))
    g = g[g["nm"] == len(months)].reset_index()
    base = g[(g["sy"] >= NORMAL[0]) & (g["sy"] <= NORMAL[1])].groupby("station_id")["tot"].agg(["mean", "size"])
    base = base[(base["size"] >= min_normal_years) & (base["mean"] > 0.05)]
    an = g[g["sy"].isin(list(years))].groupby("station_id")["tot"].agg(["mean", "size"])
    need = max(2, int(np.ceil(len(years) / 2)))
    an = an[an["size"] >= need]
    j = an.join(base, lsuffix="_an", rsuffix="_n", how="inner")
    return pd.DataFrame({"station_id": j.index, "value": 100 * j["mean_an"] / j["mean_n"],
                         "seasons": j["size_an"]}).reset_index(drop=True)
