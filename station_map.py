"""
station_map.py - station precipitation queries and a dot map of California stations.

Used by the Past day explorer and Seasonal analogs modes.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ACIS precip strings: M missing, T trace, A/S accumulation flags
PRECIP_SQL = """CASE
    WHEN precip IS NULL OR TRIM(CAST(precip AS VARCHAR)) IN ('', 'M') THEN NULL
    WHEN TRIM(CAST(precip AS VARCHAR)) = 'T' THEN 0.0
    ELSE TRY_CAST(TRIM(REGEXP_REPLACE(CAST(precip AS VARCHAR), '[AS]$', '')) AS DOUBLE)
END"""


def _decade_files(start, end, data_dir="."):
    """The daily_*.parquet files whose decade overlaps [start, end] (they are named by decade)."""
    files = []
    for f in sorted(Path(data_dir).glob("daily_*.parquet")):
        try:
            a, b = (int(x) for x in f.stem.split("_")[1:3])
        except ValueError:
            continue
        if a <= end.year and b >= start.year:
            files.append(str(f))
    return files


def station_totals(start, end, data_dir="."):
    """Precipitation total per station over [start, end] (inclusive), with the number of days that
    reported. Reads only the decade files it needs; the date column is ISO text, so a text range is
    exact and lets DuckDB skip row groups."""
    import duckdb
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    files = _decade_files(start, end, data_dir)
    if not files:
        return pd.DataFrame(columns=["station_id", "total", "n"])
    flist = ", ".join(f"'{f}'" for f in files)
    sql = f"""
        WITH r AS (
            SELECT station_id, {PRECIP_SQL} AS p
            FROM read_parquet([{flist}], union_by_name=true)
            WHERE SUBSTR(CAST(date AS VARCHAR), 1, 10) BETWEEN '{start:%Y-%m-%d}' AND '{end:%Y-%m-%d}'
        )
        SELECT station_id, SUM(p) AS total, COUNT(p) AS n FROM r
        WHERE p IS NOT NULL AND p >= 0 AND p < 25 GROUP BY station_id
    """
    con = duckdb.connect()
    try:
        return con.execute(sql).df()
    finally:
        con.close()


def station_monthly(data_dir=".", start_year=1940):
    """Monthly precipitation total and reporting days for every station and month (long table)."""
    import duckdb
    glob = str(Path(data_dir) / "daily_*.parquet")
    sql = f"""
        WITH r AS (
            SELECT station_id, CAST(SUBSTR(CAST(date AS VARCHAR), 1, 4) AS INTEGER) AS y,
                   CAST(SUBSTR(CAST(date AS VARCHAR), 6, 2) AS INTEGER) AS m, {PRECIP_SQL} AS p
            FROM read_parquet('{glob}', union_by_name=true)
            WHERE CAST(date AS VARCHAR) >= '{start_year}-01-01'
        )
        SELECT station_id, y, m, SUM(p) AS total, COUNT(p) AS n FROM r
        WHERE p IS NOT NULL AND p >= 0 AND p < 25 GROUP BY 1, 2, 3
    """
    con = duckdb.connect()
    try:
        df = con.execute(sql).df()
    finally:
        con.close()
    df["total"] = df["total"].astype("float32")
    df["n"] = df["n"].astype("int16")
    return df


# Precipitation amounts: white-green-blue-purple-magenta, like the usual QPF maps
_RAIN_SCALE = [[0.0, "#d9f0d3"], [0.12, "#7fbf7b"], [0.25, "#1b7837"], [0.4, "#4393c3"],
               [0.55, "#2166ac"], [0.7, "#762a83"], [0.85, "#c51b7d"], [1.0, "#8e0152"]]


BOX = (-124.8, -113.8, 32.3, 42.3)          # lon0, lon1, lat0, lat1 around California


def _outline_xy(box=None, pad=1.0):
    """Coast, border and state lines inside BOX, NaN-separated, from assets/map_lines.npz
    (drawn locally so the map does not depend on a basemap download)."""
    f = Path(__file__).resolve().parent / "assets" / "map_lines.npz"
    if not f.exists():
        return [], []
    xs, ys = [], []
    with np.load(f) as d:
        for k in ("coast", "countries", "states"):
            if k not in d.files:
                continue
            p = d[k].astype(float)
            lo0, lo1, la0, la1 = box or BOX
            out = ~((p[:, 0] >= lo0 - pad) & (p[:, 0] <= lo1 + pad) & (p[:, 1] >= la0 - pad) & (p[:, 1] <= la1 + pad))
            p[out & np.isfinite(p[:, 0])] = np.nan
            xs += list(p[:, 0]) + [np.nan]
            ys += list(p[:, 1]) + [np.nan]
    return xs, ys


_OUTLINE = None


def _base_fig():
    global _OUTLINE
    if _OUTLINE is None:
        _OUTLINE = _outline_xy()
    fig = go.Figure()
    if _OUTLINE[0]:
        fig.add_trace(go.Scatter(x=_OUTLINE[0], y=_OUTLINE[1], mode="lines", hoverinfo="skip",
                                 line=dict(color="#a0aec0", width=1), showlegend=False, connectgaps=False))
    return fig


def fig_station_map(df, title, kind="inches", phone=False, cmax=None):
    """Dot map. df columns: lat, lon, name, value. kind 'inches' (amounts) or 'pct' (% of normal)."""
    fig = _base_fig()
    df = df[np.isfinite(df["value"])]
    if kind == "inches":
        dry = df[df["value"] < 0.005]
        wet = df[df["value"] >= 0.005].sort_values("value")
        if cmax is None:
            cmax = max(0.5, float(np.ceil(np.nanpercentile(wet["value"], 98) * 2) / 2)) if len(wet) else 1.0
        if len(dry):
            fig.add_trace(go.Scatter(
                x=dry["lon"], y=dry["lat"], mode="markers", name="No precipitation",
                marker=dict(size=4 if phone else 5, color="#a0aec0", opacity=0.6),
                text=dry["name"], hovertemplate="%{text}<br>0.00 in<extra></extra>"))
        if len(wet):
            fig.add_trace(go.Scatter(
                x=wet["lon"], y=wet["lat"], mode="markers", name="Precipitation",
                marker=dict(size=6 if phone else 8, color=wet["value"], colorscale=_RAIN_SCALE,
                            cmin=0, cmax=cmax, line=dict(width=0.3, color="#2d3748"),
                            colorbar=dict(title="in", thickness=12, len=0.8)),
                text=wet["name"], customdata=wet["value"],
                hovertemplate="%{text}<br>%{customdata:.2f} in<extra></extra>"))
    else:
        d = df.sort_values("value", key=lambda v: (v - 100).abs())
        fig.add_trace(go.Scatter(
            x=d["lon"], y=d["lat"], mode="markers", name="% of normal",
            marker=dict(size=6 if phone else 8, color=d["value"], colorscale="BrBG", cmin=25, cmax=175,
                        cmid=100, line=dict(width=0.3, color="#2d3748"),
                        colorbar=dict(title="% of<br>normal", thickness=12, len=0.8)),
            text=d["name"], customdata=d["value"],
            hovertemplate="%{text}<br>%{customdata:.0f}% of normal<extra></extra>"))
    lo0, lo1, la0, la1 = BOX
    fig.update_layout(title=title, height=560 if phone else 760, showlegend=False,
                      margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(range=[lo0, lo1], visible=False, constrain="domain"),
                      yaxis=dict(range=[la0, la1], visible=False, constrain="domain",
                                 scaleanchor="x", scaleratio=1 / np.cos(np.radians(37.3))))
    return fig


def latest_reported_day(data_dir=".", min_stations=100):
    """The most recent day on which at least min_stations stations reported precipitation."""
    import duckdb
    files = sorted(Path(data_dir).glob("daily_*.parquet"))
    if not files:
        return None
    sql = f"""
        SELECT SUBSTR(CAST(date AS VARCHAR), 1, 10) AS d, COUNT(*) AS n FROM read_parquet('{files[-1]}')
        WHERE TRIM(CAST(precip AS VARCHAR)) NOT IN ('', 'M') AND precip IS NOT NULL
        GROUP BY 1 HAVING COUNT(*) >= {int(min_stations)} ORDER BY 1 DESC LIMIT 1
    """
    con = duckdb.connect()
    try:
        r = con.execute(sql).fetchone()
    finally:
        con.close()
    return pd.Timestamp(r[0]) if r else None


_LINES = {}


def outline_trace(box=(-129.0, -111.0, 29.0, 45.0)):
    """The coast/border/state lines inside box (lon0, lon1, lat0, lat1) as one Scatter trace."""
    box = tuple(float(b) for b in box)
    if box not in _LINES:
        _LINES[box] = _outline_xy(box, pad=0.5)
    xy = _LINES[box]
    return go.Scatter(x=xy[0], y=xy[1], mode="lines", hoverinfo="skip",
                      line=dict(color="#4a5568", width=1), showlegend=False, connectgaps=False)


def station_pct_for_days(day_weights, years, data_dir=".", min_cover=0.5, min_clim_days=280):
    """% of normal at every station over a weighted set of days (for example the outcome windows
    after days that match some conditions; a day in two windows counts twice).

    day_weights: pandas Series of weights indexed by date. Normal for a station = sum over days of
    weight x that station's average daily precipitation in that calendar month over `years`. A station
    counts when it reported on days carrying at least `min_cover` of the total weight.
    Returns DataFrame station_id, value (% of normal), cover (share of the weight it reported on)."""
    import duckdb
    w = pd.DataFrame({"d": pd.DatetimeIndex(day_weights.index).normalize(),
                      "w": np.asarray(day_weights, dtype=float)}).groupby("d", as_index=False)["w"].sum()
    if w.empty:
        return pd.DataFrame(columns=["station_id", "value", "cover"])
    months = sorted(set(w["d"].dt.month))
    glob = str(Path(data_dir) / "daily_*.parquet")
    sql = f"""
        WITH r AS (
            SELECT station_id, CAST(SUBSTR(CAST(date AS VARCHAR), 1, 10) AS DATE) AS d, {PRECIP_SQL} AS p
            FROM read_parquet('{glob}', union_by_name=true)
            WHERE CAST(SUBSTR(CAST(date AS VARCHAR), 1, 4) AS INTEGER) BETWEEN {int(years[0])} AND {int(years[1]) + 1}
              AND CAST(SUBSTR(CAST(date AS VARCHAR), 6, 2) AS INTEGER) IN ({', '.join(map(str, months))})
        )
        SELECT r.station_id, month(r.d) AS m, SUM(r.p * wt.w) AS swp, SUM(wt.w) AS sw,
               AVG(r.p) AS clim, COUNT(r.p) AS n
        FROM r LEFT JOIN wt ON r.d = wt.d
        WHERE r.p IS NOT NULL AND r.p >= 0 AND r.p < 25
        GROUP BY 1, 2
    """
    con = duckdb.connect()
    try:
        con.register("wt", w)
        g = con.execute(sql).df()
    finally:
        con.close()
    g = g[g["n"] >= min_clim_days]
    g["sw"] = g["sw"].fillna(0.0)
    g["swp"] = g["swp"].fillna(0.0)
    g["normal"] = g["sw"] * g["clim"]
    s = g.groupby("station_id")[["swp", "sw", "normal"]].sum()
    s["cover"] = s["sw"] / float(w["w"].sum())
    s = s[(s["cover"] >= min_cover) & (s["normal"] > 0.02)]
    return pd.DataFrame({"station_id": s.index, "value": 100 * s["swp"] / s["normal"],
                         "cover": s["cover"]}).reset_index(drop=True)


def station_meta(data_dir="."):
    """{station_id: {lat, lon, name, ...}} from stations_meta.jsonl."""
    import json
    out = {}
    with open(Path(data_dir) / "stations_meta.jsonl") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out[d["id"]] = d
    return out


def with_locations(df, meta):
    """Add lat, lon, name to a frame with station_id (rows without a location are dropped)."""
    m = pd.DataFrame.from_dict(meta, orient="index")[["lat", "lon", "name"]]
    return df.join(m, on="station_id", how="inner")


def normal_daily_rates(monthly, normal=(1991, 2020), min_normal_months=15):
    """Each station's normal daily precipitation (in/day) per calendar month, Series indexed by
    (station_id, m): its total over the normal years' nearly complete months (at most 3 missing days)
    divided by their reporting days, from at least `min_normal_months` such months."""
    dim = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    mo = monthly[(monthly["y"] >= normal[0]) & (monthly["y"] <= normal[1])]
    mo = mo[mo["n"] >= dim[mo["m"].to_numpy()] - 3]
    clim = mo.groupby(["station_id", "m"]).agg(t=("total", "sum"), n=("n", "sum"), k=("total", "size"))
    clim = clim[clim["k"] >= min_normal_months]
    return (clim["t"] / clim["n"]).rename("daily")


def station_period(start, end, monthly, data_dir=".", normal=(1991, 2020), min_normal_months=15):
    """Every station's precipitation over [start, end] with its normal.

    monthly: station_monthly() table, for the normals. A station's normal daily precipitation in a
    calendar month = its total over the normal years' nearly complete months (at most 3 missing days)
    divided by their reporting days, from at least `min_normal_months` such months.
    Returns station_id, total (in, reported days only), reported, days, missing, normal_reported (normal over
    the days it reported), normal_full (over every day), pct (total / normal_reported)."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    files = _decade_files(start, end, data_dir)
    cols = ["station_id", "total", "reported", "days", "missing", "normal_reported", "normal_full", "pct"]
    if not files:
        return pd.DataFrame(columns=cols)
    import duckdb
    flist = ", ".join(f"'{f}'" for f in files)
    sql = f"""
        WITH r AS (
            SELECT station_id, CAST(SUBSTR(CAST(date AS VARCHAR), 6, 2) AS INTEGER) AS m, {PRECIP_SQL} AS p
            FROM read_parquet([{flist}], union_by_name=true)
            WHERE SUBSTR(CAST(date AS VARCHAR), 1, 10) BETWEEN '{start:%Y-%m-%d}' AND '{end:%Y-%m-%d}'
        )
        SELECT station_id, m, SUM(p) AS tot, COUNT(p) AS n FROM r
        WHERE p IS NOT NULL AND p >= 0 AND p < 25 GROUP BY 1, 2
    """
    con = duckdb.connect()
    try:
        g = con.execute(sql).df()
    finally:
        con.close()
    if g.empty:
        return pd.DataFrame(columns=cols)
    clim = normal_daily_rates(monthly, normal, min_normal_months)
    days_in = pd.Series(pd.date_range(start, end, freq="D").month).value_counts()   # days per calendar month
    g = g.join(clim, on=["station_id", "m"])
    g["norm_rep"] = g["n"] * g["daily"]
    g["norm_full"] = g["m"].map(days_in).astype(float) * g["daily"]
    s = g.groupby("station_id").agg(total=("tot", "sum"), reported=("n", "sum"),
                                    normal_reported=("norm_rep", lambda x: x.sum(min_count=len(x))),
                                    normal_full=("norm_full", lambda x: x.sum(min_count=len(x))))
    ndays = int((end - start).days) + 1
    s["days"] = ndays
    s["missing"] = ndays - s["reported"]
    s["pct"] = np.where(s["normal_reported"] > 0.005, 100 * s["total"] / s["normal_reported"], np.nan)
    return s.reset_index()[cols]


def period_by_year(start, end, data_dir=".", first_year=None):
    """Every station's precipitation over the same calendar days as [start, end] in every year of the
    record: a row per station, window and calendar month `m`, with `year` = the year the window starts,
    total (in) and reported (days with a report). Windows are [start, end] moved by whole years, earlier and later (Feb 29 becomes
    Feb 28). Meant for periods of at most a year, so the windows do not overlap."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    files = _decade_files(pd.Timestamp(1800, 1, 1), pd.Timestamp(2200, 1, 1), data_dir)
    cols = ["station_id", "year", "m", "total", "reported"]
    if not files:
        return pd.DataFrame(columns=cols)
    if first_year is None:
        first_year = min(int(Path(f).stem.split("_")[1]) for f in files)
    wins = []
    last_year = pd.Timestamp.now().year
    for k in range(start.year - last_year, start.year - first_year + 1):   # later years too (k < 0)
        s = start - pd.DateOffset(years=k)
        e = end - pd.DateOffset(years=k)
        wins.append((int(s.year), f"{s:%Y-%m-%d}", f"{e:%Y-%m-%d}"))
    import duckdb
    flist = ", ".join(f"'{f}'" for f in files)
    vals = ", ".join(f"({y}, '{s}', '{e}')" for y, s, e in wins)
    sql = f"""
        WITH w(year, s, e) AS (VALUES {vals}),
        r AS (
            SELECT station_id, SUBSTR(CAST(date AS VARCHAR), 1, 10) AS d, {PRECIP_SQL} AS p
            FROM read_parquet([{flist}], union_by_name=true)
            WHERE SUBSTR(CAST(date AS VARCHAR), 1, 10) BETWEEN '{min(w[1] for w in wins)}' AND '{max(w[2] for w in wins)}'
        )
        SELECT r.station_id, w.year, CAST(SUBSTR(r.d, 6, 2) AS INTEGER) AS m,
               SUM(r.p) AS total, COUNT(r.p) AS reported
        FROM r JOIN w ON r.d >= w.s AND r.d <= w.e
        WHERE r.p IS NOT NULL AND r.p >= 0 AND r.p < 25
        GROUP BY 1, 2, 3
    """
    con = duckdb.connect()
    try:
        g = con.execute(sql).df()
    finally:
        con.close()
    return g[cols] if len(g) else pd.DataFrame(columns=cols)


def rank_years(by_month, ids, start, end, max_missing, rates=None, min_years=10, min_stations=3,
               min_coverage=0.8):
    """Rank the years for the stations in `ids`, scored like the period's headline % of normal.

    by_month: period_by_year() rows (station, year, calendar month, total, reported).
    Yardstick: each station's normal daily rate per calendar month (`rates`, from normal_daily_rates),
    summed over the days it reported, exactly as the headline does. A station without a 1991-2020
    normal (mostly early ones that closed before 1991) uses its own all-years daily rate per month,
    scaled by the typical normal / own-rate ratio of the stations that have both.
    The selected year (start's) counts the stations with a normal and at most `max_missing` missing
    days, so it matches the headline. Other years count any station whose reported days cover at
    least `min_coverage` of its normal precipitation for the period (old records are gappy; a missed
    dry month barely matters, a missed January does). Years with fewer than `min_stations` are left
    out. Returns year, pct, stations, wet_rank (1 = wettest), dry_rank."""
    cols = ["year", "pct", "stations", "wet_rank", "dry_rank"]
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    target = start.year
    ndays = int((end - start).days) + 1
    days_m = pd.Series(pd.date_range(start, end, freq="D").month).value_counts().rename("days")
    a = by_month[by_month["station_id"].isin(set(ids))]
    if a.empty:
        return pd.DataFrame(columns=cols)
    a = a.join(days_m, on="m")
    # each station's own daily rate per month, from months it mostly reported, in enough years
    good = a[a["reported"] >= 0.8 * a["days"]]
    own = good.groupby(["station_id", "m"]).agg(t=("total", "sum"), n=("reported", "sum"), k=("year", "nunique"))
    own = own[own["k"] >= min_years]
    own = (own["t"] / own["n"]).rename("own")
    months = list(days_m.index)
    full_months = own.groupby(level=0).size()
    own = own[own.index.get_level_values(0).isin(full_months[full_months == len(months)].index)]
    rate = pd.Series(dtype=float, name="rate")
    with_normal = set()
    if rates is not None:
        r = rates[rates.index.get_level_values(1).isin(months)]
        cnt = r.groupby(level=0).size()
        r = r[r.index.get_level_values(0).isin(cnt[cnt == len(months)].index)]
        with_normal = set(r.index.get_level_values(0))
        norm_full = (r * days_m.reindex(r.index.get_level_values(1)).to_numpy()).groupby(level=0).sum()
        own_full = (own * days_m.reindex(own.index.get_level_values(1)).to_numpy()).groupby(level=0).sum()
        both = norm_full.index.intersection(own_full.index)
        ratio = float(np.median(norm_full[both] / own_full[both])) if len(both) >= 3 else np.nan
        extra = own[~own.index.get_level_values(0).isin(with_normal)] * ratio if np.isfinite(ratio) else own.iloc[:0]
        rate = pd.concat([r.rename("rate"), extra.rename("rate")])
    else:
        rate = own.rename("rate")
    a = a.join(rate, on=["station_id", "m"], how="inner")
    a["expect"] = a["reported"] * a["rate"]
    a["fullexp"] = a["days"] * a["rate"]
    sy = a.groupby(["station_id", "year"]).agg(total=("total", "sum"), expect=("expect", "sum"),
                                              reported=("reported", "sum"))
    # the full-period normal counts every month of the window, reported or not
    fullexp = rate.mul(days_m.reindex(rate.index.get_level_values(1)).to_numpy()).groupby(level=0).sum()
    sy = sy.join(fullexp.rename("fullexp"), on="station_id")
    sy = sy[sy["fullexp"] > 0.005].reset_index()
    is_t = sy["year"] == target
    keep_t = is_t & sy["station_id"].isin(with_normal if rates is not None else set(sy["station_id"])) \
        & (sy["reported"] >= ndays - max_missing)
    keep_o = ~is_t & (sy["expect"] >= min_coverage * sy["fullexp"])
    sy = sy[keep_t | keep_o]
    y = sy.groupby("year").agg(total=("total", "sum"), expect=("expect", "sum"), stations=("station_id", "size"))
    y = y[(y["stations"] >= min_stations) & (y["expect"] > 0)]
    if y.empty:
        return pd.DataFrame(columns=cols)
    y["pct"] = 100 * y["total"] / y["expect"]
    y["wet_rank"] = y["pct"].rank(ascending=False, method="min").astype(int)
    y["dry_rank"] = y["pct"].rank(ascending=True, method="min").astype(int)
    return y.reset_index()[cols]
