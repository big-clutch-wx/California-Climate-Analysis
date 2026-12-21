"""
period_mode.py - "Period summary" (History): precipitation for any water year, month or custom range,
as a filled map and region numbers, with the period's ERA5 averages against 1991-2020.

Station numbers come from the ACIS Parquet files (station_map.station_period); ERA5 region averages
from records/era5/region_series.npz in the bucket (build_records_era5.py --region-series).
"""

import datetime as dt
import io

import numpy as np
import pandas as pd
import streamlit as st

import importlib

import filled_map
import records_defs as R
import records_mode
import station_map
import table_image

# A running app can keep an older copy of a module it imported before an update (Streamlit reloads the
# page's own file, not always its imports). Reload any that lack what this page needs.
for _mod, _names in ((station_map, ("station_period", "station_monthly", "latest_reported_day", "with_locations",
                                    "normal_daily_rates")),
                     (filled_map, ("show", "region_polygons"))):
    if not all(hasattr(_mod, n) for n in _names):
        importlib.reload(_mod)

PERIOD_TYPES = ["Water year (Jul-Jun)", "Month", "Custom"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


@st.cache_data(ttl=24 * 3600, show_spinner="Totalling every station's monthly precipitation (once a day)...")
def _monthly(data_dir):
    return station_map.station_monthly(data_dir)


@st.cache_data(ttl=3 * 3600, show_spinner="Adding up the stations...", max_entries=24)
def _period(start, end, data_dir):
    return station_map.station_period(start, end, _monthly(data_dir), data_dir)


@st.cache_data(ttl=6 * 3600, show_spinner="Adding up the same days in every year for the ranking...", max_entries=12)
def _by_year(start, end, data_dir):
    return station_map.period_by_year(start, end, data_dir)


def _ordinal(n):
    n = int(n)
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _year_label(start, end, year, wy=False):
    if wy:
        return f"{year}-{str(year + 1)[2:]}"
    s = start - pd.DateOffset(years=start.year - year)
    e = end - pd.DateOffset(years=start.year - year)
    if start.month == end.month and start.year == end.year:
        return f"{s:%b %Y}"
    return f"{s.year}-{str(e.year)[2:]}" if e.year != s.year else str(s.year)


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def _latest(data_dir):
    return station_map.latest_reported_day(data_dir)


@st.cache_data(ttl=24 * 3600, show_spinner="Loading the ERA5 region averages...")
def _series(refresh=0):
    with np.load(io.BytesIO(records_mode._get("era5/region_series.npz"))) as z:
        return {k: z[k] for k in z.files}


def _pick_period(today, last):
    kind = st.radio("Period", PERIOD_TYPES, horizontal=True, key="ps_kind")
    if kind == PERIOD_TYPES[0]:
        wy_now = today.year + 1 if today.month >= 7 else today.year
        years = list(range(wy_now, 1890, -1))
        wy = st.selectbox("Water year", years, key="ps_wy",
                          format_func=lambda y: f"{y - 1}-{str(y)[2:]} (Jul {y - 1} - Jun {y})")
        start, end, label = pd.Timestamp(wy - 1, 7, 1), pd.Timestamp(wy, 6, 30), f"Water year {wy - 1}-{str(wy)[2:]}"
    elif kind == "Month":
        c1, c2, _ = st.columns([1, 1, 2])
        with c1:
            y = st.number_input("Year", 1890, today.year, today.year, key="ps_year")
        with c2:
            m = st.selectbox("Month", range(1, 13), index=today.month - 1, format_func=lambda i: MONTHS[i - 1],
                             key="ps_month")
        start = pd.Timestamp(int(y), int(m), 1)
        end = start + pd.offsets.MonthEnd(0)
        label = f"{MONTHS[m - 1]} {int(y)}"
    else:
        default = ((last - pd.Timedelta(days=29)).date(), last.date())
        rng = st.date_input("Dates", value=default, min_value=dt.date(1890, 1, 1), max_value=last.date(),
                            key="ps_range", format="YYYY-MM-DD")
        if not isinstance(rng, (tuple, list)) or len(rng) != 2:
            st.info("Pick the first and last day.")
            st.stop()
        start, end = pd.Timestamp(rng[0]), pd.Timestamp(rng[1])
        label = f"{start:%b %d, %Y} - {end:%b %d, %Y}"
    partial = end > last
    if partial:
        if start > last:
            st.info(f"Station reports run to {last:%b %d, %Y}; this period has not started yet.")
            st.stop()
        end = last
        label += f" (to {last:%b %d})"
    return start, end, label, partial


def render(station_scope, meta, data_dir, refresh_button, selected_regions, phone=False):
    st.header("Period summary")
    st.caption("Precipitation for any water year, month or stretch of days at every station, as a map and "
               "region totals, with the period's ERA5 averages (pressure, heights, temperature, wind, moisture) "
               "against 1991-2020.")
    today = pd.Timestamp.now(tz="America/Los_Angeles").tz_localize(None).normalize()
    last = _latest(str(data_dir)) or (today - pd.Timedelta(days=1))
    start, end, label, partial = _pick_period(today, pd.Timestamp(last))
    ndays = int((end - start).days) + 1

    c1, c2 = st.columns([1, 1]) if not phone else (st.container(), st.container())
    with c1:
        cap = min(ndays - 1, 90)
        default = int(min(cap, round(0.05 * ndays)))
        max_missing = st.slider("Most missing days a station may have", 0, max(cap, 1), default, key=f"ps_miss_{min(ndays, 400)}",
                                help="Stations missing more days than this are left out. % of normal only "
                                     "counts the days a station reported, so a few gaps do not make it look dry, "
                                     "but its inches total does come out low.") if cap > 0 else 0
    with c2:
        shows = st.radio("Map shows", ["% of normal", "Inches"], horizontal=True, key="ps_map")

    d = _period(start, end, str(data_dir))
    d = d[d["missing"] <= max_missing]
    if d.empty:
        st.info("No station has few enough missing days for this period.")
        return
    d = station_map.with_locations(d, meta)
    ids, scope = station_scope()
    sel = d[d["station_id"].isin(set(ids))]

    # ---- region numbers -----------------------------------------------------------
    st.subheader(f"{scope}: {label}")
    have_n = sel.dropna(subset=["pct"])
    m1, m2, m3 = st.columns(3)
    m1.metric("Average precipitation", f"{sel['total'].mean():.2f} in" if len(sel) else "-",
              help="Mean of the stations' totals in the selected region(s).")
    if len(have_n):
        pct = 100 * have_n["total"].sum() / have_n["normal_reported"].sum()
        m2.metric("% of normal", f"{pct:.0f}%",
                  help="Total of the stations with a 1991-2020 normal divided by their normal over the same days.")
        m3.metric(f"Normal {'to date' if partial else 'for the period'}",
                  f"{have_n['normal_full'].mean():.2f} in", help="Average of the same stations' normals.")
    m4, m5, _ = st.columns(3)
    m4.metric("Stations", f"{len(sel):,}", help=f"Reporting with at most {max_missing} missing days.")
    if len(sel):
        top = sel.loc[sel["total"].idxmax()]
        m5.metric("Wettest station", f"{top['total']:.2f} in")
        m5.caption(str(top["name"]))

    # ---- rank among all years -------------------------------------------------------
    rank_txt = ""
    ranks = None
    if ndays <= 366:
        try:
            ranks = station_map.rank_years(_by_year(start, end, str(data_dir)), ids, start, end, max_missing,
                                           rates=station_map.normal_daily_rates(_monthly(str(data_dir))))
        except Exception as exc:  # noqa: BLE001
            st.caption(f"Could not rank the years ({type(exc).__name__}).")
    if ranks is not None and (ranks["year"] == start.year).any():
        me = ranks[ranks["year"] == start.year].iloc[0]
        n_y = len(ranks)
        wet, dry = int(me["wet_rank"]), int(me["dry_rank"])
        side = f"{_ordinal(wet)} wettest" if wet <= dry else f"{_ordinal(dry)} driest"
        rank_txt = f"{side} of {n_y} since {int(ranks['year'].min())}"
        r1, r2, r3 = st.columns(3)
        r1.metric("Rank", f"{_ordinal(wet) if wet <= dry else _ordinal(dry)} {'wettest' if wet <= dry else 'driest'}",
                  help="Among the same calendar days in every year with enough stations. Each year is scored like the "
                       "% of normal above: its stations' total over their 1991-2020 normals for these days, using the "
                       "stations that have a normal, so a changing network does not tilt it.")
        r2.metric("Years ranked", f"{n_y}", help=f"{int(ranks['year'].min())} on" + (" (same days each year)" if partial else "")
                  + ". This period counts the stations in the % of normal above. Other years count any station "
                  "whose reports cover at least 80% of its normal precipitation for these days, and need at "
                  "least 3 such stations.")
        r3.metric("Wettest year", _year_label(start, end, wy=label.startswith('Water year'), year=int(ranks.loc[ranks['pct'].idxmax(), 'year'])),
                  f"{ranks['pct'].max():.0f}% of normal", delta_color="off")
        with st.expander(f"Every year, {label.split(' (')[0]}{' (same days)' if partial else ''}"):
            import plotly.graph_objects as go
            colors = ["#d97706" if y == start.year else ("#93b4e8" if n < 5 else "#3b82f6")
                      for y, n in zip(ranks["year"], ranks["stations"])]
            # a period that crosses New Year (a water year) is plotted at the year it ends in
            x_year = ranks["year"] + (end.year - start.year)
            names = [_year_label(start, end, int(y), label.startswith("Water year")) for y in ranks["year"]]
            fig = go.Figure(go.Bar(x=x_year, y=ranks["pct"], marker_color=colors,
                                   customdata=np.c_[ranks["wet_rank"], ranks["stations"], names],
                                   hovertemplate="%{customdata[2]}: %{y:.0f}% of normal<br>#%{customdata[0]} "
                                                 "wettest, %{customdata[1]} stations<extra></extra>"))
            fig.add_hline(y=100, line_color="#888", line_width=1)
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="% of normal",
                              showlegend=False)
            st.plotly_chart(fig, use_container_width=True, key="ps_rank_chart")
            st.caption("Lighter bars: fewer than 5 stations that year, so less certain. Missing years had fewer "
                       "than 3 stations whose reports cover most of their normal for these days.")
            tab = ranks.sort_values("wet_rank").assign(
                Period=lambda t: [_year_label(start, end, int(y), label.startswith('Water year')) for y in t["year"]])
            tab = tab.rename(columns={"wet_rank": "Wettest rank", "pct": "% of normal", "stations": "Stations"})
            table_image.show_table(st, tab[["Wettest rank", "Period", "% of normal", "Stations"]].round({"% of normal": 0}),
                                   use_container_width=True, hide_index=True, title=f"{scope}: {label}, every year")
    elif ndays > 366:
        st.caption("Rankings are for periods of a year or less.")

    # ---- map ---------------------------------------------------------------------
    rank_bit = f"\n{scope}: {rank_txt}" if rank_txt else ""
    if shows == "% of normal":
        dm = d.dropna(subset=["pct"])
        filled_map.show(st, dm["lat"], dm["lon"], dm["pct"], f"Precipitation vs normal, {label}",
                        f"% of the 1991-2020 average over the days each station reported · {len(dm):,} stations, "
                        f"at most {max_missing} missing days{rank_bit}", kind="pct", phone=phone, key="ps_png", days=ndays,
                        file_name=f"precip_pct_{start:%Y%m%d}_{end:%Y%m%d}.png")
    else:
        filled_map.show(st, d["lat"], d["lon"], d["total"], f"Precipitation, {label}",
                        f"Total in inches · {len(d):,} stations, at most {max_missing} missing days{rank_bit}",
                        kind="inches", phone=phone, key="ps_png",
                        file_name=f"precip_in_{start:%Y%m%d}_{end:%Y%m%d}.png")
    with st.expander("Stations"):
        t = sel if len(sel) else d
        tab = t[["name", "total", "pct", "missing"]].sort_values("total", ascending=False).rename(
            columns={"name": "Station", "total": "Precip (in)", "pct": "% of normal", "missing": "Missing days"})
        table_image.show_table(st, tab.round({"Precip (in)": 2, "% of normal": 0}), use_container_width=True,
                               hide_index=True, title=f"Stations, {label}")

    # ---- ERA5 averages ---------------------------------------------------------------
    st.subheader("The period in ERA5")
    try:
        ser = _series()
    except Exception as exc:  # noqa: BLE001
        st.info(f"The ERA5 region averages are not in the bucket yet ({type(exc).__name__}). Build them with "
                "python build_records_era5.py --region-series and upload records_era5/region_series.npz to "
                "gs://cawn2/records/era5/.")
        ser = None
    if ser is not None:
        _era5_section(ser, selected_regions, start, end)
    _era5_maps(start, end, label, phone)


def _era5_section(ser, selected_regions, start, end):
    names = [str(x) for x in ser["regions"]]
    choices = [x for x in selected_regions if x in names] or ["California"]
    reg = st.selectbox("Region", choices + [n for n in names if n not in choices], key="ps_era5_region")
    first, last_t = pd.to_datetime(ser["hours"][[0, -1]].astype("int64"), unit="h")
    e_end = min(end, last_t.normalize())
    if e_end < start:
        st.info(f"The ERA5 region averages run to {last_t:%b %d, %Y}, before this period starts.")
        return
    st.dataframe(_era5_table(ser, names.index(reg), start, e_end), use_container_width=True, hide_index=True)
    st.caption(f"Averages of every 00 and 12 UTC value over the {int(ser['points'][names.index(reg)])} ERA5 grid points "
               f"(0.25°) in {reg}. Normal: the same calendar days in 1991-2020. Rank: this period against the same "
               f"dates in every year {first.year}-{last_t.year} (1 = highest)."
               + (f" ERA5 runs to {last_t:%b %d, %Y}, so every year is compared over {start:%b %d}-{e_end:%b %d}."
                  if e_end < end else ""))


def _era5_table(ser, ri, start, end):
    t = pd.to_datetime(ser["hours"].astype("int64"), unit="h")
    tn = t.values.astype("datetime64[h]").astype("int64")
    span_h = int((end + pd.Timedelta(days=1) - start) / pd.Timedelta(hours=1))
    rows = []
    for v in R.VARS:
        if v not in ser:
            continue
        x = ser[v][:, ri].astype(float)
        means = {}
        for y in range(t[0].year, t[-1].year + 1):        # the same dates in every year
            try:
                s0 = start.replace(year=start.year + (y - end.year))
            except ValueError:                             # Feb 29
                s0 = (start + pd.Timedelta(days=1)).replace(year=start.year + (y - end.year))
            h0 = s0.to_datetime64().astype("datetime64[h]").astype("int64")
            a, b = np.searchsorted(tn, h0), np.searchsorted(tn, h0 + span_h)
            if b - a >= 0.8 * (span_h / 12) and b <= len(tn):
                means[y] = float(np.nanmean(x[a:b]))
        this = means.get(end.year)
        if this is None:
            h0 = start.to_datetime64().astype("datetime64[h]").astype("int64")
            a, b = np.searchsorted(tn, h0), np.searchsorted(tn, h0 + span_h)
            this = float(np.nanmean(x[a:b])) if b > a else np.nan
        base = [m for y, m in means.items() if 1991 <= y <= 2020]
        normal = float(np.mean(base)) if base else np.nan
        conv, unit = records_mode.DISPLAY[v][1], records_mode.DISPLAY[v][0]
        diff = conv(this) - conv(normal)                  # every conversion is linear
        nd = int(records_mode.FMT[v][1])
        diff = round(diff, nd) + 0.0 if np.isfinite(diff) else diff          # no "-0"
        vals = sorted(means.values(), reverse=True)
        rank = (1 + sum(1 for m in vals if m > this + 1e-9)) if np.isfinite(this) and vals else None
        f = records_mode.FMT[v]
        rows.append({"Variable": R.VARS[v]["name"], "This period": f"{conv(this):{f}} {unit}" if np.isfinite(this) else "-",
                     "Normal": f"{conv(normal):{f}} {unit}" if np.isfinite(normal) else "-",
                     "Difference": f"{diff:+{f}} {unit}" if np.isfinite(diff) else "-",
                     "Rank": f"{rank} of {len(vals)}" if rank else "-"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# ERA5 anomaly maps
# ---------------------------------------------------------------------------

# display units come from records_mode.DISPLAY; contour lines of the period mean in those units
MAP_STYLE = {
    "z500": dict(lines=None, fmt="%d", cmap="RdBu_r"),
    "msl": dict(lines=np.arange(960, 1061, 4), fmt="%d", cmap="RdBu_r"),
    "t850": dict(lines=np.arange(-40, 41, 4), fmt="%d", cmap="RdBu_r"),
    "t2m": dict(lines=np.arange(-20, 121, 10), fmt="%d", cmap="RdBu_r"),
    "ws250": dict(lines=np.arange(40, 201, 20), fmt="%d", cmap="PuOr_r"),
    "ws10": dict(lines=np.arange(0, 41, 5), fmt="%d", cmap="PuOr_r"),
    "pwat": dict(lines=np.arange(0.25, 2.51, 0.25), fmt="%.2f", cmap="BrBG"),
    "ivt": dict(lines=np.arange(50, 1001, 50), fmt="%d", cmap="BrBG"),
}
STEPS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 4, 5, 10, 20]


def _levels(anom):
    """Symmetric shading edges sized to the field: about 10-14 steps out to its 98th percentile."""
    lim = float(np.nanpercentile(np.abs(anom), 98)) or 1.0
    step = min(STEPS, key=lambda st_: abs(lim / st_ - 6))
    k = max(4, int(np.ceil(lim / step)))
    k += k % 2                                         # even, so the labelled ticks land on round numbers
    return np.round(np.arange(-k * step, k * step + step / 2, step), 4)


@st.cache_data(ttl=24 * 3600, show_spinner="Loading the ERA5 monthly averages...", max_entries=8)
def _monthly_grid(var, grid):
    with np.load(io.BytesIO(records_mode._get(f"era5/{R.GRIDS[grid]['subdir']}monthly/{var}.npz"))) as z:
        return {k: z[k] for k in z.files}


@st.cache_resource(ttl=12 * 3600, show_spinner="Loading the 500 hPa archive...")
def _z500():
    import oscillation_mode
    return oscillation_mode._z500_prep()


BASE = (1991, 2020)
SHADING = ["Anomaly", "Normalized anomaly", "Percentile"]
PCT_LEVELS = np.array([0, 2, 5, 10, 20, 30, 40, 60, 70, 80, 90, 95, 98, 100], dtype=float)
SIGMA_LEVELS = np.arange(-3, 3.01, 0.5)


def _shift(t, k):
    return t - pd.DateOffset(years=k)


@st.cache_data(ttl=24 * 3600, show_spinner="Averaging the same days in every year (500 mb)...", max_entries=12)
def _z500_years(start, end):
    """The period's 500 hPa anomaly in every year from the archive (same calendar days), plain (vs the
    1991-2020 normal) and detrended, plus the target period's mean height. The selected period is the row for its start year."""
    import analogs
    import scenarios
    prep = _z500()
    tgt = scenarios.archive_indices(prep, pd.date_range(start, end, freq="D"))
    if not len(tgt):
        return None
    first = int(pd.Timestamp(prep.dates[0]).year) + 1
    last = int(pd.Timestamp(prep.dates[-1]).year)
    years, plain, detr = [], [], []
    icpt, slope = prep.trend if prep.trend is not None else (0.0, 0.0)
    for y in range(first, last + 1):
        k = start.year - y
        idx = tgt if k == 0 else scenarios.archive_indices(prep, pd.date_range(_shift(start, k), _shift(end, k), freq="D"))
        if len(idx) < 0.9 * len(tgt):
            continue
        a = np.nanmean(prep.anom[idx].astype(float), axis=0)
        tm = float(np.mean(analogs._year_frac(prep.dates[idx])))
        years.append(y)
        detr.append(a)
        plain.append(a + np.reshape(icpt + slope * tm, a.shape))
    _, z = scenarios.composite(prep, tgt)
    return (prep.lat, prep.lon, np.array(years), np.array(plain), np.array(detr), z, len(tgt))


@st.cache_data(ttl=24 * 3600, show_spinner="Averaging the same months in every year...", max_entries=12)
def _grid_years(var, grid, start, end):
    """The period's mean in every year from the monthly grids: each month weighted by its days in the
    period (a partial month counts with its whole-month average). Uses the months the target period
    has data for, and only years with all of them. The selected period is the row for its start year."""
    g = _monthly_grid(var, grid)
    months = g["months"].astype(int)
    have = {m: i for i, m in enumerate(months)}
    days = pd.date_range(start, end, freq="D")
    key = pd.Series(1, index=days.year * 12 + days.month - 1).groupby(level=0).sum()
    key = key[[m in have for m in key.index]]
    if key.empty:
        return None
    w = key.to_numpy(float) / key.sum()
    first, last = int(months.min() // 12), int(months.max() // 12)
    years, rows = [], []
    for y in range(first, last + 1):
        ks = key.index.to_numpy() - 12 * (start.year - y)
        if all(m in have for m in ks):
            years.append(y)
            rows.append([have[m] for m in ks])
    rows = np.array(rows)
    data = g["data"]
    V = np.zeros((len(years),) + data.shape[1:], dtype=float)
    for j in range(rows.shape[1]):                     # month by month, to keep memory small
        V += w[j] * R.unpack(data[rows[:, j]], var)
    return g["lat"].astype(float), g["lon"].astype(float), np.array(years), V, int(key.sum())


def _detrend(years, V):
    """Residuals from a straight-line fit over the years at every point."""
    t = years.astype(float) - years.mean()
    b = np.tensordot(t, V - V.mean(axis=0), axes=1) / (t @ t)
    return V - V.mean(axis=0) - t[:, None, None] * b


def _shade(mode, years, X, from_normal, ti):
    """Row ti's (the selected period's) value of X in the chosen shading, against every year.
    from_normal: X is a raw value (anomaly = minus the 1991-2020 mean) rather than already an anomaly."""
    base = (years >= BASE[0]) & (years <= BASE[1])
    if base.sum() < 20:
        base = np.ones(len(years), bool)
    x = X[ti]
    if mode == "Percentile":
        others = np.delete(X, ti, axis=0)
        below = (others < x).sum(axis=0)
        eq = (others == x).sum(axis=0)
        n = len(X)
        p = 100 * (below + 0.5 * eq + 0.5) / n
        p = np.where(below == n - 1, 101.0, p)        # above every other year: record high
        return np.where(below + eq == 0, -1.0, p)     # below every other year: record low
    a = x - X[base].mean(axis=0) if from_normal else x
    if mode == "Normalized anomaly":
        sd = X[base].std(axis=0, ddof=1)
        return a / np.where(sd > 0, sd, np.nan)
    return a


def _era5_maps(start, end, label, phone):
    st.markdown("**ERA5 anomaly maps**")
    m1, m2 = st.columns([1, 1.4]) if not phone else (st.container(), st.container())
    with m1:
        var = st.selectbox("Show", list(R.VARS), format_func=lambda v: R.VARS[v]["name"], key="ps_map_var")
    s1, s2 = st.columns([1.6, 1]) if not phone else (st.container(), st.container())
    with s1:
        mode = st.radio("Shading", SHADING, horizontal=True, key="ps_shade",
                        help="Anomaly: difference from the 1991-2020 average. Normalized: that difference in "
                             "standard deviations of the same period across 1991-2020, so places with very "
                             "different variability compare fairly. Percentile: where the period ranks among the "
                             "same days in every year since 1940 (darkest ends: a record).")
    with s2:
        detrend = st.checkbox("Remove trend", key="ps_detrend",
                              help="Measure against each point's long-term straight-line trend instead of the "
                                   "1991-2020 average, so warming does not push recent years to the top.")
    unit, conv = records_mode.DISPLAY[var]
    style = MAP_STYLE[var]
    if var == "z500":
        with m2:
            st.caption("500 mb maps use the app's ERA5 archive (2.5°, 12 UTC daily, 1940 on) over the North "
                       "Pacific, like the other modes.")
        got = _z500_years(start, end)
        if got is None:
            st.info("The 500 hPa archive has no days in this period.")
            return
        lat, lon, years, plain, detr, z, n = got
        X, from_normal = (detr, False) if detrend else (plain, True)
        ti = int(np.nonzero(years == start.year)[0][0])
        mean = conv(z)
        src, note = f"ERA5 12 UTC, {n} days", ""
    else:
        views = [v for v in R.VIEWS if var in R.GRIDS[R.VIEWS[v][4]]["vars"]]
        with m2:
            default = next((i for i, v in enumerate(views) if v.startswith("Northeast")), 0)
            view = st.selectbox("Map area", views, index=default if var not in ("t2m", "ws10", "ivt") else 1,
                                key=f"ps_map_view_{var}")
        la0, la1, lo0, lo1, grid = R.VIEWS[view]
        try:
            got = _grid_years(var, grid, start, end)
        except Exception as exc:  # noqa: BLE001
            sub = R.GRIDS[grid]["subdir"]
            st.info(f"The ERA5 monthly averages for this map are not in the bucket yet ({type(exc).__name__}). "
                    f"Build them with python build_records_era5.py --monthly-grids"
                    f"{' --grid wide' if grid == 'wide' else ''} and upload records_era5/{sub}monthly/*.npz to "
                    f"gs://cawn2/records/era5/{sub}monthly/.")
            return
        if got is None:
            st.info("The ERA5 monthly averages have no months in this period.")
            return
        glat, glon, years, V, n = got
        iy = np.nonzero((glat >= la0 - 1e-6) & (glat <= la1 + 1e-6))[0]
        ix = np.nonzero((glon >= lo0 - 1e-6) & (glon <= lo1 + 1e-6))[0]
        lat, lon = glat[iy], glon[ix]
        V = V[:, iy][:, :, ix]
        ti = int(np.nonzero(years == start.year)[0][0])
        mean = conv(V[ti])
        X, from_normal = (_detrend(years, V), False) if detrend else (V, True)
        whole = start.day == 1 and end == end + pd.offsets.MonthEnd(0)
        src = "ERA5 monthly averages"
        note = "" if whole else " Partial months use their whole-month average."
    if len(years) < 30:
        st.info("Too few years with this period in the data to compare against.")
        return
    field = _shade(mode, years, X, from_normal, ti)
    vname = R.VARS[var]["name"] if var != "z500" else "500 mb height"
    vs = "the trend" if detrend else "1991-2020"
    if mode == "Anomaly":
        field = conv(field) - conv(np.zeros_like(field))  # unit change without any offset
        lv, ts = _levels(field), 2
        a_lab = f"{vname} anomaly vs {vs} ({unit})"
        what = "anomaly"
    elif mode == "Normalized anomaly":
        lv, ts = SIGMA_LEVELS, 2
        a_lab = f"{vname} anomaly vs {vs} (standard deviations)"
        what = "normalized anomaly"
    else:
        lv, ts = PCT_LEVELS, 1
        a_lab = f"{vname} percentile, {int(years[0])}-{int(years[-1])}{' (detrended)' if detrend else ''}"
        what = f"percentile among {len(years)} years; end triangles: record low / record high"
    footer = f"Shading: {what}. Lines: period average ({unit}).{note}"

    @st.cache_data(show_spinner="Drawing the map...", max_entries=16)
    def _png(var, lat, lon, field, mean, title, right, a_lab, lv, ts, footer):
        import scenario_map
        return scenario_map.panels_png([dict(title=title, right=right, anom=field, z=mean)], lat, lon, ncols=1,
                                       colorbar_label=a_lab, footer=footer, levels=lv, scale=1.0,
                                       line_levels=style["lines"], line_fmt=style["fmt"],
                                       cmap_name=style["cmap"], tick_step=ts)

    png = _png(var, lat, lon, field, mean, f"{vname}, {label}", src, a_lab, lv, ts, footer)
    if phone:
        st.image(png, use_container_width=True)
    else:
        st.image(png, width=filled_map.DESKTOP_WIDTH + 120)
    table_image.download_button(st, "Save map (PNG)", data=png,
                                file_name=f"era5_{var}_{mode.split()[0].lower()}_{start:%Y%m%d}_{end:%Y%m%d}.png",
                                mime="image/png", key="ps_era5_png")
