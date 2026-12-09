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
for _mod, _names in ((station_map, ("station_period", "station_monthly", "latest_reported_day", "with_locations")),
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
            ranks = station_map.rank_years(_by_year(start, end, str(data_dir)), ids, ndays, max_missing)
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
                  help="Among the same calendar days in every year with enough stations. Each year's value is "
                       "its stations' total over their own long-term averages, so a changing network does not tilt it.")
        r2.metric("Years ranked", f"{n_y}", help=f"{int(ranks['year'].min())} on" + (" (same days each year)" if partial else ""))
        r3.metric("Wettest year", _year_label(start, end, wy=label.startswith('Water year'), year=int(ranks.loc[ranks['pct'].idxmax(), 'year'])),
                  f"{ranks['pct'].max():.0f}% of average", delta_color="off")
        with st.expander(f"Every year, {label.split(' (')[0]}{' (same days)' if partial else ''}"):
            import plotly.graph_objects as go
            colors = ["#d97706" if y == start.year else "#3b82f6" for y in ranks["year"]]
            fig = go.Figure(go.Bar(x=ranks["year"], y=ranks["pct"], marker_color=colors,
                                   customdata=np.c_[ranks["wet_rank"], ranks["stations"]],
                                   hovertemplate="%{x}: %{y:.0f}% of average<br>#%{customdata[0]} wettest, "
                                                 "%{customdata[1]} stations<extra></extra>"))
            fig.add_hline(y=100, line_color="#888", line_width=1)
            fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="% of average",
                              showlegend=False)
            st.plotly_chart(fig, use_container_width=True, key="ps_rank_chart")
            tab = ranks.sort_values("wet_rank").assign(
                Period=lambda t: [_year_label(start, end, int(y), label.startswith('Water year')) for y in t["year"]])
            tab = tab.rename(columns={"wet_rank": "Wettest rank", "pct": "% of average", "stations": "Stations"})
            table_image.show_table(st, tab[["Wettest rank", "Period", "% of average", "Stations"]].round({"% of average": 0}),
                                   use_container_width=True, hide_index=True, title=f"{scope}: {label}, every year")
    elif ndays > 366:
        st.caption("Rankings are for periods of a year or less.")

    # ---- map ---------------------------------------------------------------------
    rank_bit = f"\n{scope}: {rank_txt}" if rank_txt else ""
    if shows == "% of normal":
        dm = d.dropna(subset=["pct"])
        filled_map.show(st, dm["lat"], dm["lon"], dm["pct"], f"Precipitation vs normal, {label}",
                        f"% of the 1991-2020 average over the days each station reported · {len(dm):,} stations, "
                        f"at most {max_missing} missing days{rank_bit}", kind="pct", phone=phone, key="ps_png",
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


@st.cache_resource(show_spinner="Loading the 500 hPa archive...")
def _z500():
    import oscillation_mode
    return oscillation_mode._z500_prep()


def _z500_period(start, end):
    """Plain (not detrended) 500 hPa anomaly vs 1991-2020 and mean height over the days, from the archive."""
    import analogs
    import scenarios
    prep = _z500()
    days = pd.date_range(start, end, freq="D")
    idx = scenarios.archive_indices(prep, days)
    if not len(idx):
        return None
    a, z = scenarios.composite(prep, idx)
    if prep.trend is not None:                         # put the trend back: anomaly against the normal
        icpt, slope = prep.trend
        tm = float(np.mean(analogs._year_frac(prep.dates[idx])))
        a = a + (icpt + slope * tm).reshape(a.shape)
    return prep.lat, prep.lon, a, z, len(idx), pd.Timestamp(prep.dates[idx[-1]])


def _grid_period(var, grid, start, end):
    """Period mean and anomaly vs 1991-2020 from the monthly grids, weighting each month by its days in
    the period (exact for whole months; a partial month counts with its whole-month average)."""
    g = _monthly_grid(var, grid)
    months = g["months"].astype(int)
    data = R.unpack(g["data"], var)
    days = pd.date_range(start, end, freq="D")
    key = pd.Series(1, index=days.year * 12 + days.month - 1).groupby(level=0).sum()
    have = {m: i for i, m in enumerate(months)}
    use = [(have[m], w) for m, w in key.items() if m in have]
    if not use:
        return None
    w = np.array([u[1] for u in use], dtype=float)
    mean = np.tensordot(w / w.sum(), data[[u[0] for u in use]], axes=1)
    cal = months % 12
    yrs = months // 12
    base = (yrs >= 1991) & (yrs <= 2020)
    norm_m = {c: np.nanmean(data[base & (cal == c)], axis=0) for c in set(cal[[u[0] for u in use]])}
    normal = sum(wi * norm_m[cal[u[0]]] for wi, u in zip(w / w.sum(), use))
    last = pd.Timestamp(year=int(months.max() // 12), month=int(months.max() % 12) + 1, day=1) + pd.offsets.MonthEnd(0)
    return g["lat"].astype(float), g["lon"].astype(float), mean, normal, int(w.sum()), last


def _era5_maps(start, end, label, phone):
    st.markdown("**ERA5 anomaly maps**")
    m1, m2 = st.columns([1, 1.4]) if not phone else (st.container(), st.container())
    with m1:
        var = st.selectbox("Show", list(R.VARS), format_func=lambda v: R.VARS[v]["name"], key="ps_map_var")
    unit, conv = records_mode.DISPLAY[var]
    style = MAP_STYLE[var]
    if var == "z500":
        with m2:
            st.caption("500 mb maps use the app's ERA5 archive (2.5°, 12 UTC daily, 1940 on) over the North "
                       "Pacific, like the other modes.")
        got = _z500_period(start, end)
        if got is None:
            st.info("The 500 hPa archive has no days in this period.")
            return
        lat, lon, a, z, n, last = got
        anom, mean, src = conv(a), conv(z), f"ERA5 12 UTC, {n} days"
        note = ""
        a_lab = f"500 mb height anomaly vs 1991-2020 ({unit})"
    else:
        views = [v for v in R.VIEWS if var in R.GRIDS[R.VIEWS[v][4]]["vars"]]
        with m2:
            default = next((i for i, v in enumerate(views) if v.startswith("Northeast")), 0)
            view = st.selectbox("Map area", views, index=default if var not in ("t2m", "ws10") else 1,
                                key=f"ps_map_view_{var}")
        la0, la1, lo0, lo1, grid = R.VIEWS[view]
        try:
            got = _grid_period(var, grid, start, end)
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
        glat, glon, mean_r, normal_r, n, last = got
        iy = np.nonzero((glat >= la0 - 1e-6) & (glat <= la1 + 1e-6))[0]
        ix = np.nonzero((glon >= lo0 - 1e-6) & (glon <= lo1 + 1e-6))[0]
        lat, lon = glat[iy], glon[ix]
        mean = conv(mean_r[np.ix_(iy, ix)])
        anom = mean - conv(normal_r[np.ix_(iy, ix)])
        whole = start.day == 1 and end == end + pd.offsets.MonthEnd(0)
        src = "ERA5 monthly averages"
        note = "" if whole else " Partial months use their whole-month average."
        a_lab = f"{R.VARS[var]['name']} anomaly vs 1991-2020 ({unit})"
    lv = _levels(anom)

    @st.cache_data(show_spinner="Drawing the map...", max_entries=16)
    def _png(var, lat, lon, anom, mean, title, right, a_lab, lv, note):
        import scenario_map
        return scenario_map.panels_png([dict(title=title, right=right, anom=anom, z=mean)], lat, lon, ncols=1,
                                       colorbar_label=a_lab, footer=f"Shading: anomaly. Lines: period average ({unit}).{note}",
                                       levels=lv, scale=1.0, line_levels=style["lines"], line_fmt=style["fmt"],
                                       cmap_name=style["cmap"], tick_step=2)

    png = _png(var, lat, lon, anom, mean, f"{R.VARS[var]['name']}, {label}", src, a_lab, lv, note)
    if phone:
        st.image(png, use_container_width=True)
    else:
        st.image(png, width=filled_map.DESKTOP_WIDTH + 120)
    table_image.download_button(st, "Save map (PNG)", data=png, file_name=f"era5_{var}_{start:%Y%m%d}_{end:%Y%m%d}.png",
                                mime="image/png", key="ps_era5_png")
