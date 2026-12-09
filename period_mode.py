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

    # ---- map ---------------------------------------------------------------------
    if shows == "% of normal":
        dm = d.dropna(subset=["pct"])
        filled_map.show(st, dm["lat"], dm["lon"], dm["pct"], f"Precipitation vs normal, {label}",
                        f"% of the 1991-2020 average over the days each station reported · {len(dm):,} stations, "
                        f"at most {max_missing} missing days", kind="pct", phone=phone, key="ps_png",
                        file_name=f"precip_pct_{start:%Y%m%d}_{end:%Y%m%d}.png")
    else:
        filled_map.show(st, d["lat"], d["lon"], d["total"], f"Precipitation, {label}",
                        f"Total in inches · {len(d):,} stations, at most {max_missing} missing days",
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
        return
    names = [str(x) for x in ser["regions"]]
    choices = [x for x in selected_regions if x in names] or ["California"]
    reg = st.selectbox("Region", choices + [n for n in names if n not in choices], key="ps_era5_region")
    first, last_t = pd.to_datetime(ser["hours"][[0, -1]].astype("int64"), unit="h")
    e_end = min(end, last_t.normalize())
    if e_end < start:
        st.info(f"ERA5 runs to {last_t:%b %d, %Y}, before this period starts.")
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
