"""
day_explorer.py - the "Past day explorer" mode.

Pick any day (step by a day or a month) and see where every climate index stood, the ERA5 500 hPa
pattern, and how much precipitation California's stations measured. render() is called from app.py.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import oscillation_mode
import oscillations as osc
import scenario_mode
import scenarios
import filled_map
import station_map
import table_image

KEY = "dx_date"
WINDOWS = {"1 day": 1, "3 days": 3, "7 days": 7}


def _shift(days):
    st.session_state[KEY] = (pd.Timestamp(st.session_state[KEY]) + pd.Timedelta(days=days)).date()


@st.cache_data(ttl=6 * 3600, show_spinner="Reading station precipitation...", max_entries=64)
def _totals(start, end, data_dir):
    return station_map.station_totals(start, end, data_dir)


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def _latest_day(data_dir):
    return station_map.latest_reported_day(data_dir)


def _index_rows(ix, keys, day):
    """Value, phase and the change over the previous 7 days for each index on `day`."""
    rows = []
    week = day - pd.Timedelta(days=7)
    for k in keys:
        info = osc.REGISTRY[k]
        if k == "mjo":
            if ix.mjo is None or day not in ix.mjo.index:
                continue
            r = ix.mjo.loc[day]
            ph = int(r["phase"])
            amp = float(r["amp"])
            before = ix.mjo.loc[week] if week in ix.mjo.index else None
            rows.append({"Index": info.name, "Group": info.group, "Value": f"P{ph}, amp {amp:.2f}",
                         "Phase": f"Phase {ph}" if amp >= 1 else "Weak (amp < 1)",
                         "7 days earlier": "" if before is None else f"P{int(before['phase'])}, amp {before['amp']:.2f}"})
            continue
        s = ix.values.get(k)
        if s is None or day not in s.index or not np.isfinite(s.loc[day]):
            continue
        v = float(s.loc[day])
        b = s.loc[week] if week in s.index else np.nan
        cat = osc.categorize(k, [v])[0]
        rows.append({"Index": info.name + (" (monthly)" if info.freq == "monthly" else ""),
                     "Group": info.group, "Value": oscillation_mode._fmt_value(k, v), "Phase": cat,
                     "7 days earlier": "" if not np.isfinite(b) else oscillation_mode._fmt_value(k, float(b))})
    return pd.DataFrame(rows)


def _mjo_path_fig(ix, day, height):
    o = ix.mjo[(ix.mjo.index > day - pd.Timedelta(days=40)) & (ix.mjo.index <= day)]
    fig = go.Figure()
    th = np.linspace(0, 2 * np.pi, 100)
    fig.add_trace(go.Scatter(x=np.cos(th), y=np.sin(th), mode="lines", hoverinfo="skip",
                             line=dict(color="#718096", width=1), showlegend=False))
    for xs, ys in (([-4, 4], [-4, 4]), ([-4, 4], [4, -4]), ([-4, 4], [0, 0]), ([0, 0], [-4, 4])):
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color="#cbd2d9", width=1, dash="dot")))
    for n, (x, y) in {1: (-3.4, -1.6), 2: (-1.6, -3.4), 3: (1.6, -3.4), 4: (3.4, -1.6),
                      5: (3.4, 1.6), 6: (1.6, 3.4), 7: (-1.6, 3.4), 8: (-3.4, 1.6)}.items():
        fig.add_annotation(x=x, y=y, text=str(n), showarrow=False, font=dict(size=13, color="#718096"))
    if len(o):
        fig.add_trace(go.Scatter(x=o["rmm1"], y=o["rmm2"], mode="lines+markers", showlegend=False,
                                 line=dict(color="#4fd1c5", width=2.5), marker=dict(size=4),
                                 text=[f"{d:%b %d, %Y}" for d in o.index],
                                 hovertemplate="%{text}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[o["rmm1"].iloc[-1]], y=[o["rmm2"].iloc[-1]], mode="markers",
                                 showlegend=False, marker=dict(size=12, color="#ed8936"),
                                 hovertemplate=f"{day:%b %d, %Y}<extra></extra>"))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10),
                      title=dict(text="MJO, last 40 days", x=0.02, y=0.98),
                      xaxis=dict(range=[-4, 4], title="RMM1", zeroline=False, constrain="domain"),
                      yaxis=dict(range=[-4, 4], title="RMM2", scaleanchor="x", zeroline=False,
                                 constrain="domain"))
    return fig


def render(station_scope, refresh_button, meta, data_dir, phone=False):
    """Default day: the latest one with station reports (the daily files lag a day or two)."""
    st.header("Past day explorer")
    st.caption("Pick any day to see where the climate indices stood, the 500 hPa pattern over the North "
               "Pacific, and the precipitation California's stations measured. Useful for revisiting a big "
               "storm or a long dry spell. For the reverse question, what a set of index phases tends to "
               "bring, use Oscillations or Seasonal analogs.")

    today = pd.Timestamp.now(tz="America/Los_Angeles").tz_localize(None).normalize()
    if KEY not in st.session_state:
        try:
            start = _latest_day(str(data_dir))
        except Exception:  # noqa: BLE001
            start = None
        st.session_state[KEY] = (start if start is not None else today - pd.Timedelta(days=1)).date()
    first, last = pd.Timestamp("1940-01-01"), today
    st.session_state[KEY] = min(max(pd.Timestamp(st.session_state[KEY]), first), last).date()
    cur = pd.Timestamp(st.session_state[KEY])

    if phone:
        st.date_input("Day", key=KEY, min_value=first.date(), max_value=last.date(), format="YYYY-MM-DD")
        b = st.columns(4)
    else:
        c = st.columns([1.3, 0.8, 0.8, 0.8, 0.8, 2.2])
        with c[0]:
            st.date_input("Day", key=KEY, min_value=first.date(), max_value=last.date(), format="YYYY-MM-DD")
        b = c[1:5]
    for col, (label, d) in zip(b, (("◀ 30 days", -30), ("◀ Day", -1), ("Day ▶", 1), ("30 days ▶", 30))):
        with col:
            if not phone:
                st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
            st.button(label, key=f"dx_step_{d}", on_click=_shift, args=(d,),
                      disabled=not (first <= cur + pd.Timedelta(days=d) <= last))
    day = pd.Timestamp(st.session_state[KEY]).normalize()

    # ---- indices ---------------------------------------------------------------
    st.subheader(f"Climate indices on {day:%A, %B %d, %Y}")
    _, r = st.columns([4, 1])
    with r:
        refresh = refresh_button("dx_update_btn")
    ix = oscillation_mode._load_indices(refresh)
    keys = oscillation_mode._available(ix)
    tab = _index_rows(ix, keys, day)
    left, right = st.columns([3, 2]) if not phone else (st.container(), st.container())
    with left:
        if tab.empty:
            st.info("None of the indices has a value for this day.")
        else:
            table_image.show_table(st, tab, use_container_width=True, hide_index=True,
                                   title=f"Climate indices on {day:%b %d, %Y}")
        missing = [osc.REGISTRY[k].name for k in keys
                   if k not in ("mjo",) and k in ix.values and day not in ix.values[k].index]
        notes = []
        if ix.mjo is not None and day < ix.mjo.index[0]:
            notes.append("the MJO record starts in 1974")
        if missing:
            notes.append("no value on this day for " + ", ".join(missing))
        st.caption("Standardized indices are in standard deviations from the 1991-2020 normal; positive/"
                   "negative means beyond ±0.5. Monthly indices hold one value for the whole month."
                   + (" Note: " + "; ".join(notes) + "." if notes else ""))
    with right:
        if ix.mjo is not None and day >= ix.mjo.index[0]:
            st.plotly_chart(_mjo_path_fig(ix, day, 360 if phone else 400), use_container_width=True,
                            config=oscillation_mode._PLOT_CONFIG)

    # ---- precipitation window --------------------------------------------------
    wlabel = st.radio("Precipitation and map period", list(WINDOWS), horizontal=True, key="dx_window",
                      help="Starting on the chosen day. Most stations report the 24 hours ending on the "
                           "morning of the date, so a storm on the evening of the 5th shows up on the 6th.")
    nwin = WINDOWS[wlabel]
    end = day + pd.Timedelta(days=nwin - 1)

    # ---- 500 hPa --------------------------------------------------------------
    st.subheader("500 hPa pattern")
    try:
        prep = oscillation_mode._z500_prep()
    except Exception as exc:  # noqa: BLE001
        prep = None
        st.caption(f"The ERA5 500 hPa archive is not available here ({exc}).")
    if prep is not None:
        i0 = scenarios.archive_indices(prep, [day])
        if not len(i0):
            last_arch = pd.Timestamp(prep.dates[-1])
            st.info(f"The 500 hPa archive runs from 1940 to {last_arch:%b %d, %Y}, so it has no map for this day.")
        else:
            a0 = prep.anom[i0[0]].astype(float)
            z0 = scenarios.analog_height(prep, i0[0])
            panels = [(f"{day:%b %d, %Y} · 12 UTC", "ERA5", a0, z0)]
            if nwin > 1:
                iw = scenarios.archive_indices(prep, pd.date_range(day, end))
                if len(iw):
                    aw, zw = scenarios.composite(prep, iw)
                    panels.append((f"Average, {day:%b %d}-{end:%b %d}", f"{len(iw)} days", aw, zw))
            scenario_mode.show_pattern_maps(
                prep, panels, None, phone, True,
                f"ERA5 12 UTC 500 hPa height (lines) and anomaly (shading) for {day:%b %d, %Y}",
                "dx_png_maps", f"500hpa_{day:%Y%m%d}.png")

    # ---- station precipitation -------------------------------------------------
    st.subheader("Station precipitation" + (f", {day:%b %d}" if nwin == 1 else f", {day:%b %d}-{end:%b %d}"))
    if day > today - pd.Timedelta(days=1):
        st.caption("Today's reports are not in yet.")
    try:
        tot = _totals(day, end, str(data_dir))
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read station data: {exc}")
        return
    max_missing = 0
    if nwin > 1:
        max_missing = st.slider("Most missing days a station may have", 0, nwin - 1, 0, key=f"dx_missing_{nwin}",
                                help="Stations missing more days than this are left out. A station with gaps adds "
                                     "up only the days it reported, so its total comes out low.")
    tot = tot[tot["n"] >= nwin - max_missing]
    if tot.empty:
        st.info("No station has few enough missing days in this period.")
        return
    m = pd.DataFrame.from_dict(meta, orient="index")[["lat", "lon", "name"]]
    df = tot.join(m, on="station_id", how="inner").rename(columns={"total": "value"})
    ids, scope = station_scope()
    sel = df[df["station_id"].isin(set(ids))]
    k1, k2, k3 = st.columns(3)
    k1.metric("Stations reporting", f"{len(df):,}")
    k2.metric(f"{scope} mean", f"{sel['value'].mean():.2f} in" if len(sel) else "-",
              help="Average of the stations in the sidebar region(s) that reported every day.")
    k3.metric("Wettest station", f"{df['value'].max():.2f} in", df.loc[df['value'].idxmax(), "name"],
              delta_color="off")
    style = st.radio("Map style", ["Filled", "Station dots"], horizontal=True, key="dx_map_style")
    span = f"{day:%b %d, %Y}" if nwin == 1 else f"{day:%b %d}-{end:%b %d, %Y}"
    if style == "Filled":
        filled_map.show(st, df["lat"], df["lon"], df["value"], f"Precipitation, {span}",
                        f"{nwin}-day total from {len(df):,} stations"
                        f"{' reporting every day' if max_missing == 0 else f', at most {max_missing} missing days'} · inches",
                        kind="inches", phone=phone, key="dx_filled_png", file_name=f"precip_{day:%Y%m%d}_{nwin}d.png")
    else:
        st.plotly_chart(station_map.fig_station_map(df, f"Precipitation, {span} (in)", phone=phone),
                        use_container_width=True, config=oscillation_mode._PLOT_CONFIG)
    with st.expander("Wettest stations"):
        top = df.sort_values("value", ascending=False).head(25)[["name", "value", "lat", "lon"]]
        table_image.show_table(st, top.round({"value": 2, "lat": 3, "lon": 3}).rename(
            columns={"name": "Station", "value": "Precip (in)", "lat": "Lat", "lon": "Lon"}),
            use_container_width=True, hide_index=True, title=f"Wettest stations from {day:%b %d, %Y}")
