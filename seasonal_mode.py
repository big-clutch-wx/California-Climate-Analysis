"""
seasonal_mode.py - the "Seasonal analogs" mode: pick a climate-driver state and a season, find the
past seasons that match it best, and see California precipitation in them.

The numbers are in seasonal_analogs.py. render() is called from app.py.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import oscillation_mode
import oscillations as osc
import seasonal_analogs as sa
import filled_map
import station_map
import table_image


@st.cache_data(ttl=24 * 3600, show_spinner="Totalling every station's monthly precipitation (once a day)...")
def _monthly(data_dir):
    return station_map.station_monthly(data_dir)


def _unit(k):
    info = osc.REGISTRY[k]
    if info.kind in ("enso", "enso3"):
        return "°C"
    if info.kind in ("qbo", "raw"):
        return info.units
    return "sd"


def _fill(values):
    for k, v in values.items():
        if np.isfinite(v):
            st.session_state[f"sa_t_{k}"] = round(float(v), 2)


def render(station_scope, refresh_button, meta, data_dir, phone=False):
    st.header("Seasonal analogs")
    st.caption(
        "Finds the past seasons whose climate drivers (ENSO, PDO, QBO and others, as season averages) are "
        "closest to a state you set, and shows how much precipitation California got in those seasons. "
        "Each driver is scaled by its own spread first, so a large QBO swing and a modest ENSO swing count "
        "about equally. This is a historical guide, not a forecast: the drivers explain only part of a "
        "season, and the check at the bottom says how well these drivers have worked in the past.")

    _, r = st.columns([4, 1])
    with r:
        refresh = refresh_button("sa_update_btn")
    ix = oscillation_mode._load_indices(refresh)
    avail = [k for k in sa.DRIVERS if k in ix.values and not ix.values[k].empty]
    if not avail:
        st.error("None of the climate indices could be loaded right now.")
        st.stop()

    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        choice = st.selectbox("Season", list(sa.WINDOWS) + [sa.CUSTOM], key="sa_window",
                              help="Water years are named by the year they end in (Jul 2024-Jun 2025 is "
                                   "2025). Custom picks any run of months; one that crosses the new year is "
                                   "named by the year it ends in.")
    with c2:
        k = st.slider("Number of analog seasons", 3, 15, 8, key="sa_k")
    with c3:
        y_now = pd.Timestamp.today().year
        years = st.slider("Seasons from", 1950, y_now + 1, (1950, y_now + 1), key="sa_years")
    if choice == sa.CUSTOM:
        mc1, mc2, _ = st.columns([1, 1, 2])
        with mc1:
            m0 = st.selectbox("From", range(1, 13), index=10, format_func=lambda m: sa.MONTH_NAMES[m - 1],
                              key="sa_m0")
        with mc2:
            m1 = st.selectbox("Through", range(1, 13), index=2, format_func=lambda m: sa.MONTH_NAMES[m - 1],
                              key="sa_m1")
        months = sa.month_span(m0, m1)
        wname = sa.span_name(months)
    else:
        months = sa.WINDOWS[choice]
        wname = choice
    keys = st.multiselect("Drivers to match", avail, default=[k_ for k_ in sa.DEFAULT_DRIVERS if k_ in avail],
                          format_func=lambda k_: osc.REGISTRY[k_].name, key="sa_keys",
                          help="ENSO is the driver with the most useful link to California's winter "
                               "precipitation. Daily indices (PNA, AO, EPO...) are averaged over the "
                               "season, but they cannot be forecast that far ahead.")
    detrend = st.checkbox("Remove the long-term trend in precipitation", value=False, key="sa_detrend",
                          help="Adjusts each season's regional total for the linear trend over the "
                               "record, so a set of early or late seasons does not look wetter or drier "
                               "for that reason alone. Not applied to the station map.")
    if not keys:
        st.info("Pick at least one driver.")
        return

    drv = sa.driver_seasons(ix, keys, months)
    drv = drv[(drv.index >= years[0]) & (drv.index <= years[1])]

    # ---- target -------------------------------------------------------------
    st.subheader("The state to match")
    latest = sa.latest_values(ix, keys)
    for k_ in keys:
        if f"sa_t_{k_}" not in st.session_state:
            st.session_state[f"sa_t_{k_}"] = round(latest.get(k_, 0.0), 2)
    f1, f2, f3 = st.columns([1, 1, 1.4])
    with f1:
        st.button("Use the latest values", key="sa_fill_latest", on_click=_fill, args=(latest,),
                  help="Monthly indices: the last month. Daily indices: the mean of the last 30 days.")
    past_years = [int(y) for y in drv.dropna().index[::-1]]
    with f2:
        pick = st.selectbox("Or a past season", [None] + past_years, key="sa_past",
                            format_func=lambda y: "Pick a season..." if y is None else sa.season_label(months, y))
    with f3:
        if pick is not None:
            st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
            st.button(f"Copy {sa.season_label(months, pick)}", key="sa_fill_past", on_click=_fill,
                      args=(drv.loc[pick].to_dict(),),
                      help="Fills its values and leaves that season out of the analogs, to see how "
                           "well the method would have done for it.")
    ncol = 2 if phone else min(4, len(keys))
    cols = st.columns(ncol)
    target = {}
    for i, k_ in enumerate(keys):
        with cols[i % ncol]:
            target[k_] = st.number_input(f"{osc.REGISTRY[k_].name} ({_unit(k_)})", step=0.1, format="%.2f",
                                         key=f"sa_t_{k_}")
    exclude = ()
    if pick is not None and all(abs(target[k_] - drv.loc[pick, k_]) < 0.006 for k_ in keys if k_ in drv.columns):
        exclude = (pick,)

    # ---- regional precipitation ---------------------------------------------------
    ids, scope = station_scope()
    if not ids:
        st.warning("No stations in the selected region(s).")
        st.stop()
    daily = oscillation_mode._regional_precip(tuple(ids))
    total, mon = sa.precip_seasons(daily, months)
    total = total[(total.index >= years[0]) & (total.index <= years[1])]
    total = sa.adjust_trend(total, detrend)
    drv_ok = drv.loc[[y for y in drv.index if y in total.index]]
    an = sa.find_analogs(drv_ok, target, k=k, exclude=exclude)
    if an.empty:
        st.info("No complete seasons to match with these drivers and years.")
        return
    comp = sa.composite(total, list(an.index))

    st.subheader(f"{scope}: {wname} precipitation in the analog seasons")
    m1, m2, m3 = st.columns(3)
    m1.metric("Analog average", f"{comp['pct']:.0f}% of normal",
              help=f"Mean of the {comp['n']} analog seasons divided by the 1991-2020 average "
                   f"({comp['normal']:.2f} in){', trend removed' if detrend else ''}.")
    m2.metric("Analogs above normal", f"{sum(v >= 100 for v in comp['per_year'].values())} of {comp['n']}")
    m3.metric("Random sets drier than this", f"{100 * comp['frac_drier']:.0f}%",
              help="Share of 5,000 random sets of the same number of seasons whose average is below "
                   "the analogs'. Near 50% means the analogs are no different from chance.")
    st.markdown(f"**Confidence:** {sa.confidence_label(comp['p'], comp['n'])}. Random sets of {comp['n']} "
                f"seasons fall between {comp['rand_lo']:.0f}% and {comp['rand_hi']:.0f}% of normal 90% of the time.")

    rows = []
    for y, row in an.iterrows():
        rec = {"Season": sa.season_label(months, int(y)), "Distance": row["distance"]}
        for k_ in keys:
            rec[osc.REGISTRY[k_].name] = row[k_]
        rec["Precip (in)"] = float(total.loc[y])
        rec["% of normal"] = comp["per_year"].get(y, np.nan)
        rows.append(rec)
    tab = pd.DataFrame(rows)
    st.plotly_chart(_years_fig(tab, comp, phone), use_container_width=True, config=oscillation_mode._PLOT_CONFIG)
    table_image.show_table(st, tab.round(2), use_container_width=True, hide_index=True,
                           title=f"Analog seasons for {wname}, {scope}",
                           column_config={"Distance": st.column_config.NumberColumn(
                               "Distance", format="%.2f",
                               help="Root-mean-square difference from the target in standard deviations "
                                    "of each driver; 0 is an exact match, 1 is far.")})
    if exclude:
        y = exclude[0]
        if y in total.index:
            st.caption(f"{sa.season_label(months, y)} itself was left out. It actually had "
                       f"{100 * total.loc[y] / comp['normal']:.0f}% of normal.")

    if len(months) > 1:
        mm = mon.loc[[y for y in an.index if y in mon.index]].mean()
        base = mon[(mon.index >= sa.NORMAL[0]) & (mon.index <= sa.NORMAL[1])].mean()
        pct = 100 * mm / base.replace(0, np.nan)
        fig = go.Figure(go.Bar(x=[sa.MONTH_NAMES[m - 1] for m in months], y=pct.to_numpy(),
                               marker_color=["#2b6cb0" if v >= 100 else "#c05621" for v in pct.fillna(100)],
                               text=[f"{v:.0f}%" for v in pct], textposition="outside"))
        fig.add_hline(y=100, line_dash="dot", line_color="#555")
        fig.update_layout(title="Month by month in the analog seasons (% of each month's normal)",
                          yaxis_title="% of normal", height=300, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True, config=oscillation_mode._PLOT_CONFIG)

    # ---- station map ------------------------------------------------------------
    st.subheader("Across California")
    if st.toggle("Show the station map", value=not phone, key="sa_map",
                 help="Needs every station's monthly totals, which take a few seconds to build the first "
                      "time each day."):
        max_missing = st.slider("Most missing days per month at a station", 0, 15, 3, key="sa_missing",
                                help="A season counts at a station only if every month in it has at most this "
                                     "many missing days. Larger values keep more stations but let incomplete "
                                     "months pull their totals down.")
        try:
            sm = sa.station_composite(_monthly(str(data_dir)), months, list(an.index), max_missing=max_missing)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not build the station map: {exc}")
            sm = pd.DataFrame()
        if not sm.empty:
            df = station_map.with_locations(sm, meta)
            style = st.radio("Map style", ["Filled", "Station dots"], horizontal=True, key="sa_map_style")
            yrs = ", ".join(str(int(y)) for y in sorted(an.index))
            if style == "Filled":
                filled_map.show(st, df["lat"], df["lon"], df["value"],
                                f"{wname} precipitation in the analog seasons vs normal",
                                f"Average of {len(an)} seasons ending {yrs} · % of the 1991-2020 average",
                                kind="pct", phone=phone, key="sa_filled_png", days=int(30.4 * len(months)),
                                file_name=f"seasonal_analogs_{wname.replace(' ', '_')}.png")
            else:
                st.plotly_chart(station_map.fig_station_map(
                    df, f"{wname} precipitation in the analog seasons, % of 1991-2020 normal", kind="pct", phone=phone),
                    use_container_width=True, config=oscillation_mode._PLOT_CONFIG)
            st.caption(f"{len(df):,} stations with a 1991-2020 normal from at least 15 complete seasons and at "
                       f"least half of the analog seasons on record, counting only months with at most {max_missing} missing days. The filled map spreads them over the state, so "
                       f"areas far from any station (parts of the deserts and the northeast) are rough estimates.")

    # ---- how well this has worked -------------------------------------------------
    r, hit, n = sa.hindcast(drv_ok, total, k)
    if np.isfinite(r):
        st.caption(
            f"**How well these drivers have worked here:** forecasting each of {n} past {wname} seasons from its "
            f"{k} closest other seasons, the forecast and the actual % of normal correlate at r = {r:.2f}, and the "
            f"forecast got the side of normal right {100 * hit:.0f}% of the time (half by chance). Under about "
            f"r = 0.2 the drivers say little about this region and season.")


def _years_fig(tab, comp, phone):
    vals = tab["% of normal"].to_numpy()
    fig = go.Figure(go.Bar(x=tab["Season"], y=vals,
                           marker_color=["#2b6cb0" if v >= 100 else "#c05621" for v in vals],
                           text=[f"{v:.0f}%" for v in vals], textposition="outside",
                           customdata=tab["Distance"],
                           hovertemplate="%{x}<br>%{y:.0f}% of normal<br>distance %{customdata:.2f}<extra></extra>"))
    fig.add_hline(y=100, line_dash="dot", line_color="#555")
    fig.add_hline(y=comp["pct"], line_color="#d97706", line_width=2,
                  annotation_text=f"analog average {comp['pct']:.0f}%", annotation_position="top left")
    fig.add_hrect(y0=comp["rand_lo"], y1=comp["rand_hi"], fillcolor="rgba(160,174,192,0.2)", line_width=0)
    fig.update_layout(title="Each analog season, closest first (grey band: 90% range of random sets)",
                      yaxis_title="% of normal", height=320 if phone else 360,
                      margin=dict(l=10, r=10, t=40, b=10), yaxis=dict(rangemode="tozero"))
    return fig
