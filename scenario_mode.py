"""
scenario_mode.py - Analog Search and Scenarios > "Blend scenarios", plus the shared map helper.

Groups every member of the chosen ensembles (EPS, AIFS-ENS, WN2; equal weight per ensemble) into a
few 500 hPa scenarios for one valid date, draws them as maps, and pairs each scenario with the
historical days that match it best and how much rain California got on those days.

render() is called from app.py inside the Analog Search and Scenarios mode. The numbers live in scenarios.py and
the drawing in scenario_map.py.
"""

import numpy as np
import pandas as pd
import streamlit as st

import analogs
import scenario_map
import scenarios
import table_image


def _image(png):
    try:
        st.image(png, width="stretch")
    except Exception:  # noqa: BLE001 - older Streamlit
        st.image(png, use_container_width=True)


def show_pattern_maps(prep, panels, domain, phone, detrend, footer, key, download_name):
    """Draw a set of 500 hPa maps in the scenario style and offer them as a PNG.

    panels: list of (title, right_text, anomaly_m, height_m) on the full archive grid of `prep`
    (a 2.5 degree Prepared). Used by every Analog Search source so the maps look the same.
    """
    cbar = "500 mb height anomaly vs ERA5 1991–2020 (dam)" + (", trend removed" if detrend else "")

    @st.cache_data(show_spinner="Drawing the maps...", max_entries=12)
    def _png(panels, domain, ncols, footer, cbar):
        return scenario_map.panels_png(
            [dict(title=t, right=r, anom=a, z=z) for t, r, a, z in panels], prep.lat, prep.lon,
            ncols=ncols, domain=domain, colorbar_label=cbar, footer=footer)

    png = _png(tuple((t, r, np.asarray(a), np.asarray(z)) for t, r, a, z in panels), tuple(domain),
               1 if phone else 2, footer, cbar)
    _image(png)
    table_image.download_button(st, "Save maps (PNG)", png, file_name=download_name,
                                mime="image/png", key=key)


def _counts_text(counts):
    return " · ".join(f"{m} {n}" for m, n in counts.items())


def render(*, prep_loader, detrend, domain, domain_name, window, sep, by, phone, today,
           load_run, refresh_button, mjo, outcomes, station_scope, show_precip, table, plot):
    """Draw the whole mode. The keyword arguments are the pieces of app.py it needs:

    prep_loader(stride, detrend) -> (Prepared, source), load_run(model, refresh) -> MemberZ500,
    refresh_button(key) -> refresh counter, outcomes(ids, date_keys, ndays) -> DataFrame with
    precip_in and stations, station_scope() -> (ids, label), table(df, ...) and plot(fig, ...)
    draw a table / Plotly chart.
    """
    import plotly.graph_objects as go

    st.subheader("Blend scenarios")
    st.caption(
        "Every member of the chosen ensembles is sorted into a few groups of similar 500 hPa "
        "patterns (the scenarios) for one valid date. Each ensemble counts equally, so the shares "
        "do not favour the model with more members. Each scenario is then searched against the ERA5 "
        "record, which gives the closest past setups and what California got on those days. "
        "Scenarios and matching both use the dashed domain and the 2.5 degree grid.")

    c1, c2 = st.columns([3, 1])
    with c2:
        refresh = refresh_button("sc_update_btn")
    with c1:
        models = st.multiselect("Ensembles", list(analogs.MEMBER_MODELS),
                                default=list(analogs.MEMBER_MODELS), key="sc_models")
    if not models:
        st.info("Pick at least one ensemble.")
        return

    runs, errs = {}, {}
    with st.spinner("Loading ensemble 500 hPa files..."):
        for m in models:
            try:
                runs[m] = load_run(m, refresh)
            except Exception as exc:  # noqa: BLE001
                errs[m] = str(exc)
    for m, e in errs.items():
        st.warning(f"{m}: {e}")
    if not runs:
        return

    lo = max(r.days[0] for r in runs.values())
    hi = min(r.days[-1] for r in runs.values())
    if lo > hi:
        st.error("The selected ensembles have no valid dates in common.")
        return

    d1, d2, d3 = st.columns([2, 1, 1])
    with d1:
        date = pd.Timestamp(st.date_input(
            "Forecast valid date (12 UTC)",
            value=min(max(today + pd.Timedelta(days=7), lo), hi).date(),
            min_value=lo.date(), max_value=hi.date(), key="sc_date"))
    with d2:
        k = st.slider("Scenarios", 2, 8, 5, key="sc_k",
                      help="How many groups to split the members into. More groups show finer "
                           "differences but each holds fewer members.")
    with d3:
        per = st.slider("Analogs per scenario", 1, 6, 3, key="sc_per")
    st.caption("  ".join(f"{m}: {r.n_members} members, {r.init:%b %d %H}Z run" for m, r in runs.items()))

    models_key = tuple((m, str(r.init)) for m, r in runs.items())
    date_key = date.strftime("%Y-%m-%d")
    by_key = by
    key = (models_key, date_key, tuple(domain), int(k), int(per), int(window), int(sep), by_key,
           bool(detrend))

    @st.cache_data(show_spinner="Grouping the members into scenarios and searching the record...",
                   max_entries=6)
    def _build(key):
        mk, dk, dom, kk, pp, win, sp, byk, det = key
        prep, _ = prep_loader(1, det)
        ss = scenarios.make_scenarios(prep, {m: runs[m] for m, _ in mk}, pd.Timestamp(dk), dom, kk)
        an = scenarios.scenario_analogs(prep, ss, pp, win, sp, byk)
        if len(an):
            an["date_key"] = an["date"].dt.strftime("%Y-%m-%d")
        return ss, an

    try:
        ss, an = _build(key)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not build the scenarios: {exc}")
        return
    prep, _ = prep_loader(1, detrend)

    # ---- the scenario maps ------------------------------------------------------------
    cbar = "500 mb height anomaly vs ERA5 1991–2020 (dam)" + (", trend removed" if ss.detrended else "")
    footer = (f"Valid {date:%a %b %d} 12 UTC · " + ", ".join(f"{m} {r.init:%b %d %HZ}" for m, r in runs.items())
              + " · equal weight per ensemble · scenarios found inside the dashed box")
    ncols = 1 if phone else 2

    @st.cache_data(show_spinner="Drawing the scenario maps...", max_entries=6)
    def _grid_png(key, ncols, _ss):
        panels = [dict(title=f"Blend mean · {_ss.n_total} members", right=" + ".join(_ss.models),
                       anom=_ss.mean_anom, z=_ss.mean_z)]
        for sc in _ss.scenarios:
            panels.append(dict(
                title=f"Scenario {sc.label} · {sc.share:.0%}", anom=sc.anom, z=sc.z,
                right=f"{sum(sc.counts.values())} of {_ss.n_total} members ({_counts_text(sc.counts)})"))
        return scenario_map.panels_png(panels, _ss.lat, _ss.lon, ncols=ncols, domain=_ss.domain,
                                       colorbar_label=cbar, footer=footer)

    png = _grid_png(key, ncols, ss)
    _image(png)
    table_image.download_button(st, "Save scenario maps (PNG)", png,
                                file_name=f"blend_scenarios_{date_key}.png", mime="image/png",
                                key="sc_png_grid")
    st.caption(
        "Shading is the height anomaly; the lines are the actual 500 mb height in decameters. "
        "Percentages are weighted so each ensemble counts equally, "
        "so they can differ a little from the raw member counts shown on each map. The maps are "
        "smoothed from the 2.5 degree grid.")

    # ---- California outcome for each scenario's analogs --------------------------------
    if not len(an):
        st.warning("No analogs were found. Widen the season window.")
        return
    an["MJO"] = [analogs.mjo_label(mjo, d) for d in an["date"]]
    ndays, thr, scope = 1, 0.25, ""
    have_precip = False
    if show_precip:
        ndays = st.radio("Precipitation window", [1, 3], horizontal=True, key="sc_ndays",
                         format_func=lambda v: "Analog day" if v == 1 else "Analog day + next 2 days")
        thr = st.number_input("Wet threshold (in)", 0.0, 10.0, 0.25 if ndays == 1 else 0.5, 0.05,
                              key="sc_thr")
        try:
            ids, label = station_scope()
            oc = outcomes(tuple(ids), tuple(sorted(an["date_key"].unique())), ndays)
            an["precip_in"] = an["date_key"].map(oc["precip_in"])
            an["stations"] = an["date_key"].map(oc["stations"]).fillna(0).astype(int)
            scope = f"{label} ({len(ids)} stations)"
            have_precip = True
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read station precipitation: {exc}")

    # ---- summary table ---------------------------------------------------------------
    st.subheader("Scenarios and their closest analogs" + (f": {scope}" if scope else ""))
    rows = []
    for sc in ss.scenarios:
        g = an[an["scenario"] == sc.label]
        row = {"Scenario": sc.label, "Share (%)": round(100 * sc.share, 1),
               "Members": f"{sum(sc.counts.values())} ({_counts_text(sc.counts)})"}
        if len(g):
            best = g.iloc[0]
            row["Closest analog"] = best["date_key"]
            row["Best corr"] = round(float(best["corr"]), 3)
            row["Mean corr"] = round(float(g["corr"].mean()), 3)
        if have_precip and len(g):
            p = g["precip_in"].dropna()
            row["Analog mean (in)"] = round(float(p.mean()), 2) if len(p) else np.nan
            row["Analog median (in)"] = round(float(p.median()), 2) if len(p) else np.nan
            row[f"% above {thr:g} in"] = round(100 * float((p > thr).mean()), 0) if len(p) else np.nan
        rows.append(row)
    summ = pd.DataFrame(rows)
    table(summ, use_container_width=True, hide_index=True, title="Blend scenarios and analogs")

    if have_precip:
        w = summ.set_index("Scenario")["Share (%)"] / 100.0
        m = summ.set_index("Scenario")["Analog mean (in)"]
        ok = m.notna()
        if ok.any():
            wm = float((w[ok] * m[ok]).sum() / w[ok].sum())
            pc = summ.set_index("Scenario")[f"% above {thr:g} in"]
            wp = float((w[ok] * pc[ok]).sum() / w[ok].sum())
            st.markdown(
                f"**Weighted by scenario share:** analog mean {wm:.2f} in, "
                f"{wp:.0f}% of analogs above {thr:g} in "
                f"({'analog day' if ndays == 1 else 'analog day + next 2 days'}).")
        fig = go.Figure()
        for sc in ss.scenarios:
            g = an[an["scenario"] == sc.label].dropna(subset=["precip_in"])
            fig.add_trace(go.Box(
                y=g["precip_in"], name=f"{sc.label} ({sc.share:.0%})", boxpoints="all", jitter=0.4,
                pointpos=0, marker_size=6, line_width=1.5,
                customdata=g["date_key"],
                hovertemplate="%{y:.2f} in<br>%{customdata}<extra></extra>"))
        fig.add_hline(y=thr, line_dash="dot", line_color="gray")
        fig.update_layout(yaxis_title="Precipitation (in)", showlegend=False,
                          height=320 if phone else 400, margin=dict(l=10, r=10, t=10, b=10))
        plot(fig, use_container_width=True)
    st.caption(
        "Analogs are the days in the ERA5 record whose 500 hPa anomaly pattern correlates best with the "
        "scenario's average map, at least the minimum number of days apart. They only know about "
        "500 hPa, not moisture, so the precipitation is context for the setups, not a rainfall "
        "forecast. With few analogs per scenario the averages are rough; raise 'Analogs per "
        "scenario' for a steadier read. Early-record station coverage is thin.")

    # ---- analog maps for one scenario ----------------------------------------------------
    st.subheader("Analog maps")
    labels = [sc.label for sc in ss.scenarios]
    pick = st.radio("Scenario", labels, horizontal=True, key="sc_pick",
                    format_func=lambda s: f"{s} ({next(x.share for x in ss.scenarios if x.label == s):.0%})")
    sc = next(x for x in ss.scenarios if x.label == pick)
    g = an[an["scenario"] == pick].sort_values("rank")

    specs = []
    for _, r in g.iterrows():
        bits = [f"r = {r['corr']:.2f}"]
        if have_precip and pd.notna(r.get("precip_in")):
            bits.append(f"{r['precip_in']:.2f} in")
        if r.get("MJO"):
            bits.append(f"MJO {r['MJO']}")
        specs.append((int(r["index"]), f"Analog {int(r['rank'])} · {r['date']:%b %d, %Y}", " · ".join(bits)))

    @st.cache_data(show_spinner="Drawing the analog maps...", max_entries=12)
    def _analog_png(key, pick, specs, ncols, _ss):
        _sc = next(x for x in _ss.scenarios if x.label == pick)
        panels = [dict(title=f"Scenario {_sc.label} · {_sc.share:.0%} (forecast)",
                       right=f"{sum(_sc.counts.values())} members", anom=_sc.anom, z=_sc.z)]
        for idx, title, right in specs:
            panels.append(dict(title=title, right=right, anom=prep.anom[idx].astype(float),
                               z=scenarios.analog_height(prep, idx)))
        return scenario_map.panels_png(
            panels, _ss.lat, _ss.lon, ncols=ncols, domain=_ss.domain, colorbar_label=cbar,
            footer=f"Scenario {_sc.label} for {date:%b %d} and its closest analogs · "
                   "heights in decameters · scenarios and matching use the dashed box")

    apng = _analog_png(key, pick, tuple(specs), ncols, ss)
    _image(apng)
    st.caption("A scenario is the average of its members, so its map is smoother and weaker than any "
               "single day. The analogs are real days, so they show sharper versions of the same "
               "pattern. Matching uses pattern correlation, which ignores amplitude.")
    table_image.download_button(st, "Save analog maps (PNG)", apng,
                                file_name=f"scenario_{pick}_analogs_{date_key}.png", mime="image/png",
                                key="sc_png_analogs")

    with st.expander("Every scenario's analogs"):
        det = an[["scenario", "rank", "date_key", "corr", "rmse_m", "MJO"]
                 + (["precip_in", "stations"] if have_precip else [])].rename(columns={
            "scenario": "Scenario", "rank": "Rank", "date_key": "Date", "corr": "Pattern corr",
            "rmse_m": "RMSE (m)", "precip_in": "Precip (in)", "stations": "Stations reporting",
            "MJO": "MJO (RMM)"})
        det["Pattern corr"] = det["Pattern corr"].round(3)
        det["RMSE (m)"] = det["RMSE (m)"].round(1)
        if "Precip (in)" in det:
            det["Precip (in)"] = det["Precip (in)"].round(2)
        table(det, use_container_width=True, hide_index=True, title="Scenario analogs")
        table_image.download_button(st, "Download scenario analogs (CSV)",
                                    det.to_csv(index=False).encode("utf-8"),
                                    file_name="scenario_analogs.csv", mime="text/csv",
                                    key="sc_csv")
