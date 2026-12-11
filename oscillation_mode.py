"""
oscillation_mode.py - the "Oscillations" analysis mode.

render() is called from app.py with the station scope for the sidebar regions.
Everything numerical lives in oscillations.py.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import oscillation_glossary
import table_image
import oscillations as osc

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MIN_EPISODES = 10          # below this a result is shown but flagged
DEFAULT_FILL = ["mjo", "enso", "pna", "epo", "eamt", "npj"]
MJO_PLOT_BASE = "https://www.cpc.ncep.noaa.gov/products/precip/CWlink/MJO/CLIVAR/"
MJO_PLOTS = {
    "ECMWF ensemble (bias-corrected)": "ECMF_BC.png",
    "ECMWF ensemble": "ECMF.png",
    "GEFS ensemble (bias-corrected)": "GEFS_BC.png",
    "GEFS ensemble": "GEFS.png",
    "ECMWF extended range (bias-corrected)": "EMON_BC.png",
    "BoM (bias-corrected)": "BOMM_BC.png",
    "JMA": "JMAN.png",
    "CFS": "NCFS.png",
}


@st.cache_resource(ttl=3 * 3600, show_spinner="Loading oscillation indices and forecasts...")
def _load_indices(refresh):
    arch = None
    try:
        import analogs
        arch, _ = analogs.load_archive()
    except Exception:  # noqa: BLE001 - the z500 indices are then just missing
        arch = None
    return osc.load_all(z500_arch=arch)


@st.cache_data(ttl=24 * 3600, show_spinner="Reading daily precipitation for the region...")
def _regional_precip(ids):
    return osc.regional_daily_precip(list(ids))


def _available(ix):
    keys = [k for k in osc.REGISTRY if k in ix.values]
    if ix.mjo is None and "mjo" in keys:
        keys.remove("mjo")
    groups = {}
    for k in keys:
        groups.setdefault(osc.REGISTRY[k].group, []).append(k)
    order = ["Tropical", "Stratosphere", "Northern Hemisphere", "North Pacific",
             "Momentum / jet", "Pacific decadal"]
    return [k for g in order for k in groups.get(g, [])]


def _fmt_value(key, v):
    if v is None:
        return ""
    if key == "mjo":
        return f"P{v[0]} amp {v[1]:.2f}"
    info = osc.REGISTRY[key]
    if info.kind == "qbop":
        return osc.QBOP_CATS[int(v)]
    if info.kind in ("raw", "qbo"):
        return f"{v:+.2f} {info.units}"
    if info.kind in ("enso", "enso3"):
        return f"{v:+.2f} °C"
    return f"{v:+.2f}"


def _new_id():
    st.session_state["osc_next_id"] = st.session_state.get("osc_next_id", 0) + 1
    return st.session_state["osc_next_id"]


def render(station_scope, refresh_button, phone=False):
    st.header("Oscillations")
    st.caption(
        "Where the main climate oscillations stand, where the models take them, and how "
        "California precipitation behaved in past days with the same combination of phases. "
        "Pick conditions one at a time to see how the sample shrinks and whether the signal "
        "holds. This is history, not a forecast: the indices overlap, and a combination "
        "with only a handful of past episodes can look wet or dry by chance."
    )

    top_l, top_r = st.columns([4, 1])
    with top_r:
        refresh = refresh_button("osc_update_btn")
    ix = _load_indices(refresh)
    avail = _available(ix)
    if not avail:
        st.error("None of the index sources could be loaded right now.")
        if ix.errors:
            st.json(ix.errors)
        st.stop()

    # ---- settings -----------------------------------------------------------
    with st.expander("Settings: season, years, lag, thresholds", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            months = st.multiselect("Months of the day the conditions are checked", MONTHS,
                                    default=["Nov", "Dec", "Jan", "Feb", "Mar"], key="osc_months")
            years = st.slider("Years", 1950, pd.Timestamp.today().year,
                              (1974, pd.Timestamp.today().year), key="osc_years",
                              help="MJO data start in 1974. Earlier years drop out of any "
                                   "combination that uses the MJO.")
        with c2:
            lag = st.slider("Outcome starts this many days later", 0, 21, 5, key="osc_lag",
                            help="0 = the same day. The MJO and mountain torque act with a "
                                 "delay, so 5-14 days is a reasonable range for them.")
            window = st.slider("Outcome window (days)", 1, 15, 5, key="osc_window")
        c3, c4 = st.columns(2)
        with c3:
            thr = st.select_slider("Threshold for positive/negative phases (sd)",
                                   [0.25, 0.5, 0.75, 1.0, 1.5], value=0.5, key="osc_thr")
        with c4:
            mjo_amp = st.select_slider("MJO: minimum amplitude to count a phase",
                                       [0.5, 1.0, 1.5, 2.0], value=1.0, key="osc_mjo_amp")
    month_nums = [MONTHS.index(m) + 1 for m in months] or list(range(1, 13))

    # ---- current state -------------------------------------------------------
    st.subheader("Where things stand")
    today = pd.Timestamp.now(tz="America/Los_Angeles").tz_localize(None).normalize()
    rows = []
    for k in avail:
        info = osc.REGISTRY[k]
        d, v = osc.latest(ix, k)
        stale = osc.is_stale(k, d, today)
        cat_now = ("" if d is None else "stale" if stale
                   else osc.state_on(ix, k, d, thr, mjo_amp)[0])
        f7 = osc.state_on(ix, k, today + pd.Timedelta(days=7), thr, mjo_amp)
        f14 = osc.state_on(ix, k, today + pd.Timedelta(days=14), thr, mjo_amp)
        if stale:
            f7 = f14 = (None, None, "stale")
        fc = lambda s, k=k: (f"{s[0]} (amp {s[1]:.1f})" if s[0] and k == "mjo" and s[2].startswith("forecast")  # noqa: E731
                             else f"{s[0]} ({s[1]:+.1f})" if s[0] and s[2].startswith("forecast")
                             else s[0] if s[0] and k == "qbop" else "")   # the QBO phase already looks ahead
        rows.append({"Index": info.name, "Group": info.group,
                     "Latest": (f"{d:%b %d, %Y}" if d is not None else "") + (" (stale)" if stale else ""),
                     "Value": _fmt_value(k, v), "Phase": cat_now,
                     "Forecast +7 d": fc(f7), "Forecast +14 d": fc(f14),
                     "Acts over": info.lead, "Source": info.source})
    table_image.show_table(st, pd.DataFrame(rows), use_container_width=True, hide_index=True,
                           title="Climate indices: where things stand")
    stale_names = [osc.REGISTRY[k].name for k in avail
                   if osc.is_stale(k, osc.latest(ix, k)[0], today)]
    if stale_names:
        st.warning("No current value for: " + ", ".join(stale_names) + ". Their source files "
                   "have not been updated recently, so they are left out of 'Fill conditions' "
                   "and shown as stale instead of carrying an old value forward.")
    st.caption("Standardized indices are in standard deviations from the 1991-2020 normal "
               "for that time of year. Forecast columns show the mean of every model that "
               "forecasts the index; slow indices (ENSO, PDO, QBO, SOI, WP) have no "
               "forecast here and are carried forward. MJO forecasts (where the job "
               "has computed them) are the ensemble-mean phase and amplitude.")
    with st.expander("Glossary: what each index and phase means"):
        oscillation_glossary.render(st)
    missing = {k: v for k, v in ix.errors.items()}
    not_built = [k for k in ("eamt", "npj", "eaj", "jlat") if k not in ix.values]
    if missing or not_built:
        with st.expander("Indices or forecasts that could not be loaded"):
            if not_built:
                st.markdown(
                    "- **Mountain torque and jet indices**: the ERA5 history file "
                    "(`analogs/climate_indices_daily.npz`) is not in the bucket yet. Build it "
                    "with `build_climate_indices.py` and upload it next to the 500 hPa archive.")
            for k, msg in missing.items():
                st.markdown(f"- `{k}`: {msg}")

    # ---- forecasts chart -----------------------------------------------------
    fc_keys = [k for k in avail if k in ix.forecasts]
    if fc_keys:
        fk = st.selectbox("Forecast to plot", fc_keys,
                          format_func=lambda k: osc.REGISTRY[k].name, key="osc_fc_key")
        st.plotly_chart(_forecast_fig(ix, fk, thr), use_container_width=True, config=_PLOT_CONFIG)


    # ---- outcome data --------------------------------------------------------
    ids, scope = station_scope()
    if not ids:
        st.warning("No stations in the selected region(s).")
        st.stop()
    try:
        daily = _regional_precip(tuple(ids))
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read precipitation: {exc}")
        st.stop()
    out = osc.make_outcome(daily, lag, window)

    # ---- MJO forecast plots --------------------------------------------------
    with st.expander("MJO forecasts", expanded=True):
        if getattr(ix, "mjo_fc", None) is not None and len(ix.mjo_fc):
            mjo_models = sorted(ix.mjo_fc["model"].unique())
            o1, o2, o4 = st.columns([2, 1, 2])
            with o1:
                mk = st.selectbox("Our MJO forecast from", mjo_models, key="osc_mjo_model")
            with o2:
                show_members = st.checkbox("Ensemble members", value=True, key="osc_mjo_members")
            with o4:
                shade = st.checkbox("Shade phases by California precipitation", value=False, key="osc_mjo_shade",
                                    help="Colours each MJO phase by precipitation as % of normal on past days "
                                         "in that phase (amplitude above the minimum in Settings), with the "
                                         "same months, years, lag and window as the rest of this page. "
                                         "Hover a phase for the numbers.")
            phase_tab = None
            if shade:
                extra_keys = st.multiselect("Also require (optional)", [k for k in avail if k != "mjo"],
                                            format_func=lambda k: osc.REGISTRY[k].name, key="osc_mjo_extra")
                extras = []
                for k in extra_keys:
                    ck = f"osc_mjo_extra_{k}"
                    opts = osc.categories(k)
                    if ck in st.session_state:
                        st.session_state[ck] = [c for c in st.session_state[ck] if c in opts]
                    cs = st.multiselect(osc.REGISTRY[k].name + " phases", opts, key=ck,
                                        placeholder="Choose one or more phases")
                    if cs:
                        extras.append({"key": k, "cats": list(cs)})
                phase_tab = osc.mjo_phase_table(ix, out, extras, month_nums, years, thr, mjo_amp)
                label = " + ".join(f"{osc.REGISTRY[c['key']].name}: {', '.join(c['cats'])}" for c in extras)
                st.caption(f"Outcome: **{scope}** precipitation, {window} day(s) starting {lag} day(s) later, "
                           f"as % of normal" + (f", only on days with {label}" if label else "") +
                           ". Blue = wetter than normal, orange = drier; paler where the sample is small "
                           "or the phase is near normal.")
            st.plotly_chart(_mjo_fig(ix, mk, show_members=show_members, phase_tab=phase_tab, min_amp=mjo_amp,
                                     height=520 if phone else 760),
                            use_container_width=True, config=_PLOT_CONFIG)
            _mjo_trend(ix, mk, mjo_amp, phone)
            st.caption("Calculated here from the model's own tropical OLR and winds, without CPC's bias "
                       "correction, so it can differ from CPC's plots. The 120-day mean in the calculation "
                       "is kept current from the daily ECMWF analyses. A run that starts at 12 UTC takes "
                       "its first day from the same model's 00 UTC run. Dots: ensemble mean by day (red "
                       "days 1-7, blue 8-14, purple after); the number is the day of the month. This "
                       "forecast feeds the table, the grid outline and Fill conditions.")
        st.markdown("**NOAA Climate Prediction Center plots**")
        st.caption("These are pictures, not numbers, so they are not used in the conditions below. Black: last 40 days observed; yellow: ensemble "
                   "members; the line then runs through the ensemble mean. Outside the circle "
                   "(amplitude above 1) the MJO is active.")
        chosen = st.multiselect("Models", list(MJO_PLOTS), default=list(MJO_PLOTS)[:2], key="osc_mjo_plots")
        stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d%H")[:-1] + "0"
        cols = st.columns(1 if phone or len(chosen) < 2 else 2)
        for i, name in enumerate(chosen):
            with cols[i % len(cols)]:
                st.image(f"{MJO_PLOT_BASE}{MJO_PLOTS[name]}?t={stamp}", caption=name)



    # ---- conditions ----------------------------------------------------------
    st.subheader("Combine phases")
    st.caption(f"Outcome: **{scope}** precipitation over {window} day(s) starting "
               f"{lag} day(s) after each matching day, as % of normal for those dates.")

    if "osc_conds" not in st.session_state:
        st.session_state["osc_conds"] = [
            {"id": _new_id(), "key": "mjo" if "mjo" in avail else avail[0], "cats": []}]

    with st.expander("Fill the conditions from the current or forecast state"):
        f1, f2 = st.columns([2, 1])
        with f1:
            fill_keys = st.multiselect("Indices to include", avail,
                                       default=[k for k in DEFAULT_FILL if k in avail],
                                       format_func=lambda k: osc.REGISTRY[k].name,
                                       key="osc_fill_keys")
        with f2:
            fill_day = st.slider("State on day (0 = today)", 0, 14, 0,
                                 key="osc_fill_day")
        if st.button("Fill conditions", key="osc_fill_btn"):
            new = []
            for k in fill_keys:
                d = today + pd.Timedelta(days=fill_day)
                cat, _, how = osc.state_on(ix, k, d, thr, mjo_amp)      # stale indices give None
                if cat:
                    new.append({"id": _new_id(), "key": k, "cats": [cat], "how": how})
            if new:
                st.session_state["osc_conds"] = new
                st.rerun()

    conds = []
    for cond in list(st.session_state["osc_conds"]):
        cid = cond["id"]
        c1, c2, c3 = st.columns([2, 4, 0.6])
        kk, ck = f"osc_k_{cid}", f"osc_c_{cid}"
        if kk not in st.session_state:
            st.session_state[kk] = cond["key"] if cond["key"] in avail else avail[0]
        with c1:
            key = st.selectbox("Index", avail, key=kk, label_visibility="collapsed",
                               format_func=lambda k: osc.REGISTRY[k].name)
        opts = osc.categories(key)
        if ck not in st.session_state:
            st.session_state[ck] = [c for c in cond["cats"] if c in opts]
        else:
            st.session_state[ck] = [c for c in st.session_state[ck] if c in opts]
        with c2:
            cats = st.multiselect("Phases", opts, key=ck, label_visibility="collapsed",
                                  placeholder="Choose one or more phases",
                                  help=osc.REGISTRY[key].help + (f" Filled from: {cond['how']}."
                                                                 if cond.get("how") else ""))
        with c3:
            if st.button("✕", key=f"osc_rm_{cid}", help="Remove this condition"):
                st.session_state["osc_conds"] = [c for c in st.session_state["osc_conds"]
                                                 if c["id"] != cid]
                st.rerun()
        cond["key"], cond["cats"] = key, list(cats)
        if cats:
            conds.append({"key": key, "cats": list(cats)})
    b1, b2 = st.columns([1, 5])
    with b1:
        if st.button("Add condition", key="osc_add") and len(st.session_state["osc_conds"]) < 10:
            st.session_state["osc_conds"].append({"id": _new_id(), "key": avail[0], "cats": []})
            st.rerun()

    steps = osc.composite_steps(ix, out, conds, month_nums, years, thr, mjo_amp)
    _steps_table(steps)
    st.plotly_chart(_steps_fig(steps), use_container_width=True, config=_PLOT_CONFIG)
    try:
        table_image.download_button(st, "Save this result as an image (PNG) to share", key="osc_png",
                           data=_summary_png(steps, scope, window, lag, months or MONTHS, years),
                           file_name="california_oscillation_result.png", mime="image/png",
                           help="A picture of the table and chart above, with the settings written on it, "
                                "for posting on a forum. Every chart also has a camera icon (top right when "
                                "you hover) that saves just that chart.")
    except ImportError:
        pass
    if conds:
        _pattern_maps(out, steps[-1]["mask"], steps[-1]["episodes"], lag, window, phone, scope)
        _ca_precip_map(out, steps[-1]["mask"], steps[-1]["episodes"], conds, lag, window, months, years, phone)
    if conds:
        with st.expander(f"Matching episodes ({steps[-1]['episodes']})"):
            ep = osc.matched_episodes(out, steps[-1]["mask"])
            if ep.empty:
                st.write("No matching days.")
            else:
                table_image.show_table(
                    st, ep.round({"pct_normal": 0, "window_precip_in": 2}),
                    use_container_width=True, hide_index=True, title="Matching episodes",
                    column_config={"pct_normal": "% of normal",
                                   "window_precip_in": "mean window precip (in)"})

    # ---- two-index grid ------------------------------------------------------
    st.subheader("Two indices against each other")
    g1, g2, g3 = st.columns([2, 2, 2])
    with g1:
        ka = st.selectbox("Rows", avail, index=avail.index("mjo") if "mjo" in avail else 0,
                          format_func=lambda k: osc.REGISTRY[k].name, key="osc_grid_a")
    with g2:
        default_b = "enso" if "enso" in avail else avail[-1]
        col_opts = avail + [LEAD]
        kb = st.selectbox("Columns", col_opts, index=col_opts.index(default_b),
                          format_func=lambda k: LEAD_LABEL if k == LEAD else osc.REGISTRY[k].name,
                          key="osc_grid_b")
    with g3:
        within = st.checkbox("Only days matching the conditions above", value=False,
                             key="osc_grid_within", disabled=not conds)
    if ka == kb:
        st.info("Pick two different indices.")
    else:
        def base_for(o):
            m = np.ones(len(o.days), dtype=bool)
            for c in conds:
                m &= osc.condition_mask(ix, o, c, thr, mjo_amp)
            return m

        use_base = within and conds
        if kb == LEAD:
            grid = osc.lead_grid(ix, daily, ka, month_nums, years, thr, mjo_amp,
                                 base_for if use_base else None)
        else:
            grid = osc.phase_grid(ix, out, ka, kb, month_nums, years, thr, mjo_amp,
                                  base_for(out) if use_base else None)
        mark_day = st.slider("Outline the cell for the state on day (0 = today)", 0, 14, 0,
                             key="osc_grid_day")
        d_mark = today + pd.Timedelta(days=mark_day)
        sa = osc.state_on(ix, ka, d_mark, thr, mjo_amp)
        if kb == LEAD:
            mark = (sa[0], None) if sa[0] else None
        else:
            sb = osc.state_on(ix, kb, d_mark, thr, mjo_amp)
            mark = (sa[0], sb[0]) if sa[0] and sb[0] else None
        st.plotly_chart(_grid_fig(grid, ka, kb, mark), use_container_width=True, config=_PLOT_CONFIG)
        if mark and kb == LEAD:
            st.caption(f"Outlined in orange, for {d_mark:%b %d}: the **{mark[0]}** row ({sa[2]}).")
        elif mark:
            st.caption(f"Outlined in orange, for {d_mark:%b %d}: **{mark[0]}** ({sa[2]}) and **{mark[1]}** "
                       f"({sb[2]}). Indices without a forecast keep their latest value.")
        else:
            st.caption("No orange outline: one of the indices has no current value.")
        what = ("Columns are the four weeks after each day, each a 7-day total, so the settings' lag and "
                "window are not used here. " if kb == LEAD else "")
        st.caption(
            f"{what}Each cell: % of normal and the number of separate episodes. A black outline marks a "
            f"cell that differs from normal at the 95% level, tested against the whole index series shifted "
            f"by a year or more, which keeps how long phases last. Cells with fewer than {MIN_EPISODES} "
            f"episodes are pale; treat them as noise. With many cells, about 1 in 20 will pass by chance, "
            f"so look for outlines that hang together, such as neighbouring phases or weeks.")

    # ---- regression ------------------------------------------------------------
    st.subheader("All indices at once")
    reg_avail = [k for k in avail if osc.REGISTRY[k].kind not in ("qbop", "enso3")]   # categories / duplicate of ENSO
    reg_default = [k for k in ("mjo", "enso", "pdo", "qbo", "ao", "pna", "epo", "eamt", "npj")
                   if k in reg_avail]
    r1, r2 = st.columns([3, 2])
    with r1:
        reg_keys = st.multiselect("Indices in the model", reg_avail, default=reg_default,
                                  format_func=lambda k: osc.REGISTRY[k].name, key="osc_reg_keys")
    with r2:
        inter_opts = ["None"] + [k for k in reg_keys if k != "mjo"]
        ia = st.selectbox("Interaction: first", inter_opts, key="osc_ia",
                          format_func=lambda k: k if k == "None" else osc.REGISTRY[k].name)
        ib = st.selectbox("Interaction: second", inter_opts, key="osc_ib",
                          format_func=lambda k: k if k == "None" else osc.REGISTRY[k].name)
    if reg_keys:
        inter = (ia, ib) if "None" not in (ia, ib) and ia != ib else None
        try:
            tab, r2v, nd, ns = osc.regression(ix, out, reg_keys, month_nums, years, inter)
            st.plotly_chart(_reg_fig(tab), use_container_width=True, config=_PLOT_CONFIG)
            st.caption(
                f"Fitted on {nd:,} days in {ns} seasons. Bars: change in precipitation (as % "
                f"of normal) for a one standard deviation rise in each index, holding the "
                f"others fixed; lines: 5-95% range from resampling whole seasons. "
                f"Together the indices explain {100 * r2v:.0f}% of the day-to-day variation "
                f"in this window. MJO enters as RMM1 and RMM2: their signs give the direction "
                f"of the phase that matters.")
        except ValueError as exc:
            st.info(str(exc))

    with st.expander("How this works"):
        st.markdown(
            "- **Precipitation** is the mean of the stations in the selected region(s) that "
            "reported each day. The normal is a smooth seasonal cycle fitted to the whole record.\n"
            "- **% of normal** sums the precipitation over every matching window and divides "
            "by the sum of the normals for the same dates, so wet episodes count in proportion.\n"
            "- **Episodes** are separate runs of matching days (a gap of more than 3 days "
            "starts a new one). Consecutive days are not independent, so the episode count, "
            "not the day count, says how much evidence there is.\n"
            "- **p-value and chance range**: the condition's day mask is shifted by random "
            "offsets of a year or more and recomputed 400 times. That keeps how long the "
            "phases last. The chance range is the 5-95% spread of those shifted results. This p-value "
            "tests the whole combination so far against 100% of normal.\n"
            "- **p (added)** asks whether the last condition added matters on top of the row above: "
            "only that condition's days are shifted, the row above stays as it is, and the result "
            "is compared with the row above's % of normal.\n"
            "- **EPO, West Coast ridge, Gulf of Alaska, Aleutian heights** come from the ERA5 500 hPa archive "
            "used by Analog Search, with the trend removed; their forecasts use the same "
            "boxes on the WN2, EPS, AIFS-ENS and AIFS 500 hPa fields.\n"
            "- **Mountain torque** uses sea-level pressure reduced to the surface and ERA5 "
            "terrain over 20-60N, 70-150E. **Jet indices** use 250 hPa wind.\n"
            "- With many indices, some combinations will look strong by chance. Prefer "
            "results that hold up as conditions are added, that make physical sense, and "
            "that agree with the regression."
        )


# ---------------------------------------------------------------------------
# Figures and tables
# ---------------------------------------------------------------------------

_PLOT_CONFIG = {"displayModeBar": True, "displaylogo": False,
                "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "california_oscillations"}}


def _summary_png(steps, scope, window, lag, months, years):
    """A shareable picture of the combine-phases result: the table and the bar chart on white."""
    import io
    import textwrap

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(steps)
    H = 1.0 + 0.5 * (n + 1) + 3.4
    fig = plt.figure(figsize=(11, H), dpi=160, facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[0.5 * (n + 1), 3.2], hspace=0.22, left=0.06, right=0.985,
                          top=1 - 0.85 / H, bottom=0.55 / H)
    ax = fig.add_subplot(gs[0]); ax.axis("off")
    fig.text(0.015, 1 - 0.28 / H, f"{scope} precipitation as % of normal after these conditions",
             fontsize=13, fontweight="bold", ha="left", va="center")
    sub = (f"{window}-day window starting {lag} day(s) after each matching day  |  months checked: "
           f"{', '.join(months)}  |  {years[0]}-{years[1]}")
    fig.text(0.015, 1 - 0.58 / H, sub, fontsize=8.5, color="#4a5568", ha="left", va="center")
    head = ["Conditions", "Days", "Episodes", "% of normal", "Windows\nabove normal", "Chance range", "p-value",
            "Change vs\nrow above", "p (added)"]
    rows = []
    for i, st_ in enumerate(steps):
        lo, hi = st_["chance_lo"], st_["chance_hi"]
        rows.append(["\n".join(textwrap.wrap(str(st_["step"]), 58)) or "All days in season",
                     f"{st_['days']:,}", f"{st_['episodes']}",
                     "-" if not np.isfinite(st_["pct_normal"]) else f"{st_['pct_normal']:.0f}%",
                     "-" if not np.isfinite(st_["above_normal_pct"]) else f"{st_['above_normal_pct']:.0f}%",
                     "" if not np.isfinite(lo) else f"{lo:.0f}-{hi:.0f}%",
                     "" if not np.isfinite(st_["p_value"]) else f"{st_['p_value']:.2f}",
                     "" if not (np.isfinite(st_.get("prev_pct", np.nan)) and np.isfinite(st_["pct_normal"]))
                     else f"{st_['pct_normal'] - st_['prev_pct']:+.0f}",
                     "" if not np.isfinite(st_.get("p_added", np.nan)) else f"{st_['p_added']:.2f}"])
    tb = ax.table(cellText=rows, colLabels=head, cellLoc="center", bbox=[0, 0, 1, 1],
                  colWidths=[0.38, 0.07, 0.07, 0.08, 0.08, 0.09, 0.07, 0.08, 0.08])
    tb.auto_set_font_size(False); tb.set_fontsize(8.5)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#cbd2d9")
        if r == 0:
            cell.set_facecolor("#edf2f7"); cell.set_text_props(fontweight="bold")
        if c == 0 and r > 0:
            cell.set_text_props(ha="left"); cell._loc = "left"
    ax2 = fig.add_subplot(gs[1])
    names = ["All days"] + [f"+{i}" for i in range(1, n)]
    vals = [st_["pct_normal"] if np.isfinite(st_["pct_normal"]) else 0 for st_ in steps]
    cols = ["#9aa5b1"] + ["#2b6cb0" if v >= 100 else "#c05621" for v in vals[1:]]
    cols = [c if i == 0 or steps[i]["episodes"] >= MIN_EPISODES else "#cbd2d9" for i, c in enumerate(cols)]
    ax2.bar(names, vals, color=cols)
    for i, st_ in enumerate(steps):
        if np.isfinite(st_["chance_lo"]):
            ax2.fill_between([i - 0.42, i + 0.42], st_["chance_lo"], st_["chance_hi"], color="black", alpha=0.10, lw=0)
        ax2.text(i, vals[i], f"{vals[i]:.0f}%\n{st_['episodes']} ep", ha="center", va="bottom", fontsize=8)
    ax2.axhline(100, color="#555", ls=":", lw=1)
    ax2.set_ylabel("% of normal"); ax2.set_ylim(0, max(vals + [110]) * 1.2)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    ax2.set_title("Each added condition (grey band: range expected by chance; pale bars: few episodes)",
                  fontsize=9, loc="left")
    fig.text(0.015, 0.012, "caclimateanalysis.streamlit.app  |  Oscillations mode  |  these are historical odds, "
             "not a forecast", fontsize=7, color="#718096")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _steps_table(steps):
    df = pd.DataFrame([{k: v for k, v in s.items() if k != "mask"} for s in steps])
    df["note"] = np.where(df["episodes"] < MIN_EPISODES, "few episodes", "")
    df.loc[0, "note"] = "baseline"
    df["chance range"] = [
        "" if not np.isfinite(lo) else f"{lo:.0f}-{hi:.0f}%"
        for lo, hi in zip(df["chance_lo"], df["chance_hi"])]
    df["change"] = [
        "" if not (np.isfinite(a) and np.isfinite(b)) else f"{b - a:+.0f}"
        for a, b in zip(df["prev_pct"], df["pct_normal"])]
    df["added range"] = [
        "" if not np.isfinite(lo) else f"{lo:.0f}-{hi:.0f}%"
        for lo, hi in zip(df["added_lo"], df["added_hi"])]
    show = df[["step", "days", "episodes", "pct_normal", "above_normal_pct", "chance range",
               "p_value", "change", "added range", "p_added", "note"]]
    st.dataframe(
        show, use_container_width=True, hide_index=True,
        column_config={
            "step": "Conditions",
            "pct_normal": st.column_config.NumberColumn("% of normal", format="%.0f"),
            "above_normal_pct": st.column_config.NumberColumn(
                "windows above normal %", format="%.0f",
                help="Share of matching windows wetter than normal. Compare with the "
                     "baseline row: precipitation is skewed, so it is well under 50% overall."),
            "p_value": st.column_config.NumberColumn(
                "p-value", format="%.2f",
                help="Whole combination so far against 100% of normal."),
            "change": st.column_config.TextColumn(
                "change vs row above", help="Points of % of normal gained or lost by adding this condition."),
            "added range": st.column_config.TextColumn(
                "added chance range",
                help="5-95% spread when this condition's days are shifted at random but the row above is kept."),
            "p_added": st.column_config.NumberColumn(
                "p (added)", format="%.2f",
                help="Does adding this condition change things among the days the row above already selected? "
                     "Its own days are shifted by a year or more 400 times while the row above stays fixed; "
                     "this is the share that moved as far from the row above's value by chance."),
        })



@st.cache_resource(ttl=12 * 3600, show_spinner="Loading the ERA5 500 hPa archive...")
def _z500_prep():
    import analogs
    arch, _ = analogs.load_archive()
    return analogs.prepare(arch, stride=1, detrend=True)


@st.cache_data(show_spinner="Working out % of normal at every station (a few seconds)...", max_entries=12)
def _station_pct(day_weights, years):
    import station_map
    return station_map.station_pct_for_days(day_weights, years)


SHORT_NAME = {"mjo": "MJO", "enso": "", "enso3": "", "soi": "SOI", "qbo": "QBO", "qbop": "QBO", "ao": "AO",
              "nao": "NAO", "pna": "PNA", "epo": "EPO", "wcr": "WC ridge", "goa": "GOA hts", "aleu": "Aleutian hts",
              "wpo": "WPO", "eamt": "EAMT", "eaj": "EA jet", "npj": "Pac jet ext", "jlat": "Pac jet lat", "pdo": "PDO"}
SHORT_CAT = {"Negative": "−", "Positive": "+", "Neutral": "neutral", "Weak (amp < min)": "weak",
             "La Niña (strong, ONI ≤ -1)": "strong La Niña", "La Niña (weak)": "weak La Niña",
             "El Niño (weak)": "weak El Niño", "El Niño (strong, ONI ≥ 1)": "strong El Niño",
             "La Niña (ONI ≤ -0.5)": "La Niña", "El Niño (ONI ≥ 0.5)": "El Niño", "Easterly": "E", "Westerly": "W",
             "Westerly, strengthening": "W strengthening", "Westerly, weakening": "W weakening",
             "Easterly, strengthening": "E strengthening", "Easterly, weakening": "E weakening"}


def _short_cond(c):
    """'EAMT+', 'strong El Niño', 'MJO ph 4/5' for map subtitles (the full names run off the image)."""
    cats = [SHORT_CAT.get(x, x.replace("Phase ", "")) for x in c["cats"]]
    if c["key"] == "mjo":
        ph = [x for x in cats if x != "weak"]
        cats = (["weak"] if len(ph) < len(cats) else []) + (["ph " + "/".join(ph)] if ph else [])
    if c["key"] in ("enso", "enso3") and "neutral" in cats:
        cats = ["ENSO neutral" if x == "neutral" else x for x in cats]
    name = SHORT_NAME.get(c["key"], osc.REGISTRY[c["key"]].name)
    sep = "" if all(x in ("+", "−") for x in cats) else " "
    return f"{name}{sep}{'/'.join(cats)}".strip()


def _ca_precip_map(out, mask, n_episodes, conds, lag, window, months, years, phone):
    """% of normal at each station over the outcome windows after the matching days, as a filled map."""
    import filled_map
    import station_map

    st.markdown("**Precipitation across California after those days**")
    days = pd.DatetimeIndex(out.days[np.asarray(mask, dtype=bool)])
    if n_episodes < 3 or len(days) < 5:
        st.caption("Too few matching days for a map.")
        return
    if not st.toggle("Show the California map", value=True, key="osc_ca_map",
                     help="Works out % of normal at every station from the daily data, which takes a few "
                          "seconds each time the conditions change."):
        return
    shifted = days.repeat(window) + pd.to_timedelta(np.tile(np.arange(lag, lag + window), len(days)), unit="D")
    weights = pd.Series(1.0, index=shifted).groupby(level=0).sum()
    res = _station_pct(weights, tuple(years))
    if res.empty:
        st.caption("No station has enough reports on those days.")
        return
    df = station_map.with_locations(res, _station_meta())
    what = ", ".join(_short_cond(c) for c in conds)
    when = f"{window}-day totals starting {lag} day{'s' if lag != 1 else ''} after each day"
    mon = ", ".join(months) if months and len(months) < 12 else "all months"
    filled_map.show(st, df["lat"], df["lon"], df["value"], "Precipitation after matching days vs normal",
                    f"{what}\n{when} · {mon}, {years[0]}-{years[1]} · {len(days):,} days, {n_episodes} episodes",
                    kind="pct", phone=phone, key="osc_filled_png", file_name="oscillation_precip_map.png")
    st.caption(f"{len(df):,} stations that reported on at least half of those days. Normal is each station's "
               f"average daily precipitation for the calendar month over {years[0]}-{years[1]}, so a station's % "
               f"can differ slightly from the regional figure above, which uses a smooth seasonal curve. With few "
               f"episodes the map is mostly noise.")


@st.cache_resource(show_spinner=False)
def _station_meta():
    import station_map
    return station_map.station_meta()


def _pattern_maps(out, mask, n_episodes, lag, window, phone, scope):
    """Average 500 hPa pattern on the matching days and during the outcome window after them."""
    import scenario_mode
    import scenarios

    st.markdown("**The 500 hPa pattern on those days**")
    try:
        prep = _z500_prep()
    except Exception as exc:  # noqa: BLE001
        st.caption(f"The 500 hPa archive is not available here ({exc}).")
        return
    days = pd.DatetimeIndex(out.days[np.asarray(mask, dtype=bool)])
    on = scenarios.archive_indices(prep, days)
    shifted = days.repeat(window) + pd.to_timedelta(np.tile(np.arange(lag, lag + window), len(days)), unit="D")
    after = scenarios.archive_indices(prep, shifted)
    if len(on) < 5:
        st.caption("Too few matching days in the 500 hPa archive (1940 on) to draw a pattern.")
        return
    a0, z0 = scenarios.composite(prep, on)
    a1, z1 = scenarios.composite(prep, after)
    eps = scenarios.episode_groups(days)
    sig0 = scenarios.significant_mean(prep, [scenarios.archive_indices(prep, g) for g in eps])
    offs = pd.to_timedelta(np.arange(lag, lag + window), unit="D")
    sig1 = scenarios.significant_mean(
        prep, [scenarios.archive_indices(prep, g.repeat(window) + np.tile(offs, len(g))) for g in eps])
    when = (f"days {lag}-{lag + window - 1} after" if window > 1 else f"day {lag} after")
    panels = [(f"On the matching days · {len(on):,} days", f"{n_episodes} episodes", a0, z0, sig0),
              (f"Outcome window · {when}", f"{len(after):,} day-samples", a1, z1, sig1)]
    scenario_mode.show_pattern_maps(
        prep, panels, None, phone, True,
        f"Average of ERA5 12 UTC 500 hPa on the days matching every condition, and over the outcome window "
        f"used for {scope} precipitation",
        "osc_png_maps", "oscillation_pattern.png", fine=True)
    st.caption("Shading is the average height anomaly (dam, on a finer scale than the analog maps), the lines "
               "the average height. An average over "
               "many days is weaker than any single day, so even a few decameters is a clear signal when "
               "the sample is large; with only a few episodes it is mostly noise. Dots mark grid points "
               "where the average differs from zero at the 95% level, testing one average per episode "
               "so that days inside the same episode are not counted as separate evidence (no dots with "
               "fewer than 5 episodes). Read connected patches of dots, not single ones.")

def _steps_fig(steps):
    names = ["All days"] + [f"+{i}" for i in range(1, len(steps))]
    vals = [s["pct_normal"] for s in steps]
    colors = ["#9aa5b1"] + ["#2b6cb0" if (s["pct_normal"] or 0) >= 100 else "#c05621"
                            for s in steps[1:]]
    colors = [c if i == 0 or steps[i]["episodes"] >= MIN_EPISODES else "#cbd2d9"
              for i, c in enumerate(colors)]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=colors,
                           text=[f"{v:.0f}%<br>{s['episodes']} ep" if np.isfinite(v) else ""
                                 for v, s in zip(vals, steps)],
                           textposition="outside", hovertext=[s["step"] for s in steps]))
    for i, s in enumerate(steps):
        if np.isfinite(s["chance_lo"]):
            fig.add_shape(type="rect", x0=i - 0.42, x1=i + 0.42, y0=s["chance_lo"],
                          y1=s["chance_hi"], line_width=0, fillcolor="rgba(0,0,0,0.10)")
    fig.add_hline(y=100, line_dash="dot", line_color="#555")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_title="% of normal", showlegend=False,
                      title="Each added condition (grey band: range expected by chance)")
    return fig


MODEL_COLORS = {"GEFS": "#2f855a", "EPS": "#2b6cb0", "AIFS-ENS": "#805ad5",
                "WN2": "#c05621", "AIFS": "#d53f8c"}


def _forecast_fig(ix, key, thr):
    info = osc.REGISTRY[key]
    fig = go.Figure()
    s = ix.values.get(key)
    if s is not None and not s.empty:
        recent = s[s.index >= s.index[-1] - pd.Timedelta(days=60)]
        fig.add_trace(go.Scatter(x=recent.index, y=recent.values, name="Observed",
                                 line=dict(color="#4fd1c5", width=3)))
    fs = osc.forecast_summary(ix, key)
    for model, g in fs.groupby("model"):
        g = g.sort_values("valid")
        col = MODEL_COLORS.get(model, "#4a5568")
        init = ix.inits.get((key, model))
        label = f"{model}" + (f" {init:%b %d %H}Z" if init is not None else "")
        if g["members"].max() > 1:
            fig.add_trace(go.Scatter(x=list(g["valid"]) + list(g["valid"][::-1]),
                                     y=list(g["p90"]) + list(g["p10"][::-1]), fill="toself",
                                     fillcolor=col, opacity=0.15, line=dict(width=0),
                                     hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=g["valid"], y=g["mean"], name=label,
                                 line=dict(color=col, width=2, dash="dash")))
    for y in (thr, -thr):
        fig.add_hline(y=y, line_dash="dot", line_color="#a0aec0")
    fig.add_hline(y=0, line_color="#cbd2d9")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10),
                      title=f"{info.name}: last 60 days and forecasts (band: 10-90% of members)",
                      yaxis_title="standard deviations", legend=dict(orientation="h", y=-0.2))
    return fig


def _pct_color(pct, days):
    """Blue for wetter than normal, orange for drier; paler near 100% and for small samples."""
    if pct is None or not np.isfinite(pct) or days < 5:
        return "rgba(160,174,192,0.10)"
    t = float(np.clip((pct - 100.0) / 50.0, -1, 1))
    base = (49, 130, 206) if t >= 0 else (221, 107, 32)
    alpha = 0.10 + 0.30 * abs(t)
    return f"rgba({base[0]},{base[1]},{base[2]},{alpha:.2f})"


# each phase: (angle start, angle end in degrees, outer point at the start, outer point at the end)
_PHASE_WEDGES = {1: (180, 225, (-4, 0), (-4, -4)), 2: (225, 270, (-4, -4), (0, -4)),
                 3: (270, 315, (0, -4), (4, -4)), 4: (315, 360, (4, -4), (4, 0)),
                 5: (0, 45, (4, 0), (4, 4)), 6: (45, 90, (4, 4), (0, 4)),
                 7: (90, 135, (0, 4), (-4, 4)), 8: (135, 180, (-4, 4), (-4, 0))}


@st.cache_data(ttl=3 * 3600, show_spinner="Loading earlier MJO runs...", max_entries=12)
def _mjo_prev(model, init, n):
    return osc.mjo_earlier_runs(model, pd.Timestamp(init), n)


PREV_COLORS = ["#63b3ed", "#f6e05e", "#b794f4", "#68d391", "#fc8181", "#f687b3"]
PHASE_COLORS = {0: "#718096", 1: "#c53030", 2: "#dd6b20", 3: "#d69e2e", 4: "#38a169",
                5: "#319795", 6: "#3182ce", 7: "#5a67d8", 8: "#805ad5"}


def _latest_members(ix, model):
    fc = ix.mjo_fc[ix.mjo_fc["model"] == model]
    return fc[["valid", "member", "rmm1", "rmm2"]]


def _mjo_trend(ix, model, min_amp, phone):
    """How the forecast changed over runs: members by phase on one date, or amplitude by date."""
    import mjo_defs
    init = ix.inits.get(("mjo", model))
    view = st.radio("Forecast trend", ["Members by phase", "Amplitude"], horizontal=True,
                    key="osc_mjo_trend_view")
    n_prev = st.selectbox("Earlier runs", [0, 1, 2, 3, 4, 6], index=3, key="osc_mjo_prev",
                          help="How many of this model's earlier runs to compare with the latest one. "
                               "0 hides the trend charts.")
    if not n_prev or init is None:
        return
    prev = _mjo_prev(model, str(init), n_prev)
    if not prev:
        st.caption("No earlier runs of this model were found in the bucket.")
        return
    if view == "Amplitude":
        st.plotly_chart(_mjo_amp_fig(ix, model, prev, phone), use_container_width=True, config=_PLOT_CONFIG)
        st.caption("Ensemble-mean MJO amplitude by date for the latest run and earlier runs (dashed). If the "
                   "newer runs keep moving the same way, for example weaker or later, that trend is worth "
                   "more than any single run. Amplitude above 1 is an active MJO.")
        return
    latest = _latest_members(ix, model)
    days = sorted(latest["valid"].unique())
    if not days:
        return
    pick = st.select_slider("Valid date", options=[pd.Timestamp(d) for d in days],
                            value=pd.Timestamp(days[min(6, len(days) - 1)]),
                            format_func=lambda d: f"{d:%b %d}", key=f"osc_mjo_trend_day_{model}")
    runs = [(init, latest)] + [(t, mem) for t, _, mem in prev]
    rows = []
    for t, mem in runs[::-1]:                       # oldest on the left
        g = mem[mem["valid"] == pick]
        if not len(g):
            continue
        ph, amp = mjo_defs.phase_amp(g["rmm1"], g["rmm2"])
        ph = np.where(amp < min_amp, 0, ph)
        name = f"{t:%b %d %H}Z" + (" (latest)" if t == init else "")
        rows.append((name, {p: 100.0 * float((ph == p).mean()) for p in range(9)}, len(g)))
    if not rows:
        st.caption("None of the runs reaches that date.")
        return
    fig = go.Figure()
    x = [r[0] for r in rows]
    for p in range(9):
        y = [r[1][p] for r in rows]
        label = f"Weak (amp < {min_amp:g})" if p == 0 else f"Phase {p}"
        fig.add_trace(go.Bar(x=x, y=y, name=label, marker_color=PHASE_COLORS[p],
                             text=[f"{v:.0f}%" if v >= 6 else "" for v in y], textposition="inside",
                             customdata=[r[2] for r in rows],
                             hovertemplate=f"{label}: " + "%{y:.0f}% of %{customdata} members<extra></extra>"))
    fig.update_layout(barmode="stack", title=f"{model}: members by MJO phase on {pick:%b %d}, run by run",
                      yaxis=dict(title="Share of members (%)", range=[0, 100]), height=340 if phone else 400,
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.18))
    st.plotly_chart(fig, use_container_width=True, config=_PLOT_CONFIG)
    st.caption(f"Each bar is one run: the share of its members in each phase on {pick:%b %d}, with members "
               f"weaker than amplitude {min_amp:g} counted as weak (the minimum in Settings). A phase that "
               "grows from run to run is gaining support. Older runs are on the left.")


def _mjo_amp_fig(ix, model, prev, phone):
    """Ensemble-mean RMM amplitude by valid date: observed, the newest run and the earlier ones."""
    fig = go.Figure()
    if ix.mjo is not None and len(ix.mjo):
        o = ix.mjo.iloc[-40:]
        fig.add_trace(go.Scatter(x=o.index, y=np.hypot(o["rmm1"], o["rmm2"]), mode="lines",
                                 name="Observed (BoM)", line=dict(color="#4fd1c5", width=3)))
    for i, (t, d, _) in enumerate(prev):
        fig.add_trace(go.Scatter(x=d["valid"], y=d["amp"], mode="lines", name=f"{t:%b %d %H}Z",
                                 line=dict(color=PREV_COLORS[i % len(PREV_COLORS)], width=2, dash="dash")))
    fc = ix.mjo_fc[ix.mjo_fc["model"] == model]
    mean = fc.groupby("valid")[["rmm1", "rmm2"]].mean()
    init = ix.inits.get(("mjo", model))
    fig.add_trace(go.Scatter(x=mean.index, y=np.hypot(mean["rmm1"], mean["rmm2"]), mode="lines+markers",
                             name=f"{init:%b %d %H}Z (latest)" if init is not None else "Latest",
                             line=dict(color="#ed8936", width=3), marker=dict(size=5)))
    fig.add_hline(y=1, line_dash="dot", line_color="gray")
    fig.update_layout(title=f"{model}: MJO amplitude, latest run vs earlier runs (ensemble means)",
                      yaxis=dict(title="Amplitude", rangemode="tozero"), height=300 if phone else 360,
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2),
                      hovermode="x unified")
    return fig


def _mjo_fig(ix, model, show_members=True, phase_tab=None, min_amp=1.0, height=760):
    """RMM phase diagram: last 40 observed days, members, the ensemble-mean track, and
    optionally each phase shaded by precipitation (% of normal)."""
    fig = go.Figure()
    labels = {1: (-3.6, -1.7), 2: (-1.7, -3.6), 3: (1.7, -3.6), 4: (3.6, -1.7),
              5: (3.6, 1.7), 6: (1.7, 3.6), 7: (-1.7, 3.6), 8: (-3.6, 1.7)}
    pct_by_phase = {}
    if phase_tab is not None:
        for _, r in phase_tab.iterrows():
            ph = int(r["phase"])
            pct_by_phase[ph] = r
            name = f"Phase {ph}" if ph else f"Weak MJO (amplitude below {min_amp:g})"
            if ph:
                a0, a1, p0, p1 = _PHASE_WEDGES[ph]
                th = np.radians(np.linspace(a0, a1, 14))
                xs = list(min_amp * np.cos(th)) + [p1[0], p0[0]]
                ys = list(min_amp * np.sin(th)) + [p1[1], p0[1]]
            else:                                    # the circle itself
                th = np.linspace(0, 2 * np.pi, 80)
                xs, ys = list(min_amp * np.cos(th)), list(min_amp * np.sin(th))
            pv = r["p_value"]
            tip = (f"<b>{name}</b><br>{r['pct_normal']:.0f}% of normal" if np.isfinite(r["pct_normal"])
                   else f"<b>{name}</b><br>no matching days")
            tip += (f"<br>{int(r['days'])} days, {int(r['episodes'])} episodes"
                    f"<br>above normal on {r['above_normal_pct']:.0f}% of days"
                    + (f"<br>p = {pv:.2f}" if np.isfinite(pv) else ""))
            fig.add_trace(go.Scatter(x=xs + [xs[0]], y=ys + [ys[0]], mode="lines", fill="toself",
                                     fillcolor=_pct_color(r["pct_normal"], r["days"]),
                                     line=dict(width=0), hoveron="fills", text=tip, hoverinfo="text",
                                     showlegend=False))
    th = np.linspace(0, 2 * np.pi, 120)
    fig.add_trace(go.Scatter(x=np.cos(th), y=np.sin(th), mode="lines", hoverinfo="skip",
                             line=dict(color="#718096", width=1), showlegend=False))
    for xs, ys in (([-4, 4], [-4, 4]), ([-4, 4], [4, -4]), ([-4, 4], [0, 0]), ([0, 0], [-4, 4])):
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color="#cbd2d9", width=1, dash="dot")))
    if 0 in pct_by_phase and np.isfinite(pct_by_phase[0]["pct_normal"]):
        fig.add_annotation(x=0, y=0.5 * min_amp, showarrow=False, font=dict(size=13, color="#a0aec0"),
                           text=f"Weak<br>{pct_by_phase[0]['pct_normal']:.0f}%")
    for n, (x, y) in labels.items():
        r = pct_by_phase.get(n)
        txt = f"{n}" if r is None or not np.isfinite(r["pct_normal"]) else f"{n}<br>{r['pct_normal']:.0f}%"
        fig.add_annotation(x=x, y=y, text=txt, showarrow=False, font=dict(size=14, color="#718096"))
    if ix.mjo is not None and len(ix.mjo):
        o = ix.mjo.iloc[-40:]
        fig.add_trace(go.Scatter(x=o["rmm1"], y=o["rmm2"], mode="lines+markers", name="Observed (BoM)",
                                 line=dict(color="#4fd1c5", width=2.5), marker=dict(size=5, color="#4fd1c5"),
                                 text=[f"{d:%b %d}" for d in o.index], hovertemplate="%{text}<extra></extra>"))
    fc = ix.mjo_fc[ix.mjo_fc["model"] == model].sort_values(["member", "valid"])
    if show_members:
        xs, ys = [], []
        for _, g in fc.groupby("member"):
            xs += list(g["rmm1"]) + [None]
            ys += list(g["rmm2"]) + [None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Members", hoverinfo="skip",
                                 line=dict(color="rgba(200,170,0,0.35)", width=1)))
    mean = fc.groupby("valid")[["rmm1", "rmm2"]].mean().reset_index()
    cols = ["#e53e3e" if i < 7 else "#3182ce" if i < 14 else "#805ad5" for i in range(len(mean))]
    for i in range(len(mean) - 1):                    # each segment takes the colour of the dot it leaves
        fig.add_trace(go.Scatter(x=mean["rmm1"].iloc[i:i + 2], y=mean["rmm2"].iloc[i:i + 2], mode="lines",
                                 hoverinfo="skip", showlegend=False, line=dict(color=cols[i], width=2.5)))
    fig.add_trace(go.Scatter(x=mean["rmm1"], y=mean["rmm2"], mode="markers+text", name="Ensemble mean",
                             text=[str(d.day) for d in mean["valid"]], textposition="top right",
                             marker=dict(size=7, color=cols),
                             hovertemplate="%{text}: RMM1 %{x:.2f}, RMM2 %{y:.2f}<extra></extra>"))
    init = ix.inits.get(("mjo", model))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.08),
                      title=f"{model} MJO forecast" + (f", run {init:%b %d %H}Z" if init is not None else ""),
                      xaxis=dict(range=[-4, 4], title="RMM1", zeroline=False, constrain="domain"),
                      yaxis=dict(range=[-4, 4], title="RMM2", scaleanchor="x", zeroline=False,
                                 constrain="domain"))
    return fig


LEAD = "__lead__"
LEAD_LABEL = "Lead time (weeks 1-4)"


def _grid_fig(grid, ka, kb, mark=None):
    ra = osc.categories(ka)
    cb = list(osc.LEAD_WEEKS) if kb == LEAD else osc.categories(kb)
    z = np.full((len(ra), len(cb)), np.nan)
    zp = np.full((len(ra), len(cb)), np.nan)                 # small samples, drawn pale
    text = [["" for _ in cb] for _ in ra]
    hover = [["no days" for _ in cb] for _ in ra]
    sig = []
    for _, r in grid.iterrows():
        i, j = ra.index(r["a"]), cb.index(r["b"])
        pv = r.get("p_value", np.nan)
        if r["days"] and np.isfinite(r["pct_normal"]):
            text[i][j] = f"{r['pct_normal']:.0f}%<br>{r['episodes']} ep"
            hover[i][j] = (f"{r['pct_normal']:.0f}% of normal<br>{int(r['days'])} days, {int(r['episodes'])} episodes"
                           + (f"<br>p = {pv:.2f}" if np.isfinite(pv) else ""))
            (z if r["episodes"] >= MIN_EPISODES else zp)[i, j] = r["pct_normal"]
            if r["episodes"] >= MIN_EPISODES and np.isfinite(pv) and pv < 0.05:
                sig.append((i, j))
    common = dict(x=cb, y=ra, colorscale="BrBG", zmid=100, zmin=40, zmax=160, hoverongaps=False,
                  customdata=hover, hovertemplate="%{y} / %{x}<br>%{customdata}<extra></extra>")
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=zp, opacity=0.35, showscale=False, **common))
    main_text = [[text[i][j] if np.isfinite(z[i, j]) else "" for j in range(len(cb))] for i in range(len(ra))]
    fig.add_trace(go.Heatmap(z=z, text=main_text, texttemplate="%{text}", colorbar=dict(title="% normal"), **common))
    # the pale layer has no text of its own; put its labels on top in grey
    for i in range(len(ra)):
        for j in range(len(cb)):
            if np.isfinite(zp[i, j]):
                fig.add_annotation(x=cb[j], y=ra[i], text=text[i][j], showarrow=False,
                                   font=dict(size=11, color="#718096"))
    for i, j in sig:
        fig.add_shape(type="rect", x0=j - 0.47, x1=j + 0.47, y0=i - 0.47, y1=i + 0.47,
                      line=dict(color="#1a202c", width=2.5), layer="above")
    if mark and mark[0] in ra:
        i = ra.index(mark[0])
        if mark[1] is None:                                   # lead grid: the whole row
            fig.add_shape(type="rect", x0=-0.5, x1=len(cb) - 0.5, y0=i - 0.5, y1=i + 0.5,
                          line=dict(color="#d97706", width=4), layer="above")
        elif mark[1] in cb:
            j = cb.index(mark[1])
            fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5,
                          line=dict(color="#d97706", width=4), layer="above")
    fig.update_layout(height=max(300, 42 * len(ra) + 100), margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title=LEAD_LABEL if kb == LEAD else osc.REGISTRY[kb].name,
                      yaxis_title=osc.REGISTRY[ka].name, xaxis=dict(showgrid=False),
                      yaxis=dict(autorange="reversed", showgrid=False), plot_bgcolor="#e2e8f0")
    return fig


def _reg_fig(tab):
    tab = tab.iloc[::-1]
    colors = ["#2b6cb0" if v > 0 else "#c05621" for v in tab["pct_per_sd"]]
    colors = [c if clear else "#cbd2d9" for c, clear in zip(colors, tab["clear"])]
    fig = go.Figure(go.Bar(
        x=tab["pct_per_sd"], y=tab["predictor"], orientation="h", marker_color=colors,
        error_x=dict(type="data", symmetric=False, array=tab["hi"] - tab["pct_per_sd"],
                     arrayminus=tab["pct_per_sd"] - tab["lo"], color="#4a5568")))
    fig.add_vline(x=0, line_color="#555")
    fig.update_layout(height=max(260, 34 * len(tab) + 80), margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="% of normal per +1 sd (grey: range includes zero)",
                      title="Effect of each index with the others held fixed")
    return fig
