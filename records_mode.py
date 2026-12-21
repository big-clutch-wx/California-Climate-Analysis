"""
records_mode.py - the "Forecast vs records" mode: how close the ensemble members come to the ERA5
record (or the 1st/99th percentile) for the date, over California and the coastal waters.

Data (gs://cawn2/records/, see records_defs.py):
    era5/<var>.npz                    records per calendar day (build_records_era5.py)
    <model>/latest.json + runs/<tag>/<var>.npz   forecasts written by the wn2 job's records.py
RECORDS_BASE (env) can point at a local folder with the same layout, for testing.
"""

import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

import records_defs as R
import station_map
import table_image

BASE = os.environ.get("RECORDS_BASE", "https://storage.googleapis.com/cawn2/records/")
MODELS = {"eps": "EPS", "aifs-ens": "AIFS-ENS", "wn2": "WN2", "aifs-single": "AIFS (single run)"}
PERIODS = {"Daily": "", "Monthly": "m_", "Yearly": "y_"}     # key prefix in the ERA5 records files
BLEND = ("eps", "aifs-ens", "wn2")          # same as the forecast modes' blend: no single-run AIFS
BLEND_LABEL = "Blend (EPS + AIFS-ENS + WN2)"
MODEL_COLORS = {"eps": "#4fd1c5", "aifs-ens": "#ed8936", "wn2": "#9f7aea", "aifs-single": "#a0aec0"}
PLOT_CONFIG = {"displayModeBar": True, "displaylogo": False,
               "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "forecast_vs_records"}}

# display units: (label, function from stored units)
DISPLAY = {
    "msl": ("hPa", lambda v: v),
    "z500": ("dam", lambda v: v / 10.0),
    "t2m": ("°F", lambda v: v * 9 / 5 + 32),
    "t850": ("°C", lambda v: v),
    "ws250": ("kt", lambda v: v * 1.943844),
    "ws10": ("mph", lambda v: v * 2.236936),
    "pwat": ("in", lambda v: v / 25.4),
    "ivt": ("kg/m/s", lambda v: v),
}
FMT = {"msl": ".1f", "z500": ".1f", "t2m": ".0f", "t850": ".1f", "ws250": ".0f", "ws10": ".0f", "pwat": ".2f", "ivt": ".0f"}


def _get(path):
    if BASE.startswith(("http://", "https://")):
        r = requests.get(BASE + path, timeout=60)
        r.raise_for_status()
        return r.content
    return (Path(BASE) / path).read_bytes()


def _npz(raw):
    with np.load(io.BytesIO(raw)) as f:
        return {k: f[k] for k in f.files}


@st.cache_data(ttl=3 * 3600, show_spinner="Loading the ERA5 records...", max_entries=8)
def load_records(var, grid="fine", refresh=0):
    return _npz(_get(f"era5/{R.GRIDS[grid]['subdir']}{var}.npz"))


@st.cache_data(ttl=1800, show_spinner=False)
def latest_meta(model, refresh=0):
    try:
        return json.loads(_get(f"{model}/latest.json"))
    except Exception:  # noqa: BLE001 - this model has no records forecast yet
        return None


@st.cache_data(ttl=6 * 3600, show_spinner="Loading the forecast...", max_entries=16)
def load_forecast(run_dir, var, grid="fine", stamp=""):
    """stamp: the run's generated_utc, so a run the job writes again in the same folder (for example
    on a new grid) is read again instead of served from the cache."""
    path = run_dir[len("records/"):] if run_dir.startswith("records/") else run_dir
    return _npz(_get(f"{path}/{R.GRIDS[grid]['subdir']}{var}.npz"))


def _on_records_grid(fc, rec):
    """Return fc on the records' grid. Same grid: fc itself. A smaller grid whose points are all on the
    records' grid (an older forecast run): data padded with missing values and partial=True.
    Otherwise None (the caller explains the mismatch)."""
    if fc["lat"].shape == rec["lat"].shape and fc["lon"].shape == rec["lon"].shape and \
            np.allclose(fc["lat"], rec["lat"]) and np.allclose(fc["lon"], rec["lon"]):
        return fc
    rl, rn = np.round(rec["lat"].astype(float), 2), np.round(rec["lon"].astype(float), 2)
    fl, fn = np.round(fc["lat"].astype(float), 2), np.round(fc["lon"].astype(float), 2)
    if not (np.isin(fl, rl).all() and np.isin(fn, rn).all()):
        return None
    iy, ix = np.searchsorted(rl, fl), np.searchsorted(rn, fn)
    data = np.full(fc["data"].shape[:2] + (len(rl), len(rn)), R.MISSING, dtype=fc["data"].dtype)
    data[:, :, iy[:, None], ix[None, :]] = fc["data"]
    out = dict(fc)
    out.update(data=data, lat=rec["lat"], lon=rec["lon"], partial=True)
    return out


def _fmt(var, v):
    return "" if v is None or not np.isfinite(v) else format(DISPLAY[var][1](v), FMT[var])


def render(refresh_button, presets, phone=False):
    st.header("Forecast vs records")
    st.caption(
        "How close the forecast members come to the highest or lowest value in the ERA5 record (1950 to now, "
        "00 and 12 UTC) for the date, the month or the whole year, at every grid point: 0.25° "
        "for California and the West Coast, 1° for the two larger areas. A model's own biases matter here: a member beyond the "
        "record says the pattern is extreme, not that the number will verify exactly.")

    _, r = st.columns([4, 1])
    with r:
        refresh = refresh_button("rec_update_btn")
    metas = {k: latest_meta(k, refresh) for k in MODELS}
    have = [k for k, m in metas.items() if m]
    if not have:
        st.info("No forecast files yet. The wn2 job writes them (records/<model>/ in the bucket) once its "
                "records step is deployed.")
        return

    c0, c1, c2, c3 = st.columns([1.5, 0.9, 1.1, 0.9]) if not phone else (st.container(),) * 4
    with c0:
        view = st.selectbox("Map area", list(R.VIEWS), key="rec_view",
                            help="California and the West Coast use the 0.25° grid. The two Pacific areas use "
                                 "a 1° grid without 2 m temperature or 10 m wind, which at 1° would mostly "
                                 "show terrain smoothing.")
    la0, la1, lo0, lo1, grid = R.VIEWS[view]
    blend_have = [m for m in BLEND if m in have]
    choices = (["blend"] if len(blend_have) >= 2 else []) + have
    with c1:
        model = st.selectbox("Model", choices, format_func=lambda m: BLEND_LABEL if m == "blend" else MODELS[m],
                             key="rec_model",
                             help="The blend gives EPS, AIFS-ENS and WN2 equal weight whatever their member "
                                  "counts, like the forecast modes; the single-run AIFS is left out.")
    members_of = blend_have if model == "blend" else [model]
    gsets = [set((metas[m].get("grids") or {"fine": metas[m]["vars"]}).get(grid, [])) for m in members_of]
    gvars = set.intersection(*gsets) if gsets else set()
    # IVT comes from its own step of the job, with its own newest runs (6-hourly there, 00/12 UTC here)
    ivt_metas = {m: latest_meta(f"ivt/{m}", refresh) for m in members_of} if grid == "fine" else {}
    if gvars and ivt_metas and all(ivt_metas.values()):
        gvars = gvars | {"ivt"}
    if not gvars:
        st.info(f"The forecast files do not have the {'1°' if grid == 'wide' else '0.25°'} grid yet "
                "(the job writes it from its next run after the update).")
        return
    with c2:
        var = st.selectbox("Variable", [v for v in R.VARS if v in gvars],
                           format_func=lambda v: R.VARS[v]["name"], key=f"rec_var_{grid}")
    if var == "ivt":
        metas = {**metas, **ivt_metas}
    info = R.VARS[var]
    with c3:
        sides = (["Highs"] if info["high"] else []) + (["Lows"] if info["low"] else [])
        side = st.radio("Records", sides, horizontal=True, key=f"rec_side_{var}",
                        index=sides.index("Lows") if var == "msl" else 0)
    hi = side == "Highs"
    k1, k2 = st.columns([1, 1.3]) if not phone else (st.container(), st.container())
    with k1:
        period = st.radio("Records for", list(PERIODS), horizontal=True, key="rec_period",
                          help="Daily: every value within 7 days either side of the date, in every year. Monthly: "
                               "every value in that calendar month. Yearly: every value at any time of year (the "
                               "all-time record).")
    with k2:
        against = st.radio("Compare with", ["Record", "99th / 1st percentile"], horizontal=True, key="rec_against",
                           help="The percentile is reached a few times a year somewhere near any date, so it shows "
                                "unusual values that are not records.")

    try:
        rec = load_records(var, grid, refresh)
    except Exception as exc:  # noqa: BLE001
        sub = R.GRIDS[grid]["subdir"]
        st.info(f"The ERA5 records for this variable and map area are not in the bucket yet ({type(exc).__name__}). "
                f"Build them with build_records_era5.py{' --grid wide' if grid == 'wide' else ''}"
                f"{' --ivt' if var == 'ivt' else ''} and upload "
                f"records_era5/{sub}*.npz to gs://cawn2/records/era5/{sub}.")
        return

    # ---- forecasts: one model, or the blend aligned on shared valid times ----------
    cubes, partial = {}, []
    for m in members_of:
        raw = load_forecast(metas[m]["dir"], var, grid, metas[m].get("generated_utc", ""))
        fc = _on_records_grid(raw, rec)                   # an older, smaller forecast grid is padded out
        if fc is not None and fc.get("partial"):
            partial.append(MODELS[m])
        if fc is None:
            want = (len(R.GRIDS[grid]["lat"]), len(R.GRIDS[grid]["lon"]))
            have_r, have_f = (len(rec["lat"]), len(rec["lon"])), (len(raw["lat"]), len(raw["lon"]))
            old_side = [n for n, h in (("the ERA5 records", have_r), (f"the {MODELS[m]} forecast", have_f)) if h != want]
            fix = []
            if have_f != want:
                fix.append(f"wait for {MODELS[m]}'s next run: the updated job writes the new grid from each model's "
                           f"next run, but does not redo a run it had already published before the update")
            if have_r != want:
                fix.append("rebuild the records with the latest build_records_era5.py and upload them again")
            st.info(f"The records are {have_r[0]}x{have_r[1]} points and the {MODELS[m]} forecast is "
                    f"{have_f[0]}x{have_f[1]}; this map area needs {want[0]}x{want[1]}. "
                    f"Out of date: {' and '.join(old_side) or 'neither (unexpected)'}. To fix: {'; '.join(fix) or '-'}.")
            return
        cubes[m] = fc
    if partial:
        st.caption(f"{' and '.join(partial)} still {'has' if len(partial) == 1 else 'have'} its latest run on the "
                   f"older, smaller 0.25° grid (30-44N, 128-112W), so the map is blank outside it. The job writes "
                   f"the full grid from each model's next run.")
    fc0 = cubes[members_of[0]]
    flat, flon = fc0["lat"].astype(float), fc0["lon"].astype(float)
    iy = np.nonzero((flat >= la0 - 1e-6) & (flat <= la1 + 1e-6))[0]
    ix = np.nonzero((flon >= lo0 - 1e-6) & (flon <= lo1 + 1e-6))[0]
    lat, lon = flat[iy], flon[ix]
    common = sorted(set.intersection(*[set(c["valid_hours"].astype("int64").tolist()) for c in cubes.values()]))
    if not common:
        st.info("The blended models' latest runs share no valid times.")
        return
    parts, weights, owner = [], [], []
    for m, fc in cubes.items():
        vh = fc["valid_hours"].astype("int64")
        pick = [int(np.nonzero(vh == h)[0][0]) for h in common]
        d = R.unpack(fc["data"][:, pick][:, :, iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1], var)
        parts.append(d)
        weights.append(np.full(d.shape[0], 1.0 / (len(cubes) * d.shape[0])))
        owner += [m] * d.shape[0]
    data = np.concatenate(parts, axis=0)                  # [member, step, lat, lon], every model's members
    w = np.concatenate(weights)                           # sums to 1; equal total weight per model
    owner = np.array(owner)
    valid = pd.to_datetime(np.array(common, dtype="int64"), unit="h")
    newest = max(pd.Timestamp(metas[m]["init_utc"]).tz_localize(None) for m in members_of)
    lead_days = (valid - newest) / pd.Timedelta(days=1)
    rec = {k: (v[:, iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1] if isinstance(v, np.ndarray) and v.ndim == 3 else v)
           for k, v in rec.items()}
    pre = PERIODS[period]
    if pre + "max" not in rec:
        st.info(f"The ERA5 records file for {R.VARS[var]['name'].lower()} has daily records only (built "
                f"{int(rec['first_year'])}-{int(rec['last_year'])}). If you have just uploaded new files, press "
                f"Update to reload them. Otherwise run build_records_era5.py --stats-only again with the latest "
                f"version of the script (no new download) and upload the files.")
        return
    # the record that applies at each valid time: [step, lat, lon] for each of max, min, p01, p99, *_time
    idx = {"": R.day_slot(valid), "m_": valid.month.to_numpy() - 1, "y_": np.zeros(len(valid), int)}[pre]
    recv = {k: rec[pre + k][idx] for k in ("max", "min", "p01", "p99", "max_time", "min_time")}
    slots = np.arange(len(valid))                         # recv is already per valid time
    which = ("max" if against == "Record" else "p99") if hi else ("min" if against == "Record" else "p01")
    thr = R.unpack(recv[which], var)                      # [step, lat, lon]
    beyond = data > thr[None] if hi else data < thr[None]
    share = 100.0 * np.tensordot(w, beyond.astype("float32"), axes=1)   # [step, lat, lon], weighted
    years = f"{int(rec['first_year'])}-{int(rec['last_year'])}"
    scope = {"": "daily", "m_": "monthly", "y_": "all-time"}[pre]
    word = (f"{scope} record " + ("high" if hi else "low")) if against == "Record" else \
        (("99th" if hi else "1st") + f" percentile ({ {'': 'date', 'm_': 'month', 'y_': 'year'}[pre] })")
    label = BLEND_LABEL if model == "blend" else MODELS[model]
    runs = ", ".join(f"{MODELS[m]} {pd.Timestamp(metas[m]['init_utc']):%b %d %H}Z ({int(np.sum(owner == m))})"
                     for m in members_of)
    st.caption(f"{'Runs' if model == 'blend' else 'Run'} (members): {runs}. Records from ERA5 {years}."
               + (" Each model counts for a third of the share whatever its member count; only valid times all "
                  "three runs reach are shown." if model == "blend" else "")
               + (" PWAT: " + "; ".join(f"{MODELS[m]} {metas[m].get('pwat_source')}" for m in members_of) + "."
                  if var == "pwat" else ""))

    # ---- overview by valid time ---------------------------------------------------
    any_pts = (share > 0).reshape(len(valid), -1).sum(axis=1)
    peak = np.nan_to_num(np.nanmax(share.reshape(len(valid), -1), axis=1))
    lbl = [f"{t:%a %d %Hz}" for t in valid]
    fig = go.Figure(go.Bar(x=lbl, y=peak, marker_color="#dd6b20" if hi else "#3182ce",
                           customdata=any_pts, hovertemplate="%{x}<br>highest share %{y:.0f}% of members"
                                                             "<br>%{customdata} grid points with any member<extra></extra>"))
    fig.update_layout(title=f"{label} {info['name']}: highest share of {'(weighted) ' if model == 'blend' else ''}"
                            f"members beyond the {word}, "
                            f"by valid time (any grid point)",
                      yaxis=dict(title="% of members", range=[0, 100]), height=260 if phone else 290,
                      margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)

    # ---- map ---------------------------------------------------------------------
    default = int(np.argmax(peak)) if peak.max() > 0 else 0
    tsel = st.select_slider("Valid time (UTC)", options=list(range(len(valid))), value=default,
                            format_func=lambda i: f"{valid[i]:%a %b %d %H}Z (day {lead_days[i]:g})",
                            key=f"rec_t_{model}")
    show = st.radio("Map shows", ["Share of members beyond", "Most extreme member minus threshold"],
                    horizontal=True, key="rec_show")
    st.plotly_chart(_map(var, hi, word, data[:, tsel], thr[tsel], share[tsel], lat, lon, recv, which, tsel,
                         show, valid[tsel], label, phone, grid, w, years), use_container_width=True, config=PLOT_CONFIG)
    n_any = int((share[tsel] > 0).sum())
    st.caption(f"{n_any} of {share[tsel].size} grid points have at least one member beyond the {word} at "
               f"{valid[tsel]:%b %d %H}Z. Hover a point for the forecast, the {word} and when it was set.")

    # ---- a place ------------------------------------------------------------------
    st.subheader("At a place")
    if grid != "fine":
        st.caption("The place chart and table use the 0.25° grid: pick California or West Coast as the map area.")
        _how_it_works()
        return
    names = list(presets)
    p1, p2 = st.columns([1, 2])
    with p1:
        place = st.selectbox("Place", names, index=names.index("Sacramento") if "Sacramento" in names else 0,
                             key="rec_place")
    la, lo = presets[place]
    i, j = int(np.argmin(np.abs(lat - la))), int(np.argmin(np.abs(lon - lo)))
    groups = [(MODELS[m], data[owner == m][:, :, i, j], MODEL_COLORS[m]) for m in members_of]
    st.plotly_chart(_point_fig(var, groups, valid, recv, slots, i, j, hi, phone,
                               f"{place} ({lat[i]:.2f}N, {-lon[j]:.2f}W)", scope),
                    use_container_width=True, config=PLOT_CONFIG)

    rows = []
    for name, (pla, plo) in presets.items():
        ii, jj = int(np.argmin(np.abs(lat - pla))), int(np.argmin(np.abs(lon - plo)))
        if abs(lat[ii] - pla) > 0.2 or abs(lon[jj] - plo) > 0.2:
            continue
        s = share[:, ii, jj]
        k = int(np.argmax(s))
        mem = data[:, k, ii, jj]
        ext = np.nanmax(mem) if hi else np.nanmin(mem)
        rows.append({"Place": name, "Most members beyond": s[k], "When (UTC)": f"{valid[k]:%a %b %d %H}Z",
                     f"Most extreme member ({DISPLAY[var][0]})": DISPLAY[var][1](ext),
                     f"{word.capitalize()} ({DISPLAY[var][0]})": DISPLAY[var][1](thr[k, ii, jj])})
    tab = pd.DataFrame(rows).sort_values("Most members beyond", ascending=False)
    with st.expander("Every preset place", expanded=False):
        table_image.show_table(st, tab.round(2), use_container_width=True, hide_index=True,
                               title=f"{info['name']}: {label} vs the {word}",
                               column_config={"Most members beyond": st.column_config.NumberColumn(
                                   "Most members beyond (%)", format="%.0f")})
    _how_it_works()


def _how_it_works():
    with st.expander("How this works"):
        st.markdown(
            "- **Records** come from ERA5 at 00 and 12 UTC since 1950. **Daily** records use every value within 7 "
            "days either side of the date in every year, so a record for Dec 10 covers Dec 3-17. **Monthly** "
            "records use every value in that calendar month, and **yearly** ones every value at any time of year "
            "(the all-time record for the grid point). Records set before 1950 are not included.\n"
            "- **2 m temperature**: 00 UTC is late afternoon in California and 12 UTC early morning, so the "
            "highs and lows compare with afternoon and early-morning values, not true daily extremes.\n"
            "- **Precipitable water**: ERA5 and WN2 are integrated from humidity on 8 pressure levels (1000-300 "
            "hPa) down to the surface (ERA5's surface pressure; for WN2 one estimated from sea-level pressure, "
            "temperature and terrain). EPS uses its own column water vapour and the AIFS models total column "
            "water, which also counts cloud water, so they run a little higher.\n"
            "- **Vapor transport (IVT)**: ERA5 and every model are worked out the same way, from humidity and wind on "
            "8 pressure levels (1000-300 hPa) down to the surface.\n"
            "- **Grids**: forecasts and records use the same grid points: 0.25° for California and the West Coast, "
            "1° for the two Pacific areas (every 4th 0.25° point, not an average). Mountains and valleys are "
            "smoothed even at 0.25°, so a station can see more extreme values than its grid point.\n"
            "- **Members vs mean**: an ensemble mean is smoother than any real day and rarely reaches records, "
            "so this counts members.")


def _map(var, hi, word, fc_t, thr_t, share_t, lat, lon, rec, which, slot, show, when, model, phone, grid="fine",
         w=None, years=""):
    conv = DISPLAY[var][1]
    ext = np.nanmax(fc_t, axis=0) if hi else np.nanmin(fc_t, axis=0)
    mean = np.nanmean(fc_t, axis=0) if w is None else np.tensordot(w, np.nan_to_num(fc_t), axes=1)
    tkey = "max_time" if which == "max" else "min_time" if which == "min" else None
    when_set = (pd.to_datetime(rec[tkey][slot].ravel().astype("int64"), unit="h").strftime("%b %d, %Y %HZ")
                .to_numpy().reshape(thr_t.shape) if tkey else np.full(thr_t.shape, "percentile", dtype=object))
    u = DISPLAY[var][0]
    cd = np.stack([np.vectorize(lambda v: format(conv(v), FMT[var]))(mean),
                   np.vectorize(lambda v: format(conv(v), FMT[var]))(ext),
                   np.vectorize(lambda v: format(conv(v), FMT[var]))(thr_t), when_set,
                   np.round(share_t).astype(int).astype(str)], axis=-1)
    hover = ("%{y:.2f}N %{x:.2f}<br>members beyond: %{customdata[4]}%<br>mean %{customdata[0]} " + u +
             ", most extreme %{customdata[1]} " + u + "<br>" + word + ": %{customdata[2]} " + u +
             " (%{customdata[3]})<extra></extra>")
    if show.startswith("Share"):
        z = np.where(share_t > 0, share_t, np.nan)
        cs = ([[0, "#fefcbf"], [0.3, "#f6ad55"], [0.6, "#e53e3e"], [1, "#742a2a"]] if hi else
              [[0, "#ebf8ff"], [0.3, "#63b3ed"], [0.6, "#3182ce"], [1, "#44337a"]])
        heat = go.Heatmap(z=z, x=lon, y=lat, zmin=0, zmax=100, colorscale=cs, customdata=cd, hovertemplate=hover,
                          colorbar=dict(title="% of<br>members"), hoverongaps=False)
        what = f"Share of members beyond the {word}"
    else:
        diff = conv(ext) - conv(thr_t) if hi else conv(thr_t) - conv(ext)
        lim = float(np.nanpercentile(np.abs(diff), 98)) or 1.0
        heat = go.Heatmap(z=diff, x=lon, y=lat, zmid=0, zmin=-lim, zmax=lim,
                          colorscale="RdBu_r" if hi else "RdBu", customdata=cd, hovertemplate=hover,
                          colorbar=dict(title=f"{u}<br>beyond"))
        what = f"Most extreme member {'above' if hi else 'below'} the {word} (positive = beyond it)"
    title = (f"<b>{R.VARS[var]['name']}</b> · {model} · valid {when:%a %b %d %H}Z"
             f"<br><span style='font-size:12px'>{what}, ERA5 {years}</span>")
    half = 0.125 if grid == "fine" else 0.5
    box = (lon[0] - half, lon[-1] + half, lat[0] - half, lat[-1] + half)
    fig = go.Figure([heat, station_map.outline_trace(box)])
    fig.update_layout(title=title, height=560 if phone else 720, margin=dict(l=0, r=0, t=64, b=0),
                      plot_bgcolor="#f7fafc",
                      xaxis=dict(range=[box[0], box[1]], visible=False, constrain="domain"),
                      yaxis=dict(range=[box[2], box[3]], visible=False, constrain="domain",
                                 scaleanchor="x", scaleratio=1 / np.cos(np.radians((lat[0] + lat[-1]) / 2))))
    return fig


def _point_fig(var, groups, valid, rec, slots, i, j, hi, phone, label, scope="daily"):
    """Members at one grid point by valid time (one box per model), against the record and the
    percentile for each date. groups: [(name, [member, step] values, colour)]."""
    conv, u = DISPLAY[var][1], DISPLAY[var][0]
    lbl = [f"{t:%a %d %Hz}" for t in valid]
    fig = go.Figure()
    for name, series, color in groups:
        if series.shape[0] > 1:
            fig.add_trace(go.Box(y=conv(series.T.ravel()), x=np.repeat(lbl, series.shape[0]), name=name,
                                 boxpoints="all", jitter=0.4, pointpos=0, marker=dict(size=3, color=color),
                                 line=dict(color=color, width=1), fillcolor="rgba(160,174,192,0.12)",
                                 offsetgroup=name, legendgroup=name, hoverinfo="y+name"))
        else:
            fig.add_trace(go.Scatter(x=lbl, y=conv(series[0]), mode="lines+markers", name=name,
                                     line=dict(color=color, width=2)))
    if len(groups) > 1:
        fig.update_layout(boxmode="group")
    sc = scope.capitalize()
    for key, name, col, dash in (((("max", f"{sc} record high", "#e53e3e", "solid"), ("p99", "99th percentile", "#ed8936", "dash"))
                                 if hi else (("min", f"{sc} record low", "#3182ce", "solid"), ("p01", "1st percentile", "#63b3ed", "dash")))):
        vals = R.unpack(rec[key], var)[slots, i, j]
        txt = None
        if key in ("max", "min"):
            t = pd.to_datetime(rec[key + "_time"][slots, i, j].astype("int64"), unit="h")
            txt = [f"set {x:%b %d, %Y %HZ}" for x in t]
        fig.add_trace(go.Scatter(x=lbl, y=conv(vals), mode="lines", name=name, text=txt,
                                 line=dict(color=col, width=2.5, dash=dash, shape="hvh"),
                                 hovertemplate="%{y:.1f} " + u + ("<br>%{text}" if txt else "") + "<extra>" + name + "</extra>"))
    fig.update_layout(title=f"{label}: {R.VARS[var]['name']} members by valid time vs the {scope} record",
                      yaxis_title=f"{R.VARS[var]['name']} ({u})", height=380 if phone else 440,
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.18))
    return fig
