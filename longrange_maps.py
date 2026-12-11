"""EC46 weekly and SEAS5 monthly anomaly maps for the Seasonal Forecast mode.

The forecast job (longrange.py) writes the fields to gs://cawn2/longrange/:
  ec46.npz   Open-Meteo's EC46 weeks: sea-level pressure mean/anomaly (3 deg, North Pacific) and
             precipitation mean/anomaly/chance above normal (1 deg, West Coast). No EC46 500 hPa height
             is freely available, so sea-level pressure stands in for the pattern.
  seas5.npz  Copernicus SEAS5 ensemble mean, months 1-6: 500 hPa height anomaly (1 deg, North Pacific)
             and precipitation anomaly (1 deg, West Coast).
"""
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

BASE = os.environ.get("LONGRANGE_BASE", "https://storage.googleapis.com/cawn2/longrange/")
MM_PER_IN = 25.4
STEPS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 3, 4, 5, 10, 20]
CHANCE_LEVELS = np.array([0, 10, 20, 30, 40, 60, 70, 80, 90, 100], float)
PCT_LEVELS = np.array([10, 25, 50, 75, 90, 110, 150, 200, 300, 400], float)
WIDTH = 800


@st.cache_data(ttl=3 * 3600, show_spinner="Loading the long-range maps...")
def _load(name):
    if BASE.startswith(("http://", "https://")):
        r = requests.get(BASE + f"{name}.npz", timeout=60)
        r.raise_for_status()
        raw = r.content
    else:
        raw = (Path(BASE) / f"{name}.npz").read_bytes()
    # our own bucket; an earlier job version saved the week dates as object arrays
    with np.load(io.BytesIO(raw), allow_pickle=True) as z:
        return {k: (z[k].astype(str) if z[k].dtype == object else z[k]) for k in z.files}


def _levels(fields):
    """Symmetric shading edges with round ticks, sized to the fields' 98th percentile."""
    v = np.abs(np.concatenate([np.ravel(f) for f in fields]))
    lim = float(np.nanpercentile(v, 98)) if np.isfinite(v).any() else 1.0
    lim = lim or 1.0
    step = min(STEPS, key=lambda s: abs(lim / s - 6))
    k = max(4, int(np.ceil(lim / step)))
    k += k % 2
    return np.round(np.arange(-k * step, k * step + step / 2, step), 4)


@st.cache_data(show_spinner="Drawing the maps...", max_entries=24)
def _png(panels_key, panels, lat, lon, ncols, cbar, footer, levels, line_levels, line_fmt, cmap, tick_step):
    import scenario_map
    return scenario_map.panels_png(panels, lat, lon, ncols=ncols, colorbar_label=cbar, footer=footer,
                                   levels=levels, scale=1.0, line_levels=line_levels, line_fmt=line_fmt,
                                   cmap_name=cmap, tick_step=tick_step)


def _show(png, phone, name, key):
    import table_image
    if phone:
        st.image(png, use_container_width=True)
    else:
        st.image(png, width=WIDTH)
    table_image.download_button(st, "Save map (PNG)", data=png, file_name=name, mime="image/png", key=key)


def _pick(labels, key, phone):
    opts = ["All"] + labels
    return st.select_slider("Show", opts, value=labels[0] if labels else "All", key=key) if not phone \
        else st.selectbox("Show", opts, index=1 if labels else 0, key=key)


def _week_label(d):
    d = pd.Timestamp(str(d))
    e = d + pd.Timedelta(days=6)
    return f"{d:%b %d}-{e:%d}" if d.month == e.month else f"{d:%b %d}-{e:%b %d}"


def show_ec46(phone):
    try:
        d = _load("ec46")
    except Exception as exc:  # noqa: BLE001
        st.info(f"The EC46 maps are not in the bucket yet ({type(exc).__name__}). The forecast job writes them "
                "once its long-range step is deployed.")
        return
    fetched = str(d.get("precip_fetched", d.get("msl_fetched", "")))[:16]
    st.caption(f"ECMWF EC46 ensemble via Open-Meteo, weekly (Monday-Sunday) · updated {fetched} UTC. "
               "Anomalies are against the model's own re-forecast climate. Free EC46 data has no 500 mb "
               "height, so sea-level pressure shows the pattern.")
    c1, c2 = st.columns([1, 1.4]) if not phone else (st.container(), st.container())
    with c1:
        what = st.radio("Map", ["Sea-level pressure", "Precipitation"], horizontal=True, key="lr_ec_what")
    piece = "msl" if what == "Sea-level pressure" else "precip"
    if f"{piece}_weeks" not in d:
        st.info("This EC46 map has not been fetched yet; the job fetches one map per run.")
        return
    weeks = [str(w) for w in d[f"{piece}_weeks"]]
    first = d["msl_pressure_msl_anomaly"] if piece == "msl" else d["precip_precipitation_anomaly"]
    have = [k for k in range(len(weeks)) if np.isfinite(first[k]).any()]     # weeks past day 46 are empty
    if not have:
        st.info("No EC46 weeks with data yet.")
        return
    weeks = [weeks[k] for k in have]
    d = {**d, **{k: v[have] for k, v in d.items() if k.startswith(piece + "_") and v.ndim == 3}}
    lat, lon = d[f"{piece}_lat"].astype(float), d[f"{piece}_lon"].astype(float)
    if piece == "precip":
        with c2:
            shade = st.radio("Shading", ["Anomaly (in)", "% of normal", "Chance above normal"], horizontal=True,
                             key="lr_ec_pr_shade")
    labels = [_week_label(w) for w in weeks]
    pick = _pick(labels, "lr_ec_week", phone)
    idx = list(range(len(weeks))) if pick == "All" else [labels.index(pick)]

    if piece == "msl":
        mean, anom = d["msl_pressure_msl_mean"], d["msl_pressure_msl_anomaly"]
        lv = _levels([anom[i] for i in idx])
        panels = [dict(title=f"EC46 sea-level pressure, week of {labels[i]}", right="ensemble mean",
                       anom=anom[i], z=mean[i]) for i in idx]
        args = dict(cbar="Sea-level pressure anomaly (hPa)",
                    footer="Shading: anomaly vs the EC46 re-forecast climate. Lines: weekly mean (hPa).",
                    levels=lv, line_levels=np.arange(960, 1061, 4), line_fmt="%d", cmap="RdBu_r", tick_step=2)
    else:
        mean, anom = d["precip_precipitation_mean"], d["precip_precipitation_anomaly"]
        lines = np.array([1, 2, 4, 8], float)
        if shade == "Anomaly (in)":
            fields = [anom[i] / MM_PER_IN for i in idx]
            lv, ts, cb = _levels(fields), 2, "Precipitation anomaly (in per week)"
        elif shade == "% of normal":
            clim = mean - anom
            fields = [np.where(clim[i] > 0.5, 100 * mean[i] / np.where(clim[i] > 0.5, clim[i], np.nan), np.nan)
                      for i in idx]
            lv, ts, cb = PCT_LEVELS, 1, "Precipitation, % of normal (blank where normal is under 0.02 in)"
        else:
            fields = [d["precip_precipitation_anomaly_gt0"][i] for i in idx]
            lv, ts, cb = CHANCE_LEVELS, 1, "Chance of above-normal precipitation (% of members)"
        panels = [dict(title=f"EC46 precipitation, week of {labels[i]}", right=shade.split(" (")[0],
                       anom=f, z=mean[i] / MM_PER_IN) for f, i in zip(fields, idx)]
        args = dict(cbar=cb, footer="Lines: weekly mean total (1, 2, 4, 8 in).", levels=lv,
                    line_levels=lines, line_fmt="%g", cmap="BrBG", tick_step=ts)
    png = _png((piece, pick, what, panels[0]["right"], fetched), panels, lat, lon, 3 if len(panels) > 1 else 1,
               args["cbar"], args["footer"], args["levels"], args["line_levels"], args["line_fmt"],
               args["cmap"], args["tick_step"])
    _show(png, phone, f"ec46_{piece}_{'all' if pick == 'All' else weeks[idx[0]]}.png", "lr_ec_png")


def show_seas5(phone):
    try:
        d = _load("seas5")
    except Exception as exc:  # noqa: BLE001
        st.info(f"The SEAS5 maps are not in the bucket yet ({type(exc).__name__}). The forecast job writes them "
                "once its long-range step is deployed with a CDS key.")
        return
    start = pd.Timestamp(str(d["start"]))
    st.caption(f"ECMWF SEAS5 (system {d['system']}) ensemble mean via Copernicus, started {start:%B %Y}. "
               "Anomalies are against the model's 1993-2016 re-forecast climate. Skill past the first month "
               "is low; read the maps as a tilt in the odds.")
    what = st.radio("Map", ["500 mb height", "Precipitation"], horizontal=True, key="lr_s5_what")
    months = [pd.Timestamp(str(m) + "-01") for m in d["months"]]
    labels = [f"{m:%b %Y}" for m in months]
    pick = _pick(labels, "lr_s5_month", phone)
    idx = list(range(len(months))) if pick == "All" else [labels.index(pick)]
    if what == "500 mb height":
        lat, lon = d["z_lat"].astype(float), d["z_lon"].astype(float)
        anom = d["z500_anom_m"] / 10.0
        lv = _levels([anom[i] for i in idx])
        lines = np.array([x for x in np.arange(-30, 31, 3) if x != 0], float)
        panels = [dict(title=f"SEAS5 500 mb height, {labels[i]}", right="ensemble mean", anom=anom[i],
                       z=anom[i]) for i in idx]
        args = ("500 mb height anomaly (dam)",
                "Shading and lines: anomaly vs the SEAS5 re-forecast climate (lines every 3 dam, dashed below normal).",
                lv, lines, "%d", "RdBu_r", 2)
    else:
        lat, lon = d["pr_lat"].astype(float), d["pr_lon"].astype(float)
        anom = d["pr_anom_mm"] / MM_PER_IN
        lv = _levels([anom[i] for i in idx])
        lines = np.array([x for x in np.arange(-10, 10.1, 1) if x != 0], float)
        panels = [dict(title=f"SEAS5 precipitation, {labels[i]}", right="ensemble mean", anom=anom[i],
                       z=anom[i]) for i in idx]
        args = ("Precipitation anomaly (in for the month)",
                "Shading and lines: anomaly vs the SEAS5 re-forecast climate (lines every inch).",
                lv, lines, "%g", "BrBG", 2)
    png = _png((what, pick, str(d["start"])), panels, lat, lon, 3 if len(panels) > 1 else 1, *args)
    _show(png, phone, f"seas5_{'z500' if what.startswith('500') else 'precip'}_{start:%Y%m}_"
                      f"{'all' if pick == 'All' else months[idx[0]].strftime('%Y%m')}.png", "lr_s5_png")


def show(phone=False):
    st.subheader("Anomaly maps")
    t1, t2 = st.tabs(["EC46 · weekly", "SEAS5 · monthly"])
    with t1:
        show_ec46(phone)
    with t2:
        show_seas5(phone)
