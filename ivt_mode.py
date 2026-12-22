"""
ivt_mode.py - the "IVT forecast" mode: vapor transport from EPS, AIFS-ENS, WN2 and their blend.

At a place: mean, median and the 10th-90th percentile range by time, the share of members in each
level of the atmospheric river (AR) scale, and how that share changed from run to run. On a map: the
same statistics, or the chance of passing a threshold, at one valid time.

Files come from the forecast job's ivt.py (gs://cawn2/records/ivt/, layout described there). The blend
gives each ensemble the same total weight whatever its member count, like the other forecast modes.

AR scale (Ralph et al. 2019, BAMS): an event is a stretch of IVT >= 250 kg/m/s. Its peak sets a first
category (250 / 500 / 750 / 1000 / 1250 -> 1 to 5); under 24 h drops it one, over 48 h raises it one.
"""

import importlib
import io
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import records_defs as R
import records_mode
import table_image

# a running app can hold modules from before an update; reload them if they do not know IVT yet
if "ivt" not in R.VARS:
    importlib.reload(R)
if "ivt" not in records_mode.DISPLAY:
    importlib.reload(records_mode)

MODELS = {"eps": "EPS", "aifs-ens": "AIFS-ENS", "wn2": "WN2"}
COLORS = {"eps": "#2a9d8f", "aifs-ens": "#ed8936", "wn2": "#9f7aea", "blend": "#3b82f6"}
TZ = "America/Los_Angeles"
STEP_H = 6
AR_THRESHOLDS = (250, 500, 750, 1000, 1250)
# rank -1 .. 5
LEVELS = ["No AR", "Below AR 1", "AR 1", "AR 2", "AR 3", "AR 4", "AR 5"]
LEVEL_COLORS = ["#d5dae1", "#a3acb9", "#4a90d9", "#43a85c", "#f2c230", "#ee7d2b", "#cf2e2e"]
LEVEL_TEXT = ["#222", "#222", "#fff", "#fff", "#222", "#222", "#fff"]
VIEWS = [v for v, d in R.VIEWS.items() if d[4] == "fine"]
MAP_LEVELS = [250, 300, 400, 500, 600, 750, 1000, 1250, 1500]
MAP_COLORS = ["#fff4b8", "#ffe07a", "#fdbb4f", "#f8913c", "#ec5f34", "#cf2e3c", "#96206a", "#5c1a86"]
CHANCE_LEVELS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
STATS = ["Mean", "Median", "10th percentile", "90th percentile"]
CHANCES = {f"Chance of {t}+": t for t in (250, 500, 750, 1000)}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@st.cache_data(ttl=900, show_spinner=False)
def _latest(model, refresh=0):
    try:
        return json.loads(records_mode._get(f"ivt/{model}/latest.json"))
    except Exception:  # noqa: BLE001 - nothing published for this model yet
        return None


@st.cache_data(ttl=6 * 3600, show_spinner="Loading the IVT forecasts...", max_entries=6)
def _points(run_dir, stamp):
    return records_mode._npz(records_mode._get(run_dir[len("records/"):] + "/points.npz"))


@st.cache_data(ttl=6 * 3600, show_spinner="Loading the map...", max_entries=24)
def _step(run_dir, lead, stamp):
    return records_mode._npz(records_mode._get(run_dir[len("records/"):] + f"/step_{lead:03d}.npz"))


@st.cache_data(ttl=600, show_spinner=False, max_entries=20)
def _trend(slug, refresh=0):
    return records_mode._npz(records_mode._get(f"ivt/trend/{slug}.npz"))


def _init_hour(meta):
    return int(pd.Timestamp(meta["init_utc"]).tz_localize(None).to_datetime64().astype("datetime64[h]").astype("int64"))


def _local(hours):
    """UTC hours since 1970 -> naive Pacific times."""
    t = pd.DatetimeIndex(np.asarray(hours, "int64").astype("datetime64[h]").astype("datetime64[ns]"))
    return t.tz_localize("UTC").tz_convert(TZ).tz_localize(None)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def member_weights(counts):
    """One weight per member, each model's members adding up to the same share. Sums to 1."""
    return np.concatenate([np.full(n, 1.0 / (len(counts) * n)) for n in counts])


def stats(x, w, qs=(10, 50, 90)):
    """Weighted mean and percentiles over axis 0. Equal weights give numpy's usual percentiles."""
    x = np.asarray(x, float)
    mean = np.tensordot(w, x, axes=1)
    if np.allclose(w, w[0]):
        return mean, list(np.percentile(x, qs, axis=0))
    order = np.argsort(x, axis=0)
    xs = np.take_along_axis(x, order, axis=0)
    ws = w[order]
    c = np.cumsum(ws, axis=0) - 0.5 * ws                     # each member's place in 0..1
    out = []
    for q in qs:
        hi = np.clip((c < q / 100.0).sum(axis=0), 1, len(x) - 1)[None]
        c0, c1 = np.take_along_axis(c, hi - 1, 0)[0], np.take_along_axis(c, hi, 0)[0]
        x0, x1 = np.take_along_axis(xs, hi - 1, 0)[0], np.take_along_axis(xs, hi, 0)[0]
        out.append(x0 + (x1 - x0) * np.clip((q / 100.0 - c0) / (c1 - c0), 0, 1))
    return mean, out


def ar_rank(peak, dur):
    """AR scale rank of one AR: 0-5, or -1 under 250 kg/m/s."""
    if peak < AR_THRESHOLDS[0]:
        return -1
    return min(int(np.searchsorted(AR_THRESHOLDS, peak, side="right")) + int(dur > 48) - int(dur < 24), 5)


def strongest(x, hours, w0, w1):
    """Each member's strongest AR peaking in the window: [member, (peak IVT, hours)], zeros for no AR."""
    out = np.zeros((len(x), 2))
    for m, row in enumerate(x):
        ev = [e for e in ar_events(row) if w0 <= hours[e[2]] <= w1]
        if ev:
            out[m] = max(ev, key=lambda e: (e[5], e[3]))[3:5]
    return out


def ar_events(row):
    """The ARs in one series: [(first step, end step, peak step, peak IVT, hours, rank)], rank 0-5."""
    row = np.asarray(row, float)
    on = np.concatenate([[False], row >= AR_THRESHOLDS[0], [False]])
    edges = np.flatnonzero(on[1:] != on[:-1])
    out = []
    for a, b in zip(edges[::2], edges[1::2]):                # steps a .. b-1
        k = a + int(np.argmax(row[a:b]))
        dur = int(b - a) * STEP_H
        out.append((int(a), int(b), k, float(row[k]), dur, ar_rank(row[k], dur)))
    return out


def ar_ranks(x, hours, w0, w1):
    """Each member's highest AR scale rank among events peaking from hour w0 to w1 (inclusive).

    x [member, step] kg/m/s every STEP_H hours at `hours`. -1: never reaches 250; 0: AR conditions too
    weak and short for AR 1; 1-5: the AR scale. An event keeps its whole length even where it runs
    outside the window; one cut off by the start or end of the forecast counts only what is seen."""
    return np.array([max([e[5] for e in ar_events(row) if w0 <= hours[e[2]] <= w1], default=-1) for row in x])


def step_levels(x):
    """[member, step] AR level of the AR each member is in at each step; 0 outside an AR."""
    out = np.zeros(np.shape(x))
    for m, row in enumerate(x):
        for a, b, _, _, _, rank in ar_events(row):
            out[m, a:b] = rank
    return out


def nearest_level(v):
    """A mean level -> the closest whole one (halves go up)."""
    return int(np.floor(v + 0.5))


@st.cache_data(show_spinner=False, max_entries=60)
def place_levels(stamps, places, w0, w1, _pts):
    """{place: mean over members of the highest AR level reached in the window}. Each model counts equally."""
    out = {}
    for name, la, lo in places:
        per = []
        for m, _ in stamps:
            p = _pts[m]
            i, j = int(np.argmin(np.abs(p["lat"] - la))), int(np.argmin(np.abs(p["lon"] - lo)))
            per.append(np.maximum(ar_ranks(p["data"][:, :, i, j], p["valid_hours"], w0, w1), 0).mean())
        out[name] = float(np.mean(per))
    return out


def level_shares(ranks):
    """% of members in each of LEVELS."""
    return 100.0 * np.bincount(np.asarray(ranks) + 1, minlength=7) / max(1, len(ranks))


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _config(name):
    return {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2, "filename": name}}


def _slug(name):
    import forecast
    return forecast.trend_slug(name)


def plume_fig(place, label, key, t, x, w, model_means, members, phone):
    mean, (p10, p50, p90) = stats(x, w)
    c = COLORS[key]
    rgb = ",".join(str(int(c[i:i + 2], 16)) for i in (1, 3, 5))
    fig = go.Figure()
    if members:
        xs = np.concatenate([np.append(t.values, np.datetime64("NaT")) for _ in x])
        ys = np.concatenate([np.append(r, np.nan) for r in x])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Members", hoverinfo="skip",
                                 line=dict(color="rgba(140,150,165,0.35)", width=0.8)))
    fig.add_trace(go.Scatter(x=t, y=p90, mode="lines", line=dict(width=0), showlegend=False, name="90th",
                             hovertemplate="%{y:.0f}<extra>90th percentile</extra>"))
    fig.add_trace(go.Scatter(x=t, y=p10, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=f"rgba({rgb},0.25)", name="10th-90th percentile",
                             hovertemplate="%{y:.0f}<extra>10th percentile</extra>"))
    for name, (col, m) in model_means.items():
        fig.add_trace(go.Scatter(x=t, y=m, mode="lines", name=f"{name} mean", line=dict(color=col, width=1.4, dash="dot"),
                                 hovertemplate="%{y:.0f}<extra>" + name + " mean</extra>"))
    fig.add_trace(go.Scatter(x=t, y=p50, mode="lines", name="Median", line=dict(color=c, width=2, dash="dash"),
                             hovertemplate="%{y:.0f}<extra>Median</extra>"))
    fig.add_trace(go.Scatter(x=t, y=mean, mode="lines", name="Mean", line=dict(color=c, width=3),
                             hovertemplate="%{y:.0f}<extra>Mean</extra>"))
    top = max(600.0, float(np.max(x if members else p90)) * 1.08)
    for th in AR_THRESHOLDS:
        if th < top:
            fig.add_hline(y=th, line=dict(color="rgba(140,150,165,0.55)", width=1, dash="dot"),
                          annotation_text=str(th), annotation_position="top left", annotation_font_size=10)
    fig.update_layout(title=dict(text=f"{place}: IVT forecast, {label}", font_size=13 if phone else 16),
                      height=400 if phone else 460, hovermode="x unified", margin=dict(l=10, r=10, t=45, b=10),
                      yaxis=dict(title="IVT (kg/m/s)", range=[0, top]),
                      legend=dict(orientation="h", y=-0.12, yanchor="top"))
    fig.update_xaxes(tickformat="%-m/%-d" if phone else "%a %b %-d", dtick=2 * 86400000 if phone else 86400000,
                     hoverformat="%a %b %-d, %-I %p Pacific")
    return fig


def _bars(names, shares, title, horizontal, phone):
    """Stacked bars of the AR levels: one bar per name. shares: [bar, level] in %."""
    fig = go.Figure()
    for k, lev in enumerate(LEVELS):
        v = shares[:, k]
        txt = [f"{a:.0f}" if a >= (7 if horizontal else 6) else "" for a in v]
        kw = dict(x=v, y=names, orientation="h") if horizontal else dict(x=names, y=v)
        fig.add_trace(go.Bar(**kw, name=lev, marker=dict(color=LEVEL_COLORS[k], line=dict(width=0)), text=txt,
                             textposition="inside", insidetextanchor="middle", textangle=0,
                             textfont=dict(color=LEVEL_TEXT[k], size=11 if phone else 13),
                             hovertemplate="%{" + ("y" if horizontal else "x") + "}: %{" +
                                           ("x" if horizontal else "y") + ":.0f}%<extra>" + lev + "</extra>"))
    pct = dict(title="% of members", range=[0, 100])
    cat = dict(type="category", autorange="reversed") if horizontal else dict(type="category")
    fig.update_layout(barmode="stack", title=dict(text=title, font_size=12 if phone else 16), bargap=0.25,
                      height=(110 + 48 * len(names)) if horizontal else (460 if phone else 420),
                      xaxis=pct if horizontal else cat, yaxis=cat if horizontal else pct,
                      margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.45 if horizontal else -0.42 if phone else -0.12,
                                  yanchor="top", traceorder="normal"))
    if phone and not horizontal:
        fig.update_xaxes(tickangle=-90)
    return fig


def matrix_fig(place, label, span, best, typical, mean_events, phone):
    """The AR scale grid (hours by peak IVT): a dot per member's strongest AR (`best`, from strongest()),
    the typical member (median peak, median hours), and a faint letter per AR in the mean IVT."""
    pts = [(p, d, ar_rank(p, d)) for p, d in best.tolist() if p > 0]
    allp = [(p, d) for p, d, _ in pts] + [(e[3], e[4]) for _, e in mean_events]
    xmax = max([72] + [d + 6 for _, d in allp])
    ymax = max([1500] + [np.ceil((p + 50) / 250) * 250 for p, _ in allp])
    fig = go.Figure()
    line = dict(color="#222", width=1)
    fig.add_shape(type="rect", x0=0, x1=xmax, y0=0, y1=250, fillcolor="#f4f5f7", line=line, layer="below")
    ys = [*AR_THRESHOLDS, ymax]
    for n in range(5):
        for x0, x1, adj in ((0, 24, -1), (24, 48, 0), (48, xmax, 1)):
            lev = min(n + 1 + adj, 5)
            fig.add_shape(type="rect", x0=x0, x1=x1, y0=ys[n], y1=ys[n + 1], fillcolor=LEVEL_COLORS[lev + 1],
                          line=line, layer="below")
            fig.add_annotation(x=x1, y=ys[n + 1], text=f"AR {lev}" if lev else "Below AR 1", showarrow=False,
                               xanchor="right", yanchor="top", font=dict(size=10, color=LEVEL_TEXT[lev + 1]))

    def nudge(d, amount):                                    # keep 24 h and 48 h inside the box they belong to
        return d + abs(amount) + 0.4 if d == 24 else d - abs(amount) - 0.4 if d == 48 else d + amount
    if pts:
        jit = np.random.default_rng(0).uniform(-2, 2, len(pts))
        fig.add_trace(go.Scatter(
            x=[nudge(d, q) for (_, d, _), q in zip(pts, jit)], y=[p for p, _, _ in pts], mode="markers", name="Members",
            marker=dict(size=6, color="rgba(20,24,31,0.55)", line=dict(color="rgba(255,255,255,0.6)", width=0.6)),
            customdata=[(d, LEVELS[k + 1]) for _, d, k in pts],
            hovertemplate="%{y:.0f} kg/m/s, %{customdata[0]} h: %{customdata[1]}<extra>One member</extra>"))
    if mean_events:
        fig.add_trace(go.Scatter(
            x=[nudge(e[4], 0.8 if e[4] in (24, 48) else 0) for _, e in mean_events], y=[e[3] for _, e in mean_events],
            mode="markers+text", text=[n for n, _ in mean_events], name="Mean IVT",
            textfont=dict(size=11, color="rgba(17,17,17,0.75)"),
            marker=dict(size=18, color="rgba(255,255,255,0.45)", line=dict(color="rgba(17,17,17,0.5)", width=1)),
            customdata=[(e[4], LEVELS[e[5] + 1]) for _, e in mean_events],
            hovertemplate="%{y:.0f} kg/m/s, %{customdata[0]} h: %{customdata[1]}<extra>Mean IVT</extra>"))
        for _, e in mean_events:
            fig.add_annotation(x=e[4], y=e[3], text="Mean IVT", showarrow=False, yshift=-17, opacity=0.75,
                               font=dict(size=10, color="#111"), bgcolor="rgba(255,255,255,0.55)", borderpad=1)
    tp, td = typical
    if tp > 0:
        tx = nudge(td, 0.8 if td in (24, 48) else 0)
        fig.add_trace(go.Scatter(
            x=[tx], y=[tp], mode="markers", name="Typical member", cliponaxis=False,
            marker=dict(size=19, symbol="diamond", color="#fff", line=dict(color="#111", width=2.5)),
            customdata=[(td, LEVELS[ar_rank(tp, td) + 1])],
            hovertemplate="%{y:.0f} kg/m/s, %{customdata[0]:.0f} h: %{customdata[1]}<extra>Typical member</extra>"))
        fig.add_annotation(x=tx, y=tp, text="<b>Typical member</b>", showarrow=False, yshift=22,
                           xanchor="left" if tx < 0.15 * xmax else "right" if tx > 0.85 * xmax else "center",
                           font=dict(size=12, color="#111"), bgcolor="rgba(255,255,255,0.88)", borderpad=2)
    fig.update_layout(title=dict(text=f"{place}: AR scale, {span}<br><sup>{label}</sup>", font_size=13 if phone else 16),
                      height=470 if phone else 560, margin=dict(l=10, r=10, t=60, b=10), showlegend=True,
                      legend=dict(orientation="h", y=-0.14, yanchor="top"))
    fig.update_xaxes(title="AR duration (hours)", range=[0, xmax], dtick=24, showgrid=False, zeroline=False)
    fig.update_yaxes(title="Peak IVT (kg/m/s)", range=[0, ymax], dtick=250, showgrid=False, zeroline=False)
    return fig


def level_fig(place, label, t, lev, share, mean_events, phone):
    """Mean AR level at each time as bars, coloured by the closest level."""
    fig = go.Figure()
    near = [nearest_level(v) for v in lev]
    for k in range(6):
        idx = [i for i, n in enumerate(near) if n == k]
        fig.add_trace(go.Bar(
            x=t[idx] if idx else [None], y=[lev[i] for i in idx] if idx else [None], width=STEP_H * 3600000 * 0.92,
            name=LEVELS[k + 1] if k else "Below 0.5", marker=dict(color=LEVEL_COLORS[k + 1], line=dict(width=0)),
            customdata=[share[i] for i in idx],
            hovertemplate="%{x|%a %b %-d, %-I %p}<br>Mean level %{y:.1f}<br>%{customdata:.0f}% of members in an AR"
                          "<extra></extra>"))
    top = max(2.0, float(np.max(lev)) + 0.6)
    for n, e in mean_events:
        fig.add_annotation(x=t[e[2]], y=lev[e[2]], text=n, showarrow=False, yshift=11, font_size=12, opacity=0.65)
    fig.update_layout(title=dict(text=f"{place}: mean AR level by time<br><sup>{label}</sup>",
                                 font_size=13 if phone else 16),
                      height=400 if phone else 560, barmode="overlay", margin=dict(l=10, r=10, t=60, b=10),
                      legend=dict(orientation="h", y=-0.14, yanchor="top", traceorder="normal"))
    fig.update_yaxes(title="Mean AR level", range=[0, min(top, 5.4)], dtick=1)
    fig.update_xaxes(tickformat="%-m/%-d", dtick=(2 if phone else 1) * 86400000)
    return fig


# ---------------------------------------------------------------------------
# Map
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Drawing the map...", max_entries=24)
def map_png(field, lat, lon, chance, title, right, footer, spot=None, dots=(), dots_note=""):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.figure import Figure

    import scenario_map as SM
    lev = CHANCE_LEVELS if chance else MAP_LEVELS
    if chance:
        from matplotlib import colormaps
        cols = [colormaps["YlGnBu"](0.08 + 0.92 * i / (len(lev) - 2)) for i in range(len(lev) - 1)]
    else:
        cols = MAP_COLORS
    cmap = ListedColormap(cols)
    cmap.set_over("#2b0a4d")
    ratio = float(SM.merc_x(lon[-1]) - SM.merc_x(lon[0])) / float(SM.merc_y(lat[-1]) - SM.merc_y(lat[0]))
    W, top, bottom = 7.6, 0.35, 1.5 if dots else 1.05
    cb_y = bottom - 0.39
    H = top + bottom + (W - 0.1) / ratio
    fig = Figure(figsize=(W, H), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.05 / W, bottom / H, (W - 0.1) / W, (W - 0.1) / ratio / H])
    a, la, lo = SM.upsample(field, lat, lon, 4)
    X, Y = np.meshgrid(SM.merc_x(lo), SM.merc_y(la))
    if chance:
        a = np.clip(a, 0, 100)
    cf = ax.contourf(X, Y, a, levels=lev, cmap=cmap, norm=BoundaryNorm(lev, cmap.N),
                     extend="neither" if chance else "max")
    for key, lw, col in (("states", 0.4, "#555"), ("countries", 0.7, "#222"), ("coast", 0.9, "#111")):
        p = SM._lines().get(key)
        if p is not None and len(p):
            ax.plot(SM.merc_x(p[:, 0]), SM.merc_y(p[:, 1]), lw=lw, color=col)
    import matplotlib.patheffects as pe
    size = 7.5 if lon[-1] - lon[0] < 20 else 5
    for name, la_, lo_, k, picked in sorted(dots, key=lambda d: d[4]):        # the selected place goes on top
        if not (lat[0] < la_ < lat[-1] and lon[0] < lo_ < lon[-1]):
            continue
        px, py = SM.merc_x(lo_), SM.merc_y(la_)
        if picked:
            ax.plot(px, py, "o", ms=size * 2 + 5, mfc="#111", mec="none", zorder=8)
            ax.plot(px, py, "o", ms=size * 2 + 2.5, mfc="white", mec="none", zorder=8)
            ax.plot(px, py, "o", ms=size * 2 - 2, mfc=LEVEL_COLORS[k + 1], mec="#111", mew=1.0, zorder=8)
            east = lo_ > lon[-1] - 0.25 * (lon[-1] - lon[0])
            ax.annotate(f"{name}: " + (f"AR {k}" if k else "below AR 1"), (px, py), xytext=(-12 if east else 12, 0),
                        textcoords="offset points", ha="right" if east else "left", va="center", fontsize=9.5,
                        fontweight="bold", color="#111", zorder=9,
                        path_effects=[pe.withStroke(linewidth=3, foreground="white")])
        else:
            ax.plot(px, py, "o", ms=size + 3, mfc="white", mec="none", zorder=5)       # stands out on any shading
            ax.plot(px, py, "o", ms=size, mfc=LEVEL_COLORS[k + 1], mec="#111", mew=0.9, zorder=6)
    if spot and not dots:
        ax.plot(SM.merc_x(spot[1]), SM.merc_y(spot[0]), "o", ms=5, mfc="white", mec="#111", mew=1.3)
    ax.set_xlim(float(SM.merc_x(lon[0])), float(SM.merc_x(lon[-1])))
    ax.set_ylim(float(SM.merc_y(lat[0])), float(SM.merc_y(lat[-1])))
    ax.set_xticks([])
    ax.set_yticks([])
    t = ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=5)
    r = ax.text(1.0, 1.012, right, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color="#444")
    SM._fit_header(ax, t, r)
    ax.text(0.995, 0.012, SM.SITE, transform=ax.transAxes, ha="right", va="bottom", fontsize=7, fontweight="bold",
            color="#777", bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.75))
    cb = fig.colorbar(cf, cax=fig.add_axes([0.14, cb_y / H, 0.72, 0.16 / H]), orientation="horizontal", ticks=lev)
    cb.ax.tick_params(labelsize=8, length=2)
    cb.set_label("% of members" if chance else "IVT (kg/m/s)", fontsize=9)
    if dots:
        from matplotlib.lines import Line2D
        fig.legend([Line2D([], [], ls="", marker="o", ms=7, mfc=LEVEL_COLORS[k + 1], mec="#111", mew=0.9)
                    for k in range(6)], ["Below AR 1 or none", *LEVELS[2:]], loc="center", bbox_to_anchor=(0.5, 0.40 / H), ncol=6,
                   frameon=False, fontsize=8, handletextpad=0.2, columnspacing=1.4)
        fig.text(0.5, 0.21 / H, dots_note, ha="center", va="bottom", fontsize=7.5, color="#555")
    fig.text(0.5, 0.05 / H, footer, ha="center", va="bottom", fontsize=7.5, color="#555")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, facecolor="white")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def render(refresh_button, presets, phone=False):
    st.header("IVT forecast")
    c, r = st.columns([4, 1])
    c.caption("Integrated vapor transport (IVT) is how much water vapor the wind is carrying overhead, the "
              "standard measure of an atmospheric river (AR). 250 kg/m/s is the usual minimum for an AR.")
    with r:
        refresh = refresh_button("ivt_update_btn")
    metas = {m: _latest(m, refresh) for m in MODELS}
    have = [m for m in MODELS if metas[m]]
    if not have:
        st.info("No IVT forecasts are in the bucket yet. The forecast job writes them once its IVT step is deployed.")
        return

    c1, c2 = st.columns([1, 1.6]) if not phone else (st.container(), st.container())
    names = [*presets, "Custom lat/lon"]
    place = c1.selectbox("Location", names, index=names.index("Sacramento") if "Sacramento" in names else 0,
                         key="ivt_place")
    pts = {m: _points(metas[m]["dir"], metas[m]["generated_utc"]) for m in have}
    plat, plon = (pts[have[0]][k].astype(float) for k in ("lat", "lon"))
    if place == "Custom lat/lon":
        a, b = c1.columns(2)
        la = a.number_input("Latitude", float(plat[0]), float(plat[-1]), 38.0, 0.05, key="ivt_lat")
        lo = b.number_input("Longitude", float(plon[0]), float(plon[-1]), -122.5, 0.05, key="ivt_lon")
        pname = f"{la:.2f}, {lo:.2f}"
    else:
        (la, lo), pname = presets[place], place
    choices = (["blend"] if len(have) > 1 else []) + have
    blend_name = "Blend (" + " + ".join(MODELS[m] for m in have) + ")"
    label_of = {"blend": blend_name, **MODELS}
    model = c2.radio("Forecast", choices, format_func=label_of.get, horizontal=not phone, key="ivt_model",
                     help="The blend gives each ensemble the same total weight, whatever its member count.")
    used = have if model == "blend" else [model]
    st.caption("Runs (members): " + ", ".join(
        f"{MODELS[m]} {pd.Timestamp(metas[m]['init_utc']):%b %d %H}Z ({metas[m]['members']})" for m in have)
        + ". Every 6 hours, out to 10 days. Times are Pacific."
        + ("" if len(have) == 3 else f" Not available yet: {', '.join(MODELS[m] for m in MODELS if m not in have)}."))

    i, j = int(np.argmin(np.abs(plat - la))), int(np.argmin(np.abs(plon - lo)))
    series = {m: pts[m]["data"][:, :, i, j].astype(float) for m in have}
    hours = {m: pts[m]["valid_hours"].astype("int64") for m in have}
    common = np.array(sorted(set.intersection(*[set(h.tolist()) for h in hours.values()])))
    if len(common) < 4:
        st.info("The ensembles' newest runs share too few times to compare. This clears up with the next run.")
        return
    on = {m: series[m][:, np.isin(hours[m], common)] for m in have}
    x = np.concatenate([on[m] for m in used])
    w = member_weights([len(on[m]) for m in used])

    # ---- by time ------------------------------------------------------------------
    members = st.checkbox("Show every member", key="ivt_members")
    means = {MODELS[m]: (COLORS[m], on[m].mean(axis=0)) for m in used} if model == "blend" else {}
    st.plotly_chart(plume_fig(pname, label_of[model], model, _local(common), x, w, means, members, phone),
                    use_container_width=True, config=_config(f"ivt_{_slug(pname)}"))
    st.caption("The mean and median are smoother than any real storm: members that disagree on timing flatten the "
               "peak. The 90th percentile and the AR scale below show the stronger outcomes better.")

    # ---- AR scale -------------------------------------------------------------------
    st.subheader("AR scale")
    days = sorted(set(_local(common).normalize()))
    d0, d1 = st.select_slider("Days to rate", options=days, value=(days[0], days[min(6, len(days) - 1)]),
                              format_func=lambda d: f"{d:%a %b} {d.day}", key="ivt_days",
                              help="Each member gets the highest AR level it reaches in these days. Narrow it "
                                   "around one storm to follow that storm.")
    loc = _local(common)
    sel = common[(loc >= d0) & (loc < d1 + pd.Timedelta(days=1))]
    w0, w1 = int(sel[0]), int(sel[-1])
    span = f"{d0:%b} {d0.day}" + ("" if d0 == d1 else f" to {d1:%b} {d1.day}")
    share = {m: level_shares(ar_ranks(series[m], hours[m], w0, w1)) for m in have}
    if len(have) > 1:
        share["blend"] = np.mean([share[m] for m in have], axis=0)
    rows = [m for m in ["blend", *have] if m in share]
    st.plotly_chart(_bars(["Blend" if m == "blend" else MODELS[m] for m in rows], np.array([share[m] for m in rows]),
                          f"{pname}: % of members in each AR level, {span}", True, phone),
                    use_container_width=True, config=_config(f"ar_scale_{_slug(pname)}"))
    s = share[model]
    k1, k2, k3, k4 = st.columns(4)
    for col, n in ((k1, 1), (k2, 2), (k3, 3), (k4, 4)):
        col.metric(f"AR {n} or higher", f"{s[n + 1:].sum():.0f}%")
    st.caption(f"The boxes are for {label_of[model]}.")

    t = _local(common)
    lev = np.tensordot(w, step_levels(x), axes=1)
    in_ar = 100.0 * np.tensordot(w, (x >= AR_THRESHOLDS[0]).astype(float), axes=1)
    mean_ev = [e for e in ar_events(np.tensordot(w, x, axes=1)) if w0 <= common[e[2]] <= w1]
    mean_ev = [(chr(65 + n), e) for n, e in enumerate(mean_ev)]
    g1, g2 = st.columns([1, 1.25]) if not phone else (st.container(), st.container())
    best = strongest(x, common, w0, w1)
    tp, td = (float(v) for v in stats(best, w)[1][1])                       # the blend's models count equally
    g1.plotly_chart(matrix_fig(pname, label_of[model], span, best, (tp, td), mean_ev, phone),
                    use_container_width=True, config=_config(f"ar_matrix_{_slug(pname)}"))
    g2.plotly_chart(level_fig(pname, label_of[model], t, lev, in_ar, mean_ev, phone),
                    use_container_width=True, config=_config(f"ar_by_time_{_slug(pname)}"))
    st.caption((f"**Typical member: {LEVELS[ar_rank(tp, td) + 1]}** (peak {tp:.0f} kg/m/s, {td:.0f} hours). "
                if tp > 0 else "**Typical member: No AR.** ") +
               "That is the median peak and median duration of the members' strongest ARs in the days you picked, "
               "with zero for members that have none. Small dots are the members. " +
               ("The faint letters rate the mean IVT instead, whose peak is flattened and duration stretched when "
                "members disagree on timing. " if mean_ev else "") +
               "In the chart by time, each member counts as the level of the AR it is in at that hour, and 0 when it "
               "is not in one, so its level can differ from the typical member's.")

    st.markdown("**AR scale trend**")
    _trend_section(place, pname, model, have, w0, w1, span, label_of[model], refresh, phone)

    # ---- map ---------------------------------------------------------------------
    st.subheader("Map")
    m1, m2 = st.columns(2) if not phone else (st.container(), st.container())
    view = m1.selectbox("Map area", VIEWS, index=len(VIEWS) - 1, key="ivt_view")
    what = m2.selectbox("Show", [*STATS, *CHANCES], key="ivt_stat",
                        help="Percentiles are worked out at each grid point on its own, so a percentile map is not "
                             "one possible storm.")
    show_dots = st.checkbox("AR level dots", value=True, key="ivt_dots",
                            help="Each forecast place, coloured by its mean AR level: the average over members of "
                                 "the highest level reached in the days picked above, rounded.")
    mc = np.array(sorted(set.intersection(*[set(hours[m].tolist()) for m in used])))
    peak = int(np.argmax(stats(x, w)[0])) if len(mc) == len(common) else 0
    h = st.select_slider("Valid time", options=mc.tolist(), value=int(mc[peak]), key=f"ivt_time_{model}",
                         format_func=lambda v: f"{_local([v])[0]:%a %b %-d, %-I %p}")
    steps = [_step(metas[m]["dir"], int(h - _init_hour(metas[m])), metas[m]["generated_utc"]) for m in used]
    la0, la1, lo0, lo1, _ = R.VIEWS[view]
    glat, glon = steps[0]["lat"].astype(float), steps[0]["lon"].astype(float)
    iy = np.nonzero((glat >= la0 - 1e-6) & (glat <= la1 + 1e-6))[0]
    ix = np.nonzero((glon >= lo0 - 1e-6) & (glon <= lo1 + 1e-6))[0]
    f = np.concatenate([d["data"][:, iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1] for d in steps]).astype("float32")
    mw = member_weights([len(d["data"]) for d in steps])
    if what in CHANCES:
        field = 100.0 * np.tensordot(mw, (f >= CHANCES[what]).astype("float32"), axes=1)
    else:
        mean, qs = stats(f, mw)
        field = dict(zip(STATS, [mean, qs[1], qs[0], qs[2]]))[what]
    when = _local([h])[0]
    title = f"IVT {what.lower()}, {when:%a %b %-d, %-I %p} Pacific" if what in STATS else \
        f"{what} IVT, {when:%a %b %-d, %-I %p} Pacific"
    dots = ()
    if show_dots:
        places = tuple((n, float(a), float(b)) for n, (a, b) in presets.items())
        if place not in presets:
            places += ((pname, float(la), float(lo)),)
        levels = place_levels(tuple((m, metas[m]["generated_utc"]) for m in used), places, w0, w1, pts)
        dots = tuple((n, a, b, nearest_level(levels[n]), n == pname) for n, a, b in places)
    png = map_png(field, glat[iy], glon[ix], what in CHANCES, title, "Blend" if model == "blend" else MODELS[model],
                  "Runs: " + ", ".join(f"{MODELS[m]} {pd.Timestamp(metas[m]['init_utc']):%b %d %H}Z" for m in used),
                  spot=(la, lo), dots=dots,
                  dots_note=f"Dots: mean AR level for {span} (not only the time on the map)")
    if phone:
        st.image(png, use_container_width=True)
    else:
        st.image(png, width=800)
    table_image.download_button(st, "Save map (PNG)", data=png, mime="image/png", key="ivt_map_png",
                                file_name=f"ivt_{model}_{_slug(what)}_{when:%Y%m%d%H}.png")

    with st.expander("How this works"):
        st.markdown(
            "- **IVT** is worked out for every member from humidity and wind on 8 pressure levels (1000-300 mb), "
            "leaving out levels below the ground.\n"
            "- **AR scale**: an AR lasts as long as IVT stays at 250 or more. Its peak gives a first level: 250 is "
            "AR 1, 500 is AR 2, 750 is AR 3, 1,000 is AR 4 and 1,250 is AR 5. Under 24 hours lowers it by one, and "
            "over 48 hours raises it by one. *Below AR 1* is a weak AR under 24 hours.\n"
            "- **Mean AR level** (map dots and the chart by time) averages the members' levels, with *Below AR 1* and "
            "no AR as 0. Dots are rounded to the closest level.\n"
            "- **Typical member** takes the median peak and the median duration separately, so it is not one actual "
            "member. If you picked days with more than one AR, only each member's strongest counts.\n"
            "- **6-hour steps** can miss a short peak, and durations are rounded to 6 hours, so a member near a "
            "cutoff can land one level off. The published scale uses 3-hour averages.\n"
            "- **An AR already under way** when a run starts, or still going when it ends at day 10, looks shorter "
            "than it is.\n"
            "- **The scale is about vapor, not rain.** Rain also depends on the wind hitting the mountains squarely.")


def _trend_section(place, pname, model, have, w0, w1, span, label, refresh, phone):
    if place == "Custom lat/lon":
        st.info("Run history is saved for the preset places only.")
        return
    try:
        hist = _trend(_slug(place), refresh)
    except Exception as exc:  # noqa: BLE001
        st.info(f"No run history for {place} yet ({type(exc).__name__}).")
        return
    used = have if model == "blend" else [model]
    runs = {}                                                 # model -> {init Timestamp: shares}
    saved = set()
    for m in used:
        runs[m] = {}
        for k in (k for k in hist if k.startswith(m + "__")):
            init = pd.to_datetime(k.split("__")[1], format="%Y%m%d%H")
            saved.add(init)
            h0 = int(init.to_datetime64().astype("datetime64[h]").astype("int64"))
            d = hist[k]
            hrs = h0 + STEP_H * np.arange(1, d.shape[1] + 1)
            if hrs[0] <= w0 and hrs[-1] >= w1:
                runs[m][init] = level_shares(ar_ranks(d, hrs, w0, w1))
    inits = sorted(set.intersection(*[set(v) for v in runs.values()]))
    if not inits:
        st.info("No saved run covers all of these days yet" + (" in every ensemble" if len(used) > 1 else "") + ".")
        return
    shares = np.array([np.mean([runs[m][t] for m in used], axis=0) for t in inits])
    st.plotly_chart(_bars([f"{t:%b %d %H}Z" for t in inits], shares,
                          f"{pname}: AR level by run, {span}, {'blend' if model == 'blend' else label}", False, phone),
                    use_container_width=True, config=_config(f"ar_trend_{_slug(pname)}"))
    tab = pd.DataFrame({"Run": [f"{t:%b %d %H}Z" for t in inits],
                        **{f"AR {n}{'+' if n < 5 else ''} (%)": np.round(shares[:, n + 1:].sum(axis=1)).astype(int) for n in (1, 2, 3, 4, 5)}})
    table_image.show_table(st, tab.iloc[::-1], use_container_width=True, hide_index=True,
                           title=f"{pname}: chance of each AR level or higher, {span}")
    st.caption(f"Every run is rated on the same days ({span}). {len(inits)} of {len(saved)} saved runs cover all of "
               "them" + (" in every ensemble" if len(used) > 1 else "") + "; a run reaches 10 days, so the further "
               "ahead the days, the fewer runs do. The newest 10 runs (00Z and 12Z) are kept, about 5 days.")
