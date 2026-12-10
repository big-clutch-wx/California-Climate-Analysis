"""
filled_map.py - a filled map of California from station values: % of normal or inches.

Station values are spread onto a 0.02 degree grid by inverse-distance weighting of the 8 nearest
stations (on the log of the ratio for % of normal, so 50% and 200% pull equally; on the square root
for inches), lightly smoothed, and drawn only over California's land (assets/ca_mask.npz, from
build_ca_mask.py). Stepped colours, coast/state lines and labelled cities, as a PNG.
"""

import functools
import io
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

PCT_LEVELS = [10, 25, 50, 75, 100, 150, 200, 300, 400, 500, 600]
# % of normal scales by period length (same 10 colours, 100% always the 5th edge): a day can be 500% of
# normal, a whole water year rarely leaves 50-200%, so longer periods get finer steps near 100%.
PCT_SCALES = [   # (up to this many days, edges)
    (10, PCT_LEVELS),
    (45, [10, 25, 50, 75, 100, 125, 150, 200, 250, 300, 400]),
    (150, [25, 40, 55, 75, 100, 125, 150, 175, 200, 250, 300]),
    (10 ** 6, [40, 55, 70, 85, 100, 115, 130, 150, 175, 200, 250]),
]


def pct_levels(values, days=None, q=95):
    """The % of normal scale for a period of `days` days, widened (toward the short-period scales) when
    more than the outer 5% of stations on either side fall off its ends. Without `days` (averages over
    many periods, like the composites in Oscillations and Seasonal analogs), the finest scale that holds
    the middle 90% of the stations."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return PCT_LEVELS
    lo, hi = np.percentile(v, 100 - q), np.percentile(v, q)
    i = len(PCT_SCALES) - 1 if days is None else next(k for k, (d, _) in enumerate(PCT_SCALES) if days <= d)
    while i > 0 and (PCT_SCALES[i][1][-1] < hi or PCT_SCALES[i][1][0] > lo):
        i -= 1
    return PCT_SCALES[i][1]
PCT_COLORS = ["#8a4b0c", "#b97a2a", "#dcc07e", "#f3e7c6", "#b6e0a6", "#4caf5b", "#2d8fc1",
              "#2b4fa6", "#6a50b0", "#4a1f8c"]
PCT_UNDER, PCT_OVER = "#6b3606", "#2e0f63"

IN_LEVELS = [0.01, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 10]
# Inch scales from small to large, all with the same 12 colours; the map picks the smallest that holds
# nearly all of its stations (see inch_levels), so a dry day and a whole water year both use the range.
IN_SCALES = [
    [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1, 1.5, 2],
    [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5],
    IN_LEVELS,
    [0.01, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10, 15, 20],
    [0.01, 0.5, 1, 2, 3, 4, 6, 8, 10, 15, 20, 30, 40],
    [0.01, 1, 2, 4, 6, 8, 10, 15, 20, 30, 40, 60, 80],
    [0.01, 2, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120],
    [0.01, 5, 10, 20, 30, 40, 50, 60, 80, 100, 120, 160, 200],
]


def inch_levels(values, q=97):
    """The smallest inch scale whose top holds the q-th percentile of the station totals."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    top = float(np.percentile(v, q)) if len(v) else 0.0
    return next((sc for sc in IN_SCALES if sc[-1] >= top), IN_SCALES[-1])
IN_COLORS = ["#d9f0d3", "#a6dba0", "#5aae61", "#1b7837", "#9ecae1", "#4292c6", "#2166ac",
             "#08306b", "#807dba", "#6a51a3", "#c51b7d", "#8e0152"]
IN_OVER = "#49006a"

DESKTOP_WIDTH = 680                     # px on the page; the PNG download keeps full resolution

CITIES = {
    "Eureka": (40.80, -124.16), "Redding": (40.59, -122.39), "Chico": (39.73, -121.84),
    "Tahoe City": (39.17, -120.14), "Sacramento": (38.58, -121.49),
    "San Francisco": (37.77, -122.42), "Monterey": (36.60, -121.89), "Fresno": (36.74, -119.79),
    "Bishop": (37.36, -118.40), "Bakersfield": (35.37, -119.02), "San Luis Obispo": (35.28, -120.66),
    "Santa Barbara": (34.42, -119.70), "Los Angeles": (34.05, -118.24), "Barstow": (34.90, -117.02),
    "San Diego": (32.72, -117.16), "Crescent City": (41.76, -124.20), "Palm Springs": (33.83, -116.55),
    "Sonora": (37.98, -120.38), "Ukiah": (39.15, -123.21), "Susanville": (40.42, -120.65),
    "Alturas": (41.49, -120.54), "Death Valley": (36.46, -116.87), "Needles": (34.85, -114.61),
}
# The station each label reads, in order of preference (the first one in the map's data wins); with
# none of them in the data the label reads the filled map at the city instead.
CITY_STATIONS = {
    "Eureka": ["EUREKA WFO WOODLEY ISLAND", "EUREKA", "ARCATA EUREKA AP"],
    "Redding": ["REDDING FIRE STN 4", "REDDING AP", "REDDING FIRE STN 2", "REDDING CDF"],
    "Chico": ["CHICO UNIVERSITY FARM"],
    "Tahoe City": ["TAHOE CITY", "TAHOE CITY CROSS"],
    "Sacramento": ["SACRAMENTO 5 ESE", "SACRAMENTO AP ASOS", "SACRAMENTO METROPOLITAN AP"],
    "San Francisco": ["SAN FRANCISCO DOWNTOWN", "SAN FRANCISCO INTERNATIONAL AP"],
    "Monterey": ["MONTEREY", "MONTEREY WFO", "MONTEREY PENINSUL AP"],
    "Fresno": ["FRESNO YOSEMITE INT'L", "FRESNO"],
    "Bishop": ["BISHOP AIRPORT", "BISHOP"],
    "Bakersfield": ["BAKERSFIELD AP"],
    "San Luis Obispo": ["SAN LUIS OBISPO POLY", "SAN LUIS OBISPO MCCHESNEY FIELD"],
    "Santa Barbara": ["SANTA BARBARA", "SANTA BARBARA MUNI AP"],
    "Los Angeles": ["LOS ANGELES DOWNTOWN", "LOS ANGELES INTL AP"],
    "Barstow": ["BARSTOW-DAGGETT AIRPORT", "BARSTOW"],
    "San Diego": ["SAN DIEGO INTERNATIONAL AP"],
    "Crescent City": ["CRESCENT CITY 3 NNW", "CRESCENT CITY MCNAMARA AP"],
    "Palm Springs": ["PALM SPRINGS", "PALM SPRINGS ASOS"],
    "Sonora": ["SONORA", "SONORA 0.4 W"],
    "Ukiah": ["UKIAH", "UKIAH MUNICIPAL AP"],
    "Susanville": ["SUSANVILLE 2SW", "SUSANVILLE", "SUSANVILLE STATE RNG"],
    "Alturas": ["ALTURAS", "ALTURAS MUNICIPAL AP"],
    "Death Valley": ["DEATH VALLEY NATIONAL PARK", "DEATH VALLEY"],
    "Needles": ["NEEDLES AIRPORT", "NEEDLES 2ND ORDER"],
}


@functools.lru_cache(maxsize=1)
def _city_station_points():
    """{city: [(lat, lon), ...]} for the CITY_STATIONS names, from stations_meta.jsonl (empty if missing)."""
    import json
    by_name = {}
    try:
        with open("stations_meta.jsonl") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    if d.get("lat") is not None:
                        by_name.setdefault(d["name"].upper(), []).append((float(d["lat"]), float(d["lon"])))
    except OSError:
        return {}
    return {c: [p for n in names for p in by_name.get(n, [])] for c, names in CITY_STATIONS.items()}


def city_value(city, slat, slon, values):
    """(value, lat, lon) of the city's preferred station if it is among the map's stations, else None."""
    pts = _city_station_points().get(city, [])
    for la, lo in pts:
        hit = np.nonzero((np.abs(slat - la) < 1e-4) & (np.abs(slon - lo) < 1e-4) & np.isfinite(values))[0]
        if len(hit):
            return float(values[hit[0]]), la, lo
    return None
PHONE_CITIES = ("Eureka", "Redding", "Sacramento", "San Francisco", "Fresno", "Bishop", "Bakersfield",
                "Los Angeles", "Barstow", "San Diego")


@lru_cache(maxsize=1)
def _mask():
    with np.load(HERE / "assets" / "ca_mask.npz") as z:
        shape = tuple(int(x) for x in z["shape"])
        n = shape[0] * shape[1]
        land = np.unpackbits(z["land"])[:n].reshape(shape).astype(bool)
        ca = np.unpackbits(z["ca"])[:n].reshape(shape).astype(bool)
        return z["lat"].astype(float), z["lon"].astype(float), land, ca


@lru_cache(maxsize=1)
def region_polygons():
    """{name: (lon array, lat array)} of the official hydrologic regions (compare.py), California left out."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("compare_engine_fm", HERE / "compare.py")
    eng = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eng)
    out = {}
    for name, reg in eng.get_official_regions().items():
        if name == "California":
            continue
        p = np.array(reg["polygon"], dtype=float)          # (lat, lon)
        p = np.vstack([p, p[:1]])
        out[name] = _on_land(p[:, 1], p[:, 0])
    return out


def _on_land(lon, lat, step=0.01):
    """The outline split into short pieces, with the pieces over water dropped (NaN), so region borders
    stop at the coast."""
    xs, ys = [], []
    for a in range(len(lon) - 1):
        n = max(2, int(np.hypot(lon[a + 1] - lon[a], lat[a + 1] - lat[a]) / step))
        xs.append(np.linspace(lon[a], lon[a + 1], n, endpoint=False))
        ys.append(np.linspace(lat[a], lat[a + 1], n, endpoint=False))
    x, y = np.concatenate(xs + [lon[-1:]]), np.concatenate(ys + [lat[-1:]])
    mlat, mlon, land, _ = _mask()
    iy = np.clip(np.rint((y - mlat[0]) / (mlat[1] - mlat[0])).astype(int), 0, len(mlat) - 1)
    ix = np.clip(np.rint((x - mlon[0]) / (mlon[1] - mlon[0])).astype(int), 0, len(mlon) - 1)
    wet = ~land[iy, ix]
    return np.where(wet, np.nan, x), np.where(wet, np.nan, y)


def _blur(a, passes=2):
    """3x3 box blur that ignores NaN (keeps the field inside the mask smooth at the edges)."""
    for _ in range(passes):
        v = np.nan_to_num(a)
        w = np.isfinite(a).astype(float)
        sv = np.zeros_like(v)
        sw = np.zeros_like(w)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                sv += np.roll(np.roll(v, dy, 0), dx, 1)
                sw += np.roll(np.roll(w, dy, 0), dx, 1)
        a = np.where(np.isfinite(a), sv / np.maximum(sw, 1e-9), np.nan)
    return a


def interpolate(slat, slon, values, kind="pct", k=8, power=2.0):
    """Station values -> grid over California (NaN elsewhere). Returns (lat, lon, grid)."""
    lat, lon, land, ca = _mask()
    slat, slon, values = (np.asarray(x, dtype=float) for x in (slat, slon, values))
    ok = np.isfinite(slat) & np.isfinite(slon) & np.isfinite(values)
    slat, slon, values = slat[ok], slon[ok], values[ok]
    if len(values) < 3:
        return lat, lon, np.full(ca.shape, np.nan)
    if kind == "pct":
        tv = np.log(np.clip(values, 5.0, 2000.0) / 100.0)
    else:
        tv = np.sqrt(np.clip(values, 0.0, None))
    iy, ix = np.nonzero(ca)
    glat, glon = lat[iy], lon[ix]
    coslat = np.cos(np.radians(37.0))
    sx, sy = slon * coslat, slat
    kk = min(k, len(values))
    out = np.empty(len(iy))
    for a in range(0, len(iy), 8000):                   # chunks keep the distance matrix small
        gx, gy = glon[a:a + 8000, None] * coslat, glat[a:a + 8000, None]
        d2 = (gx - sx[None]) ** 2 + (gy - sy[None]) ** 2
        near = np.argpartition(d2, kk - 1, axis=1)[:, :kk]
        dn = np.take_along_axis(d2, near, 1)
        w = 1.0 / np.maximum(dn, 1e-6) ** (power / 2)
        out[a:a + 8000] = (w * tv[near]).sum(1) / w.sum(1)
    grid = np.full(ca.shape, np.nan)
    grid[iy, ix] = out
    grid = _blur(grid)
    grid = 100.0 * np.exp(grid) if kind == "pct" else grid ** 2
    return lat, lon, np.where(ca, grid, np.nan)


def value_at(lat, lon, grid, la, lo):
    i, j = int(np.argmin(np.abs(lat - la))), int(np.argmin(np.abs(lon - lo)))
    if np.isfinite(grid[i, j]):
        return float(grid[i, j])
    win = grid[max(0, i - 6):i + 7, max(0, j - 6):j + 7]      # a coastal city just off the mask
    return float(np.nanmean(win)) if np.isfinite(win).any() else np.nan


def _fit_subtitle(fig, subtitle, max_lines=2):
    """Place the grey subtitle under the title, wrapping long lines (and shrinking the font, then cutting
    the end with an ellipsis) so it never runs off the image or into the map."""
    import textwrap
    rend = fig.canvas.get_renderer()
    room = fig.get_window_extent(rend).width * 0.96
    for size in (9, 8.5, 8):
        probe = max(subtitle.split("\n"), key=len)
        t = fig.text(0.02, 0.928, probe, fontsize=size)
        per_char = t.get_window_extent(rend).width / max(1, len(probe))
        t.remove()
        width = max(20, int(room / per_char))
        lines = [w for part in subtitle.split("\n") for w in (textwrap.wrap(part, width) or [""])]
        if len(lines) <= max_lines:
            break
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][: max(0, width - 1)].rstrip(" ·,+") + "…"
    fig.text(0.02, 0.928, "\n".join(lines), fontsize=size, color="#4a5568", va="top", ha="left")


def render(slat, slon, values, title, subtitle="", kind="pct", phone=False, footer="", show_stations=False,
           highlight=(), days=None):
    """PNG bytes of the filled map."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch  # noqa: F401  (bbox styles come from matplotlib)

    import scenario_map as SM

    lat, lon, grid = interpolate(slat, slon, values, kind)
    _, _, land, ca = _mask()
    if kind == "pct":
        levels, colors = pct_levels(values, days), PCT_COLORS
        cmap = mcolors.ListedColormap(colors)
        cmap.set_under(PCT_UNDER)
        cmap.set_over(PCT_OVER)
        extend, label, fmt = "both", "% of normal", lambda v: f"{v:.0f}%"
        tick_fmt = fmt
    else:
        levels, colors = inch_levels(values), IN_COLORS
        cmap = mcolors.ListedColormap(colors)
        cmap.set_over(IN_OVER)
        extend, label = "max", "inches"
        fmt = lambda v: f"{v:.2f}\""
        tick_fmt = lambda v: f"{v:.2f}\"" if v < 1 else f"{v:g}\""
    norm = mcolors.BoundaryNorm(levels, cmap.N, extend="neither")

    X, Y = SM.merc_x(lon), SM.merc_y(lat)
    w_in = 7.6 if phone else 8.6
    aspect = (Y[-1] - Y[0]) / (X[-1] - X[0])
    fig = plt.figure(figsize=(w_in, w_in * aspect * 0.86 + 0.95), dpi=SM.DPI)
    ax = fig.add_axes([0.13, 0.02, 0.86, 0.86])
    ax.set_xlim(X[0], X[-1])
    ax.set_ylim(Y[0], Y[-1])
    ax.set_facecolor("#e6eef6")                         # ocean
    ax.pcolormesh(X, Y, np.where(land, np.where(ca, 1.0, 0.0), np.nan),
                  cmap=mcolors.ListedColormap(["#d8d4cc", "#ffffff"]), vmin=0, vmax=1,
                  shading="nearest", zorder=1)              # other land grey, California white below the colours
    g = grid
    if kind != "pct":
        g = np.where(grid < levels[0], np.nan, grid)
    ax.contourf(X, Y, g, levels=[-1e9] + levels + [1e9] if kind == "pct" else levels + [1e9],
                colors=([PCT_UNDER] + colors + [PCT_OVER]) if kind == "pct" else colors + [IN_OVER],
                zorder=2, antialiased=True)
    lines = SM._lines() if hasattr(SM, "_lines") else None
    if lines is None:
        with np.load(HERE / "assets" / "map_lines.npz") as z:
            lines = {k: z[k] for k in z.files}
    for key, lw, col in (("states", 0.7, "#3c3c3c"), ("countries", 1.0, "#222222"), ("coast", 0.9, "#222222")):
        if key in lines:
            p = lines[key]
            ax.plot(SM.merc_x(p[:, 0]), SM.merc_y(p[:, 1]), color=col, lw=lw, zorder=4)
    try:                                                  # hydrologic region borders; selected ones bold
        polys = region_polygons()
    except Exception:  # noqa: BLE001
        polys = {}
    for name, (plo, pla) in polys.items():
        if name in highlight:
            continue
        ax.plot(SM.merc_x(plo), SM.merc_y(pla), color="#4a4a4a", lw=0.55, ls=(0, (4, 2)), alpha=0.8, zorder=4.5)
    for name in highlight:
        if name in polys:
            plo, pla = polys[name]
            ax.plot(SM.merc_x(plo), SM.merc_y(pla), color="white", lw=3.6, zorder=5.5, solid_joinstyle="round")
            ax.plot(SM.merc_x(plo), SM.merc_y(pla), color="#c53030", lw=2.0, zorder=5.6, solid_joinstyle="round")
    if show_stations:
        ax.plot(SM.merc_x(np.asarray(slon)), SM.merc_y(np.asarray(slat)), ls="none", marker="o", ms=1.2,
                mfc="#333333", mec="none", alpha=0.45, zorder=5)
    for name, (la, lo) in CITIES.items():
        if phone and name not in PHONE_CITIES:
            continue
        got = city_value(name, np.asarray(slat, float), np.asarray(slon, float), np.asarray(values, float))
        if got is not None:
            v, la, lo = got
        else:
            v = value_at(lat, lon, grid, la, lo)
        x, y = SM.merc_x(lo), SM.merc_y(la)
        ax.plot(x, y, "o", ms=3.2, color="#111111", zorder=6)
        ax.annotate(f"{name}\n{fmt(v) if np.isfinite(v) else '-'}", (x, y), xytext=(0, 7), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.6 if phone else 8.2, fontweight="bold", zorder=7,
                    linespacing=1.05, color="#111111",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e0", lw=0.5, alpha=0.88))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # colour bar on the left, one equal block per step
    cax = fig.add_axes([0.035, 0.08, 0.028, 0.72])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, cax=cax, extend=extend, spacing="uniform", ticks=levels)
    cb.ax.set_yticklabels([tick_fmt(v) for v in levels], fontsize=8, fontweight="bold")
    cb.outline.set_linewidth(0.5)
    cax.set_title(label, fontsize=8.5, fontweight="bold", loc="left", pad=8)

    fig.text(0.02, 0.975, title, fontsize=15 if not phone else 13, fontweight="bold", va="top", ha="left")
    if subtitle:
        _fit_subtitle(fig, subtitle)
    fig.text(0.99, 0.006, footer or "Interpolated from ACIS station reports · caclimateanalysis.streamlit.app",
             fontsize=6.8, color="#718096", ha="right", va="bottom")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=SM.DPI, facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def show(st, slat, slon, values, title, subtitle="", kind="pct", phone=False, key="filled", file_name="map.png",
         footer="", show_stations=False, highlight=None, days=None):
    """days: the period's length, which sets the % of normal scale.
    highlight: region names drawn bold; by default the sidebar selection (session_state map_highlight)."""
    """Render (cached) and put the map and a download button on the page."""
    import table_image

    if highlight is None:
        highlight = st.session_state.get("map_highlight", ())
    highlight = tuple(highlight)

    @st.cache_data(show_spinner="Drawing the map...", max_entries=16)
    def _png(slat, slon, values, title, subtitle, kind, phone, footer, show_stations, highlight, days):
        return render(slat, slon, values, title, subtitle, kind, phone, footer, show_stations, highlight, days)

    png = _png(np.asarray(slat, float), np.asarray(slon, float), np.asarray(values, float), title, subtitle,
               kind, phone, footer, show_stations, highlight, days)
    if phone:
        st.image(png, use_container_width=True)
    else:
        st.image(png, width=DESKTOP_WIDTH)       # about as tall as wide, so full width would not fit
    table_image.download_button(st, "Save map (PNG)", data=png, file_name=file_name, mime="image/png", key=key)
