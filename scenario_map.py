"""
scenario_map.py - static 500 hPa maps for the scenario view (matplotlib, no Streamlit).

Each map shades the height anomaly (decameters) and draws the absolute height as labelled contour
lines. Coastlines and borders come from assets/map_lines.npz (see build_map_lines.py). The map is a
Mercator projection, so the 20-65N, 180-90W data box fills the frame exactly.
"""

import io
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

APP_DIR = Path(__file__).resolve().parent
MAP_LINES = APP_DIR / "assets" / "map_lines.npz"
SITE = "caclimateanalysis.streamlit.app"

DPI = 200                                      # PNG resolution; the page shows it at column width
LEVELS = np.arange(-42, 42.1, 3.0)            # anomaly shading edges, dam
FINE_LEVELS = np.arange(-21, 21.1, 1.5)       # for averages over many days, which are weaker
HEIGHT_LEVELS = np.arange(432, 636, 6.0)      # absolute height contours, dam


def merc_y(lat):
    return np.log(np.tan(np.pi / 4 + np.deg2rad(np.asarray(lat, dtype=float)) / 2))


def merc_x(lon):
    return np.deg2rad(np.asarray(lon, dtype=float))


@lru_cache(maxsize=1)
def _lines():
    try:
        with np.load(MAP_LINES) as f:
            return {k: f[k].astype(float) for k in f.files}
    except OSError:
        return {}


def _colormap(levels=LEVELS, name="RdBu_r"):
    """Blue-white-red with a white band around zero; grey/purple extremes like a height-anomaly chart."""
    from matplotlib import colormaps
    base = colormaps[name]
    n = len(levels) - 1
    cols = [base(0.04 + 0.92 * (i + 0.5) / n) for i in range(n)]
    mid = n // 2
    cols[mid] = (1, 1, 1, 1)                  # the band around zero stays white
    if n % 2 == 0 and np.isclose(levels[mid], 0):
        cols[mid - 1] = (1, 1, 1, 1)          # zero is an edge: whiten the bins on both sides of it
    cmap = ListedColormap(cols)
    if name == "BrBG":                         # precipitation: darker brown / darker teal past the ends
        cmap.set_under("#3b1f05")
        cmap.set_over("#00261f")
    else:
        cmap.set_under("#7b4fb8")              # beyond the darkest blue: violet
        cmap.set_over("#f06aa8")               # beyond the darkest red: pink, so the two ends never look alike
    return cmap, BoundaryNorm(levels, cmap.N)


def _cubic_matrix(n_in, factor):
    """Matrix that cubic-interpolates n_in evenly spaced samples onto factor*(n_in-1)+1 points."""
    n_out = factor * (n_in - 1) + 1
    t = np.arange(n_out) / factor
    i0 = np.floor(t).astype(int).clip(0, n_in - 2)
    f = t - i0
    M = np.zeros((n_out, n_in))
    a = -0.5                                   # Catmull-Rom / Keys kernel
    for off in (-1, 0, 1, 2):
        d = np.abs(f - off)
        w = np.where(d <= 1, (a + 2) * d ** 3 - (a + 3) * d ** 2 + 1,
                     np.where(d < 2, a * d ** 3 - 5 * a * d ** 2 + 8 * a * d - 4 * a, 0.0))
        M[np.arange(n_out), (i0 + off).clip(0, n_in - 1)] += w
    return M


def upsample(field, lat, lon, factor=5):
    """Smooth a coarse [ny, nx] field onto a grid `factor` times finer. Returns (field, lat, lon)."""
    field = np.asarray(field, dtype=float)
    out = _cubic_matrix(len(lat), factor) @ field @ _cubic_matrix(len(lon), factor).T
    lat_f = np.linspace(float(lat[0]), float(lat[-1]), out.shape[0])
    lon_f = np.linspace(float(lon[0]), float(lon[-1]), out.shape[1])
    return out, lat_f, lon_f


def draw_map(ax, lat, lon, anom_dam, z_dam, title, right_text="", domain=None, levels=LEVELS, sig=None,
             line_levels=None, line_fmt="%d", cmap_name="RdBu_r"):
    """One panel on ax. Returns the filled-contour set (for a shared colour bar).
    sig: optional bool [ny, nx] on the input grid; those points get a stipple dot.
    line_levels / line_fmt / cmap_name let other fields than 500 hPa height use the same map."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    cmap, norm = _colormap(levels, cmap_name)
    a, la, lo = upsample(anom_dam, lat, lon)
    z, _, _ = upsample(z_dam, lat, lon)
    X, Y = np.meshgrid(merc_x(lo), merc_y(la))
    cf = ax.contourf(X, Y, a, levels=levels, cmap=cmap, norm=norm, extend="both", antialiased=True)
    if sig is not None and np.any(sig):
        jj, ii = np.meshgrid(np.arange(len(lon)), np.arange(len(lat)))
        s = np.asarray(sig, dtype=bool)
        ax.plot(merc_x(lon[jj[s]]), merc_y(lat[ii[s]]), ls="none", marker="o", ms=1.9,
                mfc="#1a1a1a", mec="none", alpha=0.75, zorder=3)

    lines = _lines()
    for key, lw, col in (("states", 0.35, "#444444"), ("countries", 0.6, "#222222"),
                         ("coast", 0.7, "#111111")):
        p = lines.get(key)
        if p is not None and len(p):
            ax.plot(merc_x(p[:, 0]), merc_y(p[:, 1]), lw=lw, color=col, solid_capstyle="round")

    zmin, zmax = float(np.nanmin(z)), float(np.nanmax(z))
    allv = HEIGHT_LEVELS if line_levels is None else np.asarray(line_levels, dtype=float)
    lv = allv[(allv >= zmin) & (allv <= zmax)]
    if len(lv) > 1:
        cs = ax.contour(X, Y, z, levels=lv, colors="#1a1a1a", linewidths=0.9)
        ax.clabel(cs, fmt=line_fmt, fontsize=6.5, inline=True, inline_spacing=3)

    if domain is not None:
        la0, la1, lo0, lo1 = domain
        ax.plot(merc_x([lo0, lo1, lo1, lo0, lo0]), merc_y([la0, la0, la1, la1, la0]),
                color="#555555", lw=1.0, ls=(0, (4, 3)))

    ax.set_xlim(float(merc_x(lon[0])), float(merc_x(lon[-1])))
    ax.set_ylim(float(merc_y(lat[0])), float(merc_y(lat[-1])))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.8)
    t = ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=5)
    if right_text:
        r = ax.text(1.0, 1.012, right_text, transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=7.5, color="#444444")
        _fit_header(ax, t, r)
    ax.text(0.995, 0.012, SITE, transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
            fontweight="bold", color="#777777", zorder=6,
            bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.75))
    return cf


def _fit_header(ax, t, r, gap_px=12):
    """Keep the bold title and the small right-hand note from running into each other: shrink the
    title a little, then move the note inside the map's top-right corner if it still does not fit."""
    try:
        rend = ax.figure.canvas.get_renderer()
    except Exception:  # noqa: BLE001
        return

    def clash():
        return t.get_window_extent(rend).x1 + gap_px > r.get_window_extent(rend).x0

    size = 11.0
    while clash() and size > 8.5:
        size -= 0.5
        t.set_fontsize(size)
    if clash():
        r.set_position((0.995, 0.985))
        r.set_va("top")
        r.set_zorder(6)
        r.set_bbox(dict(boxstyle="square,pad=0.25", fc="white", ec="none", alpha=0.8))


def panels_png(panels, lat, lon, ncols=2, domain=None, colorbar_label="", footer="", panel_w=7.1,
               levels=LEVELS, scale=10.0, line_levels=None, line_fmt="%d", cmap_name="RdBu_r", tick_step=2):
    """A grid of maps in one PNG (bytes).

    panels: list of dicts with anom, z, title, right (optional text). By default the fields are 500 hPa
    heights in metres, shown in decameters (scale 10); other fields pass scale=1 and their own levels.
    """
    n = len(panels)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    ratio = float(merc_x(lon[-1]) - merc_x(lon[0])) / float(merc_y(lat[-1]) - merc_y(lat[0]))
    pw = panel_w
    ph = pw / ratio
    gap_x, gap_y = 0.25, 0.55
    left, right, top, bottom = 0.05, 0.05, 0.3, 1.25 if footer else 1.1
    W = left + right + ncols * pw + (ncols - 1) * gap_x
    H = top + bottom + nrows * ph + (nrows - 1) * gap_y
    fig = Figure(figsize=(W, H), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    cf = None
    for k, p in enumerate(panels):
        r, c = divmod(k, ncols)
        x0 = left + c * (pw + gap_x)
        y0 = H - top - (r + 1) * ph - r * gap_y
        ax = fig.add_axes([x0 / W, y0 / H, pw / W, ph / H])
        cf = draw_map(ax, lat, lon, np.asarray(p["anom"]) / scale, np.asarray(p["z"]) / scale,
                      p["title"], p.get("right", ""), domain=domain, levels=levels, sig=p.get("sig"),
                      line_levels=line_levels, line_fmt=line_fmt, cmap_name=cmap_name)
    if cf is not None:
        cax = fig.add_axes([(W * 0.18) / W, 0.72 / H, (W * 0.64) / W, 0.17 / H])
        cb = fig.colorbar(cf, cax=cax, orientation="horizontal", extend="both",
                          ticks=levels[::tick_step])
        cb.ax.tick_params(labelsize=8, length=2)
        cb.set_label(colorbar_label, fontsize=9)
    if footer:
        fig.text(0.5, 0.08 / H, footer, ha="center", va="bottom", fontsize=7.5, color="#555555")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor="white")
    return buf.getvalue()
