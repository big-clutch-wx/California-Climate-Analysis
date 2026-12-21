"""
records_defs.py - shared by build_records_era5.py (ERA5 history), the wn2 job's records.py
(forecasts) and the app's records_mode.py, so all three use the same grid, variables and units.
Keep the copy in the job folder identical.

Two grids:
  fine  0.25 degree, 30-50N, 140-110W (the West Coast domain; California is a view of it), all variables
  wide  1 degree, 20-65N, 180-90W (North Pacific to North America; also the Northeast Pacific view),
        large-scale variables only (no 2 m temperature or 10 m wind)
Times: 00 and 12 UTC only. 00 UTC is late afternoon in California, so it carries the warm end of
2 m temperature and 12 UTC (early morning) the cold end.
Records for a calendar day use every 00/12 UTC value within +-WINDOW days of it in every year.
"""

import numpy as np
import pandas as pd

def _axis(a, b, step):
    return np.round(np.arange(a, b + 1e-6, step), 2)


GRIDS = {
    "fine": dict(lat=_axis(30.0, 50.0, 0.25), lon=_axis(-140.0, -110.0, 0.25),           # 81 x 121
                 vars=("msl", "z500", "t2m", "t850", "ws250", "ws10", "pwat", "ivt"), subdir=""),
    "wide": dict(lat=_axis(20.0, 65.0, 1.0), lon=_axis(-180.0, -90.0, 1.0),              # 46 x 91
                 vars=("msl", "z500", "t850", "ws250", "pwat"), subdir="wide/"),
}
LAT, LON = GRIDS["fine"]["lat"], GRIDS["fine"]["lon"]        # ascending; lon in -180..180

# map areas offered in the app: (lat0, lat1, lon0, lon1, grid). Names match analogs.DOMAINS.
VIEWS = {
    "California (30-44N, 128-112W)": (30.0, 44.0, -128.0, -112.0, "fine"),
    "West Coast (30-50N, 140-110W)": (30.0, 50.0, -140.0, -110.0, "fine"),
    "Northeast Pacific to West Coast (25-55N, 170-110W)": (25.0, 55.0, -170.0, -110.0, "wide"),
    "North Pacific to North America (20-65N, 180-90W)": (20.0, 65.0, -180.0, -90.0, "wide"),
}
WINDOW = 7
G = 9.80665
RD = 287.04

# key: name, units as stored, int16 scale (stored = round(value * scale)), which ends make records
VARS = {
    "msl": dict(name="Sea-level pressure", units="hPa", scale=10, high=True, low=True),
    "z500": dict(name="500 mb height", units="m", scale=1, high=True, low=True),
    "t2m": dict(name="2 m temperature", units="°C", scale=100, high=True, low=True),
    "t850": dict(name="850 mb temperature", units="°C", scale=100, high=True, low=True),
    "ws250": dict(name="250 mb wind", units="m/s", scale=100, high=True, low=False),
    "ws10": dict(name="10 m wind", units="m/s", scale=100, high=True, low=False),
    "pwat": dict(name="Precipitable water", units="mm", scale=100, high=True, low=False),
    # vapor transport: its own files in the job (records/ivt/) and the ERA5 cache (ivt_<year>.npz)
    "ivt": dict(name="Vapor transport (IVT)", units="kg/m/s", scale=1, high=True, low=False),
}
PWAT_LEVELS = (1000, 925, 850, 700, 600, 500, 400, 300)      # hPa, for models without column water
MISSING = -32768


def pack(x, key):
    s = VARS[key]["scale"]
    a = np.asarray(x, dtype="float64") * s
    out = np.where(np.isfinite(a), np.clip(np.rint(a), -32767, 32767), MISSING)
    return out.astype("int16")


def unpack(a, key):
    a = np.asarray(a)
    return np.where(a == MISSING, np.nan, a.astype("float32") / VARS[key]["scale"])


def day_slot(dates):
    """0..364 for each date, Feb 29 sharing Feb 28's slot."""
    idx = pd.DatetimeIndex(dates)
    doy = idx.dayofyear.to_numpy() - 1
    leap = idx.is_leap_year
    return np.where(leap & (idx.month > 2), doy - 1, np.where(leap & (idx.month == 2) & (idx.day == 29), 58, doy))


def window_mask(slots, d, width=WINDOW):
    """Samples within +-width days of slot d, going round the end of the year."""
    diff = np.abs(np.asarray(slots) - d)
    return np.minimum(diff, 365 - diff) <= width


def surface_pressure(msl_pa, t2m_k, orog_m):
    """Surface pressure (Pa) from sea-level pressure, 2 m temperature and terrain height: the
    hypsometric equation with the layer's mean temperature taken 6.5 K/km warmer than 2 m halfway down."""
    tbar = np.asarray(t2m_k) + 0.0065 * np.asarray(orog_m) / 2.0
    return np.asarray(msl_pa) * np.exp(-G * np.asarray(orog_m) / (RD * tbar))


def pwat_from_levels(q, levels_hpa, ps_pa):
    """Precipitable water (mm) from specific humidity (kg/kg) on pressure levels.

    q: [..., L, ny, nx] with levels in the same order as levels_hpa (any order). Layers below the
    surface are left out; the layer cut by the surface uses humidity interpolated to it, and
    surface pressure above the lowest level adds a layer at the lowest level's humidity."""
    lev = np.asarray(levels_hpa, dtype=float) * 100.0
    order = np.argsort(-lev)                       # bottom (highest pressure) first
    lev = lev[order]
    q = np.take(np.asarray(q, dtype=float), order, axis=-3)
    ps = np.broadcast_to(np.asarray(ps_pa, dtype=float), q.shape[:-3] + q.shape[-2:])
    total = np.where(ps > lev[0], q[..., 0, :, :] * (ps - lev[0]), 0.0)
    for k in range(len(lev) - 1):
        pa, pb = lev[k], lev[k + 1]                # pa below (larger), pb above
        qa, qb = q[..., k, :, :], q[..., k + 1, :, :]
        bottom = np.minimum(ps, pa)
        frac = np.clip((bottom - pb) / (pa - pb), 0.0, 1.0)
        q_bot = qb + (qa - qb) * frac
        total = total + np.where(bottom > pb, 0.5 * (q_bot + qb) * (bottom - pb), 0.0)
    return total / G


def ivt_from_levels(q, u, v, levels_hpa, ps_pa):
    """Integrated vapor transport (kg/m/s) from humidity (kg/kg) and wind (m/s) on pressure levels:
    the length of the vector (1/g) * integral of q*(u, v) dp, with the same treatment of the ground as
    pwat_from_levels. Arrays [..., L, ny, nx]. ERA5 and every model go through this one function."""
    q = np.asarray(q, dtype=float)
    return np.hypot(pwat_from_levels(q * u, levels_hpa, ps_pa), pwat_from_levels(q * v, levels_hpa, ps_pa))
