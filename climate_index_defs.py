"""
climate_index_defs.py - definitions of the indices computed from model fields.

Shared by build_climate_indices.py (ERA5 history) and the wn2 job (forecasts), so the
history and the forecasts are computed the same way. Keep the two copies identical.

East Asian mountain torque (EAMT)
    T = -sum( p_s * dh/dlambda * a^2 cos(phi) dlambda dphi )   over 20-60N, 70-150E
    in Hadleys (1e18 N m). Surface pressure is taken as MSLP * exp(-h / 8 km), so the
    same formula works for every source (all of them have MSLP). Positive torque goes
    with high pressure on the east (lee) side of the Asian mountains, which adds
    westerly momentum to the atmosphere; it tends to lead a stronger, more extended
    Pacific jet by roughly 3-10 days.

Jet indices from 250 hPa zonal wind
    npj   North Pacific jet, east part: mean u250 over 25-40N, 170E-140W (m/s).
          High = jet extended toward the West Coast.
    eaj   East Asian jet core: mean u250 over 30-40N, 120-150E (m/s).
    jlat  Latitude of the strongest zonal-mean u250 over 150E-150W (degrees N).
"""

import numpy as np

A_EARTH = 6.371e6
G = 9.80665
SCALE_HEIGHT = 8000.0

TORQUE_LAT = np.arange(20.0, 60.0 + 1e-6, 2.0)
TORQUE_LON = np.arange(70.0, 150.0 + 1e-6, 2.0)            # degrees east
JET_LAT = np.arange(20.0, 60.0 + 1e-6, 2.5)
JET_LON = np.arange(120.0, 240.0 + 1e-6, 2.5)              # degrees east, 0-360

INDEX_KEYS = ("eamt", "npj", "eaj", "jlat")


def _box_mean(field, lat, lon, la0, la1, lo0, lo1):
    """Cosine-weighted mean over a lat/lon box (lon in 0-360). field [..., ny, nx]."""
    ys = (lat >= la0 - 1e-6) & (lat <= la1 + 1e-6)
    xs = (lon >= lo0 - 1e-6) & (lon <= lo1 + 1e-6)
    sub = field[..., ys, :][..., :, xs]
    w = np.cos(np.radians(lat[ys]))[:, None] * np.ones(xs.sum())[None, :]
    return (sub * w).sum(axis=(-2, -1)) / w.sum()


def torque(msl_pa, orog_m, lat=TORQUE_LAT, lon=TORQUE_LON):
    """Mountain torque in Hadleys. msl_pa [..., ny, nx] (Pa), orog_m [ny, nx] (m)."""
    msl_pa = np.asarray(msl_pa, dtype=np.float64)
    h = np.asarray(orog_m, dtype=np.float64)
    ps = msl_pa * np.exp(-h / SCALE_HEIGHT)
    lam = np.radians(lon)
    dh_dlam = np.gradient(h, lam, axis=1)                 # m per radian
    dphi = np.radians(abs(lat[1] - lat[0]))
    dlam = np.radians(abs(lon[1] - lon[0]))
    area = A_EARTH ** 2 * np.cos(np.radians(lat))[:, None] * dphi * dlam
    return -(ps * dh_dlam * area).sum(axis=(-2, -1)) / 1e18


def jets(u250, lat=JET_LAT, lon=JET_LON):
    """dict of jet indices from u250 [..., ny, nx] in m/s."""
    u = np.asarray(u250, dtype=np.float64)
    out = {
        "npj": _box_mean(u, lat, lon, 25, 40, 170, 220),
        "eaj": _box_mean(u, lat, lon, 30, 40, 120, 150),
    }
    xs = (lon >= 150 - 1e-6) & (lon <= 210 + 1e-6)
    prof = u[..., :, xs].mean(axis=-1)                    # [..., ny]
    k = np.clip(np.argmax(prof, axis=-1), 1, len(lat) - 2)
    take = lambda off: np.take_along_axis(prof, (k + off)[..., None], axis=-1)[..., 0]  # noqa: E731
    y0, y1, y2 = take(-1), take(0), take(1)
    denom = y0 - 2 * y1 + y2
    shift = np.where(np.abs(denom) > 1e-9, 0.5 * (y0 - y2) / np.where(denom == 0, 1, denom), 0.0)
    out["jlat"] = lat[k] + np.clip(shift, -1, 1) * abs(lat[1] - lat[0])
    return out


def all_indices(msl_pa, u250, orog_m):
    """Every index as a dict; eamt is NaN when there is no orography."""
    out = jets(u250)
    if orog_m is None:
        out["eamt"] = np.full(np.shape(out["npj"]), np.nan)
    else:
        out["eamt"] = torque(msl_pa, orog_m)
    return out
