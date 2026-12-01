"""
mjo_defs.py - shared definitions for the MJO (RMM) calculation.

Used by build_mjo_fields.py (ERA5 history), fit_mjo_projection.py (the fit against BoM's
observed RMM) and the wn2 job's mjo.py (forecasts). Keep the copy in the job folder
identical to this one.

The Wheeler-Hendon RMM index uses three fields averaged over 15S-15N: outgoing longwave
radiation (OLR), 850 hPa zonal wind and 200 hPa zonal wind, on a 2.5 degree longitude grid.
"""

import numpy as np

VARS = ("olr", "u850", "u200")
LAT = np.arange(-15.0, 15.0 + 1e-6, 2.5)          # averaged, 13 rows
LON = np.arange(0.0, 360.0, 2.5)                  # 144 columns
NLON = len(LON)
HARMONICS = 3                                     # seasonal cycle removed with mean + 3 harmonics
LOWFREQ_DAYS = 120                                # trailing mean removed (interannual variability)
BASE_YEARS = (1991, 2020)                         # climatology and normalisation period
OLR_RANGE = (170.0, 320.0)                        # plausible tropical-mean OLR, W m-2


def doy_angle(days):
    """Fraction of the year as an angle, from datetime64[D] (leap days are folded in)."""
    d = np.asarray(days, dtype="datetime64[D]")
    year_start = d.astype("datetime64[Y]").astype("datetime64[D]")
    doy = (d - year_start).astype(int)
    return 2 * np.pi * doy / 365.25


def design(days):
    """Design matrix [n, 1 + 2*HARMONICS] for the seasonal cycle."""
    ang = doy_angle(days)
    cols = [np.ones(len(ang))]
    for k in range(1, HARMONICS + 1):
        cols += [np.cos(k * ang), np.sin(k * ang)]
    return np.column_stack(cols)


def fit_climatology(days, x, base=BASE_YEARS):
    """Seasonal-cycle coefficients [1 + 2*HARMONICS, ...] for x [n, ...] over the base years."""
    years = np.asarray(days, dtype="datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    m = (years >= base[0]) & (years <= base[1]) & np.isfinite(x.reshape(len(x), -1)).all(axis=1)
    X = design(np.asarray(days)[m])
    coef, *_ = np.linalg.lstsq(X, x[m].reshape(m.sum(), -1), rcond=None)
    return coef.reshape((X.shape[1],) + x.shape[1:])


def climatology(days, coef):
    """Seasonal cycle on `days` from coefficients made by fit_climatology."""
    X = design(days)
    return np.tensordot(X, coef, axes=(1, 0))


def phase_amp(r1, r2):
    """BoM RMM phase (1-8) and amplitude from RMM1, RMM2 (arrays)."""
    r1, r2 = np.asarray(r1, dtype=float), np.asarray(r2, dtype=float)
    amp = np.hypot(r1, r2)
    ang = (np.degrees(np.arctan2(r2, r1)) + 360.0) % 360.0          # 0 = +RMM1, counter-clockwise
    # phase 5 starts at 0 degrees (RMM1>0, RMM2>0, |RMM2|<|RMM1|); each phase spans 45 degrees
    phase = ((np.floor(ang / 45.0).astype(int) + 4) % 8) + 1
    return phase, amp


def project(x, days, proj, lowfreq=None):
    """RMM1, RMM2 [n, 2] from tropical fields x [n, 3, 144] (olr, u850, u200; raw units) on `days`.

    `proj` is the dict (or npz) written by fit_mjo_projection.py. Anomalies are taken from the
    ERA5 seasonal cycle and the low-frequency mean stored with the fit (or `lowfreq`)."""
    x = np.asarray(x, dtype=float)
    lf = proj["lowfreq"] if lowfreq is None else lowfreq
    a = x - climatology(days, proj["clim_coef"]) - lf
    a = a / np.asarray(proj["norm"])[None, :, None]
    return a.reshape(len(a), -1) @ proj["W"]
