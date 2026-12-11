"""
oscillations.py - climate oscillations, their forecasts, and how California
precipitation behaved in each combination of phases.

Data
  Daily:   AO, NAO, PNA (CPC, with GEFS forecasts), MJO (BoM RMM),
           EPO, West Coast ridge, Gulf of Alaska heights (from the ERA5 500 hPa archive,
           forecasts from the WN2/EPS/AIFS 500 hPa files the wn2 job publishes),
           East Asian mountain torque and Pacific jet indices (ERA5 history from
           build_climate_indices.py, forecasts from the wn2 job).
  Monthly: ENSO (ONI), SOI, PDO, QBO, West Pacific (WP).
  Monthly values are spread over every day of their month.

Statistics
  The outcome is the regional precipitation over a window that starts `lag` days after
  the day the conditions are checked, compared with the normal for those calendar days.
  composite_steps: % of normal after each added condition, with day/episode counts and
                   a permutation test (the condition mask is shifted by whole random
                   offsets, which keeps how long the phases last).
  phase_grid:      two indices against each other.
  regression:      every chosen index at once, with season-block bootstrap ranges.
"""

import io
import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import requests

import climate_index_defs as defs
import mjo_defs

UA = {"User-Agent": "Mozilla/5.0 (california-climate-analysis)"}
BUCKET = "https://storage.googleapis.com/cawn2/"
CPC_DAILY = "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.{k}.cdas.{lev}.19500101_current.csv"
CPC_GEFS = "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.{k}.gefs.{lev}.120days.csv"
CPC_LEVEL = {"ao": "z1000", "nao": "z500", "pna": "z500"}
MJO_URLS = [
    "https://www.bom.gov.au/clim_data/IDCKGEM000/rmm.74toRealtime.txt",   # current, updated daily
    "http://www.bom.gov.au/climate/mjo/graphics/rmm.74toRealtime.txt",    # old copy, stopped in Feb 2024
]
RECENT_URL = BUCKET + "analysis/recent.npz"
ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
# Each monthly index lists its sources; the one with the newest data wins.
# ("table" = year + 12 monthly values, possibly several tables; "tele" = CPC tele_index.nh)
MONTHLY_SOURCES = {
    "qbo": [("https://www.cpc.ncep.noaa.gov/data/indices/qbo.u30.index", "table", None),
            ("https://psl.noaa.gov/data/correlation/qbo.data", "table", None)],
    "soi": [("https://www.cpc.ncep.noaa.gov/data/indices/soi", "table", None),
            ("https://psl.noaa.gov/data/correlation/soi.data", "table", None)],
    "wp": [("https://ftp.cpc.ncep.noaa.gov/wd52dg/data/indices/tele_index.nh", "tele", 4),
           ("https://psl.noaa.gov/data/correlation/wp.data", "table", None)],
    "pdo": [("https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat", "table", None)],
}
DERIVED_URL = BUCKET + "analogs/climate_indices_daily.npz"
Z500_MODELS = {"eps": "EPS", "aifs-ens": "AIFS-ENS", "wn2": "WN2", "aifs-single": "AIFS"}
MJO_MODELS = {"eps": "EPS", "gefs": "GEFS", "aifs-ens": "AIFS-ENS", "aifs-single": "AIFS"}      # those the job found OLR for
BASE = (1991, 2020)

ENSO_CATS = ["La Niña (strong, ONI ≤ -1)", "La Niña (weak)", "Neutral",
             "El Niño (weak)", "El Niño (strong, ONI ≥ 1)"]
MJO_CATS = ["Weak (amp < min)"] + [f"Phase {p}" for p in range(1, 9)]
TRI_CATS = ["Negative", "Neutral", "Positive"]
ENSO3_CATS = ["La Niña (ONI ≤ -0.5)", "Neutral", "El Niño (ONI ≥ 0.5)"]
QBO_CATS = ["Easterly", "Westerly"]
QBOP_CATS = ["Westerly, strengthening", "Westerly, weakening",
             "Easterly, strengthening", "Easterly, weakening"]
NASA_QBO = "https://acd-ext.gsfc.nasa.gov/Data_services/met/qbo/"
NASA_QBO_MONTHLY = NASA_QBO + "QBO_Singapore_Uvals_GSFC.txt"          # 1976-, 300-10 hPa, monthly
NASA_QBO_DAILY = NASA_QBO + "QBO_Singapore_3yr_Uvals_GSFC.txt"        # last 3 years, 12-hourly
QBO_LEVELS = (10, 15, 20, 30, 40, 50, 70)


@dataclass
class Info:
    key: str
    name: str
    group: str
    kind: str                 # "z" (standardized), "enso", "mjo", "qbo", "raw"
    freq: str                 # "daily" or "monthly"
    source: str
    help: str
    thr: float = 0.5          # raw-unit threshold for kind "raw"
    units: str = "sd"
    lead: str = ""            # how far ahead it tends to matter
    max_age: int = 0          # days; older than this the latest value is "stale" (0 = by freq)


REGISTRY = {i.key: i for i in [
    Info("mjo", "MJO (RMM)", "Tropical", "mjo", "daily", "BoM",
         "Madden-Julian Oscillation phase and amplitude. Phases 8, 1 and 2 (convection over "
         "Africa and the Indian Ocean) tend to favour a strong, extended Pacific jet 1-3 "
         "weeks later.", lead="1-3 weeks"),
    Info("enso", "ENSO (ONI)", "Tropical", "enso", "monthly", "CPC ONI",
         "Oceanic Nino Index for the 3-month season centred on the month.", lead="months"),
    Info("enso3", "ENSO (3 classes)", "Tropical", "enso3", "monthly", "CPC ONI",
         "The same ONI, grouped into La Niña, Neutral and El Niño (±0.5 °C) so that each group "
         "has enough winters to compare.", units="°C", lead="months"),
    Info("soi", "SOI", "Tropical", "z", "monthly", "NOAA CPC",
         "Southern Oscillation Index (Tahiti minus Darwin pressure). Negative = El Niño-like.",
         lead="months"),
    Info("qbo", "QBO (30 hPa)", "Stratosphere", "qbo", "monthly", "NASA GSFC Singapore winds (NOAA CPC)",
         "Quasi-Biennial Oscillation: 30 hPa equatorial zonal wind, m/s. Easterly or westerly.",
         thr=0.0, units="m/s", lead="months"),
    Info("qbop", "QBO phase (profile)", "Stratosphere", "qbop", "daily", "NASA GSFC Singapore winds",
         "QBO phase from the Singapore wind profile: the 30 hPa wind plus the shear above it "
         "(15 hPa minus 50 hPa). Easterlies or westerlies descending from the top make the "
         "30 hPa wind weaken and reverse; the same shear of the opposite sign makes it strengthen.",
         lead="months"),
    Info("ao", "Arctic Oscillation", "Northern Hemisphere", "z", "daily", "CPC (GEFS forecast)",
         "Negative AO: weak polar vortex, cold air spilling south.", lead="days"),
    Info("nao", "North Atlantic Oscillation", "Northern Hemisphere", "z", "daily",
         "CPC (GEFS forecast)", "Mostly an Atlantic pattern; weak link to California.",
         lead="days"),
    Info("pna", "Pacific-North American", "North Pacific", "z", "daily", "CPC (GEFS forecast)",
         "Positive PNA: western North America ridge (often dry for California unless "
         "the jet undercuts it). Negative: West Coast trough.", lead="days"),
    Info("epo", "East Pacific Oscillation", "North Pacific", "z", "daily",
         "ERA5 500 hPa archive (WN2/EPS/AIFS forecasts)",
         "Here: 500 hPa anomaly over 20-35N minus 55-65N, 160-125W. Positive = trough "
         "over Alaska; negative = Alaska ridge (cold for the West).", lead="days"),
    Info("wcr", "West Coast ridge", "North Pacific", "z", "daily",
         "ERA5 500 hPa archive (WN2/EPS/AIFS forecasts)",
         "500 hPa anomaly over 35-50N, 130-115W. Positive = ridge (dry), negative = trough.",
         lead="days"),
    Info("goa", "Gulf of Alaska heights", "North Pacific", "z", "daily",
         "ERA5 500 hPa archive (WN2/EPS/AIFS forecasts)",
         "500 hPa anomaly over 45-60N, 160-135W. Negative = deep Gulf of Alaska low.",
         lead="days"),
    Info("aleu", "Aleutian heights", "North Pacific", "z", "daily",
         "ERA5 500 hPa (build_z500_west.py) + WN2/EPS/AIFS forecasts",
         "500 hPa anomaly over 45-60N, 170E-165W. Negative = deep Aleutian low, positive = "
         "blocking ridge.",
         lead="days"),
    Info("wpo", "West Pacific (WP)", "North Pacific", "z", "monthly", "NOAA CPC",
         "West Pacific teleconnection (monthly).", lead="weeks"),
    Info("eamt", "East Asian mountain torque", "Momentum / jet", "z", "daily",
         "ERA5 (build_climate_indices.py), wn2 job forecasts",
         "Positive torque (high pressure on the lee side of the Asian mountains) adds "
         "westerly momentum and tends to lead a stronger, extended Pacific jet by about "
         "3-10 days.", lead="3-10 days"),
    Info("eaj", "East Asian jet core", "Momentum / jet", "z", "daily",
         "ERA5 (build_climate_indices.py), wn2 job forecasts",
         "250 hPa wind over 30-40N, 120-150E.", lead="days"),
    Info("npj", "Pacific jet extension", "Momentum / jet", "z", "daily",
         "ERA5 (build_climate_indices.py), wn2 job forecasts",
         "250 hPa wind over 25-40N, 170E-140W. Positive = jet extended toward the West Coast.",
         lead="days"),
    Info("jlat", "Pacific jet latitude", "Momentum / jet", "z", "daily",
         "ERA5 (build_climate_indices.py), wn2 job forecasts",
         "Latitude of the strongest 250 hPa wind, 150E-150W. Negative = jet further south.",
         lead="days"),
]}
SLOW = {"enso", "enso3", "soi", "qbo", "pdo", "wpo"}
REGISTRY["pdo"] = Info("pdo", "PDO", "Pacific decadal", "z", "monthly", "NOAA NCEI (ERSST v5)",
                       "Pacific Decadal Oscillation.", lead="seasons")


def max_age_days(key):
    info = REGISTRY[key]
    if info.max_age:
        return info.max_age
    if key in ("enso", "enso3"):
        return 100                                    # ONI is published about 2-3 months late
    return 10 if info.freq == "daily" else 75


def is_stale(key, last_date, today):
    return last_date is None or (pd.Timestamp(today).normalize() - pd.Timestamp(last_date)).days > max_age_days(key)


def categories(key):
    kind = REGISTRY[key].kind
    if kind == "enso":
        return list(ENSO_CATS)
    if kind == "mjo":
        return list(MJO_CATS)
    if kind == "enso3":
        return list(ENSO3_CATS)
    if kind == "qbo":
        return list(QBO_CATS)
    if kind == "qbop":
        return list(QBOP_CATS)
    return list(TRI_CATS)


# ---------------------------------------------------------------------------
# Climatology / standardization
# ---------------------------------------------------------------------------

def _float_doy(dates):
    idx = pd.DatetimeIndex(dates)
    doy = idx.dayofyear.to_numpy().astype(float)
    leap = idx.is_leap_year
    doy = np.where(leap & (idx.month > 2), doy - 1.0, doy)
    doy = np.where(leap & (idx.month == 2) & (idx.day == 29), 59.5, doy)
    return doy


def _design(dates, harmonics):
    theta = 2.0 * np.pi * (_float_doy(dates) - 0.5) / 365.0
    cols = [np.ones(len(theta))]
    for k in range(1, harmonics + 1):
        cols += [np.cos(k * theta), np.sin(k * theta)]
    return np.column_stack(cols)


def _year_frac(dates):
    idx = pd.DatetimeIndex(dates)
    return idx.year.to_numpy() + (idx.dayofyear.to_numpy() - 1) / 365.25


class Standardizer:
    """Seasonal-cycle mean (3 harmonics, 1991-2020), optional linear trend, seasonal std."""

    def __init__(self, dates, vals, detrend=False, base=BASE):
        dates = pd.DatetimeIndex(dates)
        v = np.asarray(vals, dtype=float)
        ok = np.isfinite(v)
        yrs = dates.year.to_numpy()
        fit = ok & (yrs >= base[0]) & (yrs <= base[1])
        if fit.sum() < 365:
            fit = ok
        if fit.sum() < 60:
            raise ValueError("too few values to standardize")
        X = _design(dates, 3)
        self.mean_coef, *_ = np.linalg.lstsq(X[fit], v[fit], rcond=None)
        r = v - X @ self.mean_coef
        self.trend = None
        if detrend:
            t = _year_frac(dates)
            b, a = np.polyfit(t[ok], r[ok], 1)
            self.trend = (a, b)
            r = r - (a + b * t)
        X2 = _design(dates, 2)
        self.var_coef, *_ = np.linalg.lstsq(X2[fit], (r[fit]) ** 2, rcond=None)
        self.floor = max(float(np.nanmean(r[fit] ** 2)) * 0.05, 1e-12)

    def z(self, dates, vals):
        dates = pd.DatetimeIndex(dates)
        v = np.asarray(vals, dtype=float)
        r = v - _design(dates, 3) @ self.mean_coef
        if self.trend is not None:
            a, b = self.trend
            r = r - (a + b * _year_frac(dates))
        var = np.maximum(_design(dates, 2) @ self.var_coef, self.floor)
        return r / np.sqrt(var)


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def _get(url, timeout=60):
    r = requests.get(url, timeout=timeout, headers=UA)
    r.raise_for_status()
    return r


def parse_cpc_daily(text):
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().lower() for c in df.columns]
    val = [c for c in df.columns if c not in ("year", "month", "day")][-1]
    dates = pd.to_datetime(dict(year=df["year"], month=df["month"], day=df["day"]), errors="coerce")
    s = pd.Series(pd.to_numeric(df[val], errors="coerce").values, index=dates).dropna()
    s = s[s.index.notna()]
    s = s[np.abs(s) < 90]
    return s[~s.index.duplicated(keep="last")].sort_index()


def parse_gefs(text):
    """CPC GEFS csv -> DataFrame(valid, member, value) of the newest initialisation."""
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().lower() for c in df.columns]
    val = [c for c in df.columns if c.endswith("_index")][0]
    df["time"] = pd.to_datetime(df["time"])
    df["valid_time"] = pd.to_datetime(df["valid_time"])
    init = df["time"].max()
    d = df[df["time"] == init]
    out = pd.DataFrame({"valid": d["valid_time"].values, "member": d["member"].astype(int).values,
                        "value": pd.to_numeric(d[val], errors="coerce").values}).dropna()
    out.attrs["init"] = init
    return out


def parse_rmm(text):
    rows = []
    for line in text.splitlines():
        f = line.split()
        if len(f) < 7:
            continue
        try:
            y, m, d = int(f[0]), int(f[1]), int(f[2])
            r1, r2, ph, amp = float(f[3]), float(f[4]), int(float(f[5])), float(f[6])
        except ValueError:
            continue
        if amp >= 999 or ph == 999 or abs(r1) >= 999:
            continue
        rows.append((pd.Timestamp(y, m, d), r1, r2, ph, amp))
    if not rows:
        raise ValueError("no RMM rows")
    df = pd.DataFrame(rows, columns=["date", "rmm1", "rmm2", "phase", "amp"]).set_index("date")
    return df[~df.index.duplicated(keep="last")].sort_index()


_SEAS_MID = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6, "JJA": 7,
             "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}


def parse_oni(text):
    rows = []
    for line in text.splitlines():
        f = line.split()
        if len(f) >= 4 and f[0] in _SEAS_MID:
            try:
                rows.append((pd.Timestamp(int(f[1]), _SEAS_MID[f[0]], 1), float(f[3])))
            except ValueError:
                continue
    if not rows:
        raise ValueError("no ONI rows")
    s = pd.Series(dict(rows)).sort_index()
    return s[~s.index.duplicated(keep="last")]


_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_FLOAT = re.compile(r"-?\d+\.\d+")


def parse_blocks(text):
    """All 'year + 12 monthly values' tables in a file, each as a Series (month-start index).

    Handles values run together without spaces ("1.67-999.90"), blocks that start with a
    'YEAR JAN FEB ...' header, and missing-value markers (|v| >= 99).
    """
    blocks, cur = [], None
    for line in text.splitlines():
        if line.strip().upper().startswith("YEAR"):
            cur = {}
            blocks.append(cur)
            continue
        m = re.match(r"^\s*((?:18|19|20)\d\d)(.*)$", line)
        if not m:
            continue
        vals = _FLOAT.findall(m.group(2))
        if len(vals) < 12:
            vals = _NUM.findall(m.group(2))
        if len(vals) < 12:
            continue
        if cur is None:
            cur = {}
            blocks.append(cur)
        y = int(m.group(1))
        for mo, v in enumerate(vals[:12], start=1):
            v = float(v)
            if abs(v) < 99:
                cur[pd.Timestamp(y, mo, 1)] = v
    out = [pd.Series(b).sort_index() for b in blocks if len(b) >= 24]
    if not out:
        raise ValueError("no monthly table found")
    return out


def parse_monthly_table(text):
    """The table with the newest data (the first one if several end at the same month)."""
    best = None
    for s in parse_blocks(text):
        if best is None or s.index.max() > best.index.max():
            best = s
    return best


def parse_tele_column(text, col):
    """CPC tele_index.nh: rows 'yy mm v1 v2 ...'; col is the 0-based token (4 = WP)."""
    vals = {}
    for line in text.splitlines():
        t = _NUM.findall(line)
        if len(t) < 6 or not re.match(r"^\s*\d{4}\s+\d{1,2}\s", line):
            continue
        y, mo = int(t[0]), int(t[1])
        if 1948 <= y <= 2100 and 1 <= mo <= 12 and abs(float(t[col])) < 99:
            vals[pd.Timestamp(y, mo, 1)] = float(t[col])
    if len(vals) < 24:
        raise ValueError("no teleconnection rows found")
    return pd.Series(vals).sort_index()


def parse_qbo_monthly(text):
    """NASA GSFC monthly Singapore winds: rows 'month year u300 ... u10 phase'.

    Returns a DataFrame indexed by month start with one column per pressure level (hPa)."""
    levels, rows = None, {}
    for line in text.splitlines():
        if levels is None and line.strip().lower().startswith("press"):
            levels = [float(x) for x in _NUM.findall(line.split(":", 1)[-1])]
            continue
        m = re.match(r"^\s*(\d{1,2})\s+((?:19|20)\d\d)\s+(.*)$", line)
        if not (m and levels) or not 1 <= int(m.group(1)) <= 12:
            continue
        vals = _NUM.findall(m.group(3))
        if len(vals) >= len(levels):
            rows[pd.Timestamp(int(m.group(2)), int(m.group(1)), 1)] = [float(v) for v in vals[:len(levels)]]
    if len(rows) < 24:
        raise ValueError("no monthly Singapore winds found")
    df = pd.DataFrame.from_dict(rows, orient="index", columns=levels).sort_index()
    return df.where(df.abs() < 99)


def parse_qbo_daily(text):
    """NASA GSFC daily Singapore winds: a 'P (hPa)' line of levels, then 'YYYYMMDDHH u...' rows.

    Returns a DataFrame of daily means, one column per pressure level (hPa)."""
    levels, buf, collecting, rows = None, [], False, {}
    for line in text.splitlines():
        t = line.strip()
        if re.match(r"^\d{10}\s", t):
            if levels is None:
                levels, collecting = buf, False
                if len(levels) < 5:
                    raise ValueError("pressure levels not found")
            vals = _NUM.findall(t.split(None, 1)[1])
            if len(vals) == len(levels):
                rows[pd.Timestamp(t[:4] + "-" + t[4:6] + "-" + t[6:8]) + pd.Timedelta(hours=int(t[8:10]))] = \
                    [float(v) for v in vals]
        elif levels is None and t.lower().startswith("p (hpa)"):
            buf, collecting = [float(x) for x in _NUM.findall(t.split(":", 1)[-1])], True
        elif levels is None and collecting and re.match(r"^[\d.\s]+$", t) and t:
            buf += [float(x) for x in _NUM.findall(t)]
    if len(rows) < 10:
        raise ValueError("no daily Singapore winds found")
    df = pd.DataFrame.from_dict(rows, orient="index", columns=levels).sort_index()
    df = df.where(df.abs() < 99)
    return df.groupby(df.index.normalize()).mean()


def _nearest_level(df, p):
    return min(df.columns, key=lambda c: abs(np.log(c / p)))


def qbo_profile(monthly, daily=None):
    """Daily winds (m/s) at QBO_LEVELS: monthly means spread over days, replaced by the
    daily record wherever that exists, smoothed with a 10-day trailing mean."""
    prof = pd.DataFrame({p: monthly_to_daily(monthly[_nearest_level(monthly, p)]) for p in QBO_LEVELS})
    if daily is not None and len(daily):
        d = pd.DataFrame({p: daily[_nearest_level(daily, p)] for p in QBO_LEVELS})
        prof = d.combine_first(prof)
    return prof.sort_index().rolling(10, min_periods=3).mean()


def qbo_phase_codes(prof):
    """0..3 index into QBOP_CATS: sign of the 30 hPa wind and of the shear 15 hPa minus 50 hPa."""
    ok = prof[[15, 30, 50]].notna().all(axis=1)
    u30, shear = prof[30][ok], (prof[15] - prof[50])[ok]
    code = np.where(u30 >= 0, np.where(shear >= 0, 0, 1), np.where(shear < 0, 2, 3))
    return pd.Series(code.astype(float), index=u30.index)


def monthly_to_daily(s, end=None):
    """Spread monthly values (indexed by month start) over every day of the month."""
    if s.empty:
        return s
    end = end or (s.index.max() + pd.offsets.MonthEnd(0))
    days = pd.date_range(s.index.min(), end, freq="D")
    month = days.to_period("M").to_timestamp()
    return pd.Series(s.reindex(month).values, index=days).dropna()


# ---------------------------------------------------------------------------
# Loading everything
# ---------------------------------------------------------------------------

@dataclass
class Indices:
    """values: key -> daily Series (standardized for kind z; raw otherwise)
    mjo: DataFrame(rmm1, rmm2, phase, amp); forecasts: key -> DataFrame(valid, model,
    member, value) on the same scale as values; errors: key -> message."""
    values: dict = field(default_factory=dict)
    mjo: pd.DataFrame = None
    mjo_fc: pd.DataFrame = None       # valid, model, member, rmm1, rmm2 (the job's own RMM forecasts)
    forecasts: dict = field(default_factory=dict)
    inits: dict = field(default_factory=dict)
    errors: dict = field(default_factory=dict)
    standardizers: dict = field(default_factory=dict)


Z500_BOXES = {
    # key: list of (sign, lat0, lat1, lon0, lon1) in degrees east (-180..180)
    "epo": [(+1, 20, 35, -160, -125), (-1, 55, 65, -160, -125)],
    "wcr": [(+1, 35, 50, -130, -115)],
    "goa": [(+1, 45, 60, -160, -135)],
}


def z500_box_raw(z, lat, lon, key):
    """Raw box combination (metres) from height fields [..., ny, nx]."""
    lat = np.asarray(lat, dtype=float)
    lon = ((np.asarray(lon, dtype=float) + 180.0) % 360.0) - 180.0
    total = 0.0
    for sign, la0, la1, lo0, lo1 in Z500_BOXES[key]:
        ys = (lat >= la0 - 1e-6) & (lat <= la1 + 1e-6)
        xs = (lon >= lo0 - 1e-6) & (lon <= lo1 + 1e-6)
        sub = np.asarray(z, dtype=float)[..., ys, :][..., :, xs]
        w = np.cos(np.radians(lat[ys]))[:, None] * np.ones(xs.sum())[None, :]
        total = total + sign * (sub * w).sum(axis=(-2, -1)) / w.sum()
    return total


WEST_URL = BUCKET + "analogs/z500_west_daily.npz"


def aleu_raw(z, lat, lon, zw, lat_w, lon_w):
    """Aleutian heights, raw metres: cosine-weighted mean over 45-60N, 170E-165W.
    The east part (180-165W) comes from the main archive grid z [..., ny, nx]; the west part
    (170-177.5E) from the separate block zw [..., ny_w, nx_w]. Leading dims must match."""
    lat = np.asarray(lat, dtype=float)
    lon = ((np.asarray(lon, dtype=float) + 180.0) % 360.0) - 180.0
    ys = (lat >= 45 - 1e-6) & (lat <= 60 + 1e-6)
    xs = (lon >= -180 - 1e-6) & (lon <= -165 + 1e-6)
    ze = np.asarray(z, dtype=float)[..., ys, :][..., :, xs]
    we = np.cos(np.radians(lat[ys]))[:, None] * np.ones(xs.sum())[None, :]
    lat_w = np.asarray(lat_w, dtype=float)
    zw = np.asarray(zw, dtype=float)
    ww = np.cos(np.radians(lat_w))[:, None] * np.ones(len(lon_w))[None, :]
    return ((ze * we).sum(axis=(-2, -1)) + (zw * ww).sum(axis=(-2, -1))) / (we.sum() + ww.sum())


def load_aleu_history(arch, west):
    """Daily raw Aleutian series from the main archive dict and the west-block file dict."""
    d_e = pd.DatetimeIndex(arch["dates"].astype("int64").astype("datetime64[D]"))
    d_w = pd.DatetimeIndex(west["dates"].astype("int64").astype("datetime64[D]"))
    common = d_e.intersection(d_w)
    if len(common) < 365:
        raise ValueError("the west block and the main archive share too few days")
    ie, iw = d_e.get_indexer(common), d_w.get_indexer(common)
    z = arch["z"][ie].astype(np.float32)
    z[arch["z"][ie] == -32768] = np.nan
    raw = aleu_raw(z, arch["lat"], arch["lon"], west["z"][iw], west["lat"], west["lon"])
    return pd.Series(raw, index=common).dropna()


def load_z500_archive_boxes(arch):
    """dict key -> raw daily Series from the ERA5 archive dict (dates, lat, lon, z int16)."""
    dates = pd.DatetimeIndex(arch["dates"].astype("int64").astype("datetime64[D]"))
    z = arch["z"].astype(np.float32)
    z[arch["z"] == -32768] = np.nan
    out = {}
    for key in Z500_BOXES:
        out[key] = pd.Series(z500_box_raw(z, arch["lat"], arch["lon"], key), index=dates).dropna()
    return out


def _bucket_npz(path, timeout=60):
    meta = _get(BUCKET + path + "latest.json", timeout=30).json()
    data = _get(BUCKET + meta["file"], timeout=timeout).content
    with np.load(io.BytesIO(data)) as f:
        arrs = {k: f[k] for k in f.files}
    return meta, arrs


def mjo_earlier_runs(label, newest_init, n=4, max_back_h=96):
    """Ensemble-mean RMM tracks of up to n runs before newest_init for one MJO model.

    Probes mjo/<key>/runs/<YYYYMMDD_HH>z.npz going back 6 hours at a time. Returns a list of
    (init Timestamp, mean DataFrame with valid, rmm1, rmm2, amp, members DataFrame with valid,
    member, rmm1, rmm2), newest first.
    """
    key = next(k for k, v in MJO_MODELS.items() if v == label)
    out = []
    t = pd.Timestamp(newest_init) - pd.Timedelta(hours=6)
    stop = pd.Timestamp(newest_init) - pd.Timedelta(hours=max_back_h)
    while t >= stop and len(out) < n:
        try:
            r = requests.get(f"{BUCKET}mjo/{key}/runs/{t:%Y%m%d_%H}z.npz", timeout=30)
            if r.status_code == 200:
                with np.load(io.BytesIO(r.content)) as f:
                    valid = pd.DatetimeIndex(f["valid_days"].astype("int64").astype("datetime64[D]"))
                    r1, r2 = f["rmm1"].astype(float), f["rmm2"].astype(float)
                m1, m2 = r1.mean(axis=0), r2.mean(axis=0)
                nm, nd = r1.shape
                mem = pd.DataFrame({"valid": np.tile(valid, nm), "member": np.repeat(np.arange(nm), nd),
                                    "rmm1": r1.ravel(), "rmm2": r2.ravel()})
                out.append((t, pd.DataFrame({"valid": valid, "rmm1": m1, "rmm2": m2,
                                             "amp": np.hypot(m1, m2)}), mem))
        except requests.RequestException:
            pass
        t -= pd.Timedelta(hours=6)
    return out


def load_all(z500_arch=None, derived_url=DERIVED_URL):
    """Fetch every index. Never raises: failures go into Indices.errors."""
    ix = Indices()

    def attempt(key, fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - one source failing must not stop the rest
            ix.errors[key] = f"{type(exc).__name__}: {str(exc)[:200]}"

    # CPC daily AO/NAO/PNA (already standardized) + GEFS forecasts
    for k in ("ao", "nao", "pna"):
        def daily(k=k):
            ix.values[k] = parse_cpc_daily(_get(CPC_DAILY.format(k=k, lev=CPC_LEVEL[k]), 120).text)
        attempt(k, daily)

        def gefs(k=k):
            g = parse_gefs(_get(CPC_GEFS.format(k=k, lev=CPC_LEVEL[k]), 120).text)
            g["model"] = "GEFS"
            ix.forecasts.setdefault(k, []).append(g[["valid", "model", "member", "value"]])
            ix.inits[(k, "GEFS")] = g.attrs["init"]
        attempt(k + "_forecast", gefs)

    def mjo():
        best = None
        for url in MJO_URLS:
            try:
                df = parse_rmm(_get(url, 60).text)
            except Exception:  # noqa: BLE001 - try the next address
                continue
            if best is None or df.index[-1] > best.index[-1]:
                best = df
            if best.index[-1] >= pd.Timestamp.now().normalize() - pd.Timedelta(days=10):
                break
        if best is None:
            raise ValueError("no RMM file could be read")
        ix.mjo = best
        ix.values["mjo"] = best["amp"]
    attempt("mjo", mjo)

    # MJO forecasts the wn2 job computes from ensemble OLR and winds (absent until its projection
    # file exists; models without OLR are simply missing)
    def mjo_forecasts():
        parts = []
        for model, label in MJO_MODELS.items():
            try:
                meta, a = _bucket_npz(f"mjo/{model}/")
            except Exception:  # noqa: BLE001 - this model has no MJO forecast
                continue
            valid = pd.DatetimeIndex(a["valid_days"].astype("int64").astype("datetime64[D]"))
            nm, nd = a["rmm1"].shape
            parts.append(pd.DataFrame({
                "valid": np.tile(valid, nm), "model": label,
                "member": np.repeat(a["members"], nd),
                "rmm1": a["rmm1"].ravel(), "rmm2": a["rmm2"].ravel()}))
            ix.inits[("mjo", label)] = pd.Timestamp(meta["init_utc"]).tz_localize(None)
        if not parts:
            raise ValueError("no MJO forecast files in the bucket yet")
        ix.mjo_fc = pd.concat(parts, ignore_index=True)
    try:
        mjo_forecasts()
    except Exception:  # noqa: BLE001 - optional; the CPC plots still show
        ix.mjo_fc = None


    def oni():
        ix.values["enso"] = monthly_to_daily(parse_oni(_get(ONI_URL).text))
        ix.values["enso3"] = ix.values["enso"]
    attempt("enso", oni)

    for k, sources in MONTHLY_SOURCES.items():
        key = "wpo" if k == "wp" else k

        def monthly(key=key, sources=sources):
            best, errs = None, []
            for url, how, col in sources:
                try:
                    text = _get(url).text
                    ser = parse_tele_column(text, col) if how == "tele" else parse_monthly_table(text)
                except Exception as exc:  # noqa: BLE001 - try the next source
                    errs.append(f"{url.split('/')[2]}: {type(exc).__name__}")
                    continue
                if best is None or ser.index.max() > best.index.max():
                    best = ser
            if best is None:
                raise ValueError("no source could be read (" + "; ".join(errs) + ")")
            d = monthly_to_daily(best)
            if REGISTRY[key].kind == "z":
                st = Standardizer(d.index, d.values)
                d = pd.Series(st.z(d.index, d.values), index=d.index)
            ix.values[key] = d
        attempt(key, monthly)

    def qbo_text(mirror, url, timeout):
        """The job's bucket copy first (NASA's host often times out from the app), then NASA."""
        errs = []
        for u, t in ((BUCKET + "qbo/" + mirror, 30), (url, timeout)):
            try:
                return _get(u, t).text
            except Exception as exc:  # noqa: BLE001
                errs.append(f"{u.split('/')[2]}: {type(exc).__name__}")
        raise ValueError("; ".join(errs))

    def qbo_nasa():
        monthly = parse_qbo_monthly(qbo_text("monthly.txt", NASA_QBO_MONTHLY, 40))
        daily = None
        try:
            daily = parse_qbo_daily(qbo_text("daily.txt", NASA_QBO_DAILY, 40))
        except Exception as exc:  # noqa: BLE001 - the monthly file alone still works
            ix.errors["qbo_daily"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        prof = qbo_profile(monthly, daily)
        u30 = prof[30].dropna()
        old = ix.values.get("qbo")
        if old is None or old.empty or u30.index.max() >= old.index.max():
            ix.values["qbo"] = u30
        ix.values["qbop"] = qbo_phase_codes(prof)
    attempt("qbop", qbo_nasa)

    # Daily 12 UTC analyses saved by the wn2 job; they carry the observed indices past the
    # end of the (hand-built) ERA5 files
    recent = {}

    def recent_load():
        with np.load(io.BytesIO(_get(RECENT_URL, 60).content)) as f:
            d = pd.DatetimeIndex(f["dates"].astype("int64").astype("datetime64[D]"))
            recent["dates"] = d
            for key in Z500_BOXES:
                recent[key] = pd.Series(z500_box_raw(f["z"], f["lat"], f["lon"], key), index=d)
            if "zw" in f.files:
                recent["aleu"] = pd.Series(aleu_raw(f["z"], f["lat"], f["lon"], f["zw"], f["lat_w"], f["lon_w"]),
                                           index=d).dropna()
            for key in defs.INDEX_KEYS:
                if key in f.files:
                    recent[key] = pd.Series(f[key].astype(float), index=d).dropna()
    attempt("analysis_recent", recent_load)
    ix.errors.pop("analysis_recent", None) if not recent else None

    def extend(hist, key):
        add = recent.get(key)
        if add is None or add.empty:
            return hist
        add = add[add.index > hist.index.max()]
        return pd.concat([hist, add]) if len(add) else hist

    # z500 boxes: history from the archive, forecasts from the bucket's model files
    if z500_arch is not None:
        def boxes():
            raw = load_z500_archive_boxes(z500_arch)
            for key, s in raw.items():
                st = Standardizer(s.index, s.values, detrend=True)
                ix.standardizers[key] = st
                full = extend(s, key)
                ix.values[key] = pd.Series(st.z(full.index, full.values), index=full.index)
        attempt("epo", boxes)

        def aleu_hist():
            with np.load(io.BytesIO(_get(WEST_URL, 90).content)) as f:
                west = {k: f[k] for k in f.files}
            s = load_aleu_history(z500_arch, west)
            st = Standardizer(s.index, s.values, detrend=True)
            ix.standardizers["aleu"] = st
            full = extend(s, "aleu")
            ix.values["aleu"] = pd.Series(st.z(full.index, full.values), index=full.index)
        attempt("aleu", aleu_hist)
        for model, label in Z500_MODELS.items():
            def z5(model=model, label=label):
                meta, a = _bucket_npz(f"z500/{model}/")
                valid = pd.DatetimeIndex(a["valid_days"].astype("int64").astype("datetime64[D]"))
                for key in Z500_BOXES:
                    if key not in ix.standardizers:
                        continue
                    raw = z500_box_raw(a["z"], a["lat"], a["lon"], key)     # [member, day]
                    zz = np.vstack([ix.standardizers[key].z(valid, row) for row in raw])
                    ix.forecasts.setdefault(key, []).append(_long(zz, valid, label))
                    ix.inits[(key, label)] = pd.Timestamp(meta["init_utc"]).tz_localize(None)
                if "aleu" in ix.standardizers and "zw" in a:
                    raw = aleu_raw(a["z"], a["lat"], a["lon"], a["zw"], a["lat_w"], a["lon_w"])
                    zz = np.vstack([ix.standardizers["aleu"].z(valid, row) for row in raw])
                    ix.forecasts.setdefault("aleu", []).append(_long(zz, valid, label))
                    ix.inits[("aleu", label)] = pd.Timestamp(meta["init_utc"]).tz_localize(None)
            attempt(f"z500_{model}", z5)

    # Torque and jets: ERA5 history + job forecasts
    def derived():
        with np.load(io.BytesIO(_get(derived_url, 180).content)) as f:
            dates = pd.DatetimeIndex(f["dates"].astype("int64").astype("datetime64[D]"))
            for key in defs.INDEX_KEYS:
                if key in f.files:
                    s = pd.Series(f[key].astype(float), index=dates).dropna()
                    if len(s) < 365:
                        continue
                    st = Standardizer(s.index, s.values)
                    ix.standardizers[key] = st
                    full = extend(s, key)
                    ix.values[key] = pd.Series(st.z(full.index, full.values), index=full.index)
    attempt("eamt", derived)
    for model, label in Z500_MODELS.items():
        def der_fc(model=model, label=label):
            meta, a = _bucket_npz(f"indices/{model}/")
            valid = pd.DatetimeIndex(a["valid_days"].astype("int64").astype("datetime64[D]"))
            for key in defs.INDEX_KEYS:
                if key not in a or key not in ix.standardizers:
                    continue
                raw = np.asarray(a[key], dtype=float)
                if not np.isfinite(raw).any():
                    continue
                zz = np.vstack([ix.standardizers[key].z(valid, row) for row in raw])
                ix.forecasts.setdefault(key, []).append(_long(zz, valid, label))
                ix.inits[(key, label)] = pd.Timestamp(meta["init_utc"]).tz_localize(None)
        attempt(f"indices_{model}", der_fc)

    ix.forecasts = {k: pd.concat(v, ignore_index=True) for k, v in ix.forecasts.items() if v}
    # Errors that a later source fixed (e.g. archive boxes) are not errors
    for k in list(ix.errors):
        if k in ix.values:
            ix.errors.pop(k)
    return ix


def _long(zz, valid, label):
    m, d = zz.shape
    return pd.DataFrame({"valid": np.tile(valid.values, m), "model": label,
                         "member": np.repeat(np.arange(m), d), "value": zz.ravel()})


# ---------------------------------------------------------------------------
# Categories
# ---------------------------------------------------------------------------

def category_series(ix, key, thr=0.5, mjo_min_amp=1.0):
    """Daily Series of category labels for one index."""
    info = REGISTRY[key]
    if info.kind == "mjo":
        df = ix.mjo
        lab = np.where(df["amp"] < mjo_min_amp, MJO_CATS[0],
                       np.array([f"Phase {int(p)}" for p in df["phase"]]))
        return pd.Series(lab, index=df.index)
    s = ix.values[key]
    return pd.Series(categorize(key, s.values, thr), index=s.index)


def categorize(key, v, thr=0.5):
    info = REGISTRY[key]
    v = np.asarray(v, dtype=float)
    if info.kind == "enso":
        out = np.full(v.shape, "Neutral", dtype=object)
        out[v <= -0.5] = ENSO_CATS[1]
        out[v <= -1.0] = ENSO_CATS[0]
        out[v >= 0.5] = ENSO_CATS[3]
        out[v >= 1.0] = ENSO_CATS[4]
        return out
    if info.kind == "enso3":
        return np.where(v >= 0.5, ENSO3_CATS[2], np.where(v <= -0.5, ENSO3_CATS[0], ENSO3_CATS[1])).astype(object)
    if info.kind == "qbo":
        return np.where(v < 0, "Easterly", "Westerly").astype(object)
    if info.kind == "qbop":
        codes = np.nan_to_num(v, nan=0).astype(int).clip(0, 3)
        return np.array(QBOP_CATS, dtype=object)[codes]
    t = info.thr if info.kind == "raw" else thr
    return np.where(v > t, "Positive", np.where(v < -t, "Negative", "Neutral")).astype(object)


# ---------------------------------------------------------------------------
# Precipitation outcome
# ---------------------------------------------------------------------------

def regional_daily_precip(station_ids, start="1950-01-01", parquet_glob="daily_*.parquet"):
    """Daily mean precipitation (inches) over the stations that reported, and their count."""
    import duckdb
    ids = ", ".join(f"'{s}'" for s in sorted(set(station_ids)))
    sql = f"""
        WITH raw AS (
            SELECT CAST(date AS DATE) AS d,
                CASE
                    WHEN precip IS NULL OR TRIM(CAST(precip AS VARCHAR)) IN ('', 'M') THEN NULL
                    WHEN TRIM(CAST(precip AS VARCHAR)) = 'T' THEN 0.0
                    ELSE TRY_CAST(TRIM(REGEXP_REPLACE(CAST(precip AS VARCHAR), '[AS]$', '')) AS DOUBLE)
                END AS p
            FROM read_parquet('{parquet_glob}', union_by_name=true)
            WHERE station_id IN ({ids}) AND CAST(date AS DATE) >= DATE '{start}'
        )
        SELECT d, AVG(p) AS p, COUNT(*) AS n FROM raw
        WHERE p IS NOT NULL AND p >= 0 AND p < 25 GROUP BY d ORDER BY d
    """
    con = duckdb.connect()
    try:
        df = con.execute(sql).df()
    finally:
        con.close()
    df["d"] = pd.to_datetime(df["d"])
    df = df.set_index("d")
    days = pd.date_range(df.index.min(), df.index.max(), freq="D")
    df = df.reindex(days)
    # Days with very few reports compared with the usual network are unreliable
    med = df["n"].rolling(365, min_periods=30, center=True).median()
    df.loc[df["n"] < np.maximum(3, 0.3 * med), "p"] = np.nan
    return df


@dataclass
class Outcome:
    days: pd.DatetimeIndex
    obs: np.ndarray           # window total (in)
    clim: np.ndarray          # normal window total (in)
    lag: int
    window: int


def make_outcome(daily, lag, window):
    """Precipitation over [t+lag, t+lag+window-1] for every day t, and its normal."""
    p = daily["p"].to_numpy(dtype=float)
    n = len(p)
    ok = np.isfinite(p)
    c = np.concatenate([[0.0], np.cumsum(np.where(ok, p, 0.0))])
    k = np.concatenate([[0], np.cumsum(ok)])
    t = np.arange(n)
    a, b = t + lag, t + lag + window
    inside = b <= n
    obs = np.full(n, np.nan)
    cnt = np.zeros(n)
    obs[inside] = c[b[inside]] - c[a[inside]]
    cnt[inside] = k[b[inside]] - k[a[inside]]
    obs[cnt < window] = np.nan
    days = daily.index
    good = np.isfinite(obs)
    X = _design(days, 4)
    coef, *_ = np.linalg.lstsq(X[good], obs[good], rcond=None)
    clim = np.maximum(X @ coef, 0.002 * window)
    return Outcome(days, obs, clim, lag, window)


# ---------------------------------------------------------------------------
# Composites
# ---------------------------------------------------------------------------

def episodes(mask_days, gap=3):
    """Number of separate runs among the matched days (a gap over `gap` days starts a new one)."""
    d = np.flatnonzero(mask_days)
    if len(d) == 0:
        return 0
    return int(1 + (np.diff(d) > gap).sum())


def _ratio(out, m):
    o = out.obs[m]
    if len(o) == 0:
        return np.nan
    return float(o.sum() / out.clim[m].sum())


def condition_mask(ix, out, cond, thr, mjo_min_amp):
    """Boolean array on out.days for one condition {key, cats}."""
    cs = category_series(ix, cond["key"], thr, mjo_min_amp).reindex(out.days)
    return cs.isin(cond["cats"]).to_numpy()


def season_mask(out, months, years):
    idx = out.days
    return (np.isin(idx.month, months) & (idx.year >= years[0]) & (idx.year <= years[1])
            & np.isfinite(out.obs))


def composite_steps(ix, out, conds, months, years, thr=0.5, mjo_min_amp=1.0,
                    n_perm=400, seed=0):
    """One row per cumulative step: all season days, then each condition added in turn."""
    S = season_mask(out, months, years)
    rng = np.random.default_rng(seed)
    n = len(S)
    base_above = float((out.obs[S] > out.clim[S]).mean()) if S.any() else np.nan
    rows = [{"step": "All days in season", "days": int(S.sum()), "episodes": episodes(S),
             "pct_normal": 100.0 * _ratio(out, S), "above_normal_pct": 100 * base_above,
             "p_value": np.nan, "chance_lo": np.nan, "chance_hi": np.nan, "prev_pct": np.nan,
             "p_added": np.nan, "added_lo": np.nan, "added_hi": np.nan, "mask": S}]
    C = np.ones(n, dtype=bool)
    lo_shift = min(365, n // 4)
    for cond in conds:
        prev = C & S                                   # the row above
        r_prev = _ratio(out, prev)
        K = condition_mask(ix, out, cond, thr, mjo_min_amp)
        C = C & K
        M = C & S
        r = _ratio(out, M)
        # Added-condition test: keep the row above fixed and shift only this condition's own days,
        # so the question is whether this condition changes things among the days already selected.
        p_add, add_lo, add_hi = np.nan, np.nan, np.nan
        if M.sum() >= 3 and np.isfinite(r) and r > 0 and np.isfinite(r_prev) and r_prev > 0:
            nadd = []
            for _ in range(n_perm):
                sh = int(rng.integers(lo_shift, n - lo_shift))
                mm = np.roll(K, sh) & prev
                if mm.sum() >= 3:
                    v = _ratio(out, mm)
                    if np.isfinite(v) and v > 0:
                        nadd.append(v)
            if len(nadd) >= 50:
                nadd = np.array(nadd)
                obs = np.log(r / r_prev)
                p_add = float((np.abs(np.log(nadd / r_prev)) >= abs(obs)).mean())
                add_lo, add_hi = np.percentile(nadd, [5, 95]) * 100
        null = []
        if M.sum() >= 3 and np.isfinite(r):
            for _ in range(n_perm):
                sh = int(rng.integers(lo_shift, n - lo_shift))
                mm = np.roll(C, sh) & S
                if mm.sum() >= 3:
                    null.append(_ratio(out, mm))
        null = np.array([v for v in null if np.isfinite(v) and v > 0])
        if len(null) >= 50 and r > 0:
            p = float((np.abs(np.log(null)) >= abs(np.log(r))).mean())
            lo, hi = np.percentile(null, [5, 95]) * 100
        else:
            p, lo, hi = np.nan, np.nan, np.nan
        label = REGISTRY[cond["key"]].name + ": " + ", ".join(cond["cats"])
        rows.append({"step": "+ " + label, "days": int(M.sum()), "episodes": episodes(M),
                     "pct_normal": 100 * r if np.isfinite(r) else np.nan,
                     "above_normal_pct": 100 * float((out.obs[M] > out.clim[M]).mean()) if M.any() else np.nan,
                     "p_value": p, "chance_lo": lo, "chance_hi": hi,
                     "prev_pct": 100 * r_prev if np.isfinite(r_prev) else np.nan,
                     "p_added": p_add, "added_lo": add_lo, "added_hi": add_hi, "mask": M})
    return rows


def mjo_phase_table(ix, out, extras, months, years, thr=0.5, mjo_min_amp=1.0, n_perm=200):
    """% of normal for each MJO phase 1-8 (amplitude at least mjo_min_amp) and for weak-MJO days
    (phase 0), optionally only on days that also match every condition in extras ([{key, cats}, ...])."""
    rows = []
    for ph in range(0, 9):                                  # 0 = weak MJO (amplitude below the minimum)
        conds = [c for c in extras if c["cats"]] + [{"key": "mjo", "cats": [MJO_CATS[0] if ph == 0 else f"Phase {ph}"]}]
        r = composite_steps(ix, out, conds, months, years, thr, mjo_min_amp, n_perm=n_perm)[-1]
        rows.append({"phase": ph, "days": r["days"], "episodes": r["episodes"],
                     "pct_normal": r["pct_normal"], "above_normal_pct": r["above_normal_pct"],
                     "p_value": r["p_value"]})
    return pd.DataFrame(rows)


def matched_episodes(out, mask, gap=3, limit=60):
    """Table of the separate episodes among the matched days."""
    d = np.flatnonzero(mask)
    if len(d) == 0:
        return pd.DataFrame()
    groups = np.split(d, np.flatnonzero(np.diff(d) > gap) + 1)
    rows = []
    for g in groups:
        o, c = out.obs[g].sum(), out.clim[g].sum()
        rows.append({"start": out.days[g[0]].date(), "end": out.days[g[-1]].date(), "days": len(g),
                     "pct_normal": 100 * o / c if c > 0 else np.nan,
                     "window_precip_in": out.obs[g].mean()})
    return pd.DataFrame(rows).sort_values("start", ascending=False).head(limit)


def _codes(labels, cats):
    """Integer code of each label in cats; -1 for anything else (missing days)."""
    lut = {c: i for i, c in enumerate(cats)}
    return np.array([lut.get(v, -1) for v in labels], dtype=np.int64)


def cell_shift_test(out, code, S, n_cells, n_perm=300, seed=0, min_days=3):
    """p-value of every cell's % of normal against shifted copies of the whole category series.

    code: int array on out.days (cell number, -1 = no cell). Shifting all codes together by a
    year or more keeps how long each phase lasts and how phases follow one another, so the test
    allows for day-to-day autocorrelation. Returns (ratio, p) arrays of length n_cells.
    """
    obs, clim = out.obs, out.clim
    n = len(code)

    def sums(c):
        sel = S & (c >= 0)
        cc = c[sel]
        cnt = np.bincount(cc, minlength=n_cells)
        o = np.bincount(cc, weights=obs[sel], minlength=n_cells)
        k = np.bincount(cc, weights=clim[sel], minlength=n_cells)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where((cnt >= min_days) & (k > 0), o / k, np.nan)
        return r

    ratio = sums(code)
    lo_shift = min(365, n // 4)
    if n_perm <= 0 or n - 2 * lo_shift < 1:
        return ratio, np.full(n_cells, np.nan)
    rng = np.random.default_rng(seed)
    null = np.vstack([sums(np.roll(code, int(rng.integers(lo_shift, n - lo_shift))))
                      for _ in range(n_perm)])
    with np.errstate(invalid="ignore", divide="ignore"):
        ln = np.abs(np.log(null))
        lr = np.abs(np.log(ratio))
    good = np.isfinite(ln) & (null > 0)
    ntot = good.sum(axis=0)
    hits = (good & (ln >= lr[None, :])).sum(axis=0)
    p = np.where((ntot >= 50) & np.isfinite(lr) & (ratio > 0), hits / np.maximum(ntot, 1), np.nan)
    return ratio, p


def phase_grid(ix, out, key_a, key_b, months, years, thr=0.5, mjo_min_amp=1.0, base_mask=None,
               n_perm=300):
    """% of normal for every pair of categories of two indices, with a shift-test p-value per cell."""
    S = season_mask(out, months, years)
    if base_mask is not None:
        S = S & base_mask
    cats_a, cats_b = categories(key_a), categories(key_b)
    ia = _codes(category_series(ix, key_a, thr, mjo_min_amp).reindex(out.days).to_numpy(), cats_a)
    ib = _codes(category_series(ix, key_b, thr, mjo_min_amp).reindex(out.days).to_numpy(), cats_b)
    code = np.where((ia >= 0) & (ib >= 0), ia * len(cats_b) + ib, -1)
    _, p = cell_shift_test(out, code, S, len(cats_a) * len(cats_b), n_perm=n_perm)
    rows = []
    for i, a in enumerate(cats_a):
        for j, b in enumerate(cats_b):
            m = S & (code == i * len(cats_b) + j)
            rows.append({"a": a, "b": b, "days": int(m.sum()), "episodes": episodes(m),
                         "pct_normal": 100 * _ratio(out, m) if m.sum() else np.nan,
                         "p_value": p[i * len(cats_b) + j]})
    return pd.DataFrame(rows)


LEAD_WEEKS = ["Week 1 (days 0-6)", "Week 2 (days 7-13)", "Week 3 (days 14-20)", "Week 4 (days 21-27)"]


def lead_grid(ix, daily, key, months, years, thr=0.5, mjo_min_amp=1.0, base_mask_fn=None, n_perm=300):
    """% of normal in each of the four weeks after days in each category of one index.

    daily: the regional daily precipitation frame (as for make_outcome). base_mask_fn(out), if
    given, returns an extra day mask on out.days (for 'only days matching the conditions')."""
    cats = categories(key)
    rows = []
    for w, label in enumerate(LEAD_WEEKS):
        out = make_outcome(daily, 7 * w, 7)
        S = season_mask(out, months, years)
        if base_mask_fn is not None:
            S = S & base_mask_fn(out)
        code = _codes(category_series(ix, key, thr, mjo_min_amp).reindex(out.days).to_numpy(), cats)
        _, p = cell_shift_test(out, code, S, len(cats), n_perm=n_perm, seed=w)
        for i, a in enumerate(cats):
            m = S & (code == i)
            rows.append({"a": a, "b": label, "days": int(m.sum()), "episodes": episodes(m),
                         "pct_normal": 100 * _ratio(out, m) if m.sum() else np.nan,
                         "p_value": p[i]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------

def predictor_frame(ix, out, keys):
    """Continuous predictors on out.days. MJO enters as RMM1 and RMM2."""
    cols = {}
    for k in keys:
        if k == "mjo" and ix.mjo is not None:
            m = ix.mjo.reindex(out.days)
            cols["MJO RMM1"] = m["rmm1"].to_numpy()
            cols["MJO RMM2"] = m["rmm2"].to_numpy()
        elif k in ix.values:
            cols[REGISTRY[k].name] = ix.values[k].reindex(out.days).to_numpy()
    return pd.DataFrame(cols, index=out.days)


def regression(ix, out, keys, months, years, interaction=None, n_boot=300, seed=0):
    """OLS of (window precip - normal) on standardized predictors over the season days.

    Coefficients are expressed as % of normal per +1 standard deviation, with 5-95%
    ranges from resampling whole seasons. Returns (table, r2, n_days, n_seasons).
    """
    X = predictor_frame(ix, out, keys)
    if interaction and all(REGISTRY[k].name in X.columns for k in interaction):
        a, b = (REGISTRY[k].name for k in interaction)
        za = (X[a] - X[a].mean()) / X[a].std()
        zb = (X[b] - X[b].mean()) / X[b].std()
        X[f"{a} × {b}"] = za * zb
    S = season_mask(out, months, years) & X.notna().all(axis=1).to_numpy()
    if S.sum() < 200 or X.shape[1] == 0:
        raise ValueError("Not enough days with every chosen index to fit.")
    Xs = X[S]
    Z = ((Xs - Xs.mean()) / Xs.std()).to_numpy()
    y = (out.obs - out.clim)[S]
    scale = out.clim[S].mean()
    A = np.column_stack([np.ones(len(Z)), Z])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    r2 = 1 - resid.var() / y.var()
    d = out.days[S]
    season = d.year + (d.month >= 8)
    groups = pd.Index(season).unique()
    rng = np.random.default_rng(seed)
    pos = {g: np.flatnonzero(season == g) for g in groups}
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(groups, len(groups), replace=True)
        rows = np.concatenate([pos[g] for g in pick])
        b, *_ = np.linalg.lstsq(A[rows], y[rows], rcond=None)
        boots.append(b)
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [5, 95], axis=0)
    tab = pd.DataFrame({
        "predictor": X.columns,
        "pct_per_sd": 100 * beta[1:] / scale,
        "lo": 100 * lo[1:] / scale,
        "hi": 100 * hi[1:] / scale,
    })
    tab["clear"] = (tab["lo"] > 0) | (tab["hi"] < 0)
    return tab, float(r2), int(S.sum()), len(groups)


# ---------------------------------------------------------------------------
# Current state and forecast state
# ---------------------------------------------------------------------------

def latest(ix, key):
    """(date, value) of the newest observation, or (None, None)."""
    if key == "mjo" and ix.mjo is not None and len(ix.mjo):
        r = ix.mjo.iloc[-1]
        return ix.mjo.index[-1], (int(r["phase"]), float(r["amp"]))
    s = ix.values.get(key)
    if s is None or s.empty:
        return None, None
    return s.index[-1], float(s.iloc[-1])


def forecast_summary(ix, key):
    """DataFrame(valid, model, mean, p10, p90, members) of the forecasts for one index."""
    f = ix.forecasts.get(key)
    if f is None or f.empty:
        return pd.DataFrame()
    g = f.groupby(["valid", "model"])["value"]
    out = pd.DataFrame({"mean": g.mean(), "p10": g.quantile(0.1), "p90": g.quantile(0.9),
                        "members": g.size()}).reset_index()
    return out


def mjo_forecast_vector(ix, day):
    """(rmm1, rmm2, [model names]) averaged over members, then models, for one day; or None."""
    fc = ix.mjo_fc
    if fc is None or fc.empty:
        return None
    day = pd.Timestamp(day).normalize()
    last = fc["valid"].max()
    if day > last and (day - last).days <= 1:       # a 12Z run ends a day short of +14: use its last day
        day = last
    hit = fc[fc["valid"] == day]
    if hit.empty:
        return None
    per = hit.groupby("model")[["rmm1", "rmm2"]].mean()
    return float(per["rmm1"].mean()), float(per["rmm2"].mean()), sorted(per.index)


def state_on(ix, key, day, thr=0.5, mjo_min_amp=1.0):
    """(category, value, how) for an index on `day`: observed, forecast mean, or persisted."""
    day = pd.Timestamp(day).normalize()
    info = REGISTRY[key]
    if key == "mjo":
        have = ix.mjo is not None and not ix.mjo.empty
        if not have or ix.mjo.index[-1] < day:
            fv = mjo_forecast_vector(ix, day)
            if fv is not None:
                ph, amp = mjo_defs.phase_amp(fv[0], fv[1])
                cat = MJO_CATS[0] if amp < mjo_min_amp else f"Phase {int(ph)}"
                return cat, float(amp), "forecast (" + ", ".join(fv[2]) + ")"
        if not have:
            return None, None, "missing"
        hit = ix.mjo.loc[:day]
        if hit.empty:
            return None, None, "missing"
        r = hit.iloc[-1]
        if (day - hit.index[-1]).days > max_age_days("mjo"):
            return None, None, f"stale (last {hit.index[-1]:%b %d, %Y})"
        cat = MJO_CATS[0] if r["amp"] < mjo_min_amp else f"Phase {int(r['phase'])}"
        how = "observed" if hit.index[-1] == day else f"persisted from {hit.index[-1]:%b %d}"
        return cat, float(r["amp"]), how
    s = ix.values.get(key)
    if s is not None and day in s.index:
        v = float(s.loc[day])
        return categorize(key, [v], thr)[0], v, "observed"
    fs = forecast_summary(ix, key)
    if not fs.empty:
        fday = fs["valid"].max()
        hit = fs[fs["valid"] == (fday if day > fday and (day - fday).days <= 1 else day)]
        if not hit.empty:
            v = float(hit["mean"].mean())
            return categorize(key, [v], thr)[0], v, "forecast (" + ", ".join(sorted(hit["model"])) + ")"
    if s is not None and not s.empty:
        past = s.loc[:day]
        if not past.empty:
            if (day - past.index[-1]).days > max_age_days(key):
                return None, None, f"stale (last {past.index[-1]:%b %d, %Y})"
            v = float(past.iloc[-1])
            return categorize(key, [v], thr)[0], v, f"persisted from {past.index[-1]:%b %d}"
    return None, None, "missing"
