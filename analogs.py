"""
analogs.py - 500 hPa analog search for the California Climate Analysis app.

Finds the dates in the ERA5 record whose 500 hPa height anomaly pattern best
matches a target pattern (an AIFS forecast field, or a past date for testing),
then labels each analog with the MJO state and, in app.py, what California got.

Nothing here imports Streamlit, so it can be tested on its own.

DATA
  The ERA5 record is not fetched while the app runs. build_z500_archive.py makes
  one small file (daily 12 UTC 500 hPa height on a 2.5 degree grid, 1940 to
  now) and this module reads it. See that script for how to build and host it.

  Archive file (.npz):
      dates  int32   days since 1970-01-01
      lat    float32 ascending
      lon    float32 ascending, degrees east (-180..180)
      z      int16   [time, lat, lon] 500 hPa geopotential height in metres;
                     -32768 marks missing

METHOD
  1. Anomaly = height minus a smooth day-of-year climatology (3 harmonics fitted
     to 1991-2020), so matching does not just pick the same season.
  2. Optional per-gridpoint linear detrend, because 500 hPa heights have risen
     over the record and would otherwise favour recent dates.
  3. Score every day: cos(latitude)-weighted anomaly pattern correlation, RMSE
     and amplitude ratio over the chosen domain.
  4. Pick the best days, skipping days within min_sep_days of an already picked
     day, so the list is not five consecutive days of one storm.
"""

import io
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

APP_DIR = Path(__file__).resolve().parent
ARCHIVE_NAME = "z500_12z_daily.npz"
ARCHIVE_URL = "https://storage.googleapis.com/cawn2/analogs/" + ARCHIVE_NAME
MISSING_Z = -32768

BASE_PERIOD = (1991, 2020)
HARMONICS = 3

# BoM publishes the Wheeler-Hendon RMM index back to 1974 as a text file.
MJO_URL = "https://www.bom.gov.au/clim_data/IDCKGEM000/rmm.74toRealtime.txt"
MJO_URL_OLD = "http://www.bom.gov.au/climate/mjo/graphics/rmm.74toRealtime.txt"   # stopped Feb 2024

# Named analysis domains: (lat_min, lat_max, lon_min, lon_max), degrees east.
DOMAINS = {
    "Northeast Pacific to West Coast (25-55N, 170-110W)": (25, 55, -170, -110),
    "North Pacific to North America (20-65N, 180-90W)": (20, 65, -180, -90),
    "West Coast (30-50N, 140-110W)": (30, 50, -140, -110),
}


# ---------------------------------------------------------------------------
# Loading the archive
# ---------------------------------------------------------------------------

def archive_candidates():
    """Places to look for the archive, in order: env var, the bucket (the copy kept up to date), then a
    local file in the working or app folder (offline use). A copy committed with the app goes stale,
    so it only counts when the bucket cannot be reached."""
    out = []
    env = os.environ.get("ACIS_Z500_ARCHIVE")
    if env:
        out.append(env)
    out.append(ARCHIVE_URL)
    out.append(str(Path.cwd() / ARCHIVE_NAME))
    out.append(str(APP_DIR / ARCHIVE_NAME))
    return out


def check_archive(arch):
    """Refuse an archive whose fields are flat east-west or north-south (a build bug)."""
    z = arch["z"]
    sample = z[:: max(1, len(z) // 200)].astype(float)
    sample[sample == MISSING_Z] = np.nan
    across_lon = float(np.nanmean(np.nanstd(sample, axis=2)))
    across_lat = float(np.nanmean(np.nanstd(sample, axis=1)))
    if across_lon < 1.0 or across_lat < 1.0:
        raise ValueError(
            "The 500 hPa archive is not usable: its fields do not vary like real heights "
            f"(spread across longitude {across_lon:.2f} m, across latitude {across_lat:.2f} m). "
            "It was probably built incorrectly. Rebuild it with build_z500_archive_arco.py "
            "(current version) or build_z500_archive.py."
        )


def load_archive(source=None):
    """Return (archive dict, where it came from). Raises FileNotFoundError if none works."""
    errors = []
    for src in ([source] if source else archive_candidates()):
        try:
            if str(src).startswith("http"):
                resp = requests.get(src, timeout=120)
                resp.raise_for_status()
                handle = io.BytesIO(resp.content)
            elif Path(src).exists():
                handle = src
            else:
                errors.append(f"{src}: not found")
                continue
            with np.load(handle) as z:
                arch = {k: z[k] for k in ("dates", "lat", "lon", "z")}
            check_archive(arch)
            return arch, str(src)
        except Exception as exc:  # noqa: BLE001 - try the next place
            errors.append(f"{src}: {exc}")
    raise FileNotFoundError(
        "No 500 hPa archive found. Build it with build_z500_archive.py and put "
        + ARCHIVE_NAME + " next to app.py, or upload it to the cawn2 bucket under "
        "analogs/. Tried: " + "; ".join(errors)
    )


# ---------------------------------------------------------------------------
# Climatology, anomalies, trend
# ---------------------------------------------------------------------------

def _float_doy(dates):
    """Day of year on a 365-day calendar; Feb 29 sits halfway between Feb 28 and Mar 1."""
    idx = pd.DatetimeIndex(dates)
    doy = idx.dayofyear.to_numpy().astype(float)
    leap = idx.is_leap_year
    feb29 = leap & (idx.month == 2) & (idx.day == 29)
    doy = np.where(leap & (idx.month > 2), doy - 1.0, doy)
    doy = np.where(feb29, 59.5, doy)
    return doy


def _design(dates, harmonics=HARMONICS):
    theta = 2.0 * np.pi * (_float_doy(dates) - 0.5) / 365.0
    cols = [np.ones(len(theta))]
    for k in range(1, harmonics + 1):
        cols += [np.cos(k * theta), np.sin(k * theta)]
    return np.column_stack(cols)


def _year_frac(dates):
    d = np.asarray(dates).astype("datetime64[D]")
    years = d.astype("datetime64[Y]")
    frac = (d - years.astype("datetime64[D]")).astype(float) / 365.25
    return years.astype(int) + 1970 + frac


@dataclass
class Prepared:
    dates: np.ndarray        # datetime64[D], [t]
    lat: np.ndarray          # [ny]
    lon: np.ndarray          # [nx]
    anom: np.ndarray         # float32 [t, ny, nx], NaN where missing
    coef: np.ndarray         # climatology harmonics, [1+2K, ny*nx]
    trend: tuple             # (intercept, slope) per point, each [ny*nx]; or None
    stride: int
    detrended: bool


def prepare(arch, stride=1, detrend=True, base=BASE_PERIOD, harmonics=HARMONICS):
    """Turn the archive into anomalies on the (optionally thinned) grid."""
    dates = arch["dates"].astype("int64").astype("datetime64[D]")
    lat = np.asarray(arch["lat"], dtype=float)[::stride]
    lon = np.asarray(arch["lon"], dtype=float)[::stride]
    z = arch["z"][:, ::stride, ::stride]
    nt, ny, nx = z.shape
    flat = z.reshape(nt, ny * nx)
    zf = np.where(flat == MISSING_Z, np.nan, flat.astype(np.float32))

    years = pd.DatetimeIndex(dates).year.to_numpy()
    in_base = (years >= base[0]) & (years <= base[1])
    complete = ~np.isnan(zf).any(axis=1)
    fit_rows = in_base & complete
    if fit_rows.sum() < 365:
        raise ValueError(
            f"Only {int(fit_rows.sum())} complete days in {base[0]}-{base[1]}; "
            "cannot build a climatology."
        )
    X = _design(dates, harmonics)
    coef, *_ = np.linalg.lstsq(X[fit_rows], zf[fit_rows].astype(np.float64), rcond=None)

    anom = np.empty_like(zf)
    for s in range(0, nt, 2000):
        e = min(s + 2000, nt)
        anom[s:e] = zf[s:e] - (X[s:e] @ coef).astype(np.float32)

    trend = None
    if detrend:
        t = _year_frac(dates)
        ok = ~np.isnan(anom)
        # Closed-form least squares per gridpoint, ignoring missing days.
        w = ok.astype(np.float64)
        n = w.sum(axis=0)
        tm = (w * t[:, None]).sum(axis=0) / n
        a0 = np.where(ok, anom, 0.0).astype(np.float64)
        ym = a0.sum(axis=0) / n
        dt = (t[:, None] - tm) * w
        slope = (dt * (a0 - ym)).sum(axis=0) / (dt * (t[:, None] - tm)).sum(axis=0)
        intercept = ym - slope * tm
        trend = (intercept, slope)
        for s in range(0, nt, 2000):
            e = min(s + 2000, nt)
            anom[s:e] -= (intercept + slope * t[s:e, None]).astype(np.float32)

    return Prepared(dates, lat, lon, anom.reshape(nt, ny, nx), coef, trend,
                    stride, bool(detrend))


def target_from_field(prep, z_field, date):
    """Anomaly of a forecast height field [ny, nx] (metres) valid on `date`."""
    d = np.array([np.datetime64(pd.Timestamp(date).date(), "D")])
    clim = (_design(d, (prep.coef.shape[0] - 1) // 2) @ prep.coef).reshape(len(prep.lat), len(prep.lon))
    out = np.asarray(z_field, dtype=float) - clim
    if prep.trend is not None:
        t = _year_frac(d)[0]
        icpt, slope = prep.trend
        out = out - (icpt + slope * t).reshape(out.shape)
    return out


def target_from_history(prep, date):
    """Anomaly of an archive date, exactly as it is stored. Raises KeyError if absent."""
    d = np.datetime64(pd.Timestamp(date).date(), "D")
    hit = np.nonzero(prep.dates == d)[0]
    if len(hit) == 0:
        raise KeyError(f"{pd.Timestamp(date).date()} is not in the archive")
    return prep.anom[hit[0]].astype(float)


# ---------------------------------------------------------------------------
# Fetching the AIFS target (from the bucket, written by the wn2 job)
# ---------------------------------------------------------------------------

AIFS_Z500_BASE = "https://storage.googleapis.com/cawn2/z500/aifs-single/"


@dataclass
class AifsZ500:
    """The newest AIFS single run's 12 UTC 500 hPa heights, published by the wn2 job."""
    z: np.ndarray            # [day, lat, lon], metres
    lat: np.ndarray
    lon: np.ndarray
    days: pd.DatetimeIndex   # valid dates (12 UTC)
    init: pd.Timestamp       # model run time, UTC

    def field(self, lat, lon, valid_date):
        """Heights (m) on the given lat x lon grid for one valid date."""
        day = pd.Timestamp(valid_date).normalize()
        where = np.flatnonzero(self.days == day)
        if not len(where):
            raise ValueError(f"The AIFS run from {self.init:%b %d %H}Z has no 12 UTC field for "
                             f"{day:%b %d}. It covers {self.days[0]:%b %d} to {self.days[-1]:%b %d}.")
        iy, ix = [], []
        for vals, axis, out in ((lat, self.lat, iy), (lon, self.lon, ix)):
            for v in vals:
                k = int(np.argmin(np.abs(axis - float(v))))
                if abs(axis[k] - float(v)) > 0.01:
                    raise ValueError(f"The AIFS file has no grid point at {float(v):g}; its grid "
                                     "does not match the ERA5 archive.")
                out.append(k)
        return self.z[where[0]][np.ix_(iy, ix)].astype("float64")


def load_aifs_z500(base=AIFS_Z500_BASE):
    """Newest AIFS single 500 hPa run from the bucket. Raises RuntimeError with a plain message."""
    try:
        meta = requests.get(base + "latest.json", timeout=30)
        if meta.status_code == 404:
            raise RuntimeError("No AIFS 500 hPa file has been published yet (the wn2 job writes "
                               "z500/aifs-single/latest.json).")
        meta.raise_for_status()
        meta = meta.json()
        resp = requests.get("https://storage.googleapis.com/cawn2/" + meta["file"], timeout=60)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach the AIFS file in the bucket ({type(exc).__name__}).") from None
    with np.load(io.BytesIO(resp.content)) as f:
        z, lat, lon = f["z"], f["lat"], f["lon"]
        days = pd.to_datetime(f["valid_days"].astype("int64"), unit="D")
    if z.shape[0] != 1:
        z = z[:1]                                         # single run: the one member
    return AifsZ500(z=z[0].astype("float32"), lat=np.asarray(lat, "float64"),
                    lon=np.asarray(lon, "float64"), days=pd.DatetimeIndex(days),
                    init=pd.Timestamp(meta["init_utc"]).tz_localize(None))


Z500_BASE = "https://storage.googleapis.com/cawn2/z500/"
MEMBER_MODELS = {"WN2": "wn2", "EPS": "eps", "AIFS-ENS": "aifs-ens"}


@dataclass
class MemberZ500:
    """One ensemble's newest run: 12 UTC 500 hPa heights for every member."""
    model: str
    z: np.ndarray            # [member, day, lat, lon], metres
    lat: np.ndarray
    lon: np.ndarray
    days: pd.DatetimeIndex
    init: pd.Timestamp

    @property
    def n_members(self):
        return int(self.z.shape[0])

    def fields(self, lat, lon, valid_date):
        """[member, len(lat), len(lon)] heights (m) for one valid date."""
        day = pd.Timestamp(valid_date).normalize()
        where = np.flatnonzero(self.days == day)
        if not len(where):
            raise ValueError(f"{self.model} has no 12 UTC field for {day:%b %d}.")
        iy, ix = [], []
        for vals, axis, out in ((lat, self.lat, iy), (lon, self.lon, ix)):
            for v in vals:
                k = int(np.argmin(np.abs(axis - float(v))))
                if abs(axis[k] - float(v)) > 0.01:
                    raise ValueError(f"The {self.model} file has no grid point at {float(v):g}; "
                                     "its grid does not match the ERA5 archive.")
                out.append(k)
        return self.z[:, where[0]][:, iy][:, :, ix].astype("float64")


def _parse_member_file(model, content, init):
    with np.load(io.BytesIO(content)) as f:
        z, lat, lon = f["z"], f["lat"], f["lon"]
        days = pd.to_datetime(f["valid_days"].astype("int64"), unit="D")
    if z.ndim == 3:
        z = z[None]
    if z.ndim != 4 or z.shape[1] != len(days):
        raise RuntimeError(f"The {model} file has an unexpected shape {z.shape}; expected "
                           "[member, day, lat, lon].")
    return MemberZ500(model=model, z=z.astype("float32"), lat=np.asarray(lat, "float64"),
                      lon=np.asarray(lon, "float64"), days=pd.DatetimeIndex(days),
                      init=pd.Timestamp(init).tz_localize(None) if pd.Timestamp(init).tzinfo
                      else pd.Timestamp(init))


def load_member_z500(model):
    """Newest member file for 'WN2', 'EPS' or 'AIFS-ENS' from the bucket (z500/<folder>/latest.json).

    The npz needs z [member, day, lat, lon] (a leading member axis is added if missing),
    lat, lon and valid_days (days since 1970-01-01). Raises RuntimeError with a plain message.
    """
    folder = MEMBER_MODELS[model]
    base = f"{Z500_BASE}{folder}/"
    try:
        meta = requests.get(base + "latest.json", timeout=30)
        if meta.status_code == 404:
            raise RuntimeError(f"No {model} 500 hPa file has been published yet "
                               f"(expected z500/{folder}/latest.json).")
        meta.raise_for_status()
        meta = meta.json()
        resp = requests.get("https://storage.googleapis.com/cawn2/" + meta["file"], timeout=120)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach the {model} file in the bucket ({type(exc).__name__}).") from None
    return _parse_member_file(model, resp.content, meta["init_utc"])


def load_member_z500_run(model, init):
    """One earlier run of a member file (z500/<folder>/runs/<YYYYMMDD_HH>z.npz). None if missing."""
    folder = MEMBER_MODELS[model]
    init = pd.Timestamp(init)
    try:
        resp = requests.get(f"{Z500_BASE}{folder}/runs/{init:%Y%m%d_%H}z.npz", timeout=120)
    except requests.RequestException:
        return None
    if resp.status_code != 200:
        return None
    return _parse_member_file(model, resp.content, init)


def rank_members(prep, member_fields, domain, n=3, window_days=183, target_date=None,
                 min_sep_days=5, by="corr"):
    """Run the analog search separately for each member.

    member_fields: [member, lat, lon] on the archive grid already placed in `prep` coordinates
    (NaN outside the domain is fine). Returns one DataFrame with a member column added.
    """
    frames = []
    for m in range(member_fields.shape[0]):
        try:
            tgt = target_from_field(prep, member_fields[m], target_date)
            r = rank_analogs(prep, tgt, domain, n=n, window_days=window_days,
                             target_date=target_date, min_sep_days=min_sep_days, by=by)
        except ValueError:
            continue                                      # a member with missing values
        r.insert(0, "member", m + 1)
        frames.append(r)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def domain_slices(prep, domain):
    """Index arrays for the lat/lon box (lat_min, lat_max, lon_min, lon_max)."""
    la0, la1, lo0, lo1 = domain
    iy = np.nonzero((prep.lat >= la0) & (prep.lat <= la1))[0]
    ix = np.nonzero((prep.lon >= lo0) & (prep.lon <= lo1))[0]
    if len(iy) < 2 or len(ix) < 2:
        raise ValueError("The domain is too small for this grid.")
    return iy, ix


def rank_analogs(prep, target, domain, n=10, window_days=183, target_date=None,
                 min_sep_days=5, by="corr", exclude_date=None):
    """Best-matching days. Returns a DataFrame sorted best first.

    window_days: keep only days within +/- this many days of the target's date of
                 year (183 or more keeps the whole record).
    exclude_date: drop days within min_sep_days of this date (use when the target
                 is itself a date in the archive).
    by: "corr" (higher is better) or "rmse" (lower is better).
    """
    iy, ix = domain_slices(prep, domain)
    sub = prep.anom[:, iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1]
    tgt = np.asarray(target, dtype=float)[iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1]
    if np.isnan(tgt).any():
        raise ValueError("The target field has missing values inside the domain.")

    w = np.cos(np.deg2rad(prep.lat[iy[0]:iy[-1] + 1]))[:, None] * np.ones((1, sub.shape[2]))
    w = (w / w.sum()).reshape(-1)
    A = sub.reshape(sub.shape[0], -1)
    t = tgt.reshape(-1)

    valid = ~np.isnan(A).any(axis=1)
    A0 = np.where(valid[:, None], A, 0.0)
    cross = (A0 * (w * t)).sum(axis=1)
    a2 = (A0 ** 2 * w).sum(axis=1)
    t2 = float((t ** 2 * w).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cross / np.sqrt(a2 * t2)
        rmse = np.sqrt(np.maximum(a2 + t2 - 2.0 * cross, 0.0))
        amp = np.sqrt(a2 / t2)
    corr[~valid] = np.nan

    keep = valid.copy()
    if target_date is not None and window_days < 183:
        d0 = _float_doy([pd.Timestamp(target_date)])[0]
        diff = np.abs(_float_doy(prep.dates) - d0)
        diff = np.minimum(diff, 365.0 - diff)
        keep &= diff <= window_days

    day_num = prep.dates.astype("int64")
    if exclude_date is not None:
        ex = int(np.datetime64(pd.Timestamp(exclude_date).date(), "D").astype("int64"))
        keep &= np.abs(day_num - ex) > min_sep_days

    score = corr if by == "corr" else -rmse
    cand = np.nonzero(keep)[0]
    cand = cand[np.argsort(-score[cand])]

    picked = []
    for i in cand:
        if all(abs(day_num[i] - day_num[j]) > min_sep_days for j in picked):
            picked.append(i)
            if len(picked) >= n:
                break

    out = pd.DataFrame({
        "rank": np.arange(1, len(picked) + 1),
        "date": pd.to_datetime(prep.dates[picked]),
        "corr": corr[picked],
        "rmse_m": rmse[picked],
        "amp_ratio": amp[picked],
        "index": picked,
    })
    return out.reset_index(drop=True)


def analog_field(prep, index):
    return prep.anom[int(index)].astype(float)


def composite(prep, indices):
    """Mean anomaly field of several analogs."""
    return np.nanmean(prep.anom[np.asarray(indices, dtype=int)], axis=0).astype(float)


# ---------------------------------------------------------------------------
# MJO (Wheeler-Hendon RMM, from the Bureau of Meteorology)
# ---------------------------------------------------------------------------

def parse_rmm(text):
    """Parse the BoM RMM text file into a DataFrame indexed by date."""
    rows = []
    for line in text.splitlines():
        f = line.split()
        if len(f) < 7:
            continue
        try:
            y, m, d = int(f[0]), int(f[1]), int(f[2])
            phase = int(float(f[5]))
            amp = float(f[6])
        except ValueError:
            continue
        if amp >= 1e30 or phase == 999 or amp >= 999:
            continue
        rows.append((pd.Timestamp(y, m, d), phase, amp))
    if not rows:
        raise ValueError("No RMM rows found in the file.")
    df = pd.DataFrame(rows, columns=["date", "phase", "amp"]).set_index("date")
    return df[~df.index.duplicated(keep="last")]


def load_mjo(url=MJO_URL):
    try:
        resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        return parse_rmm(resp.text)
    except Exception:  # noqa: BLE001 - fall back to the old address, which is out of date
        resp = requests.get(MJO_URL_OLD, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        return parse_rmm(resp.text)


def mjo_label(mjo, date):
    """'P6 1.4' for an active MJO (amplitude >= 1), 'weak 0.6' otherwise, '' if unknown."""
    if mjo is None:
        return ""
    try:
        row = mjo.loc[pd.Timestamp(date).normalize()]
    except KeyError:
        return ""
    if row["amp"] < 1.0:
        return f"weak {row['amp']:.1f}"
    return f"P{int(row['phase'])} {row['amp']:.1f}"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_pattern_maps(panels, lat, lon, outline=None, zmax=None, ncols=3, height_per_row=300,
                     scale=1.0, unit="m"):
    """Small multiples of 500 hPa anomaly maps.

    panels: list of (title, 2-D anomaly field [ny, nx]). All share one symmetric
    colour scale. outline: optional list of (lat, lon) drawn on every map.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    n = len(panels)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    # scale: divide the fields (metres) by this to show other units, e.g. scale=10, unit="dam".
    panels = [(t, np.asarray(f, dtype=float) / scale) for t, f in panels]
    if zmax is None:
        step, floor = 20.0 / scale, 60.0 / scale
        zmax = max(float(np.nanmax(np.abs(f))) for _, f in panels)
        zmax = max(floor, float(np.ceil(zmax / step) * step))
    hover_fmt = ".0f" if scale == 1 else ".1f"

    fig = make_subplots(rows=nrows, cols=ncols,
                        subplot_titles=[t for t, _ in panels],
                        horizontal_spacing=0.04, vertical_spacing=0.10)
    for k, (_, field) in enumerate(panels):
        r, c = divmod(k, ncols)
        fig.add_trace(
            go.Heatmap(
                z=field, x=lon, y=lat, zmin=-zmax, zmax=zmax, zmid=0,
                colorscale="RdBu_r", zsmooth="best",
                showscale=(k == 0),
                colorbar=dict(title=unit, len=0.6, thickness=12) if k == 0 else None,
                hovertemplate="lon %{x}<br>lat %{y}<br>%{z:" + hover_fmt + "} " + unit + "<extra></extra>",
            ),
            row=r + 1, col=c + 1,
        )
        if outline:
            fig.add_trace(
                go.Scatter(x=[p[1] for p in outline], y=[p[0] for p in outline],
                           mode="lines", line=dict(color="black", width=1.2),
                           hoverinfo="skip", showlegend=False),
                row=r + 1, col=c + 1,
            )
        fig.update_xaxes(range=[float(lon[0]), float(lon[-1])], showticklabels=(r == nrows - 1),
                         row=r + 1, col=c + 1)
        fig.update_yaxes(range=[float(lat[0]), float(lat[-1])], showticklabels=(c == 0),
                         row=r + 1, col=c + 1)
    fig.update_layout(height=height_per_row * nrows + 40, margin=dict(l=10, r=10, t=40, b=10))
    return fig
