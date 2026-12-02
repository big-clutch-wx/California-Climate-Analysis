"""
build_mjo_fields.py - daily ERA5 history of the tropical fields behind the MJO (RMM) index:
outgoing longwave radiation (OLR), 850 hPa and 200 hPa zonal wind, each averaged over
15S-15N on a 2.5 degree longitude grid.

Writes mjo_fields_daily.npz:
    dates  int32 days since 1970-01-01
    olr    [n, 144] W m-2 (positive upward), from ERA5 top net thermal radiation
    u850   [n, 144] m/s
    u200   [n, 144] m/s
    lon    the 144 longitudes (0..357.5)
Run fit_mjo_projection.py on the result; only the projection file it writes goes to the bucket
(this fields file stays on your PC, you need it again when you refresh the fit).

SETUP (same as build_climate_indices.py; keep both in the same folder as
build_z500_archive_arco.py and build_climate_indices.py)
    pip install xarray zarr fsspec aiohttp requests numpy pandas truststore

RUN
    python build_mjo_fields.py --inspect         # list the variables, download nothing
    python build_mjo_fields.py --start 1979      # the MJO record starts in 1979
    python build_mjo_fields.py --olr-nc olr.day.mean.nc --start 1979
        # if the single-level store has no top net thermal radiation, use NOAA's interpolated
        # daily OLR (PSL, olr.day.mean.nc) for the OLR part instead

This can run while build_climate_indices.py is still going (it only reads the same stores).
Completed years are cached in ./era5_mjo_cache/, so it can be stopped and resumed; the newest
year is always read again, so running it later extends the record. The fit uses the last
120 days, so run both scripts again every month or two while forecasts are in use.
"""

import argparse
from pathlib import Path

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

import numpy as np
import pandas as pd

import build_climate_indices as Bd
import build_z500_archive_arco as A
import mjo_defs as M

TTR_NAMES = ("top_net_thermal_radiation", "ttr")


def daily_profile(times, da, tdim, latd, lond, year, scale=1.0):
    """Daily means of the 15S-15N average, [days, 144], for one calendar year."""
    it = np.nonzero(times.year == year)[0]
    if len(it) == 0:
        return None, None
    a, b = int(it[0]), int(it[-1]) + 1
    arr = Bd.read_box(da, tdim, latd, lond, slice(a, b), M.LAT, M.LON)      # [t, lat, lon]
    prof = np.nanmean(arr, axis=1) * scale
    days = times[a:b].normalize()
    df = pd.DataFrame(prof, index=days)
    g = df.groupby(level=0)
    n = g.size()
    keep = n >= 0.8 * n.max()                                                # whole days only
    out = g.mean()[keep]
    return out.index, out.to_numpy(dtype="float32")


def _to_2p5(vals, lon):
    """Box-average longitudes on a 1 degree grid onto the 2.5 degree points 0, 2.5, ... 357.5."""
    lon = np.asarray(lon, dtype=float) % 360
    order = np.argsort(lon)
    lon, vals = lon[order], vals[:, order]
    step = float(np.median(np.diff(lon)))
    w = np.zeros((M.NLON, len(lon)))
    for j in range(M.NLON):
        lo, hi = 2.5 * j - 1.25, 2.5 * j + 1.25
        for i, c in enumerate(lon):
            a, b = c - step / 2, c + step / 2
            for shift in (-360.0, 0.0, 360.0):
                w[j, i] += max(0.0, min(hi, b + shift) - max(lo, a + shift))
    w /= w.sum(axis=1, keepdims=True)
    return vals @ w.T


def olr_from_nc(path):
    """Daily OLR, 15S-15N mean on the 2.5 degree longitudes: (DatetimeIndex, [n, 144]).
    Takes NOAA PSL's 2.5 degree file or the NCEI OLR Daily CDR (1 degree, files OLR-Daily_*.nc)."""
    import xarray as xr

    ds = xr.open_dataset(path)
    da = ds["olr"]
    latn = "lat" if "lat" in da.dims else "latitude"
    lonn = "lon" if "lon" in da.dims else "longitude"
    da = da.sel({latn: slice(-15, 15)} if da[latn].values[0] < da[latn].values[-1] else {latn: slice(15, -15)})
    prof = da.mean(latn)
    lon = np.asarray(prof[lonn].values, dtype=float) % 360
    if prof.shape[1] == M.NLON:
        vals = prof.values[:, np.argsort(lon)]
    elif prof.shape[1] == 360:
        vals = _to_2p5(prof.values, lon)
    else:
        raise SystemExit(f"OLR file {path} has {prof.shape[1]} longitudes, expected {M.NLON} (2.5 degrees) or 360 (1 degree).")
    return pd.DatetimeIndex(prof["time"].values).normalize(), vals.astype("float32")


def olr_from_files(paths):
    """Several OLR files in one series; where files overlap, the later file wins (so list the
    preliminary file last). Prints the bias between files on their overlap."""
    parts = [olr_from_nc(p) for p in paths]
    days, vals = parts[0]
    for (d2, v2), p in zip(parts[1:], paths[1:]):
        both = days.intersection(d2)
        if len(both) > 30:
            a = vals[days.get_indexer(both)]
            b = v2[d2.get_indexer(both)]
            print(f"   overlap with {p}: {len(both)} days, mean difference {np.nanmean(b - a):+.2f} W m-2, "
                  f"correlation {np.corrcoef(a.ravel(), b.ravel())[0, 1]:.4f}")
        keep = ~days.isin(d2)
        days, vals = days[keep].append(d2), np.concatenate([vals[keep], v2])
    order = np.argsort(days.values)
    return days[order], vals[order]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key")
    ap.add_argument("--start", type=int, default=1979)
    ap.add_argument("--end", type=int, default=9999)
    ap.add_argument("--cache", default="era5_mjo_cache")
    ap.add_argument("--out", default="mjo_fields_daily.npz")
    ap.add_argument("--olr-nc", nargs="+", help="NOAA daily OLR file(s) to use instead of ERA5 thermal radiation; several files are joined in order (the later one wins where they overlap)")
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()

    key = A.find_key(args.key)
    pl = A.open_store(Bd.PL_URL, key)
    sfc = Bd.open_optional(Bd.SFC_URL, key)
    if args.inspect:
        for name, ds in (("pressure levels", pl), ("single levels", sfc)):
            if ds is None:
                continue
            t, la, lo = Bd.dims(ds)
            tt = pd.DatetimeIndex(ds[t].values)
            print(f"{name}: variables {sorted(ds.data_vars)}")
            print(f"   time {tt[0]} .. {tt[-1]}; lat {ds[la].values[0]}..{ds[la].values[-1]}; "
                  f"lon {ds[lo].values[0]}..{ds[lo].values[-1]}")
        ttr = Bd.find(TTR_NAMES, sfc) if sfc is not None else None
        print("top net thermal radiation:", ttr or "NOT FOUND (use --olr-nc)")
        return

    ptd, plat, plon = Bd.dims(pl)
    ldim = A.pick(A.LEVEL_NAMES, set(pl.coords) | set(pl.dims), "pressure-level coordinate")
    levels = np.asarray(pl[ldim].values, dtype=float)
    uname = Bd.find(Bd.U_NAMES, pl)
    if uname is None or 850 not in levels or 200 not in levels:
        raise SystemExit(f"The pressure-level store lacks 850/200 hPa zonal wind ({sorted(pl.data_vars)}).")
    u = {p: pl[uname].sel({ldim: pl[ldim].values[int(np.nonzero(levels == p)[0][0])]}) for p in (850, 200)}
    p_times = pd.DatetimeIndex(pl[ptd].values)

    nc = None
    if args.olr_nc:
        nc = olr_from_files(args.olr_nc)
        print(f"OLR from {', '.join(args.olr_nc)}: {nc[0][0].date()} to {nc[0][-1].date()}")
        last_year = int(min(p_times.year.max(), nc[0].year.max()))
        first = max(args.start, int(p_times.year.min()), int(nc[0].year.min()))
    else:
        ttr_name = Bd.find(TTR_NAMES, sfc) if sfc is not None else None
        if ttr_name is None:
            raise SystemExit("The single-level store has no top net thermal radiation. Run with --inspect "
                             "to see what it has, or pass --olr-nc with NOAA's daily OLR file.")
        std, slat, slon = Bd.dims(sfc)
        s_times = pd.DatetimeIndex(sfc[std].values)
        last_year = int(min(p_times.year.max(), s_times.year.max()))
        first = max(args.start, int(p_times.year.min()), int(s_times.year.min()))
        print(f"OLR from ERA5 {ttr_name} (hourly accumulation, J m-2, sign flipped and divided by 3600)")

    cache = Path(args.cache)
    cache.mkdir(exist_ok=True)
    parts = []
    for year in range(first, min(args.end, last_year) + 1):
        f = cache / f"mjo_{year}.npz"
        if year < last_year and f.exists():
            with np.load(f) as zf:
                parts.append({k: zf[k] for k in zf.files})
            print(f"{year}: from cache", flush=True)
            continue
        print(f"{year}: reading ...", flush=True)
        d850, a850 = daily_profile(p_times, u[850], ptd, plat, plon, year)
        d200, a200 = daily_profile(p_times, u[200], ptd, plat, plon, year)
        if d850 is None:
            continue
        if nc is not None:
            sel = nc[0].year == year
            dol, aol = nc[0][sel], nc[1][sel]
        else:
            dol, aol = daily_profile(s_times, sfc[ttr_name], std, slat, slon, year, scale=-1.0 / 3600.0)
        if dol is None:
            continue
        common = d850.intersection(d200).intersection(dol)
        if len(common) == 0:
            continue
        o = aol[dol.get_indexer(common)]
        u8, u2 = a850[d850.get_indexer(common)], a200[d200.get_indexer(common)]
        tropical_olr = float(np.nanmean(o))
        if not M.OLR_RANGE[0] < tropical_olr < M.OLR_RANGE[1]:
            raise SystemExit(f"{year}: tropical OLR averages {tropical_olr:.1f} W m-2, outside "
                             f"{M.OLR_RANGE}. The thermal radiation units or accumulation are not what "
                             "this script assumes. Stopped; send me the --inspect output.")
        if not (-15 < np.nanmean(u8) < 15 and abs(np.nanmean(u2)) < 40):
            raise SystemExit(f"{year}: winds look wrong (u850 mean {np.nanmean(u8):.1f}, u200 mean "
                             f"{np.nanmean(u2):.1f}). Stopped.")
        rec = {"dates": common.values.astype("datetime64[D]").astype("int64").astype("int32"),
               "olr": o.astype("float32"), "u850": u8.astype("float32"), "u200": u2.astype("float32")}
        print(f"   {len(common)} days; OLR {tropical_olr:.1f} W m-2, u850 {np.nanmean(u8):+.1f}, "
              f"u200 {np.nanmean(u2):+.1f} m/s", flush=True)
        if year < last_year:
            np.savez_compressed(f, **rec)
        parts.append(rec)

    if not parts:
        raise SystemExit("Nothing was read.")
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(out["dates"])
    out = {k: v[order] for k, v in out.items()}
    np.savez_compressed(args.out, lon=M.LON, **out)
    d = out["dates"].astype("int64").astype("datetime64[D]")
    print(f"Wrote {args.out}: {len(d)} days, {d[0]} to {d[-1]}. Next: python fit_mjo_projection.py")


if __name__ == "__main__":
    main()
