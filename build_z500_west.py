"""
build_z500_west.py - 500 hPa heights for the small block west of the dateline that the
Aleutian heights index needs: 45-60N, 170E-177.5E (2.5 degree points, 12 UTC daily).

The main archive (z500_12z_daily.npz) stops at 180W, and the analog search uses that whole
archive, so this block is kept in its own small file instead of widening the archive.
Only about 28 points per day are kept, so the file is a few MB.

RUN (same setup as build_z500_archive_arco.py; keep both files in one folder)
  python build_z500_west.py                  # 1979 through today
  python build_z500_west.py --start 1950     # match the main archive's start
  Completed years are cached in ./era5_z500_west_cache/, so it can be stopped and resumed.

Writes z500_west_daily.npz (dates, lat, lon, z float32 metres [day, lat, lon]).
Upload it to the cawn2 bucket as analogs/z500_west_daily.npz.
"""
import argparse
from pathlib import Path

import numpy as np

import build_z500_archive_arco as A

WANT_LAT = np.arange(45.0, 60.0 + 1e-6, 2.5)
WANT_LON = np.arange(170.0, 177.5 + 1e-6, 2.5)          # degrees east
G = 9.80665


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=A.URL)
    ap.add_argument("--key")
    ap.add_argument("--start", type=int, default=1979)
    ap.add_argument("--end", type=int, default=9999)
    ap.add_argument("--cache", default="era5_z500_west_cache")
    ap.add_argument("--out", default="z500_west_daily.npz")
    args = ap.parse_args()

    key = A.find_key(args.key) if args.url.startswith("http") else None
    ds = A.open_store(args.url, key)
    tdim, ldim, latd, lond, var, times = A.describe(ds)
    levels = np.asarray(ds[ldim].values, dtype=float)
    if 500 not in levels:
        raise SystemExit("The store has no 500 hPa level.")
    da = ds[var].sel({ldim: ds[ldim].values[int(np.nonzero(levels == 500)[0][0])]})

    lat_sl, lat_flip = A.axis_plan(ds[latd].values, WANT_LAT)
    lon_sl, lon_flip = A.axis_plan(ds[lond].values, WANT_LON % 360.0, circular=True)
    mask12 = np.asarray(times.hour == 12)
    years = np.asarray(times.year)
    last_year = int(years.max())
    cache = Path(args.cache)
    cache.mkdir(exist_ok=True)

    dates_all, z_all = [], []
    for year in range(max(args.start, int(years.min())), min(args.end, last_year) + 1):
        f = cache / f"zw_{year}.npz"
        if year < last_year and f.exists():
            with np.load(f) as zf:
                dates_all.append(zf["dates"]); z_all.append(zf["z"])
            print(f"{year}: from cache", flush=True)
            continue
        it = np.nonzero(mask12 & (years == year))[0]
        if len(it) == 0:
            continue
        print(f"{year}: reading {len(it)} days ...", flush=True)
        a, b = int(it[0]), int(it[-1]) + 1
        block = da.isel({tdim: slice(a, b), latd: lat_sl, lond: lon_sl}).transpose(tdim, latd, lond).values
        z = block[(it - a)].astype(np.float64) / G
        if lat_flip:
            z = z[:, ::-1]
        if lon_flip:
            z = z[:, :, ::-1]
        if z.shape[1:] != (len(WANT_LAT), len(WANT_LON)):
            raise SystemExit(f"{year}: block came out {z.shape[1:]}, expected {(len(WANT_LAT), len(WANT_LON))}")
        if not 4600 <= float(np.nanmean(z)) <= 5700:      # 500 hPa over 45-60N is roughly 5000-5500 m
            raise SystemExit(f"{year}: mean height {np.nanmean(z):.0f} m is not plausible; nothing written.")
        dates = times[it].values.astype("datetime64[D]").astype("int64").astype("int32")
        z = z.astype("float32")
        if year < last_year:
            np.savez_compressed(f, dates=dates, z=z)
        dates_all.append(dates); z_all.append(z)

    if not dates_all:
        raise SystemExit("Nothing was read.")
    dates = np.concatenate(dates_all); z = np.concatenate(z_all)
    np.savez_compressed(args.out, dates=dates, lat=WANT_LAT.astype("float32"),
                        lon=WANT_LON.astype("float32"), z=z)
    d = dates.astype("int64").astype("datetime64[D]")
    print(f"Wrote {args.out}: {len(d)} days, {d[0]} to {d[-1]}, grid {z.shape[1]}x{z.shape[2]}")


if __name__ == "__main__":
    main()
