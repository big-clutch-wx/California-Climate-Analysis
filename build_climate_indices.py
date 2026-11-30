"""
build_climate_indices.py - daily ERA5 history of the East Asian mountain torque and the
Pacific jet indices for the Oscillations mode.

Writes climate_indices_daily.npz (12 UTC values, one per day):
    dates  int32 days since 1970-01-01
    eamt   East Asian mountain torque, Hadleys (1e18 N m)
    npj    Pacific jet extension, u250 25-40N 170E-140W, m/s
    eaj    East Asian jet core, u250 30-40N 120-150E, m/s
    jlat   Pacific jet latitude, degrees N
    orog   terrain (m) on the torque grid, also used by the wn2 job for forecasts
Upload it to the cawn2 bucket as analogs/climate_indices_daily.npz:
    gcloud storage cp climate_indices_daily.npz gs://cawn2/analogs/

Definitions are in climate_index_defs.py (shared with the wn2 job).

SETUP (same as build_z500_archive_arco.py; keep both files in the same folder)
    pip install xarray zarr fsspec aiohttp requests numpy pandas truststore

RUN
    python build_climate_indices.py --inspect        # list what the stores contain, download nothing
    python build_climate_indices.py                  # 1950 to now
    python build_climate_indices.py --start 1979     # shorter record, faster

Completed years are cached in ./era5_indices_cache/ and skipped next time, so it can be
stopped and resumed; the newest year is always re-read, so running it again later
extends the record.

Sources, in order of preference:
    sea-level pressure  ARCO single-level store (mean_sea_level_pressure); if that store or
                        variable is not available, 1000 hPa height from the pressure-level
                        store converted to an equivalent pressure.
    terrain             ARCO single-level geopotential (surface); otherwise derived from
                        surface pressure and sea-level pressure; otherwise the orography the
                        wn2 job saved from ECMWF open data (indices/orography.npz).
    250 hPa wind        ARCO pressure-level store (the same one the 500 hPa archive uses).
"""

import argparse
import io
from pathlib import Path

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

import numpy as np
import pandas as pd

import build_z500_archive_arco as A
import climate_index_defs as defs

PL_URL = A.URL
SFC_URL = ("https://arco.datastores.ecmwf.int/cadl-arco-geo-002/arco/"
           "reanalysis_era5_single_levels/sfc/geoChunked.zarr")
BUCKET_OROG = "https://storage.googleapis.com/cawn2/indices/orography.npz"

MSL_NAMES = ("mean_sea_level_pressure", "msl")
SP_NAMES = ("surface_pressure", "sp")
OROG_NAMES = ("geopotential", "z", "orography")
U_NAMES = ("u_component_of_wind", "u")
Z_NAMES = ("geopotential", "z")


def find(names, ds):
    for n in names:
        if n in ds.data_vars:
            return n
    return None


def dims(ds):
    names = set(ds.coords) | set(ds.dims)
    return (A.pick(A.TIME_NAMES, names, "time coordinate"),
            A.pick(A.LAT_NAMES, names, "latitude"),
            A.pick(A.LON_NAMES, names, "longitude"))


def pieces(coord_values, want, circular=False):
    """Evenly strided slices that together read the wanted points, in order.

    A box that crosses the dateline in a -180..180 store needs two pieces.
    Returns [(slice, flip)].
    """
    idx = A.nearest_index(coord_values, np.asarray(want, dtype=float), circular)
    out, start = [], 0
    while start < len(idx):
        end = start + 1
        if end < len(idx):
            step = idx[end] - idx[start]
            while end < len(idx) and idx[end] - idx[end - 1] == step and step != 0:
                end += 1
        seg = idx[start:end]
        if len(seg) == 1:
            out.append((slice(int(seg[0]), int(seg[0]) + 1, 1), False))
        elif seg[1] > seg[0]:
            out.append((slice(int(seg[0]), int(seg[-1]) + 1, int(seg[1] - seg[0])), False))
        else:
            out.append((slice(int(seg[-1]), int(seg[0]) + 1, int(seg[0] - seg[1])), True))
        start = end
    return out


def read_box(da, tdim, latd, lond, tsl, lat_want, lon_want):
    """[time, lat, lon] for the wanted points, using only plain strided slices."""
    lat_pc = pieces(da[latd].values, lat_want)
    lon_pc = pieces(da[lond].values, np.asarray(lon_want) % 360.0, circular=True)
    rows = []
    for lsl, lflip in lat_pc:
        cols = []
        for osl, oflip in lon_pc:
            a = da.isel({tdim: tsl, latd: lsl, lond: osl}).transpose(tdim, latd, lond).values
            if lflip:
                a = a[:, ::-1]
            if oflip:
                a = a[:, :, ::-1]
            cols.append(a)
        rows.append(np.concatenate(cols, axis=2))
    return np.concatenate(rows, axis=1)


def open_optional(url, key):
    try:
        return A.open_store(url, key)
    except SystemExit as exc:
        print(f"note: {url} not usable ({exc}); falling back")
        return None


def get_orography(sfc, key):
    """Terrain height (m) on the torque grid."""
    if sfc is not None:
        tdim, latd, lond = dims(sfc)
        name = find(OROG_NAMES, sfc)
        if name:
            da = sfc[name]
            if tdim in da.dims:
                da = da.isel({tdim: slice(0, 1)})
            else:
                da = da.expand_dims({tdim: [0]})
            z = read_box(da, tdim, latd, lond, slice(0, 1), defs.TORQUE_LAT, defs.TORQUE_LON)[0]
            h = z / defs.G
            if np.nanmax(h) > 3000:
                print(f"orography: from the single-level store ({name})")
                return h
        msl, sp = find(MSL_NAMES, sfc), find(SP_NAMES, sfc)
        if msl and sp:
            ts = pd.DatetimeIndex(sfc[tdim].values)
            k = np.nonzero((ts.year == 2000) & (ts.month == 1))[0]
            tsl = slice(int(k[0]), int(k[-1]) + 1) if len(k) else slice(0, 744)
            pm = read_box(sfc[msl], tdim, latd, lond, tsl, defs.TORQUE_LAT, defs.TORQUE_LON).mean(axis=0)
            ps = read_box(sfc[sp], tdim, latd, lond, tsl, defs.TORQUE_LAT, defs.TORQUE_LON).mean(axis=0)
            print("orography: derived from surface and sea-level pressure")
            return np.maximum(defs.SCALE_HEIGHT * np.log(pm / ps), 0.0)
    import requests
    r = requests.get(BUCKET_OROG, timeout=60)
    if r.status_code == 200:
        with np.load(io.BytesIO(r.content)) as f:
            if np.allclose(f["lat"], defs.TORQUE_LAT) and np.allclose(f["lon"], defs.TORQUE_LON):
                print("orography: from the wn2 job's ECMWF open-data file")
                return f["orog"]
    raise SystemExit("No terrain heights available: the single-level store has neither surface "
                     "geopotential nor surface pressure, and the wn2 job has not saved "
                     "indices/orography.npz yet. Run the job once, then run this again.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key")
    ap.add_argument("--start", type=int, default=1950)
    ap.add_argument("--end", type=int, default=9999)
    ap.add_argument("--cache", default="era5_indices_cache")
    ap.add_argument("--out", default="climate_indices_daily.npz")
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()

    key = A.find_key(args.key)
    pl = A.open_store(PL_URL, key)
    sfc = open_optional(SFC_URL, key)
    if args.inspect:
        for name, ds in (("pressure levels", pl), ("single levels", sfc)):
            if ds is None:
                continue
            t, la, lo = dims(ds)
            tt = pd.DatetimeIndex(ds[t].values)
            print(f"{name}: variables {sorted(ds.data_vars)}")
            print(f"   time {tt[0]} .. {tt[-1]}; lat {ds[la].values[0]}..{ds[la].values[-1]}; "
                  f"lon {ds[lo].values[0]}..{ds[lo].values[-1]}")
        return

    ptd, plat, plon = dims(pl)
    ldim = A.pick(A.LEVEL_NAMES, set(pl.coords) | set(pl.dims), "pressure-level coordinate")
    levels = np.asarray(pl[ldim].values, dtype=float)
    uname = find(U_NAMES, pl)
    if uname is None or 250 not in levels:
        raise SystemExit(f"The pressure-level store has no 250 hPa zonal wind ({sorted(pl.data_vars)}).")
    u250 = pl[uname].sel({ldim: pl[ldim].values[int(np.nonzero(levels == 250)[0][0])]})

    msl_src = None
    if sfc is not None and find(MSL_NAMES, sfc):
        std, slat, slon = dims(sfc)
        msl_da, msl_src = sfc[find(MSL_NAMES, sfc)], "sfc"
        msl_times = pd.DatetimeIndex(sfc[std].values)
    else:
        zname = find(Z_NAMES, pl)
        if zname is None or 1000 not in levels:
            raise SystemExit("No sea-level pressure and no 1000 hPa height available.")
        msl_da = pl[zname].sel({ldim: pl[ldim].values[int(np.nonzero(levels == 1000)[0][0])]})
        std, slat, slon, msl_src = ptd, plat, plon, "z1000"
        msl_times = pd.DatetimeIndex(pl[ptd].values)
    print(f"sea-level pressure from {'the single-level store' if msl_src == 'sfc' else '1000 hPa height'}")

    orog = get_orography(sfc, key)
    print(f"terrain: max {np.nanmax(orog):.0f} m over the torque grid")

    u_times = pd.DatetimeIndex(pl[ptd].values)
    cache = Path(args.cache)
    cache.mkdir(exist_ok=True)
    last_year = int(min(u_times.year.max(), msl_times.year.max()))
    first = max(args.start, int(u_times.year.min()), int(msl_times.year.min()))
    parts = []
    for year in range(first, min(args.end, last_year) + 1):
        f = cache / f"idx_{year}.npz"
        if year < last_year and f.exists():
            with np.load(f) as zf:
                parts.append({k: zf[k] for k in zf.files})
            print(f"{year}: from cache", flush=True)
            continue

        def block(times, da, tdim, latd, lond, lat_w, lon_w):
            it = np.nonzero((times.year == year) & (times.hour == 12))[0]
            if len(it) == 0:
                return None, None
            a, b = int(it[0]), int(it[-1]) + 1
            arr = read_box(da, tdim, latd, lond, slice(a, b), lat_w, lon_w)[it - a]
            return times[it].normalize(), arr

        print(f"{year}: reading ...", flush=True)
        d_u, u = block(u_times, u250, ptd, plat, plon, defs.JET_LAT, defs.JET_LON)
        d_p, p = block(msl_times, msl_da, std, slat, slon, defs.TORQUE_LAT, defs.TORQUE_LON)
        if d_u is None or d_p is None:
            continue
        if msl_src == "z1000":
            p = 100000.0 * np.exp(p / defs.G / defs.SCALE_HEIGHT)
        common = d_u.intersection(d_p)
        u = u[d_u.get_indexer(common)]
        p = p[d_p.get_indexer(common)]
        if not 85000 < np.nanmean(p) < 110000:
            raise SystemExit(f"{year}: sea-level pressure averages {np.nanmean(p):.0f}, not Pa. Stopped.")
        if not 5 < np.nanmean(u) < 60:
            raise SystemExit(f"{year}: 250 hPa wind averages {np.nanmean(u):.1f} m/s, implausible. Stopped.")
        vals = defs.all_indices(p, u, orog)
        rec = {"dates": common.values.astype("datetime64[D]").astype("int64").astype("int32"),
               **{k: np.asarray(vals[k], dtype="float32") for k in defs.INDEX_KEYS}}
        print(f"   {len(common)} days; torque mean {np.nanmean(rec['eamt']):+.1f} H, "
              f"Pacific jet {np.nanmean(rec['npj']):.1f} m/s, jet latitude {np.nanmean(rec['jlat']):.1f}N")
        if year < last_year:
            np.savez_compressed(f, **rec)
        parts.append(rec)

    if not parts:
        raise SystemExit("Nothing was read.")
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(out["dates"])
    out = {k: v[order] for k, v in out.items()}
    np.savez_compressed(args.out, orog=orog.astype("float32"),
                        torque_lat=defs.TORQUE_LAT, torque_lon=defs.TORQUE_LON,
                        msl_source=np.array(msl_src), **out)
    d = out["dates"].astype("int64").astype("datetime64[D]")
    print(f"Wrote {args.out}: {len(d)} days, {d[0]} to {d[-1]}. Upload with:\n"
          f"  gcloud storage cp {args.out} gs://cawn2/analogs/")


if __name__ == "__main__":
    main()
