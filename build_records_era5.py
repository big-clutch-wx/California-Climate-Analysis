"""
build_records_era5.py - ERA5 records for the app's "Forecast vs records" mode.

Reads 00 and 12 UTC ERA5 values on one of two grids (records_defs.GRIDS): fine = 0.25 degree,
30-50N, 140-110W, seven variables; wide = 1 degree, 20-65N, 180-90W, five variables. From
ECMWF's ARCO stores, the same ones build_climate_indices.py uses, and for every calendar day and
grid point keeps the highest and lowest value (with the date it happened) and the 1st and 99th
percentiles, over all years within +-7 days of that date.

    sea-level pressure, 500 hPa height, 2 m temperature, 850 hPa temperature,
    250 hPa wind speed, 10 m wind speed, precipitable water (the store's column water vapour if it has
    one; otherwise humidity on 8 pressure levels down to the surface pressure, as for WN2)

SETUP: the same as build_climate_indices.py (CDS key in ~/.cdsapirc, and
       pip install xarray zarr fsspec aiohttp requests numpy pandas truststore).
       Keep it next to build_z500_archive_arco.py, build_climate_indices.py and records_defs.py.

RUN
  python build_records_era5.py --inspect          # what the stores hold; downloads nothing
  python build_records_era5.py --test-year 2023   # read one year, print checks, write nothing else
  python build_records_era5.py                    # 1950 to now (resumable: years are cached)
  python build_records_era5.py --stats-only       # recompute the records from the cache
  python build_records_era5.py --grid wide        # the 1 degree North Pacific grid (own cache/folder)
  python build_records_era5.py --region-series    # region averages for Period summary (minutes, no download)
  python build_records_era5.py --monthly-grids    # monthly averages for the anomaly maps (add --grid wide too)
  python build_records_era5.py --ivt              # vapor transport (IVT): its own download and records, fine
        # grid only. Works with --test-year, --start/--end, --no-stats and --stats-only like the main build.

To go faster, run several windows, each on its own years, with --no-stats, then the records once:
  python build_records_era5.py --start 1950 --end 1974 --no-stats
  python build_records_era5.py --start 1975 --end 1999 --no-stats
  python build_records_era5.py --start 2000 --no-stats
  python build_records_era5.py --stats-only
  python build_records_era5.py --start 1990 --end 2005 --download-only
        # an extra window filling part of the cache in parallel; afterwards one normal run (or
        # --stats-only) computes the records from every cached year

It reads one year at a time and saves it in ./era5_records_cache/ (about 40 MB a year), so it can
be stopped and restarted. ERA5 before 1950 has few upper-air observations, so --start defaults to
1950. At the end it writes ./records_era5/<variable>.npz and terrain.npz. Upload with:

  gcloud storage cp records_era5/*.npz gs://cawn2/records/era5/
  gcloud storage cp records_era5/wide/*.npz gs://cawn2/records/era5/wide/
"""

import argparse
import os
import time
from pathlib import Path

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

import numpy as np
import pandas as pd

import build_climate_indices as BCI
import build_z500_archive_arco as A
import records_defs as R

SFC_NAMES = {
    "msl": ("mean_sea_level_pressure", "msl"),
    "t2m": ("2m_temperature", "t2m", "2t"),
    "u10": ("10m_u_component_of_wind", "u10", "10u"),
    "v10": ("10m_v_component_of_wind", "v10", "10v"),
    "tcwv": ("total_column_water_vapour", "tcwv"),
    "sp": ("surface_pressure", "sp"),
}
OPTIONAL_SFC = {"tcwv", "sp"}      # PWAT needs tcwv, or else sp plus humidity on levels
PL_NAMES = {
    "z": ("geopotential", "z"),
    "t": ("temperature", "t"),
    "u": ("u_component_of_wind", "u"),
    "v": ("v_component_of_wind", "v"),
    "q": ("specific_humidity", "q"),
}
PL_WANT = [("z500", "z", 500), ("t850", "t", 850), ("u250", "u", 250), ("v250", "v", 250)]

# plausible ranges for the checks after each year (stored units)
CHECK = {"msl": (950, 1060), "z500": (4800, 6100), "t2m": (-45, 55), "t850": (-35, 40),
         "ws250": (0, 120), "ws10": (0, 60), "pwat": (0, 80), "ivt": (20, 600)}


GRID = R.GRIDS["fine"]           # set from --grid in main()


def level_da(pl, name, level):
    ldim = A.pick(A.LEVEL_NAMES, set(pl.coords) | set(pl.dims), "pressure-level coordinate")
    levels = np.asarray(pl[ldim].values, dtype=float)
    if level not in levels:
        raise SystemExit(f"{level} hPa is not in the pressure-level store ({levels})")
    return pl[name].sel({ldim: pl[ldim].values[int(np.nonzero(levels == level)[0][0])]})


def strided(times, year):
    """Every 00 and 12 UTC time of `year` as one strided slice, plus the times. Stores are hourly,
    so 00/12 UTC are evenly spaced; anything else is refused rather than guessed."""
    it = np.nonzero((times.year == year) & np.isin(times.hour, (0, 12)) & (times.minute == 0))[0]
    if not len(it):
        return None, None
    if len(it) > 1 and np.any(np.diff(it) != it[1] - it[0]):
        raise SystemExit(f"{year}: 00/12 UTC times are not evenly spaced in the store; stopped.")
    step = int(it[1] - it[0]) if len(it) > 1 else 1
    return slice(int(it[0]), int(it[-1]) + 1, step), times[it]


def read_year(year, sfc, pl, names):
    std, slat, slon = BCI.dims(sfc)
    ptd, plat, plon = BCI.dims(pl)
    st_times, pt_times = pd.DatetimeIndex(sfc[std].values), pd.DatetimeIndex(pl[ptd].values)
    ssl, s_t = strided(st_times, year)
    psl, p_t = strided(pt_times, year)
    if ssl is None or psl is None:
        return None
    common = s_t.intersection(p_t)
    si, pi = s_t.get_indexer(common), p_t.get_indexer(common)
    LAT, LON, want = GRID["lat"], GRID["lon"], set(GRID["vars"])
    skip = set() if "t2m" in want else {"t2m"}
    skip |= set() if "ws10" in want else {"u10", "v10"}
    raw = {}
    for key, n in names["sfc"].items():
        if n is None or key in skip or (key == "sp" and names["sfc"].get("tcwv")):
            continue
        raw[key] = BCI.read_box(sfc[n], std, slat, slon, ssl, LAT, LON)[si]
    for key, n, lev in PL_WANT:
        raw[key] = BCI.read_box(level_da(pl, names["pl"][n], lev), ptd, plat, plon, psl, LAT, LON)[pi]
    if "tcwv" in raw:
        pwat = raw["tcwv"]                                 # kg/m2 = mm
    else:                                                  # same method as the WN2 forecasts
        q = np.stack([BCI.read_box(level_da(pl, names["pl"]["q"], lev), ptd, plat, plon, psl, LAT, LON)[pi]
                      for lev in R.PWAT_LEVELS], axis=1)   # [time, level, lat, lon]
        pwat = R.pwat_from_levels(q, R.PWAT_LEVELS, raw["sp"])
    out = {
        "msl": raw["msl"] / 100.0,
        "z500": raw["z500"] / R.G,
        "t850": raw["t850"] - 273.15,
        "ws250": np.hypot(raw["u250"], raw["v250"]),
        "pwat": pwat,
    }
    if "t2m" in want:
        out["t2m"] = raw["t2m"] - 273.15
    if "ws10" in want:
        out["ws10"] = np.hypot(raw["u10"], raw["v10"])
    for k in out:
        lo, hi = CHECK[k]
        m = float(np.nanmean(out[k]))
        if not lo <= m <= hi:
            raise SystemExit(f"{year}: {k} averages {m:.1f} {R.VARS[k]['units']}, outside {lo}-{hi}. "
                             "Stopped so nothing wrong is saved; run --inspect and check the names.")
    return common, out


def read_year_ivt(year, sfc, pl, names, block=100):
    """Vapor transport at every 00/12 UTC time of a year: humidity and wind on R.PWAT_LEVELS down to the
    surface pressure, the same calculation the forecast job uses. Returns (times, {"ivt": ...}) or None."""
    std, slat, slon = BCI.dims(sfc)
    ptd, plat, plon = BCI.dims(pl)
    ssl, s_t = strided(pd.DatetimeIndex(sfc[std].values), year)
    psl, p_t = strided(pd.DatetimeIndex(pl[ptd].values), year)
    if ssl is None or psl is None:
        return None
    common = s_t.intersection(p_t)
    si, pi = s_t.get_indexer(common), p_t.get_indexer(common)
    LAT, LON = GRID["lat"], GRID["lon"]
    ps = BCI.read_box(sfc[names["sfc"]["sp"]], std, slat, slon, ssl, LAT, LON)[si]
    f = {}
    for k in ("q", "u", "v"):
        f[k] = np.stack([BCI.read_box(level_da(pl, names["pl"][k], lev), ptd, plat, plon, psl, LAT, LON)[pi]
                         .astype("float32") for lev in R.PWAT_LEVELS], axis=1)       # [time, level, lat, lon]
        print(f"   {k} read", flush=True)
    out = np.concatenate([R.ivt_from_levels(f["q"][a:a + block], f["u"][a:a + block], f["v"][a:a + block],
                                            R.PWAT_LEVELS, ps[a:a + block]).astype("float32")
                          for a in range(0, len(common), block)])
    lo, hi = CHECK["ivt"]
    m = float(np.nanmean(out))
    if not lo <= m <= hi:
        raise SystemExit(f"{year}: ivt averages {m:.1f} kg/m/s, outside {lo}-{hi}. Stopped so nothing wrong is saved.")
    return common, {"ivt": out}


def cached(cache, key="msl"):
    """The cached year files holding a variable (IVT has its own)."""
    return sorted(f for f in cache.glob("ivt_*.npz" if key == "ivt" else "rec_*.npz") if ".partial" not in f.name)


def grid_vars(cache):
    """This grid's variables that are in the cache (IVT only once it has been downloaded)."""
    return [k for k in GRID["vars"] if k != "ivt" or cached(cache, "ivt")]


def terrain(sfc):
    """Surface height (m) on the records grid, from the single-level store's surface geopotential."""
    std, slat, slon = BCI.dims(sfc)
    name = BCI.find(BCI.OROG_NAMES, sfc)
    if not name:
        return None
    da = sfc[name]
    da = da.isel({std: slice(0, 1)}) if std in da.dims else da.expand_dims({std: [0]})
    return BCI.read_box(da, std, slat, slon, slice(0, 1), GRID["lat"], GRID["lon"])[0] / R.G


def _reduce(v, tt):
    """max, min, their times, p01 and p99 over axis 0 of v [time, ...]; tt the times (hours)."""
    imax, imin = np.nanargmax(v, axis=0), np.nanargmin(v, axis=0)
    p01, p99 = np.nanpercentile(v, [1, 99], axis=0)
    return (np.take_along_axis(v, imax[None], 0)[0], np.take_along_axis(v, imin[None], 0)[0],
            tt[imax], tt[imin], p01, p99)


NAMES = ("max", "min", "max_time", "min_time", "p01", "p99")


def compute_stats(series_times, vals, key, row_block=8):
    """Records for one variable, three ways:
        daily    [365, ny, nx]  every value within +-WINDOW days of the calendar day
        monthly  [12, ny, nx]   every value in that calendar month
        yearly   [1, ny, nx]    every value (the all-time record)
    each with max, min, their times (hours since 1970), p01 and p99 (names prefixed m_ and y_ for
    monthly and yearly). vals may be packed int16 (unpacked a piece at a time to keep memory down)."""
    slots = R.day_slot(series_times)
    months = series_times.month.to_numpy()
    t64 = series_times.values.astype("datetime64[h]").astype("int64")
    ny, nx = vals.shape[1:]
    unpack = (lambda x: R.unpack(x, key)) if vals.dtype == np.int16 else (lambda x: x.astype("float32"))

    def empty(n):
        return {k: np.full((n, ny, nx), np.nan if "time" not in k else 0,
                           dtype="int64" if "time" in k else "float32") for k in NAMES}

    res = {"": empty(365), "m_": empty(12), "y_": empty(1)}
    groups = [("", d, np.nonzero(R.window_mask(slots, d))[0]) for d in range(365)]
    groups += [("m_", m - 1, np.nonzero(months == m)[0]) for m in range(1, 13)]
    for pre, i, idx in groups:
        if not len(idx):                                   # only with a partial record
            continue
        for k, x in zip(NAMES, _reduce(unpack(vals[idx]), t64[idx])):
            res[pre][k][i] = x
    for r0 in range(0, ny, row_block):                     # all-time: a few rows at a time
        r1 = min(ny, r0 + row_block)
        for k, x in zip(NAMES, _reduce(unpack(vals[:, r0:r1]), t64)):
            res["y_"][k][0, r0:r1] = x
    return {pre + k: v for pre, d in res.items() for k, v in d.items()}


def write_stats(out_dir, key, res, years, n):
    arrays = {}
    for name, v in res.items():
        arrays[name] = v.astype("int32") if name.endswith("_time") else R.pack(v, key)
    np.savez_compressed(
        out_dir / f"{key}.npz", lat=GRID["lat"].astype("float32"), lon=GRID["lon"].astype("float32"),
        **arrays,
        scale=np.int32(R.VARS[key]["scale"]), units=np.array(R.VARS[key]["units"]),
        first_year=np.int32(years[0]), last_year=np.int32(years[1]), samples=np.int32(n),
        window_days=np.int32(R.WINDOW), times_utc=np.array("00,12"),
        note=np.array("max/min/p01/p99 [365 days]; m_* [12 months]; y_* [1, all-time]. "
                      "*_time: hours since 1970-01-01 UTC"))


def region_masks():
    """{region name: bool [ny, nx]} of fine-grid points inside each official region (compare.py)."""
    import importlib.util
    from matplotlib.path import Path as MPath
    spec = importlib.util.spec_from_file_location("compare_engine", Path(__file__).resolve().parent / "compare.py")
    eng = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eng)
    X, Y = np.meshgrid(GRID["lon"], GRID["lat"])
    pts = np.column_stack([X.ravel(), Y.ravel()])
    out = {}
    for name, reg in eng.get_official_regions().items():
        poly = np.array([(lo, la) for la, lo in reg["polygon"]])
        m = MPath(poly).contains_points(pts).reshape(X.shape)
        if m.sum() == 0:                                   # a very small region: its nearest point
            c = poly.mean(axis=0)
            m[np.argmin(np.abs(GRID["lat"] - c[1])), np.argmin(np.abs(GRID["lon"] - c[0]))] = True
        out[name] = m
    return out


def write_region_series(cache, out_dir, start, end):
    """records_era5/region_series.npz: the average of each variable over each region at every cached
    00/12 UTC time (for the app's period summaries)."""
    files = sorted(f for f in cache.glob("rec_*.npz") if ".partial" not in f.name
                   and start <= int(f.stem.split("_")[1]) <= end)
    if not files:
        raise SystemExit("No cached years for the region series.")
    masks = region_masks()
    names = list(masks)
    main_vars = [k for k in GRID["vars"] if k != "ivt"]
    hours, data = [], {k: [] for k in main_vars}

    def means(z, k):
        v = R.unpack(z[k], k)                              # [time, ny, nx]
        return np.stack([np.nanmean(v[:, masks[n]], axis=1) for n in names], axis=1)

    t0 = time.time()
    for f in files:
        with np.load(f) as z:
            hours.append(z["hours"])
            for k in main_vars:
                data[k].append(means(z, k))
    hours = np.concatenate(hours).astype("int64")
    data = {k: np.concatenate(v).astype("float32") for k, v in data.items()}
    if cached(cache, "ivt"):                               # own files: put on the same times, gaps missing
        ivt = np.full((len(hours), len(names)), np.nan, "float32")
        for f in cached(cache, "ivt"):
            with np.load(f) as z:
                _, i_all, i_ivt = np.intersect1d(hours, z["hours"], return_indices=True)
                ivt[i_all] = means(z, "ivt")[i_ivt]
        data["ivt"] = ivt
    np.savez_compressed(out_dir / "region_series.npz", hours=hours,
                        regions=np.array(names), points=np.array([int(masks[n].sum()) for n in names]),
                        **data, units=np.array([R.VARS[k]["units"] for k in data]), vars=np.array(list(data)))
    print(f"region series: {len(names)} regions, {len(hours)} times, {', '.join(data)}, {time.time() - t0:.0f} s -> "
          f"{out_dir / 'region_series.npz'}")


def write_monthly_grids(cache, out_dir, start, end):
    """records_era5/[wide/]monthly/<var>.npz: every grid point's average of each calendar month of each
    year (00/12 UTC values), for the app's ERA5 anomaly maps over any period."""
    files = sorted(f for f in cache.glob("rec_*.npz") if ".partial" not in f.name
                   and start <= int(f.stem.split("_")[1]) <= end)
    if not files:
        raise SystemExit("No cached years for the monthly grids.")
    mdir = out_dir / "monthly"
    mdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for key in grid_vars(cache):
        months, means, counts = [], [], []
        for f in cached(cache, key):
            with np.load(f) as z:
                t = pd.DatetimeIndex(z["hours"].astype("datetime64[h]"))
                v = R.unpack(z[key], key)
            for m in range(1, 13):
                sel = np.nonzero(t.month == m)[0]
                if not len(sel):
                    continue
                months.append(t[sel[0]].year * 12 + m - 1)
                means.append(np.nanmean(v[sel], axis=0))
                counts.append(len(sel))
        np.savez_compressed(mdir / f"{key}.npz", months=np.array(months, dtype="int32"),
                            data=R.pack(np.stack(means), key), counts=np.array(counts, dtype="int16"),
                            lat=GRID["lat"].astype("float32"), lon=GRID["lon"].astype("float32"),
                            scale=np.int32(R.VARS[key]["scale"]), units=np.array(R.VARS[key]["units"]),
                            note=np.array("months = year*12 + month-1; data = monthly mean of 00/12 UTC values"))
        print(f"  monthly {key}: {len(months)} months, {(mdir / (key + '.npz')).stat().st_size // 1024} KB")
    print(f"monthly grids in {time.time() - t0:.0f} s -> {mdir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key")
    ap.add_argument("--start", type=int, default=1950)
    ap.add_argument("--end", type=int, default=9999)
    ap.add_argument("--grid", choices=list(R.GRIDS), default="fine",
                    help="fine: 0.25 deg West Coast, all variables; wide: 1 deg North Pacific, no 2 m/10 m")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--test-year", type=int)
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--region-series", action="store_true",
                    help="only write records_era5/region_series.npz (each variable averaged over each region at "
                         "every time) from the cache; a few minutes, no download")
    ap.add_argument("--monthly-grids", action="store_true",
                    help="only write records_era5/[wide/]monthly/<var>.npz (monthly averages at every grid point) "
                         "from the cache, for the Period summary anomaly maps; no download")
    ap.add_argument("--ivt", action="store_true",
                    help="vapor transport (IVT) only: download it into its own cache files and compute its "
                         "records; the other variables are left alone")
    ap.add_argument("--no-stats", action="store_true",
                    help="only download and cache years; for several windows each given its own --start/--end. "
                         "Run --stats-only once they have all finished.")
    ap.add_argument("--download-only", action="store_true",
                    help="only fill the cache (for extra windows run side by side); no records computed")
    args = ap.parse_args()
    global GRID
    GRID = R.GRIDS[args.grid]
    sub = "" if args.grid == "fine" else f"_{args.grid}"
    cache = Path(args.cache or f"era5_records_cache{sub}")
    out_dir = Path(args.out or "records_era5") / GRID["subdir"]
    cache.mkdir(exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    upload = f"gs://cawn2/records/era5/{GRID['subdir']}"
    if args.ivt and args.grid != "fine":
        raise SystemExit("IVT is built on the fine (West Coast) grid only.")
    prefix = "ivt" if args.ivt else "rec"
    reader = read_year_ivt if args.ivt else read_year
    doing = ["ivt"] if args.ivt else [k for k in GRID["vars"] if k != "ivt"]
    flag = "--ivt " if args.ivt else ""
    print(f"grid {args.grid}: {len(GRID['lat'])} x {len(GRID['lon'])} points, {', '.join(doing)}")

    if args.monthly_grids:
        write_monthly_grids(cache, out_dir, 1900, 9999)
        print(f"Upload with:\n  gcloud storage cp {out_dir / 'monthly'}/*.npz {upload}monthly/")
        return

    if args.region_series:
        if args.grid != "fine":
            raise SystemExit("The region series uses the fine grid.")
        write_region_series(cache, out_dir, 1900, 9999)
        print(f"Upload with:\n  gcloud storage cp {out_dir / 'region_series.npz'} gs://cawn2/records/era5/")
        return

    sfc = pl = None
    if not args.stats_only:
        key = A.find_key(args.key)
        pl = A.open_store(BCI.PL_URL, key)
        sfc = A.open_store(BCI.SFC_URL, key)
        names = {"sfc": {k: BCI.find(v, sfc) for k, v in SFC_NAMES.items()},
                 "pl": {k: BCI.find(v, pl) for k, v in PL_NAMES.items()}}
        missing = [f"{g}:{k}" for g in names for k, v in names[g].items()
                   if v is None and not (g == "sfc" and k in OPTIONAL_SFC) and k != "q"]
        if not names["sfc"].get("tcwv") and not (names["sfc"].get("sp") and names["pl"].get("q")):
            missing.append("PWAT (needs sfc:tcwv, or sfc:sp and pl:q)")
        if args.ivt and not (names["sfc"].get("sp") and names["pl"].get("q")):
            missing.append("IVT (needs sfc:sp and pl:q)")
        if args.inspect or missing:
            for label, ds in (("single levels", sfc), ("pressure levels", pl)):
                t, la, lo = BCI.dims(ds)
                tt = pd.DatetimeIndex(ds[t].values)
                print(f"{label}: {sorted(ds.data_vars)}\n   time {tt[0]} .. {tt[-1]} "
                      f"(step {tt[1] - tt[0]}); lat {ds[la].values[0]}..{ds[la].values[-1]}; "
                      f"lon {ds[lo].values[0]}..{ds[lo].values[-1]}")
            print("variables matched:", names)
            if missing:
                raise SystemExit(f"Not found in the stores: {missing}")
            return
        if args.test_year:
            t0 = time.time()
            got = reader(args.test_year, sfc, pl, names)
            if got is None:
                raise SystemExit("That year is not in the stores.")
            times, vals = got
            print(f"{args.test_year}: {len(times)} times read in {time.time() - t0:.0f} s")
            j, i = int(np.argmin(np.abs(GRID["lon"] + 121.5))), int(np.argmin(np.abs(GRID["lat"] - 38.5)))
            for k, v in vals.items():
                print(f"  {k:6s} mean {np.nanmean(v):8.1f}  min {np.nanmin(v):8.1f}  max {np.nanmax(v):8.1f}  "
                      f"Sacramento-area mean {np.nanmean(v[:, i, j]):8.1f} {R.VARS[k]['units']}")
            return

        h = terrain(sfc)
        if h is not None:
            np.savez_compressed(out_dir / "terrain.npz", orog=h.astype("float32"),
                                lat=GRID["lat"].astype("float32"), lon=GRID["lon"].astype("float32"))
            print(f"terrain: max {np.nanmax(h):.0f} m")
        std = BCI.dims(sfc)[0]
        last_year = int(pd.DatetimeIndex(sfc[std].values).year.max())
        for year in range(args.start, min(args.end, last_year) + 1):
            f = cache / f"{prefix}_{year}.npz"
            if year < last_year and f.exists():
                with np.load(f) as z:
                    ok = z[doing[0]].shape[1:] == (len(GRID["lat"]), len(GRID["lon"]))
                if ok:
                    continue
                print(f"{year}: cached on a different grid; reading again")
            t0 = time.time()
            print(f"{year}: reading ...", flush=True)
            got = reader(year, sfc, pl, names)
            if got is None:
                continue
            times, vals = got
            tmp = f.with_name(f.stem + ".partial.npz")      # written whole, then renamed, so another
            np.savez_compressed(tmp, hours=times.values.astype("datetime64[h]").astype("int64"),   # window
                                **{k: R.pack(v, k) for k, v in vals.items()})                      # never reads
            os.replace(tmp, f)                                                                     # half a file
            print(f"   {len(times)} times in {time.time() - t0:.0f} s; "
                  + ", ".join(f"{k} {np.nanmean(vals[k]):.1f} {R.VARS[k]['units']}"
                              for k in (("ivt",) if args.ivt else ("msl", "pwat"))), flush=True)

    if args.download_only:
        print(f"Cached {args.start}-{args.end if args.end < 9999 else 'latest'}. Compute the records with one "
              f"normal run (or --stats-only) once every window has finished.")
        return
    if args.no_stats:
        print("Years cached. When every window has finished, run: python build_records_era5.py "
              f"{flag}{'--grid ' + args.grid + ' ' if args.grid != 'fine' else ''}--stats-only")
        return
    # Records always come from every cached year: --start/--end only choose which years to download
    # (an update run with --start 2026 must not leave records built from 2026 alone).
    files = cached(cache, doing[0])
    if not files:
        raise SystemExit("No cached years to build records from.")
    years = (int(files[0].stem.split("_")[1]), int(files[-1].stem.split("_")[1]))
    print(f"computing records from {years[0]}-{years[1]} ({len(files)} years)")
    for key in doing:
        hours, parts = [], []
        for f in files:
            with np.load(f) as z:
                hours.append(z["hours"])
                parts.append(z[key])
        times = pd.DatetimeIndex(np.concatenate(hours).astype("datetime64[h]"))
        vals = np.concatenate(parts)                   # int16; unpacked per window
        t0 = time.time()
        res = compute_stats(times, vals, key)
        write_stats(out_dir, key, res, years, len(times))
        print(f"  {key}: {len(times)} times, done in {time.time() - t0:.0f} s")
    if args.grid == "fine" and cached(cache):
        write_region_series(cache, out_dir, 1900, 9999)
    if args.ivt:
        print(f"Upload with:\n  gcloud storage cp {out_dir / 'ivt.npz'} {out_dir / 'region_series.npz'} {upload}")
        return
    print(f"Wrote {out_dir}/*.npz. Upload with:\n  gcloud storage cp {out_dir}/*.npz {upload}")


if __name__ == "__main__":
    main()
