"""
build_map_lines.py - make assets/map_lines.npz, the coastlines and borders the scenario maps draw.

Run once (needs `pip install basemap-data`; nothing else uses that package). The lines come from
GSHHS (coastlines) and the Generic Mapping Tools / Basemap boundary files (country and state/province
borders), both distributed under the LGPL. They are clipped to the part of the world the maps show and
stored as NaN-separated longitude/latitude paths, so the app needs only numpy and matplotlib.

    python build_map_lines.py            # writes assets/map_lines.npz
"""
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "assets" / "map_lines.npz"
BBOX = (5.0, 80.0, -190.0, -60.0)          # lat_min, lat_max, lon_min, lon_max, degrees east
RES = "i"                                   # c, l, i: crude, low, intermediate


def _data_dir():
    import importlib.util
    spec = importlib.util.find_spec("mpl_toolkits.basemap_data")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("pip install basemap-data first")
    return Path(list(spec.submodule_search_locations)[0])


MIN_LAND_KM2 = 1500.0       # drop tiny islands
MIN_LAKE_KM2 = 8000.0       # keep the Great Lakes and the big Canadian lakes, drop the rest


def read_paths(d, name):
    meta = (d / f"{name}meta_{RES}.dat").read_text().splitlines()
    raw = (d / f"{name}_{RES}.dat").read_bytes()
    out = []
    for line in meta:
        p = line.split()
        kind, area = int(p[0]), float(p[1])
        npts, south, north, off, nbytes = int(p[2]), float(p[3]), float(p[4]), int(p[5]), int(p[6])
        if name == "gshhs":                  # 1 land, 2 lake, 3 island in a lake, 4 pond in an island
            if kind == 1 and area < MIN_LAND_KM2 and area >= 0:
                continue
            if kind >= 2 and (kind != 2 or area < MIN_LAKE_KM2):
                continue
        if north < BBOX[0] or south > BBOX[1]:
            continue
        xy = np.frombuffer(raw[off:off + nbytes], dtype="<f4").reshape(npts, 2).astype(float)
        out.append(xy)                       # columns: lon, lat
    return out


def clip_to_nan_path(paths, tol=0.0):
    """Keep the runs of points inside the box; paths are joined with NaN rows. Longitudes are
    mapped to -180..180 (some files use 0..360)."""
    pieces = []
    for xy in paths:
        lon = xy[:, 0].copy()
        lon[lon > 180.0] -= 360.0
        for shift in (0.0,):
            x, y = lon + shift, xy[:, 1]
            ok = (y >= BBOX[0]) & (y <= BBOX[1]) & (x >= BBOX[2]) & (x <= BBOX[3])
            if not ok.any():
                continue
            # split at jumps over the dateline and at points outside the box
            idx = np.flatnonzero(ok)
            breaks = np.flatnonzero((np.diff(idx) > 1) | (np.abs(np.diff(x[idx])) > 90))
            for seg in np.split(idx, breaks + 1):
                if len(seg) >= 2:
                    pieces.append(np.column_stack([x[seg], y[seg]]))
                    pieces.append(np.array([[np.nan, np.nan]]))
    return np.vstack(pieces) if pieces else np.zeros((0, 2))


def main():
    d = _data_dir()
    res = {}
    for key, name in (("coast", "gshhs"), ("countries", "countries"), ("states", "states")):
        p = clip_to_nan_path(read_paths(d, name))
        res[key] = p.astype("float32")
        print(key, len(p), "points")
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **res)
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    sys.exit(main())
