"""
build_ca_mask.py - make assets/ca_mask.npz, the land masks the filled California maps use.

Run once (needs `pip install basemap-data`, like build_map_lines.py; the app itself needs only numpy).
On a 0.02 degree grid over the map area it stores:
    land  every land point (GSHHS intermediate coastline, islands over 20 km2), for shading the
          neighbouring states and Mexico
    ca    land inside the California polygon from compare.py, where the colours go

    python build_ca_mask.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath

import build_map_lines as BML

HERE = Path(__file__).resolve().parent
OUT = HERE / "assets" / "ca_mask.npz"
LAT0, LAT1, LON0, LON1, STEP = 32.2, 42.3, -125.0, -113.5, 0.02
MIN_ISLAND_KM2 = 20.0


def land_polygons():
    d = BML._data_dir()
    meta = (d / f"gshhsmeta_{BML.RES}.dat").read_text().splitlines()
    raw = (d / f"gshhs_{BML.RES}.dat").read_bytes()
    polys = []
    for line in meta:
        p = line.split()
        kind, area = int(p[0]), float(p[1])
        npts, south, north, off, nbytes = int(p[2]), float(p[3]), float(p[4]), int(p[5]), int(p[6])
        if kind != 1 or (0 <= area < MIN_ISLAND_KM2) or north < LAT0 - 1 or south > LAT1 + 1:
            continue
        xy = np.frombuffer(raw[off:off + nbytes], dtype="<f4").reshape(npts, 2).astype(float)
        xy[:, 0] = np.where(xy[:, 0] > 180, xy[:, 0] - 360, xy[:, 0])
        if xy[:, 0].max() < LON0 - 1 or xy[:, 0].min() > LON1 + 1:
            continue
        polys.append(xy)
    return polys


def main():
    lat = np.round(np.arange(LAT0, LAT1 + 1e-9, STEP), 4)
    lon = np.round(np.arange(LON0, LON1 + 1e-9, STEP), 4)
    X, Y = np.meshgrid(lon, lat)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    land = np.zeros(len(pts), bool)
    for xy in land_polygons():
        box = (pts[:, 0] >= xy[:, 0].min()) & (pts[:, 0] <= xy[:, 0].max()) & \
              (pts[:, 1] >= xy[:, 1].min()) & (pts[:, 1] <= xy[:, 1].max())
        if box.any():
            land[box] |= MPath(xy).contains_points(pts[box])
    spec = importlib.util.spec_from_file_location("compare_engine", HERE / "compare.py")
    eng = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eng)
    poly = np.array([(lo, la) for la, lo in eng.get_official_regions()["California"]["polygon"]])
    ca = land & MPath(poly).contains_points(pts)
    shape = (len(lat), len(lon))
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, lat=lat.astype("float32"), lon=lon.astype("float32"),
                        land=np.packbits(land), ca=np.packbits(ca), shape=np.array(shape))
    print(f"wrote {OUT}: {shape}, land {land.mean():.0%}, California {ca.sum():,} points, "
          f"{OUT.stat().st_size // 1024} KB")


if __name__ == "__main__":
    sys.exit(main())
