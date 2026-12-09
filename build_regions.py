"""
build_regions.py - assets/hydrologic_regions.json from DWR's official hydrologic region boundaries.

Input: the "i03 Hydrologic Regions" GeoJSON (DWR; lab.data.ca.gov/dataset/i03-hydrologic-regions, or the
ArcGIS service gis.water.ca.gov/arcgis/rest/services/Boundaries/i03_Hydrologic_Regions with f=geojson).

The ten regions are simplified together (shapely.coverage_simplify), so neighbours keep sharing exactly
the same edge: no gaps or overlaps. Each region keeps its main outline; small islands and piers are
dropped (well under 0.1% of any region). Coastal regions get a ~2 km strip out to sea, so stations on the
shore (piers, lighthouses) that the simplification would shave off stay in; inland borders are not moved.
California is not written: compare.py keeps its own outline, which includes the offshore islands.
Coordinates are written as (lat, lon), the order compare.py uses.

    pip install "shapely>=2.1"      # only needed to run this script, not by the app
    python build_regions.py i03_Hydrologic_Regions.geojson
"""
import json
import sys
from pathlib import Path

import numpy as np

TOLERANCE = 0.01          # degrees, about 1 km: a few hundred points per region
COAST_STRIP = 0.02        # degrees (about 2 km) added seaward, so shoreline stations stay in their region
OUT = Path(__file__).resolve().parent / "assets" / "hydrologic_regions.json"


def main(src):
    import shapely
    from shapely.geometry import shape
    from shapely.ops import unary_union

    g = json.load(open(src))
    by = {}
    for f in g["features"]:
        by.setdefault(f["properties"]["HR_NAME"], []).append(shape(f["geometry"]).buffer(0))
    names = sorted(by)
    regs = [unary_union(by[n]) for n in names]
    simp = shapely.coverage_simplify(np.array(regs, dtype=object), TOLERANCE)

    def main_ring(geom):
        parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        big = max(parts, key=lambda p: p.area)
        return big, [(round(y, 5), round(x, 5)) for x, y in big.exterior.coords[:-1]]

    land = unary_union(list(simp))
    try:                                                 # strips go out to sea only, not into Nevada etc.
        from shapely.geometry import Polygon
        import build_ca_mask
        other_land = unary_union([Polygon(xy).buffer(0) for xy in build_ca_mask.land_polygons()])
        land = unary_union([land, other_land])
    except Exception as exc:  # noqa: BLE001
        print(f"no GSHHS land ({exc}); strips may cross the state line")
    taken = None
    out = {}
    for n, s_ in zip(names, simp):
        strip = s_.buffer(COAST_STRIP, quad_segs=2, join_style="mitre").difference(land)
        if taken is not None:
            strip = strip.difference(taken)             # where two strips meet at sea, the first keeps it
        taken = strip if taken is None else unary_union([taken, strip])
        grown = unary_union([s_, strip]).buffer(0)
        big, ring = main_ring(grown)
        out[n] = ring
        print(f"{n:18s} {len(ring):5d} points, kept {big.area / grown.area:.4%} of the area")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"source": "DWR i03 Hydrologic Regions, simplified to %.3f deg, with a %.3f deg "
                                         "coastal strip" % (TOLERANCE, COAST_STRIP),
                               "order": "lat, lon", "regions": out}, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "i03_Hydrologic_Regions.geojson")
