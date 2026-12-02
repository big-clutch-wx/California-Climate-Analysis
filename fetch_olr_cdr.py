"""
fetch_olr_cdr.py - downloads NOAA's daily OLR CDR files (NCEI, 1 degree) from the public AWS
bucket, for build_mjo_fields.py. No AWS account or tools needed, just this script.

    python fetch_olr_cdr.py                 # final files for 2022 on, plus the newest preliminary file
    python fetch_olr_cdr.py --from-year 2023
    python fetch_olr_cdr.py --list          # only list what the bucket holds

Files go to ./olr_cdr/. Files already there are skipped, except the preliminary file, which
is replaced whenever a newer one exists (it grows daily, about 36 hours behind).
Then:  python build_mjo_fields.py --olr-nc olr.day.mean.nc olr_cdr/<finals...> olr_cdr/<preliminary> --start 1979
The script prints that command with the files in the right order.
"""
import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

BUCKET = "https://noaa-cdr-outgoing-longwave-radiation-daily-pds.s3.amazonaws.com/"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def _tag(el):
    return el.tag.rsplit("}", 1)[-1]


def list_keys(verbose=False):
    keys, token = [], None
    while True:
        params = {"list-type": "2", "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        r = requests.get(BUCKET, params=params, timeout=60)
        if verbose or r.status_code != 200:
            print(f"listing request: HTTP {r.status_code}, {len(r.content)} bytes")
        r.raise_for_status()
        root = ET.fromstring(r.content)
        truncated, token = False, None
        for el in root:
            name = _tag(el)
            if name == "Contents":
                f = {_tag(c): c.text for c in el}
                keys.append((f.get("Key", ""), int(f.get("Size") or 0)))
            elif name == "IsTruncated":
                truncated = (el.text or "").strip() == "true"
            elif name == "NextContinuationToken":
                token = el.text
        if verbose and not keys:
            print("response started:", r.text[:500])
        if not (truncated and token):
            return keys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-year", type=int, default=2022)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", default="olr_cdr")
    args = ap.parse_args()

    allkeys = list_keys(verbose=args.list)
    keys = [(k, n) for k, n in allkeys if k.lower().endswith(".nc")]
    if args.list:
        print(f"{len(allkeys)} keys in the bucket, {len(keys)} of them .nc")
        for k, n in sorted(allkeys)[:5] + sorted(keys)[-30:]:
            print(f"{n / 1e6:8.1f} MB  {k}")
        return
    pat = re.compile(r"_s(\d{4})(\d{4})_e(\d{8})\.nc$")
    finals, prelim = [], []
    for k, n in keys:
        m = pat.search(k)
        if not m:
            continue
        year = int(m.group(1))
        (prelim if "preliminary" in k else finals).append((year, m.group(3), k, n))
    want = sorted([f for f in finals if f[0] >= args.from_year])
    if prelim:
        want.append(sorted(prelim, key=lambda p: p[1])[-1])
    if not want:
        raise SystemExit("No matching files found. Run with --list to see what the bucket holds.")
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    paths = []
    for year, end, k, n in want:
        dest = out / Path(k).name
        paths.append(str(dest))
        if dest.exists() and dest.stat().st_size == n:
            print(f"have {dest.name}")
            continue
        print(f"downloading {k} ({n / 1e6:.0f} MB) ...", flush=True)
        with requests.get(BUCKET + k, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
    for old in out.glob("*preliminary*"):                 # drop older preliminary files
        if str(out / old.name) not in paths:
            old.unlink()
    print("\nNext:")
    print("  python build_mjo_fields.py --olr-nc olr.day.mean.nc " + " ".join(paths) + " --start 1979")


if __name__ == "__main__":
    main()
