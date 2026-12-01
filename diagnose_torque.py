"""
diagnose_torque.py - compare the ERA5 history, the job's daily record and the job's forecast for
the torque and jet indices, in raw units and as the app standardizes them. Prints text only.

    python diagnose_torque.py                       # uses the files in the bucket
    python diagnose_torque.py --hist climate_indices_daily.npz
"""
import argparse
import io

import numpy as np
import pandas as pd
import requests

import oscillations as O


def load(src):
    if src.startswith("http"):
        r = requests.get(src, timeout=180, headers=O.UA)
        r.raise_for_status()
        src = io.BytesIO(r.content)
    return np.load(src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist", default=O.DERIVED_URL)
    args = ap.parse_args()
    h = load(args.hist)
    hd = pd.DatetimeIndex(h["dates"].astype("int64").astype("datetime64[D]"))
    print(f"history: {hd[0].date()} .. {hd[-1].date()}  (msl_source: {h['msl_source'] if 'msl_source' in h.files else '?'})")
    try:
        r = load(O.RECENT_URL)
        rd = pd.DatetimeIndex(r["dates"].astype("int64").astype("datetime64[D]"))
        print(f"job daily record: {rd[0].date()} .. {rd[-1].date()}")
    except Exception as exc:  # noqa: BLE001
        r, rd = None, None
        print("job daily record: not available:", exc)
    fcs = {}
    for model in ("eps", "aifs-ens", "aifs-single", "wn2"):
        try:
            meta = requests.get(O.BUCKET + f"indices/{model}/latest.json", timeout=30, headers=O.UA).json()
            fcs[model] = (meta, load(O.BUCKET + meta["file"]))
        except Exception:  # noqa: BLE001
            pass
    for key in ("eamt", "npj", "eaj"):
        if key not in h.files:
            continue
        s = pd.Series(h[key].astype(float), index=hd).dropna()
        st = O.Standardizer(s.index, s.values)
        print(f"\n=== {key} ===")
        yr = s[(s.index.year >= 1991) & (s.index.year <= 2020)]
        print(f"history 1991-2020: mean {yr.mean():.2f}, sd {yr.std():.2f}; Nov-Dec mean {yr[yr.index.month >= 11].mean():.2f}, "
              f"sd {yr[yr.index.month >= 11].std():.2f}")

        def show(label, dates, vals):
            dates = pd.DatetimeIndex(dates)
            clim = O._design(dates, 3) @ st.mean_coef
            z = st.z(dates, vals)
            for d, v, c, zz in zip(dates, vals, clim, z):
                print(f"  {label:9s} {d.date()}  raw {v:8.2f}  seasonal mean {c:8.2f}  anomaly {v - c:8.2f}  z {zz:+.2f}")
        t = s.iloc[-6:]
        show("history", t.index, t.values)
        if r is not None and key in r.files:
            a = pd.Series(r[key].astype(float), index=rd).dropna()
            show("job", a.index[:8], a.values[:8])
            show("job", a.index[-4:], a.values[-4:])
        for model, (meta, a) in fcs.items():
            if key not in a.files:
                continue
            vd = pd.DatetimeIndex(a["valid_days"].astype("int64").astype("datetime64[D]"))
            raw = np.nanmean(np.asarray(a[key], dtype=float), axis=0)
            idx = [i for i in (0, 1, 3, 6, 10, len(vd) - 1) if i < len(vd)]
            show(f"{model}", vd[idx], raw[idx])


if __name__ == "__main__":
    main()
