"""
fit_mjo_projection.py - fit the Wheeler-Hendon style RMM projection to ERA5 fields and match
it to BoM's observed RMM, so that model forecasts can be turned into RMM1/RMM2.

Input   mjo_fields_daily.npz   from build_mjo_fields.py
        BoM's RMM text file    downloaded from the BoM address below, or --rmm FILE
Output  mjo_projection.npz     upload next to the fields file:
            gcloud storage cp mjo_projection.npz gs://cawn2/analogs/

How it works (the CPC/Gottschalck et al. adaptation of Wheeler and Hendon 2004):
  1. anomalies = field minus its seasonal cycle (mean + 3 harmonics, 1991-2020)
  2. remove the previous 120-day mean (takes out ENSO-scale variability)
  3. divide each field by its own spatial-mean standard deviation
  4. leading two EOFs of the combined OLR, u850, u200 longitude profiles
  5. a 2x2 matrix that maps those two principal components onto BoM's RMM1, RMM2
     (the EOFs are the same pair up to rotation and sign, and ERA5 differs a little from
     the NOAA data BoM uses, so this keeps the phases and amplitudes on BoM's scale)
It prints how well the result reproduces BoM's index; stop and look if the correlations
are below about 0.9.

    python fit_mjo_projection.py
    python fit_mjo_projection.py --fields mjo_fields_daily.npz --rmm rmm.74toRealtime.txt
"""

import argparse

import numpy as np
import pandas as pd

import mjo_defs as M

RMM_URL = "https://www.bom.gov.au/clim_data/IDCKGEM000/rmm.74toRealtime.txt"


def load_rmm(path):
    import oscillations as O

    if path:
        text = open(path, encoding="utf-8", errors="replace").read()
    else:
        import requests

        r = requests.get(RMM_URL, timeout=60, headers=O.UA)
        r.raise_for_status()
        text = r.text
    return O.parse_rmm(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fields", default="mjo_fields_daily.npz")
    ap.add_argument("--rmm")
    ap.add_argument("--out", default="mjo_projection.npz")
    ap.add_argument("--min-corr", type=float, default=0.85)
    ap.add_argument("--force", action="store_true", help="write the file even if the match is poor")
    args = ap.parse_args()

    with np.load(args.fields) as f:
        days = f["dates"].astype("int64").astype("datetime64[D]")
        x = np.stack([f[v] for v in M.VARS], axis=1).astype(float)          # [n, 3, 144]
    idx = pd.DatetimeIndex(days)
    print(f"fields: {len(days)} days, {days[0]} to {days[-1]}")

    coef = M.fit_climatology(days, x)                                       # [7, 3, 144]
    anom = x - M.climatology(days, coef)
    low = (pd.DataFrame(anom.reshape(len(anom), -1), index=idx)
           .rolling(M.LOWFREQ_DAYS, min_periods=M.LOWFREQ_DAYS).mean().to_numpy().reshape(anom.shape))
    a2 = anom - low
    ok = np.isfinite(a2).all(axis=(1, 2))
    yrs = idx.year.to_numpy()
    base = ok & (yrs >= M.BASE_YEARS[0]) & (yrs <= M.BASE_YEARS[1])
    if base.sum() < 3000:
        raise SystemExit(f"Only {base.sum()} usable days in {M.BASE_YEARS}; need the 1991-2020 record.")
    norm = np.sqrt((a2[base] ** 2).mean(axis=(0, 2)))                       # per variable
    print("normalisation (olr W m-2, u850, u200 m/s):", np.round(norm, 2))
    X = (a2 / norm[None, :, None]).reshape(len(a2), -1)

    cov = X[base].T @ X[base] / base.sum()
    w, V = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    print("variance explained by EOF1..4: " + ", ".join(f"{100 * v / w.sum():.1f}%" for v in w[:4]))
    E = V[:, :2]
    P = np.full((len(X), 2), np.nan)
    P[ok] = X[ok] @ E
    sig = np.nanstd(P[base], axis=0)

    rmm = load_rmm(args.rmm)
    both = idx.intersection(rmm.index)
    sel = np.isin(idx, both) & ok
    Pn = P[sel] / sig
    tgt = rmm.loc[idx[sel], ["rmm1", "rmm2"]].to_numpy()
    B, *_ = np.linalg.lstsq(Pn, tgt, rcond=None)                            # [2, 2]
    hat = Pn @ B
    c1, c2 = (np.corrcoef(hat[:, i], tgt[:, i])[0, 1] for i in (0, 1))
    amp_h, amp_t = np.hypot(*hat.T), np.hypot(*tgt.T)
    ca = np.corrcoef(amp_h, amp_t)[0, 1]
    ph_h, _ = M.phase_amp(hat[:, 0], hat[:, 1])
    ph_t, _ = M.phase_amp(tgt[:, 0], tgt[:, 1])
    strong = amp_t > 1.0
    agree = float((ph_h[strong] == ph_t[strong]).mean())
    near = float((np.abs(((ph_h[strong] - ph_t[strong]) + 4) % 8 - 4) <= 1).mean())
    print(f"match to BoM RMM over {sel.sum()} days ({idx[sel][0]:%Y-%m-%d} to {idx[sel][-1]:%Y-%m-%d}):")
    print(f"   correlation RMM1 {c1:.3f}, RMM2 {c2:.3f}, amplitude {ca:.3f}")
    print(f"   phase agrees on {100 * agree:.0f}% of days with BoM amplitude > 1 "
          f"({100 * near:.0f}% within one phase)")
    if min(c1, c2) < args.min_corr and not args.force:
        raise SystemExit(f"Match below {args.min_corr}: not written. Check the fields file (OLR sign and units, "
                         "date alignment) or rerun with --force to write it anyway.")

    W = (E / sig) @ B                                                       # [432, 2]
    lowfreq = anom[-M.LOWFREQ_DAYS:].mean(axis=0)                           # [3, 144]
    np.savez_compressed(args.out, lon=M.LON, vars=np.array(M.VARS), clim_coef=coef, norm=norm, W=W,
                        lowfreq=lowfreq, lowfreq_end=np.int32(days[-1].astype("int64")),
                        corr=np.array([c1, c2, ca]), fit_start=np.int32(days[sel][0].astype("int64")),
                        fit_end=np.int32(days[sel][-1].astype("int64")))
    print(f"Wrote {args.out} (low-frequency mean to {days[-1]}). Upload with:\n"
          f"  gcloud storage cp {args.out} gs://cawn2/analogs/")


if __name__ == "__main__":
    main()
