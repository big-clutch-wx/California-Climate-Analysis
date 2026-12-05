"""
scenarios.py - group the members of the forecast ensembles into a few 500 hPa scenarios and find
the historical analogs that match each scenario best.

Nothing here imports Streamlit, so it can be tested on its own. analogs.py supplies the ERA5
archive, the anomaly calculation and the analog ranking; scenario_map.py draws the maps.

METHOD
  1. Take every member of the chosen ensembles (EPS, AIFS-ENS, WN2) for one valid date and turn its
     500 hPa heights into anomalies exactly as the analog search does (smooth 1991-2020 seasonal
     cycle, optional trend removed).
  2. Each ensemble gets the same total weight, so a model with 64 members does not outvote one
     with 51. That is how the site's single-point blend works too.
  3. Cluster the anomaly maps over the matching domain with weighted k-means (cos(latitude) area
     weights, k-means++ starts, the best of many restarts). The clusters are the scenarios,
     lettered A, B, ... from the largest share down.
  4. Each scenario's centroid (the mean anomaly map of its members) is used as the target of an
     ordinary analog search, so every scenario gets its own closest historical matches.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import analogs

LABELS = "ABCDEFGHIJ"


@dataclass
class Scenario:
    label: str                 # "A", "B", ...
    members: np.ndarray        # indices into the pooled member list
    share: float               # weighted share of the blend, 0..1
    counts: dict               # model -> number of members in this scenario
    anom: np.ndarray           # centroid anomaly [ny, nx], metres
    z: np.ndarray              # mean absolute height [ny, nx], metres


@dataclass
class ScenarioSet:
    date: pd.Timestamp
    lat: np.ndarray
    lon: np.ndarray
    domain: tuple
    models: list                       # model names in the pool
    n_models: dict                     # model -> member count used
    inits: dict                        # model -> run time
    mean_anom: np.ndarray              # blend mean anomaly [ny, nx]
    mean_z: np.ndarray                 # blend mean height [ny, nx]
    scenarios: list = field(default_factory=list)
    model_of: np.ndarray = None        # model name of each pooled member
    member_no: np.ndarray = None       # member number inside its model
    label_of: np.ndarray = None        # scenario index of each pooled member
    detrended: bool = True
    weight: np.ndarray = None          # weight of each pooled member (each model sums to 1/n_models)

    @property
    def n_total(self):
        return int(sum(self.n_models.values()))


# ---------------------------------------------------------------------------
# Pooling and clustering
# ---------------------------------------------------------------------------

def pool_members(prep, runs, date):
    """Stack every member of every run for one valid date.

    runs: {model name: MemberZ500}. Returns z [N, ny, nx] in metres on the archive grid, the
    anomalies of the same shape, the model name and member number of each row, and a weight per
    row that gives each model the same total weight. Members with missing values are skipped.
    """
    zs, anoms, model_of, member_no = [], [], [], []
    for name, run in runs.items():
        f = run.fields(prep.lat, prep.lon, date)               # [member, ny, nx]
        for m in range(f.shape[0]):
            if not np.isfinite(f[m]).all():
                continue
            zs.append(f[m])
            anoms.append(analogs.target_from_field(prep, f[m], date))
            model_of.append(name)
            member_no.append(m + 1)
    if not zs:
        raise ValueError("None of the ensemble members has a complete 500 hPa field for that date.")
    model_of = np.array(model_of)
    w = np.empty(len(zs))
    for name in set(model_of):
        sel = model_of == name
        w[sel] = 1.0 / sel.sum()
    return (np.array(zs), np.array(anoms), model_of, np.array(member_no), w / w.sum())


def _features(prep, anom, domain):
    """Anomaly maps [N, ny, nx] -> rows of the matching domain, area-weighted (sqrt cos lat)."""
    iy, ix = analogs.domain_slices(prep, domain)
    ys, xs = slice(iy[0], iy[-1] + 1), slice(ix[0], ix[-1] + 1)
    coslat = np.cos(np.deg2rad(prep.lat[ys]))[:, None] * np.ones((1, xs.stop - xs.start))
    area = np.sqrt(coslat / coslat.mean()).reshape(-1)
    return anom[:, ys, xs].reshape(len(anom), -1) * area


def weighted_kmeans(X, w, k, n_init=40, iters=100, seed=7):
    """Weighted k-means. Returns (labels, centres) from the best of n_init starts."""
    rng = np.random.default_rng(seed)
    n = len(X)
    k = int(min(k, n))
    best = None
    for _ in range(n_init):
        first = rng.choice(n, p=w)
        idx = [first]
        d2 = ((X - X[first]) ** 2).sum(1)
        for _ in range(1, k):
            p = w * d2
            if p.sum() <= 0:
                idx.append(int(rng.integers(n)))
            else:
                idx.append(int(rng.choice(n, p=p / p.sum())))
            d2 = np.minimum(d2, ((X - X[idx[-1]]) ** 2).sum(1))
        C = X[idx].copy()
        for _ in range(iters):
            D = ((X[:, None, :] - C[None]) ** 2).sum(2)
            lab = D.argmin(1)
            newC = C.copy()
            for j in range(k):
                m = lab == j
                if m.any():
                    newC[j] = (w[m, None] * X[m]).sum(0) / w[m].sum()
            if np.allclose(newC, C):
                break
            C = newC
        D = ((X[:, None, :] - C[None]) ** 2).sum(2)
        lab = D.argmin(1)
        inertia = float((w * D.min(1)).sum())
        if best is None or inertia < best[0]:
            best = (inertia, lab, C)
    return best[1], best[2]


def make_scenarios(prep, runs, date, domain, k=5, seed=7):
    """Cluster the pooled members into k scenarios. See the module docstring."""
    z, anom, model_of, member_no, w = pool_members(prep, runs, date)
    X = _features(prep, anom, domain)

    k = max(1, min(int(k), len(X)))
    lab, _ = weighted_kmeans(X, w, k, seed=seed)

    # order the scenarios by weighted share, largest first
    shares = np.array([w[lab == j].sum() for j in range(k)])
    order = [j for j in np.argsort(-shares) if (lab == j).any()]
    remap = {old: new for new, old in enumerate(order)}
    lab = np.array([remap[v] for v in lab])

    names = list(runs)
    ss = ScenarioSet(
        date=pd.Timestamp(date), lat=prep.lat, lon=prep.lon, domain=domain, models=names,
        n_models={n: int((model_of == n).sum()) for n in names},
        inits={n: runs[n].init for n in names},
        mean_anom=(w[:, None, None] * anom).sum(0), mean_z=(w[:, None, None] * z).sum(0),
        model_of=model_of, member_no=member_no, label_of=lab, detrended=prep.trend is not None,
        weight=w)
    for new in range(len(order)):
        m = lab == new
        wm = w[m] / w[m].sum()
        ss.scenarios.append(Scenario(
            label=LABELS[new], members=np.flatnonzero(m), share=float(w[m].sum()),
            counts={n: int((model_of[m] == n).sum()) for n in names},
            anom=(wm[:, None, None] * anom[m]).sum(0), z=(wm[:, None, None] * z[m]).sum(0)))
    return ss


# ---------------------------------------------------------------------------
# Analogs for each scenario
# ---------------------------------------------------------------------------

def scenario_analogs(prep, ss, n=3, window_days=183, min_sep_days=5, by="corr"):
    """Closest historical days to each scenario's centroid. One DataFrame, a scenario column first."""
    frames = []
    for sc in ss.scenarios:
        r = analogs.rank_analogs(prep, sc.anom, ss.domain, n=n, window_days=window_days,
                                 target_date=ss.date, min_sep_days=min_sep_days, by=by)
        r.insert(0, "scenario", sc.label)
        frames.append(r)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def analog_height(prep, index):
    """Absolute 500 hPa height (m) of an archive day: its anomaly plus the seasonal cycle and trend."""
    index = int(index)
    d = prep.dates[index:index + 1]
    clim = (analogs._design(d, (prep.coef.shape[0] - 1) // 2) @ prep.coef).reshape(len(prep.lat), len(prep.lon))
    out = prep.anom[index].astype(float) + clim
    if prep.trend is not None:
        icpt, slope = prep.trend
        out = out + (icpt + slope * analogs._year_frac(d)[0]).reshape(out.shape)
    return out


def composite(prep, indices):
    """Mean anomaly and mean absolute height (m) over archive days `indices` (vectorized)."""
    idx = np.asarray(indices, dtype=int)
    if not len(idx):
        raise ValueError("no days to average")
    anom = np.nanmean(prep.anom[idx].astype(float), axis=0)
    d = prep.dates[idx]
    clim = (analogs._design(d, (prep.coef.shape[0] - 1) // 2) @ prep.coef).mean(axis=0)
    out = anom + clim.reshape(anom.shape)
    if prep.trend is not None:
        icpt, slope = prep.trend
        out = out + (icpt + slope * analogs._year_frac(d).mean()).reshape(anom.shape)
    return anom, out


def episode_groups(days, gap=3):
    """Split sorted dates into runs; a gap of more than `gap` days starts a new run."""
    days = pd.DatetimeIndex(days).sort_values()
    if not len(days):
        return []
    breaks = np.flatnonzero(np.diff(days.values.astype("datetime64[D]").astype(np.int64)) > gap) + 1
    return [days[a:b] for a, b in zip(np.r_[0, breaks], np.r_[breaks, len(days)])]


def _t975(df):
    """Two-sided 95% critical value of Student's t (Cornish-Fisher; good to 0.01 for df >= 3)."""
    z = 1.959964
    df = float(df)
    return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


def significant_mean(prep, groups, min_groups=5):
    """Grid points where the mean anomaly over `groups` differs from zero at the 95% level.

    groups: list of archive-index arrays, one per episode. Days inside an episode are not
    independent, so each episode is averaged first and the test runs on the episode means
    (one-sample t-test). Returns a bool [ny, nx] array, or None with too few episodes."""
    means = [np.nanmean(prep.anom[np.asarray(g, dtype=int)].astype(float), axis=0)
             for g in groups if len(g)]
    n = len(means)
    if n < min_groups:
        return None
    m = np.stack(means)
    mu = np.nanmean(m, axis=0)
    sd = np.nanstd(m, axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.abs(mu) / (sd / np.sqrt(n))
    return np.nan_to_num(t, nan=0.0) > _t975(n - 1)


def archive_indices(prep, dates):
    """Positions in the archive of the given dates (those it has)."""
    want = np.asarray(pd.DatetimeIndex(dates).values.astype("datetime64[D]"))
    have = np.asarray(prep.dates, dtype="datetime64[D]")
    pos = np.searchsorted(have, want)
    ok = (pos < len(have)) & (have[np.minimum(pos, len(have) - 1)] == want)
    return pos[ok]



# ---------------------------------------------------------------------------
# Earlier runs measured against today's scenarios
# ---------------------------------------------------------------------------

def assign_shares(prep, ss, runs, date):
    """Share of `runs` (an earlier set of runs) closest to each of today's scenarios.

    Each earlier member goes to the scenario whose average map it is nearest, in the same
    area-weighted anomaly space the scenarios were found in. Each ensemble counts equally.
    Returns (shares {label: fraction}, number of members).
    """
    z, anom, model_of, member_no, w = pool_members(prep, runs, date)
    X = _features(prep, anom, ss.domain)
    C = _features(prep, np.array([sc.anom for sc in ss.scenarios]), ss.domain)
    lab = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
    return {sc.label: float(w[lab == j].sum()) for j, sc in enumerate(ss.scenarios)}, len(X)


# ---------------------------------------------------------------------------
# The members' own precipitation
# ---------------------------------------------------------------------------

def member_precip(ss, cubes, mask_fn, start, hours):
    """Each pooled member's precipitation total (inches) over [start, start + hours] (UTC).

    cubes: {model: (cube dict, init Timestamp)} with the published precipitation cube of the
    same run as the 500 hPa file (precip [member, window, lat, lon] in 1/scale mm per 6 h window
    ending at init + lead_hours). mask_fn(lat, lon) -> bool [ny, nx] picks the grid points to
    average. Returns (values [N] with NaN where a model has no cube, notes {model: text}).
    """
    vals = np.full(len(ss.model_of), np.nan)
    notes = {}
    start = pd.Timestamp(start)
    for model in ss.models:
        rows = np.flatnonzero(ss.model_of == model)
        if model not in cubes:
            notes[model] = "no precipitation file for this run"
            continue
        cube, init = cubes[model]
        p = cube["precip"]
        if p.shape[0] < int(ss.member_no[rows].max()):
            notes[model] = (f"the precipitation file has {p.shape[0]} members and the 500 hPa file "
                            f"{int(ss.member_no[rows].max())}, so they cannot be paired")
            continue
        ends = pd.Timestamp(init) + pd.to_timedelta(cube["lead_hours"].astype(int), unit="h")
        sel = (ends > start) & (ends <= start + pd.Timedelta(hours=hours))
        if sel.sum() * 6 < hours:
            notes[model] = "the run does not reach the end of the window"
            continue
        mask = mask_fn(np.asarray(cube["lat"], float), np.asarray(cube["lon"], float))
        if not mask.any():
            notes[model] = "no grid points inside the area"
            continue
        tot = p[:, sel].astype("float64").sum(axis=1) / float(cube["scale"])        # [member, lat, lon] mm
        area = tot[:, mask].mean(axis=1) / 25.4
        vals[rows] = area[ss.member_no[rows] - 1]
    return vals, notes


def weighted_stats(values, weights, thr):
    """(mean, median, % above thr) with weights; NaN values ignored."""
    ok = np.isfinite(values)
    if not ok.any():
        return np.nan, np.nan, np.nan
    v, w = values[ok], weights[ok] / weights[ok].sum()
    order = np.argsort(v)
    cw = np.cumsum(w[order])
    med = float(v[order][np.searchsorted(cw, 0.5)])
    return float((w * v).sum()), med, float(100 * w[v > thr].sum())
