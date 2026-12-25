"""WeatherNext 2 medium-range precipitation, averaged over hydrologic regions.

Source: Open-Meteo ensemble API, model google_weathernext2_ensemble
(64 members, 0.25 degree grid, 15 days, runs at 00 and 12 UTC).

Daily totals are built from the hourly values. The API's daily precipitation_sum
is blank for some days that the hourly data covers, so summing the 24 hours of
each local day gives a complete window.

This module does not import compare.py. The app passes in the region polygon
and point-in-polygon function it already loaded, so boundaries are defined once.
"""
import io
import re
import time

import numpy as np
import pandas as pd
import requests

ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
MODEL = "google_weathernext2_ensemble"
MAX_POINTS_PER_CALL = 50
PAUSE_BETWEEN_CALLS_S = 2.0
MM_PER_INCH = 25.4


def grid_points(polygon, in_polygon, step=0.5):
    """Grid centers inside a polygon. polygon is a list of (lat, lon) pairs."""
    lats = [p[0] for p in polygon]
    lons = [p[1] for p in polygon]
    points = []
    for lat in np.arange(min(lats), max(lats) + step, step):
        for lon in np.arange(min(lons), max(lons) + step, step):
            if in_polygon((lat, lon), polygon):
                points.append((round(float(lat), 4), round(float(lon), 4)))
    return points


def _get_with_retry(params):
    """GET the ensemble endpoint. One retry after a capped wait on a 429."""
    resp = None
    for attempt in range(2):
        resp = requests.get(ENSEMBLE_URL, params=params, timeout=60)
        if resp.status_code != 429:
            resp.raise_for_status()
            return resp.json()
        if attempt == 0:
            wait = min(float(resp.headers.get("Retry-After", 10)), 20)
            time.sleep(wait)
    raise RuntimeError(
        "Open-Meteo is rate limiting this app right now. Wait a few minutes and "
        "reload, or use a coarser grid. Server said: " + resp.text[:200]
    )


# ---------------------------------------------------------------------------
# WeatherNext 2 straight from Google (published by the wn2_job in the cawn2 bucket)
# ---------------------------------------------------------------------------
CUBE_BASE = "https://storage.googleapis.com/cawn2/"
CUBE_MAX_AGE_H = 30          # older than this and we fall back to Open-Meteo
_CUBE_CACHE = {}              # prefix -> (file key, cube)
CUBE_SOURCES = {
    # model name: (bucket folder, label shown as the data source)
    "WN2": ("wn2", "Google WeatherNext 2 (direct)"),
    "EPS": ("eps", "ECMWF open data (direct)"),
    "AIFS-ENS": ("aifs", "ECMWF open data (direct)"),
}


def load_cube(prefix):
    """Newest published run in <prefix>/: (cube dict, meta dict). Raises if missing or too old."""
    meta = requests.get(CUBE_BASE + prefix + "/latest.json", timeout=20)
    meta.raise_for_status()
    meta = meta.json()
    init = pd.Timestamp(meta["init_utc"]).tz_convert("UTC")
    age_h = (pd.Timestamp.now(tz="UTC") - init) / pd.Timedelta(hours=1)
    if age_h > CUBE_MAX_AGE_H:
        raise ValueError(f"published {prefix} run is {age_h:.0f} h old")
    # A forced re-run rewrites the same file name, so key on when it was generated too,
    # and put that in the URL so a cached copy of the old file is not served.
    version = str(meta.get("generated_utc", ""))
    key = meta["file"] + "|" + version
    cached = _CUBE_CACHE.get(prefix)
    if cached is None or cached[0] != key:
        resp = requests.get(CUBE_BASE + meta["file"], params={"v": version}, timeout=120)
        resp.raise_for_status()
        with np.load(io.BytesIO(resp.content)) as z:
            cube = {k: z[k] for k in ("precip", "lat", "lon", "lead_hours", "scale")}
        _CUBE_CACHE[prefix] = (key, cube)      # keep only the newest run per model
    return _CUBE_CACHE[prefix][1], meta


CA_BOX = (32.0, 42.25, -124.75, -113.75)       # lat0, lat1, lon0, lon1 for the California map


def model_mean_hourly_grid(model, box=CA_BOX, timezone="America/Los_Angeles"):
    """One model's member-mean hourly precipitation (mm) over a box, from the published run:
    (local hour-ending times, lat, lon, values[hour, ny, nx]). 6 h totals are spread evenly over
    their hours, as in wn2_cube_hourly."""
    prefix, _ = CUBE_SOURCES[model]
    cube, meta = load_cube(prefix)
    init = pd.Timestamp(meta["init_utc"]).tz_convert("UTC")
    lat, lon = cube["lat"].astype(float), cube["lon"].astype(float)
    iy = np.nonzero((lat >= box[0]) & (lat <= box[1]))[0]
    ix = np.nonzero((lon >= box[2]) & (lon <= box[3]))[0]
    sub = cube["precip"][:, :, iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1].astype("float32")
    win = sub.mean(axis=0) / float(cube["scale"])                  # (window, ny, nx), member mean
    lead = cube["lead_hours"].astype(int)
    hours = np.arange(1, int(lead.max()) + 1)
    window_of_hour = np.searchsorted(lead, hours)
    width = np.diff(np.concatenate([[0], lead]))[window_of_hour]
    local = (init + pd.to_timedelta(hours, unit="h")).tz_convert(timezone).tz_localize(None)
    return local, lat[iy[0]:iy[-1] + 1], lon[ix[0]:ix[-1] + 1], win[window_of_hour] / width[:, None, None], init


def blend_mean_grid(first_day, last_day, box=CA_BOX):
    """Blend-mean precipitation (in) for the Pacific days first_day..last_day on the WN2 grid:
    each model's member mean, then the models averaged with equal weight (as in the point blend).
    A model counts only if its run covers every hour of those days. Returns
    (lat, lon, total_in[ny, nx], {model: init}) or raises if no model covers the days."""
    d0 = pd.Timestamp(first_day).normalize()
    d1 = pd.Timestamp(last_day).normalize() + pd.Timedelta(days=1)       # exclusive end
    need = int((d1 - d0) / pd.Timedelta(hours=1))
    fields, used, grid = [], {}, None
    for model in CUBE_SOURCES:
        try:
            local, lat, lon, vals, init = model_mean_hourly_grid(model, box)
        except Exception:  # noqa: BLE001 - a missing model just drops out
            continue
        # hour-ending label t covers (t-1h, t]: the day's hours end at 01:00 ... 24:00
        sel = (local > d0) & (local <= d1)
        if sel.sum() < need:
            continue
        total = vals[sel].sum(axis=0) / 25.4
        if grid is None:
            grid = (lat, lon)
        else:                                  # put other models on the first model's grid (nearest cell)
            jy = np.array([_nearest(lat, v) for v in grid[0]])
            jx = np.array([_nearest(lon, v) for v in grid[1]])
            total = total[np.ix_(jy, jx)]
        fields.append(total)
        used[model] = init
    if not fields:
        raise ValueError("no model run covers those days")
    return grid[0], grid[1], np.mean(fields, axis=0), used


def common_blend_days():
    """Pacific days fully covered by every published model run (for the map's day picker)."""
    days = None
    for model in CUBE_SOURCES:
        try:
            local, *_ = model_mean_hourly_grid(model, box=(37, 37.3, -122, -121.7))
        except Exception:  # noqa: BLE001
            continue
        # an hour-ending label at midnight belongs to the day before
        lab = (local - pd.Timedelta(minutes=1)).floor("D")
        cnt = pd.Series(1, index=lab).groupby(level=0).size()
        full = set(cnt[cnt >= 23].index)       # 23 or 25 on DST days
        days = full if days is None else days & full
    return sorted(days or [])


def load_wn2_cube():
    return load_cube("wn2")


def _nearest(axis, value):
    return int(np.argmin(np.abs(np.asarray(axis, dtype=float) - value)))


def wn2_cube_hourly(points, timezone="America/Los_Angeles", model="WN2", average=False):
    """Hourly member precipitation (mm) for each (lat, lon), from the published run.

    Same columns as fetch_daily_precip: member, time (local), grid_index, precip_mm.
    The source is 6-hourly totals on a 0.25 degree grid. Each 6 h total is spread
    evenly over its six hours, labelled by the hour's end like Open-Meteo, so the
    rest of the pipeline (24-hour complete-day rule, regional means) is unchanged.
    average=True returns one series per member, the mean over the points (grid_index 0).
    """
    prefix, label = CUBE_SOURCES[model]
    cube, meta = load_cube(prefix)
    init = pd.Timestamp(meta["init_utc"]).tz_convert("UTC")
    scale = float(cube["scale"])
    lead = cube["lead_hours"].astype(int)              # window end, hours after init
    n_members = cube["precip"].shape[0]
    hours = np.arange(1, int(lead.max()) + 1)          # hour-ending labels
    window_of_hour = np.searchsorted(lead, hours)      # which 6 h window holds each hour
    width = np.diff(np.concatenate([[0], lead]))[window_of_hour]
    utc = init + pd.to_timedelta(hours, unit="h")
    local = utc.tz_convert(timezone).tz_localize(None)
    if meta.get("has_control", True):
        names = ["precipitation_control"] + [f"precipitation_member{i:02d}" for i in range(1, n_members)]
    else:                                   # no control run in this feed
        names = [f"precipitation_member{i:02d}" for i in range(1, n_members + 1)]

    frames = []
    cells = [(_nearest(cube["lat"], lat), _nearest(cube["lon"], lon)) for lat, lon in points]
    if average:
        cells = [tuple(np.array(cells).T)]
    for gi, (i, j) in enumerate(cells):
        win = cube["precip"][:, :, i, j].astype("float32") / scale       # (member, window)
        if average:
            win = win.mean(axis=2)
        hourly = win[:, window_of_hour] / width                           # (member, hour)
        frames.append(pd.DataFrame({
            "member": np.repeat(names, hours.size),
            "time": np.tile(local, n_members),
            "grid_index": gi,
            "precip_mm": hourly.ravel(),
        }))
    out = pd.concat(frames, ignore_index=True)
    out.attrs["source"] = label
    out.attrs["init_utc"] = str(init)
    return out


def fetch_daily_precip(points, forecast_days=16, timezone="America/Los_Angeles"):
    """Hourly member precipitation for each point, as a long DataFrame.

    Columns: member, time (local), grid_index, precip_mm. The name is kept from
    earlier versions; the values are hourly. Member columns are matched on the
    'precipitation' prefix and 'member' in the name, and should be checked on the
    first real response.
    """
    try:
        return wn2_cube_hourly(points, timezone=timezone)
    except Exception:  # noqa: BLE001 - fall back to Open-Meteo
        pass
    rows = []
    chunks = [points[i:i + MAX_POINTS_PER_CALL]
              for i in range(0, len(points), MAX_POINTS_PER_CALL)]
    for n, chunk in enumerate(chunks):
        if n > 0:
            time.sleep(PAUSE_BETWEEN_CALLS_S)
        start = n * MAX_POINTS_PER_CALL
        payload = _get_with_retry({
            "latitude": ",".join(str(p[0]) for p in chunk),
            "longitude": ",".join(str(p[1]) for p in chunk),
            "hourly": "precipitation",
            "models": MODEL,
            "forecast_days": forecast_days,
            "timezone": timezone,
        })
        locations = payload if isinstance(payload, list) else [payload]
        for offset, loc in enumerate(locations):
            hourly = loc["hourly"]
            times = pd.to_datetime(hourly["time"])
            for key, values in hourly.items():
                if key == "time" or not key.startswith("precipitation"):
                    continue
                # The plain 'precipitation' field is the control run, the 64th
                # ensemble member. Numbered fields are members 1 to 63.
                member = "precipitation_control" if key == "precipitation" else key
                for t, value in zip(times, values):
                    rows.append({
                        "member": member,
                        "time": t,
                        "grid_index": start + offset,
                        "precip_mm": value,
                    })
    return pd.DataFrame(rows)


def region_plume(points, model, max_days=15):
    """(6-hourly member totals averaged over the points, last data hour) from the published run."""
    import plume
    raw = wn2_cube_hourly(points, model=model, average=True)
    return plume.steps(raw, member_region_means(raw, max_days=max_days)), raw["time"].max()


def member_region_means(raw, max_days=15):
    """Regional daily totals per member (mm), from hourly values.

    1. Sum each grid cell's hourly values by local day.
    2. Keep only days with all 24 hours present, so partial days are dropped.
    3. Average the cells inside the region, per member and day.
    4. Keep the first max_days complete days.
    """
    if raw.empty:
        return pd.DataFrame(columns=["member", "date", "region_precip_mm"])

    df = raw.dropna(subset=["precip_mm"]).copy()
    df["date"] = df["time"].dt.normalize()

    cell_daily = (
        df.groupby(["member", "grid_index", "date"])["precip_mm"]
        .agg(total="sum", hours="count")
        .reset_index()
    )
    cell_daily = cell_daily[cell_daily["hours"] == 24]

    region = (
        cell_daily.groupby(["member", "date"], as_index=False)["total"].mean()
        .rename(columns={"total": "region_precip_mm"})
    )
    keep_dates = sorted(region["date"].unique())[:max_days]
    return region[region["date"].isin(keep_dates)].reset_index(drop=True)


def cumulative_summary(per_member):
    """Cumulative precipitation in inches, rounded to 0.01.

    Each member is accumulated on its own first, then the mean and percentiles
    are taken across members. Accumulating the daily percentiles instead would
    give a different and misleading total.
    """
    df = per_member.sort_values(["member", "date"]).copy()
    df["cum_mm"] = df.groupby("member")["region_precip_mm"].cumsum()
    df["cum_in"] = df["cum_mm"] / MM_PER_INCH
    summary = (
        df.groupby("date")["cum_in"]
        .describe(percentiles=[0.1, 0.5, 0.9])
        .rename(columns={"10%": "p10", "50%": "median", "90%": "p90"})
        [["mean", "p10", "median", "p90"]]
        .reset_index()
    )
    for col in ["mean", "p10", "median", "p90"]:
        summary[col] = summary[col].round(2)
    return summary


def daily_matrix(region_members, metric="chance", threshold_in=0.10):
    """Region-by-day table from per-member regional daily totals.

    region_members: {region_name: DataFrame[member, date, region_precip_mm]}
    metric "chance": percent of members whose regional-average daily total is at
        or above threshold_in inches.
    metric "median": median across members of the regional daily total, inches.
    Values are for the region-wide average, not for any single point in it.
    """
    rows = {}
    for region, pm in region_members.items():
        inches = pm["region_precip_mm"] / MM_PER_INCH
        by_day = pm["date"]
        if metric == "chance":
            rows[region] = (inches >= threshold_in).groupby(by_day).mean() * 100
        else:
            rows[region] = inches.groupby(by_day).median()
    return pd.DataFrame(rows).T.sort_index(axis=1)


def member_matrix(per_member, cumulative=False):
    """Members-by-day table in inches, rounded to 0.01, with a Mean row last.

    per_member: DataFrame[member, date, region_precip_mm] for one region.
    cumulative: accumulate each member over the days first, then average, so
        the Mean row is the mean of the members' own running totals.
    Rows are members (Control first, then M01...), columns are dates.
    """
    df = per_member.copy()
    df["inches"] = df["region_precip_mm"] / MM_PER_INCH
    wide = df.pivot(index="member", columns="date", values="inches").sort_index(axis=1)
    if cumulative:
        wide = wide.cumsum(axis=1)

    def label(m):
        text = str(m)
        if "control" in text.lower():
            return "Control"
        digits = "".join(ch for ch in text if ch.isdigit())
        return f"M{int(digits):02d}" if digits else text

    order = sorted(wide.index, key=lambda m: (0, 0) if "control" in str(m).lower()
                   else (1, int("".join(ch for ch in str(m) if ch.isdigit()) or 0)))
    wide = wide.loc[order]
    wide.index = [label(m) for m in wide.index]
    wide.loc["Mean"] = wide.mean(axis=0)
    return wide.round(2)


# Plume-matrix color bands (inches), modeled on the weathermodels.com EPS plume.
PLUME_EDGES = [0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5,
               0.6, 0.7, 0.8, 0.9, 1, 1.2, 1.4, 1.6, 1.8, 2, 2.5, 3, 3.5, 4,
               4.5, 5, 5.5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 30]
PLUME_COLORS = (
    ["#ffffff"]
    + ["#e6e6e6", "#cfcfcf", "#b0b0b0", "#8c8c8c"]
    + ["#9be39b", "#66cc66", "#33b533", "#1fa01f", "#0d8a0d", "#0a6e0a"]
    + ["#bfe3ff", "#90cdf5", "#62b4ec", "#3b9ae0", "#2480d0"]
    + ["#ffffb3", "#fff58a", "#ffeb5c", "#ffdd33", "#ffc800"]
    + ["#ffa500", "#ff8000", "#ff5a00", "#f03000", "#d81800"]
    + ["#b00000", "#8b0000", "#6e0020"]
    + ["#800080", "#9a30b0", "#b060c8", "#c890e0"]
    + ["#f0b8f8", "#f5a0f0", "#f888e0", "#fa70d0", "#fc58c0", "#fe40b0"]
    + ["#ff20a0"]
)
assert len(PLUME_COLORS) == len(PLUME_EDGES) + 1


def plume_bin(values):
    """Index of the color band for each value (0 means under 0.01 in)."""
    import numpy as np
    return np.searchsorted(PLUME_EDGES, np.asarray(values, dtype=float), side="right")


def plume_colorscale():
    """Step colorscale for bin indices 0..len(PLUME_COLORS)-1 (use zmin=-0.5, zmax=n-0.5)."""
    n = len(PLUME_COLORS)
    scale = []
    for i, c in enumerate(PLUME_COLORS):
        scale.append([i / n, c])
        scale.append([(i + 1) / n, c])
    return scale


def plume_text_is_light(bins):
    """True where the band is dark enough that white text reads better."""
    import numpy as np
    dark = np.array([
        (0.299 * int(c[1:3], 16) + 0.587 * int(c[3:5], 16) + 0.114 * int(c[5:7], 16)) < 140
        for c in PLUME_COLORS
    ])
    return dark[np.asarray(bins, dtype=int)]


# ---------------------------------------------------------------------------
# Single-point model blend: WeatherNext 2 + ECMWF EPS + AIFS-ENS
# ---------------------------------------------------------------------------
# The single-run AIFS is left out on purpose: one deterministic run has no
# spread to add to the ensemble percentiles.
BLEND_MODELS = [
    ("WN2", "google_weathernext2_ensemble"),
    ("EPS", "ecmwf_ifs025_ensemble"),
    ("AIFS-ENS", "ecmwf_aifs025_ensemble"),
]


def fetch_point_members(lat, lon, model_id, forecast_days=16,
                        timezone="America/Los_Angeles", variable="precipitation"):
    """Hourly member precipitation (mm) for one model at one point.

    variable="snowfall" asks Open-Meteo for its snowfall field instead (cm of snow per
    hour, derived from the model's precipitation and temperature at the point's own
    elevation). It is returned x10, as mm of snow depth, in the same precip_mm column so
    every daily total, chart and table downstream converts it to inches unchanged.

    Returns columns member, time, grid_index, precip_mm in the same shape as
    fetch_daily_precip, so member_region_means works on it unchanged. The plain
    'precipitation' field is the control run and 'precipitation_memberNN' are
    the perturbed members. A trailing '_<model id>' suffix is tolerated in case
    the API adds one.
    """
    payload = _get_with_retry({
        "latitude": lat,
        "longitude": lon,
        "hourly": variable,
        "models": model_id,
        "forecast_days": forecast_days,
        "timezone": timezone,
    })
    loc = payload[0] if isinstance(payload, list) else payload
    hourly = loc["hourly"]
    times = pd.to_datetime(hourly["time"])
    pattern = re.compile(r"^" + variable + r"(?:_member(\d+))?(?:_" + re.escape(model_id) + r")?$")
    columns = {}
    for key, values in hourly.items():
        match = pattern.match(key)
        if key == "time" or not match:
            continue
        if match.group(1) is None:
            name = "precipitation_control"
        else:
            name = f"precipitation_member{int(match.group(1)):02d}"
        columns[name] = values
    if not columns:
        raise ValueError(f"No member {variable} fields returned for {model_id}.")
    wide = pd.DataFrame(columns, index=times)
    if variable == "snowfall":
        if wide.isna().all().all():
            raise ValueError("Open-Meteo has no snowfall for this model right now")
        wide = wide * 10.0           # cm of snow -> mm of snow depth
    long = wide.reset_index(names="time").melt(
        id_vars="time", var_name="member", value_name="precip_mm"
    )
    long["grid_index"] = 0
    return long[["member", "time", "grid_index", "precip_mm"]]


def fetch_point_blend(lat, lon, forecast_days=15, variable="precipitation", steps=None):
    """Daily member totals for every blend model. Returns (per_model, errors).

    variable="snowfall" reads Open-Meteo's snowfall for every model (the model cubes
    published by the job hold precipitation only), in mm of snow depth.

    A model that fails is reported in errors and left out, so one outage does
    not blank the whole page.

    steps: an empty dict to fill with each model's 6-hourly running totals for the member plume.
    """
    per_model, errors = {}, {}
    for i, (name, model_id) in enumerate(BLEND_MODELS):
        if i:
            time.sleep(1.0)
        try:
            raw = None
            if name in CUBE_SOURCES and variable == "precipitation":
                try:
                    raw = wn2_cube_hourly([(lat, lon)], model=name)
                except Exception:  # noqa: BLE001 - fall back to Open-Meteo
                    raw = None
            if raw is None:
                raw = fetch_point_members(lat, lon, model_id, forecast_days=forecast_days + 1,
                                          variable=variable)
            daily = member_region_means(raw, max_days=forecast_days)
            daily.attrs["source"] = raw.attrs.get("source", "Open-Meteo")
            if daily.empty:
                raise ValueError("no complete forecast days returned")
            # Last hour with data (local time), for the coverage readout in the app.
            daily.attrs["data_end"] = raw.dropna(subset=["precip_mm"])["time"].max()
            if steps is not None:
                import plume
                steps[name] = plume.steps(raw, daily)
            per_model[name] = daily
        except Exception as exc:  # noqa: BLE001 - shown to the user per model
            errors[name] = str(exc)
    return per_model, errors


def blend_members(per_model):
    """Stack the models into one long frame with equal weight per model.

    Columns: model, member, date, region_precip_mm, weight. Only dates present
    in every model are kept. Each model's weights sum to 1/n_models, so a model
    with more members does not outvote one with fewer.
    """
    common = None
    for df in per_model.values():
        dates = set(df["date"].unique())
        common = dates if common is None else common & dates
    n_models = len(per_model)
    parts = []
    for name, df in per_model.items():
        sub = df[df["date"].isin(common)].copy()
        sub["model"] = name
        sub["weight"] = 1.0 / (n_models * sub["member"].nunique())
        parts.append(sub[["model", "member", "date", "region_precip_mm", "weight"]])
    return pd.concat(parts, ignore_index=True)


def _wquantile(values, weights, qs):
    """Weighted quantiles by interpolating the weighted empirical CDF."""
    order = np.argsort(values)
    v = np.asarray(values, dtype=float)[order]
    w = np.asarray(weights, dtype=float)[order]
    pos = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(qs, pos, v)


def blend_cumulative_summary(blend):
    """Weighted mean and 10/50/90th percentiles of cumulative inches by date.

    Each member is accumulated on its own first, then combined with the model
    weights, the same order of operations as cumulative_summary.
    """
    df = blend.sort_values(["model", "member", "date"]).copy()
    df["cum_in"] = df.groupby(["model", "member"])["region_precip_mm"].cumsum() / MM_PER_INCH
    rows = []
    for date, g in df.groupby("date"):
        v = g["cum_in"].to_numpy()
        w = g["weight"].to_numpy()
        p10, med, p90 = _wquantile(v, w, [0.1, 0.5, 0.9])
        rows.append({"date": date, "mean": float(np.average(v, weights=w)),
                     "p10": p10, "median": med, "p90": p90})
    out = pd.DataFrame(rows)
    for col in ["mean", "p10", "median", "p90"]:
        out[col] = out[col].round(2)
    return out


def blend_daily_matrix(blend, metric="chance", threshold_in=0.10):
    """Rows Blend, then each model; columns dates.

    chance: weighted percent of members at or above threshold_in inches.
    median: weighted median daily total in inches.
    """
    def one(sub):
        out = {}
        for date, g in sub.groupby("date"):
            v = (g["region_precip_mm"] / MM_PER_INCH).to_numpy()
            w = g["weight"].to_numpy()
            if metric == "chance":
                out[date] = w[v >= threshold_in].sum() / w.sum() * 100
            else:
                out[date] = _wquantile(v, w, [0.5])[0]
        return pd.Series(out)

    rows = {"Blend": one(blend)}
    for name in blend["model"].unique():
        rows[name] = one(blend[blend["model"] == name])
    return pd.DataFrame(rows).T.sort_index(axis=1)


def blend_member_matrix(blend, cumulative=False, per_model=None):
    """(blend_mean, by_model) for the plume matrices.

    blend_mean: one-row DataFrame labeled BLEND, the equal-weight average of the
        model means over the days every model has (computed before rounding).
    by_model: {model: (members, mean_row)}. members has one row per member
        (CONT, M01, ...); mean_row has one row labeled MEAN.
    per_model: optional {model: daily member totals}. When given, each model's
        matrix uses all of that model's own days, including days past the end of
        the blend. Every frame is padded to the same date columns (blank where a
        model has no data) so the matrices line up.
    """
    by_model, model_means, all_dates = {}, {}, set()
    for name in blend["model"].unique():
        common = blend[blend["model"] == name][["member", "date", "region_precip_mm"]]
        own = per_model[name][["member", "date", "region_precip_mm"]] if (
            per_model is not None and name in per_model) else common
        mm = member_matrix(own, cumulative=cumulative)
        body = mm.iloc[:-1].copy()
        body.index = ["CONT" if i == "Control" else i for i in body.index]
        by_model[name] = (body, mm.loc[["Mean"]].rename(index={"Mean": "MEAN"}))
        all_dates |= set(mm.columns)

        inches = common.assign(inches=common["region_precip_mm"] / MM_PER_INCH)
        wide = inches.pivot(index="member", columns="date", values="inches").sort_index(axis=1)
        if cumulative:
            wide = wide.cumsum(axis=1)
        model_means[name] = wide.mean(axis=0)

    dates = sorted(all_dates)
    blend_mean = (pd.DataFrame(model_means).T.mean(axis=0).round(2)
                  .to_frame("BLEND").T.reindex(columns=dates))
    by_model = {name: (body.reindex(columns=dates), mean.reindex(columns=dates))
                for name, (body, mean) in by_model.items()}
    return blend_mean, by_model


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
# Text sizes are arguments with defaults. The app passes its own values from the
# TEXT SIZES block in app.py, so change them there.

def fig_cumulative(summary, mean_label="Mean", font_size=12, compact=False,
                   what="precipitation"):
    """Cumulative line chart: 10th-90th band, median and mean."""
    import plotly.graph_objects as go
    fig = go.Figure()
    # Each trace gets an explicit hover label, so none shows as "trace N".
    fig.add_trace(go.Scatter(
        x=summary["date"], y=summary["p90"], mode="lines",
        line={"width": 0}, showlegend=False,
        hovertemplate="90th pct: %{y:.2f} in<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=summary["date"], y=summary["p10"], mode="lines",
        line={"width": 0}, fill="tonexty",
        fillcolor="rgba(70,130,180,0.25)", name="10th–90th percentile",
        hovertemplate="10th pct: %{y:.2f} in<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=summary["date"], y=summary["median"], mode="lines",
        name="Median", line={"width": 2.5},
        hovertemplate="Median: %{y:.2f} in<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=summary["date"], y=summary["mean"], mode="lines",
        name=mean_label, line={"width": 2, "dash": "dash"},
        hovertemplate=mean_label + ": %{y:.2f} in<extra></extra>",
    ))
    if compact:
        # Phone: legend under the chart so the plot gets the full width.
        fig.update_layout(
            yaxis_title="Cumulative (in)", xaxis_title=None,
            hovermode="x unified", height=340,
            margin={"t": 10, "l": 48, "r": 10, "b": 10},
            font={"size": min(font_size, 11)},
            legend={"orientation": "h", "x": 0, "y": -0.22},
        )
        return fig
    fig.update_layout(
        yaxis_title=f"Cumulative {what} (in)",
        xaxis_title="Date",
        hovermode="x unified",
        height=420,
        margin={"t": 30},
        font={"size": font_size},
    )
    return fig


def fig_daily_matrix(matrix, use_chance, threshold_in, font_size=12, compact=False):
    """Heatmap of chance of rain (percent) or median daily total (inches)."""
    import plotly.graph_objects as go
    day_labels = [d.strftime("%a %b %d") for d in matrix.columns]
    if compact:
        font_size = min(font_size, 9)
    fig = go.Figure(go.Heatmap(
        z=matrix.values, x=day_labels, y=list(matrix.index),
        colorscale="Blues", zmin=0, zmax=100 if use_chance else None,
        text=matrix.round(0 if use_chance else 2).values,
        texttemplate="%{text}%" if use_chance else "%{text}",
        textfont={"size": font_size},
        hovertemplate=(
            "%{y}<br>%{x}<br>"
            + ("Chance of ≥ " + f"{threshold_in:.2f}" + " in: %{z:.0f}%"
               if use_chance else "Median: %{z:.2f} in")
            + "<extra></extra>"
        ),
        colorbar={"title": "%" if use_chance else "in"},
        showscale=not compact,
    ))
    if compact:
        fig.update_layout(
            height=max(110, 40 * len(matrix.index) + 60),
            margin={"t": 10, "b": 5, "l": 78, "r": 5},
            xaxis={"side": "top", "tickmode": "array", "tickvals": day_labels,
                   "ticktext": [f"{d:%a}<br>{d.day}" for d in matrix.columns],
                   "tickfont": {"size": 9}},
            yaxis={"autorange": "reversed", "tickfont": {"size": 9}},
            font={"size": font_size},
        )
        return fig
    fig.update_layout(
        height=max(190, 46 * len(matrix.index) + 90),
        margin={"t": 10, "b": 10},
        xaxis={"side": "top"}, yaxis={"autorange": "reversed"},
        font={"size": font_size},
    )
    return fig


def _plume_fmt(v):
    if v < 0.01:
        return ""
    return f"{v:.2f}".rstrip("0").rstrip(".") if v < 10 else f"{v:.1f}"


def _plume_traces(frame, days, yaxis_id, show_scale, cell_font, colorbar_font,
                  show_text=True):
    """Heatmap plus a white-text overlay for dark cells, for one panel."""
    import plotly.graph_objects as go
    nb = len(PLUME_COLORS)
    vals = frame.values.astype(float)
    missing = np.isnan(vals)             # days a model has no data for stay blank
    safe = np.where(missing, 0.0, vals)
    bins = plume_bin(safe).astype(float)
    bins[missing] = np.nan
    light = plume_text_is_light(plume_bin(safe)) & ~missing
    txt = np.vectorize(_plume_fmt)(safe).astype(object)
    if not show_text:
        txt = np.full(txt.shape, "", dtype=object)
        light = np.zeros_like(light, dtype=bool)
    heat = go.Heatmap(
        z=bins, x=days, y=list(frame.index),
        colorscale=plume_colorscale(), zmin=-0.5, zmax=nb - 0.5,
        xgap=1, ygap=1, yaxis=yaxis_id,
        customdata=vals, text=np.where(light, "", txt), texttemplate="%{text}",
        textfont={"size": cell_font, "color": "black"},
        hovertemplate="%{y}<br>%{x}<br>%{customdata:.2f} in<extra></extra>",
        showscale=show_scale,
        colorbar=dict(
            tickvals=[i - 0.5 for i in range(1, nb)],
            ticktext=[("%g" % e) for e in PLUME_EDGES],
            tickfont={"size": colorbar_font}, len=0.9, y=0.55, thickness=24, title="in",
        ) if show_scale else None,
    )
    xs, ys = np.meshgrid(days, list(frame.index))
    over = go.Scatter(
        x=xs.ravel(), y=ys.ravel(), mode="text", text=np.where(light, txt, "").ravel(),
        textfont={"size": cell_font, "color": "white"}, hoverinfo="skip",
        showlegend=False, xaxis="x", yaxis=yaxis_id,
    )
    return heat, over


# Same left and right margins on every plume figure, so the date columns line up
# from one figure to the next.
_PLUME_MARGIN = {"l": 90, "r": 90}
_PLUME_MARGIN_COMPACT = {"l": 46, "r": 4}


def _short_days(columns):
    """Two-line day labels (weekday over day number) for narrow screens."""
    return [f"{d:%a}<br>{d.day}" for d in columns]


def _title_on_top(fig, title, compact):
    """Put a heading in the figure itself (above the date labels), so a saved PNG keeps it."""
    if not title:
        return fig
    if compact:                            # narrow phone charts: two lines
        head, sep, tail = title.rpartition("), ")
        if sep:
            title = head + ")<br>" + tail
        elif ": " in title:
            title = title.replace(": ", ":<br>", 1)
    extra = 46 if compact else 60          # room above the (sometimes slanted) date labels
    m = fig.layout.margin
    fig.update_layout(
        height=(fig.layout.height or 0) + extra,
        margin={"t": (m.t or 0) + extra},
        title={"text": title, "x": 0.0, "xanchor": "left", "xref": "paper",
               "y": 1.0, "yanchor": "top", "yref": "container", "pad": {"t": 14 if compact else 6, "l": 2},
               "font": {"size": 11 if compact else 15}},   # colour from the theme (dark mode too)
    )
    return fig


def fig_member_plume(members, means, member_font=9, mean_font=14, label_font=9,
                     date_font=12, colorbar_font=8, show_scale=True, compact=False, title=None):
    """Plume matrix: one row per member and a mean panel underneath.

    members, means: DataFrames of inches with date columns; row labels are
    shown as given. Cells print their value; colors follow PLUME_EDGES.
    """
    import plotly.graph_objects as go
    days = [d.strftime("%a %b %d") for d in members.columns]
    fig = go.Figure()
    if compact:
        # Phone: no numbers inside the member cells (tap a cell for its value),
        # no colorbar, thinner rows, fewer row labels, short date labels.
        for tr in _plume_traces(members, days, "y", False, member_font, colorbar_font,
                                show_text=False):
            fig.add_trace(tr)
        for tr in _plume_traces(means, days, "y2", False, min(mean_font, 9), colorbar_font):
            fig.add_trace(tr)
        main_px, mean_px = 9 * len(members), 40 * len(means)
        gap_px, top_px, bottom_px = 18, 36, 10
        plot_h = main_px + gap_px + mean_px
        keep = [name for i, name in enumerate(members.index) if i % 8 == 0]
        fig.update_layout(
            height=plot_h + top_px + bottom_px,
            margin={"t": top_px, "b": bottom_px, **_PLUME_MARGIN_COMPACT},
            plot_bgcolor="white",
            xaxis={"side": "top", "type": "category", "tickmode": "array",
                   "tickvals": days, "ticktext": _short_days(members.columns),
                   "tickfont": {"size": 9}},
            yaxis={"domain": [(mean_px + gap_px) / plot_h, 1.0], "autorange": "reversed",
                   "type": "category", "tickfont": {"size": 8},
                   "tickmode": "array", "tickvals": keep, "ticktext": keep},
            yaxis2={"domain": [0.0, mean_px / plot_h], "autorange": "reversed",
                    "type": "category", "anchor": "x", "tickmode": "array",
                    "tickfont": {"size": 8},
                    "tickvals": list(means.index), "ticktext": list(means.index)},
        )
        return _title_on_top(fig, title, compact)
    for tr in _plume_traces(members, days, "y", show_scale, member_font, colorbar_font):
        fig.add_trace(tr)
    for tr in _plume_traces(means, days, "y2", False, mean_font, colorbar_font):
        fig.add_trace(tr)

    main_px = 15 * len(members)
    mean_px = (56 if len(means) == 1 else 36) * len(means)
    gap_px, top_px, bottom_px = 50, 40, 20
    plot_h = main_px + gap_px + mean_px
    fig.update_layout(
        height=plot_h + top_px + bottom_px,
        margin={"t": top_px, "b": bottom_px, **_PLUME_MARGIN},
        plot_bgcolor="white",
        xaxis={"side": "top", "type": "category", "tickfont": {"size": date_font}},
        yaxis={"domain": [(mean_px + gap_px) / plot_h, 1.0], "autorange": "reversed",
               "type": "category", "tickfont": {"size": label_font},
               "tickmode": "array", "tickvals": list(members.index),
               "ticktext": list(members.index)},
        yaxis2={"domain": [0.0, mean_px / plot_h], "autorange": "reversed",
                "type": "category", "anchor": "x", "tickmode": "array",
                "tickfont": {"size": label_font},
                "tickvals": list(means.index), "ticktext": list(means.index)},
    )
    return _title_on_top(fig, title, compact)


def fig_mean_strip(means, mean_font=14, label_font=9, date_font=12, colorbar_font=8,
                   compact=False, title=None):
    """A mean-only plume strip (for the blend mean above the member matrices)."""
    import plotly.graph_objects as go
    days = [d.strftime("%a %b %d") for d in means.columns]
    fig = go.Figure()
    if compact:
        for tr in _plume_traces(means, days, "y", False, min(mean_font, 9), colorbar_font):
            fig.add_trace(tr)
        fig.update_layout(
            height=40 * len(means) + 46,
            margin={"t": 36, "b": 10, **_PLUME_MARGIN_COMPACT},
            plot_bgcolor="white",
            xaxis={"side": "top", "type": "category", "tickmode": "array",
                   "tickvals": days, "ticktext": _short_days(means.columns),
                   "tickfont": {"size": 9}},
            yaxis={"autorange": "reversed", "type": "category", "tickmode": "array",
                   "tickfont": {"size": 8},
                   "tickvals": list(means.index), "ticktext": list(means.index)},
        )
        return _title_on_top(fig, title, compact)
    for tr in _plume_traces(means, days, "y", False, mean_font, colorbar_font):
        fig.add_trace(tr)
    row_px = 56
    top_px, bottom_px = 40, 10
    fig.update_layout(
        height=row_px * len(means) + top_px + bottom_px,
        margin={"t": top_px, "b": bottom_px, **_PLUME_MARGIN},
        plot_bgcolor="white",
        xaxis={"side": "top", "type": "category", "tickfont": {"size": date_font}},
        yaxis={"autorange": "reversed", "type": "category", "tickmode": "array",
               "tickfont": {"size": label_font},
               "tickvals": list(means.index), "ticktext": list(means.index)},
    )
    return _title_on_top(fig, title, compact)


# ---------------------------------------------------------------------------
# Forecast trend: how each model's (and the blend's) total changed from run to run
# History files are written by the wn2_job in the cawn2 bucket, per preset city.
# ---------------------------------------------------------------------------
TREND_BASE = CUBE_BASE + "trend/"
TREND_MODELS = ["WN2", "EPS", "AIFS-ENS"]


def trend_slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load_trend(name):
    """Run history for a preset city, or None when none has been saved."""
    resp = requests.get(TREND_BASE + trend_slug(name) + ".json", timeout=20)
    if resp.status_code in (403, 404):
        return None
    resp.raise_for_status()
    return resp.json()


def load_region_trend(name):
    """WN2 run history for a hydrologic region (written by the job), or None."""
    resp = requests.get(TREND_BASE + "regions/" + trend_slug(name) + ".json", timeout=20)
    if resp.status_code in (403, 404):
        return None
    resp.raise_for_status()
    return resp.json()


def refs_trend_series(trend, n_hours, rolling=True, start=None):
    """REFS-mean totals (in) per run over n_hours.

    rolling=True: each run's own first n_hours. rolling=False: the same hours for every run,
    from `start` (UTC, default the newest run's start) to start + n_hours; a run only counts
    when it covers them all. Same shape as trend_series (no blend)."""
    runs = trend.get("runs", {}).get("REFS", []) if trend else []
    rows = []
    if runs and not rolling and start is None:
        start = max(pd.Timestamp(r["init"]).tz_localize(None) for r in runs)
    for run in runs:
        init = pd.Timestamp(run["init"]).tz_localize(None)
        vals = run.get("hourly_in") or []
        if rolling:
            total = sum(vals[:n_hours]) if len(vals) >= n_hours else None
        else:
            off = int((pd.Timestamp(start) - init) / pd.Timedelta(hours=1))
            total = sum(vals[off:off + n_hours]) if off >= 0 and off + n_hours <= len(vals) else None
        if total is not None:
            rows.append((init, float(total)))
    return {"models": {"REFS mean": pd.DataFrame(sorted(rows), columns=["init", "total"])},
            "blend": pd.DataFrame(columns=["init", "total"])}


def trend_series(trend, start, n_days, rolling=True, models=None):
    """Window totals (in) per run.

    rolling=True: each run's own first n_days complete Pacific days, so every run
    gets a full n_days total (the window moves forward a little with each run).
    rolling=False: the same calendar days start .. start + n_days - 1 for every
    run, and a run only counts when it covers the whole window.

    Returns {"models": {name: DataFrame[init, total]}, "blend": DataFrame[init, total]}.
    The blend at a given time averages the three models' newest runs at that time,
    like the live blend.
    """
    need = [(pd.Timestamp(start) + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
            for i in range(n_days)]
    per_model = {}                       # model -> list of (init, total or None)
    models_used = list(models or TREND_MODELS)
    for model in models_used:
        rows = []
        for run in trend.get("runs", {}).get(model, []):
            init = pd.Timestamp(run["init"]).tz_localize(None)
            if rolling:
                vals = run["mean_in"][:n_days]
                total = sum(vals) if len(vals) >= n_days else None
            else:
                lookup = dict(zip(run["dates"], run["mean_in"]))
                total = sum(lookup[d] for d in need) if all(d in lookup for d in need) else None
            rows.append((init, total))
        per_model[model] = sorted(rows)

    models = {
        m: pd.DataFrame([(i, t) for i, t in rows if t is not None], columns=["init", "total"])
        for m, rows in per_model.items()
    }
    inits = sorted({i for rows in per_model.values() for i, _ in rows}) if len(models_used) > 1 else []
    blend_rows = []
    for t in inits:
        vals = []
        for rows in per_model.values():
            prior = [(i, v) for i, v in rows if i <= t]
            if not prior or prior[-1][1] is None:
                break
            vals.append(prior[-1][1])
        else:
            blend_rows.append((t, float(np.mean(vals))))
    return {"models": models, "blend": pd.DataFrame(blend_rows, columns=["init", "total"])}


def trend_summary(series):
    """Table of latest total and its change versus earlier runs, one row per line."""
    lines = {**series["models"], "Blend": series["blend"]}
    out = []
    for name, df in lines.items():
        if df.empty:
            continue
        df = df.sort_values("init")
        latest = df.iloc[-1]

        def delta(target):
            if target is None:
                return np.nan
            return latest["total"] - target["total"]

        prev = df.iloc[-2] if len(df) > 1 else None
        day_ago = df[df["init"] <= latest["init"] - pd.Timedelta(hours=23)]
        day_ago = day_ago.iloc[-1] if len(day_ago) else None
        oldest = df.iloc[0] if len(df) > 1 else None
        out.append({
            "Model": name,
            "Latest run": f"{latest['init']:%b} {latest['init'].day} {latest['init']:%H}z",
            "Total (in)": round(latest["total"], 2),
            "vs previous run": round(delta(prev), 2) if prev is not None else np.nan,
            "vs ~24 h earlier": round(delta(day_ago), 2) if day_ago is not None else np.nan,
            "vs oldest kept": round(delta(oldest), 2) if oldest is not None else np.nan,
            "Runs": len(df),
        })
    return pd.DataFrame(out)


def fig_trend(series, window_label, font_size=12, compact=False):
    """Window total versus run time, one line per model plus the blend."""
    import plotly.graph_objects as go
    fig = go.Figure()
    for name, df in series["models"].items():
        if df.empty:
            continue
        fig.add_trace(go.Scatter(
            x=df["init"], y=df["total"], mode="lines+markers", name=name,
            line={"width": 1.5}, marker={"size": 6},
            hovertemplate=name + " · %{x|%b %-d %Hz}: %{y:.2f} in<extra></extra>",
        ))
    b = series["blend"]
    if not b.empty:
        fig.add_trace(go.Scatter(
            x=b["init"], y=b["total"], mode="lines+markers", name="Blend",
            line={"width": 3.5, "color": "#d62728"}, marker={"size": 8, "color": "#d62728"},
            hovertemplate="Blend · %{x|%b %-d %Hz}: %{y:.2f} in<extra></extra>",
        ))
    fig.update_layout(
        yaxis_title=f"{window_label} total (in)" if not compact else "Total (in)",
        xaxis_title="Model run (UTC)" if not compact else None,
        xaxis={"tickformat": "%b %-d<br>%Hz"},
        hovermode="closest",
        height=340 if compact else 420,
        margin={"t": 10, "l": 48 if compact else 60, "r": 10},
        font={"size": min(font_size, 11) if compact else font_size},
        legend={"orientation": "h", "x": 0, "y": -0.25} if compact else {},
    )
    return fig


# ---------------------------------------------------------------------------
# Seasonal outlooks: ECMWF EC46 (weekly, 46 days) and SEAS5 (monthly, 7 months)
# Open-Meteo seasonal API, 36 km grid, regional averages only.
# ---------------------------------------------------------------------------
SEASONAL_URL = "https://seasonal-api.open-meteo.com/v1/seasonal"
SEASONAL_POINTS_PER_CALL = 25


def _seasonal_get(params):
    resp = None
    for attempt in range(2):
        resp = requests.get(SEASONAL_URL, params=params, timeout=90)
        if resp.status_code != 429:
            resp.raise_for_status()
            return resp.json()
        if attempt == 0:
            time.sleep(min(float(resp.headers.get("Retry-After", 10)), 20))
    raise RuntimeError(
        "Open-Meteo is rate limiting this app right now. Wait a few minutes and "
        "reload. Server said: " + resp.text[:200]
    )


def _seasonal_locations(points, params):
    """All locations' payloads for the points, in order, chunked."""
    out = []
    chunks = [points[i:i + SEASONAL_POINTS_PER_CALL]
              for i in range(0, len(points), SEASONAL_POINTS_PER_CALL)]
    for n, chunk in enumerate(chunks):
        if n:
            time.sleep(PAUSE_BETWEEN_CALLS_S)
        payload = _seasonal_get({
            **params,
            "latitude": ",".join(str(p[0]) for p in chunk),
            "longitude": ",".join(str(p[1]) for p in chunk),
        })
        out.extend(payload if isinstance(payload, list) else [payload])
    return out


def parse_ec46(locations):
    """Region-average EC46 from the API's location payloads.

    Returns a dict:
      weeks   DataFrame indexed by Monday start: clim_in, api_mean_in,
              mean_in, p10_in, p90_in, anom_mean_in, anom_p10_in, anom_p90_in,
              chance_wetter (percent of members above climatology)
      members DataFrame (weeks x members) of weekly totals in inches
    Only complete Monday-to-Sunday weeks with 7 forecast days are kept.
    """
    daily_frames, clims, api_means = [], [], []
    for loc in locations:
        d = loc["daily"]
        t = pd.to_datetime(d["time"])
        cols = {k: v for k, v in d.items() if k.startswith("precipitation_sum")}
        daily_frames.append(pd.DataFrame(cols, index=t).astype(float))
        w = loc["weekly"]
        wt = pd.to_datetime(w["time"])
        mean = pd.Series(w["precipitation_mean"], index=wt, dtype=float)
        anom = pd.Series(w["precipitation_anomaly"], index=wt, dtype=float)
        api_means.append(mean)
        clims.append(mean - anom)
    # Region average per member and day (same members in the same order everywhere).
    daily = sum(daily_frames) / len(daily_frames)
    clim = pd.concat(clims, axis=1).mean(axis=1)
    api_mean = pd.concat(api_means, axis=1).mean(axis=1)

    rows, member_rows = [], {}
    for start in clim.index:
        sl = daily[(daily.index >= start) & (daily.index < start + pd.Timedelta(days=7))]
        if len(sl) < 7 or pd.isna(clim[start]):
            continue
        tot = sl.sum() / MM_PER_INCH
        c = clim[start] / MM_PER_INCH
        anom = tot - c
        member_rows[start] = tot
        rows.append({
            "week": start, "clim_in": c, "api_mean_in": api_mean[start] / MM_PER_INCH,
            "mean_in": tot.mean(), "p10_in": tot.quantile(0.10), "p90_in": tot.quantile(0.90),
            "anom_mean_in": anom.mean(), "anom_p10_in": anom.quantile(0.10),
            "anom_p90_in": anom.quantile(0.90),
            "chance_wetter": float((tot > c).mean() * 100),
            "members": int(tot.size),
        })
    weeks = pd.DataFrame(rows).set_index("week") if rows else pd.DataFrame()
    members = pd.DataFrame(member_rows).T if member_rows else pd.DataFrame()
    return {"weeks": weeks, "members": members}


def parse_seas5(locations):
    """Region-average SEAS5 monthly total and anomaly (inches), indexed by month start."""
    means, anoms = [], []
    for loc in locations:
        m = loc["monthly"]
        t = pd.to_datetime(m["time"])
        means.append(pd.Series(m["precipitation_mean"], index=t, dtype=float))
        anoms.append(pd.Series(m["precipitation_anomaly"], index=t, dtype=float))
    mean = pd.concat(means, axis=1).mean(axis=1) / MM_PER_INCH
    anom = pd.concat(anoms, axis=1).mean(axis=1) / MM_PER_INCH
    df = pd.DataFrame({"mean_in": mean, "anom_in": anom})
    df["clim_in"] = df["mean_in"] - df["anom_in"]
    return df.dropna()


def fetch_ec46(points):
    locs = _seasonal_locations(points, {
        "models": "ecmwf_ec46",
        "daily": "precipitation_sum",
        "weekly": "precipitation_mean,precipitation_anomaly",
        "forecast_days": 46,
    })
    return parse_ec46(locs)


def fetch_seas5(points):
    locs = _seasonal_locations(points, {
        "models": "ecmwf_seas5",
        "monthly": "precipitation_mean,precipitation_anomaly",
    })
    return parse_seas5(locs)


_WET, _DRY = "#2a7fb8", "#b8793a"


def _anom_colors(values):
    return [_WET if v >= 0 else _DRY for v in values]


def fig_ec46(weeks, font_size=12, compact=False):
    """Three stacked panels: weekly total, anomaly, chance wetter than normal."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    labels = [f"{d:%b} {d.day}" for d in weeks.index]
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.4, 0.35, 0.25],
        subplot_titles=("Weekly total (in)", "Anomaly vs normal (in)",
                        "Chance wetter than normal (%)"),
    )
    fig.add_trace(go.Bar(
        x=labels, y=weeks["mean_in"], name="Ensemble mean", marker_color=_WET,
        error_y={"type": "data", "symmetric": False,
                 "array": weeks["p90_in"] - weeks["mean_in"],
                 "arrayminus": weeks["mean_in"] - weeks["p10_in"]},
        hovertemplate="Mean %{y:.2f} in (10th–90th shown)<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=labels, y=weeks["clim_in"], mode="markers+lines", name="Normal",
        line={"dash": "dot", "color": "#444"}, marker={"size": 7, "color": "#444"},
        hovertemplate="Normal %{y:.2f} in<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(
        x=labels, y=weeks["anom_mean_in"], name="Anomaly",
        marker_color=_anom_colors(weeks["anom_mean_in"]),
        error_y={"type": "data", "symmetric": False,
                 "array": weeks["anom_p90_in"] - weeks["anom_mean_in"],
                 "arrayminus": weeks["anom_mean_in"] - weeks["anom_p10_in"]},
        hovertemplate="Anomaly %{y:+.2f} in<extra></extra>", showlegend=False),
        row=2, col=1)
    ch = weeks["chance_wetter"]
    fig.add_trace(go.Bar(
        x=labels, y=ch, name="Chance wetter", showlegend=False,
        marker_color=[_WET if v >= 50 else _DRY for v in ch],
        text=[f"{v:.0f}" for v in ch], textposition="inside",
        hovertemplate="%{y:.0f}% of members above normal<extra></extra>"), row=3, col=1)
    fig.add_hline(y=50, line_dash="dot", line_color="#888", row=3, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    fig.update_xaxes(title_text="Week starting (Monday, UTC)" if not compact else None,
                     type="category", row=3, col=1)
    fig.update_layout(
        height=620 if compact else 760, bargap=0.25,
        margin={"t": 40, "l": 48 if compact else 60, "r": 10},
        font={"size": min(font_size, 11) if compact else font_size},
        legend={"orientation": "h", "x": 0, "y": -0.12},
    )
    return fig


def fig_seas5(months, font_size=12, compact=False):
    """Two stacked panels: monthly total with normal, and anomaly."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    labels = [f"{d:%b %Y}" for d in months.index]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        row_heights=[0.55, 0.45],
                        subplot_titles=("Monthly total (in)", "Anomaly vs normal (in)"))
    fig.add_trace(go.Bar(x=labels, y=months["mean_in"], name="Ensemble mean",
                         marker_color=_WET,
                         hovertemplate="Mean %{y:.2f} in<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=labels, y=months["clim_in"], mode="markers+lines",
                             name="Normal", line={"dash": "dot", "color": "#444"},
                             marker={"size": 7, "color": "#444"},
                             hovertemplate="Normal %{y:.2f} in<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Bar(x=labels, y=months["anom_in"], showlegend=False,
                         marker_color=_anom_colors(months["anom_in"]),
                         hovertemplate="Anomaly %{y:+.2f} in<extra></extra>"), row=2, col=1)
    fig.update_xaxes(type="category")
    fig.update_layout(
        height=480 if compact else 560, bargap=0.3,
        margin={"t": 40, "l": 48 if compact else 60, "r": 10},
        font={"size": min(font_size, 11) if compact else font_size},
        legend={"orientation": "h", "x": 0, "y": -0.1},
    )
    return fig


# ---------------------------------------------------------------------------
# Short-range: NOAA RRFS members, RRFS deterministic and REFS statistics (3 km, 60 h)
# ---------------------------------------------------------------------------
_REFS_CACHE = {}


def load_refs():
    """Newest published REFS cube: (cube dict, meta). Raises if missing or too old."""
    meta = requests.get(CUBE_BASE + "refs/latest.json", timeout=20)
    meta.raise_for_status()
    meta = meta.json()
    init = pd.Timestamp(meta["init_utc"]).tz_convert("UTC")
    age_h = (pd.Timestamp.now(tz="UTC") - init) / pd.Timedelta(hours=1)
    if age_h > 18:
        raise ValueError(f"published REFS run is {age_h:.0f} h old")
    key = meta["file"] + "|" + str(meta.get("generated_utc", ""))
    if _REFS_CACHE.get("key") != key:
        resp = requests.get(CUBE_BASE + meta["file"], params={"v": meta.get("generated_utc", "")},
                            timeout=180)
        resp.raise_for_status()
        with np.load(io.BytesIO(resp.content)) as z:
            keys = ("precip", "lat", "lon", "lead_hours", "names", "scale")
            cube = {k: z[k] for k in keys}
            for k in ("snow", "snow_names", "snow_scale"):     # absent in older runs
                if k in z.files:
                    cube[k] = z[k]
        _REFS_CACHE.clear()
        _REFS_CACHE.update({"key": key, "cube": cube})
    return _REFS_CACHE["cube"], meta


def refs_has_snow():
    """True when the newest published run carries snowfall."""
    cube, _meta = load_refs()
    return "snow" in cube


SR_MEAN_COLS = ("REFS mean", "Member mean")


def refs_point(lat, lon, kind="precip"):
    """Hourly amounts (mm; for kind="snow", mm of snow depth) at the cell nearest the point.

    Returns (DataFrame indexed by valid time in UTC with one column per series,
             init Timestamp (UTC), distance to the cell in km).
    kind="snow" is the model's own accumulated snowfall (RRFS ASNOW) made hourly. It has
    the five RRFS members and the deterministic run; if the REFS statistics file has no
    snowfall, a "Member mean" column (average of the five members) stands in for the mean.
    """
    cube, meta = load_refs()
    glat, glon = cube["lat"].astype("float64"), cube["lon"].astype("float64")
    kx = np.cos(np.radians(lat))
    dist2 = ((glat - lat) * 111.0) ** 2 + ((glon - lon) * 111.0 * kx) ** 2
    iy, ix = np.unravel_index(np.argmin(dist2), dist2.shape)
    km = float(np.sqrt(dist2[iy, ix]))
    if km > 6.0:
        raise ValueError(f"point is {km:.0f} km from the nearest 3 km grid cell (outside the data box)")
    if kind == "snow":
        if "snow" not in cube:
            raise ValueError("this run has no snowfall data")
        series = cube["snow"][:, :, iy, ix].astype("float64") / float(cube["snow_scale"])
        names = [str(n) for n in cube["snow_names"]]
    else:
        series = cube["precip"][:, :, iy, ix].astype("float64") / float(cube["scale"])
        names = [str(n) for n in cube["names"]]
    init = pd.Timestamp(meta["init_utc"]).tz_convert("UTC")
    times = init + pd.to_timedelta(cube["lead_hours"].astype(int), unit="h")
    df = pd.DataFrame(series.T, index=times, columns=names)
    if kind == "snow" and "REFS mean" not in df:
        members = [c for c in df.columns if c.startswith("RRFS m")]
        if members:
            df["Member mean"] = df[members].mean(axis=1)
    return df, init, km


def sr_day_table(df_mm, timezone="America/Los_Angeles"):
    """Per-Pacific-day totals in inches, one row per series. Partial days are flagged."""
    local = df_mm.drop(columns=["REFS PMM"], errors="ignore")   # PMM does not add up over hours
    # Index is hour-ending; group by when each hour started so 00:00 closes the previous day.
    local.index = (local.index - pd.Timedelta(hours=1)).tz_convert(timezone)
    days = local.groupby(local.index.date)
    out, labels = {}, []
    for day, g in days:
        full = len(g) == 24
        labels.append(f"{pd.Timestamp(day):%a %b %d}" + ("" if full else "*"))
        out[labels[-1]] = (g.sum() / MM_PER_INCH).round(2)
    return pd.DataFrame(out)


def fig_sr_cumulative(df_mm, timezone="America/Los_Angeles", font_size=12, compact=False,
                      what="precipitation"):
    import plotly.graph_objects as go
    cum = df_mm.cumsum() / MM_PER_INCH
    cum.index = cum.index.tz_convert(timezone)
    fig = go.Figure()
    for col in [c for c in cum.columns if c.startswith("RRFS m")]:
        fig.add_trace(go.Scatter(x=cum.index, y=cum[col], mode="lines", name=col,
                                 line={"width": 1}, opacity=0.55,
                                 hovertemplate=col + " %{y:.2f} in<extra></extra>"))
    # PMM is left out here: summing hourly PMM values adds up each hour's peaks and
    # overstates the total, so only the plain mean and the deterministic run accumulate.
    style = {"RRFS": ("#111111", 2.5, "solid"), "REFS mean": ("#d62728", 3.5, "solid"),
             "Member mean": ("#d62728", 3.5, "solid")}
    for col, (color, w, dash) in style.items():
        if col in cum.columns:
            fig.add_trace(go.Scatter(x=cum.index, y=cum[col], mode="lines", name=col,
                                     line={"width": w, "color": color, "dash": dash},
                                     hovertemplate=col + " %{y:.2f} in<extra></extra>"))
    fig.update_layout(
        height=380 if compact else 480, hovermode="x unified",
        yaxis_title=f"Accumulated {what} (in)",
        margin={"t": 20, "l": 46 if compact else 60, "r": 10},
        font={"size": min(font_size, 11) if compact else font_size},
        legend={"orientation": "h", "x": 0, "y": -0.2},
    )
    return fig


def fig_sr_hourly(df_mm, timezone="America/Los_Angeles", font_size=12, compact=False,
                  what="precipitation"):
    """Hourly amounts: mean bars, member range band, RRFS deterministic line."""
    import plotly.graph_objects as go
    inch = df_mm / MM_PER_INCH
    inch.index = inch.index.tz_convert(timezone)
    members = [c for c in inch.columns if c.startswith("RRFS m")]
    fig = go.Figure()
    if members:
        fig.add_trace(go.Scatter(x=inch.index, y=inch[members].max(axis=1), mode="lines",
                                 line={"width": 0}, showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=inch.index, y=inch[members].min(axis=1), mode="lines",
                                 line={"width": 0}, fill="tonexty",
                                 fillcolor="rgba(120,120,120,0.25)", name="RRFS members (range)",
                                 hoverinfo="skip"))
    mean_col = next((c for c in SR_MEAN_COLS if c in inch), None)
    if mean_col:
        fig.add_trace(go.Bar(x=inch.index, y=inch[mean_col], name=mean_col,
                             marker_color="#d62728", opacity=0.75,
                             hovertemplate=mean_col + " %{y:.3f} in<extra></extra>"))
    if "REFS PMM" in inch:
        fig.add_trace(go.Scatter(x=inch.index, y=inch["REFS PMM"], mode="lines",
                                 name="REFS PMM", line={"color": "#9467bd", "width": 2, "dash": "dash"},
                                 hovertemplate="REFS PMM %{y:.3f} in<extra></extra>"))
    if "RRFS" in inch:
        fig.add_trace(go.Scatter(x=inch.index, y=inch["RRFS"], mode="lines", name="RRFS",
                                 line={"color": "#111111", "width": 2},
                                 hovertemplate="RRFS %{y:.3f} in<extra></extra>"))
    fig.update_layout(
        height=300 if compact else 360, hovermode="x unified",
        yaxis_title=f"Hourly {what} (in)",
        margin={"t": 20, "l": 46 if compact else 60, "r": 10},
        font={"size": min(font_size, 11) if compact else font_size},
        legend={"orientation": "h", "x": 0, "y": -0.2}, bargap=0.05,
    )
    return fig
