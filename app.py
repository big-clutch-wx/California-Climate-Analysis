#!/usr/bin/env python3
"""
California Precipitation Analysis - Streamlit Web App

Water Year (WY) mode implemented to match compare(3).py:
- July 1 through June 30 water years
- same station-validity rules
- same California hydrological regions and WY baselines
- same common-station filtering across all selected WYs
- regional comparison summary table
- optional detailed station breakdown
- statewide average + side-by-side matrix when multiple regions are selected
"""

import os
import json
import importlib.util
import glob
import calendar
from pathlib import Path

import duckdb

import pandas as pd
import streamlit as st

import table_image

# Every chart gets Plotly's toolbar with the camera icon always visible: it saves the chart as a
# PNG (double resolution) for posting on a forum.
_PLOT_CONFIG = {"displayModeBar": True, "displaylogo": False,
                "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "california_precip"}}


def _table(df, *args, title=None, **kwargs):
    return table_image.show_table(st, df, *args, title=title, **kwargs)


def _plot(fig, *args, **kwargs):
    kwargs["config"] = {**_PLOT_CONFIG, **(kwargs.get("config") or {})}
    return st.plotly_chart(fig, *args, **kwargs)


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

from pathlib import Path as _Path

_ASSETS = _Path(__file__).parent / "assets"
_FAVICON = _ASSETS / "favicon_64.png"

st.set_page_config(
    page_title="California Climate",
    page_icon=str(_FAVICON) if _FAVICON.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Keep single-value inputs in the main area from stretching across wide screens.
st.markdown(
    """<style>
    section.main [data-testid="stTextInput"], section.main [data-testid="stNumberInput"],
    section.main [data-testid="stDateInput"], section.main [data-testid="stSelectbox"],
    [data-testid="stMain"] [data-testid="stTextInput"], [data-testid="stMain"] [data-testid="stNumberInput"],
    [data-testid="stMain"] [data-testid="stDateInput"], [data-testid="stMain"] [data-testid="stSelectbox"]
    { max-width: 30rem; }
    </style>""",
    unsafe_allow_html=True,
)

# Logo above the sidebar (the mark works on light and dark themes). Needs a
# recent Streamlit; older versions simply skip it.
try:
    if (_ASSETS / "logo_512.png").exists():
        st.logo(str(_ASSETS / "logo_512.png"), size="large")
except Exception:  # noqa: BLE001 - never let branding stop the app
    pass


# ---------------------------------------------------------------------------
# Locate the data / comparison engine
# ---------------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent

# Local development can use E:\ACIS; deployment can set ACIS_DATA_DIR.
_default_data_dir = Path(r"E:\ACIS") if Path(r"E:\ACIS").exists() else APP_DIR
DATA_DIR = Path(os.environ.get("ACIS_DATA_DIR", str(_default_data_dir))).resolve()

ENGINE_PATH = APP_DIR / "compare.py"

if not ENGINE_PATH.exists():
    st.error(
        "compare.py was not found next to app.py. "
        "The web app uses its calculation engine so the results stay consistent "
        "with the command-line analysis."
    )
    st.stop()

spec = importlib.util.spec_from_file_location("compare_engine", ENGINE_PATH)
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)


# compare(3).py's DuckDB functions look for daily_*.parquet in the current
# working directory. Keep that behavior exactly, while allowing the web app
# to point at a different data directory through ACIS_DATA_DIR.
os.chdir(DATA_DIR)


# ---------------------------------------------------------------------------
# Cached metadata / region mapping
# ---------------------------------------------------------------------------

@st.cache_data
def load_metadata(data_dir: str):
    metadata_path = Path(data_dir) / "stations_meta.jsonl"

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"stations_meta.jsonl was not found in {metadata_path.parent}"
        )

    metadata = {}

    with metadata_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            meta = json.loads(line)
            metadata[meta["id"]] = meta

    return metadata


@st.cache_data
def build_region_map(metadata_items, selected_regions):
    """
    Match compare(3).py's station-to-region logic:
    test every station's lat/lon against the selected official polygons,
    stopping at the first matching region.
    """
    metadata = dict(metadata_items)
    regions = engine.get_official_regions()

    station_region_map = {}

    for sid, meta in metadata.items():
        point = (meta["lat"], meta["lon"])

        for region in selected_regions:
            polygon = regions[region]["polygon"]

            if engine.point_in_polygon(point, polygon):
                station_region_map[sid] = region
                break

    return station_region_map


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_years_web(value: str):
    """Use compare(3).py's year parser and provide a friendly error."""
    try:
        years = engine.parse_years_input(value)
    except Exception as exc:
        raise ValueError(f"Invalid water-year input: {exc}") from exc

    return years


def relabel_water_year_output(df):
    """
    Convert the engine's internal starting-year water-year labels to the
    standard ending-year convention used by the web UI.

    Example:
      engine WY 1997 = 1997-07-01 through 1998-06-30
      web UI         = WY 1998
    """
    if df is None or df.empty:
        return df

    out = df.copy()
    out["period_id"] = pd.to_numeric(out["period_id"], errors="coerce") + 1
    out["period_id"] = out["period_id"].astype("Int64")
    out["period_label"] = out["period_id"].map(
        lambda y: f"WY {int(y)}" if pd.notna(y) else "WY"
    )
    return out


def format_wy_columns(columns):
    """
    Convert compare(3).py period labels such as 1994-95 into the
    short detailed-table headers used by the CLI (1994).
    """
    result = []

    for period in columns:
        text = str(period)
        parts = text.split("-")

        if len(parts) == 2 and len(parts[0]) == 4 and len(parts[1]) == 2:
            result.append(parts[0])
        else:
            result.append(text)

    return result


def make_detail_table(df_res, metadata, station_region_map):
    """
    Reproduce compare(3).py's detailed station-table behavior:
    Station Name, Region, then one precipitation column per selected WY,
    sorted by average precipitation across the selected periods.
    """
    detail = df_res.copy()

    pivot = detail.pivot(
        index="station_id",
        columns="period_label",
        values="total_precip",
    )

    pivot["station_name"] = [
        metadata.get(sid, {}).get("name", sid)
        for sid in pivot.index
    ]

    pivot["region"] = [
        station_region_map.get(sid, "Unknown")
        for sid in pivot.index
    ]

    precip_cols = [
        col for col in pivot.columns
        if col not in ["station_name", "region"]
    ]

    if precip_cols:
        pivot["avg_precip"] = pivot[precip_cols].mean(axis=1)
        pivot = pivot.sort_values("avg_precip", ascending=False)
        pivot = pivot.drop(columns=["avg_precip"])

    display_cols = ["station_name", "region"] + precip_cols
    display = pivot[display_cols].copy()

    # compare(3).py explicitly drops N/A rows in the displayed detail table.
    display = display.dropna(subset=precip_cols)

    rename_map = {
        old: new
        for old, new in zip(precip_cols, format_wy_columns(precip_cols))
    }

    display = display.rename(columns=rename_map).reset_index(drop=True)

    # Match the CLI's displayed precision.
    for col in format_wy_columns(precip_cols):
        display[col] = display[col].round(2)

    return display


def build_summary(df_res, regions, station_region_map):
    """
    Reproduce compare(3).py's regional summary calculation.
    """
    summary = (
        df_res.groupby(["region", "period_id", "period_label"])
        .agg(
            avg_precip=("total_precip", "mean"),
            avg_wet_days=("wet_days", "mean"),
            avg_max_daily=("max_daily_precip", "mean"),
            avg_consec_wet=("max_consec_wet", "mean"),
            avg_consec_dry=("max_consec_dry", "mean"),
            station_count=("station_id", "count"),
        )
        .reset_index()
    )

    summary["regional_base"] = summary["region"].map(
        lambda r: regions[r]["avg_precip"]
    )
    summary["pct_base"] = (
        summary["avg_precip"] / summary["regional_base"]
    ) * 100

    return summary


def build_statewide_summary(df_res):
    """True statewide-style mean across all selected stations."""
    statewide = (
        df_res.groupby("period_label")["total_precip"]
        .mean()
        .reset_index(name="avg_precip")
    )

    statewide["pct_base"] = (statewide["avg_precip"] / 23.5) * 100
    return statewide


def intersect_common_stations(df, expected_periods):
    """Keep only stations with valid data in every expected period.

    This is the single station-selection rule used by every comparison mode,
    for regional rows and for the California statewide rows alike.
    """
    if df is None or df.empty:
        return df
    counts = df.groupby("station_id")["period_label"].nunique()
    keep = counts[counts == expected_periods].index
    return df[df["station_id"].isin(keep)].copy()


def query_daily_comparison_series(station_ids, period_specs):
    """Daily series for the same station set the comparison table averages.

    Every calendar day is averaged over the full fixed station set. A station
    that did not report on a given day counts as 0 for that day, so the
    cumulative line ends at the mean of each station's observed period total,
    which is the table's average. The station_count column is the number of
    stations that actually reported that day.
    """
    if not station_ids or not period_specs:
        return pd.DataFrame()

    ids = sorted(set(station_ids))
    ids_str = ", ".join([f"'{sid}'" for sid in ids])
    union_queries = []

    for idx, spec in enumerate(period_specs):
        union_queries.append(f"""
            SELECT
                {idx} AS period_index,
                CAST(date AS DATE) AS date,
                station_id,
                CASE
                    WHEN precip IS NULL OR TRIM(CAST(precip AS VARCHAR)) IN ('', 'M') THEN NULL
                    WHEN TRIM(CAST(precip AS VARCHAR)) = 'T' THEN 0.0
                    ELSE TRY_CAST(TRIM(REGEXP_REPLACE(CAST(precip AS VARCHAR), '[AS]$', '')) AS DOUBLE)
                END AS precip
            FROM read_parquet('daily_*.parquet', union_by_name=true)
            WHERE station_id IN ({ids_str})
              AND CAST(date AS DATE) >= DATE '{spec['start']}'
              AND CAST(date AS DATE) <= DATE '{spec['end']}'
        """)

    sql = (
        "WITH raw AS (" + " UNION ALL ".join(union_queries) + ") "
        "SELECT period_index, date, station_id, precip "
        "FROM raw WHERE precip IS NOT NULL"
    )

    con = duckdb.connect()
    try:
        raw = con.execute(sql).df()
    finally:
        con.close()

    n_stations = len(ids)
    frames = []
    for idx, spec in enumerate(period_specs):
        calendar = pd.date_range(
            pd.Timestamp(spec["start"]), pd.Timestamp(spec["end"]), freq="D"
        )
        period_rows = raw[raw["period_index"] == idx]
        if period_rows.empty:
            wide = pd.DataFrame(index=calendar)
        else:
            wide = (
                period_rows.assign(date=pd.to_datetime(period_rows["date"]))
                .pivot_table(index="date", columns="station_id",
                             values="precip", aggfunc="first")
                .reindex(calendar)
            )
        frames.append(pd.DataFrame({
            "period_index": idx,
            "period_label": spec["label"],
            "date": calendar,
            "daily_precip": wide.fillna(0.0).sum(axis=1).to_numpy() / n_stations,
            "station_count": wide.notna().sum(axis=1).to_numpy(),
        }))

    return pd.concat(frames, ignore_index=True)

CANONICAL_1991_2020_NORMALS = {
    "California": 25.73,
    "Central Coast": 21.61,
    "Colorado River": 4.35,
    "North Coast": 42.88,
    "North Lahontan": 33.31,
    "Sacramento River": 41.52,
    "San Francisco Bay": 26.73,
    "San Joaquin River": 26.17,
    "South Coast": 16.99,
    "South Lahontan": 8.98,
    "Tulare Lake": 14.98,
}


def canonical_annual_normal(scope_key):
    return CANONICAL_1991_2020_NORMALS.get(scope_key)


@st.cache_data(show_spinner=False)
def query_daily_normal(station_ids):
    """Build a station-based 1991-2020 Water Year daily normal.

    The normal uses WY 1991 through WY 2020 (1990-07-01 through
    2020-06-30), matching the app's Water Year convention.  For each
    station, only water years with at least 200 valid precipitation days are
    included.  Each station is first averaged across its valid WYs, then the
    station normals are averaged across the region.  This keeps stations from
    having more complete records disproportionately weighted.

    Returns one row per calendar month/day plus the regional mean WY total.
    """
    if not station_ids:
        return pd.DataFrame(), None

    ids_str = ", ".join([f"'{str(sid).replace(chr(39), chr(39)+chr(39))}'" for sid in station_ids])

    sql = f"""
        WITH raw AS (
            SELECT
                station_id,
                CAST(date AS DATE) AS date,
                CASE
                    WHEN precip IS NULL OR TRIM(CAST(precip AS VARCHAR)) IN ('', 'M') THEN NULL
                    WHEN TRIM(CAST(precip AS VARCHAR)) = 'T' THEN 0.0
                    ELSE TRY_CAST(
                        TRIM(REGEXP_REPLACE(CAST(precip AS VARCHAR), '[AS]$', ''))
                        AS DOUBLE
                    )
                END AS precip
            FROM read_parquet('daily_*.parquet', union_by_name=true)
            WHERE station_id IN ({ids_str})
              AND CAST(date AS DATE) >= DATE '1990-07-01'
              AND CAST(date AS DATE) <= DATE '2020-06-30'
        ),
        tagged AS (
            SELECT
                station_id,
                date,
                precip,
                CASE
                    WHEN EXTRACT(MONTH FROM date) >= 7
                        THEN CAST(EXTRACT(YEAR FROM date) AS INTEGER) + 1
                    ELSE CAST(EXTRACT(YEAR FROM date) AS INTEGER)
                END AS wy_end_year
            FROM raw
            WHERE precip IS NOT NULL
        ),
        station_wy AS (
            SELECT
                station_id,
                wy_end_year,
                SUM(precip) AS wy_total,
                COUNT(*) AS valid_days
            FROM tagged
            WHERE wy_end_year BETWEEN 1991 AND 2020
            GROUP BY station_id, wy_end_year
            HAVING COUNT(*) >= 200
        ),
        station_normal AS (
            SELECT
                station_id,
                AVG(wy_total) AS station_wy_normal
            FROM station_wy
            GROUP BY station_id
            HAVING COUNT(*) >= 20
        ),
        daily_station AS (
            SELECT
                t.station_id,
                EXTRACT(MONTH FROM t.date)::INTEGER AS month,
                EXTRACT(DAY FROM t.date)::INTEGER AS day,
                AVG(t.precip) AS station_daily_normal
            FROM tagged t
            INNER JOIN station_wy sw
                ON t.station_id = sw.station_id
               AND t.wy_end_year = sw.wy_end_year
            GROUP BY
                t.station_id,
                EXTRACT(MONTH FROM t.date)::INTEGER,
                EXTRACT(DAY FROM t.date)::INTEGER
        ),
        regional_daily AS (
            SELECT
                month,
                day,
                AVG(station_daily_normal) AS normal_daily_precip
            FROM daily_station ds
            INNER JOIN station_normal sn
                ON ds.station_id = sn.station_id
            GROUP BY month, day
        ),
        regional_annual AS (
            SELECT AVG(station_wy_normal) AS normal_annual_inches
            FROM station_normal
        )
        SELECT
            rd.month,
            rd.day,
            rd.normal_daily_precip,
            ra.normal_annual_inches
        FROM regional_daily rd
        CROSS JOIN regional_annual ra
        ORDER BY rd.month, rd.day
    """

    con = duckdb.connect()
    try:
        result = con.execute(sql).df()
    finally:
        con.close()

    if result.empty:
        return result, None

    annual = float(result["normal_annual_inches"].iloc[0])
    return result[["month", "day", "normal_daily_precip"]], annual


def normal_total_for_dates(normal_df, start_date, end_date):
    """Sum the 1991-2020 daily normal over an arbitrary calendar span."""
    if normal_df is None or normal_df.empty:
        return None
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    if start > end:
        return None
    lookup = {
        (int(row.month), int(row.day)): float(row.normal_daily_precip)
        for row in normal_df.itertuples(index=False)
    }
    return sum(
        lookup.get((int(d.month), int(d.day)), 0.0)
        for d in pd.date_range(start, end, freq="D")
    )


@st.cache_data(show_spinner=False)
def get_period_normal_map(station_ids, period_specs, scope_key=None):
    """Return canonical 1991-2020 normal totals for each period."""
    if not station_ids or not period_specs:
        return {}, None
    normal_df, computed_annual = query_daily_normal(tuple(station_ids))
    annual_normal = canonical_annual_normal(scope_key) if scope_key else computed_annual
    if normal_df.empty:
        return {}, annual_normal
    period_normals = {}
    for spec in period_specs:
        start = pd.Timestamp(spec["start"])
        end = pd.Timestamp(spec["end"])

        # A full Water Year must use the exact same annual 1991-2020
        # station-network normal used by Extremes / Records.  Summing the
        # daily normal can differ slightly because the daily normal is built
        # from calendar-day means and may have different day-level coverage.
        if (
            start.month == 7
            and start.day == 1
            and end.month == 6
            and end.day == 30
            and end.year == start.year + 1
        ):
            period_normals[spec["label"]] = annual_normal
        else:
            period_normals[spec["label"]] = normal_total_for_dates(
                normal_df, spec["start"], spec["end"]
            )

    return period_normals, annual_normal


def render_xmacis_style_chart(daily_df, station_ids, chart_title, show_normal=True, normal_station_ids=None, scope_key=None):
    """Render an XMACIS-style cumulative precipitation chart with hover data."""
    if daily_df is None or daily_df.empty:
        st.info("Daily precipitation data are not available for this chart.")
        return

    import plotly.graph_objects as go

    fig = go.Figure()

    # Map month/day onto a synthetic numeric calendar.  Numeric x values
    # avoid invalid dates when a leap-year comparison contains Feb 29 while
    # another comparison is mapped onto a non-leap synthetic year.  The
    # calendar is anchored to the first month/day of each comparison period
    # and wraps at the end of the calendar, so a Jul-Jun water year remains
    # Jul -> Aug -> ... -> Dec -> Jan -> ... -> Jun.
    def synthetic_positions(dates):
        dates = pd.to_datetime(dates)
        if dates.empty:
            return [], None
        start_month = int(dates.iloc[0].month)
        start_day = int(dates.iloc[0].day)
        anchor = pd.Timestamp(2000, start_month, start_day)
        positions = []
        for d in dates:
            canonical = pd.Timestamp(2000, int(d.month), int(d.day))
            pos = (canonical - anchor).days
            if pos < 0:
                pos += 366
            positions.append(pos)
        return positions, (start_month, start_day)

    def calendar_tick_positions(start_month, start_day):
        anchor = pd.Timestamp(2000, start_month, start_day)
        ticks = []
        labels = []
        for month in range(1, 13):
            day = 1
            canonical = pd.Timestamp(2000, month, day)
            pos = (canonical - anchor).days
            if pos < 0:
                pos += 366
            ticks.append(pos)
            labels.append(canonical.strftime('%b'))
        return ticks, labels

    for period_index, group in daily_df.groupby("period_index", sort=False):
        group = group.sort_values("date").copy()
        group["date"] = pd.to_datetime(group["date"])
        group["cumulative"] = group["daily_precip"].fillna(0.0).cumsum()
        label = str(group["period_label"].iloc[0])
        x_values, tick_anchor = synthetic_positions(group["date"])

        customdata = list(zip(
            group["date"].dt.strftime("%b %d, %Y"),
            group["daily_precip"].round(2),
            group["cumulative"].round(2),
        ))

        fig.add_trace(go.Scatter(
            x=x_values,
            y=group["cumulative"],
            mode="lines",
            name=label,
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Daily: %{customdata[1]:.2f}\"<br>"
                "Accumulation: %{customdata[2]:.2f}\"<extra></extra>"
            ),
            line={"width": 2.5},
        ))

    # Add the daily normal as a cumulative reference line. The normal uses
    # the fixed full-scope station network, independent of the comparison
    # station intersection.
    if show_normal and (normal_station_ids or station_ids):
        first_index = daily_df["period_index"].min()
        first = daily_df[daily_df["period_index"] == first_index].sort_values("date").copy()
        first["date"] = pd.to_datetime(first["date"])
        if not first.empty:
            normal_ids = tuple(normal_station_ids) if normal_station_ids else tuple(station_ids)
            normal_df, normal_annual_inches = query_daily_normal(normal_ids)
            if not normal_df.empty:
                normal_lookup = {
                    (int(r.month), int(r.day)): float(r.normal_daily_precip)
                    for r in normal_df.itertuples(index=False)
                }
                raw_cumulative = 0.0
                raw_y = []
                normal_x = []
                # Use the same month/day axis as the first comparison period.
                normal_positions, _ = synthetic_positions(first["date"])
                for d, xpos in zip(first["date"], normal_positions):
                    raw_cumulative += normal_lookup.get((int(d.month), int(d.day)), 0.0)
                    normal_x.append(xpos)
                    raw_y.append(raw_cumulative)

                # For full Water Year charts, force the plotted normal to
                # terminate at the same canonical 1991-2020 annual normal
                # used everywhere else in the app.  query_daily_normal() can
                # produce a slightly different endpoint because its daily
                # curve has its own day-level coverage rules.
                normal_y = raw_y
                is_full_water_year = (
                    len(first["date"]) > 0
                    and int(first["date"].iloc[0].month) == 7
                    and int(first["date"].iloc[0].day) == 1
                    and int(first["date"].iloc[-1].month) == 6
                    and int(first["date"].iloc[-1].day) == 30
                )
                canonical = canonical_annual_normal(scope_key) if is_full_water_year and scope_key else None
                if canonical is not None and raw_y and raw_y[-1] > 0:
                    scale = canonical / raw_y[-1]
                    normal_y = [value * scale for value in raw_y]

                fig.add_trace(go.Scatter(
                    x=normal_x,
                    y=normal_y,
                    mode="lines",
                    name="Normal (1991-2020)",
                    line={"width": 2},
                    hovertemplate="<b>Normal (1991-2020)</b><br>Accumulation: %{y:.2f}\"<extra></extra>",
                ))

    fig.update_layout(
        title=chart_title,
        xaxis_title=None,
        yaxis_title="Precipitation (inches)",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "top", "y": -0.16, "xanchor": "center", "x": 0.5},
        margin={"l": 55, "r": 30, "t": 55, "b": 75},
        height=500,
    )
    # Use clean monthly calendar ticks.  Plotly receives numeric day positions,
    # so leap days never create invalid synthetic timestamps.
    first_period = daily_df.groupby("period_index", sort=False).first().iloc[0]
    axis_dates = pd.to_datetime(daily_df.loc[
        daily_df["period_index"] == first_period.name, "date"
    ])
    if not axis_dates.empty:
        start_month = int(axis_dates.iloc[0].month)
        start_day = int(axis_dates.iloc[0].day)
        tickvals, ticktext = calendar_tick_positions(start_month, start_day)
        fig.update_xaxes(
            tickmode="array",
            tickvals=tickvals,
            ticktext=ticktext,
            showgrid=True,
            range=[min(tickvals), max(tickvals)],
        )
    fig.update_yaxes(showgrid=True)

    _plot(
        fig,
        use_container_width=True,
        config={"displaylogo": False, "scrollZoom": True},
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("California Climate")
st.sidebar.caption("California precipitation analysis (1890-2026)")

st.sidebar.markdown("---")
st.sidebar.markdown("### Hydrological Regions")

regions = engine.get_official_regions()
region_list = sorted(regions.keys())

selected_regions = st.sidebar.multiselect(
    "Select region(s):",
    region_list,
    default=["Sacramento River"],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Analysis Mode")

# Three groups of modes. Each group is its own radio; picking in one clears the others.
# The option values stay the internal mode names; MODE_LABELS is what people see.
# regions drawn bold on the filled precipitation maps (filled_map.show reads this)
st.session_state["map_highlight"] = [r for r in selected_regions if r != "California"]

MODE_GROUPS = {
    "History": ["Comparison Mode", "Period Summary", "Extremes / Records"],
    "Forecasts": ["Short-Range Forecast (REFS)", "Regional Forecast (WN2)",
                  "Single-Point Forecast (Model Blend)", "IVT Forecast", "Seasonal Forecast (SEAS5)",
                  "Forecast vs Records"],
    "Patterns": ["Oscillations", "Seasonal Analogs", "Analog Search and Scenarios", "Past Day Explorer"],
}
MODE_LABELS = {
    "Comparison Mode": "Comparison",
    "Extremes / Records": "Extremes / Records",
    "Short-Range Forecast (REFS)": "Short-range (REFS)",
    "Regional Forecast (WN2)": "Regional (WN2)",
    "Single-Point Forecast (Model Blend)": "Single-point (model blend)",
    "IVT Forecast": "IVT and AR scale",
    "Seasonal Forecast (SEAS5)": "Seasonal (SEAS5)",
    "Oscillations": "Oscillations",
    "Analog Search and Scenarios": "Analog search and scenarios",
    "Seasonal Analogs": "Seasonal analogs",
    "Forecast vs Records": "Forecast vs records",
    "Period Summary": "Period summary",
    "Past Day Explorer": "Past day explorer",
}
if "mode_choice" not in st.session_state:
    st.session_state["mode_choice"] = "Comparison Mode"
for _g, _opts in MODE_GROUPS.items():
    if f"mode_{_g}" not in st.session_state:
        _cur = st.session_state["mode_choice"]
        st.session_state[f"mode_{_g}"] = _cur if _cur in _opts else None


def _pick_mode(group):
    picked = st.session_state.get(f"mode_{group}")
    if picked is None:
        return
    st.session_state["mode_choice"] = picked
    for _other in MODE_GROUPS:
        if _other != group:
            st.session_state[f"mode_{_other}"] = None


for _g, _opts in MODE_GROUPS.items():
    st.sidebar.radio(_g, _opts, key=f"mode_{_g}", format_func=MODE_LABELS.get,
                     on_change=_pick_mode, args=(_g,))

mode_choice = st.session_state["mode_choice"]

# The two forecast choices share one code path below; forecast_mode tells it which.
if mode_choice == "Regional Forecast (WN2)":
    analysis_mode = "Medium-Range Forecast"
    forecast_mode = "Regional (WN2)"
elif mode_choice == "Single-Point Forecast (Model Blend)":
    analysis_mode = "Medium-Range Forecast"
    forecast_mode = "Single-Point (Model Blend)"
elif mode_choice == "Seasonal Forecast (SEAS5)":
    analysis_mode = "Seasonal Forecast"
    forecast_mode = None
elif mode_choice == "Short-Range Forecast (REFS)":
    analysis_mode = "Short-Range Forecast"
    forecast_mode = None
else:
    analysis_mode = mode_choice
    forecast_mode = None

# Forecast refresh: bumping this number changes every forecast cache key, so the
# next run fetches fresh data instead of reusing what was cached.
if "fc_refresh" not in st.session_state:
    st.session_state["fc_refresh"] = 0


def looks_like_phone():
    """True when the browser's User-Agent says phone. Needs Streamlit 1.37+;
    on older versions, or if the header is missing, the switch starts off."""
    try:
        ua = (st.context.headers.get("User-Agent") or "").lower()
    except Exception:  # noqa: BLE001 - older Streamlit or no header
        return False
    return any(k in ua for k in ("iphone", "android", "mobile", "ipod"))


def forecast_refresh_button(key):
    """Update button. Returns the refresh number to put in cache keys."""
    if st.button("Update forecast", key=key,
                 help="Fetch the newest model runs now instead of using cached data."):
        st.session_state["fc_refresh"] += 1
    return st.session_state["fc_refresh"]


FORECAST_PRESETS = {
    "Alturas": (41.49, -120.54),
    "Bakersfield": (35.37, -119.02),
    "Bear Valley": (38.49, -120.04),
    "Big Bear City": (34.26, -116.84),
    "Bishop": (37.36, -118.40),
    "Blue Canyon": (39.28, -120.71),
    "Brawley": (32.98, -115.53),
    "Brookings (OR)": (42.05, -124.28),
    "Carson City (NV)": (39.16, -119.77),
    "Crescent City": (41.76, -124.20),
    "Death Valley": (36.46, -116.87),
    "Eureka": (40.80, -124.16),
    "Fresno": (36.74, -119.79),
    "La Porte": (39.70, -120.98),
    "Lodgepole": (36.60, -118.72),
    "Los Angeles": (34.05, -118.24),
    "Mammoth Lakes": (37.65, -118.97),
    "Modesto": (37.64, -121.00),
    "Monterey": (36.60, -121.89),
    "Mt Shasta": (41.31, -122.31),
    "Needles": (34.85, -114.61),
    "Oroville": (39.51, -121.56),
    "Oxnard": (34.20, -119.18),
    "Palm Springs": (33.83, -116.55),
    "Pollock Pines": (38.76, -120.59),
    "Redding": (40.59, -122.39),
    "Reno (NV)": (39.53, -119.81),
    "Ridgecrest": (35.62, -117.67),
    "Redwood City": (37.47, -122.23),
    "Sacramento": (38.58, -121.49),
    "San Bernardino": (34.11, -117.29),
    "San Diego": (32.72, -117.16),
    "San Francisco": (37.77, -122.42),
    "San Jose": (37.38, -121.98),
    "San Luis Obispo": (35.28, -120.66),
    "Santa Barbara": (34.42, -119.70),
    "Santa Rosa": (38.44, -122.71),
    "Shelter Cove": (40.03, -124.07),
    "Soda Springs": (39.32, -120.38),
    "Sonora": (37.98, -120.38),
    "South Lake Tahoe": (38.94, -119.98),
    "Susanville": (40.42, -120.65),
    "Ukiah": (39.15, -123.21),
    "Victorville": (34.54, -117.29),
    "Yosemite": (37.75, -119.58),
}


comparison_mode = None   # set on the main page, under the Comparison Mode heading

st.sidebar.markdown("---")


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

st.title("California Climate")

if (not selected_regions and forecast_mode != "Single-Point (Model Blend)"
        and analysis_mode != "Short-Range Forecast"):
    st.warning("Select at least one hydrological region.")
    st.stop()

# ---------------------------------------------------------------------------
# Regional precipitation baselines
# ---------------------------------------------------------------------------

# Show the long-term annual precipitation baseline for every selected
# hydrological region. California is a separate statewide scope and uses the
# statewide 23.5-inch baseline.
hydrological_regions_selected = [
    r for r in selected_regions if r != "California"
]

if (analysis_mode in ("Comparison Mode", "Extremes / Records")
        and (hydrological_regions_selected or "California" in selected_regions)):
    info_regions = hydrological_regions_selected.copy()
    if "California" in selected_regions:
        info_regions.insert(0, "California")
    _lines = []
    for region in info_regions:
        if region == "California":
            cdwr_avg = 23.5
            our_avg = canonical_annual_normal("California")
        else:
            cdwr_avg = regions[region]["avg_precip"]
            our_avg = canonical_annual_normal(region)
        _lines.append(f"**{region}** · 1991–2020 average {our_avg:.2f}\" (our station network) "
                      f"· CDWR {cdwr_avg:.1f}\"")
    st.markdown("  \n".join(_lines))

# ---------------------------------------------------------------------------
# Memory-efficient Extremes / Records helpers
# ---------------------------------------------------------------------------

def _sql_ids(matching_ids):
    return ", ".join(
        "'" + str(sid).replace("'", "''") + "'"
        for sid in matching_ids
    )


def run_lightweight_water_year_records(matching_ids, min_valid_days=100, limit=5):
    """
    Find WY records entirely inside DuckDB.

    The comparison-mode engine returns station-level rows plus streak metrics.
    Extremes only need the station WY total and valid-day count, so reducing
    immediately to one row per WY keeps the pandas result tiny.
    """
    if not glob.glob("daily_*.parquet") or not matching_ids:
        return None

    ids = _sql_ids(matching_ids)

    sql = f"""
    WITH daily AS (
        SELECT
            station_id,
            CAST(date AS DATE) AS date,
            CASE
                WHEN precip IS NULL
                     OR TRIM(CAST(precip AS VARCHAR)) IN ('', 'M')
                    THEN NULL
                WHEN TRIM(CAST(precip AS VARCHAR)) = 'T'
                    THEN 0.0
                ELSE TRY_CAST(
                    TRIM(
                        REGEXP_REPLACE(
                            CAST(precip AS VARCHAR), '[AS]$', ''
                        )
                    ) AS DOUBLE
                )
            END AS p
        FROM read_parquet('daily_*.parquet', union_by_name=true)
        WHERE station_id IN ({ids})
          AND CAST(date AS DATE) >= DATE '1889-07-01'
          AND CAST(date AS DATE) <= DATE '2026-06-30'
    ),
    station_wy AS (
        SELECT
            station_id,
            CASE
                WHEN EXTRACT(MONTH FROM date) >= 7
                    THEN CAST(EXTRACT(YEAR FROM date) AS INTEGER) + 1
                ELSE CAST(EXTRACT(YEAR FROM date) AS INTEGER)
            END AS wy_end_year,
            SUM(p) AS total_precip,
            COUNT(p) AS valid_days
        FROM daily
        WHERE p IS NOT NULL
        GROUP BY station_id, wy_end_year
        HAVING COUNT(p) >= {int(min_valid_days)}
    ),
    period_averages AS (
        SELECT
            wy_end_year,
            AVG(total_precip) AS precip,
            COUNT(*) AS station_count
        FROM station_wy
        WHERE wy_end_year BETWEEN 1890 AND 2025
        GROUP BY wy_end_year
    )
    SELECT
        'Lowest' AS record_type,
        wy_end_year,
        precip,
        station_count
    FROM period_averages
    QUALIFY ROW_NUMBER() OVER (
        ORDER BY precip ASC, wy_end_year ASC
    ) <= {int(limit)}

    UNION ALL

    SELECT
        'Highest' AS record_type,
        wy_end_year,
        precip,
        station_count
    FROM period_averages
    QUALIFY ROW_NUMBER() OVER (
        ORDER BY precip DESC, wy_end_year ASC
    ) <= {int(limit)}

    ORDER BY record_type, precip, wy_end_year
    """

    with duckdb.connect() as con:
        return con.execute(sql).df()


def run_lightweight_seasonal_records(
    matching_ids,
    start_mmdd,
    end_mmdd,
    min_valid_ratio=0.50,
    limit=5,
):
    """
    Find recurring seasonal records inside DuckDB.

    This preserves compare.py's validity rule (a station must have the
    required number of valid observations for the occurrence), but returns
    only one aggregated row per occurrence instead of every station row.
    """
    if not glob.glob("daily_*.parquet") or not matching_ids:
        return None

    ids = _sql_ids(matching_ids)
    sm, sd = map(int, start_mmdd.split("-"))
    em, ed = map(int, end_mmdd.split("-"))
    cross_year = (sm, sd) > (em, ed)

    if cross_year:
        date_where = f"""
            (
                EXTRACT(MONTH FROM CAST(date AS DATE)) > {sm}
                OR (
                    EXTRACT(MONTH FROM CAST(date AS DATE)) = {sm}
                    AND EXTRACT(DAY FROM CAST(date AS DATE)) >= {sd}
                )
                OR EXTRACT(MONTH FROM CAST(date AS DATE)) < {em}
                OR (
                    EXTRACT(MONTH FROM CAST(date AS DATE)) = {em}
                    AND EXTRACT(DAY FROM CAST(date AS DATE)) <= {ed}
                )
            )
        """
        occurrence_year = f"""
            CASE
                WHEN (
                    EXTRACT(MONTH FROM CAST(date AS DATE)) > {sm}
                    OR (
                        EXTRACT(MONTH FROM CAST(date AS DATE)) = {sm}
                        AND EXTRACT(DAY FROM CAST(date AS DATE)) >= {sd}
                    )
                )
                    THEN CAST(EXTRACT(YEAR FROM CAST(date AS DATE)) AS INTEGER)
                ELSE CAST(EXTRACT(YEAR FROM CAST(date AS DATE)) AS INTEGER) - 1
            END
        """
        first_date = f"DATE '1890-{sm:02d}-{sd:02d}'"
        last_date = f"DATE '2026-{em:02d}-{ed:02d}'"
        # Start years 1890-2025 for a cross-year period.
        occurrence_range = "BETWEEN 1890 AND 2025"
        from_year = 1889
        to_year = 2026
    else:
        date_where = f"""
            (
                EXTRACT(MONTH FROM CAST(date AS DATE)) > {sm}
                OR (
                    EXTRACT(MONTH FROM CAST(date AS DATE)) = {sm}
                    AND EXTRACT(DAY FROM CAST(date AS DATE)) >= {sd}
                )
            )
            AND
            (
                EXTRACT(MONTH FROM CAST(date AS DATE)) < {em}
                OR (
                    EXTRACT(MONTH FROM CAST(date AS DATE)) = {em}
                    AND EXTRACT(DAY FROM CAST(date AS DATE)) <= {ed}
                )
            )
        """
        occurrence_year = "CAST(EXTRACT(YEAR FROM CAST(date AS DATE)) AS INTEGER)"
        first_date = f"DATE '1890-{sm:02d}-{sd:02d}'"
        last_date = f"DATE '2026-{em:02d}-{ed:02d}'"
        occurrence_range = "BETWEEN 1890 AND 2026"
        from_year = 1890
        to_year = 2026

    # Match compare.py's day-count calculation, including leap-day effects
    # when the selected span crosses February.
    from datetime import datetime

    d1 = datetime(2001, sm, sd)
    d2 = datetime(2002 if cross_year else 2001, em, ed)
    total_days = (d2 - d1).days + 1
    required = max(1, int(total_days * min_valid_ratio))

    sql = f"""
    WITH daily AS (
        SELECT
            station_id,
            CAST(date AS DATE) AS date,
            CASE
                WHEN precip IS NULL
                     OR TRIM(CAST(precip AS VARCHAR)) IN ('', 'M')
                    THEN NULL
                WHEN TRIM(CAST(precip AS VARCHAR)) = 'T'
                    THEN 0.0
                ELSE TRY_CAST(
                    TRIM(
                        REGEXP_REPLACE(
                            CAST(precip AS VARCHAR), '[AS]$', ''
                        )
                    ) AS DOUBLE
                )
            END AS p
        FROM read_parquet('daily_*.parquet', union_by_name=true)
        WHERE station_id IN ({ids})
          AND CAST(date AS DATE) >= DATE '{from_year}-01-01'
          AND CAST(date AS DATE) <= DATE '{to_year}-12-31'
          AND {date_where}
    ),
    station_occurrence AS (
        SELECT
            station_id,
            {occurrence_year} AS occurrence_year,
            SUM(p) AS total_precip,
            COUNT(p) AS valid_days
        FROM daily
        WHERE p IS NOT NULL
        GROUP BY station_id, occurrence_year
        HAVING COUNT(p) >= {required}
    ),
    period_averages AS (
        SELECT
            occurrence_year,
            AVG(total_precip) AS precip,
            COUNT(*) AS station_count
        FROM station_occurrence
        WHERE occurrence_year {occurrence_range}
        GROUP BY occurrence_year
    )
    SELECT
        'Lowest' AS record_type,
        occurrence_year,
        precip,
        station_count
    FROM period_averages
    QUALIFY ROW_NUMBER() OVER (
        ORDER BY precip ASC, occurrence_year ASC
    ) <= {int(limit)}

    UNION ALL

    SELECT
        'Highest' AS record_type,
        occurrence_year,
        precip,
        station_count
    FROM period_averages
    QUALIFY ROW_NUMBER() OVER (
        ORDER BY precip DESC, occurrence_year ASC
    ) <= {int(limit)}

    ORDER BY record_type, precip, occurrence_year
    """

    with duckdb.connect() as con:
        return con.execute(sql).df()


def run_lightweight_rolling_records(
    matching_ids,
    window_days,
    min_valid_ratio=0.70,
    limit=5,
):
    """
    Find top-N lowest and highest rolling-N-day periods.

    Rolling windows are selected greedily so ranked periods do not overlap.
    This prevents the results from being dominated by several one-day-shifted
    versions of the same wet/dry event.
    """
    if not glob.glob("daily_*.parquet") or not matching_ids:
        return None

    ids = _sql_ids(matching_ids)
    n = int(window_days)
    required = max(1, int(n * min_valid_ratio))

    sql = f"""
    WITH daily AS (
        SELECT
            station_id,
            CAST(date AS DATE) AS date,
            CASE
                WHEN precip IS NULL
                     OR TRIM(CAST(precip AS VARCHAR)) IN ('', 'M')
                    THEN NULL
                WHEN TRIM(CAST(precip AS VARCHAR)) = 'T'
                    THEN 0.0
                ELSE TRY_CAST(
                    TRIM(
                        REGEXP_REPLACE(
                            CAST(precip AS VARCHAR), '[AS]$', ''
                        )
                    ) AS DOUBLE
                )
            END AS p
        FROM read_parquet('daily_*.parquet', union_by_name=true)
        WHERE station_id IN ({ids})
          AND CAST(date AS DATE) >= DATE '1890-01-01'
          AND CAST(date AS DATE) <= DATE '2026-12-31'
          AND precip IS NOT NULL
    ),
    rolling AS (
        SELECT
            station_id,
            date - INTERVAL '{n - 1} days' AS period_start,
            date AS period_end,
            SUM(p) OVER (
                PARTITION BY station_id
                ORDER BY date
                RANGE BETWEEN INTERVAL '{n - 1} days'
                    PRECEDING AND CURRENT ROW
            ) AS total_precip,
            COUNT(p) OVER (
                PARTITION BY station_id
                ORDER BY date
                RANGE BETWEEN INTERVAL '{n - 1} days'
                    PRECEDING AND CURRENT ROW
            ) AS valid_days
        FROM daily
        WHERE p IS NOT NULL
    ),
    valid_windows AS (
        SELECT
            station_id,
            period_start,
            period_end,
            total_precip
        FROM rolling
        WHERE valid_days >= {required}
    )
    SELECT
        period_start,
        period_end,
        AVG(total_precip) AS precip,
        COUNT(*) AS station_count
    FROM valid_windows
    GROUP BY period_start, period_end
    ORDER BY period_end
    """

    with duckdb.connect() as con:
        candidates = con.execute(sql).df()

    if candidates.empty:
        return None

    # Greedily choose the strongest remaining period whose start is strictly
    # after the end of the previously selected period. This guarantees that
    # selected windows do not overlap.
    candidates["period_start"] = pd.to_datetime(candidates["period_start"])
    candidates["period_end"] = pd.to_datetime(candidates["period_end"])

    def select_distinct(frame, ascending):
        ordered = frame.sort_values(
            ["precip", "period_end"],
            ascending=[ascending, True],
        )

        selected = []

        # Select the strongest remaining candidate that does not overlap ANY
        # already-selected window. The old implementation only tracked the
        # most recently selected window, which could discard valid historical
        # candidates because the candidates are sorted by precipitation, not
        # chronologically. For N=1, this incorrectly turned the tail of the
        # rankings into a chronological list and could return fewer records
        # than requested.
        for _, row in ordered.iterrows():
            overlaps = any(
                row["period_start"] <= selected_row["period_end"]
                and row["period_end"] >= selected_row["period_start"]
                for selected_row in selected
            )

            if not overlaps:
                selected.append(row)

            if len(selected) >= int(limit):
                break

        if not selected:
            return pd.DataFrame(
                columns=["record_type", "period_start", "period_end",
                         "precip", "station_count"]
            )

        result = pd.DataFrame(selected).reset_index(drop=True)
        result.insert(
            0,
            "record_type",
            "Lowest" if ascending else "Highest",
        )
        return result[
            ["record_type", "period_start", "period_end", "precip", "station_count"]
        ]

    lowest = select_distinct(candidates, ascending=True)
    highest = select_distinct(candidates, ascending=False)

    return pd.concat([lowest, highest], ignore_index=True)



# ---------------------------------------------------------------------------
# Comparison Mode
# ---------------------------------------------------------------------------

def region_station_scope():
    """Station ids and a label for the sidebar region selection."""
    _meta = load_metadata(str(DATA_DIR))
    _hydro = [r for r in selected_regions if r != "California"]
    if _hydro:
        _ids = sorted(build_region_map(tuple(_meta.items()), tuple(_hydro)).keys())
        return _ids, ", ".join(_hydro)
    _poly = regions["California"]["polygon"]
    _ids = sorted(sid for sid, m in _meta.items()
                  if engine.point_in_polygon((m["lat"], m["lon"]), _poly))
    return _ids, "California"


if analysis_mode == "Comparison Mode":

    st.header("Comparison")

    comparison_mode = st.radio(
        "Comparison type:",
        [
            "Full Water Years",
            "Recurring Seasonal Stretch",
            "Distinct Custom Date Ranges",
        ],
        index=0,
    )

    if comparison_mode == "Full Water Years":
        st.caption(
            "Full water years run July 1 through June 30 and are named by the year they end: "
            "WY 1998 = July 1, 1997 to June 30, 1998, shown as 1997-98."
        )

        _c1, _c2, _ = st.columns([1, 1, 2])
        with _c1:
            years_input = st.text_input(
                "Enter water years",
                value="1998, 1995",
                help=(
                    "Enter WY ending years. Examples: 1983, 1998, 2016 "
                    "or 2015-2020. WY 1998 = July 1, 1997 through June 30, 1998."
                ),
            )

        with _c2:
            min_valid_days = st.number_input(
                "Minimum valid days per WY",
                min_value=1,
                max_value=366,
                value=200,
                step=1,
                help=(
                    "Modern data uses the selected threshold. Historical "
                    "pre-1950 WYs automatically use 100 valid days."
                ),
            )

        show_detail = st.checkbox(
            "Show detailed station breakdown",
            value=True,
        )

        run_analysis = st.button(
            "🔍 Run Water Year Comparison",
            type="primary",
        )

    elif comparison_mode == "Recurring Seasonal Stretch":
        st.caption(
            "The same MM-DD period is "
            "evaluated in each selected calendar year. If the end date is "
            "earlier than the start date, the stretch crosses New Year's."
        )

        col1, col2 = st.columns(2)
        with col1:
            start_mmdd = st.text_input(
                "Start date (MM-DD)",
                value="11-01",
                help="Example: 11-01",
            )
        with col2:
            end_mmdd = st.text_input(
                "End date (MM-DD)",
                value="11-30",
                help="Example: 02-18 for a cross-year stretch.",
            )

        years_input = st.text_input(
            "Enter years to compare",
            value="1981, 1982",
            help="Examples: 1980, 1995, 2010 or 2015-2020.",
        )

        show_detail = st.checkbox(
            "Show detailed station breakdown",
            value=True,
        )

        run_analysis = st.button(
            "🔍 Run Seasonal Comparison",
            type="primary",
        )

    else:  # Distinct Custom Date Ranges
        st.caption(
            "Compare two or more "
            "individually specified date ranges and include consecutive "
            "wet/dry spell metrics in the station-level results."
        )
        st.caption("Dates available: January 1, 1890 through December 31, 2026.")

        range_count = st.number_input(
            "Number of date ranges",
            min_value=2,
            max_value=10,
            value=2,
            step=1,
        )

        date_ranges = []

        for i in range(int(range_count)):
            st.markdown(f"**Range #{i + 1}**")
            def date_selector(prefix, default_date):
                years = list(range(1890, 2027))
                months = list(range(1, 13))
                month_names = [
                    "January", "February", "March", "April", "May", "June",
                    "July", "August", "September", "October", "November", "December",
                ]

                y_col, m_col, d_col = st.columns(3)

                with y_col:
                    year = st.selectbox(
                        "Year",
                        years,
                        index=years.index(default_date.year),
                        key=f"{prefix}_year",
                    )

                with m_col:
                    month = st.selectbox(
                        "Month",
                        months,
                        index=default_date.month - 1,
                        format_func=lambda m: month_names[m - 1],
                        key=f"{prefix}_month",
                    )

                max_day = calendar.monthrange(year, month)[1]
                day_options = list(range(1, max_day + 1))
                day_default = min(default_date.day, max_day)

                with d_col:
                    day = st.selectbox(
                        "Day",
                        day_options,
                        index=day_default - 1,
                        key=f"{prefix}_day",
                    )

                return __import__("datetime").date(year, month, day)

            c1, c2 = st.columns(2)

            with c1:
                start_date = date_selector(
                    f"custom_start_{i}",
                    __import__("datetime").date(1981 + i, 1, 1),
                )

            with c2:
                end_date = date_selector(
                    f"custom_end_{i}",
                    __import__("datetime").date(1981 + i, 3, 31),
                )

            if start_date > end_date:
                st.error(f"Range #{i + 1}: start date must be on or before end date.")
            else:
                total_days = (end_date - start_date).days + 1
                min_valid = max(1, int(total_days * 0.70))
                date_ranges.append(
                    {
                        "start": start_date.strftime("%Y-%m-%d"),
                        "end": end_date.strftime("%Y-%m-%d"),
                        "label": (
                            f"{start_date.strftime('%b %d, %Y')} - "
                            f"{end_date.strftime('%b %d, %Y')}"
                        ),
                        "min_valid_days": min_valid,
                        "total_days": total_days,
                    }
                )
                st.caption(
                    f"{total_days} total days; requiring at least "
                    f"{min_valid} valid days (70%)."
                )

        show_detail = st.checkbox(
            "Show detailed station breakdown",
            value=True,
        )

        run_analysis = st.button(
            "🔍 Run Custom-Range Comparison",
            type="primary",
        )

    if run_analysis:
        try:
            metadata = load_metadata(str(DATA_DIR))

            # California is a statewide scope, not a hydrological region.
            # Exclude it from station-to-region assignment so its polygon
            # cannot claim every station before the actual hydrological
            # regions are tested.
            hydrological_regions = [
                r for r in selected_regions if r != "California"
            ]

            station_region_map = build_region_map(
                tuple(metadata.items()),
                tuple(hydrological_regions),
            )
            matching_ids = set(station_region_map.keys())

            # True California statewide station universe.
            california_polygon = regions["California"]["polygon"]
            statewide_ids = {
                sid
                for sid, meta in metadata.items()
                if engine.point_in_polygon(
                    (meta["lat"], meta["lon"]),
                    california_polygon,
                )
            }
            california_selected = "California" in selected_regions

            if not matching_ids and not california_selected:
                st.error("No stations were found inside the selected hydrological region(s).")
                st.stop()

            if california_selected and not statewide_ids:
                st.error("No stations were found inside the California state polygon.")
                st.stop()

            # ---------------------------------------------------------------
            # Run the selected comparison engine for hydrological regions
            # ---------------------------------------------------------------
            # Keep comparison inputs available below as well, because
            # California is queried separately after the regional query.
            engine_years = None
            effective_min_valid = None
            wy_end_years = None
            years = None
            min_ratio = None

            if not matching_ids:
                # California can be selected by itself, so parse the
                # comparison inputs even when there are no hydrological
                # region stations to query.
                if comparison_mode == "Full Water Years":
                    wy_end_years = parse_years_web(years_input)
                    if not wy_end_years:
                        st.error("No valid water years were entered.")
                        st.stop()
                    engine_years = [y - 1 for y in wy_end_years]
                    effective_min_valid = (
                        100 if any(y < 1950 for y in wy_end_years)
                        else int(min_valid_days)
                    )
                elif comparison_mode == "Recurring Seasonal Stretch":
                    years = parse_years_web(years_input)
                    if not years:
                        st.error("No valid years were entered.")
                        st.stop()
                    try:
                        from datetime import datetime
                        sm, sd = map(int, start_mmdd.strip().split("-"))
                        em, ed = map(int, end_mmdd.strip().split("-"))
                        datetime(2001, sm, sd)
                        datetime(2001, em, ed)
                        start_mmdd = f"{sm:02d}-{sd:02d}"
                        end_mmdd = f"{em:02d}-{ed:02d}"
                    except ValueError:
                        st.error("Invalid MM-DD date. Use the format MM-DD.")
                        st.stop()
                    has_pre_1950 = any(y < 1950 for y in years)
                    min_ratio = 0.50 if has_pre_1950 else 0.70

                df_res = pd.DataFrame()
            elif comparison_mode == "Full Water Years":
                wy_end_years = parse_years_web(years_input)

                if not wy_end_years:
                    st.error("No valid water years were entered.")
                    st.stop()

                # compare.py expects the starting year:
                # 1997-07-01 through 1998-06-30 is passed as 1997.
                engine_years = [y - 1 for y in wy_end_years]
                
                effective_min_valid = (
                    100
                    if any(y < 1950 for y in wy_end_years)
                    else int(min_valid_days)
                )

                with st.spinner(
                    f"Querying {len(matching_ids)} stations across "
                    f"{len(wy_end_years)} water year(s)..."
                ):
                    df_res = engine.run_duckdb_water_years(
                        matching_ids,
                        engine_years,
                        min_valid_days=effective_min_valid,
                    )
                    df_res = relabel_water_year_output(df_res)

            elif comparison_mode == "Recurring Seasonal Stretch":
                years = parse_years_web(years_input)

                if not years:
                    st.error("No valid years were entered.")
                    st.stop()

                # Validate MM-DD using the same calendar logic as compare.py.
                try:
                    from datetime import datetime
                    sm, sd = map(int, start_mmdd.strip().split("-"))
                    em, ed = map(int, end_mmdd.strip().split("-"))
                    datetime(2001, sm, sd)
                    datetime(2001, em, ed)
                    start_mmdd = f"{sm:02d}-{sd:02d}"
                    end_mmdd = f"{em:02d}-{ed:02d}"
                except ValueError:
                    st.error("Invalid MM-DD date. Use the format MM-DD.")
                    st.stop()

                has_pre_1950 = any(y < 1950 for y in years)
                min_ratio = 0.50 if has_pre_1950 else 0.70

                with st.spinner(
                    f"Querying {len(matching_ids)} stations across "
                    f"{len(years)} seasonal occurrence(s)..."
                ):
                    # Strict consistency is deliberately ALWAYS enabled.
                    df_res = engine.run_duckdb_custom_stretches(
                        matching_ids,
                        start_mmdd,
                        end_mmdd,
                        years,
                        min_valid_ratio=min_ratio,
                        strict_consistency=True,
                    )

            else:
                if len(date_ranges) < 2:
                    st.error("At least two valid custom date ranges are required.")
                    st.stop()

                with st.spinner(
                    f"Querying {len(matching_ids)} stations across "
                    f"{len(date_ranges)} custom ranges..."
                ):
                    df_res = engine.run_duckdb_distinct_ranges(
                        matching_ids,
                        date_ranges,
                    )

            # California is queried separately using the true state polygon.
            # This keeps statewide results independent of whichever
            # hydrological regions were selected.
            if comparison_mode == "Full Water Years":
                expected_n_periods = len(wy_end_years)
            elif comparison_mode == "Recurring Seasonal Stretch":
                expected_n_periods = len(years)
            else:
                expected_n_periods = len(date_ranges)

            statewide_df = None
            if california_selected:
                if comparison_mode == "Full Water Years":
                    with st.spinner(
                        f"Querying {len(statewide_ids)} California stations..."
                    ):
                        statewide_df = engine.run_duckdb_water_years(
                            statewide_ids,
                            engine_years,
                            min_valid_days=effective_min_valid,
                        )
                        statewide_df = relabel_water_year_output(statewide_df)
                elif comparison_mode == "Recurring Seasonal Stretch":
                    with st.spinner(
                        f"Querying {len(statewide_ids)} California stations..."
                    ):
                        statewide_df = engine.run_duckdb_custom_stretches(
                            statewide_ids,
                            start_mmdd,
                            end_mmdd,
                            years,
                            min_valid_ratio=min_ratio,
                            strict_consistency=True,
                        )
                else:
                    with st.spinner(
                        f"Querying {len(statewide_ids)} California stations..."
                    ):
                        statewide_df = engine.run_duckdb_distinct_ranges(
                            statewide_ids,
                            date_ranges,
                        )

            if california_selected:
                statewide_df = intersect_common_stations(
                    statewide_df, expected_n_periods
                )

            if df_res is None:
                df_res = pd.DataFrame()

            if df_res.empty and not california_selected:
                if comparison_mode == "Distinct Custom Date Ranges":
                    st.warning("No stations have sufficient valid observations for the specified date ranges.")
                else:
                    st.warning("No consistent station data found across all specified periods.")
                st.stop()

            # Map stations to hydrological regions. ALL comparison modes
            # use the same strict station intersection: a station must have
            # sufficient valid data in every selected period/range to be
            # included. This makes every comparison genuinely apples-to-apples.
            if not df_res.empty:
                df_res["region"] = df_res["station_id"].map(station_region_map)

                df_res = intersect_common_stations(df_res, expected_n_periods)

                if df_res.empty and not california_selected:
                    st.warning(
                        "No stations have valid data in every selected period."
                    )
                    st.stop()

            # Build the actual date spans used by the daily chart.
            period_specs = []
            if comparison_mode == "Full Water Years":
                for ending_year in wy_end_years:
                    period_specs.append({
                        "label": f"WY {ending_year}",
                        "start": f"{ending_year - 1}-07-01",
                        "end": f"{ending_year}-06-30",
                    })
            elif comparison_mode == "Recurring Seasonal Stretch":
                crosses_year = (start_mmdd > end_mmdd)
                for y in years:
                    period_specs.append({
                        "label": (
                            f"{start_mmdd} ({y}) to {end_mmdd} ({y + 1})"
                            if crosses_year
                            else f"{start_mmdd} to {end_mmdd} ({y})"
                        ),
                        "start": f"{y}-{start_mmdd}",
                        "end": f"{y + 1}-{end_mmdd}" if crosses_year else f"{y}-{end_mmdd}",
                    })
            else:
                for r in date_ranges:
                    period_specs.append({
                        "label": r["label"],
                        "start": r["start"],
                        "end": r["end"],
                    })

            # ---------------------------------------------------------------
            # Regional summary
            # ---------------------------------------------------------------

            summary = (
                build_summary(df_res, regions, station_region_map)
                if not df_res.empty
                else pd.DataFrame(
                    columns=[
                        "region", "period_id", "period_label",
                        "avg_precip", "pct_base", "station_count",
                    ]
                )
            )

            # % Avg uses one FIXED 1991–2020 station-network normal for each
            # scope. The baseline comes from the full station network belonging
            # to the region, not from the subset that survives the selected
            # comparison periods. This keeps % Avg identical between
            # Comparison Mode and Extremes / Records.
            regional_scope_ids = {
                region: tuple(
                    sid for sid, mapped_region in station_region_map.items()
                    if mapped_region == region
                )
                for region in hydrological_regions
            }

            # Distinct Custom Date Ranges has no % Avg and no normal line, so the
            # 1991-2020 normals are not computed for that mode.
            is_custom_ranges = comparison_mode == "Distinct Custom Date Ranges"

            regional_period_normals = {}
            for region, scope_ids in regional_scope_ids.items():
                if scope_ids and not is_custom_ranges:
                    regional_period_normals[region], _ = get_period_normal_map(
                        scope_ids, period_specs, scope_key=region
                    )

            # The comparison tables must use the same 1991-2020
            # station-network normal as Extremes / Records.  build_summary()
            # initializes pct_base from the legacy CDWR-style annual baseline,
            # so replace it here with the period-specific station normal for
            # every hydrological region.
            for region, normal_map in regional_period_normals.items():
                mask = summary["region"] == region
                summary.loc[mask, "pct_base"] = summary.loc[mask, "period_label"].map(
                    lambda label: (
                        summary.loc[mask & (summary["period_label"] == label), "avg_precip"].iloc[0]
                        / normal_map[label] * 100
                        if normal_map.get(label) not in (None, 0)
                        else float("nan")
                    )
                )

            statewide_period_normals = {}
            if (california_selected and not is_custom_ranges
                    and statewide_df is not None and not statewide_df.empty):
                statewide_period_normals, _ = get_period_normal_map(
                    tuple(statewide_ids),
                    period_specs,
                )

            regional_station_count = (
                df_res["station_id"].nunique() if not df_res.empty else 0
            )
            st.success(
                f"Analysis complete — {regional_station_count} stations "
                "have valid data in every selected period/range for the "
                "hydrological-region analysis."
            )

            st.header("Regional Comparison Summary Table")
            if not is_custom_ranges:
                st.caption(
                    "% Avg compares each period with its 1991–2020 station-network normal "
                    "for the same calendar span; Water Years use the full WY normal."
                )

            # California is a separate statewide scope and is always shown
            # first when selected. It does not consume stations from the
            # hydrological-region summaries below.
            if california_selected:
                ca_summary = (
                    build_statewide_summary(statewide_df)
                    if statewide_df is not None and not statewide_df.empty
                    else pd.DataFrame()
                )
                if not ca_summary.empty and statewide_period_normals:
                    ca_summary["pct_base"] = ca_summary["period_label"].map(
                        lambda label: (
                            ca_summary.loc[ca_summary["period_label"] == label, "avg_precip"].iloc[0]
                            / statewide_period_normals[label] * 100
                            if statewide_period_normals.get(label) not in (None, 0)
                            else float("nan")
                        )
                    )
                if ca_summary.empty:
                    st.subheader("California (0 stations)")
                    st.info("No valid station data for California.")
                else:
                    ca_station_count = int(statewide_df["station_id"].nunique())
                    st.subheader(f"California ({ca_station_count} stations)")
                    if is_custom_ranges:
                        ca_table = ca_summary[["period_label", "avg_precip"]].copy()
                        ca_table.columns = ["Period", "Avg Precip"]
                    else:
                        ca_table = ca_summary[
                            ["period_label", "avg_precip", "pct_base"]
                        ].copy()
                        ca_table.columns = ["Period", "Avg Precip", "% Avg"]
                    ca_table["Avg Precip"] = ca_table["Avg Precip"].map(
                        lambda x: f'{x:.2f}"'
                    )
                    if "% Avg" in ca_table.columns:
                        ca_table["% Avg"] = ca_table["% Avg"].map(
                            lambda x: f"{x:.1f}%"
                        )
                    _table(
                        ca_table,
                        use_container_width=True,
                        hide_index=True,
                        title="California precipitation")

            for region in hydrological_regions:
                region_data = (
                    summary[summary["region"] == region]
                    .sort_values("period_id")
                    .copy()
                )

                if region_data.empty:
                    st.subheader(f"{region} (0 stations)")
                    st.info("No valid station data for this region.")
                    continue

                if comparison_mode == "Distinct Custom Date Ranges":
                    st.subheader(region)
                    table = region_data[
                        ["period_label", "avg_precip", "station_count"]
                    ].copy()
                    table.columns = ["Period", "Avg Precip", "Stations"]
                else:
                    station_count = int(region_data["station_count"].iloc[0])
                    st.subheader(f"{region} ({station_count} stations)")

                    table = region_data[
                        ["period_label", "avg_precip", "pct_base"]
                    ].copy()
                    table.columns = ["Period", "Avg Precip", "% Avg"]
                table["Avg Precip"] = table["Avg Precip"].map(
                    lambda x: f'{x:.2f}"'
                )
                if "% Avg" in table.columns:
                    table["% Avg"] = table["% Avg"].map(
                        lambda x: f"{x:.1f}%"
                    )

                _table(
                    table,
                    use_container_width=True,
                    hide_index=True,
                    title="Precipitation by region")

            # ---------------------------------------------------------------
            # XMACIS-style daily precipitation / accumulation chart
            # ---------------------------------------------------------------

            st.header("Daily Precipitation & Accumulation")
            st.caption(
                "Every day uses the same stations as the comparison table. "
                "The daily value is the average across that fixed set, with a "
                "station that did not report counted as 0, so the cumulative line "
                "ends at the table's average total."
                "The Normal line uses the fixed full-scope 1991–2020 station-network daily average."
            )

            chart_regions = []
            if california_selected and statewide_df is not None and not statewide_df.empty:
                chart_regions.append((
                    "California",
                    tuple(statewide_df["station_id"].drop_duplicates().tolist()),
                    tuple(statewide_ids),
                ))

            for region in hydrological_regions:
                # Comparison lines remain apples-to-apples using stations valid
                # in every selected period; the normal line uses the fixed full
                # regional station network.
                region_ids = tuple(
                    df_res.loc[df_res["region"] == region, "station_id"]
                    .drop_duplicates()
                    .tolist()
                )
                if region_ids:
                    chart_regions.append((
                        region,
                        region_ids,
                        regional_scope_ids.get(region, region_ids),
                    ))

            for region, region_ids, normal_ids in chart_regions:
                st.subheader(region)
                daily_chart_df = query_daily_comparison_series(
                    region_ids, period_specs
                )
                render_xmacis_style_chart(
                    daily_chart_df,
                    region_ids,
                    f"{region} — Daily Precipitation Accumulation",
                    show_normal=not is_custom_ranges,
                    normal_station_ids=normal_ids,
                    scope_key=region,
                )

            # ---------------------------------------------------------------
            # Side-by-side regional matrix
            # ---------------------------------------------------------------

            if len(selected_regions) > 1:
                st.header("Side-by-Side Regional Precipitation Matrix (Inches)")

                matrix = summary.pivot(
                    index="region",
                    columns="period_label",
                    values="avg_precip",
                )

                # California is a separate statewide scope. Include it in the
                # matrix when selected, but do not calculate a second
                # "statewide average" from the hydrological regions.
                if california_selected and statewide_df is not None and not statewide_df.empty:
                    california_avg = statewide_df.groupby("period_label")[
                        "total_precip"
                    ].mean()
                    matrix.loc["California"] = california_avg

                # Keep California first when it is present.
                if "California" in matrix.index:
                    ordered = ["California"] + [
                        r for r in matrix.index if r != "California"
                    ]
                    matrix = matrix.reindex(ordered)

                _table(
                    matrix.round(2),
                    use_container_width=True,
                    title="Side-by-side matrix")

                pct_matrix = summary.pivot(
                    index="region",
                    columns="period_label",
                    values="pct_base",
                ) if not is_custom_ranges else None

                if (pct_matrix is not None and california_selected
                        and statewide_df is not None and not statewide_df.empty):
                    ca_avg = statewide_df.groupby("period_label")["total_precip"].mean()
                    pct_matrix.loc["California"] = pd.Series({
                        label: (
                            ca_avg[label] / statewide_period_normals[label] * 100
                            if statewide_period_normals.get(label) not in (None, 0)
                            else float("nan")
                        )
                        for label in ca_avg.index
                    })

                if pct_matrix is not None:
                    if "California" in pct_matrix.index:
                        ordered = ["California"] + [
                            r for r in pct_matrix.index if r != "California"
                        ]
                        pct_matrix = pct_matrix.reindex(ordered)

                    st.subheader("Side-by-Side % Avg Matrix")
                    _table(
                        pct_matrix.round(1),
                        use_container_width=True,
                        column_config={
                            col: st.column_config.NumberColumn(col, format="%.1f%%")
                            for col in pct_matrix.columns
                        },
                        title="Side-by-side % of average matrix")

            # ---------------------------------------------------------------
            # Detailed station breakdown
            # ---------------------------------------------------------------

            if show_detail:
                st.header("Detailed Station Breakdown")

                # California is a separate statewide scope, so when it is
                # selected by itself df_res can legitimately be empty. Use
                # the California query for the detail table in that case.
                # When hydrological regions are also selected, retain the
                # regional station table here to avoid duplicating the same
                # stations (California contains the regional stations).
                detail_source = df_res
                detail_region_override = {}
                if detail_source.empty and california_selected:
                    detail_source = statewide_df.copy() if statewide_df is not None else pd.DataFrame()
                    if not detail_source.empty:
                        detail_region_override = {
                            sid: "California"
                            for sid in detail_source["station_id"].drop_duplicates()
                        }

                if detail_source.empty:
                    st.info("No station-level data are available for the selected scope.")
                else:
                    detail = detail_source.pivot(
                        index="station_id",
                        columns="period_label",
                        values="total_precip",
                    )

                    detail["station_name"] = [
                        metadata.get(sid, {}).get("name", sid)
                        for sid in detail.index
                    ]
                    detail["region"] = [
                        detail_region_override.get(
                            sid, station_region_map.get(sid, "Unknown")
                        )
                        for sid in detail.index
                    ]

                    precip_cols = [
                        c for c in detail.columns
                        if c not in ["station_name", "region"]
                    ]
    
                    if precip_cols:
                        detail["avg_precip"] = detail[precip_cols].mean(axis=1)
                        detail = detail.sort_values("avg_precip", ascending=False)
                        detail = detail.drop(columns=["avg_precip"])
    
                    display = detail[
                        ["station_name", "region"] + precip_cols
                    ].copy()
    
                    if comparison_mode != "Distinct Custom Date Ranges":
                        display = display.dropna(subset=precip_cols).copy()
    
                    # Human-friendly headers matching the CLI's intent:
                    # seasonal/custom periods use the year(s) or compact dates;
                    # WY columns use the ending-year identifier.
                    rename_map = {}
                    for col in precip_cols:
                        s = str(col)
                        import re
                        years_found = re.findall(r"\d{4}", s)
    
                        if comparison_mode == "Full Water Years":
                            if len(years_found) >= 2:
                                rename_map[col] = years_found[-1]
                            elif years_found:
                                rename_map[col] = years_found[0]
                            else:
                                rename_map[col] = s
                        elif comparison_mode == "Recurring Seasonal Stretch":
                            if years_found:
                                rename_map[col] = years_found[-1]
                            else:
                                rename_map[col] = s
                        else:
                            rename_map[col] = s
    
                    display = display.rename(columns=rename_map)
    
                    numeric_period_cols = [
                        rename_map.get(c, c) for c in precip_cols
                    ]
                    for col in numeric_period_cols:
                        if col in display.columns:
                            display[col] = display[col].round(2)
    
                    if comparison_mode == "Distinct Custom Date Ranges":
                        st.caption(
                            f"{len(display)} stations with observations in at least one "
                            "selected range, sorted by average precipitation. Missing "
                            "station-period observations are shown as blank."
                        )
                    else:
                        st.caption(
                            f"All {len(display)} stations with valid data in every "
                            f"selected period, sorted by average precipitation."
                        )
    
                    _table(
                        display.reset_index(drop=True),
                        use_container_width=True,
                        hide_index=True,
                        title="Station breakdown")
    
                    csv = display.to_csv(index=False)
                    table_image.download_button(
                        st,
                        "📥 Download Station Breakdown (CSV)",
                        data=csv,
                        file_name="california_comparison_station_breakdown.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )


        except FileNotFoundError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Analysis error: {exc}")
            with st.expander("Technical error details"):
                st.exception(exc)

# ---------------------------------------------------------------------------
# Extremes / Records
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Medium-Range Forecast (WeatherNext 2 via Open-Meteo)
# ---------------------------------------------------------------------------

elif analysis_mode == "Medium-Range Forecast":

    try:
        import forecast
    except ImportError:
        st.error("forecast.py is missing from the app folder.")
        st.stop()

    import plume
    if not hasattr(forecast, "region_plume"):       # an older copy still loaded from before an update
        import importlib
        forecast = importlib.reload(forecast)

    # The local date is part of the cache key, so a new forecast day triggers a
    # fresh fetch and the chart's date range moves forward.
    # FORECAST_CACHE_VERSION changes whenever the fetch logic changes, so results
    # cached by an older version of forecast.py are not reused from disk.
    FORECAST_CACHE_VERSION = "cube-v2"
    forecast_day_key = (
        FORECAST_CACHE_VERSION + "|"
        + pd.Timestamp.now(tz="America/Los_Angeles").strftime("%Y-%m-%d")
    )

    # ======================================================================
    # TEXT SIZES for the forecast charts. Edit these numbers (points).
    # ======================================================================
    FONT_MEMBER_CELLS = 9       # numbers inside the member matrix cells
    FONT_MEMBER_LABELS = 9      # row labels: CONT, M01, M02, ...
    FONT_MEAN_CELLS = 24        # numbers inside the MEAN / BLEND boxes
    FONT_DATE_LABELS = 14       # date labels across the top of the member matrices
    FONT_COLORBAR = 16           # numbers on the color bar beside the member matrix
    FONT_DAILY_MATRIX = 24      # text in the daily precipitation matrix
    FONT_CUMULATIVE_CHART = 12  # text on the cumulative line chart
    # ======================================================================

    # Phone-friendly layout: smaller margins, legend under the line chart, no
    # numbers or colorbar on the member matrices. Streamlit cannot tell the
    # screen width, so this is a switch the viewer turns on.
    _tcol, _bcol = st.columns([3, 1])
    with _tcol:
        PHONE_VIEW = st.toggle(
            "Phone-friendly charts",
            value=looks_like_phone(),
            key="fc_phone_view",
            help="Compact layout for narrow screens, switched on automatically on "
                 "phones. Tap a cell in the member matrices to see its value.",
        )
    with _bcol:
        FC_REFRESH = forecast_refresh_button("fc_update_btn")
    forecast_day_key = f"{forecast_day_key}|r{FC_REFRESH}"

    def member_plume_fig(members, means, title=None):
        return forecast.fig_member_plume(
            members, means,
            member_font=FONT_MEMBER_CELLS, mean_font=FONT_MEAN_CELLS,
            label_font=FONT_MEMBER_LABELS, date_font=FONT_DATE_LABELS,
            colorbar_font=FONT_COLORBAR, compact=PHONE_VIEW, title=title,
        )

    def cumulative_fig(summary, mean_label="Mean", what="precipitation"):
        return forecast.fig_cumulative(summary, mean_label=mean_label,
                                       font_size=FONT_CUMULATIVE_CHART,
                                       compact=PHONE_VIEW, what=what)

    def graph_choice(key, models):
        """(show the plume?, model or 'Blend') for the graph at the top."""
        g1, g2 = st.columns(2)
        plume_on = g1.radio("Graph", ["Mean and range", "Member plume"], horizontal=True, key=f"{key}_graph",
                            help="Member plume draws every ensemble member. Hover or tap a line to see its "
                                 "total.") == "Member plume"
        which = g2.radio("Members from", models, horizontal=True, key=f"{key}_from") if plume_on else None
        return plume_on, which

    def show_plume(place, which, steps, ends, what="precipitation"):
        """steps {model: frame} and ends {model: last data hour} for the models to draw."""
        n = sum(df.shape[1] for df in steps.values())
        runs = ", ".join(f"{m} {inferred_init(ends[m])}" for m in steps if ends.get(m) is not None)
        name = "blend" if which == "Blend" else which
        plume.show(st, steps, f"{place}: total {what}, {name}, {n} members (in)",
                   note=f"Runs: {runs}" if runs else "", what=what, phone=PHONE_VIEW)

    def daily_matrix_fig(matrix, use_chance, threshold_in):
        return forecast.fig_daily_matrix(matrix, use_chance, threshold_in,
                                         font_size=FONT_DAILY_MATRIX,
                                         compact=PHONE_VIEW)

    def inferred_init(end_local):
        """Model run time (UTC), worked back 360 hours from the last data hour.

        The API does not report the run time. All three models run 15 days
        (360 h) from their 00z and 12z runs, so end time minus 360 h gives it.
        """
        end_utc = (pd.Timestamp(end_local)
                   .tz_localize("America/Los_Angeles", ambiguous=True,
                                nonexistent="shift_forward")
                   .tz_convert("UTC"))
        init = end_utc - pd.Timedelta(hours=360)
        return f"{init:%b} {init.day} {init:%H}z"

    def run_label(df):
        """' · init Nov 12 00z' for a model's daily frame, or '' if unknown."""
        end = df.attrs.get("data_end")
        return f" · init {inferred_init(end)}" if end is not None else ""

    def show_forecast_table(summary):
        table = summary.copy()
        table["date"] = table["date"].dt.strftime("%a %b %d")
        table = table.rename(columns={
            "date": "Day", "mean": "Cumulative mean (in)", "p10": "Cumulative 10th pct (in)",
            "median": "Cumulative median (in)", "p90": "Cumulative 90th pct (in)",
        })
        _table(table.round(2), use_container_width=True, hide_index=True, title="Forecast cumulative precipitation")

    def daily_matrix_controls(key, snow=False):
        word = "snow" if snow else "rain"
        mcol1, mcol2 = st.columns(2)
        metric = mcol1.radio(
            "Daily matrix shows",
            [f"Chance of {word}", "Median daily total"],
            horizontal=True,
            key=f"fc_matrix_metric_{key}{'_snow' if snow else ''}",
        )
        threshold = mcol2.selectbox(
            f"{word.capitalize()} threshold (in/day)",
            [0.1, 0.5, 1.0, 2.0, 4.0, 8.0] if snow else [0.01, 0.10, 0.25, 0.50, 1.00],
            index=1 if snow else 1,
            disabled=(metric != f"Chance of {word}"),
            key=f"fc_matrix_threshold_{key}{'_snow' if snow else ''}",
            help=f"A member counts as '{word}' when the day's total is at or above this amount.",
        )
        return metric == f"Chance of {word}", threshold

    def trend_section(trend_data, models, first_day, key, history_note=None):
        """Forecast trend: each run's total over a window, run by run, for the given models
        (more than one: the blend line too)."""
        window_kind = st.radio(
            "Window", ["Each run's own days", "Same dates for every run", "Pick dates (a storm)"],
            horizontal=True, key=f"{key}_window",
            help="Pick dates: total only the days you choose, for example one storm, as forecast by "
                 "every run that covers them.",
        )
        rolling = window_kind.startswith("Each")
        first_day = pd.Timestamp(first_day).normalize()
        if window_kind.startswith("Pick"):
            days = [first_day + pd.Timedelta(days=i) for i in range(15)]
            d0, d1 = st.select_slider(
                "Days to total", options=days, value=(days[0], days[2]),
                format_func=lambda d: f"{d:%a %b} {d.day}", key=f"{key}_pick",
            )
            window_start, window_end = d0, d1
            n_days = int((d1 - d0).days) + 1
            span = f"{d0:%b} {d0.day}-{d1.day if d1.month == d0.month else d1.strftime('%b ') + str(d1.day)}"
        else:
            n_days = st.slider("Total over (days)", 1, 15, 7, key=f"{key}_span")
            span = f"Next {n_days} day{'s' if n_days > 1 else ''}"
            window_start = first_day
            window_end = window_start + pd.Timedelta(days=n_days - 1)
        series = forecast.trend_series(trend_data, window_start, n_days, rolling=rolling, models=models)
        if all(df.empty for df in series["models"].values()):
            st.info("No saved run covers this whole window yet.")
            return
        blend_txt = "; the blend uses each model's newest run at that time" if len(models) > 1 else ""
        if rolling:
            st.caption(
                f"Total precipitation over each run's own first {n_days} day{'s' if n_days > 1 else ''} "
                f"(from its first complete Pacific-time day). Each point is one model run{blend_txt}. "
                "The window moves forward a few hours with each run, so part of a change can come "
                "from the days that entered or left it."
            )
        else:
            st.caption(
                f"Total precipitation for {window_start.strftime('%b %d')} to "
                f"{window_end.strftime('%b %d')} as forecast by each run. Each point is one model "
                f"run{blend_txt}. A run only appears if it covers the whole window."
            )
        _plot(forecast.fig_trend(series, span, font_size=FONT_CUMULATIVE_CHART, compact=PHONE_VIEW),
              use_container_width=True)
        tsum = forecast.trend_summary(series)
        tshow = tsum.copy()
        tshow["Total (in)"] = tshow["Total (in)"].map(lambda v: f"{v:.2f}")
        for col in ("vs previous run", "vs ~24 h earlier", "vs oldest kept"):
            tshow[col] = tshow[col].map(lambda v: "–" if pd.isna(v) else f"{v:+.2f}")
        _table(tshow, use_container_width=True, hide_index=True, title="Forecast trend by model run")
        saved_runs = sum(len(trend_data.get("runs", {}).get(m, [])) for m in models)
        shown_runs = sum(len(df) for df in series["models"].values())
        if shown_runs < saved_runs:
            st.caption(
                f"{shown_runs} of {saved_runs} saved runs reach the end of this window. Each run "
                "stops 15 days after it starts, so older runs fall short of the later days, and the "
                "longer the window the fewer older runs qualify."
            )
        st.caption(history_note or (
            "Changes are in inches: positive means the latest run is wetter. History keeps the "
            "last 12 runs for WN2 and AIFS-ENS and the last 6 for EPS (00z and 12z only), so each "
            "model covers about three days. Runs fill in from when saving began, so some lines "
            "start short."
        ))

    if forecast_mode == "Regional (WN2)":

        st.header("Medium-Range Forecast (WeatherNext 2)")
        st.caption(
            "64-member ensemble, 15 days, averaged over the grid cells inside each "
            "selected hydrological region. The line shows cumulative precipitation "
            "from the forecast start, in inches. The shaded band is the 10th to 90th "
            "percentile of the cumulative totals across members."
        )

        grid_step = st.selectbox(
            "Grid spacing (degrees)",
            [0.5, 0.25],
            index=0,
            help="0.5 uses about a quarter of the grid points of 0.25 and is the "
                 "default because the API counts each location toward your quota.",
        )

        @st.cache_data(ttl=6 * 3600, show_spinner="Fetching WeatherNext 2 ensemble...")
        def cached_member_means(points, forecast_days, day_key):
            # Request one extra day, because the API leaves the last day empty.
            # member_region_means keeps the first forecast_days days with data.
            raw = forecast.fetch_daily_precip(list(points), forecast_days=forecast_days + 1)
            fetched_at = pd.Timestamp.now(tz="UTC")
            daily = forecast.member_region_means(raw, max_days=forecast_days)
            # Last hour with data (local time), used to work out the model run.
            daily.attrs["data_end"] = raw.dropna(subset=["precip_mm"])["time"].max()
            daily.attrs["source"] = raw.attrs.get("source", "Open-Meteo")
            return daily, fetched_at, plume.steps(raw, daily)

        @st.cache_data(ttl=6 * 3600, show_spinner="Averaging the members over the region...", max_entries=40)
        def cached_region_plume(points, model, day_key):
            return forecast.region_plume(list(points), model)

        # TEMPORARY: California forecast is paused to avoid spending API quota
        # until the WeatherNext data arrives. Remove this set to re-enable it.
        FORECAST_PAUSED_REGIONS = {"California"}

        for region_name in selected_regions:
            if region_name in FORECAST_PAUSED_REGIONS:
                st.info(f"{region_name} forecast is paused until the WeatherNext data is available.")
                continue
            polygon = regions[region_name]["polygon"]
            points = forecast.grid_points(
                polygon, engine.point_in_polygon, step=grid_step
            )
            if not points:
                st.warning(f"No grid points fall inside {region_name} at this spacing.")
                continue

            try:
                per_member, fetched_at, wn2_steps = cached_member_means(
                    tuple(points), 15, forecast_day_key
                )
            except Exception as exc:
                st.error(f"{region_name}: forecast request failed: {exc}")
                continue

            summary = forecast.cumulative_summary(per_member)

            st.subheader(region_name)
            first_day = per_member["date"].min().strftime("%b %d")
            last_day = per_member["date"].max().strftime("%b %d")
            data_end = per_member.attrs.get("data_end")
            run_text = f" (init {inferred_init(data_end)})" if data_end is not None else ""
            st.caption(
                f"Source: {per_member.attrs.get('source', 'Open-Meteo')}, WeatherNext 2 ensemble · "
                f"{len(points)} grid points · {per_member['member'].nunique()} members · "
                f"Complete days available: {first_day} to {last_day}{run_text} · "
                f"Retrieved {fetched_at.strftime('%b %d, %Y %H:%M')} UTC"
            )

            plume_on, which = graph_choice(f"fc_top_{region_name}", ["WN2", "EPS", "AIFS-ENS", "Blend"])
            if not plume_on:
                _plot(cumulative_fig(summary), use_container_width=True)
            else:
                rsteps, rends, missing = {}, {}, []
                for m in (["WN2", "EPS", "AIFS-ENS"] if which == "Blend" else [which]):
                    if m == "WN2":
                        rsteps[m], rends[m] = wn2_steps, data_end
                        continue
                    try:
                        rsteps[m], rends[m] = cached_region_plume(tuple(points), m, forecast_day_key)
                    except Exception as exc:  # noqa: BLE001
                        missing.append(f"{m} ({exc})")
                if missing:
                    st.warning(f"Unavailable right now: {', '.join(missing)}."
                               + (" The blend uses the remaining models." if which == "Blend" and rsteps else ""))
                if rsteps:
                    show_plume(region_name, which, rsteps, rends)
                if which != "WN2":
                    st.caption("The table and everything below it are still WN2 only."
                               + (" Each model counts equally in the blend." if which == "Blend" else ""))
            show_forecast_table(summary)

            # Daily precipitation matrix for this region (chance of rain or median).
            st.markdown("**Daily precipitation matrix**")
            use_chance, threshold_in = daily_matrix_controls(region_name)
            matrix = forecast.daily_matrix(
                {region_name: per_member},
                metric="chance" if use_chance else "median",
                threshold_in=threshold_in,
            )
            _plot(
                daily_matrix_fig(matrix, use_chance, threshold_in),
                use_container_width=True,
            )
            st.caption(
                "Uses the 64 WeatherNext 2 members. Values describe the region-wide "
                "average for the day, so a cell can read low even when a single "
                "location in the region gets rain."
            )

            # Member-by-day plume matrix: x = day, y = member, MEAN panel at the bottom.
            st.markdown("**Member matrix**")
            mm_mode = st.radio(
                "Matrix values",
                ["Cumulative", "Daily"],
                horizontal=True,
                key=f"fc_member_mode_{region_name}",
            )
            mm = forecast.member_matrix(per_member, cumulative=(mm_mode == "Cumulative"))
            members_only = mm.iloc[:-1].copy()
            members_only.index = ["CONT" if i == "Control" else i for i in members_only.index]
            mean_row = mm.loc[["Mean"]].rename(index={"Mean": "MEAN"})
            _plot(member_plume_fig(
                members_only, mean_row,
                title=(f"{region_name}: WN2 ({per_member['member'].nunique()} members"
                       f"{run_label(per_member)}), {mm_mode.lower()} precipitation (in)")),
                use_container_width=True)
            st.caption(
                mm_mode
                + " region-average precipitation in inches for each of the 64 members "
                "(CONT is the control run). The MEAN row averages the members."
            )
            table_image.download_button(
                st,
                "Download member matrix as CSV",
                mm.rename(columns=lambda d: d.strftime("%Y-%m-%d")).to_csv(index_label="Member"),
                file_name=f"wn2_members_{region_name.replace(' ', '_')}_{mm_mode.lower()}.csv",
                mime="text/csv",
                key=f"fc_member_csv_{region_name}",
            )

            st.markdown("**Forecast trend**")

            @st.cache_data(ttl=300, show_spinner=False)
            def cached_region_trend(name, refresh):
                return forecast.load_region_trend(name)

            try:
                rtrend = cached_region_trend(region_name, FC_REFRESH)
            except Exception as exc:  # noqa: BLE001
                rtrend = None
                st.warning(f"Run history could not be loaded: {exc}")
            if not rtrend or not rtrend.get("runs", {}).get("WN2"):
                st.info(f"No WN2 run history has been saved for {region_name} yet. The forecast job "
                        "saves one with each new run once its latest version is deployed.")
            else:
                trend_section(rtrend, ["WN2"], per_member["date"].min(), f"fc_rtrend_{region_name}",
                              history_note=(
                                  "Region average over the WN2 grid cells inside the region. Changes are "
                                  "in inches: positive means the latest run is wetter. History keeps the "
                                  "last 12 WN2 runs (about three days)."))

        st.caption(
            "Skill declines with lead time. Treat later days as a range of possibilities, "
            "not a single expected total. Data: Open-Meteo, Google WeatherNext 2."
        )

    else:
        # ------------------------------------------------------------------
        # Single-point model blend: WN2 + ECMWF EPS + AIFS-ENS, equal weight
        # per model. The single-run AIFS is not used.
        # ------------------------------------------------------------------
        st.header("Single-Point Forecast (Model Blend)")
        st.caption(
            "Blend of three ensembles at one location: Google WeatherNext 2 (64 members), "
            "ECMWF EPS and ECMWF AIFS-ENS. Each model counts equally in the blend, "
            "whatever its member count. Totals are accumulated per member first, then "
            "averaged; the band is the weighted 10th to 90th percentile."
        )

        choices = list(FORECAST_PRESETS) + ["Custom lat/lon"]
        pc1, pc2, pc3 = st.columns([2, 1, 1])
        choice = pc1.selectbox("Location", choices, index=choices.index("Sacramento"), key="sp_location")
        if choice == "Custom lat/lon":
            lat = pc2.number_input("Latitude", min_value=32.0, max_value=42.5,
                                   value=38.58, step=0.01, format="%.2f", key="sp_lat")
            lon = pc3.number_input("Longitude", min_value=-125.0, max_value=-114.0,
                                   value=-121.49, step=0.01, format="%.2f", key="sp_lon")
        else:
            lat, lon = FORECAST_PRESETS[choice]
            pc2.text_input("Latitude", f"{lat:.2f}", disabled=True)
            pc3.text_input("Longitude", f"{lon:.2f}", disabled=True)
        point_name = choice if choice != "Custom lat/lon" else f"{lat:.2f}, {lon:.2f}"

        sp_var = st.radio("Show", ["Precipitation", "Snowfall"], horizontal=True, key="sp_var")
        sp_snow = sp_var == "Snowfall"
        sp_what = "snowfall" if sp_snow else "precipitation"
        if sp_snow:
            st.info(
                "Snowfall comes from Open-Meteo for all three models. It is derived from each "
                "model's precipitation and temperature, with temperature adjusted to the "
                "point's own elevation, and uses a fixed snow-to-liquid ratio of about 7 to 1. "
                "Cold, dry Sierra snow can run 10 to 15 to 1, so cold storms can be "
                "underestimated and warm ones overestimated. Run history is not available "
                "for snowfall."
            )

        @st.cache_data(ttl=6 * 3600, show_spinner="Fetching WeatherNext 2, EPS and AIFS-ENS...")
        def cached_point_blend(lat, lon, day_key, variable):
            steps = {}
            per_model, errors = forecast.fetch_point_blend(lat, lon, forecast_days=15,
                                                           variable=variable, steps=steps)
            return per_model, errors, pd.Timestamp.now(tz="UTC"), steps

        try:
            per_model, model_errors, fetched_at, point_steps = cached_point_blend(
                round(float(lat), 2), round(float(lon), 2), forecast_day_key,
                "snowfall" if sp_snow else "precipitation",
            )
        except Exception as exc:
            st.error(f"Forecast request failed: {exc}")
            st.stop()

        for name, msg in model_errors.items():
            st.warning(f"{name} unavailable ({msg}). The blend uses the remaining models.")
        if not per_model:
            st.error("No model returned data for this point. Try again in a few minutes.")
            st.stop()

        blend = forecast.blend_members(per_model)
        summary = forecast.blend_cumulative_summary(blend)
        member_counts = ", ".join(
            f"{n} ({df['member'].nunique()} members)" for n, df in per_model.items()
        )

        # Last complete Pacific-time day each model returned. The blend only keeps
        # days that every model has, so the shortest model sets its length.
        model_last_day = {n: df["date"].max() for n, df in per_model.items()}
        coverage_text = ", ".join(
            f"{n} to {d.strftime('%b %d')}"
            + (f" (init {inferred_init(df.attrs['data_end'])})"
               if df.attrs.get("data_end") is not None else "")
            for (n, d), df in zip(model_last_day.items(), per_model.values())
        )

        st.subheader(point_name)
        st.caption(
            f"Source: {', '.join(n + ' ' + df.attrs.get('source', 'Open-Meteo').replace(' (direct)', '').replace('Google WeatherNext 2', 'Google').replace('ECMWF open data', 'ECMWF') for n, df in per_model.items())} · {member_counts} · "
            f"Forecast covers {blend['date'].min().strftime('%b %d, %Y')} to "
            f"{blend['date'].max().strftime('%b %d, %Y')} "
            f"({blend['date'].nunique()} days) · "
            f"Complete days available: {coverage_text} · "
            f"Retrieved {fetched_at.strftime('%b %d, %Y %H:%M')} UTC"
        )
        if blend["date"].max() < max(model_last_day.values()):
            limiting = [n for n, d in model_last_day.items() if d == blend["date"].max()]
            st.info(
                f"The blend ends {blend['date'].max().strftime('%b %d')} because "
                f"{', '.join(limiting)} has no complete Pacific-time day after that "
                "yet. The model matrices below still show the later days for models "
                "that have them; those days are not part of the blend."
            )

        plume_on, which = graph_choice("fc_top_point", ["Blend", *per_model])
        if plume_on:
            chosen = list(per_model) if which == "Blend" else [which]
            show_plume(point_name, which, {m: point_steps[m] for m in chosen},
                       {m: per_model[m].attrs.get("data_end") for m in chosen}, sp_what)
            if which != "Blend":
                st.caption("The table and daily matrix below are still the blend.")
        else:
            _plot(cumulative_fig(summary, mean_label="Blend mean", what=sp_what),
                  use_container_width=True)
        show_forecast_table(summary)

        st.markdown(f"**Daily {sp_what} matrix**")
        use_chance, threshold_in = daily_matrix_controls("point", snow=sp_snow)
        matrix = forecast.blend_daily_matrix(
            blend,
            metric="chance" if use_chance else "median",
            threshold_in=threshold_in,
        ).loc[["Blend"]]
        _plot(daily_matrix_fig(matrix, use_chance, threshold_in),
                        use_container_width=True)
        st.caption(
            "Blend weights each model equally. Each model is read at its nearest "
            "0.25° grid cell, so a point in the mountains reflects the cell average "
            "rather than the exact spot."
            + (" Snowfall temperatures are adjusted to the point's elevation." if sp_snow else "")
        )

        st.markdown("**Member matrix**")
        mm_mode = st.radio(
            "Matrix values",
            ["Cumulative", "Daily"],
            horizontal=True,
            key="fc_member_mode_point",
        )
        # Each model's matrix uses all of its own days, so a model with later days
        # than the blend shows them; the blend mean stays on the shared days.
        blend_mean, by_model = forecast.blend_member_matrix(
            blend, cumulative=(mm_mode == "Cumulative"), per_model=per_model
        )

        _plot(
            forecast.fig_mean_strip(
                blend_mean, mean_font=FONT_MEAN_CELLS, label_font=FONT_MEMBER_LABELS,
                date_font=FONT_DATE_LABELS, colorbar_font=FONT_COLORBAR,
                compact=PHONE_VIEW,
                title=f"{point_name}: blend mean, {mm_mode.lower()} {sp_what} (in)",
            ),
            use_container_width=True,
        )
        for model_name, (m_members, m_mean) in by_model.items():
            _plot(member_plume_fig(
                m_members, m_mean,
                title=(f"{point_name}: {model_name} ({len(m_members)} members"
                       f"{run_label(per_model[model_name])}), {mm_mode.lower()} {sp_what} (in)")),
                use_container_width=True)

        st.caption(
            mm_mode + f" {sp_what} in inches for every member of each model "
            "(CONT is each model's control run). MEAN under each matrix is that "
            "model's own mean; the Blend mean at the top is the equal-weight "
            "average of the three model means over the days all models have. "
            "Blank cells are days a model has no data for."
        )
        csv_frames = [blend_mean.rename(index={"BLEND": "BLEND MEAN"})]
        for model_name, (m_members, m_mean) in by_model.items():
            csv_frames.append(m_members.rename(index=lambda i, n=model_name: f"{n} {i}"))
            csv_frames.append(m_mean.rename(index=lambda i, n=model_name: f"{n} {i}"))
        csv_df = pd.concat(csv_frames)
        table_image.download_button(
            st,
            "Download member matrix as CSV",
            csv_df.rename(columns=lambda d: d.strftime("%Y-%m-%d")).to_csv(index_label="Member"),
            file_name=f"blend_members_{sp_what}_{point_name.replace(' ', '_').replace(',', '')}_{mm_mode.lower()}.csv",
            mime="text/csv",
            key="fc_member_csv_point",
        )

        if not sp_snow:
            # ------------------------------------------------------------------
            # Forecast trend: this location's total for a fixed window, run by run.
            # ------------------------------------------------------------------
            st.subheader("Forecast trend")

            @st.cache_data(ttl=300, show_spinner=False)
            def cached_trend(name, refresh):
                return forecast.load_trend(name)

            trend_data = None
            if choice != "Custom lat/lon":
                try:
                    trend_data = cached_trend(choice, FC_REFRESH)
                except Exception as exc:  # noqa: BLE001
                    st.warning(f"Run history could not be loaded: {exc}")
            if choice == "Custom lat/lon":
                st.info("Run history is saved for the preset cities only. Pick a preset "
                        "to see how its forecast has changed from run to run.")
            elif trend_data is None:
                st.info(f"No run history has been saved for {choice} yet.")
            else:
                trend_section(trend_data, forecast.TREND_MODELS, blend["date"].min(), "fc_trend")

        st.subheader("California map, blend mean")

        @st.cache_data(ttl=1800, show_spinner=False)
        def cached_blend_days(refresh):
            return forecast.common_blend_days()

        @st.cache_data(ttl=1800, show_spinner="Averaging the models over California...", max_entries=12)
        def cached_blend_grid(d0, d1, refresh):
            return forecast.blend_mean_grid(d0, d1)

        try:
            map_days = cached_blend_days(FC_REFRESH)
        except Exception as exc:  # noqa: BLE001
            map_days = []
            st.warning(f"The model runs could not be loaded for the map: {exc}")
        if not map_days:
            st.info("No published model run covers a full day right now.")
        else:
            md0, md1 = st.select_slider(
                "Days to total", options=map_days, value=(map_days[0], map_days[min(6, len(map_days) - 1)]),
                format_func=lambda d: f"{d:%a %b} {d.day}", key="fc_map_days",
            )
            try:
                glat, glon, gtot, used = cached_blend_grid(md0, md1, FC_REFRESH)
            except Exception as exc:  # noqa: BLE001
                st.info(f"No model run covers those days ({exc}).")
            else:
                import filled_map
                import numpy as np
                la2, lo2 = np.meshgrid(glat, glon, indexing="ij")
                span_txt = (f"{md0:%b} {md0.day}" if md0 == md1 else
                            f"{md0:%b} {md0.day}-{md1.day if md1.month == md0.month else md1.strftime('%b ') + str(md1.day)}")
                runs_txt = ", ".join(f"{m} {pd.Timestamp(t):%b %d %Hz}" for m, t in used.items())
                filled_map.show(
                    st, la2.ravel(), lo2.ravel(), gtot.ravel(),
                    f"Forecast precipitation, {span_txt}",
                    f"Blend mean of {len(used)} model{'s' if len(used) > 1 else ''} (equal weight per model), "
                    f"Pacific days · {runs_txt}",
                    kind="inches", phone=PHONE_VIEW, key="fc_blend_map",
                    file_name=f"blend_mean_{md0:%Y%m%d}_{md1:%Y%m%d}.png",
                    footer="0.25° model grids, interpolated · caclimateanalysis.streamlit.app",
                    highlight=(),
                )
                st.caption("The mean of the ensemble members, so it smooths out where any one storm track "
                           "goes: individual members can be much wetter or drier. Model cells are about "
                           "25 km across, too coarse for local terrain effects. City labels read the map at "
                           "that spot.")

        st.caption(
            "Skill declines with lead time. Treat later days as a range of possibilities, "
            "not a single expected total. Data: Google WeatherNext 2 and ECMWF open data, "
            "with Open-Meteo as backup."
        )

elif analysis_mode == "Seasonal Forecast":

    try:
        import forecast
    except ImportError:
        st.error("forecast.py is missing from the app folder.")
        st.stop()
    if not hasattr(forecast, "fetch_ec46"):
        st.error("forecast.py is out of date. Replace it with the new version and reboot the app.")
        st.stop()

    st.header("Seasonal Forecast (ECMWF EC46 and SEAS5)")
    st.caption(
        "Extended-range outlooks averaged over the grid cells inside each selected "
        "hydrological region. The model grid is about 36 km and the output is not "
        "bias-corrected, so use these for the regional pattern (wetter or drier than "
        "normal), not for a single location. Normal is the model's own climatology "
        "for the same weeks or months."
    )
    _stcol, _sbcol = st.columns([3, 1])
    with _stcol:
        seas_phone = st.toggle("Phone-friendly charts", key="seas_phone_view", value=False)
    with _sbcol:
        _seas_refresh = forecast_refresh_button("seas_update_btn")
    seas_step = st.selectbox(
        "Grid spacing (degrees)", [0.5, 0.25], index=0, key="seas_step",
        help="0.5 degrees is about the model's own resolution and uses the least API quota.",
    )

    try:
        import longrange_maps
        longrange_maps.show(seas_phone)
    except Exception as exc:  # noqa: BLE001 - the maps must never break the regional forecasts
        st.warning(f"The long-range maps failed to draw ({type(exc).__name__}: {exc}).")
    st.subheader("Regional forecasts")

    seas_day_key = (pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
                    + f"|{pd.Timestamp.now(tz='UTC').hour // 6}|r{_seas_refresh}")

    @st.cache_data(ttl=6 * 3600, show_spinner="Fetching EC46 ensemble...")
    def cached_ec46(points, day_key):
        res = forecast.fetch_ec46(list(points))
        return res["weeks"], pd.Timestamp.now(tz="UTC")

    @st.cache_data(ttl=12 * 3600, show_spinner="Fetching SEAS5...")
    def cached_seas5(points, day_key):
        return forecast.fetch_seas5(list(points)), pd.Timestamp.now(tz="UTC")

    for region_name in selected_regions:
        if region_name == "California":
            st.info("California is skipped here to save API quota. Pick individual regions.")
            continue
        polygon = regions[region_name]["polygon"]
        points = forecast.grid_points(polygon, engine.point_in_polygon, step=seas_step)
        if not points:
            st.warning(f"No grid points fall inside {region_name} at this spacing.")
            continue

        st.subheader(region_name)
        tab_ec, tab_s5 = st.tabs(["EC46 · next 6 weeks", "SEAS5 · next 6 months"])

        with tab_ec:
            try:
                weeks, got = cached_ec46(tuple(points), seas_day_key)
            except Exception as exc:
                st.error(f"{region_name}: EC46 request failed: {exc}")
            else:
                if weeks.empty:
                    st.warning("No complete weeks returned.")
                else:
                    st.caption(
                        f"EC46 · 51 members · {len(points)} grid points · complete "
                        f"Monday–Sunday weeks (UTC) · retrieved {got:%b %d %H:%M} UTC. "
                        "Bars show the member mean and the 10th–90th percentile range; "
                        "chance is the share of members above normal."
                    )
                    _plot(forecast.fig_ec46(weeks, compact=seas_phone),
                                    use_container_width=True)
                    tbl = pd.DataFrame({
                        "Week of": [f"{d:%b %d}" for d in weeks.index],
                        "Mean (in)": weeks["mean_in"].round(2).values,
                        "10th (in)": weeks["p10_in"].round(2).values,
                        "90th (in)": weeks["p90_in"].round(2).values,
                        "Normal (in)": weeks["clim_in"].round(2).values,
                        "Anomaly (in)": [f"{v:+.2f}" for v in weeks["anom_mean_in"]],
                        "Chance wetter": [f"{v:.0f}%" for v in weeks["chance_wetter"]],
                        "Open-Meteo weekly mean (in)": weeks["api_mean_in"].round(2).values,
                    })
                    _table(tbl, use_container_width=True, hide_index=True, title="EC46 weekly forecast")
                    st.caption(
                        "Totals are built from the 51 members' daily values. Rain is "
                        "skewed, so the mean anomaly can be positive while fewer than "
                        "half of members beat normal (a few very wet members pull the "
                        "mean up). The last column is Open-Meteo's own weekly mean, "
                        "which can run a few hundredths to a few tenths of an inch higher."
                    )

        with tab_s5:
            try:
                months, got5 = cached_seas5(tuple(points), seas_day_key)
            except Exception as exc:
                st.error(f"{region_name}: SEAS5 request failed: {exc}")
            else:
                if months.empty:
                    st.warning("No monthly data returned.")
                else:
                    st.caption(
                        f"SEAS5 · ensemble mean · {len(points)} grid points · "
                        f"retrieved {got5:%b %d %H:%M} UTC. Open-Meteo gives only the "
                        "ensemble mean for months, so there is no chance-of-wetter figure. "
                        "Skill beyond the first month is low; treat it as a tilt in the odds."
                    )
                    _plot(forecast.fig_seas5(months, compact=seas_phone),
                                    use_container_width=True)
                    t5 = pd.DataFrame({
                        "Month": [f"{d:%b %Y}" for d in months.index],
                        "Mean (in)": months["mean_in"].round(2).values,
                        "Normal (in)": months["clim_in"].round(2).values,
                        "Anomaly (in)": [f"{v:+.2f}" for v in months["anom_in"]],
                        "% of normal": [f"{v:.0f}%" for v in months["mean_in"] / months["clim_in"] * 100],
                    })
                    _table(t5, use_container_width=True, hide_index=True, title="SEAS5 monthly forecast")

elif analysis_mode == "Short-Range Forecast":

    try:
        import forecast
    except ImportError:
        st.error("forecast.py is missing from the app folder.")
        st.stop()
    if not hasattr(forecast, "refs_point"):
        st.error("forecast.py is out of date. Replace it with the new version and reboot the app.")
        st.stop()

    st.header("Short-Range Forecast (NOAA RRFS and REFS)")
    st.caption(
        "NOAA's 3 km Rapid Refresh Forecast System for the next 60 hours: the five RRFS "
        "ensemble members, the RRFS deterministic run, and the REFS ensemble mean (REFS "
        "combines RRFS and HRRR runs, 14 members). Runs four times a day. Values are the "
        "model grid cell nearest the point. These models are new and their skill over "
        "California has not been verified here."
    )
    _sr_t, _sr_b = st.columns([3, 1])
    with _sr_t:
        sr_phone = st.toggle("Phone-friendly charts", key="sr_phone_view",
                             value=looks_like_phone())
    with _sr_b:
        sr_refresh = forecast_refresh_button("sr_update_btn")

    try:
        sr_has_snow = forecast.refs_has_snow()
    except Exception:
        sr_has_snow = False
    sr_var = st.radio(
        "Show", ["Precipitation", "Snowfall"], horizontal=True, key="sr_var",
        disabled=not sr_has_snow,
        help=None if sr_has_snow else "The latest published run has no snowfall data yet. "
             "Update the job (wn2_job.zip) and run it once to add it.",
    )
    if not sr_has_snow:
        sr_var = "Precipitation"
    sr_snow = sr_var == "Snowfall"
    sr_what = "snowfall" if sr_snow else "precipitation"

    sr_choices = list(FORECAST_PRESETS) + ["Custom lat/lon"]
    sc1, sc2, sc3 = st.columns([2, 1, 1])
    sr_choice = sc1.selectbox("Location", sr_choices, index=sr_choices.index("Sacramento"),
                              key="sr_location")
    if sr_choice == "Custom lat/lon":
        sr_lat = sc2.number_input("Latitude", min_value=32.0, max_value=42.5, value=38.58,
                                  step=0.01, format="%.2f", key="sr_lat")
        sr_lon = sc3.number_input("Longitude", min_value=-125.0, max_value=-114.0, value=-121.49,
                                  step=0.01, format="%.2f", key="sr_lon")
    else:
        sr_lat, sr_lon = FORECAST_PRESETS[sr_choice]
        sc2.text_input("Latitude", f"{sr_lat:.2f}", disabled=True, key="sr_lat_show")
        sc3.text_input("Longitude", f"{sr_lon:.2f}", disabled=True, key="sr_lon_show")
    sr_name = sr_choice if sr_choice != "Custom lat/lon" else f"{sr_lat:.2f}, {sr_lon:.2f}"

    @st.cache_data(ttl=1800, show_spinner="Loading the latest RRFS/REFS run...")
    def cached_refs_point(lat, lon, refresh, kind):
        df, init, km = forecast.refs_point(lat, lon, kind=kind)
        return df, init, km

    try:
        sr_df, sr_init, sr_km = cached_refs_point(round(float(sr_lat), 2), round(float(sr_lon), 2),
                                                  sr_refresh, "snow" if sr_snow else "precip")
    except Exception as exc:
        st.error(f"Short-range data is not available right now: {exc}")
        st.stop()

    inches = sr_df / 25.4
    st.subheader(sr_name)
    st.caption(
        f"Init {sr_init:%b %d %Hz} · 60 hours · nearest grid cell {sr_km:.1f} km away · "
        "hour-ending times, Pacific."
    )
    totals = inches.sum()
    members = [c for c in inches.columns if c.startswith("RRFS m")]
    mcols = st.columns(4)
    sr_mean_col = next((c for c in forecast.SR_MEAN_COLS if c in totals), None)
    if sr_mean_col:
        mcols[0].metric(f"{sr_mean_col}, 60 h", f"{totals[sr_mean_col]:.2f} in")
    if "RRFS" in totals:
        mcols[1].metric("RRFS deterministic", f"{totals['RRFS']:.2f} in")
    if members:
        mcols[2].metric("RRFS members, low", f"{totals[members].min():.2f} in")
        mcols[3].metric("RRFS members, high", f"{totals[members].max():.2f} in")

    if sr_snow:
        sr_note = (
            "Snowfall is the model's own accumulated snowfall (RRFS ASNOW), in inches of snow, "
            "so it uses the model's snow-to-liquid ratio and its 3 km terrain height. In "
            "mountain valleys and on ridges that terrain can sit hundreds of feet from the "
            "real spot, which moves the snow line."
        )
        if sr_mean_col == "Member mean":
            sr_note += " The mean here is the average of the five RRFS members."
        st.info(sr_note)
    st.markdown(f"**Accumulated {sr_what}**")
    _plot(forecast.fig_sr_cumulative(sr_df, compact=sr_phone, what=sr_what),
                    use_container_width=True)
    st.markdown(f"**Hourly {sr_what}**")
    _plot(forecast.fig_sr_hourly(sr_df, compact=sr_phone, what=sr_what),
                    use_container_width=True)
    st.markdown("**Totals by Pacific day (inches)**")
    _table(forecast.sr_day_table(sr_df), use_container_width=True, title="Totals by Pacific day (inches)")
    st.caption("* partial day (the run starts or ends partway through it).")

    if not sr_snow:
        st.subheader("Forecast trend")

        @st.cache_data(ttl=300, show_spinner=False)
        def cached_sr_trend(name, refresh):
            return forecast.load_trend(name)

        sr_trend = None
        if sr_choice == "Custom lat/lon":
            st.info("Run history is saved for the preset cities only. Pick a preset to see how its "
                    "forecast has changed from run to run.")
        else:
            try:
                sr_trend = cached_sr_trend(sr_choice, sr_refresh)
            except Exception as exc:  # noqa: BLE001
                st.warning(f"Run history could not be loaded: {exc}")
            if not sr_trend or not sr_trend.get("runs", {}).get("REFS"):
                st.info(f"No REFS run history has been saved for {sr_choice} yet. The forecast job saves "
                        "one with each new run once its latest version is deployed.")
                sr_trend = None
        if sr_trend:
            sr_kind = st.radio("Window", ["Each run's own hours", "Same hours for every run", "Pick hours (a storm)"],
                               horizontal=True, key="sr_trend_window",
                               help="Pick hours: total only the hours you choose, for example one storm, "
                                    "as forecast by every saved run that covers them.")
            sr_rolling = sr_kind.startswith("Each")
            sr_start = None
            if sr_kind.startswith("Pick"):
                newest = max(pd.Timestamp(r["init"]).tz_localize(None) for r in sr_trend["runs"]["REFS"])
                hrs = [newest + pd.Timedelta(hours=h) for h in range(0, 61, 3)]
                pac = lambda t: pd.Timestamp(t).tz_localize("UTC").tz_convert("America/Los_Angeles")  # noqa: E731
                h0, h1 = st.select_slider(
                    "Hours to total (Pacific)", options=hrs, value=(hrs[0], hrs[8]),
                    format_func=lambda t: f"{pac(t):%a %-I %p}", key="sr_trend_pick",
                )
                if h1 <= h0:
                    h1 = h0 + pd.Timedelta(hours=3)
                sr_start, sr_hours = h0, int((h1 - h0) / pd.Timedelta(hours=1))
            else:
                sr_hours = st.slider("Total over (hours)", 6, 60, 24, step=6, key="sr_trend_span")
            sr_series = forecast.refs_trend_series(sr_trend, sr_hours, rolling=sr_rolling, start=sr_start)
            df_t = sr_series["models"]["REFS mean"]
            if df_t.empty:
                st.info("No saved run covers this whole window yet.")
            else:
                if sr_rolling:
                    st.caption(f"REFS mean total over each run's own first {sr_hours} hours. Each point is "
                               "one run; the window moves forward 6 hours with each run, so part of a "
                               "change can come from the hours that entered or left it.")
                else:
                    w0 = sr_start if sr_start is not None else df_t["init"].max()
                    w0l = pd.Timestamp(w0).tz_localize("UTC").tz_convert("America/Los_Angeles")
                    w1l = w0l + pd.Timedelta(hours=sr_hours)
                    st.caption(f"REFS mean total for {w0l:%b %d %-I %p} to {w1l:%b %d %-I %p} Pacific as "
                               "forecast by each run. A run only appears if it covers all those hours.")
                _plot(forecast.fig_trend(sr_series, f"{sr_hours} h" if sr_start is not None else f"Next {sr_hours} h", compact=sr_phone),
                      use_container_width=True)
                tsum = forecast.trend_summary(sr_series)
                tshow = tsum.copy()
                tshow["Total (in)"] = tshow["Total (in)"].map(lambda v: f"{v:.2f}")
                for col in ("vs previous run", "vs ~24 h earlier", "vs oldest kept"):
                    tshow[col] = tshow[col].map(lambda v: "–" if pd.isna(v) else f"{v:+.2f}")
                _table(tshow, use_container_width=True, hide_index=True, title="REFS trend by run")
                saved = len(sr_trend["runs"]["REFS"])
                if len(df_t) < saved:
                    st.caption(f"{len(df_t)} of {saved} saved runs cover this window. Each run reaches 60 "
                               "hours, so older runs fall short of the later hours.")
                st.caption("Changes are in inches: positive means the latest run is wetter. History keeps "
                           "the last 8 REFS runs (about two days).")

elif analysis_mode == "Oscillations":
    try:
        import oscillation_mode
    except ImportError as exc:
        st.error(f"oscillation_mode.py could not be loaded: {exc}")
        st.stop()

    oscillation_mode.render(region_station_scope, forecast_refresh_button,
                            phone=looks_like_phone())

elif analysis_mode == "Period Summary":
    import period_mode
    period_mode.render(region_station_scope, load_metadata(str(DATA_DIR)), DATA_DIR, forecast_refresh_button,
                       selected_regions, phone=looks_like_phone())

elif analysis_mode == "IVT Forecast":
    try:
        import ivt_mode
    except ImportError as exc:
        st.error(f"ivt_mode.py could not be loaded: {exc}")
        st.stop()
    ivt_mode.render(forecast_refresh_button, FORECAST_PRESETS, phone=looks_like_phone())

elif analysis_mode == "Forecast vs Records":
    try:
        import records_mode
    except ImportError as exc:
        st.error(f"records_mode.py could not be loaded: {exc}")
        st.stop()
    records_mode.render(forecast_refresh_button, FORECAST_PRESETS, phone=looks_like_phone())

elif analysis_mode in ("Seasonal Analogs", "Past Day Explorer"):
    try:
        import day_explorer
        import seasonal_mode
    except ImportError as exc:
        st.error(f"A module for this mode could not be loaded: {exc}")
        st.stop()
    _mod = seasonal_mode if analysis_mode == "Seasonal Analogs" else day_explorer
    _mod.render(region_station_scope, forecast_refresh_button, load_metadata(str(DATA_DIR)), DATA_DIR,
                phone=looks_like_phone())

elif analysis_mode == "Analog Search and Scenarios":

    import numpy as np

    try:
        import analogs
    except ImportError:
        st.error("analogs.py is missing from the app folder.")
        st.stop()

    st.header("Analog Search and Scenarios (500 hPa)")
    st.caption(
        "Finds the days in the ERA5 record (1940 to now) whose 500 hPa height anomaly "
        "pattern is closest to an AIFS forecast, so you can see what happened next in "
        "similar setups. Heights are 12 UTC. Anomalies are measured against a smooth "
        "1991-2020 seasonal cycle, so a match is not just the same time of year. The "
        "list is not a forecast: with about 85 years of record, even the best matches "
        "differ from the target."
    )
    an_phone = st.toggle("Phone-friendly charts", key="an_phone_view",
                         value=looks_like_phone())

    # ---- controls ------------------------------------------------------
    c1, c2 = st.columns(2)
    with c1:
        an_source = st.radio("Target pattern",
                             ["AIFS forecast", "Ensemble members", "Blend scenarios", "A past date"],
                             key="an_source", horizontal=True)
    with c2:
        an_res = st.radio("Match grid", ["5 degrees (faster)", "2.5 degrees"],
                          key="an_res", horizontal=True)
    an_stride = 2 if an_res.startswith("5") else 1

    an_domain_name = st.selectbox("Domain to match", list(analogs.DOMAINS), index=0,
                                  key="an_domain")
    an_domain = analogs.DOMAINS[an_domain_name]

    c3, c4, c5 = st.columns(3)
    with c3:
        an_window = st.select_slider(
            "Season window", options=[15, 30, 45, 60, 90, 183], value=183,
            format_func=lambda v: "Whole year" if v >= 183 else f"+/- {v} days",
            key="an_window",
            help="Only consider days this close to the target's date of year. "
                 "'Whole year' searches the entire record.")
    with c4:
        an_n = st.slider("Analogs to show", 3, 15, 9, key="an_n")
    with c5:
        an_sep = st.slider("Min days between analogs", 1, 15, 5, key="an_sep",
                           help="Keeps one storm from filling the list with consecutive days.")
    c6, c7, c8 = st.columns(3)
    with c6:
        an_by_label = st.radio("Rank by", ["Pattern correlation", "RMSE"],
                               key="an_by", horizontal=True)
    with c7:
        an_detrend = st.checkbox("Remove long-term trend", value=True, key="an_detrend",
                                 help="500 hPa heights rose over the record. Without this, "
                                      "recent dates are favoured when the forecast is high.")
    with c8:
        an_outcome = st.checkbox("Show California precipitation", value=True,
                                 key="an_outcome",
                                 help="Uses the region(s) selected in the sidebar.")

    # ---- shared helpers (MJO labels, station outcomes) -----------------
    @st.cache_data(ttl=12 * 3600, show_spinner=False)
    def cached_mjo():
        try:
            return analogs.load_mjo()
        except Exception:  # noqa: BLE001 - labels are optional
            return None

    # ---- California outcome -------------------------------------------
    @st.cache_data(show_spinner="Reading station precipitation...")
    def cached_analog_outcomes(ids, date_keys, ndays):
        specs = []
        for dk in date_keys:
            d0 = pd.Timestamp(dk)
            specs.append({
                "start": d0.strftime("%Y-%m-%d"),
                "end": (d0 + pd.Timedelta(days=ndays - 1)).strftime("%Y-%m-%d"),
                "label": dk,
            })
        daily = query_daily_comparison_series(list(ids), specs)
        n_ids = len(ids)
        daily["mean_reporting"] = np.where(
            daily["station_count"] > 0,
            daily["daily_precip"] * n_ids / daily["station_count"].clip(lower=1),
            0.0,
        )
        out = daily.groupby("period_label").agg(
            precip_in=("mean_reporting", "sum"),
            stations=("station_count", "max"),
        )
        out.loc[out["stations"] == 0, "precip_in"] = np.nan
        return out

    def an_station_scope():
        """Station ids and a label for the sidebar region selection."""
        _meta = load_metadata(str(DATA_DIR))
        _hydro = [r for r in selected_regions if r != "California"]
        if _hydro:
            _ids = sorted(build_region_map(tuple(_meta.items()), tuple(_hydro)).keys())
            return _ids, ", ".join(_hydro)
        _poly = regions["California"]["polygon"]
        _ids = sorted(sid for sid, m in _meta.items()
                      if engine.point_in_polygon((m["lat"], m["lon"]), _poly))
        return _ids, "California"

    def an_region_mask(lat, lon):
        """Grid points (lat x lon axes) inside the sidebar region selection, for model precipitation."""
        _hydro = [r for r in selected_regions if r != "California"] or ["California"]
        _lon = np.where(np.asarray(lon, float) > 180, np.asarray(lon, float) - 360, np.asarray(lon, float))
        _lat = np.asarray(lat, float)
        _m = np.zeros((len(_lat), len(_lon)), dtype=bool)
        for _r in _hydro:
            _poly = regions[_r]["polygon"]
            _la = [p[0] for p in _poly]
            _lo = [p[1] for p in _poly]
            for i in np.flatnonzero((_lat >= min(_la)) & (_lat <= max(_la))):
                for j in np.flatnonzero((_lon >= min(_lo)) & (_lon <= max(_lo))):
                    if not _m[i, j] and engine.point_in_polygon((_lat[i], _lon[j]), _poly):
                        _m[i, j] = True
        return _m

    # ---- the archive ---------------------------------------------------
    @st.cache_resource(ttl=12 * 3600, show_spinner="Loading the ERA5 500 hPa archive...")
    def cached_analog_prep(stride, detrend):
        arch, where = analogs.load_archive()
        return analogs.prepare(arch, stride=stride, detrend=detrend), where

    try:
        an_prep, an_where = cached_analog_prep(an_stride, an_detrend)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read the 500 hPa archive: {exc}")
        st.stop()

    an_first = pd.Timestamp(an_prep.dates[0])
    an_last = pd.Timestamp(an_prep.dates[-1])
    an_iy, an_ix = analogs.domain_slices(an_prep, an_domain)
    an_ys = slice(an_iy[0], an_iy[-1] + 1)
    an_xs = slice(an_ix[0], an_ix[-1] + 1)

    an_today = pd.Timestamp.now(tz="America/Los_Angeles").tz_localize(None).normalize()
    # ---- blend scenarios: all ensembles grouped into a few patterns ------
    if an_source == "Blend scenarios":
        import scenario_mode

        @st.cache_data(ttl=3600, show_spinner=False)
        def cached_scenario_run(model, refresh):
            return analogs.load_member_z500(model)

        scenario_mode.render(
            prep_loader=cached_analog_prep, detrend=an_detrend, domain=an_domain,
            domain_name=an_domain_name, window=an_window, sep=an_sep,
            by="corr" if an_by_label.startswith("Pattern") else "rmse", phone=an_phone,
            today=an_today, load_run=cached_scenario_run, refresh_button=forecast_refresh_button,
            mjo=cached_mjo(), outcomes=cached_analog_outcomes, station_scope=an_station_scope,
            show_precip=an_outcome, table=_table, plot=_plot,
            region_mask=an_region_mask, load_old_run=analogs.load_member_z500_run)
        st.stop()

    # ---- ensemble members: one search per member ------------------------
    if an_source == "Ensemble members":
        import plotly.graph_objects as go

        st.subheader("Ensemble members")
        st.caption(
            "Each member of each ensemble is searched on its own. Every member's closest "
            "analogs are then scored with the station precipitation for the sidebar region, "
            "so the spread shows how wet the historical setups behind the ensemble were. "
            "Members that agree on a pattern pick the same dates."
        )
        _ec1, _ec2 = st.columns([3, 1])
        with _ec2:
            an_ens_refresh = forecast_refresh_button("an_ens_update_btn")
        with _ec1:
            an_models = st.multiselect("Ensembles", list(analogs.MEMBER_MODELS),
                                       default=list(analogs.MEMBER_MODELS), key="an_ens_models")
        an_per = st.slider("Analogs per member", 1, 5, 3, key="an_ens_per",
                           help="Each member's best matches, kept at least the minimum number "
                                "of days apart.")
        if not an_models:
            st.info("Pick at least one ensemble.")
            st.stop()

        @st.cache_data(ttl=3600, show_spinner=False)
        def cached_member_run(model, refresh):
            return analogs.load_member_z500(model)

        an_runs, an_errs = {}, {}
        with st.spinner("Loading ensemble 500 hPa files..."):
            for _m in an_models:
                try:
                    an_runs[_m] = cached_member_run(_m, an_ens_refresh)
                except Exception as exc:  # noqa: BLE001
                    an_errs[_m] = str(exc)
        for _m, _e in an_errs.items():
            st.warning(f"{_m}: {_e}")
        if not an_runs:
            st.stop()

        _lo = max(r.days[0] for r in an_runs.values())
        _hi = min(r.days[-1] for r in an_runs.values())
        if _lo > _hi:
            st.error("The selected ensembles have no valid dates in common.")
            st.stop()
        an_date = pd.Timestamp(st.date_input(
            "Forecast valid date (12 UTC)",
            value=min(max(an_today + pd.Timedelta(days=3), _lo), _hi).date(),
            min_value=_lo.date(), max_value=_hi.date(), key="an_ens_date"))
        st.caption("  ".join(f"{m}: {r.n_members} members, {r.init:%b %d %H}Z run"
                             for m, r in an_runs.items()))

        @st.cache_data(show_spinner="Searching the record for every member...", max_entries=8)
        def cached_member_analogs(model, init_key, date_key, stride, detrend, domain_name,
                                  window, per, sep, by):
            run = an_runs[model]
            prep = an_prep
            _y = slice(an_iy[0], an_iy[-1] + 1)
            _x = slice(an_ix[0], an_ix[-1] + 1)
            sub = run.fields(prep.lat[_y], prep.lon[_x], pd.Timestamp(date_key))
            full = np.full((sub.shape[0], len(prep.lat), len(prep.lon)), np.nan)
            full[:, _y, _x] = sub
            res = analogs.rank_members(prep, full, an_domain, n=per, window_days=window,
                                       target_date=pd.Timestamp(date_key), min_sep_days=sep, by=by)
            if not res.empty:
                res = res.drop(columns=["index"])
            return res

        _by = "corr" if an_by_label.startswith("Pattern") else "rmse"
        _frames = []
        for _m, _r in an_runs.items():
            try:
                _res = cached_member_analogs(
                    _m, str(_r.init), an_date.strftime("%Y-%m-%d"), an_stride, an_detrend,
                    an_domain_name, an_window, an_per, an_sep, _by)
            except Exception as exc:  # noqa: BLE001
                st.warning(f"{_m}: {exc}")
                continue
            if len(_res):
                _res.insert(0, "model", _m)
                _frames.append(_res)
        if not _frames:
            st.warning("No analogs were found. Widen the season window.")
            st.stop()
        an_all = pd.concat(_frames, ignore_index=True)
        an_all["date_key"] = an_all["date"].dt.strftime("%Y-%m-%d")

        an_mjo = cached_mjo()
        an_all["MJO"] = [analogs.mjo_label(an_mjo, d) for d in an_all["date"]]

        an_ndays = st.radio("Precipitation window", [1, 3], horizontal=True, key="an_ndays",
                            format_func=lambda v: "Analog day" if v == 1
                            else "Analog day + next 2 days")
        try:
            _ids, _scope = an_station_scope()
            _oc = cached_analog_outcomes(tuple(_ids), tuple(sorted(an_all["date_key"].unique())),
                                         an_ndays)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read station precipitation: {exc}")
            st.stop()
        an_all["precip_in"] = an_all["date_key"].map(_oc["precip_in"])
        an_all["stations"] = an_all["date_key"].map(_oc["stations"]).fillna(0).astype(int)
        an_scope = f"{_scope} ({len(_ids)} stations)"
        _thr = st.number_input("Wet threshold (in)", 0.0, 10.0, 0.25 if an_ndays == 1 else 0.5,
                               0.05, key="an_ens_thr")

        # ---- summary by model and pooled ----
        def _summ(g):
            p = g["precip_in"].dropna()
            return pd.Series({
                "Members": g["member"].nunique(),
                "Analogs": len(p),
                "Mean (in)": p.mean(), "Median (in)": p.median(),
                "10th pct": p.quantile(0.1), "90th pct": p.quantile(0.9),
                f"% above {_thr:g} in": 100 * (p > _thr).mean() if len(p) else np.nan,
                "Mean pattern corr": g["corr"].mean(),
            })
        _rows = {m: _summ(g) for m, g in an_all.groupby("model")}
        _rows["All ensembles"] = _summ(an_all)
        summary = pd.DataFrame(_rows).T
        st.subheader(f"How wet were the analogs? {an_scope}")
        _table(summary.round(2), use_container_width=True, title="How wet were the analogs")
        st.caption(
            f"{an_date:%b %d, %Y}, "
            f"{'analog day' if an_ndays == 1 else 'analog day + next 2 days'}. Each member counts "
            "its own analogs, so a date chosen by many members counts many times. That weights the "
            "result toward patterns the ensemble agrees on. Station precipitation is the average "
            "over stations that reported.")

        # ---- distribution chart ----
        fig = go.Figure()
        for _m, g in an_all.groupby("model"):
            fig.add_trace(go.Box(y=g["precip_in"], name=_m, boxpoints="all", jitter=0.4,
                                 pointpos=0, marker_size=4, line_width=1.5,
                                 customdata=np.stack([g["date_key"], g["member"]], axis=1),
                                 hovertemplate="%{y:.2f} in<br>%{customdata[0]}<br>member "
                                               "%{customdata[1]}<extra></extra>"))
        fig.add_hline(y=_thr, line_dash="dot", line_color="gray")
        fig.update_layout(yaxis_title="Precipitation (in)", showlegend=False,
                          height=330 if an_phone else 420, margin=dict(l=10, r=10, t=10, b=10))
        _plot(fig, use_container_width=True)

        # ---- most-picked dates ----
        st.subheader("Dates the members picked most")
        pk = (an_all.groupby("date_key")
              .agg(Picks=("member", "size"),
                   Models=("model", lambda x: ", ".join(sorted(set(x)))),
                   Corr=("corr", "mean"), MJO=("MJO", "first"),
                   Precip=("precip_in", "first"), Stations=("stations", "first"))
              .sort_values(["Picks", "Corr"], ascending=False).head(15).reset_index()
              .rename(columns={"date_key": "Date", "Corr": "Mean pattern corr",
                               "Precip": "Precip (in)", "MJO": "MJO (RMM)"}))
        pk["Mean pattern corr"] = pk["Mean pattern corr"].round(3)
        pk["Precip (in)"] = pk["Precip (in)"].round(2)
        _table(pk, use_container_width=True, hide_index=True, title="Most-picked analog dates")

        # ---- maps: the blend mean and the most-picked dates, in the scenario style ----
        st.subheader("Maps")
        try:
            import scenarios
            import scenario_mode
            _mp, _ = cached_analog_prep(1, an_detrend)
            _pz, _pa, _pm, _pn, _pw = scenarios.pool_members(_mp, an_runs, an_date)
            _panels = [(f"Ensemble mean · {len(_pz)} members", " + ".join(an_runs),
                        (_pw[:, None, None] * _pa).sum(0), (_pw[:, None, None] * _pz).sum(0))]
            for _, _r in pk.head(5).iterrows():
                _i = int(np.nonzero(_mp.dates == np.datetime64(pd.Timestamp(_r["Date"]).date(), "D"))[0][0])
                _bits = [f"{int(_r['Picks'])} picks", f"mean r = {_r['Mean pattern corr']:.2f}"]
                if pd.notna(_r["Precip (in)"]):
                    _bits.append(f"{_r['Precip (in)']:.2f} in")
                _panels.append((f"Most picked · {pd.Timestamp(_r['Date']):%b %d, %Y}", " · ".join(_bits),
                                _mp.anom[_i].astype(float), scenarios.analog_height(_mp, _i)))
            scenario_mode.show_pattern_maps(
                _mp, _panels, an_domain, an_phone, an_detrend,
                f"Valid {an_date:%a %b %d} 12 UTC · equal weight per ensemble · matched over the dashed box",
                "an_png_ens_maps", f"ensemble_maps_{an_date:%Y-%m-%d}.png")
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Could not draw the maps: {exc}")

        with st.expander("Every member's analogs"):
            det = an_all[["model", "member", "rank", "date_key", "corr", "rmse_m", "MJO",
                          "precip_in", "stations"]].rename(columns={
                "model": "Model", "member": "Member", "rank": "Rank", "date_key": "Date",
                "corr": "Pattern corr", "rmse_m": "RMSE (m)", "MJO": "MJO (RMM)",
                "precip_in": "Precip (in)", "stations": "Stations reporting"})
            det["Pattern corr"] = det["Pattern corr"].round(3)
            det["RMSE (m)"] = det["RMSE (m)"].round(1)
            det["Precip (in)"] = det["Precip (in)"].round(2)
            _table(det, use_container_width=True, hide_index=True, title="Every member's analogs")
            table_image.download_button(st, "Download member analogs (CSV)", det.to_csv(index=False).encode("utf-8"),
                               file_name="analog_members.csv", mime="text/csv", key="an_ens_csv")
        st.caption("Matching uses 500 hPa only, so it knows nothing about moisture. The precipitation "
                   "is context for the setups, not a rainfall forecast. Early-record station coverage "
                   "is thin, so check 'Stations reporting'.")
        st.stop()

    # ---- the target ----------------------------------------------------
    an_exclude = None
    if an_source == "AIFS forecast":
        _ct, _cb = st.columns([3, 1])
        with _cb:
            an_refresh = forecast_refresh_button("an_update_btn")

        @st.cache_data(ttl=3600, show_spinner="Loading the AIFS 500 hPa run...")
        def cached_aifs_run(refresh):
            return analogs.load_aifs_z500()

        try:
            an_aifs = cached_aifs_run(an_refresh)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not get the AIFS field: {exc}")
            st.stop()
        with _ct:
            an_date = pd.Timestamp(st.date_input(
                "Forecast valid date (12 UTC)",
                value=min(max((an_today + pd.Timedelta(days=3)), an_aifs.days[0]), an_aifs.days[-1]).date(),
                min_value=an_aifs.days[0].date(),
                max_value=an_aifs.days[-1].date(),
                key="an_valid_date",
            ))
        try:
            sub = an_aifs.field(an_prep.lat[an_ys], an_prep.lon[an_xs], an_date)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not get the AIFS field: {exc}")
            st.stop()
        full = np.full((len(an_prep.lat), len(an_prep.lon)), np.nan)
        full[an_ys, an_xs] = sub
        an_target = analogs.target_from_field(an_prep, full, an_date)
        an_target_name = f"AIFS {an_date:%b %d, %Y} ({an_aifs.init:%b %d %H}Z run)"
    else:
        an_date = pd.Timestamp(st.date_input(
            "Past date to use as the target",
            value=min(pd.Timestamp("2017-02-07"), an_last).date(),
            min_value=an_first.date(), max_value=an_last.date(),
            key="an_past_date",
        ))
        try:
            an_target = analogs.target_from_history(an_prep, an_date)
        except KeyError as exc:
            st.error(str(exc))
            st.stop()
        an_exclude = an_date
        an_target_name = f"{an_date:%b %d, %Y} (past)"
        st.caption("That day and the days around it are left out of the search. Use this to "
                   "see which other dates looked like a storm you already know.")

    # ---- rank ----------------------------------------------------------
    try:
        an_ranked = analogs.rank_analogs(
            an_prep, an_target, an_domain, n=an_n, window_days=an_window,
            target_date=an_date, min_sep_days=an_sep,
            by="corr" if an_by_label.startswith("Pattern") else "rmse",
            exclude_date=an_exclude,
        )
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    if an_ranked.empty:
        st.warning("No days matched. Widen the season window.")
        st.stop()

    an_mjo = cached_mjo()
    an_ranked["MJO"] = [analogs.mjo_label(an_mjo, d) for d in an_ranked["date"]]

    an_ndays = 1
    if an_outcome:
        an_ndays = st.radio("Precipitation window", [1, 3], horizontal=True, key="an_ndays",
                            format_func=lambda v: "Analog day" if v == 1
                            else "Analog day + next 2 days")
        try:
            _ids, _scope = an_station_scope()
            _oc = cached_analog_outcomes(
                tuple(_ids),
                tuple(d.strftime("%Y-%m-%d") for d in an_ranked["date"]),
                an_ndays,
            )
            an_ranked["precip_in"] = [
                _oc["precip_in"].get(d.strftime("%Y-%m-%d"), np.nan) for d in an_ranked["date"]
            ]
            an_ranked["stations"] = [
                int(_oc["stations"].get(d.strftime("%Y-%m-%d"), 0)) for d in an_ranked["date"]
            ]
            an_scope = f"{_scope} ({len(_ids)} stations)"
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Could not read station precipitation: {exc}")
            an_outcome = False

    # ---- maps ----------------------------------------------------------
    st.subheader("Pattern match")
    st.caption(
        f"Target: {an_target_name}. Searched {int(np.isfinite(an_prep.anom[:, an_iy[0], an_ix[0]]).sum()):,} "
        f"days, {an_first:%Y} to {an_last:%b %d, %Y}, over {an_domain_name}. "
        "Shading is the 500 hPa height anomaly in decameters (dam; red high, blue low), the lines are "
        "the actual height, and the dashed box is the area that was matched. The maps use the 2.5 "
        "degree grid whichever match grid is chosen."
    )
    try:
        import scenarios
        import scenario_mode
        _mp, _ = cached_analog_prep(1, an_detrend)
        _idx = [int(i) for i in an_ranked["index"]]
        _zs = [scenarios.analog_height(_mp, i) for i in _idx]
        _as = [analogs.analog_field(_mp, i) for i in _idx]
        if an_source == "AIFS forecast":
            _tz = an_aifs.field(_mp.lat, _mp.lon, an_date)
            _ta = analogs.target_from_field(_mp, _tz, an_date)
        else:
            _ti = int(np.nonzero(_mp.dates == np.datetime64(an_date.date(), "D"))[0][0])
            _ta, _tz = _mp.anom[_ti].astype(float), scenarios.analog_height(_mp, _ti)
        _panels = [(f"Target: {an_target_name}", "", _ta, _tz),
                   (f"Mean of top {len(_idx)}", "", np.nanmean(_as, axis=0), np.nanmean(_zs, axis=0))]
        for (_, row), _a, _z in zip(an_ranked.iterrows(), _as, _zs):
            _bits = [f"r = {row['corr']:.2f}"]
            if an_outcome and pd.notna(row.get("precip_in", np.nan)):
                _bits.append(f"{row['precip_in']:.2f} in")
            if row["MJO"]:
                _bits.append(f"MJO {row['MJO']}")
            _panels.append((f"#{int(row['rank'])} · {row['date']:%b %d, %Y}", " · ".join(_bits), _a, _z))
        scenario_mode.show_pattern_maps(
            _mp, _panels, an_domain, an_phone, an_detrend,
            f"Target: {an_target_name} · matched over the dashed box ({an_domain_name})",
            "an_png_maps", f"analog_maps_{an_date:%Y-%m-%d}.png")
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not draw the maps: {exc}")

    # ---- table ---------------------------------------------------------
    st.subheader("Closest analogs")
    show = pd.DataFrame({
        "Rank": an_ranked["rank"],
        "Date": an_ranked["date"].dt.strftime("%Y-%m-%d"),
        "Pattern corr": an_ranked["corr"].round(3),
        "RMSE (dam)": (an_ranked["rmse_m"] / 10).round(1),
        "Amplitude vs target": an_ranked["amp_ratio"].round(2),
        "MJO (RMM)": an_ranked["MJO"],
    })
    if an_outcome:
        show["Precip (in)"] = an_ranked["precip_in"].round(2)
        show["Stations reporting"] = an_ranked["stations"]
    _table(show, use_container_width=True, hide_index=True, title="Analog search results")
    if an_outcome:
        st.caption(f"Precip (in) is the average over the stations that reported in: {an_scope}. "
                   "The sidebar region selector sets this.")
    table_image.download_button(st, "Download table (CSV)", show.to_csv(index=False).encode("utf-8"),
                       file_name="analog_search.csv", mime="text/csv", key="an_csv")

    if an_outcome and an_ranked["precip_in"].notna().any():
        _p = an_ranked["precip_in"].dropna()
        st.markdown(
            f"**{an_scope}, {'analog day' if an_ndays == 1 else 'analog day + next 2 days'}:** "
            f"mean {_p.mean():.2f} in, median {_p.median():.2f} in, "
            f"range {_p.min():.2f} to {_p.max():.2f} in across {len(_p)} analogs."
        )
        st.caption(
            "Each value is the average over the stations that reported, summed over the "
            "window. Station coverage changes a lot over the record, so check the "
            "'Stations reporting' column before comparing dates."
        )

    with st.expander("How to read this"):
        st.markdown(
            "- **Pattern correlation** says how closely the shape of the troughs and ridges "
            "matches (1 is identical). **RMSE** is the typical height difference in decameters (1 dam = 10 m). "
            "**Amplitude** is the analog's anomaly size divided by the target's: below 1 "
            "means the analog was weaker.\n"
            "- A high correlation with a low amplitude is the right setup but a weaker "
            "version of it.\n"
            "- **MJO (RMM)** is the Wheeler-Hendon index from the Bureau of Meteorology, "
            "available from 1974. 'Weak' means amplitude under 1. Blank means no value.\n"
            "- The matching uses only 500 hPa. It says nothing about moisture, so an "
            "analog with the right trough can still have been dry. Treat the precipitation "
            "column as context, not a forecast.\n"
            f"- Archive: `{an_where}`. The AIFS field is the single ECMWF AIFS run, "
            "taken from ECMWF open data by the wn2 job and refreshed a few times a day."
        )

elif analysis_mode == "Extremes / Records":
    st.header("Extremes / Records")

    extreme_type = st.radio(
        "Period type:",
        [
            "Water Years",
            "Recurring Seasonal / Custom Calendar Stretch",
            "Rolling N-Day Window",
        ],
        index=0,
    )

    records_to_show = st.number_input(
        "Number of records to show",
        min_value=1,
        max_value=136,
        value=5,
        step=1,
        help="Shows the N lowest and N highest periods. 136 covers all complete years from WY 1890 through WY 2025.",
    )

    if extreme_type == "Water Years":
        run_extremes = st.button(
            "🏆 Search Water-Year Records",
            type="primary",
        )

    elif extreme_type == "Recurring Seasonal / Custom Calendar Stretch":
        c1, c2 = st.columns(2)

        with c1:
            extreme_start_mmdd = st.text_input(
                "Start date (MM-DD)",
                value="11-01",
            )

        with c2:
            extreme_end_mmdd = st.text_input(
                "End date (MM-DD)",
                value="02-18",
            )

        run_extremes = st.button(
            "🏆 Search Seasonal Records",
            type="primary",
        )

    else:
        extreme_window_days = st.number_input(
            "Rolling window length (days)",
            min_value=1,
            max_value=3650,
            value=30,
            step=1,
            help="Examples: 1, 7, 30, 90, 365.",
        )

        run_extremes = st.button(
            "🏆 Search Rolling Records",
            type="primary",
        )

    if run_extremes:
        try:
            metadata = load_metadata(str(DATA_DIR))

            hydrological_regions = [
                r for r in selected_regions if r != "California"
            ]

            station_region_map = build_region_map(
                tuple(metadata.items()),
                tuple(hydrological_regions),
            )

            regional_ids = set(station_region_map.keys())

            # True California statewide scope: filter stations by the
            # California state polygon rather than assuming every station in
            # stations_meta.jsonl is inside California.
            california_polygon = regions["California"]["polygon"]
            statewide_ids = {
                sid
                for sid, meta in metadata.items()
                if engine.point_in_polygon(
                    (meta["lat"], meta["lon"]),
                    california_polygon,
                )
            }

            if not regional_ids and "California" not in selected_regions:
                st.error("No stations were found inside the selected hydrological region(s).")
                st.stop()

            # Search each selected hydrological region independently.
            # This prevents multiple selected regions from being combined
            # into one regional record.
            region_record_results = {}

            if extreme_type == "Water Years":
                with st.spinner(
                    f"Searching {len(hydrological_regions)} region(s) and "
                    f"{len(statewide_ids)} statewide stations across "
                    "WY 1890–2025..."
                ):
                    for region in hydrological_regions:
                        region_ids = {
                            sid for sid, mapped_region in station_region_map.items()
                            if mapped_region == region
                        }
                        region_record_results[region] = (
                            run_lightweight_water_year_records(
                                region_ids,
                                min_valid_days=100,
                                limit=int(records_to_show),
                            )
                            if region_ids else None
                        )

                    statewide_records = run_lightweight_water_year_records(
                        statewide_ids,
                        min_valid_days=100,
                        limit=int(records_to_show),
                    )

            elif extreme_type == "Recurring Seasonal / Custom Calendar Stretch":
                try:
                    from datetime import datetime

                    sm, sd = map(int, extreme_start_mmdd.strip().split("-"))
                    em, ed = map(int, extreme_end_mmdd.strip().split("-"))
                    datetime(2001, sm, sd)
                    datetime(2001, em, ed)

                    extreme_start_mmdd = f"{sm:02d}-{sd:02d}"
                    extreme_end_mmdd = f"{em:02d}-{ed:02d}"
                except (ValueError, TypeError):
                    st.error("Invalid MM-DD date. Use the format MM-DD.")
                    st.stop()

                with st.spinner(
                    f"Searching {len(hydrological_regions)} region(s) and "
                    f"{len(statewide_ids)} statewide stations..."
                ):
                    for region in hydrological_regions:
                        region_ids = {
                            sid for sid, mapped_region in station_region_map.items()
                            if mapped_region == region
                        }
                        region_record_results[region] = (
                            run_lightweight_seasonal_records(
                                region_ids,
                                extreme_start_mmdd,
                                extreme_end_mmdd,
                                min_valid_ratio=0.50,
                                limit=int(records_to_show),
                            )
                            if region_ids else None
                        )

                    statewide_records = run_lightweight_seasonal_records(
                        statewide_ids,
                        extreme_start_mmdd,
                        extreme_end_mmdd,
                        min_valid_ratio=0.50,
                        limit=int(records_to_show),
                    )

            else:
                window_days = int(extreme_window_days)

                with st.spinner(
                    f"Searching {window_days}-day rolling records across "
                    "1890–2026..."
                ):
                    for region in hydrological_regions:
                        region_ids = {
                            sid for sid, mapped_region in station_region_map.items()
                            if mapped_region == region
                        }
                        region_record_results[region] = (
                            run_lightweight_rolling_records(
                                region_ids,
                                window_days,
                                min_valid_ratio=0.70,
                                limit=int(records_to_show),
                            )
                            if region_ids else None
                        )

                    statewide_records = run_lightweight_rolling_records(
                        statewide_ids,
                        window_days,
                        min_valid_ratio=0.70,
                        limit=int(records_to_show),
                    )

            extreme_normal_cache = {}

            def extreme_normal_total(scope_key, station_ids, period_start, period_end):
                cache_key = (scope_key, tuple(sorted(station_ids)))
                if cache_key not in extreme_normal_cache:
                    extreme_normal_cache[cache_key] = query_daily_normal(tuple(station_ids))
                normal_df, computed_annual = extreme_normal_cache[cache_key]
                if extreme_type == "Water Years":
                    canonical = canonical_annual_normal(scope_key)
                    return canonical if canonical is not None else computed_annual
                return normal_total_for_dates(normal_df, period_start, period_end)

            def get_ranked_records(records, scope_key, station_ids):
                if records is None or records.empty:
                    return None

                result = records.copy()

                if extreme_type == "Water Years":
                    result["period"] = result["wy_end_year"].apply(
                        lambda y: f"WY {int(y)}"
                    )
                elif extreme_type == "Recurring Seasonal / Custom Calendar Stretch":
                    # For a cross-year seasonal stretch (e.g. Nov 1-Feb 18),
                    # occurrence_year is the year in which the stretch starts.
                    # Display the full seasonal span so 1997 means 1997-98,
                    # 1913 means 1913-14, etc. Non-cross-year stretches keep
                    # the single calendar year.
                    sm, sd = map(int, extreme_start_mmdd.split("-"))
                    em, ed = map(int, extreme_end_mmdd.split("-"))
                    cross_year = (sm, sd) > (em, ed)

                    if cross_year:
                        result["period"] = result["occurrence_year"].apply(
                            lambda y: f"{int(y)}-{str(int(y) + 1)[-2:]}"
                        )
                    else:
                        result["period"] = result["occurrence_year"].apply(
                            lambda y: str(int(y))
                        )
                else:
                    result["period"] = result.apply(
                        lambda row: (
                            f"{pd.Timestamp(row['period_start']).strftime('%Y-%m-%d')} "
                            f"to "
                            f"{pd.Timestamp(row['period_end']).strftime('%Y-%m-%d')}"
                        ),
                        axis=1,
                    )

                pct_values = []
                for _, row in result.iterrows():
                    if extreme_type == "Water Years":
                        start = f"{int(row['wy_end_year']) - 1}-07-01"
                        end = f"{int(row['wy_end_year'])}-06-30"
                    elif extreme_type == "Recurring Seasonal / Custom Calendar Stretch":
                        start_year = int(row["occurrence_year"])
                        sm, sd = map(int, extreme_start_mmdd.split("-"))
                        em, ed = map(int, extreme_end_mmdd.split("-"))
                        start = f"{start_year}-{sm:02d}-{sd:02d}"
                        end_year = start_year + 1 if (sm, sd) > (em, ed) else start_year
                        end = f"{end_year}-{em:02d}-{ed:02d}"
                    else:
                        start = row["period_start"]
                        end = row["period_end"]

                    normal_total = extreme_normal_total(
                        scope_key, station_ids, start, end
                    )
                    pct_values.append(
                        float(row["precip"]) / normal_total * 100
                        if normal_total not in (None, 0) and pd.notna(normal_total)
                        else float("nan")
                    )
                result["pct_avg"] = pct_values

                return {
                    "lowest": (
                        result[result["record_type"] == "Lowest"]
                        .sort_values(["precip", "period"])
                        .head(int(records_to_show))
                        .reset_index(drop=True)
                    ),
                    "highest": (
                        result[result["record_type"] == "Highest"]
                        .sort_values(["precip", "period"], ascending=[False, True])
                        .head(int(records_to_show))
                        .reset_index(drop=True)
                    ),
                }

            # Named in the saved images, which are seen without the page around them.
            if extreme_type == "Water Years":
                span_title = "water years"
                span_note = "Water years, Jul 1 to Jun 30"
            elif extreme_type == "Recurring Seasonal / Custom Calendar Stretch":
                a, b = (pd.Timestamp(f"2000-{v}") for v in (extreme_start_mmdd, extreme_end_mmdd))
                span_title = f"{a:%b} {a.day} to {b:%b} {b.day}"
                span_note = f"The same dates every year, {span_title}"
            else:
                span_title = f"{int(extreme_window_days)}-day periods"
                span_note = f"Rolling {int(extreme_window_days)}-day window, any time of year"

            def show_records(title, ranked):
                st.subheader(title)

                if ranked is None:
                    st.info("No valid periods found.")
                    return

                left, right = st.columns(2)

                def render_table(frame, which):
                    if frame.empty:
                        st.info("No valid periods found.")
                        return

                    display = pd.DataFrame({
                        "Rank": range(1, len(frame) + 1),
                        "Precipitation": frame["precip"].map(
                            lambda x: f'{float(x):.2f}"'
                        ),
                        "% Avg": frame["pct_avg"].map(
                            lambda x: f"{float(x):.1f}%" if pd.notna(x) else "N/A"
                        ),
                        "Period": frame["period"],
                        "Stations": frame["station_count"].astype(int),
                    })
                    _table(
                        display,
                        use_container_width=True,
                        hide_index=True,
                        title=f"{title}: {which} {span_title}",
                        subtitle=span_note)

                with left:
                    st.markdown("**Lowest**")
                    render_table(ranked["lowest"], "driest")

                with right:
                    st.markdown("**Highest**")
                    render_table(ranked["highest"], "wettest")

            st.header("Regional Records")

            for region in hydrological_regions:
                show_records(
                    region,
                    get_ranked_records(
                        region_record_results.get(region),
                        region,
                        {sid for sid, mapped_region in station_region_map.items() if mapped_region == region},
                    ),
                )

            st.header("Statewide California Records")
            show_records(
                "All California Stations",
                get_ranked_records(
                    statewide_records,
                    "All California Stations",
                    statewide_ids,
                ),
            )

            rows = []

            for region in hydrological_regions:
                ranked = get_ranked_records(
                    region_record_results.get(region),
                    region,
                    {sid for sid, mapped_region in station_region_map.items() if mapped_region == region},
                )
                if ranked is None:
                    continue

                for rank, (_, row) in enumerate(ranked["lowest"].iterrows(), start=1):
                    rows.append({
                        "Scope": region,
                        "Record": f"Lowest #{rank}",
                        "Precip": f'{float(row["precip"]):.2f}"',
                        "% Avg": f'{float(row["pct_avg"]):.1f}%' if pd.notna(row["pct_avg"]) else "N/A",
                        "Period": row["period"],
                        "Stations": int(row["station_count"]),
                    })

                for rank, (_, row) in enumerate(ranked["highest"].iterrows(), start=1):
                    rows.append({
                        "Scope": region,
                        "Record": f"Highest #{rank}",
                        "Precip": f'{float(row["precip"]):.2f}"',
                        "% Avg": f'{float(row["pct_avg"]):.1f}%' if pd.notna(row["pct_avg"]) else "N/A",
                        "Period": row["period"],
                        "Stations": int(row["station_count"]),
                    })

            ranked = get_ranked_records(
                statewide_records,
                "All California Stations",
                statewide_ids,
            )
            if ranked is not None:
                for rank, (_, row) in enumerate(ranked["lowest"].iterrows(), start=1):
                    rows.append({
                        "Scope": "All California Stations",
                        "Record": f"Lowest #{rank}",
                        "Precip": f'{float(row["precip"]):.2f}"',
                        "% Avg": f'{float(row["pct_avg"]):.1f}%' if pd.notna(row["pct_avg"]) else "N/A",
                        "Period": row["period"],
                        "Stations": int(row["station_count"]),
                    })

                for rank, (_, row) in enumerate(ranked["highest"].iterrows(), start=1):
                    rows.append({
                        "Scope": "All California Stations",
                        "Record": f"Highest #{rank}",
                        "Precip": f'{float(row["precip"]):.2f}"',
                        "% Avg": f'{float(row["pct_avg"]):.1f}%' if pd.notna(row["pct_avg"]) else "N/A",
                        "Period": row["period"],
                        "Stations": int(row["station_count"]),
                    })

            if rows:
                record_table = pd.DataFrame(rows)

                with st.expander("View record summary data"):
                    _table(
                        record_table,
                        use_container_width=True,
                        hide_index=True,
                        title=f"Driest and wettest {span_title}",
                        subtitle=span_note)

                    table_image.download_button(
                        st,
                        "📥 Download Record Summary (CSV)",
                        data=record_table.to_csv(index=False),
                        file_name="california_extreme_records.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

        except FileNotFoundError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Extremes / Records error: {exc}")
            with st.expander("Technical error details"):
                st.exception(exc)


# ---------------------------------------------------------------------------
# About
# ---------------------------------------------------------------------------

st.markdown("---")

with st.expander("ℹ️ About This Tool"):
    st.markdown(
        """
        ### California Precipitation Analysis

        **Web-app modes:** Comparison Mode and Extremes / Records

        The Water Year calculations are performed by the same DuckDB
        calculation engine used by `compare.py`.

        The results include:

        - Regional Comparison Summary Table
        - Average precipitation
        - Percent of regional WY baseline
        - Common-station filtering across all selected WYs
        - Detailed station breakdown
        - Statewide average when multiple regions are selected
        - Side-by-side regional precipitation matrix
        - CSV export of the station table

        **Data source:** ACIS daily precipitation data.
        """
    )

st.caption("Built with Streamlit + DuckDB")
