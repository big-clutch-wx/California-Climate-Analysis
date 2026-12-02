"""
table_image.py - draw a table, and put a "Save as image (PNG)" button under it.

st.dataframe's own toolbar can only download CSV, which can't be posted on most forums. show_table()
draws the same table with st.dataframe and adds a button that renders it as a clean picture with a
title and the site address. The picture is only made when the button is clicked.
"""
import hashlib
import io
import textwrap

import numpy as np
import pandas as pd

MAX_ROWS = 50
SITE = "caclimateanalysis.streamlit.app"


def _fmt_value(v, fmt=None):
    if v is None or (isinstance(v, float) and not np.isfinite(v)) or (v is pd.NaT):
        return ""
    if fmt:
        try:
            return fmt % v
        except Exception:  # noqa: BLE001
            pass
    if isinstance(v, (float, np.floating)):
        return f"{v:.0f}" if float(v).is_integer() and abs(v) >= 100 else f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) < 1e6 else f"{v:.3g}"
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return f"{pd.Timestamp(v):%Y-%m-%d}"
    return str(v)


def _col_formats(column_config):
    out = {}
    for col, cfg in (column_config or {}).items():
        try:
            f = (cfg or {}).get("type_config", {}).get("format")
        except AttributeError:
            f = None
        if f and "%" in f:
            out[col] = f
    return out


def table_png(df, title="", subtitle="", column_config=None, max_rows=MAX_ROWS):
    """Render a DataFrame as a PNG (bytes) with a white background."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = df.copy()
    total = len(df)
    df = df.iloc[:max_rows]
    fmts = _col_formats(column_config)
    cols = [str(c) for c in df.columns]
    colfmt = {}
    for c in df.columns:
        v = df[c]
        if pd.api.types.is_float_dtype(v):
            nz = v.dropna()
            colfmt[c] = "%.0f" if len(nz) and (nz % 1 == 0).all() else "%.2f"
    cells = []
    for _, row in df.iterrows():
        cells.append([_fmt_value(v, fmts.get(c) or colfmt.get(c)) for c, v in zip(df.columns, row.values)])
    wrapped = [["\n".join(textwrap.wrap(x, 34)) or "" for x in r] for r in cells]
    head = ["\n".join(textwrap.wrap(c, 16)) for c in cols]
    widths = []
    for j in range(len(cols)):
        longest = max([len(max(w.split("\n"), key=len)) if w else 0 for w in (r[j] for r in wrapped)] +
                      [len(max(head[j].split("\n"), key=len))])
        widths.append(max(4, longest) + 2)
    unit = 0.085
    fig_w = float(np.clip(sum(widths) * unit + 0.5, 6.0, 18.0))
    row_lines = [max([x.count("\n") + 1 for x in r] + [1]) for r in wrapped]
    head_lines = max(h.count("\n") + 1 for h in head)
    body_h = 0.1 + sum(0.18 * l + 0.14 for l in row_lines) + 0.18 * head_lines + 0.14
    H = body_h + 1.15
    fig = plt.figure(figsize=(fig_w, H), dpi=160, facecolor="white")
    ax = fig.add_axes([0.012, 0.45 / H, 0.976, body_h / H])
    ax.axis("off")
    fig.text(0.012, 1 - 0.27 / H, title, fontsize=13, fontweight="bold", ha="left", va="center")
    if subtitle:
        fig.text(0.012, 1 - 0.58 / H, subtitle, fontsize=8.5, color="#4a5568", ha="left", va="center")
    tb = ax.table(cellText=wrapped, colLabels=head, cellLoc="center", bbox=[0, 0, 1, 1],
                  colWidths=[w / sum(widths) for w in widths])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    heights = [0.18 * head_lines + 0.14] + [0.18 * l + 0.14 for l in row_lines]
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#e2e8f0")
        cell.set_height(heights[r] / body_h)
        if r == 0:
            cell.set_facecolor("#edf2f7")
            cell.set_text_props(fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f7fafc")
        if c == 0 and r > 0:
            cell.set_text_props(ha="left")
            cell._loc = "left"
    note = f"Showing the first {max_rows} of {total} rows.  " if total > max_rows else ""
    fig.text(0.012, 0.12 / H, f"{note}{SITE}", fontsize=7, color="#718096", ha="left", va="center")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _unique_key(st, df, title):
    """A key that stays the same between reruns (so the button keeps working) and differs between tables."""
    sig = f"{title}|{df.shape}|{list(map(str, df.columns))[:6]}"
    base = "tblpng_" + hashlib.md5(sig.encode()).hexdigest()[:10]
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        run = get_script_run_ctx().script_run_count
    except Exception:  # noqa: BLE001
        run = None
    seen = st.session_state.setdefault("_tblpng_seen", {})
    if seen.get("run") != run:
        seen.clear()
        seen["run"] = run
    n = seen.get(base, 0)
    seen[base] = n + 1
    return f"{base}_{n}"


def download_button(st, *args, **kwargs):
    """st.download_button that does not rerun the app (on_click='ignore', Streamlit 1.43+).

    A normal download button reruns the whole script, which wipes any result that only exists
    while a Run/Compare button is pressed. Older Streamlit falls back to the normal behaviour.
    """
    try:
        return st.download_button(*args, on_click="ignore", **kwargs)
    except TypeError:
        return st.download_button(*args, **kwargs)


def show_table(st, df, *args, title=None, subtitle="", png=True, **kwargs):
    """st.dataframe(df, ...) plus a 'Save as image (PNG)' button. title names the picture."""
    st.dataframe(df, *args, **kwargs)
    if not png or not isinstance(df, pd.DataFrame) or df.empty:
        return
    shown = df
    if not kwargs.get("hide_index", False) and not isinstance(df.index, pd.RangeIndex):
        shown = df.reset_index()
    title = title or "California precipitation"
    fname = "".join(ch if ch.isalnum() else "_" for ch in title.lower()).strip("_")[:60] or "table"
    cfg = kwargs.get("column_config")
    labels = {}
    for col, c in (cfg or {}).items():                 # show the labels the on-screen table shows
        lab = c if isinstance(c, str) else (c.get("label") if isinstance(c, dict) else None)
        if lab and col in shown.columns:
            labels[col] = lab
    if labels:
        shown = shown.rename(columns=labels)
        cfg = {labels.get(k, k): v for k, v in (cfg or {}).items()}

    def make():
        return table_png(shown, title, subtitle, cfg)

    key = _unique_key(st, shown, title)
    label = "Save as image (PNG)"
    try:
        download_button(st, label, make, file_name=f"{fname}.png", mime="image/png", key=key)
    except Exception:  # noqa: BLE001 - older Streamlit without deferred data
        download_button(st, label, make(), file_name=f"{fname}.png", mime="image/png", key=key)
