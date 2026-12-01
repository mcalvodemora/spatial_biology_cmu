"""Script qc_plots.py"""

"""
MACSima spatial pipeline - QC histogram grids for biomarker intensities.

This module generates ONE file per group (ROI, Tissue, Patient, Experiment, Global),
containing a grid of histograms: one subplot per marker (cell count vs intensity).

Markers are restricted to TRUE panel markers using the raw marker presence table
(presence_df) to avoid false positives caused by column alignment after concatenation.

It also builds wide intensity tables (cell x markers) for downstream workflows
(e.g., Scanpy/AnnData conversion), with optional per-group normalization.

Normalization
-------------
If normalize=True, for each group we generate:
- raw
- arcsinh(x / cofactor)
- zscore(arcsinh(x / cofactor)) computed per marker within the group

Outputs
-------
- Matplotlib: PNG (static)
- Plotly: HTML (interactive, zoom per subplot)
- WIDE intensity tables (raw + normalized) per group for downstream analysis
    - For grouping="global": returns one raw df and one normalized df.
    - For grouping in {"experiment","patient","tissue","roi"}: returns dictionaries
    mapping each group key -> raw df, and group key -> normalized df.

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
Last Update December 2025
"""

import os
import math
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except Exception:
    go = None
    make_subplots = None


# Group definitions (what identifies a "group")
GROUPINGS = {
    "roi": ["Experiment", "Patient", "Tissue", "MACSima ROI"],
    "tissue": ["Experiment", "Patient", "Tissue"],
    "patient": ["Experiment", "Patient"],
    "experiment": ["Experiment"],
    "condition": ["Condition"],
    "global": [],
}

# Columns an intensity_clip rule may reference in its "scope".
# The subject level is always stored as "Patient" internally, including for
# Mouse experiments (see subject_level_name in config.yaml).
CLIP_SCOPE_COLS = ["Experiment", "Patient", "Tissue", "MACSima ROI"]


def _clip_scope_mask(df: pd.DataFrame, scope: dict) -> np.ndarray:
    """
    Boolean row mask: True where every key in `scope` matches the cell's metadata.

    Comparison is done on strings so that numeric-looking subject/ROI names
    ("411", "9176") match regardless of how they were parsed.
    An empty scope matches every row; a scope naming a column that does not
    exist matches none.
    """
    rows = np.ones(len(df), dtype=bool)
    for k, v in scope.items():
        if k not in df.columns:
            return np.zeros(len(df), dtype=bool)
        rows &= df[k].astype(str).to_numpy() == str(v)
    return rows


def validate_clip_rules(clip_rules: list | None, cells_df: pd.DataFrame | None = None) -> None:
    """
    Validate the intensity_clip rules from config.yaml.

    Structural mistakes raise, so a typo fails the run instead of silently
    applying no clip. A rule whose scope matches no cell only warns: that is
    legitimate when the experiment it targets is in experiments_to_exclude.

    Parameters
    ----------
    clip_rules : list | None
        The intensity_clip config value: a list of
        {"scope": {...}, "markers": {marker: {"min": ..., "max": ...}}} entries.
    cells_df : pd.DataFrame | None
        If given, scopes are checked against the real data to catch names that
        match nothing (e.g. a subject folder spelled differently in the config).
    """
    if not clip_rules:
        return

    seen_scopes: list[tuple] = []
    for i, rule in enumerate(clip_rules):
        where = f"intensity_clip[{i}]"
        if not isinstance(rule, dict):
            raise ValueError(
                f"{where}: each entry must be a mapping with 'markers' and an optional 'scope'."
            )

        markers = rule.get("markers")
        if not isinstance(markers, dict) or not markers:
            raise ValueError(f"{where}: missing or empty 'markers' mapping.")
        for m, bounds in markers.items():
            if not isinstance(bounds, dict) or not bounds or not set(bounds) <= {"min", "max"}:
                raise ValueError(
                    f"{where}: markers['{m}'] must be a mapping with 'min' and/or 'max' "
                    f"keys, got {bounds!r}."
                )

        scope = rule.get("scope") or {}
        if not isinstance(scope, dict):
            raise ValueError(f"{where}: 'scope' must be a mapping, got {scope!r}.")
        unknown = [k for k in scope if k not in CLIP_SCOPE_COLS]
        if unknown:
            raise ValueError(
                f"{where}: unknown scope key(s) {unknown}. Allowed: {CLIP_SCOPE_COLS}. "
                f"Note the subject level is always 'Patient' internally, even when "
                f"subject_level_name is 'Mouse'."
            )

        norm_scope = tuple(sorted((k, str(v)) for k, v in scope.items()))
        if norm_scope in seen_scopes:
            raise ValueError(
                f"{where}: duplicate scope {scope!r} — merge both entries into one."
            )
        seen_scopes.append(norm_scope)

        if cells_df is not None and scope and not _clip_scope_mask(cells_df, scope).any():
            print(
                f"[WARN] {where}: scope {scope} matches no cell — this rule does nothing. "
                f"Check the spelling against the folder names in base_folder."
            )


def resolve_clip_bounds_per_cell(
    df: pd.DataFrame,
    marker: str,
    clip_rules: list | None,
    clip_min: float | None,
    clip_max: float | None,
    clip_exclude: list[str] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Resolve the effective clip bounds of one marker, per cell.

    Bounds start at the global clip_min/clip_max and are then overridden by each
    matching rule, applied from least to most specific (by number of keys in
    "scope"), so the narrowest scope wins: a rule scoped to one ROI beats one
    scoped to its subject, which beats one scoped to its experiment.

    "min" and "max" resolve independently, so a per-ROI rule that sets only
    "min" keeps the "max" inherited from a broader rule.

    Markers matching clip_exclude are never clipped and always return unbounded.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (lo, hi) float arrays aligned with df's rows. Unbounded sides are -inf
        and +inf, so the caller can always mask with (x >= lo) & (x <= hi) —
        which also drops NaN, since NaN compares False on both sides.
    """
    n = len(df)
    if any(exc in marker for exc in (clip_exclude or [])):
        return np.full(n, -np.inf), np.full(n, np.inf)

    lo = np.full(n, -np.inf if clip_min is None else float(clip_min))
    hi = np.full(n, np.inf if clip_max is None else float(clip_max))

    for rule in sorted(clip_rules or [], key=lambda r: len(r.get("scope") or {})):
        bounds = (rule.get("markers") or {}).get(marker)
        if not bounds:
            continue
        rows = _clip_scope_mask(df, rule.get("scope") or {})
        if not rows.any():
            continue
        if "min" in bounds:
            lo[rows] = -np.inf if bounds["min"] is None else float(bounds["min"])
        if "max" in bounds:
            hi[rows] = np.inf if bounds["max"] is None else float(bounds["max"])

    return lo, hi


def _ensure_dir(path: str) -> None:
    """
    Create directory if it does not exist.

    Parameters
    ----------
    path : str
        Folder path to create.
    """
    os.makedirs(path, exist_ok=True)


def _safe_name(x: str) -> str:
    """
    Make a filesystem-safe string.

    Parameters
    ----------
    x : str
        Input string.

    Returns
    -------
    str
        Safe string for file names.
    """
    return str(x).replace(" ", "_").replace("/", "_").replace("\\", "_")


def _build_marker_colors(
    marker_order: list[str], dapi_name: str = "DAPI"
) -> dict[str, str]:
    """
    Assign one distinct color per marker and force DAPI to a dark blue.

    Parameters
    ----------
    marker_order : list[str]
        Ordered marker list.
    dapi_name : str
        Marker name to force color for (case-insensitive match).

    Returns
    -------
    dict[str, str]
        Mapping marker -> hex color.
    """
    n = len(marker_order)
    palette = sns.color_palette("tab20", n_colors=max(1, n)).as_hex()

    colors = {m: palette[i % len(palette)] for i, m in enumerate(marker_order)}

    # Force DAPI color
    for m in marker_order:
        if str(m).strip().lower() == dapi_name.lower():
            colors[m] = "#0B1F5B"  # dark blue

    return colors


def _arcsinh_series(x: pd.Series, cofactor: float) -> pd.Series:
    """
    Apply arcsinh(x / cofactor) transformation.

    Parameters
    ----------
    x : pd.Series
        Raw intensity values.
    cofactor : float
        Cofactor for arcsinh.

    Returns
    -------
    pd.Series
        Transformed values (float).
    """
    x = pd.to_numeric(x, errors="coerce")
    return np.arcsinh(x / cofactor)


def _zscore_series(x: pd.Series) -> pd.Series:
    """
    Apply z-score normalization: (x - mean) / std.

    Notes
    -----
    - NaN-safe mean/std.
    - If std == 0 (constant signal), returns zeros.

    Parameters
    ----------
    x : pd.Series
        Input values.

    Returns
    -------
    pd.Series
        Z-scored values.
    """
    arr = x.to_numpy(dtype=float)
    mu = np.nanmean(arr)
    sd = np.nanstd(arr)

    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(x)), index=x.index, dtype=float)

    return (x - mu) / sd


def _resolve_xrange(
    values: np.ndarray,
    transform_tag: str,
    x_range: tuple[float, float] | None,
) -> tuple[float, float]:
    """
    Resolve x-axis range for histogram plotting.

    Notes
    -----
    - For raw, default should be (0, 2**16).
    - For normalized transforms, values can be negative, so we default to a data-driven range
      unless user provides an explicit range.

    Parameters
    ----------
    values : np.ndarray
        Input values (intensity vector).
    transform_tag : str
        One of {"raw", "arcsinh", "arcsinh_zscore"}.
    x_range : tuple[float, float] | None
        Explicit x-range override.

    Returns
    -------
    tuple[float, float]
        (xmin, xmax) for plotting.
    """
    if x_range is not None:
        return x_range

    if transform_tag == "raw":
        return (0.0, float(2**16))

    # Data-driven range for transformed data
    v = values[np.isfinite(values)]
    if v.size == 0:
        return (-1.0, 1.0)

    lo = np.nanpercentile(v, 0.5)
    hi = np.nanpercentile(v, 99.5)

    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
        if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
            return (-1.0, 1.0)

    pad = 0.05 * (hi - lo)
    return (float(lo - pad), float(hi + pad))

def _roi_legend_label(df: pd.DataFrame) -> pd.Series:
    """
    Build a legend label identifying each ROI uniquely.

    Format:
        Experiment=<experiment> | Patient=<patient> | Tissue=<tissue> | ROI=<roi>
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with columns:
        ["MACSima ROI","Tissue","Patient","Experiment"].
    Returns
    -------
    pd.Series
        Legend labels as strings.
    """
    for c in ["MACSima ROI", "Tissue", "Patient", "Experiment"]:
        if c not in df.columns:
            df[c] = "NA"

    return (
        "Experiment=" + df["Experiment"].astype(str)
        + " | Patient=" + df["Patient"].astype(str)
        + " | Tissue=" + df["Tissue"].astype(str)
        + " | ROI=" + df["MACSima ROI"].astype(str)
    )

def _build_group_colors(groups: list[str]) -> dict[str, str]:
    """
    Assign a high-contrast categorical color to each ROI group.

    Notes
    -----
    - Uses Plotly qualitative palettes (strongly distinct hues).
    - If the number of groups exceeds the palette length, colors repeat (still stable).
    
    Parameters
    ----------
    groups : list[str]
        List of group labels.
    Returns
    -------
    dict[str, str]
        Mapping group label -> hex color.
    """
    # Fallback to seaborn if plotly is not available
    try:
        import plotly.express as px
        palette = (
            px.colors.qualitative.Dark24
            + px.colors.qualitative.Alphabet
            + px.colors.qualitative.Bold
        )
    except Exception:
        palette = sns.color_palette("tab10", n_colors=max(1, len(groups))).as_hex()

    return {g: palette[i % len(palette)] for i, g in enumerate(groups)}


def _prepare_long_overlay_all_rois(
    cells_df: pd.DataFrame,
    presence_df: pd.DataFrame,
    prefix: str,
    max_markers: int,
) -> tuple[pd.DataFrame, list[str]] | None:
    """
    Prepare a long-format dataframe for overlay visualization across ALL ROIs.

    Behavior
    --------
    - Subplots (markers) are the global union of TRUE panel markers from presence_df.
    - Each ROI contributes data ONLY for markers present in that ROI (no fake NaNs).
    - Some ROIs will not appear in some marker subplots (expected).

    Parameters
    ----------
    cells_df : pd.DataFrame
        Wide cell-level dataframe.
    presence_df : pd.DataFrame
        Marker presence dataframe with columns:
        ["Experiment","Patient","Tissue","MACSima ROI","marker","present"].
    prefix : str
        Column prefix for marker intensities.
    max_markers : int
        Maximum number of markers to keep.
    Returns
    -------
    tuple[pd.DataFrame, list[str]] | None
        (long_df, marker_order) or None if no data.

        - long_df: pd.DataFrame with columns ["marker","intensity","group"]
        - marker_order: list[str]
    """
    # 1) Global union of markers (panel ground truth)
    pres_all = presence_df[presence_df["present"] == True].copy()  # noqa: E712
    allowed_markers = pres_all["marker"].dropna().astype(str).unique().tolist()
    if not allowed_markers:
        return None

    # 2) Enumerate ROI keys from presence_df (ground truth)
    roi_cols = GROUPINGS["roi"]
    uniq_rois = pres_all.drop_duplicates(subset=roi_cols)[roi_cols]

    long_list = []

    for _, row in uniq_rois.iterrows():
        gv = {k: row[k] for k in roi_cols}

        # Filter cells to this ROI
        sub = cells_df
        for k in roi_cols:
            sub = sub[sub[k].astype(str) == str(gv[k])]
        if sub.empty:
            continue

        # Markers present in this ROI (panel ground truth)
        pres_roi = pres_all.copy()
        for k in roi_cols:
            pres_roi = pres_roi[pres_roi[k].astype(str) == str(gv[k])]
        roi_markers = pres_roi["marker"].dropna().astype(str).unique().tolist()
        if not roi_markers:
            continue

        # Keep only marker columns that exist in cells_df AND are present in this ROI
        roi_cols_int = [f"{prefix}{m}" for m in roi_markers if f"{prefix}{m}" in sub.columns]
        if not roi_cols_int:
            continue

        # Build label for legend (your preferred order)
        tmp = pd.DataFrame(
            {
                "Experiment": [gv["Experiment"]],
                "Patient": [gv["Patient"]],
                "Tissue": [gv["Tissue"]],
                "MACSima ROI": [gv["MACSima ROI"]],
            }
        )
        group_label = _roi_legend_label(tmp).iloc[0] + f" (n={len(sub)})"

        # ROI -> long ONLY for available markers
        roi_long = sub.melt(
            value_vars=roi_cols_int,
            var_name="marker",
            value_name="intensity",
        )
        roi_long["marker"] = roi_long["marker"].str.replace(prefix, "", regex=False)
        roi_long["intensity"] = pd.to_numeric(roi_long["intensity"], errors="coerce")
        roi_long = roi_long.dropna(subset=["intensity"])
        if roi_long.empty:
            continue

        roi_long["group"] = group_label

        # Helper sort keys for legend ordering
        roi_long["_Experiment"] = str(gv["Experiment"])
        roi_long["_Patient"] = str(gv["Patient"])
        roi_long["_Tissue"] = str(gv["Tissue"])
        roi_long["_ROI"] = str(gv["MACSima ROI"])

        long_list.append(roi_long)

    if not long_list:
        return None

    long = pd.concat(long_list, ignore_index=True)

    # 3) Marker order for subplots:
    # Use global union but keep only those that actually have at least some data in `long`
    markers_with_data = long["marker"].value_counts()
    marker_order = markers_with_data.index.tolist()

    # Optional: cap number of markers (global cap) to avoid gigantic figures
    marker_order = marker_order[:max_markers]

    # Filter long accordingly
    long = long[long["marker"].isin(marker_order)].copy()

    return long, marker_order

def _plot_hist_grid_matplotlib(
    long: pd.DataFrame,
    marker_order: list[str],
    outpath: str,
    title: str,
    bins: int,
    cols: int,
    x_range: tuple[float, float],
) -> None:
    """
    Plot a static grid of histograms (PNG) with matplotlib.

    Parameters
    ----------
    long : pd.DataFrame
        Long-format dataframe with columns ["marker", "intensity"].
    marker_order : list[str]
        Marker order for the grid.
    outpath : str
        Output PNG path.
    title : str
        Figure title.
    bins : int
        Number of histogram bins.
    cols : int
        Number of columns in the grid.
    x_range : tuple[float, float]
        Fixed x-axis range for all subplots.
    """
    n = len(marker_order)
    ncols = max(1, int(cols))
    nrows = int(math.ceil(n / ncols))

    # Figure size scales with grid size
    fig_w = 3.2 * ncols
    fig_h = 2.4 * nrows
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(fig_w, fig_h))
    axes = np.array(axes).reshape(-1)

    colors = _build_marker_colors(marker_order)

    x0, x1 = x_range
    # Fixed bin edges across markers for comparability
    bin_edges = np.linspace(x0, x1, bins + 1)

    for i, m in enumerate(marker_order):
        ax = axes[i]
        vals = long.loc[long["marker"] == m, "intensity"].to_numpy(dtype=float)

        ax.hist(
            vals,
            bins=bin_edges,
            color=colors[m],
            alpha=0.80,
            edgecolor="white",
            linewidth=0.4,
        )
        ax.set_title(m, fontsize=10, color=colors[m], fontweight="bold")
        ax.tick_params(axis="both", labelsize=8)
        ax.set_xlim(x0, x1)

        # Only keep axis labels on left/bottom to reduce clutter
        if (i % ncols) == 0:
            ax.set_ylabel("Cell count", fontsize=9)
        else:
            ax.set_ylabel("")

        if i >= (nrows - 1) * ncols:
            ax.set_xlabel("Intensity", fontsize=9)
        else:
            ax.set_xlabel("")

    # Hide unused axes
    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, fontsize=14, y=1.02)

    # Manual layout to avoid tight_layout warnings
    fig.subplots_adjust(
        left=0.06, right=0.98, top=0.92, bottom=0.06, wspace=0.28, hspace=0.45
    )

    try:
        fig.savefig(outpath, dpi=220, bbox_inches="tight")
    finally:
        plt.close(fig)


def _plot_hist_grid_plotly(
    long: pd.DataFrame,
    marker_order: list[str],
    outpath_html: str,
    title: str,
    bins: int,
    cols: int,
    x_range: tuple[float, float],
) -> None:
    """
    Plot an interactive grid of histograms (HTML) with Plotly.

    Notes
    -----
    - Zoom is independent per subplot (no axis matching).
    - Histogram styling: one color per marker; DAPI forced to dark blue.

    Parameters
    ----------
    long : pd.DataFrame
        Long-format dataframe with columns ["marker", "intensity"].
    marker_order : list[str]
        Marker order for the grid.
    outpath_html : str
        Output HTML path.
    title : str
        Figure title.
    bins : int
        Number of histogram bins.
    cols : int
        Number of columns in the grid.
    x_range : tuple[float, float]
        Fixed x-axis range for all subplots (still zoomable).
    """
    if go is None or make_subplots is None:
        raise ImportError(
            "Plotly is not available. Install plotly or use backend='matplotlib'."
        )

    n = len(marker_order)
    ncols = max(1, int(cols))
    nrows = int(math.ceil(n / ncols))

    colors = _build_marker_colors(marker_order)
    x0, x1 = x_range
    bin_size = (x1 - x0) / bins if bins > 0 else (x1 - x0) / 80

    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=marker_order,
        horizontal_spacing=0.04,
        vertical_spacing=0.08,
    )

    for idx, m in enumerate(marker_order):
        r = (idx // ncols) + 1
        c = (idx % ncols) + 1
        vals = long.loc[long["marker"] == m, "intensity"].to_numpy(dtype=float)

        fig.add_trace(
            go.Histogram(
                x=vals,
                xbins=dict(start=x0, end=x1, size=bin_size),
                marker=dict(color=colors[m]),
                opacity=0.80,
                name=m,
                showlegend=False,
            ),
            row=r,
            col=c,
        )

        fig.update_xaxes(
            range=[x0, x1], row=r, col=c, title_text="Intensity" if r == nrows else None
        )
        fig.update_yaxes(row=r, col=c, title_text="Cell count" if c == 1 else None)

    # Color subplot titles to match their marker
    for ann in fig.layout.annotations:
        m = ann.text
        if m in colors:
            ann.font = dict(color=colors[m], size=12)

    fig.update_layout(
        title=title,
        bargap=0.05,
        height=max(600, 220 * nrows),
        width=max(900, 320 * ncols),
        template="simple_white",
    )

    fig.write_html(outpath_html, include_plotlyjs="cdn")


def _prepare_long_for_group(
    cells_df: pd.DataFrame,
    presence_df: pd.DataFrame,
    grouping: str,
    group_value: dict | None,
    prefix: str,
    max_markers: int,
) -> tuple[pd.DataFrame, list[str], str, str] | None:
    """
    Prepare and return the long dataframe for ONE group.

    Notes
    -----
    - Filters the group in cells_df using GROUPINGS[grouping].
    - Uses presence_df as "ground truth" to select only the markers truly present in the panel.
    - Returns RAW intensity values in long format.

    Parameters
    ----------
    cells_df : pd.DataFrame
        Wide cell-level dataframe.
    presence_df : pd.DataFrame
        Marker presence dataframe with columns:
        ["Experiment","Patient","Tissue","MACSima ROI","marker","present"].
    grouping : str
        One of {"roi","tissue","patient","experiment","global"}.
    group_value : dict | None
        Dict with grouping keys (required if grouping != "global").
    prefix : str
        Column prefix for marker intensities.
    max_markers : int
        Maximum number of markers to keep.

    Returns
    -------
    tuple | None
        (long_raw, marker_order, title_group, safe_name) or None if no data.

        - long_raw: pd.DataFrame with columns ["marker","intensity"] (raw)
        - marker_order: list[str]
        - title_group: str (human-readable group label)
        - safe_name: str (filesystem-safe label)
    """
    if grouping not in GROUPINGS:
        raise ValueError(
            f"Unknown grouping='{grouping}'. Use one of {list(GROUPINGS.keys())}."
        )

    group_cols = GROUPINGS[grouping]
    id_cols_full = ["Experiment", "Patient", "Tissue", "MACSima ROI"]

    # Subset cells_df to the selected group
    sub = cells_df
    if grouping != "global":
        if not isinstance(group_value, dict):
            raise ValueError(
                "For grouping != 'global', group_value must be a dict with the grouping keys."
            )
        for k in group_cols:
            if k not in group_value:
                raise ValueError(
                    f"group_value is missing key '{k}' for grouping='{grouping}'."
                )
            sub = sub[sub[k].astype(str) == str(group_value[k])]

    if sub.empty:
        return None

    # Select true panel markers from presence_df
    pres = presence_df[presence_df["present"] == True].copy()  # noqa: E712
    if grouping != "global":
        for k in group_cols:
            pres = pres[pres[k].astype(str) == str(group_value[k])]

    allowed_markers = sorted(pres["marker"].unique().tolist())
    if not allowed_markers:
        return None

    # Keep only markers that exist as columns in the current subset
    marker_cols = [
        (m, f"{prefix}{m}") for m in allowed_markers if f"{prefix}{m}" in sub.columns
    ]
    if not marker_cols:
        return None

    # Wide -> long
    cols_to_melt = [col for _, col in marker_cols]
    long = sub.melt(
        id_vars=id_cols_full,
        value_vars=cols_to_melt,
        var_name="marker",
        value_name="intensity",
    )
    long["marker"] = long["marker"].str.replace(prefix, "", regex=False)
    long["intensity"] = pd.to_numeric(long["intensity"], errors="coerce")
    long = long.dropna(subset=["intensity"])
    if long.empty:
        return None

    # Keep only top N markers by number of observations
    marker_sizes = long["marker"].value_counts()
    keep = marker_sizes.head(max_markers).index.tolist()
    long = long[long["marker"].isin(keep)]
    if long.empty:
        return None

    # Order markers by median intensity for a stable, meaningful layout
    marker_order = (
        long.groupby("marker")["intensity"].median().sort_values().index.tolist()
    )

    if grouping == "global":
        title_group = "GLOBAL"
        safe = "global"
    else:
        title_group = " | ".join([f"{k}={group_value[k]}" for k in group_cols])
        safe = "_".join([_safe_name(group_value[k]) for k in group_cols])

    return long[["marker", "intensity"]].copy(), marker_order, title_group, safe


def histgrid_markers_within_group(
    cells_df: pd.DataFrame,
    presence_df: pd.DataFrame,
    grouping: str = "roi",
    group_value: dict | None = None,
    outdir: str = "output/qc/histgrids",
    prefix: str = "Biomarker Intensity (Cell) - ",
    max_markers: int = 60,
    bins: int = 80,
    cols: int = 5,
    x_range_raw: tuple[float, float] = (0, 2**16),
    backend: str = "matplotlib",
    normalize: bool = False,
    cofactor: float = 5.0,
) -> dict[str, str] | None:
    """
    Generate histogram grid file(s) for ONE group.

    Notes
    -----
    - Always generates "raw".
    - If normalize=True, also generates:
        1) "arcsinh": arcsinh(x / cofactor) per marker (within the group)
        2) "arcsinh_zscore": z-score of arcsinh, per marker (within the group)

    Parameters
    ----------
    cells_df : pd.DataFrame
        Wide cell-level dataframe with marker intensity columns.
    presence_df : pd.DataFrame
        Marker presence dataframe (ground truth panel membership).
    grouping : str
        One of {"roi","tissue","patient","experiment","global"}.
    group_value : dict | None
        Dict describing the selected group (required if grouping != "global").
    outdir : str
        Output directory; subfolders per grouping are created automatically.
    prefix : str
        Column prefix for marker intensities.
    max_markers : int
        Maximum number of markers to include in a single grid (readability).
    bins : int
        Number of histogram bins.
    cols : int
        Number of columns in the histogram grid.
    x_range_raw : tuple[float, float]
        X-axis range used for RAW plots (default 0..2**16).
    backend : str
        "matplotlib" -> PNG, "plotly" -> HTML.
    normalize : bool
        If True, save also arcsinh and arcsinh+zscore versions.
    cofactor : float
        Cofactor for arcsinh.

    Returns
    -------
    dict[str, str] | None
        Mapping tag -> saved path. Tags:
        - "raw"
        - "arcsinh"
        - "arcsinh_zscore"
        Returns None if no data for the requested group.
    """
    prep = _prepare_long_for_group(
        cells_df=cells_df,
        presence_df=presence_df,
        grouping=grouping,
        group_value=group_value,
        prefix=prefix,
        max_markers=max_markers,
    )
    if prep is None:
        return None

    long_raw, marker_order, title_group, safe = prep

    grouping_dir = os.path.join(outdir, grouping)
    _ensure_dir(grouping_dir)

    backend = backend.lower().strip()
    if backend not in ("matplotlib", "plotly"):
        raise ValueError("backend must be 'matplotlib' or 'plotly'")

    def _save_one(long_df: pd.DataFrame, tag: str) -> str:
        # Raw uses fixed sensor range; transformed uses data-driven range
        values = long_df["intensity"].to_numpy(dtype=float)
        xr = _resolve_xrange(
            values, transform_tag=tag, x_range=(x_range_raw if tag == "raw" else None)
        )

        title = f"Histogram grid | {grouping} | {title_group} | {tag}"

        if backend == "matplotlib":
            outpath = os.path.join(
                grouping_dir, f"histgrid_{grouping}_{safe}_{tag}.png"
            )
            _plot_hist_grid_matplotlib(
                long=long_df,
                marker_order=marker_order,
                outpath=outpath,
                title=title,
                bins=bins,
                cols=cols,
                x_range=xr,
            )
            return outpath

        outpath = os.path.join(grouping_dir, f"histgrid_{grouping}_{safe}_{tag}.html")
        _plot_hist_grid_plotly(
            long=long_df,
            marker_order=marker_order,
            outpath_html=outpath,
            title=title,
            bins=bins,
            cols=cols,
            x_range=xr,
        )
        return outpath

    outputs: dict[str, str] = {}

    # Always save raw
    outputs["raw"] = _save_one(long_raw, "raw")

    if normalize:
        # arcsinh per marker (within this group)
        long_asinh = long_raw.copy()
        long_asinh["intensity"] = long_asinh.groupby("marker")["intensity"].transform(
            lambda s: _arcsinh_series(s, cofactor=cofactor)
        )
        outputs["arcsinh"] = _save_one(long_asinh, "arcsinh")

        # arcsinh + z-score per marker (within this group)
        long_asinh_z = long_asinh.copy()
        long_asinh_z["intensity"] = long_asinh_z.groupby("marker")[
            "intensity"
        ].transform(_zscore_series)
        outputs["arcsinh_zscore"] = _save_one(long_asinh_z, "arcsinh_zscore")

    return outputs


def histgrids_for_all_groups(
    cells_df: pd.DataFrame,
    presence_df: pd.DataFrame,
    groupings: tuple[str, ...] = ("global", "experiment", "patient", "tissue", "roi"),
    outdir: str = "output/qc/histgrids",
    **kwargs,
) -> dict:
    """
    Generate histogram grid file(s) for all groups.

    Notes
    -----
    - Enumerates groups from presence_df (ground truth), not from cells_df.
    - Each group produces:
        - raw
        - (optional) arcsinh and arcsinh_zscore if normalize=True

    Parameters
    ----------
    cells_df : pd.DataFrame
        Wide cell-level dataframe with marker intensity columns.
    presence_df : pd.DataFrame
        Marker presence dataframe (panel membership ground truth).
    groupings : tuple[str, ...]
        Grouping levels to generate. Subset of:
        ("global", "experiment", "patient", "tissue", "roi").
    outdir : str
        Root output directory.
    **kwargs
        Passed through to histgrid_markers_within_group().

    Returns
    -------
    dict
        Mapping (grouping, group_key_str, tag) -> saved_path.
        tag in {"raw","arcsinh","arcsinh_zscore"}.
    """
    _ensure_dir(outdir)
    outputs: dict[tuple[str, str, str], str] = {}

    for grouping in groupings:
        if grouping not in GROUPINGS:
            raise ValueError(
                f"Unknown grouping='{grouping}'. Use one of {list(GROUPINGS.keys())}."
            )

        if grouping == "global":
            out = histgrid_markers_within_group(
                cells_df=cells_df,
                presence_df=presence_df,
                grouping="global",
                group_value=None,
                outdir=outdir,
                **kwargs,
            )
            if out is not None:
                for tag, path in out.items():
                    outputs[(grouping, "GLOBAL", tag)] = path
            continue

        group_cols = GROUPINGS[grouping]

        # Enumerate unique groups using presence_df as ground truth
        uniq = presence_df[
            presence_df["present"] == True
        ].drop_duplicates(  # noqa: E712
            subset=group_cols
        )[
            group_cols
        ]

        for _, row in uniq.iterrows():
            gv = {k: row[k] for k in group_cols}
            key = " | ".join([f"{k}={gv[k]}" for k in group_cols])

            out = histgrid_markers_within_group(
                cells_df=cells_df,
                presence_df=presence_df,
                grouping=grouping,
                group_value=gv,
                outdir=outdir,
                **kwargs,
            )
            if out is not None:
                for tag, path in out.items():
                    outputs[(grouping, key, tag)] = path

    return outputs

def _select_intensity_cols_for_group(
    cells_df: pd.DataFrame,
    presence_df: pd.DataFrame,
    grouping: str,
    group_value: dict | None,
    prefix: str,
) -> list[str]:
    """
    Select biomarker intensity columns that are TRUE panel markers for the group.

    Parameters
    ----------
    cells_df : pd.DataFrame
        Wide cell-level dataframe.
    presence_df : pd.DataFrame
        Marker presence dataframe with columns:
        ["Experiment","Patient","Tissue","MACSima ROI","marker","present"].
    grouping : str
        One of {"roi","tissue","patient","experiment","global"}.
    group_value : dict | None
        Dict with grouping keys (required if grouping != "global").
    prefix : str
        Column prefix for marker intensities.

    Returns
    -------
    list[str]
        List of intensity column names present in cells_df for TRUE panel markers.
    """
    pres = presence_df[presence_df["present"] == True].copy()  # noqa: E712

    if grouping != "global":
        group_cols = GROUPINGS[grouping]
        for k in group_cols:
            pres = pres[pres[k].astype(str) == str(group_value[k])]

    allowed_markers = pres["marker"].dropna().astype(str).unique().tolist()
    cols = [f"{prefix}{m}" for m in allowed_markers if f"{prefix}{m}" in cells_df.columns]
    return cols


def _normalize_intensity_cols_arcsinh_zscore(
    df: pd.DataFrame,
    intensity_cols: list[str],
    cofactor: float,
    clip_min: float | None = None,
    clip_max: float | None = None,
    clip_exclude: list[str] | None = None,
    clip_rules: list | None = None,
    prefix: str = "Biomarker Intensity (Cell) - ",
    min_cells_for_stats: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply arcsinh and arcsinh+zscore normalization to intensity columns of a WIDE dataframe,
    preserving all other columns unchanged.

    Notes
    -----
    - Normalization is computed per marker (column).
    - The clip EXCLUDES out-of-range cells from the z-score stats; it does not
      transform the values. Mean/std are computed only on cells whose raw
      intensity is within the resolved [min, max]; the resulting z-score is then
      applied to ALL cells with their real arcsinh value. So background cells
      (raw < min) get a low/negative z and saturated cells (raw > max) get a
      high/positive z — none are removed or floored. This pairs with the GMM
      fit in main.py, which likewise fits only on the in-clip cells.
    - Clip bounds are resolved per cell from clip_rules, so a marker can carry
      different bounds in different experiments/subjects/ROIs within one group.
      This requires df to carry the CLIP_SCOPE_COLS metadata columns.
    - NaN-safe. A marker that is all-NaN here (e.g. excluded for this experiment)
      is left as NaN rather than collapsed to zeros: NaN is dropped by the GMM
      fit, whereas a zero would enter it as a spurious point mass.
    - If std == 0 the marker returns zeros, preserving NaN cells as NaN.
    - Non-intensity (metadata) columns are kept as-is.

    Parameters
    ----------
    df : pd.DataFrame
        Wide dataframe containing metadata columns + intensity columns.
    intensity_cols : list[str]
        Column names to transform (biomarker intensities).
    cofactor : float
        Cofactor for arcsinh.
    clip_min : float | None
        Global lower bound (default for all markers): cells with raw below it are
        excluded from the mean/std computation. None = no lower bound.
    clip_max : float | None
        Global upper bound (default for all markers): cells with raw above it are
        excluded from the mean/std computation. None = no upper bound.
    clip_exclude : list[str] | None
        Marker name substrings never clipped (e.g. ["DAPI"]). Any column whose
        name contains one of these strings uses every cell for the stats,
        regardless of clip_min/clip_max/clip_rules.
    clip_rules : list | None
        Scoped clip overrides (the intensity_clip config value). Each entry is
        {"scope": {...}, "markers": {marker: {"min": ..., "max": ...}}}; the
        narrowest matching scope wins. Takes priority over global
        clip_min/clip_max; clip_exclude still wins over everything.
        See resolve_clip_bounds_per_cell.
    prefix : str
        Intensity column prefix, stripped to recover the marker name used to
        look rules up.
    min_cells_for_stats : int
        Reserved for future warnings on very small groups; not currently used.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (df_arcsinh, df_arcsinh_zscore) with same columns as df.
    """
    df_arcsinh = df.copy()
    df_norm = df.copy()

    for col in intensity_cols:
        x = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)

        # arcsinh of the REAL intensity for ALL cells (nothing floored or capped).
        a = np.arcsinh(x / cofactor)

        marker_name = col[len(prefix):] if col.startswith(prefix) else col
        lo, hi = resolve_clip_bounds_per_cell(
            df=df,
            marker=marker_name,
            clip_rules=clip_rules,
            clip_min=clip_min,
            clip_max=clip_max,
            clip_exclude=clip_exclude,
        )

        # The clip selects which cells DEFINE the stats, it is not a transform of
        # the values. Cells outside [lo, hi] are excluded from the mean/std only;
        # they keep their real arcsinh value and still receive a z-score (dim
        # cells below lo end up negative, bright cells above hi end up positive).
        # NaN compares False on both sides, so an all-NaN marker (e.g. excluded
        # for an experiment) yields an empty mask.
        in_clip = (x >= lo) & (x <= hi)
        a_clean = a[in_clip]
        n_clean = int(np.isfinite(a_clean).sum())

        if n_clean == 0:
            # Marker absent/excluded in this group (e.g. CD8a in Experiment 1):
            # leave NaN so the GMM drops these cells instead of treating a z of 0
            # as real signal.
            z = np.full_like(a, np.nan)
        else:
            mu = np.nanmean(a_clean)
            sd = np.nanstd(a_clean)
            # Treat a near-constant marker as zero-variance: arcsinh leaves a
            # rounding residue (~1e-15) instead of an exact 0, and dividing by it
            # would amplify that noise into spurious ~±1 z-scores.
            if not np.isfinite(sd) or sd <= 1e-9 * (abs(mu) + 1e-12):
                z = np.where(np.isfinite(a), 0.0, np.nan)
            else:
                z = (a - mu) / sd

        df_arcsinh[col] = a
        df_norm[col] = z

    return df_arcsinh, df_norm


def get_intensity_tables_wide(
    cells_df: pd.DataFrame,
    presence_df: pd.DataFrame,
    grouping: str = "global",
    prefix: str = "Biomarker Intensity (Cell) - ",
    normalize: bool = True,
    cofactor: float = 5.0,
    keep_cols: list[str] | None = None,
    clip_min: float | None = None,
    clip_max: float | None = None,
    clip_exclude: list[str] | None = None,
    clip_rules: list | None = None,
) -> tuple[object, object, object]:
    """
    Build WIDE intensity tables (metadata + biomarker intensities) for downstream analysis.

    Notes
    -----
    - This function is meant for downstream analysis (e.g., gating/phenotyping, Scanpy/AnnData).
    - Biomarker intensity columns are restricted to TRUE panel markers using presence_df.
    - Metadata columns are preserved (you can control which ones via keep_cols).
    - Only intensity columns are transformed (arcsinh and arcsinh+zscore).
    - If grouping="global", returns one dataframe for all cells.
    - If grouping != "global", returns one dataframe per group (dict of dfs).
    - If normalize=True, returns also arcsinh and arcsinh+zscore tables (same structure as raw).

    Parameters
    ----------
    cells_df : pd.DataFrame
        Wide cell-level dataframe including metadata columns and intensity columns.
    presence_df : pd.DataFrame
        Marker presence dataframe with columns:
        ["Experiment","Patient","Tissue","MACSima ROI","marker","present"].
    grouping : str
        One of {"global","experiment","patient","tissue","roi"}.
    prefix : str
        Column prefix for biomarker intensities in cells_df.
    normalize : bool
        If True, compute arcsinh and arcsinh+zscore per group and per marker.
    cofactor : float
        Cofactor for arcsinh.
    keep_cols : list[str] | None
        Metadata columns to keep in the output tables.
        If None, a default set is used.
    clip_min : float | None
        Global lower bound on raw intensity. Cells below it are excluded from
        the z-score stats (they are NOT removed, and still get normalized with
        the resulting stats). Set after reviewing QC histograms to keep
        background signal out of the stats. None = no lower bound.
    clip_max : float | None
        Global upper bound on raw intensity, same semantics as clip_min. Set to
        keep saturated pixels / artifacts out of the stats. None = no upper bound.
    clip_exclude : list[str] | None
        Marker name substrings never clipped (e.g. ["DAPI"]). Wins over
        clip_rules and the global bounds.
    clip_rules : list | None
        Scoped clip overrides (the intensity_clip config value), resolved per
        cell — see resolve_clip_bounds_per_cell. The narrowest matching scope
        wins over broader ones and over clip_min/clip_max.

    Returns
    -------
    tuple
        (raw_out, arcsinh_out, norm_out)

        If grouping == "global":
            raw_out     : pd.DataFrame
            arcsinh_out  : pd.DataFrame or None
            norm_out     : pd.DataFrame or None

        Else:
            raw_out     : dict[str, pd.DataFrame]
            arcsinh_out  : dict[str, pd.DataFrame] (empty if normalize=False)
            norm_out     : dict[str, pd.DataFrame] (empty if normalize=False)

    Group key format
    ----------------
    "Experiment=E1"
    "Experiment=E1 | Patient=P3"
    ...
    """
    if grouping not in GROUPINGS:
        raise ValueError(f"Unknown grouping='{grouping}'. Use one of {list(GROUPINGS.keys())}.")

    # Default metadata columns you said you need
    if keep_cols is None:
        keep_cols = [
            "cell_uid",
            "ImageID",
            "Experiment",
            "Patient",
            "Tissue",
            "MACSima ROI",
            "Condition",
            "Driver",
            "Tumour Type",
            "Stroma Area (um2)",
            "Tumor Area (um2)",
            "Object Info Cell - ROIName",
            "Object Info Cell - Envelope left",
            "Object Info Cell - Envelope top",
            "Object Info Cell - Envelope right",
            "Object Info Cell - Envelope bottom",
            "Position Coordinates X Cell (microns)",
            "Position Coordinates Y Cell (microns)",
            "Total Number of Cells",
        ]

    # Keep only metadata columns that actually exist (robust to missing fields)
    keep_cols_present = [c for c in keep_cols if c in cells_df.columns]

    # Global case: single table
    if grouping == "global":
        intensity_cols = _select_intensity_cols_for_group(
            cells_df=cells_df,
            presence_df=presence_df,
            grouping="global",
            group_value=None,
            prefix=prefix,
        )
        if not intensity_cols:
            raw_empty = cells_df[keep_cols_present].copy()
            return raw_empty, (None if normalize else None), (None if normalize else None)

        # Build raw (metadata + intensities)
        raw = cells_df[keep_cols_present + intensity_cols].copy()
        # Robust indexing by cell_uid
        if "cell_uid" in raw.columns:
            raw = raw.set_index("cell_uid", drop=False)
        raw[intensity_cols] = raw[intensity_cols].apply(pd.to_numeric, errors="coerce")

        if not normalize:
            return raw, None, None

        arcsinh_df, norm_df = _normalize_intensity_cols_arcsinh_zscore(
            df=raw,
            intensity_cols=intensity_cols,
            cofactor=cofactor,
            clip_min=clip_min,
            clip_max=clip_max,
            clip_exclude=clip_exclude,
            clip_rules=clip_rules,
            prefix=prefix,
        )
        return raw, arcsinh_df, norm_df

    # Non-global case: one table per group
    group_cols = GROUPINGS[grouping]

    # Enumerate groups from presence_df (panel ground truth)
    uniq = (
        presence_df[presence_df["present"] == True]
        .drop_duplicates(subset=group_cols)[group_cols]
    )

    raw_out: dict[str, pd.DataFrame] = {}
    arcsinh_out: dict[str, pd.DataFrame] = {}
    norm_out: dict[str, pd.DataFrame] = {}

    for _, row in uniq.iterrows():
        gv = {k: row[k] for k in group_cols}
        key = " | ".join([f"{k}={gv[k]}" for k in group_cols])

        # Subset cells_df to group
        sub = cells_df
        for k in group_cols:
            sub = sub[sub[k].astype(str) == str(gv[k])]
        if sub.empty:
            continue

        # Select group-specific marker intensity columns (TRUE panel)
        intensity_cols = _select_intensity_cols_for_group(
            cells_df=sub,
            presence_df=presence_df,
            grouping=grouping,
            group_value=gv,
            prefix=prefix,
        )
        if not intensity_cols:
            continue

        # Build raw (metadata + intensities)
        raw = sub[keep_cols_present + intensity_cols].copy()
        # Robust indexing by cell_uid
        if "cell_uid" in raw.columns:
            raw = raw.set_index("cell_uid", drop=False)
        raw[intensity_cols] = raw[intensity_cols].apply(pd.to_numeric, errors="coerce")
        raw_out[key] = raw

        if normalize:
            # Clip bounds resolve per cell from each cell's own metadata, so no
            # per-group merging is needed here — rules narrower than `grouping`
            # (e.g. per-ROI bounds under a per-patient grouping) still apply.
            arcsinh_df, norm_df = _normalize_intensity_cols_arcsinh_zscore(
                df=raw,
                intensity_cols=intensity_cols,
                cofactor=cofactor,
                clip_min=clip_min,
                clip_max=clip_max,
                clip_exclude=clip_exclude,
                clip_rules=clip_rules,
                prefix=prefix,
            )
            arcsinh_out[key] = arcsinh_df
            norm_out[key] = norm_df

    if not normalize:
        return raw_out, {}, {}

    return raw_out, arcsinh_out, norm_out

def _plot_hist_grid_overlay_plotly(
    long: pd.DataFrame,
    marker_order: list[str],
    outpath_html: str,
    title: str,
    bins: int,
    cols: int,
    x_range: tuple[float, float],
) -> None:
    """
    Create an interactive histogram grid with overlaid ROI distributions (Plotly).

    One subplot per marker.
    One histogram trace per ROI-group.
    Legend allows toggling individual ROIs on/off.
    Parameters
    ----------
    long : pd.DataFrame
        Long-format dataframe with columns ["marker", "intensity", "group"].
    marker_order : list[str]
        Marker order for the grid.
    outpath_html : str
        Output HTML path.
    title : str
        Figure title.
    bins : int
        Number of histogram bins.
    cols : int
        Number of columns in the grid.
    x_range : tuple[float, float]
        Fixed x-axis range for all subplots.
    
    Returns
    -------
    None
    """
    if go is None or make_subplots is None:
        raise ImportError("Plotly is not available.")

    n = len(marker_order)
    ncols = max(1, int(cols))
    nrows = int(math.ceil(n / ncols))

    groups = sorted(long["group"].unique().tolist())
    group_colors = _build_group_colors(groups)

    x0, x1 = x_range
    bin_size = (x1 - x0) / bins if bins > 0 else (x1 - x0) / 80

    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=marker_order,
        horizontal_spacing=0.04,
        vertical_spacing=0.08,
    )

    # Show legend entries only once (first subplot)
    show_legend_once = True

    for idx, marker in enumerate(marker_order):
        r = (idx // ncols) + 1
        c = (idx % ncols) + 1
        subm = long[long["marker"] == marker]

        for g in groups:
            vals = subm.loc[subm["group"] == g, "intensity"].to_numpy(dtype=float)
            if vals.size == 0:
                continue

            fig.add_trace(
                go.Histogram(
                    x=vals,
                    xbins=dict(start=x0, end=x1, size=bin_size),
                    name=g,                 # ROI|Tissue|Patient|Experiment
                    legendgroup=g,          # groups traces across subplots
                    showlegend=show_legend_once,
                    marker=dict(color=group_colors[g]),
                    opacity=0.55,
                ),
                row=r,
                col=c,
            )

        fig.update_xaxes(range=[x0, x1], row=r, col=c)
        fig.update_yaxes(row=r, col=c)
        fig.update_xaxes(
            range=[x0, x1],
            row=r,
            col=c,
            title_text="Intensity" if r == nrows else None
        )
        fig.update_yaxes(
            row=r,
            col=c,
            title_text="Cell count" if c == 1 else None
        )


        show_legend_once = False

    fig.update_layout(
        title=title,
        barmode="overlay",
        bargap=0.05,
        height=max(650, 240 * nrows),
        width=max(950, 340 * ncols),
        template="simple_white",
        legend=dict(
            title="ROI|Tissue|Patient|Experiment",
            itemsizing="constant",
        ),
    )

    fig.write_html(outpath_html, include_plotlyjs="cdn")


def histgrid_overlay_all_rois_decision_making_html(
    cells_df: pd.DataFrame,
    presence_df: pd.DataFrame,
    outdir_html: str,
    prefix: str = "Biomarker Intensity (Cell) - ",
    max_markers: int = 60,
    bins: int = 120,
    cols: int = 5,
    x_range_raw: tuple[float, float] = (0, 2**16),
    cofactor: float = 5.0,
) -> dict[str, str]:
    """
    Create ONE global overlay grid (all ROIs overlaid) as HTML only for:
      - raw
      - arcsinh_zscore (computed per ROI-group and marker)

    Saves into:
      {outdir_html}/*.html
    Parameters
    ----------
    cells_df : pd.DataFrame
        Wide cell-level dataframe with marker intensity columns.
    presence_df : pd.DataFrame
        Marker presence dataframe (ground truth panel membership).
    outdir_html : str
        Output directory for HTML files.    
    prefix : str
        Column prefix for marker intensities.
    max_markers : int
        Maximum number of markers to include in the grid.
    bins : int
        Number of histogram bins.
    cols : int
        Number of columns in the histogram grid.
    x_range_raw : tuple[float, float]
        X-axis range used for RAW plots (default 0..2**16).
    cofactor : float
        Cofactor for arcsinh.

    Returns
    -------
    dict[str, str]
        Mapping transform_tag -> saved HTML path.
        transform_tag in {"raw","arcsinh_zscore"}.
    """
    prep = _prepare_long_overlay_all_rois(
        cells_df=cells_df,
        presence_df=presence_df,
        prefix=prefix,
        max_markers=max_markers,
    )
    if prep is None:
        return {}

    long_raw, marker_order = prep

    html_dir = os.path.join(outdir_html)
    _ensure_dir(html_dir)

    outputs: dict[str, str] = {}

    # ---- RAW ----
    xr_raw = _resolve_xrange(
        long_raw["intensity"].to_numpy(dtype=float),
        transform_tag="raw",
        x_range=x_range_raw,
    )

    title_raw = "Histogram grid (overlay) | GLOBAL | ALL ROIs | raw"
    out_html_raw = os.path.join(html_dir, "histgrid_overlay_allROIs_raw.html")

    _plot_hist_grid_overlay_plotly(
        long=long_raw,
        marker_order=marker_order,
        outpath_html=out_html_raw,
        title=title_raw,
        bins=bins,
        cols=cols,
        x_range=xr_raw,
    )
    outputs["raw"] = out_html_raw

    # ---- arcsinh_zscore (per ROI-group) ----
    long_z = long_raw.copy()

    # Apply arcsinh per ROI-group and marker (ROI-local transform)
    long_z["intensity"] = long_z.groupby(["group", "marker"])["intensity"].transform(
        lambda s: _arcsinh_series(s, cofactor=cofactor)
    )

    # Apply z-score per ROI-group and marker (ROI-local normalization)
    long_z["intensity"] = long_z.groupby(["group", "marker"])["intensity"].transform(_zscore_series)

    xr_z = _resolve_xrange(
        long_z["intensity"].to_numpy(dtype=float),
        transform_tag="arcsinh_zscore",
        x_range=None,
    )

    title_z = "Histogram grid (overlay) | GLOBAL | ALL ROIs | arcsinh_zscore"
    out_html_z = os.path.join(html_dir, "histgrid_overlay_allROIs_arcsinh_zscore.html")

    _plot_hist_grid_overlay_plotly(
        long=long_z,
        marker_order=marker_order,
        outpath_html=out_html_z,
        title=title_z,
        bins=bins,
        cols=cols,
        x_range=xr_z,
    )
    outputs["arcsinh_zscore"] = out_html_z

    return outputs