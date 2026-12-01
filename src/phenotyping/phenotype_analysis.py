"""phenotype_analysis.py"""

"""
Phenotype analysis and visualization.

Reads phenotype_per_cell.csv (output of phenotyping_GMM_manualGates.py) and generates:
- Traceability CSV: raw counts, total cells per ROI, and proportions (including Unknowns).
  Proportions use total cells (including Unknowns) as denominator — the only valid
  way to make ROI comparisons, since ROI image size varies.
- Stacked barplot per ROI: each bar = one ROI, stacked by phenotype proportion.
- Stacked barplot per grouping: each bar = one group (mean of ROIs), stacked by phenotype.
- Spatial scatter plots: spatial distribution of phenotypes per ROI.
- Bar plot per grouping: x=phenotypes, bars=group mean, dots=individual ROIs.

Grouping strategy:
  GROUPINGS is a list of column names to use for grouped plots (e.g. ["Condition",
  "Condition_Driver"]). For each grouping:
    - If the column exists in the data, it is used directly.
    - If it does not exist, it is created by concatenating the columns in GROUPING_COMBINE
      with "_" (e.g. ["Condition","Driver"] → "Primary_KRAS", "Metastasis_BRAF").
  GROUPING_COMBINE is only needed if any grouping in GROUPINGS must be created.

  Example: only one grouping, column already in the data:
      GROUPINGS        = ["Condition"]
      GROUPING_COMBINE = []

  Example: two groupings, second one must be created:
      GROUPINGS        = ["Condition", "Condition_Driver"]
      GROUPING_COMBINE = ["Condition", "Driver"]

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
Last Update March 2026
"""

import os
import warnings

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scimap as sm

from utils.filters import apply_row_filters

warnings.filterwarnings('ignore')


def _concat_unique_columns(dfs: list) -> pd.DataFrame:
    """Concatenate DataFrames column-wise, keeping only the first occurrence
    of any column name.

    A root total ("{root}_total") and a marker total ("{marker}+_total") can
    end up with the identical name by coincidence — e.g. a root population
    itself called "PE+" collides with the marker total for marker "PE" (both
    named "PE+_total"). Plain pd.concat would silently produce two physical
    columns sharing that name, which breaks any downstream column selection
    (pandas returns every matching column per requested name, desynchronising
    the row count from what the caller expects). Keeping only the first
    occurrence is safe here: earlier dataframes in the call order take
    precedence (raw counts, then root totals, then marker totals).
    """
    result = dfs[0].copy()
    for df in dfs[1:]:
        dup = [c for c in df.columns if c in result.columns]
        if dup:
            print(f"[WARN] Duplicate total column name(s) {dup} — keeping the "
                  f"first (root total takes precedence over marker total).")
        result = pd.concat([result, df[[c for c in df.columns if c not in result.columns]]], axis=1)
    return result


def build_merged_phenotype_table(table_paths: list) -> pd.DataFrame:
    """Union the parent/population hierarchy of several phenotype tables.

    Used when the primary phenotyping axis classifies different experiments
    with different tables (e.g. a marker present in only one batch's panel):
    the per-cell classification still uses each table on its own subset of
    cells, but _build_root_totals / _build_marker_totals below need to see
    every parent->population edge that can occur anywhere in the pooled data
    — otherwise a root total would silently miss whichever table's leaf names
    it doesn't recognise.

    Only 'parent' and 'population' are merged. Marker-positivity columns are
    not reconciled here (only used by _build_marker_totals, and a population
    name is not expected to carry conflicting marker rules across tables).

    Raises ValueError if the same population name maps to more than one
    parent across the source tables — that would make the merged tree
    ambiguous rather than just "more branches than usual".
    """
    edges = []
    for path in table_paths:
        if str(path).lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path, sep=None, engine="python")
        edges.append(df[["parent", "population"]])

    merged = pd.concat(edges, ignore_index=True).drop_duplicates()

    conflicts = merged.groupby("population")["parent"].nunique()
    conflicts = conflicts[conflicts > 1]
    if not conflicts.empty:
        raise ValueError(
            "build_merged_phenotype_table: these populations map to more than "
            f"one parent across the source tables: {conflicts.index.tolist()}. "
            "The merged root totals would be ambiguous — fix the phenotype tables."
        )

    return merged


# ---- Paths ----
INPUT_CSV        = "output/Low dilatation/phenotyping/phenotype_per_cell.csv"
OUTPUT_DIR_CSV   = "output/Low dilatation/phenotyping"
OUTPUT_DIR_PLOTS = "output/Low dilatation/phenotyping/plots"

# ---- Groupings ----
# List of columns used to generate grouped plots (stacked by group + barplot by group).
# If a column does not exist in the data it is created by joining GROUPING_COMBINE with "_".
GROUPINGS        = ["Condition", "Condition_Driver"]
GROUPING_COMBINE = ["Condition", "Driver"]   # only used to create missing grouping columns

# ---- Column names ----
IMAGEID_COL   = "ImageID"
PHENOTYPE_COL = "phenotype"
X_COL         = "X_centroid"
Y_COL         = "Y_centroid"


def _phenotype_colors(phenotypes: list) -> dict:
    """Build a consistent color dictionary for phenotype labels.

    Uses the tab20 colormap (20 distinct colors) to avoid color repetition
    when the number of phenotypes exceeds 10.

    Args:
        phenotypes (list): Ordered list of phenotype names.

    Returns:
        dict: Mapping phenotype name → matplotlib color.
    """
    n = len(phenotypes)
    cmap = plt.cm.get_cmap("tab20", max(n, 1))
    return {pheno: cmap(i) for i, pheno in enumerate(phenotypes)}


def _build_adata(df: pd.DataFrame, phenotype_col: str, x_col: str, y_col: str) -> ad.AnnData:
    """Build an AnnData from a cell-level DataFrame.

    Numeric columns (excluding coordinates) become adata.X.
    All other columns become adata.obs.

    Args:
        df (pd.DataFrame): Cell-level DataFrame.
        phenotype_col (str): Column with phenotype labels.
        x_col (str): Column with X coordinate.
        y_col (str): Column with Y coordinate.

    Returns:
        ad.AnnData: AnnData object.
    """
    coord_cols = [x_col, y_col]
    num_cols   = [c for c in df.select_dtypes(include=[np.number]).columns if c not in coord_cols]
    X          = df[num_cols].to_numpy() if num_cols else np.zeros((df.shape[0], 0))
    obs        = df.drop(columns=num_cols).copy()

    adata            = ad.AnnData(X=X, obs=obs)
    adata.var_names  = pd.Index(num_cols).astype(str)
    adata.obs_names  = df.index.astype(str)
    adata.obs[phenotype_col] = adata.obs[phenotype_col].astype("category")
    return adata


def _ensure_grouping_col(df: pd.DataFrame, grouping: str, grouping_combine: list) -> pd.DataFrame:
    """Create grouping column in df if it does not already exist.

    Args:
        df (pd.DataFrame): Cell-level DataFrame (modified in-place).
        grouping (str): Target grouping column name.
        grouping_combine (list): Columns to join with "_" if grouping is missing.

    Returns:
        pd.DataFrame: df with grouping column guaranteed to exist.

    Raises:
        ValueError: If column is missing and grouping_combine is not set.
    """
    if grouping not in df.columns:
        if not grouping_combine or len(grouping_combine) < 2:
            raise ValueError(
                f"Column '{grouping}' not found in data and GROUPING_COMBINE is not set. "
                "Provide at least 2 columns to combine, or add the column to the metadata."
            )
        df[grouping] = df[grouping_combine[0]].astype(str) + "_" + df[grouping_combine[1]].astype(str)
        print(f"[INFO] Created '{grouping}' by combining {grouping_combine}.")
        print(f"  Groups: {sorted(df[grouping].unique().tolist())}")
    return df


def _plot_stacked_by_group(
    proportions: pd.DataFrame,
    group_per_roi: pd.Series,
    grouping: str,
    output_dir_plots: str,
    color_map: dict,
) -> None:
    """Stacked barplot where each bar is a group (mean of ROI proportions).

    x-axis: groups (e.g. Primary, Metastasis or Primary_KRAS, Metastasis_BRAF).
    Stacked segments: phenotype proportions (including Unknown).
    Bar height: mean proportion across all ROIs in the group.

    Args:
        proportions (pd.DataFrame): ROI × phenotype proportion table (including Unknown).
        group_per_roi (pd.Series): Maps ImageID → grouping label.
        grouping (str): Grouping column name (used for axis label and filename).
        output_dir_plots (str): Directory where the plot is saved.
        color_map (dict): Mapping phenotype name → color, built from _phenotype_colors().

    Returns:
        None
    """
    prop_grouped = proportions.copy()
    prop_grouped[grouping] = prop_grouped.index.map(group_per_roi)
    group_means = prop_grouped.groupby(grouping).mean()

    groups = sorted(group_means.index.tolist())
    if not groups:
        print(f"[SKIP] stacked_by_{grouping}.png — '{grouping}' is all-NaN in the data. "
              "Check that the metadata file contains this column with non-empty values.")
        return
    group_means = group_means.loc[groups]

    colors = [color_map[c] for c in group_means.columns]

    fig, ax = plt.subplots(figsize=(max(8, len(groups) * 1.5), 8))
    group_means.plot(kind="bar", stacked=True, ax=ax, width=0.6, color=colors)
    ax.set_xlabel(grouping)
    ax.set_ylabel("Mean proportion of total cells per ROI")
    ax.set_title(f"Phenotype abundance by {grouping}  |  mean across ROIs")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
    plt.tight_layout()
    fname = f"stacked_by_{grouping}.png"
    fig.savefig(os.path.join(output_dir_plots, fname), dpi=150)
    plt.close(fig)
    print(f"[DONE] {fname}")


def _plot_barplot_by_group(
    proportions: pd.DataFrame,
    group_per_roi: pd.Series,
    grouping: str,
    output_dir_plots: str,
) -> None:
    """Bar plot of phenotype abundance grouped by a grouping column.

    x-axis: phenotypes (excluding Unknown).
    y-axis: % of total cells per ROI.
    bars: mean proportion across all ROIs in the group.
    dots: individual ROI values (one dot per ROI).

    Args:
        proportions (pd.DataFrame): ROI × phenotype proportion table (including Unknown).
        group_per_roi (pd.Series): Maps ImageID → grouping label.
        grouping (str): Grouping column name (used for axis label and filename).
        output_dir_plots (str): Directory where the plot is saved.

    Returns:
        None
    """
    prop_no_unknown = proportions.drop(columns=["Unknown"], errors="ignore") * 100
    prop_no_unknown[grouping] = prop_no_unknown.index.map(group_per_roi)

    groups     = sorted(prop_no_unknown[grouping].dropna().unique().tolist())
    if not groups:
        print(f"[SKIP] barplot_by_{grouping}.png — '{grouping}' is all-NaN in the data. "
              "Check that the metadata file contains this column with non-empty values.")
        return
    phenotypes = [c for c in prop_no_unknown.columns if c != grouping]
    n_groups   = len(groups)
    n_pheno    = len(phenotypes)

    colors = plt.cm.get_cmap("tab10", n_groups)
    x      = np.arange(n_pheno)
    width  = 0.8 / n_groups

    fig, ax = plt.subplots(figsize=(max(14, n_pheno * 0.9), 6))

    for i, group in enumerate(groups):
        group_df = prop_no_unknown[prop_no_unknown[grouping] == group][phenotypes]
        means    = group_df.mean()
        offset   = (i - n_groups / 2 + 0.5) * width
        color    = colors(i)

        ax.bar(x + offset, means, width=width, label=group, color=color, alpha=0.85)

        for j, pheno in enumerate(phenotypes):
            vals = group_df[pheno].dropna().values
            ax.scatter(
                np.full(len(vals), x[j] + offset),
                vals,
                color="black",
                s=18,
                zorder=3,
                alpha=0.7,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(phenotypes, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("% of total cells per ROI")
    ax.set_title(f"Phenotype abundance by {grouping}\n(bars = mean, dots = individual ROIs)")
    ax.legend(title=grouping, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    fname = f"barplot_by_{grouping}.png"
    fig.savefig(os.path.join(output_dir_plots, fname), dpi=150)
    plt.close(fig)
    print(f"[DONE] {fname}")


def _build_root_totals(
    counts_raw: pd.DataFrame,
    phenotype_table_path: str | None,
    phenotype_display_names: dict | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return _total count/proportion columns for each root population.

    A root is any phenotype with parent == "all" in the phenotype table.
    The total for a root = counts summed across all its descendants (including itself).

    Args:
        counts_raw: ROI × phenotype raw count table.
        phenotype_table_path: Path to phenotype hierarchy CSV (scimap format, sep=";").
        phenotype_display_names: Internal → display name mapping (or None).

    Returns:
        (total_counts_df, total_props_df) — ROI × root_total columns.
        Both are empty DataFrames when the table is unavailable or has no roots.
    """
    empty = pd.DataFrame(index=counts_raw.index)
    if not phenotype_table_path or not os.path.isfile(phenotype_table_path):
        return empty, empty

    try:
        pt = pd.read_csv(phenotype_table_path, sep=";")
    except Exception:
        try:
            pt = pd.read_csv(phenotype_table_path)
        except Exception:
            return empty, empty

    if "population" not in pt.columns or "parent" not in pt.columns:
        return empty, empty

    display = phenotype_display_names or {}

    def _display_name(name: str) -> str:
        return display.get(name, name)

    children_map: dict[str, list[str]] = {}
    for _, row in pt.iterrows():
        par = str(row["parent"])
        pop = str(row["population"])
        children_map.setdefault(par, []).append(pop)

    def _all_descendants(node: str) -> list[str]:
        result = [node]
        for child in children_map.get(node, []):
            result.extend(_all_descendants(child))
        return result

    total_counts: dict[str, pd.Series] = {}
    for root in children_map.get("all", []):
        descendants  = _all_descendants(root)
        display_cols = [_display_name(d) for d in descendants]
        present      = [c for c in display_cols if c in counts_raw.columns]
        if not present:
            continue
        col_name = _display_name(root) + "_total"
        total_counts[col_name] = counts_raw[present].sum(axis=1)

    if not total_counts:
        return empty, empty

    total_counts_df = pd.DataFrame(total_counts, index=counts_raw.index)
    total_cells     = counts_raw.sum(axis=1)
    total_props_df  = total_counts_df.div(total_cells, axis=0)
    return total_counts_df, total_props_df


def _build_marker_totals(
    counts_raw: pd.DataFrame,
    phenotype_table_path: str | None,
    marker_totals: list | None,
    phenotype_display_names: dict | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return _total count/proportion columns aggregating cells positive for a marker.

    Unlike _build_root_totals (which aggregates by lineage), this aggregates by a
    transversal marker. For each marker in `marker_totals`, it sums the counts of
    every population flagged positive for that marker in the phenotype table (any
    "pos"/"allpos"/"anypos" value in the marker's column). Because each cell carries
    a single most-specific phenotype, the phenotype columns are mutually exclusive,
    so the sum equals the number of cells positive for that marker — no double count.

    Produces one "{marker}+_total" column per marker. Proportions use total cells
    per ROI (including Unknowns) as denominator, consistent with root totals.

    Args:
        counts_raw: ROI × phenotype raw count table.
        phenotype_table_path: Path to phenotype hierarchy CSV (scimap format, sep=";").
        marker_totals: List of marker names (must match phenotype-table columns).
        phenotype_display_names: Internal → display name mapping (or None).

    Returns:
        (total_counts_df, total_props_df) — ROI × "{marker}+_total" columns.
        Both are empty DataFrames when the table/markers are unavailable.
    """
    empty = pd.DataFrame(index=counts_raw.index)
    if not phenotype_table_path or not os.path.isfile(phenotype_table_path) or not marker_totals:
        return empty, empty

    try:
        pt = pd.read_csv(phenotype_table_path, sep=";")
    except Exception:
        try:
            pt = pd.read_csv(phenotype_table_path)
        except Exception:
            return empty, empty

    if "population" not in pt.columns:
        return empty, empty

    display = phenotype_display_names or {}

    def _display_name(name: str) -> str:
        return display.get(name, name)

    total_counts: dict[str, pd.Series] = {}
    for marker in marker_totals:
        if marker not in pt.columns:
            print(f"[WARN] marker_totals: '{marker}' is not a column in the "
                  f"phenotype table — skipped.")
            continue
        flags        = pt[marker].astype(str).str.strip().str.lower()
        positive     = pt.loc[flags.str.contains("pos", na=False), "population"].astype(str).tolist()
        display_cols = [_display_name(p) for p in positive]
        present      = [c for c in display_cols if c in counts_raw.columns]
        if not present:
            continue
        total_counts[f"{marker}+_total"] = counts_raw[present].sum(axis=1)

    if not total_counts:
        return empty, empty

    total_counts_df = pd.DataFrame(total_counts, index=counts_raw.index)
    total_cells     = counts_raw.sum(axis=1)
    total_props_df  = total_counts_df.div(total_cells, axis=0)
    return total_counts_df, total_props_df


def run(
    input_csv: str,
    output_dir_csv: str,
    output_dir_plots: str,
    groupings: list = None,
    grouping_combine: list = None,
    analysis_filters: list = None,
    phenotype_table_path: str = None,
    phenotype_display_names: dict = None,
    marker_totals: list = None,
    imageid_col: str = "ImageID",
    phenotype_col: str = "phenotype",
    x_col: str = "X_centroid",
    y_col: str = "Y_centroid",
) -> None:
    """Run phenotype analysis and generate traceability CSVs and all plots.

    Generates once (independent of grouping):
        - phenotype_counts_proportions_per_roi.csv
        - stacked_barplot_per_roi.png  (x-axis = individual ROIs)
        - spatial scatter plots per ROI

    Generates for each grouping in `groupings`:
        - stacked_by_{grouping}.png  (x-axis = groups, bars = mean of ROIs)
        - barplot_by_{grouping}.png  (x-axis = phenotypes, bars = group mean, dots = ROIs)

    Args:
        input_csv (str): Path to phenotype_per_cell.csv.
        output_dir_csv (str): Directory to save traceability CSVs.
        output_dir_plots (str): Directory to save all plots.
        groupings (list): List of column names to use for grouped plots (e.g.
            ["Condition", "Condition_Driver"]). Each column is created automatically
            from grouping_combine if it does not exist in the data.
        grouping_combine (list): Columns to join with "_" to create missing grouping
            columns (e.g. ["Condition", "Driver"]). Only used when needed.
        imageid_col (str): Column identifying each image/ROI.
        phenotype_col (str): Column with phenotype labels.
        x_col (str): Column with X spatial coordinate in microns.
        y_col (str): Column with Y spatial coordinate in microns.

    Returns:
        None
    """
    if groupings is None:
        groupings = []
    if grouping_combine is None:
        grouping_combine = []
    if analysis_filters is None:
        analysis_filters = []
    if marker_totals is None:
        marker_totals = []

    os.makedirs(output_dir_csv, exist_ok=True)
    os.makedirs(output_dir_plots, exist_ok=True)

    # ---- Load ----
    df = pd.read_csv(input_csv, index_col=0)
    df[phenotype_col] = df[phenotype_col].fillna("Unknown").astype(str).str.strip()
    df[imageid_col]   = df[imageid_col].astype(str)

    # ---- Ensure all grouping columns exist ----
    for grouping in groupings:
        df = _ensure_grouping_col(df, grouping, grouping_combine)

    # ---- Traceability: counts + total cells + proportions per ROI (INCLUDING Unknowns) ----
    # Denominator = all cells in the ROI, including Unknowns.
    # Saved BEFORE filtering Unknowns for full traceability.
    counts_raw  = df.groupby([imageid_col, phenotype_col]).size().unstack(fill_value=0)
    total_cells = counts_raw.sum(axis=1).rename("total_cells")
    proportions = counts_raw.div(total_cells, axis=0)

    total_counts_df, total_props_df = _build_root_totals(
        counts_raw, phenotype_table_path, phenotype_display_names
    )
    marker_counts_df, marker_props_df = _build_marker_totals(
        counts_raw, phenotype_table_path, marker_totals, phenotype_display_names
    )
    counts_with_totals      = _concat_unique_columns([counts_raw, total_counts_df, marker_counts_df])
    proportions_with_totals = _concat_unique_columns([proportions, total_props_df, marker_props_df])

    print("\nPer-ROI cell counts (normalizing by total cells including Unknowns):")
    for imageid, total in total_cells.items():
        print(f"  {imageid}  total cells = {total}")

    traceability = pd.concat(
        [total_cells, counts_with_totals.add_prefix("count_"), proportions_with_totals.add_prefix("prop_")],
        axis=1,
    )
    traceability.to_csv(os.path.join(output_dir_csv, "phenotype_counts_proportions_per_roi.csv"))
    print(f"\nTraceability CSV saved: phenotype_counts_proportions_per_roi.csv")
    print(f"  columns: total_cells | count_<phenotype>[_total] | prop_<phenotype>[_total]")

    all_imageids = sorted(df[imageid_col].unique().tolist())

    # ---- Consistent color mapping for all phenotype plots ----
    # Built from all phenotype columns (including Unknown) so every plot uses the
    # same color for the same phenotype. tab20 provides 20 distinct colors.
    color_map = _phenotype_colors(list(proportions.columns))

    # ---- Plot 1: Stacked barplot per ROI ----
    # x-axis = individual ROIs. Ordered by first grouping column if available,
    # otherwise alphabetically.
    # Unknown is shown as a bar segment for QC transparency.
    if groupings:
        first_grouping = groupings[0]
        roi_order = (
            df.drop_duplicates(imageid_col)
            .sort_values([first_grouping, imageid_col])[imageid_col]
            .tolist()
        )
    else:
        roi_order = sorted(all_imageids)

    prop_ordered = proportions.loc[[r for r in roi_order if r in proportions.index]]

    roi_colors = [color_map[c] for c in prop_ordered.columns]

    fig, ax = plt.subplots(figsize=(max(12, len(all_imageids) * 1.2), 8))
    prop_ordered.plot(kind="bar", stacked=True, ax=ax, width=0.8, color=roi_colors)
    ax.set_xlabel("ImageID")
    ax.set_ylabel("Proportion of total cells per ROI")
    order_label = f"ordered by {first_grouping}" if groupings else "alphabetical order"
    ax.set_title(f"Phenotype abundance per ROI  |  {order_label}")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir_plots, "stacked_barplot_per_roi.png"), dpi=150)
    plt.close(fig)
    print(f"[DONE] stacked_barplot_per_roi.png")

    # ---- Plot 2: Spatial scatter per ROI ----
    # Shows the physical location of each phenotype in the tissue (coordinates in microns).
    # Unknowns are excluded — only classified cells are shown.
    # One image per ROI saved in plots/spatial/{ImageID}/
    df_clean = df[df[phenotype_col] != "Unknown"].copy()
    df_clean[phenotype_col] = df_clean[phenotype_col].astype("category").cat.remove_unused_categories()
    adata = _build_adata(df_clean, phenotype_col, x_col, y_col)

    for roi in all_imageids:
        adata_roi = adata[adata.obs[imageid_col] == roi].copy()
        if adata_roi.n_obs == 0:
            continue
        out_roi = os.path.join(output_dir_plots, "spatial", roi)
        os.makedirs(out_roi, exist_ok=True)
        sm.pl.spatial_scatterPlot(
            adata_roi,
            x_coordinate=x_col,
            y_coordinate=y_col,
            colorBy=[phenotype_col],
            s=1.5,
            fontsize=3,
            fileName=f"spatial_scatter_{roi}.png",
            saveDir=out_roi,
        )
    print(f"[DONE] spatial scatter plots → plots/spatial/")

    # ---- Plots 3 & 4: Per-grouping stacked + barplot ----
    for grouping in groupings:
        group_per_roi = df.groupby(imageid_col)[grouping].first()
        _plot_stacked_by_group(proportions, group_per_roi, grouping, output_dir_plots, color_map)
        _plot_barplot_by_group(proportions_with_totals, group_per_roi, grouping, output_dir_plots)

    # ---- Analysis filters: targeted subsets with their own grouping and plots ----
    for flt in analysis_filters:
        name        = flt.get("name", "filter")
        conditions  = flt.get("filters", {})
        grouping    = flt.get("grouping")
        plot_types  = flt.get("plot_types", ["stacked_bar", "barplot_dots", "spatial"])

        if not grouping:
            print(f"[SKIP] Filter '{name}': no 'grouping' key defined.")
            continue

        df_flt = apply_row_filters(df, conditions)
        if df_flt.empty:
            print(f"[SKIP] Filter '{name}': no cells match the criteria.")
            continue

        print(f"\n[FILTER] '{name}' — {len(df_flt)} cells after filtering "
              f"(grouping='{grouping}', plots={plot_types})")

        out_flt = os.path.join(output_dir_plots, "filters", name)
        os.makedirs(out_flt, exist_ok=True)

        df_flt[phenotype_col] = df_flt[phenotype_col].fillna("Unknown").astype(str).str.strip()
        counts_flt      = df_flt.groupby([imageid_col, phenotype_col]).size().unstack(fill_value=0)
        total_flt       = counts_flt.sum(axis=1).rename("total_cells")
        proportions_flt = counts_flt.div(total_flt, axis=0)

        total_counts_flt_df, total_props_flt_df = _build_root_totals(
            counts_flt, phenotype_table_path, phenotype_display_names
        )
        marker_counts_flt_df, marker_props_flt_df = _build_marker_totals(
            counts_flt, phenotype_table_path, marker_totals, phenotype_display_names
        )
        counts_flt_with_totals      = pd.concat([counts_flt, total_counts_flt_df, marker_counts_flt_df], axis=1)
        proportions_flt_with_totals = pd.concat([proportions_flt, total_props_flt_df, marker_props_flt_df], axis=1)

        pd.concat(
            [total_flt, counts_flt_with_totals.add_prefix("count_"), proportions_flt_with_totals.add_prefix("prop_")],
            axis=1,
        ).to_csv(os.path.join(out_flt, "phenotype_counts_proportions_per_roi.csv"))

        color_map_flt = _phenotype_colors(list(proportions_flt.columns))

        if grouping not in df_flt.columns:
            print(f"[SKIP] Filter '{name}': grouping column '{grouping}' not in data.")
            continue
        group_per_roi_flt = df_flt.groupby(imageid_col)[grouping].first()

        if "stacked_bar" in plot_types:
            _plot_stacked_by_group(
                proportions_flt, group_per_roi_flt, grouping, out_flt, color_map_flt
            )
        if "barplot_dots" in plot_types:
            _plot_barplot_by_group(proportions_flt_with_totals, group_per_roi_flt, grouping, out_flt)
        if "spatial" in plot_types:
            df_flt_clean = df_flt[df_flt[phenotype_col] != "Unknown"].copy()
            df_flt_clean[phenotype_col] = (
                df_flt_clean[phenotype_col].astype("category").cat.remove_unused_categories()
            )
            if not df_flt_clean.empty:
                adata_flt = _build_adata(df_flt_clean, phenotype_col, x_col, y_col)
                for roi in sorted(df_flt[imageid_col].unique()):
                    adata_roi = adata_flt[adata_flt.obs[imageid_col] == roi].copy()
                    if adata_roi.n_obs == 0:
                        continue
                    out_roi = os.path.join(out_flt, "spatial", roi)
                    os.makedirs(out_roi, exist_ok=True)
                    sm.pl.spatial_scatterPlot(
                        adata_roi,
                        x_coordinate=x_col,
                        y_coordinate=y_col,
                        colorBy=[phenotype_col],
                        s=1.5,
                        fontsize=3,
                        fileName=f"spatial_scatter_{roi}.png",
                        saveDir=out_roi,
                    )
                print(f"[DONE] Filter '{name}': spatial plots → {out_flt}/spatial/")

    print(f"\nAll plots saved to: {output_dir_plots}")


if __name__ == "__main__":
    run(
        input_csv=INPUT_CSV,
        output_dir_csv=OUTPUT_DIR_CSV,
        output_dir_plots=OUTPUT_DIR_PLOTS,
        groupings=GROUPINGS,
        grouping_combine=GROUPING_COMBINE,
        imageid_col=IMAGEID_COL,
        phenotype_col=PHENOTYPE_COL,
        x_col=X_COL,
        y_col=Y_COL,
    )
