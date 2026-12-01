"""
phenotyping/anndata_builder.py

Build AnnData objects from MACSima/Visiopharm cell-level table (cells_all) and
precomputed wide intensity tables (raw/arcsinh/norm) produced by:
    qc_plots.get_intensity_tables_wide()

ROBUST MATCHING DESIGN (IMPORTANT)
---------------------------------
To avoid mismatching cells between cells_all and the intensity tables, we rely on a
stable per-cell identifier "cell_uid" and never re-derive matching keys from grouping strings.

Required upstream contract
--------------------------
1) In main.py (right after loading cells_all), you MUST create cells_all["cell_uid"].
   Recommended stable UID:
       cell_uid = Experiment|Patient|Tissue|MACSima ROI|<row_index>

2) In qc_plots.get_intensity_tables_wide(), you MUST keep "cell_uid" in keep_cols
   and set the wide tables index to "cell_uid" (drop=False).
   Then arcsinh and norm must inherit the same index.

Matching policy implemented here
--------------------------------
For each group_name:
- ids = norm_tables[group_name].index (cell_uid)
- cells_subset = cells_all.set_index("cell_uid").loc[ids]
- raw_tbl      = raw_tables[group_name].loc[ids]
- arcs_tbl     = arcsinh_tables[group_name].loc[ids] (optional)
This ensures row-wise consistency across obs and all matrices.

Outputs
-------
- Dict[str, AnnData] where keys are group_name
- adata.X                   : normalized intensities (e.g. arcsinh + z-score)
- adata.layers["raw"]        : raw intensities
- adata.layers["arcsinh"]    : arcsinh intensities (optional)
- adata.obs                  : per-cell metadata (including cell_uid)
- adata.obsm["spatial"]      : (X, Y) coordinates in microns
- adata.obs["X_centroid"], adata.obs["Y_centroid"] are also stored for convenience
- adata.uns                  : minimal metadata (grouping, group_name, coords_cols, intensity_prefix)

H5AD writing safety notes
------------------------
- anndata < 0.11 can be strict with pandas "nullable string" dtypes.
  We therefore:
  - store text columns as dtype=object with Python str + np.nan
  - keep categorical columns as category (h5ad-friendly)
  - ensure "empty cluster" columns are categorical, not object of np.nan
    (otherwise h5py may attempt to write object->string and fail)

Dependencies
------------
pip install anndata
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import anndata as ad


# ----------------------------
# Defaults / constants
# ----------------------------

DEFAULT_INTENSITY_PREFIX = "Biomarker Intensity (Cell) - "

DEFAULT_COORDS_COLS: Tuple[str, str] = (
    "Position Coordinates X Cell (microns)",
    "Position Coordinates Y Cell (microns)",
)

DEFAULT_GROUPINGS = {"roi", "tissue", "patient", "experiment", "condition", "global"}

# Columns we want in obs as text-like fields (stored as python objects: str + np.nan)
OBS_TEXT_COLS = {
    "cell_uid",
    "ImageID",
    "Experiment",
    "Patient",
    "Tissue",
    "MACSima ROI",
    "Object Info Cell - ROIName",
    "Condition",
    "Driver",
    "Tumour Type",
    "Tumour_Type",  # in case you rename later
}

# Columns we want in obs as numeric
OBS_NUMERIC_COLS = {
    "Stroma Area (um2)",
    "Tumor Area (um2)",
    "Total Number of Cells",
    "Object Info Cell - Envelope left",
    "Object Info Cell - Envelope top",
    "Object Info Cell - Envelope right",
    "Object Info Cell - Envelope bottom",
}


# ----------------------------
# Small utilities
# ----------------------------


def assert_grouping(grouping: str) -> None:
    """Validate grouping value."""
    g = str(grouping).lower().strip()
    if g not in DEFAULT_GROUPINGS:
        raise ValueError(
            f"Invalid grouping='{grouping}'. Expected one of: {sorted(DEFAULT_GROUPINGS)}"
        )


def strip_prefix(col: str, prefix: str) -> str:
    """If `col` starts with `prefix`, strip it; else return unchanged."""
    col = str(col)
    return col[len(prefix) :] if prefix and col.startswith(prefix) else col


def coalesce_metadata_cols(obs: pd.DataFrame) -> pd.DataFrame:
    """
    Coalesce duplicated metadata columns with _x/_y suffixes into a single clean column.
    Typical after merges:
        Condition_x + Condition_y -> Condition
        Driver_x + Driver_y                         -> Driver
        Tumour Type_x + Tumour Type_y               -> Tumour Type
    """
    pairs = [
        ("Condition_x", "Condition_y", "Condition"),
        ("Driver_x", "Driver_y", "Driver"),
        ("Tumour Type_x", "Tumour Type_y", "Tumour Type"),
    ]
    out = obs.copy()
    for a, b, new in pairs:
        if a in out.columns and b in out.columns:
            out[new] = out[a].combine_first(out[b])
            out = out.drop(columns=[a, b], errors="ignore")
    return out


def require_cell_uid_index(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """
    Ensure df is indexed by 'cell_uid'. If a 'cell_uid' column exists, set it as index.
    """
    out = df.copy()
    if out.index.name == "cell_uid":
        return out
    if "cell_uid" in out.columns:
        out = out.set_index("cell_uid", drop=False)
        out.index.name = "cell_uid"
        return out
    raise ValueError(
        f"{name} must be indexed by 'cell_uid' or contain a 'cell_uid' column."
    )


def detect_marker_columns(table: pd.DataFrame) -> List[str]:
    """
    Detect marker intensity columns in a wide table (raw/arcsinh/norm).
    Strategy:
    - Exclude known metadata-like columns
    - Prefer numeric columns
    """
    metadata_like = {
        "cell_uid",
        "Experiment",
        "Patient",
        "Tissue",
        "MACSima ROI",
        "Object Info Cell - ROIName",
        "Stroma Area (um2)",
        "Tumor Area (um2)",
        "Object Info Cell - Envelope left",
        "Object Info Cell - Envelope top",
        "Object Info Cell - Envelope right",
        "Object Info Cell - Envelope bottom",
        "Position Coordinates X Cell (microns)",
        "Position Coordinates Y Cell (microns)",
        "Total Number of Cells",
        "X_centroid",
        "Y_centroid",
    }

    cols: List[str] = []
    for c in table.columns:
        if c in metadata_like:
            continue
        if pd.api.types.is_numeric_dtype(table[c]):
            cols.append(c)

    # Fallback: if all marker columns were cast to non-numeric upstream (should not happen),
    # keep everything except metadata_like.
    if not cols:
        cols = [c for c in table.columns if c not in metadata_like]

    return cols


def extract_matrix_and_varnames(
    table: pd.DataFrame,
    marker_cols: List[str],
    intensity_prefix: str,
    use_float32: bool,
) -> Tuple[np.ndarray, List[str]]:
    """
    Extract marker matrix (cells x markers) and var_names (marker names).
    - var_names are the marker columns with the Visiopharm prefix stripped.
    """
    var_names = [strip_prefix(c, intensity_prefix) for c in marker_cols]
    X = table[marker_cols].to_numpy()
    if use_float32:
        X = X.astype(np.float32, copy=False)
    return X, var_names


def to_h5ad_safe_text(s: pd.Series, fill_na: str = "") -> pd.Series:
    """
    Convert a Series to a H5AD-safe text representation:
    - Missing values are replaced with fill_na (default: "") so the column is
      a uniform str array; np.nan mixed into an object column causes h5py
      "Can't implicitly convert non-string objects to strings".
    - Non-missing values are converted to Python str
    - Final dtype is object
    """
    out = s.copy()
    mask = out.notna()
    out.loc[mask] = out.loc[mask].map(lambda x: x if isinstance(x, str) else str(x))
    out = out.where(mask, fill_na)
    return out.astype(object)


def enforce_obs_schema(obs: pd.DataFrame) -> pd.DataFrame:
    """
    Enforce fixed dtypes in obs for robust h5ad writing:
    - OBS_TEXT_COLS     -> object strings (str + np.nan)
    - OBS_NUMERIC_COLS  -> numeric via pd.to_numeric(errors="coerce")
    - Any pandas string dtype variants -> converted to object strings
    - Categorical columns are left as category (h5ad-friendly, memory efficient)
    """
    out = obs.copy()

    # Explicit text columns
    for col in OBS_TEXT_COLS:
        if col in out.columns:
            out[col] = to_h5ad_safe_text(out[col])

    # Explicit numeric columns
    for col in OBS_NUMERIC_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    # Convert pandas string dtype variants (e.g., string[python], StringDtype) to safe object strings
    for col in out.columns:
        if "string" in str(out[col].dtype).lower():
            out[col] = to_h5ad_safe_text(out[col])

    # IMPORTANT: categorical columns are NOT converted here (keep as category)
    return out


def _make_h5ad_compatible_inplace(adata: ad.AnnData) -> None:
    """
    Final safety pass before writing:
    - Leave categorical columns untouched (including cluster columns)
    - Convert any pandas string dtype variants to object strings
    - Convert object dtype columns to object strings (str + np.nan)

    Notes
    -----
    Do NOT convert categorical -> object, otherwise empty categories/NaNs can trigger
    h5py's "Can't implicitly convert non-string objects to strings".
    """

    def _fix_df(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in out.columns:
            dt = out[col].dtype

            # category -> leave unchanged
            if isinstance(dt, pd.CategoricalDtype):
                continue

            # pandas string dtype variants -> safe object strings
            if "string" in str(dt).lower():
                out[col] = to_h5ad_safe_text(out[col])
                continue

            # object -> ensure str + np.nan
            if dt == object:
                out[col] = to_h5ad_safe_text(out[col])
                continue

        return out

    adata.obs = _fix_df(adata.obs)
    adata.var = _fix_df(adata.var)


# ----------------------------
# Public API
# ----------------------------


def build_anndata_per_group(
    cells_all: pd.DataFrame,
    raw_tables: Dict[str, pd.DataFrame],
    norm_tables: Dict[str, pd.DataFrame],
    arcsinh_tables: Optional[Dict[str, pd.DataFrame]] = None,
    grouping: str = "tissue",
    intensity_prefix: str = DEFAULT_INTENSITY_PREFIX,
    coords_cols: Tuple[str, str] = DEFAULT_COORDS_COLS,
    obs_cols: Optional[List[str]] = None,
    extra_obs_cols: Optional[List[str]] = None,
    drop_all_nan_cells: bool = True,
    drop_all_nan_markers: bool = True,
    use_float32: bool = True,
) -> Dict[str, ad.AnnData]:
    """
    Build one AnnData per group_name (dict key).

    Parameters
    ----------
    cells_all
        Full cell-level table with metadata and coordinates. Must contain 'cell_uid'.
    raw_tables
        Wide raw intensity tables per group (output of get_intensity_tables_wide).
    norm_tables
        Wide normalized intensity tables per group (output of get_intensity_tables_wide).
    arcsinh_tables
        Optional wide arcsinh intensity tables per group (output of get_intensity_tables_wide).
    grouping
        Grouping label used upstream ("global", "experiment", "patient", "tissue", "roi").
        Stored as metadata only.
    intensity_prefix
        Prefix for intensity columns in wide tables.
    coords_cols
        (X_col, Y_col) for centroid coordinates in microns.
    obs_cols
        Metadata columns to keep in adata.obs. If None, a default set is used.
    drop_all_nan_cells
        If True, drop cells which are all-NaN across markers in BOTH raw and norm.
    drop_all_nan_markers
        If True, drop markers which are all-NaN across all cells in raw.
    use_float32
        If True, store matrices as float32 to save memory.

    Returns
    -------
    Dict[str, AnnData]
        group_name -> AnnData
    """
    assert_grouping(grouping)

    if "cell_uid" not in cells_all.columns:
        raise ValueError(
            "cells_all must contain a 'cell_uid' column. "
            "Create it in main.py right after loading cells_all."
        )

    if obs_cols is None:
        obs_cols = [
            "cell_uid",
            "ImageID",
            "Experiment",
            "Patient",
            "Tissue",
            "MACSima ROI",
            "Object Info Cell - ROIName",
            "Stroma Area (um2)",
            "Tumor Area (um2)",
            "Condition",
            "Driver",
            "Tumour Type",
            "Total Number of Cells",
            "Object Info Cell - Envelope left",
            "Object Info Cell - Envelope top",
            "Object Info Cell - Envelope right",
            "Object Info Cell - Envelope bottom",
        ]

    # Extra columns to keep in obs (e.g. user-configured grouping columns like
    # "Group") so they survive into phenotype_per_cell.csv for the grouped plots.
    if extra_obs_cols:
        obs_cols = list(obs_cols) + [c for c in extra_obs_cols
                                     if c and c not in obs_cols]

    cells_all_uid = cells_all.set_index("cell_uid", drop=False)
    out: Dict[str, ad.AnnData] = {}

    for group_name in sorted(norm_tables.keys()):
        if group_name not in raw_tables:
            raise ValueError(
                f"Group '{group_name}' exists in norm_tables but is missing from raw_tables."
            )

        norm_tbl = require_cell_uid_index(
            norm_tables[group_name], f"norm_tables['{group_name}']"
        )
        raw_tbl = require_cell_uid_index(
            raw_tables[group_name], f"raw_tables['{group_name}']"
        )

        ids = norm_tbl.index.astype(str)

        # Subset cells_all by ids (robust)
        try:
            cells_subset = cells_all_uid.loc[ids].copy()
        except KeyError as e:
            missing = sorted(list(set(ids) - set(cells_all_uid.index.astype(str))))
            raise KeyError(
                f"Some cell_uid from norm table are missing in cells_all for group '{group_name}'. "
                f"Examples: {missing[:10]}"
            ) from e

        # Reorder raw/arcsinh to match norm order
        raw_tbl = raw_tbl.loc[ids]

        arcs_tbl = None
        if arcsinh_tables is not None and group_name in arcsinh_tables:
            arcs_tbl = require_cell_uid_index(
                arcsinh_tables[group_name], f"arcsinh_tables['{group_name}']"
            )
            arcs_tbl = arcs_tbl.loc[ids]

        # Marker columns
        norm_marker_cols = detect_marker_columns(norm_tbl)
        raw_marker_cols = detect_marker_columns(raw_tbl)

        # Align raw columns to norm markers by stripped names
        norm_names = [strip_prefix(c, intensity_prefix) for c in norm_marker_cols]
        raw_name_to_col = {
            strip_prefix(c, intensity_prefix): c for c in raw_marker_cols
        }

        raw_cols_aligned: List[str] = []
        for mn in norm_names:
            if mn not in raw_name_to_col:
                raise ValueError(
                    f"Marker '{mn}' present in norm but missing in raw for group '{group_name}'."
                )
            raw_cols_aligned.append(raw_name_to_col[mn])

        # Matrices
        X_norm, marker_names = extract_matrix_and_varnames(
            norm_tbl,
            norm_marker_cols,
            intensity_prefix=intensity_prefix,
            use_float32=use_float32,
        )
        X_raw, marker_names_raw = extract_matrix_and_varnames(
            raw_tbl,
            raw_cols_aligned,
            intensity_prefix=intensity_prefix,
            use_float32=use_float32,
        )

        if marker_names_raw != marker_names:
            raise ValueError(
                f"Marker ordering mismatch after alignment for group '{group_name}'."
            )

        # obs: metadata
        keep_obs_cols = [c for c in obs_cols if c in cells_subset.columns]
        obs = cells_subset[keep_obs_cols].copy()
        obs = coalesce_metadata_cols(obs)
        obs.index = pd.Index(ids, name="cell_uid")

        # Enforce obs dtypes for h5ad writing
        obs = enforce_obs_schema(obs)

        # Spatial coords
        xcol, ycol = coords_cols
        if xcol not in cells_subset.columns or ycol not in cells_subset.columns:
            raise ValueError(f"Missing coords columns in cells_all: {coords_cols}")

        x = pd.to_numeric(cells_subset.loc[ids, xcol], errors="coerce").to_numpy()
        y = pd.to_numeric(cells_subset.loc[ids, ycol], errors="coerce").to_numpy()

        spatial = np.vstack([x, y]).T
        if use_float32:
            spatial = spatial.astype(np.float32, copy=False)

        # Also store coords in obs for convenience
        obs["X_centroid"] = x
        obs["Y_centroid"] = y

        # Build AnnData
        adata = ad.AnnData(
            X=X_norm,
            obs=obs,
            var=pd.DataFrame(index=pd.Index(marker_names, name="marker")),
        )

        # Layers
        adata.layers["raw"] = X_raw

        if arcs_tbl is not None:
            arcs_marker_cols = detect_marker_columns(arcs_tbl)
            arcs_name_to_col = {
                strip_prefix(c, intensity_prefix): c for c in arcs_marker_cols
            }

            arcs_cols_aligned: List[str] = []
            for mn in marker_names:
                if mn not in arcs_name_to_col:
                    raise ValueError(
                        f"arcsinh table missing marker '{mn}' for group '{group_name}'."
                    )
                arcs_cols_aligned.append(arcs_name_to_col[mn])

            X_arc, _ = extract_matrix_and_varnames(
                arcs_tbl,
                arcs_cols_aligned,
                intensity_prefix=intensity_prefix,
                use_float32=use_float32,
            )
            adata.layers["arcsinh"] = X_arc

        adata.obsm["spatial"] = spatial

        # Placeholders for downstream phenotyping
        # - cellset is a label; we keep as category for memory efficiency
        # - cluster_init/final MUST be categorical (even if all missing) to avoid h5py object->string issues
        adata.obs["cellset"] = pd.Categorical(["Unassigned"] * adata.n_obs)
        adata.obs["cluster_init"] = pd.Categorical([np.nan] * adata.n_obs)
        adata.obs["cluster_final"] = pd.Categorical([np.nan] * adata.n_obs)

        # Optional: drop cells all-NaN in BOTH raw and norm
        if drop_all_nan_cells:
            raw_df = pd.DataFrame(
                adata.layers["raw"], index=adata.obs_names, columns=adata.var_names
            )
            norm_df = pd.DataFrame(
                adata.X, index=adata.obs_names, columns=adata.var_names
            )
            keep = ~(raw_df.isna().all(axis=1) & norm_df.isna().all(axis=1))
            if keep.sum() != adata.n_obs:
                adata = adata[keep.to_numpy()].copy()

        # Optional: drop markers all-NaN in raw
        if drop_all_nan_markers:
            raw_df = pd.DataFrame(
                adata.layers["raw"], index=adata.obs_names, columns=adata.var_names
            )
            keep_vars = ~raw_df.isna().all(axis=0)
            if keep_vars.sum() != adata.n_vars:
                dropped = adata.var_names[~keep_vars.to_numpy()].tolist()
                adata = adata[:, keep_vars.to_numpy()].copy()
                print(
                    f"[INFO] Dropped {len(dropped)} markers with all-NaN values in raw "
                    f"for group '{group_name}': {dropped}"
                )

        # Minimal metadata in .uns
        adata.uns["grouping"] = str(grouping).lower().strip()
        adata.uns["group_name"] = str(group_name)
        adata.uns["coords_cols"] = list(coords_cols)
        adata.uns["intensity_prefix"] = intensity_prefix

        out[group_name] = adata

    return out


def write_anndata_dict(
    adata_dict: Dict[str, ad.AnnData],
    outdir: str,
    prefix: str,
    compression: Optional[str] = "gzip",
) -> Dict[str, str]:
    """
    Save each AnnData to disk as .h5ad and return a dict {group_name: filepath}.

    Parameters
    ----------
    adata_dict
        Dict of AnnData objects per group.
    outdir
        Output directory.
    prefix
        Prefix for output filenames.
    compression
        Compression method for .h5ad (e.g., "gzip", "lzf", or None).
        Note: compression is not related to the "non-string objects to strings" error.
        That error is about incompatible dtypes, not compression.

    Returns
    -------
    Dict[str, str]
        group_name -> output .h5ad path
    """
    import os

    os.makedirs(outdir, exist_ok=True)
    paths: Dict[str, str] = {}

    for group_name, adata in adata_dict.items():
        # Final safety pass for older anndata/h5py stacks
        _make_h5ad_compatible_inplace(adata)

        safe = (
            str(group_name)
            .replace(os.sep, "_")
            .replace(" ", "_")
            .replace("|", "__")
            .replace("=", "-")
        )
        path = os.path.join(outdir, f"{prefix}__{safe}.h5ad")

        adata.write_h5ad(path, compression=compression)
        paths[group_name] = path

    return paths
