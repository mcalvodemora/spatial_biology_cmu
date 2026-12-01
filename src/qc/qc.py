"""Script qc.py"""

"""
MACSima spatial pipeline - Quality control (QC) utilities.

This module provides QC/traceability tables to interpret missing values correctly when
different experiments/patients were acquired with different marker panels.

Key concepts:
- Marker presence (panel traceability) must come from raw TSV structure (column existence),
  not from the concatenated dataframe where all markers appear as superset columns.
- NaN QC should be computed ONLY for markers that were present in the panel for each ROI.

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
Last Update December 2025
"""

import os
import glob
import pandas as pd


def load_marker_presence_from_processed(processed_folder):
    """
    Load per-patient marker presence tables generated during preprocessing.

    During preprocessing, each patient writes:
        <patient>_marker_presence_raw.csv
    inside:
        processed_folder/<experiment>/<patient>/

    This function searches recursively for all such files and concatenates them into a single
    marker presence dataframe.

    Parameters
    ----------
    processed_folder : str
        Root processed directory (experiment/patient level).
        Example: "data/processed/Low dilatation".

    Returns
    -------
    pandas.DataFrame
        Long dataframe with one row per ROI-marker combination indicating panel presence:
            - Experiment, Patient, Tissue, MACSima ROI, marker, present

    Notes
    -----
    - This is the ground-truth panel definition derived from the raw TSV exports.
    - This table should be used to disambiguate:
        * marker not in panel (no row in presence table)
        * marker in panel but missing values (row exists + NaN QC high)
    """
    pattern = os.path.join(processed_folder, "**", "*_marker_presence_raw.csv")
    files = glob.glob(pattern, recursive=True)

    if not files:
        return pd.DataFrame(columns=["Experiment", "Patient", "Tissue", "MACSima ROI", "marker", "present"])

    _str_cols = {"Experiment": str, "Patient": str, "Tissue": str, "MACSima ROI": str, "marker": str}
    dfs = [pd.read_csv(f, dtype=_str_cols, keep_default_na=False) for f in files]
    return pd.concat(dfs, ignore_index=True).drop_duplicates()


def apply_marker_exclusions_to_presence(presence_df, experiment_marker_exclusions):
    """
    Remove excluded markers from the panel definition of the given experiments.

    An excluded marker was acquired but is not interpretable in that experiment
    (e.g. the staining failed), so from here on it must behave exactly like a
    marker that was never in the panel: its column is not selected for that
    experiment's groups, no z-score stats are computed from it, and it reaches
    the GMM as NaN.

    That last point is the reason this exists. Flagging the cells as NaN in
    cells_all is not enough on its own: while the marker stays in the panel, the
    column is still selected and normalized, and normalizing an all-NaN column
    yields z=0 for every cell (std is not finite). The GMM fit drops NaN but
    keeps zeros, so those cells would enter the fit as a point mass at 0 and
    shift the threshold of the experiments where the marker DOES work.

    Parameters
    ----------
    presence_df : pandas.DataFrame
        Marker presence table, as returned by load_marker_presence_from_processed.
    experiment_marker_exclusions : dict
        {experiment_name: [marker, ...]}, matching the config key of the same name.
        Marker names must be the cleaned names (as in marker_presence_table.csv).

    Returns
    -------
    pandas.DataFrame
        Copy of presence_df with present=False on the excluded (experiment, marker)
        pairs. Returned unchanged when there is nothing to exclude.
    """
    if not experiment_marker_exclusions or presence_df.empty:
        return presence_df

    out = presence_df.copy()
    for exp, markers in experiment_marker_exclusions.items():
        for m in markers or []:
            hit = (
                (out["Experiment"].astype(str) == str(exp))
                & (out["marker"].astype(str) == str(m))
            )
            n_rois = int(hit.sum())
            if n_rois == 0:
                print(f"[WARN] experiment_marker_exclusions: '{m}' is not in the panel of "
                      f"'{exp}' — nothing to exclude. Check the spelling against "
                      f"qc/marker_presence_table.csv.")
                continue
            out.loc[hit, "present"] = False
            print(f"[FILTER] {exp}: '{m}' removed from the panel ({n_rois} ROI entries) — "
                  f"excluded from normalization and from GMM fitting.")
    return out


def marker_nan_qc(cells_df, presence_df):
    """
    Compute missing-value QC metrics for cell-level intensity markers, restricted to true panel presence.

    For each (Experiment, Patient, Tissue, MACSima ROI, marker) combination that is present in the
    panel (as defined by `presence_df`), this function computes:
    - n: number of rows (cells) contributing values
    - n_nan: number of missing values (NaN) after numeric coercion
    - nan_frac: fraction of missing values (n_nan / n)

    Parameters
    ----------
    cells_df : pandas.DataFrame
        Wide cell-level dataframe containing metadata columns and biomarker intensity columns.
        Expected metadata columns:
            - "Experiment", "Patient", "Tissue", "MACSima ROI"
        Expected marker columns prefix:
            - "Biomarker Intensity (Cell) - "
    presence_df : pandas.DataFrame
        Long marker presence table with columns:
            - Experiment, Patient, Tissue, MACSima ROI, marker, present
        Typically loaded with `load_marker_presence_from_processed()`.

    Returns
    -------
    pandas.DataFrame
        QC summary table with columns:
            - Experiment, Patient, Tissue, MACSima ROI, marker, n, n_nan, nan_frac

    Notes
    -----
    - Values are converted with `pd.to_numeric(..., errors="coerce")`; non-numeric entries are treated as NaN.
    - Markers not present in the panel for a given ROI are excluded by an inner merge against `presence_df`.
    """
    id_cols = ["Experiment", "Patient", "Tissue", "MACSima ROI"]
    marker_cols = [c for c in cells_df.columns if c.startswith("Biomarker Intensity (Cell) - ")]

    # Reshape to long format: one row per (cell, marker) for easy grouping
    long = cells_df.melt(
        id_vars=id_cols,
        value_vars=marker_cols,
        var_name="marker",
        value_name="intensity",
    )
    long["marker"] = long["marker"].str.replace("Biomarker Intensity (Cell) - ", "", regex=False)
    long["intensity"] = pd.to_numeric(long["intensity"], errors="coerce")

    # Keep only ROI-marker pairs that were truly present in the raw panel
    long = long.merge(
        presence_df[id_cols + ["marker"]],
        on=id_cols + ["marker"],
        how="inner",
    )

    qc = (
        long.groupby(id_cols + ["marker"])
            .agg(
                n=("intensity", "size"),
                n_nan=("intensity", lambda x: x.isna().sum()),
            )
            .reset_index()
    )
    qc["nan_frac"] = qc["n_nan"] / qc["n"]
    return qc
