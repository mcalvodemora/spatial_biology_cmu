"""
Export the numeric vessel results to a single multi-sheet Excel workbook.

Produces, per marker, two sheets so collaborators can rebuild any plot:

  {marker}_per_vessel : one row per detected vessel — raw morphology metrics,
                        coordinates, keep / mapping_ok flags and metadata.
  {marker}_per_ROI    : one row per ROI — analysed area, density, area fraction,
                        vessel counts, per-ROI morphology summaries and QC.

Everything is included (discarded vessels and excluded ROIs too), flagged so the
recipient can filter as they wish.  Column names carry explicit units.

Confocal Microscopy Unit – CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from analysis.vessels_analysis import _COL_AREA, _COL_LEN, _COL_RAM, _COL_ENDS

_ID_COLS = ["Experiment", "Patient", "Tissue", "ROI"]

# Visio raw metric → export name (with units).
_VESSEL_RENAME = {
    _COL_AREA:  "Vessel area (um2)",
    _COL_LEN:   "Skeleton major axis length (um)",
    _COL_RAM:   "Ramifications per vessel",
    _COL_ENDS:  "Ends per vessel",
    "Centroid X": "Centroid X (um)",
    "Centroid Y": "Centroid Y (um)",
}


def _present(df: pd.DataFrame, cols: List[str]) -> List[str]:
    return [c for c in cols if c in df.columns]


def _key(df: pd.DataFrame) -> List[str]:
    return [c for c in ["Experiment", "Patient", "ROI"] if c in df.columns]


def build_per_vessel(objects_df: pd.DataFrame, meta_cols: List[str]) -> pd.DataFrame:
    """One row per vessel: ids + metadata + morphology + coordinates + flags."""
    df = objects_df.copy()
    ids = _present(df, _ID_COLS)
    meta = [c for c in meta_cols if c in df.columns and c not in ids]
    metrics = _present(df, list(_VESSEL_RENAME))
    flags = _present(df, ["keep", "mapping_ok"])
    out = df[ids + meta + metrics + flags].rename(columns=_VESSEL_RENAME)
    return out.sort_values(_present(out, ["Experiment", "Patient", "ROI"])) \
              .reset_index(drop=True)


def build_per_roi(objects_df: pd.DataFrame, image_df: pd.DataFrame,
                  meta_cols: List[str]) -> pd.DataFrame:
    """One row per ROI: analysed area, density, area fraction, counts, morphology, QC."""
    key = _key(image_df)

    # ── Per-ROI aggregates over ALL detected vessels (totals) ────────────────
    tot = (objects_df.groupby(key, dropna=False)[_COL_AREA].size()
           .reset_index(name="n_vessels_total")) if key else pd.DataFrame()

    # ── Per-ROI aggregates over INCLUDED vessels (kept & validly mapped) ──────
    kept = objects_df
    if "keep" in kept.columns and "mapping_ok" in kept.columns:
        kept = kept[kept["keep"] & kept["mapping_ok"]]
    agg = pd.DataFrame()
    if key and not kept.empty:
        agg = (kept.groupby(key, dropna=False).agg(
                    sum_vessel_area_um2=(_COL_AREA, "sum"),
                    mean_vessel_area_um2=(_COL_AREA, "mean"),
                    median_vessel_area_um2=(_COL_AREA, "median"),
                    mean_skeleton_len_um=(_COL_LEN, "mean"),
                    mean_ramifications=(_COL_RAM, "mean"),
                    mean_ends=(_COL_ENDS, "mean"),
                    _sum_len_um=(_COL_LEN, "sum"),
                    _sum_ram=(_COL_RAM, "sum"),
                    _sum_ends=(_COL_ENDS, "sum"),
               ).reset_index())

    # ── Start from image_df (metadata + area + QC), merge the aggregates ──────
    roi = image_df.copy()
    if not tot.empty:
        roi = roi.merge(tot, on=key, how="left")
    if not agg.empty:
        roi = roi.merge(agg, on=key, how="left")

    for c in ["n_vessels_total", "sum_vessel_area_um2", "mean_vessel_area_um2",
              "median_vessel_area_um2", "mean_skeleton_len_um",
              "mean_ramifications", "mean_ends",
              "_sum_len_um", "_sum_ram", "_sum_ends"]:
        if c not in roi.columns:
            roi[c] = np.nan
    roi["n_vessels_total"] = roi["n_vessels_total"].fillna(0).astype(int)

    # ── Density / area fraction — only where the ROI was validly mapped ───────
    area = pd.to_numeric(roi.get("analyzed_area_um2"), errors="coerce")
    area = area.where(area > 0)
    ok = roi["mapping_ok"] if "mapping_ok" in roi.columns else True
    nkept = pd.to_numeric(roi.get("n_vessels_kept"), errors="coerce")
    roi["vessel_density_per_mm2"] = (nkept / (area / 1e6)).where(ok)
    roi["vessel_area_fraction_pct"] = (100.0 * roi["sum_vessel_area_um2"] / area).where(ok)

    # ── Length-normalised branching (ROI-level: Σcount / Σlength, per 100 µm) ──
    # Isolates topological complexity from vessel size. Computed as summed counts
    # over summed length (not the mean of per-vessel ratios) so short vessels with
    # a tiny denominator can't inflate the value.
    total_len = pd.to_numeric(roi["_sum_len_um"], errors="coerce")
    total_len = total_len.where(total_len > 0)
    roi["ram_per_100um"] = (100.0 * roi["_sum_ram"] / total_len).where(ok)
    roi["ends_per_100um"] = (100.0 * roi["_sum_ends"] / total_len).where(ok)

    # ── Select and order columns ─────────────────────────────────────────────
    ids = _present(roi, _ID_COLS)
    meta = [c for c in meta_cols if c in roi.columns and c not in ids]
    roi_area_col = next((c for c in roi.columns
                         if c.strip().lower().startswith("roi area")
                         and "microns" in c.lower()), None)
    if roi_area_col:
        roi = roi.rename(columns={roi_area_col: "ROI area original (um2)"})
    metrics = _present(roi, [
        "ROI area original (um2)", "analyzed_area_um2", "annotation_type",
        "n_vessels_total", "n_vessels_kept", "n_vessels_discarded",
        "vessel_density_per_mm2", "vessel_area_fraction_pct",
        "sum_vessel_area_um2", "mean_vessel_area_um2", "median_vessel_area_um2",
        "mean_skeleton_len_um", "mean_ramifications", "mean_ends",
        "ram_per_100um", "ends_per_100um",
        "pct_aligned", "mapping_ok",
    ])
    rename = {
        "analyzed_area_um2": "Analyzed area (um2)",
        "annotation_type": "Annotation type",
        "n_vessels_total": "N vessels total",
        "n_vessels_kept": "N vessels kept",
        "n_vessels_discarded": "N vessels discarded",
        "vessel_density_per_mm2": "Vessel density (vessels/mm2)",
        "vessel_area_fraction_pct": "Vessel area fraction (%)",
        "sum_vessel_area_um2": "Sum vessel area (um2)",
        "mean_vessel_area_um2": "Mean vessel area (um2)",
        "median_vessel_area_um2": "Median vessel area (um2)",
        "mean_skeleton_len_um": "Mean skeleton length (um)",
        "mean_ramifications": "Mean ramifications",
        "mean_ends": "Mean ends",
        "ram_per_100um": "Ramifications per 100um",
        "ends_per_100um": "Ends per 100um",
        "pct_aligned": "Mapping aligned (%)",
        "mapping_ok": "Mapping OK",
    }
    out = roi[ids + meta + metrics].rename(columns=rename)
    return out.sort_values(_present(out, ["Experiment", "Patient", "ROI"])) \
              .reset_index(drop=True)


def write_vessels_excel(
    results: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]],
    out_path: str,
    meta_cols: List[str],
) -> None:
    """
    Write one workbook with, per marker, a per-vessel and a per-ROI sheet.

    results : {marker_name: (objects_df, image_df)} — the geofiltered tables.
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as xl:
        for marker, (objects_df, image_df) in results.items():
            tag = str(marker).lower().replace(" ", "_")
            build_per_vessel(objects_df, meta_cols).to_excel(
                xl, sheet_name=f"{tag}_per_vessel"[:31], index=False)
            build_per_roi(objects_df, image_df, meta_cols).to_excel(
                xl, sheet_name=f"{tag}_per_ROI"[:31], index=False)
    print(f"[Vessels] Numeric results workbook → {out_path}")
