"""
Load Visiopharm vessel skeleton exports and merge with metadata.

Visiopharm multi-study TSV structure
-------------------------------------
  Study level 4 → Experiment   (optionally renamed via experiment_name_map)
  Study level 5 → Patient
  Name          → ROI label     (via regex: e.g. "ROI5_HECG..." → "ROI5")

Two file types per ROI
  *_objects.tsv  – one row per detected vessel (centroid, area, LEN, RAM, ENDS)
  *_image.tsv    – one row per ROI/image      (Total number Vessels)

Confocal Microscopy Unit – CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
"""

from __future__ import annotations

import glob
import os
import re
from typing import Dict, Optional, Tuple

import pandas as pd


_ROI_RE = re.compile(r"(ROI\s*\d+)", re.IGNORECASE)


def _extract_roi_label(name: str) -> str:
    """Return 'ROI{N}' from a Visiopharm Name field (removes internal spaces)."""
    m = _ROI_RE.search(str(name))
    return re.sub(r"\s+", "", m.group(1)).upper() if m else str(name)


def load_vessels_visiopharm(
    data_dir: str,
    metadata_path: str,
    subject_level_name: str = "Patient",
    experiment_name_map: Optional[Dict[str, str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load Visiopharm vessel skeleton TSVs from a directory tree and merge metadata.

    Expected tree::

        data_dir/
          {experiment}/{patient}/{roi_name}_objects.tsv
          {experiment}/{patient}/{roi_name}_image.tsv

    Parameters
    ----------
    data_dir : str
        Root directory for one marker run (e.g. ``data_jdenicolas/data_vessels/cd31``).
    metadata_path : str
        Path to metadata Excel or CSV.  Must contain at least the columns
        ``Experiment`` and ``subject_level_name``.
    subject_level_name : str
        Column in metadata that holds subject IDs (default ``"Patient"``).
        Renamed to ``"Patient"`` internally for downstream consistency.
    experiment_name_map : dict, optional
        Maps Study level 4 values to the metadata Experiment column values.
        Example: ``{"crystal 1": "C1", "crystal 2": "C2", "piloto": "Pilot"}``.
        Unmatched keys are kept as-is.

    Returns
    -------
    objects_df : pd.DataFrame
        One row per detected vessel.  Columns include ``Experiment``, ``Patient``,
        ``ROI``, ``Centroid X`` (µm, signed), ``Centroid Y`` (µm, signed),
        vessel metrics, and all metadata columns.
    image_df : pd.DataFrame
        One row per ROI/image.  Columns include ``Experiment``, ``Patient``,
        ``ROI``, ``Total number Vessels``, and all metadata columns.
    """
    experiment_name_map = experiment_name_map or {}

    obj_files = sorted(
        glob.glob(os.path.join(data_dir, "**", "*_objects.tsv"), recursive=True)
    )
    img_files = sorted(
        glob.glob(os.path.join(data_dir, "**", "*_image.tsv"), recursive=True)
    )

    if not obj_files:
        raise FileNotFoundError(f"No *_objects.tsv files found under: {data_dir}")

    # ── Load metadata ────────────────────────────────────────────────────────
    if str(metadata_path).endswith((".xlsx", ".xls")):
        meta = pd.read_excel(metadata_path)
    else:
        meta = pd.read_csv(metadata_path)

    if subject_level_name != "Patient" and subject_level_name in meta.columns:
        meta = meta.rename(columns={subject_level_name: "Patient"})

    meta["Patient"]    = meta["Patient"].astype(str).str.strip()
    meta["Experiment"] = meta["Experiment"].astype(str).str.strip()
    extra_meta_cols    = [c for c in meta.columns if c not in ("Experiment", "Patient")]

    # ── TSV reader (shared for objects and image files) ──────────────────────
    def _read(f: str) -> pd.DataFrame:
        df = pd.read_csv(f, sep="\t")
        if "Study level 4" in df.columns:
            df["Experiment"] = (
                df["Study level 4"]
                .astype(str)
                .str.strip()
                .map(lambda x: experiment_name_map.get(x, x))
            )
        if "Study level 5" in df.columns:
            df["Patient"] = df["Study level 5"].astype(str).str.strip()
        if "Name" in df.columns:
            df["ROI"] = df["Name"].astype(str).map(_extract_roi_label)
        return df

    objects_df = pd.concat([_read(f) for f in obj_files], ignore_index=True)
    image_df   = pd.concat([_read(f) for f in img_files],  ignore_index=True)

    # ── Merge metadata ───────────────────────────────────────────────────────
    merge_key = ["Experiment", "Patient"]
    meta_slim = meta[merge_key + extra_meta_cols]

    objects_df = objects_df.merge(meta_slim, on=merge_key, how="left")
    image_df   = image_df.merge(meta_slim,   on=merge_key, how="left")

    print(
        f"[Vessels loader] {len(obj_files)} object files  → {len(objects_df):,} vessels"
    )
    print(
        f"[Vessels loader] {len(img_files)} image files   → {len(image_df):,} ROIs"
    )
    unmapped = objects_df[objects_df[extra_meta_cols[0]].isna()]["Patient"].unique() \
        if extra_meta_cols else []
    if len(unmapped):
        print(f"[Vessels loader] WARNING: {len(unmapped)} patients not found in metadata: "
              f"{list(unmapped)[:8]}")

    return objects_df, image_df
