"""Script data_preprocessing.py"""

"""
MACSima spatial pipeline - Data preprocessing.

Supports two data sources:
  - Visiopharm: TSV files exported from Visiopharm (per_object / per_image).
  - QuPath:     CSV files exported from QuPath (*SC_intensity.csv, one per ROI).

Folder structure (both sources):
  base_folder/{experiment}/{subject}/[any_subfolders]/
    Visiopharm → per_object/*.tsv  +  per_image/*.tsv
    QuPath     → *SC_intensity.csv

The subject column is always stored internally as "Patient" for downstream
consistency, regardless of whether subject_level_name is "Patient" or "Mouse".

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
Last Update April 2026
"""

import os
import glob
import re
import pandas as pd
from typing import Optional


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

# Unambiguous fluorochrome suffixes: compound names (with hyphen/number) are safe to strip alone.
# Bare short names (PE, APC, FITC) are NOT stripped alone — they ARE the marker name after
# the AF prefix is removed (see _clean_marker_name).
_FLUORO_RE = re.compile(
    r"\s+(?:Alexa(?:\s+Fluor)?\s*\d+|AF\d+|"           # Alexa 488, AF488
    r"APC-[A-Z][A-Z0-9]*|PE-[A-Z][A-Z0-9]*|"           # APC-Cy7, PE-Cy5 (compound only)
    r"BV\d+|PerCP(?:-[A-Z0-9.]+)*|"                     # BV421, PerCP-Cy5.5
    r"Pacific\s+(?:Blue|Orange|Green)|Cy\d+)$",
    re.IGNORECASE,
)

# Clone/lot code (contains a digit) optionally followed by a bare fluorochrome name.
# Stripping the fluorochrome only when a clone code precedes it avoids false positives
# on names like "AF PE" where "PE" is part of the actual marker name.
_CLONE_RE = re.compile(
    r"\s+[A-Z][A-Z0-9]*\d[A-Z0-9]*(?:\s+(?:APC|PE|FITC|DAPI))?$"
)

def _clean_marker_name(marker: str) -> str:
    """Apply standard canonicalisation rules to a raw marker name."""
    marker = re.sub(r"^AF\s+(?=FITC|PE|APC)", "", marker)         # "AF FITC/PE/APC" → "FITC/PE/APC"
    marker = re.sub(r"\s+\((?:[A-Za-z_\s]+\s+)?C\d+\)$", "", marker)  # "(FITC C2)", "(PE C0)", "(C7)"
    marker = re.sub(r"_Cytoplasmic$", "", marker, flags=re.IGNORECASE)
    marker = re.sub(r"\s+C\d+$",      "", marker, flags=re.IGNORECASE)
    marker = _FLUORO_RE.sub("", marker)   # Alexa 488, APC-Cy7, PE-Cy5, BV421…
    marker = _CLONE_RE.sub("", marker)    # IC5868A APC, REA835, N418…
    return marker.strip()


def apply_marker_aliases(df: pd.DataFrame, marker_aliases: dict) -> pd.DataFrame:
    """
    Rename intensity columns according to a user-supplied alias map.

    Applied AFTER _clean_marker_name canonicalization. Use this to unify marker
    names that the automatic canonicalization cannot resolve (e.g. "CD8a" → "CD8",
    "HLA_DR" → "HLA-DR", "CD45 5B1" → "CD45").

    If the destination column already exists in df (e.g. because one image has
    both "CD8" and "CD8a"), the two are coalesced row-wise (first non-null wins)
    and the source column is dropped.

    Parameters
    ----------
    df : pd.DataFrame
        Cell-level dataframe with "Biomarker Intensity (Cell) - " columns.
    marker_aliases : dict
        {cleaned_source_name: unified_target_name} mapping from config.yaml.
        Keys must match the name AFTER _clean_marker_name has been applied.

    Returns
    -------
    pd.DataFrame
        Dataframe with renamed/coalesced intensity columns.
    """
    if not marker_aliases:
        return df

    prefix = "Biomarker Intensity (Cell) - "
    df = df.copy()

    for src_name, dst_name in marker_aliases.items():
        src_col = f"{prefix}{src_name}"
        dst_col = f"{prefix}{dst_name}"
        if src_col not in df.columns:
            continue
        if dst_col in df.columns:
            df[dst_col] = df[dst_col].combine_first(df[src_col])
            df.drop(columns=[src_col], inplace=True)
        else:
            df.rename(columns={src_col: dst_col}, inplace=True)

    return df


def _apply_aliases_to_presence(presence_rows: list, marker_aliases: dict) -> list:
    """Apply marker_aliases to the 'marker' field of presence_rows dicts."""
    if not marker_aliases:
        return presence_rows
    return [
        {**row, "marker": marker_aliases.get(row["marker"], row["marker"])}
        for row in presence_rows
    ]


def parse_region_file(region_file_path: str) -> dict:
    """
    Parse a region.txt file into a {marker: region} mapping.

    File format (one entry per line):
        {MARKER_NAME}-{region}
    Example:
        CD3-nucleus
        FoxP3-nucleus
        CD68-cytoplasm

    Lines starting with '#' and blank lines are ignored.
    The split is on the LAST '-' to support marker names that contain hyphens
    (e.g. HLA-DR-nucleus → marker='HLA-DR', region='nucleus').

    Parameters
    ----------
    region_file_path : str
        Path to region.txt.

    Returns
    -------
    dict
        {marker_name: region_name} — region names are lower-cased.
    """
    region_map = {}
    with open(region_file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            idx = line.rfind("-")
            if idx < 0:
                continue
            marker = line[:idx].strip()
            region = line[idx + 1:].strip().lower()
            if marker and region:
                region_map[marker] = region
    return region_map


# ---------------------------------------------------------------------------
# Visiopharm helpers
# ---------------------------------------------------------------------------

def _filter_vessel_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows that correspond to vessel objects (Visiopharm)."""
    if df.empty:
        return df
    col_flag = "Object Info Vessels - ROIName"
    if col_flag not in df.columns:
        return df.iloc[0:0].copy()
    mask = df[col_flag].notna()
    core_cols = [c for c in ["Vessels Area", "Total number Vessels"] if c in df.columns]
    if core_cols:
        mask = mask & df[core_cols].notna().any(axis=1)
    return df.loc[mask].copy()


def _filter_cell_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows that correspond to cell objects (Visiopharm)."""
    if df.empty:
        return df
    col_flag = "Object Info Cell - ROIName"
    if col_flag not in df.columns:
        return df.iloc[0:0].copy()
    bio_cols = [c for c in df.columns if c.startswith("Biomarker Intensity (Cell) - ")]
    mask = df[col_flag].notna()
    if mask.any():
        # Normal case: ROI regions defined → use ROIName presence as primary filter
        if bio_cols:
            mask = mask & df[bio_cols].notna().any(axis=1)
    else:
        # Visiopharm exports "NA" when no ROI regions are defined; pandas reads
        # "NA" as float NaN, making the entire column NaN. Fall back to identifying
        # cell rows by the presence of at least one biomarker intensity value.
        if bio_cols:
            mask = df[bio_cols].notna().any(axis=1)
        else:
            mask = pd.Series(True, index=df.index)
    return df.loc[mask].copy()


def process_data(df):
    """
    Clean and standardise a Visiopharm-exported dataframe.

    - Normalises ROI name labels in "Object Info Cell/Vessels - ROIName":
        "Default" → "Stroma", "ROI002" → "Tumor", "ROI003" → "Vessel"
    - Removes "Study level*" columns.
    - Removes a fixed set of unwanted metadata and analysis-specific columns.
    """
    study_level_cols = [col for col in df.columns if col.startswith("Study level")]

    # Pandas converts the Visiopharm "NA" string to float NaN by default.
    # When all rows have "NA" (no ROI regions defined), the column is inferred
    # as float64 and .str accessor fails. Cast to object first to be safe.
    for _roi_col in ("Object Info Cell - ROIName", "Object Info Vessels - ROIName"):
        if _roi_col in df.columns and not pd.api.types.is_object_dtype(df[_roi_col]):
            df[_roi_col] = df[_roi_col].astype(object)

    if "Object Info Cell - ROIName" in df.columns:
        df["Object Info Cell - ROIName"] = df["Object Info Cell - ROIName"].str.replace("Default", "Stroma", regex=False)
        df["Object Info Cell - ROIName"] = df["Object Info Cell - ROIName"].str.replace("ROI002",  "Tumor",  regex=False)
        df["Object Info Cell - ROIName"] = df["Object Info Cell - ROIName"].str.replace("ROI003",  "Vessel", regex=False)
    elif "Object Info Vessels - ROIName" in df.columns:
        df["Object Info Vessels - ROIName"] = df["Object Info Vessels - ROIName"].str.replace("Default", "Stroma", regex=False)
        df["Object Info Vessels - ROIName"] = df["Object Info Vessels - ROIName"].str.replace("ROI002",  "Tumor",  regex=False)
        df["Object Info Vessels - ROIName"] = df["Object Info Vessels - ROIName"].str.replace("ROI003",  "Vessel", regex=False)

    columns_to_remove = [
        "Name", "Image", "LayerData",
        "Object Info Vessels - ROIType", "Object Info Cell - ROIType",
        "Object Info Vessels - LabelType", "Object Info Cell - LabelType",
        "Object Info Cell - LabelName", "Object Info Vessels - LabelName",
    ]
    columns_to_remove_if_exists = [
        "Cell-to-Tumor Border Distance (Outside Cells, µm)",
        "Cell-to-Tumor Border Distance Inside Cells, µm)",
        "Position Coordinates X (microns)",
        "Position Coordinates Y (microns)",
        "Biomarker Intensity (Cell) - Type",
        "Biomarker Intensity (Cell) - Bright(R)",
        "Biomarker Intensity (Cell) - Bright(G)",
        "Biomarker Intensity (Cell) - Bright(B)",
        "Last APP",
    ]
    df.drop(columns=columns_to_remove,           errors="ignore", inplace=True)
    df.drop(columns=study_level_cols,            errors="ignore", inplace=True)
    df.drop(columns=columns_to_remove_if_exists, errors="ignore", inplace=True)
    return df


def standardize_cell_marker_names(df):
    """
    Collapse synonym Visiopharm intensity columns into canonical names.

    Canonicalisation rules applied to "Biomarker Intensity (Cell) - {marker}":
      - Remove "_Cytoplasmic" suffix
      - Remove trailing " C<digit>" channel identifiers
      - Remove trailing REA/REAL antibody codes + digits
    Multiple synonym columns are coalesced row-wise (first non-null wins).
    The input dataframe is modified in-place.
    """
    prefix = "Biomarker Intensity (Cell) - "
    intensity_cols = [c for c in df.columns if c.startswith(prefix)]
    if not intensity_cols:
        return

    canon_map = {}
    for col in intensity_cols:
        marker      = col[len(prefix):]
        marker_clean = _clean_marker_name(marker)
        canon_col   = f"{prefix}{marker_clean}"
        canon_map.setdefault(canon_col, []).append(col)

    for canon_col, cols in canon_map.items():
        cols = [c for c in cols if c in df.columns]
        if not cols:
            continue
        merged = df[canon_col] if canon_col in df.columns else pd.Series(index=df.index, dtype="float64")
        for c in cols:
            if c == canon_col:
                continue
            merged = merged.combine_first(df[c])
        df[canon_col] = merged
        drop_cols = [c for c in cols if c != canon_col]
        if drop_cols:
            df.drop(columns=drop_cols, inplace=True, errors="ignore")


def apply_region_selection_visiopharm(
    df: pd.DataFrame,
    region_map: dict,
    default_region: str = "Cell",
) -> pd.DataFrame:
    """
    Select the right intensity compartment per marker for Visiopharm data.

    For markers listed in region_map with a region different from default_region,
    copies "Biomarker Intensity ({region}) - {marker}" into
    "Biomarker Intensity (Cell) - {marker}" so downstream code always finds
    the standard "Biomarker Intensity (Cell) - " prefix.

    Parameters
    ----------
    df : pd.DataFrame
        Raw per-object dataframe from a Visiopharm TSV.
    region_map : dict
        {marker: region} mapping from parse_region_file().
    default_region : str
        Region used when a marker is not listed in region_map (default "Cell").
    """
    df = df.copy()
    for marker, region in region_map.items():
        region_cap  = region.strip().title()                    # "nucleus" → "Nucleus"
        default_cap = default_region.strip().title()
        if region_cap.lower() == default_cap.lower():
            continue  # already the default column — no change needed

        source_col = f"Biomarker Intensity ({region_cap}) - {marker}"
        target_col = f"Biomarker Intensity (Cell) - {marker}"

        if source_col in df.columns:
            df[target_col] = df[source_col]
        else:
            print(f"[WARN] region.txt: '{region}' for '{marker}' but '{source_col}' not found in data.")
    return df


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def load_patient_metadata(
    metadata_path: str,
    subject_level_name: str = "Patient",
    roi_column: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load the experiment metadata table (Excel or CSV).

    Required columns: "Experiment" + subject_level_name.
    "Tissue" and roi_column are optional.

    Parameters
    ----------
    metadata_path : str
        Path to the metadata file (.xlsx, .xls, .csv, .tsv).
    subject_level_name : str
        Name of the subject column in the file ("Patient" or "Mouse").
    roi_column : str | None
        Name of the ROI column in the file. If present, deduplicate on
        [Experiment, Patient, Tissue, roi_column] for ROI-level metadata.
    """
    if metadata_path.lower().endswith((".xlsx", ".xls")):
        meta = pd.read_excel(metadata_path)
    elif metadata_path.lower().endswith(".tsv"):
        meta = pd.read_csv(metadata_path, sep="\t")
    else:
        meta = pd.read_csv(metadata_path)

    required = ["Experiment", subject_level_name]
    missing  = [c for c in required if c not in meta.columns]
    if missing:
        raise ValueError(f"Metadata file is missing required columns: {missing}")

    # Normalise subject column to "Patient" for internal consistency
    if subject_level_name != "Patient":
        meta = meta.rename(columns={subject_level_name: "Patient"})

    # Standardise dtypes
    for c in meta.columns:
        meta[c] = meta[c].astype("string")

    # Deduplicate on the natural key
    dedup_cols = ["Experiment", "Patient"]
    if "Tissue" in meta.columns:
        dedup_cols.append("Tissue")
    if roi_column and roi_column in meta.columns:
        dedup_cols.append(roi_column)
    meta = meta.drop_duplicates(subset=dedup_cols)

    return meta


def merge_metadata(
    df: pd.DataFrame,
    meta_df: pd.DataFrame,
    on: Optional[list] = None,
    roi_column: Optional[str] = None,
) -> pd.DataFrame:
    """
    Left-join metadata into a cell/vessel dataframe.

    The merge key defaults to ["Experiment", "Patient"]. "Tissue" is added when
    present in both dataframes. If roi_column is set, it is matched against
    "MACSima ROI" in df for ROI-level metadata merging.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe to enrich (cells or vessels).
    meta_df : pd.DataFrame
        Metadata dataframe (output of load_patient_metadata).
    on : list | None
        Explicit merge key. If None, derived automatically.
    roi_column : str | None
        Name of the ROI column in meta_df. When set and "MACSima ROI" exists in
        df, the column is temporarily renamed to "MACSima ROI" for the merge.
    """
    if df.empty:
        return df

    meta_for_merge = meta_df.copy()

    if on is None:
        on = ["Experiment", "Patient"]
        if "Tissue" in df.columns and "Tissue" in meta_for_merge.columns:
            on = ["Experiment", "Patient", "Tissue"]
        if (roi_column and roi_column in meta_for_merge.columns
                and "MACSima ROI" in df.columns):
            meta_for_merge = meta_for_merge.rename(columns={roi_column: "MACSima ROI"})
            on = on + ["MACSima ROI"]

    for k in on:
        if k not in df.columns:
            raise ValueError(f"Cannot merge metadata: key '{k}' not in dataframe.")

    for k in on:
        df[k] = df[k].astype("string")
        if k in meta_for_merge.columns:
            meta_for_merge[k] = meta_for_merge[k].astype("string")

    return df.merge(meta_for_merge, on=on, how="left")


# ---------------------------------------------------------------------------
# Visiopharm pre-phenotyped loader (flat folder structure)
# ---------------------------------------------------------------------------

def load_visiopharm_precomputed(
    base_folder: str,
    processed_folder: str,
    meta_df: Optional[pd.DataFrame] = None,
    metadata_roi_column: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load pre-phenotyped Visiopharm TSVs for one subject.

    Handles exports where TSVs reside directly in the subject folder (or one
    tissue subfolder deep) rather than inside a per_object/ directory.

    Keeps only Positivity columns and bounding-box coordinates. Derives cell
    centroids from "Object info - Envelope left/right/top/bottom".

    Parameters
    ----------
    base_folder : str
        Raw data folder for one subject (e.g. data/raw/Exp1/Patient01).
    processed_folder : str
        Output folder for the processed CSV cache.
    meta_df : pd.DataFrame | None
        Pre-loaded metadata. If provided, merged into output.
    metadata_roi_column : str | None
        ROI column name in meta_df for ROI-level merging.
    """
    os.makedirs(processed_folder, exist_ok=True)

    subject    = os.path.basename(base_folder)
    experiment = os.path.basename(os.path.dirname(base_folder))

    all_dfs = []

    for root, _dirs, files in os.walk(base_folder):
        for fname in sorted(files):
            if not fname.endswith("_objects.tsv"):
                continue

            fpath = os.path.join(root, fname)
            df    = pd.read_csv(fpath, sep="\t", low_memory=False)
            df.columns = [re.sub(r" {2,}", " ", c) for c in df.columns]

            # Tissue from subfolder; "NA" when TSVs sit directly in patient folder.
            rel_dir = os.path.relpath(root, base_folder)
            tissue  = "NA" if rel_dir == "." else rel_dir.replace(os.sep, "_")

            # Derive ROI from filename (e.g. "ROI1" from "R1_ROI1_M21_objects.tsv")
            roi_match = re.search(r"(ROI\d+)", fname, re.IGNORECASE)
            roi       = roi_match.group(1) if roi_match else fname.replace("_objects.tsv", "")

            # ---- Centroid from bounding box ----
            env_l = pd.to_numeric(df.get("Object info - Envelope left",   pd.Series(dtype=float)), errors="coerce")
            env_r = pd.to_numeric(df.get("Object info - Envelope right",  pd.Series(dtype=float)), errors="coerce")
            env_t = pd.to_numeric(df.get("Object info - Envelope top",    pd.Series(dtype=float)), errors="coerce")
            env_b = pd.to_numeric(df.get("Object info - Envelope bottom", pd.Series(dtype=float)), errors="coerce")

            positivity_cols = [c for c in df.columns if c.startswith("Positivity")]
            out = df[positivity_cols].copy()

            out["X_centroid"]  = (env_l.values + env_r.values) / 2
            out["Y_centroid"]  = (env_t.values + env_b.values) / 2
            out["Experiment"]  = experiment
            out["Patient"]     = subject
            out["Tissue"]      = tissue
            out["MACSima ROI"] = roi

            all_dfs.append(out)

    cells_df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()

    if cells_df.empty:
        print(f"[WARN] No *_objects.tsv files found under {base_folder}")
        return cells_df

    for col in ["Experiment", "Patient", "Tissue", "MACSima ROI"]:
        cells_df[col] = cells_df[col].astype("string")

    if meta_df is not None:
        cells_df = merge_metadata(cells_df, meta_df, roi_column=metadata_roi_column)

    print(f"[INFO] Precomputed {experiment}/{subject} | cells={len(cells_df)}")
    cells_df.to_csv(
        os.path.join(processed_folder, f"{subject}_processed_cells_precomputed.csv"),
        index=False,
    )
    return cells_df


# ---------------------------------------------------------------------------
# QuPath pre-phenotyped helpers  (one CSV per ROI × phenotype)
# ---------------------------------------------------------------------------

def _parse_roi_from_qupath_phenotyped(fname: str) -> Optional[str]:
    """Extract the ROI label from a QuPath phenotyped filename.

    "ROI3.tif - ICG_... 1CD68+PE+.csv" → "ROI3"
    Returns None if the filename does not match the expected pattern.
    """
    m = re.match(r'^(ROI\d+)\.tif\b', fname, re.IGNORECASE)
    return m.group(1) if m else None


def _parse_phenotype_from_qupath_phenotyped(fname: str) -> str:
    """Extract the phenotype label from a QuPath phenotyped filename.

    Takes the part after the last ')' and strips:
      - surrounding whitespace
      - any leading QuPath hierarchy digit(s) (e.g. the '1' in '1CD68+PE+')

    "ROI3.tif - ... (Rack 01 Well A01 ROI 3) 1CD68+PE+.csv" → "CD68+PE+"
    """
    stem = fname[:-4] if fname.lower().endswith(".csv") else os.path.splitext(fname)[0]
    ph   = stem.split(")")[-1].strip() if ")" in stem else stem.split()[-1].strip()
    ph   = re.sub(r"^\d+", "", ph).strip()
    return ph


def _pick_most_specific_phenotype(labels: list) -> str:
    """Return the longest non-empty label; alphabetical on ties.

    Used to deduplicate cells that appear in multiple phenotype CSVs:
    a cell in both '1CD68+' and '1CD68+PE+' gets 'CD68+PE+' (the more
    specific, longer label).  Returns '' when all labels are empty/null.
    """
    cleaned = [
        str(v).strip() for v in labels
        if v is not None and str(v).strip() not in ("", "nan", "None")
    ]
    if not cleaned:
        return ""
    cleaned.sort(key=lambda z: (-len(z), z))
    return cleaned[0]


def load_qupath_phenotyped(
    base_folder: str,
    processed_folder: str,
    meta_df: Optional[pd.DataFrame] = None,
    metadata_roi_column: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load QuPath pre-phenotyped exports for one subject.

    Expects one tab-separated CSV per ROI × phenotype, named:
        {ROI}.tif - {image_name} ({rack_info}) {level}{phenotype}.csv
    e.g.: ROI3.tif - ICG_Ovart_TET2_17072025 (Rack 01 Well A01 ROI 3) 1CD68+PE+.csv

    Each CSV contains cells belonging to one phenotype for one ROI.
    A cell may appear in several CSVs (overlapping QuPath classifiers).
    The most specific (longest) non-empty label is kept per cell.
    Cells whose deduplication yields an empty label are assigned 'Unknown'.

    Only Object ID, centroid coordinates, and phenotype are kept —
    intensity columns are discarded (use data_source='qupath' +
    implement_phenotyping=true if you need intensities).

    Returns a dataframe with the standard pipeline columns:
        X_centroid, Y_centroid, phenotype,
        Experiment, Patient, Tissue, MACSima ROI
    """
    os.makedirs(processed_folder, exist_ok=True)

    subject    = os.path.basename(base_folder)
    experiment = os.path.basename(os.path.dirname(base_folder))

    # Group files by (tissue, roi)
    by_roi: dict = {}
    for root, _dirs, files in os.walk(base_folder):
        rel_dir = os.path.relpath(root, base_folder)
        tissue  = "NA" if rel_dir == "." else rel_dir.replace(os.sep, "_")
        for fname in sorted(files):
            if not fname.lower().endswith(".csv"):
                continue
            roi = _parse_roi_from_qupath_phenotyped(fname)
            if roi is None:
                continue
            by_roi.setdefault((tissue, roi), []).append(os.path.join(root, fname))

    if not by_roi:
        print(f"[WARN] No QuPath phenotyped CSVs found under {base_folder}")
        return pd.DataFrame()

    all_roi_dfs = []

    for (tissue, roi), files in sorted(by_roi.items()):
        parts = []

        for fpath in files:
            fname               = os.path.basename(fpath)
            phenotype_from_file = _parse_phenotype_from_qupath_phenotyped(fname)

            try:
                df = pd.read_csv(fpath, sep="\t", dtype=str, low_memory=False,
                                 encoding="utf-8-sig", keep_default_na=False, na_filter=False)
                if df.shape[1] <= 1:
                    df = pd.read_csv(fpath, sep=",", dtype=str, low_memory=False,
                                     encoding="utf-8-sig", keep_default_na=False, na_filter=False)
            except Exception as e:
                print(f"[WARN] Could not read {fpath}: {e}")
                continue

            # Locate columns by lowercased name (robust to BOM / spacing variants)
            col_lower = {c.strip().lower(): c for c in df.columns}
            col_id    = col_lower.get("object id")
            col_x     = next((c for k, c in col_lower.items() if "centroid x" in k), None)
            col_y     = next((c for k, c in col_lower.items() if "centroid y" in k), None)
            col_cls   = col_lower.get("classification")

            if col_id is None or col_x is None or col_y is None:
                print(f"[WARN] Missing required columns in {fname}, skipping.")
                continue

            classification = df[col_cls].values if col_cls else phenotype_from_file
            part = pd.DataFrame({
                "Object ID":      df[col_id].values,
                "X_centroid":     df[col_x].values,
                "Y_centroid":     df[col_y].values,
                "Classification": classification,
            })

            # Where Classification is empty, fall back to the filename-derived label
            empty = part["Classification"].str.strip().isin(["", "nan", "None"])
            part.loc[empty, "Classification"] = phenotype_from_file
            parts.append(part)

        if not parts:
            continue

        big = pd.concat(parts, ignore_index=True)

        # One row per cell: keep most specific phenotype across all CSVs
        merged = big.groupby("Object ID", as_index=False).agg(
            X_centroid     =("X_centroid",     "first"),
            Y_centroid     =("Y_centroid",     "first"),
            Classification =("Classification", lambda s: _pick_most_specific_phenotype(s.tolist())),
        )

        merged["phenotype"] = (
            merged["Classification"].str.strip()
            .replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})
        )
        merged["Experiment"]  = experiment
        merged["Patient"]     = subject
        merged["Tissue"]      = tissue
        merged["MACSima ROI"] = roi
        merged["X_centroid"]  = pd.to_numeric(merged["X_centroid"], errors="coerce")
        merged["Y_centroid"]  = pd.to_numeric(merged["Y_centroid"], errors="coerce")

        all_roi_dfs.append(merged.drop(columns=["Classification"]))
        print(f"[INFO] QuPath phenotyped {experiment}/{subject}/{roi} | cells={len(merged)}")

    if not all_roi_dfs:
        return pd.DataFrame()

    cells_df = pd.concat(all_roi_dfs, ignore_index=True)

    for col in ["Experiment", "Patient", "Tissue", "MACSima ROI"]:
        cells_df[col] = cells_df[col].astype("string")

    if meta_df is not None:
        cells_df = merge_metadata(cells_df, meta_df, roi_column=metadata_roi_column)

    out_path = os.path.join(processed_folder, f"{subject}_processed_cells_qupath_phenotyped.csv")
    cells_df.to_csv(out_path, index=False)
    print(f"[INFO] QuPath phenotyped {experiment}/{subject} | total cells={len(cells_df)}")
    return cells_df


# ---------------------------------------------------------------------------
# Top-level loader (dispatches to Visiopharm or QuPath)
# ---------------------------------------------------------------------------

def load_data_if_exists(
    base_folder: str,
    processed_folder: str,
    meta_path: Optional[str] = None,
    data_source: str = "visiopharm",
    subject_level_name: str = "Patient",
    region_map: Optional[dict] = None,
    default_region: str = "Cell",
    marker_aliases: Optional[dict] = None,
    clone_selection: Optional[dict] = None,
    precomputed: bool = False,
    metadata_roi_column: Optional[str] = None,
):
    """
    Load and aggregate single-cell data across all experiments and subjects.

    Traverses base_folder/{experiment}/{subject}/ and for each subject either
    loads cached processed CSVs or processes raw data from scratch.

    Parameters
    ----------
    base_folder : str
        Root directory with raw data (experiment/subject structure).
    processed_folder : str
        Root directory for cached processed CSVs.
    meta_path : str | None
        Path to metadata file. If None or not found, metadata merge is skipped.
    data_source : str
        "visiopharm" or "qupath".
    subject_level_name : str
        Second-level folder name ("Patient" or "Mouse"). Always normalised to
        "Patient" internally.
    region_map : dict | None
        {marker: region} from parse_region_file(). Pass {} or None to use defaults.
    default_region : str
        Compartment used for markers not listed in region_map.
    precomputed : bool
        If True, bypass the CSV cache and read phenotype assignments directly
        from raw files.  Behaviour depends on data_source:
          "visiopharm" → load_visiopharm_precomputed (Positivity cols only)
          "qupath"     → load_qupath_phenotyped (one CSV per ROI × phenotype)
    metadata_roi_column : str | None
        ROI column name in metadata for ROI-level merging.

    Returns
    -------
    cells_all : pd.DataFrame
    """
    region_map = region_map or {}

    meta_df = None
    if meta_path is not None and os.path.exists(meta_path):
        meta_df = load_patient_metadata(
            meta_path, subject_level_name, roi_column=metadata_roi_column
        )
        print(f"[INFO] Loaded metadata: {meta_path} | rows={len(meta_df)}")
    elif meta_path is not None:
        print(f"[WARN] Metadata file not found (skipping merge): {meta_path}")

    all_cells = []

    for experiment in os.listdir(base_folder):
        experiment_path = os.path.join(base_folder, experiment)
        if not os.path.isdir(experiment_path):
            continue

        for subject in os.listdir(experiment_path):
            raw_subject_path = os.path.join(experiment_path, subject)
            if not os.path.isdir(raw_subject_path):
                continue

            processed_subject_path = os.path.join(processed_folder, experiment, subject)

            if precomputed:
                # Always re-read from raw in precomputed mode — no stale cache.
                if data_source == "qupath":
                    cells_df = load_qupath_phenotyped(
                        base_folder=raw_subject_path,
                        processed_folder=processed_subject_path,
                        meta_df=meta_df,
                        metadata_roi_column=metadata_roi_column,
                    )
                else:
                    cells_df = load_visiopharm_precomputed(
                        base_folder=raw_subject_path,
                        processed_folder=processed_subject_path,
                        meta_df=meta_df,
                        metadata_roi_column=metadata_roi_column,
                    )
                all_cells.append(cells_df)
                continue

            cells_csv = os.path.join(processed_subject_path, f"{subject}_processed_cells.csv")

            if os.path.exists(cells_csv):
                print(f"Processed CSVs found for {experiment}/{subject}. Loading.")
                _cells = pd.read_csv(cells_csv)
                for _c in ["Experiment", "Patient", "Tissue", "MACSima ROI"]:
                    if _c in _cells.columns:
                        _cells[_c] = _cells[_c].fillna("NA")
                all_cells.append(_cells)
            else:
                print(f"Processed data missing for {experiment}/{subject}. Processing now.")
                if data_source == "qupath":
                    _, cells_df = load_qupath_data(
                        base_folder=raw_subject_path,
                        processed_folder=processed_subject_path,
                        meta_df=meta_df,
                        region_map=region_map,
                        default_region=default_region,
                        marker_aliases=marker_aliases,
                        clone_selection=clone_selection,
                    )
                else:  # visiopharm
                    _, cells_df = load_data(
                        base_folder=raw_subject_path,
                        processed_folder=processed_subject_path,
                        meta_df=meta_df,
                        region_map=region_map,
                        default_region=default_region,
                        marker_aliases=marker_aliases,
                    )
                all_cells.append(cells_df)

    cells_all = pd.concat(all_cells, ignore_index=True) if all_cells else pd.DataFrame()

    if not precomputed:
        # Cast intensity columns to numeric
        for c in [col for col in cells_all.columns if col.startswith("Biomarker Intensity")]:
            cells_all[c] = pd.to_numeric(cells_all[c], errors="coerce")
        for col in ["Experiment", "Patient", "Tissue", "MACSima ROI"]:
            if col in cells_all.columns:
                cells_all[col] = cells_all[col].astype("string")

        # Global metadata merge (catches subjects loaded from cache that may not
        # have metadata merged yet; main.py coalesces any resulting _x/_y columns).
        if meta_df is not None:
            cells_all = merge_metadata(cells_all, meta_df, roi_column=metadata_roi_column)

    return cells_all


# ---------------------------------------------------------------------------
# Visiopharm loader
# ---------------------------------------------------------------------------

def load_data(
    base_folder: str,
    processed_folder: str,
    meta_df: Optional[pd.DataFrame] = None,
    region_map: Optional[dict] = None,
    default_region: str = "Cell",
    marker_aliases: Optional[dict] = None,
):
    """
    Process Visiopharm exports for a single subject.

    Recursively searches base_folder for per_object/ and per_image/ directories
    at any depth. The folder immediately above per_object/ is used as the tissue
    name; if per_object/ is directly inside base_folder the tissue is "NA".

    Steps:
    1. Find all per_object/ directories recursively and extract tissue + ROI.
    2. Apply region selection (region_map) if provided.
    3. Clean columns (process_data) and harmonise marker names (standardize_cell_marker_names).
    4. Find all per_image/ directories, load and clean.
    5. Merge per_object and per_image tables.
    6. Split into vessels_df and cells_df and save processed CSVs.
    7. Save per-subject marker presence table.

    Parameters
    ----------
    base_folder : str
        Raw data folder for one subject (e.g. data/raw/Exp1/Patient01).
    processed_folder : str
        Output folder for processed CSVs (e.g. data/processed/Exp1/Patient01).
    meta_df : pd.DataFrame | None
        Pre-loaded metadata. If provided, merged into output dataframes.
    region_map : dict | None
        {marker: region} from parse_region_file().
    default_region : str
        Compartment used for markers not listed in region_map.
    """
    os.makedirs(processed_folder, exist_ok=True)
    region_map = region_map or {}

    subject    = os.path.basename(base_folder)
    experiment = os.path.basename(os.path.dirname(base_folder))

    data_list       = []
    image_data_list = []
    presence_rows   = []

    # ---- per_object: recursive search ----
    for root, dirs, files in os.walk(base_folder):
        if os.path.basename(root) != "per_object":
            continue

        # Path from base_folder to per_object gives tissue name
        rel        = os.path.relpath(root, base_folder)
        path_parts = rel.split(os.sep)
        # path_parts[-1] == "per_object"; everything before is the tissue path
        tissue = "_".join(path_parts[:-1]) if len(path_parts) > 1 else "NA"

        for fpath in glob.glob(os.path.join(root, "*.tsv")):
            df  = pd.read_csv(fpath, sep="\t", low_memory=False)
            # Visiopharm sometimes exports column names with multiple consecutive
            # spaces (e.g. "Position Coordinates X  Cell (microns)"). Collapse them.
            df.columns = [re.sub(r" {2,}", " ", c) for c in df.columns]
            roi = os.path.basename(fpath).replace("_objects.tsv", "")

            df["Experiment"]  = experiment
            df["Patient"]     = subject
            df["Tissue"]      = tissue
            df["MACSima ROI"] = roi

            # Apply compartment selection before standardisation
            if region_map:
                df = apply_region_selection_visiopharm(df, region_map, default_region)

            # Record marker presence (ground-truth panel for this ROI)
            for c in [c for c in df.columns if c.startswith("Biomarker Intensity (Cell) - ")]:
                marker_clean = _clean_marker_name(c.replace("Biomarker Intensity (Cell) - ", ""))
                presence_rows.append({
                    "Experiment": experiment,
                    "Patient":    subject,
                    "Tissue":     tissue,
                    "MACSima ROI": roi,
                    "marker":     marker_clean,
                    "present":    True,
                })

            data_list.append(df)

    # ---- per_image: recursive search ----
    for root, dirs, files in os.walk(base_folder):
        if os.path.basename(root) != "per_image":
            continue

        rel        = os.path.relpath(root, base_folder)
        path_parts = rel.split(os.sep)
        tissue     = "_".join(path_parts[:-1]) if len(path_parts) > 1 else "NA"

        for fpath in glob.glob(os.path.join(root, "*.tsv")):
            img_df = pd.read_csv(fpath, sep="\t", low_memory=False)
            img_df.columns = [re.sub(r" {2,}", " ", c) for c in img_df.columns]
            roi    = os.path.basename(fpath).replace("_image.tsv", "")

            img_df["Experiment"]  = experiment
            img_df["Patient"]     = subject
            img_df["Tissue"]      = tissue
            img_df["MACSima ROI"] = roi

            image_data_list.append(img_df)

    # ---- Concatenate per_object ----
    if data_list:
        patient_df = pd.concat(data_list, ignore_index=True)
        patient_df = process_data(patient_df)
        standardize_cell_marker_names(patient_df)
        patient_df = apply_marker_aliases(patient_df, marker_aliases or {})
        presence_rows = _apply_aliases_to_presence(presence_rows, marker_aliases or {})
    else:
        patient_df = pd.DataFrame()

    # ---- Concatenate per_image ----
    if image_data_list:
        patient_img_df = pd.concat(image_data_list, ignore_index=True)
        patient_img_df = process_data(patient_img_df)
    else:
        patient_img_df = pd.DataFrame()

    # ---- Merge per_object + per_image ----
    if not patient_df.empty and not patient_img_df.empty:
        patient_df = pd.merge(
            patient_df, patient_img_df,
            on=["Experiment", "Patient", "Tissue", "MACSima ROI"],
            how="outer",
        )
        patient_df.to_csv(
            os.path.join(processed_folder, f"{subject}_processed_mergedImageObject.csv"),
            index=False,
        )

    # ---- Save marker presence ----
    if presence_rows:
        pd.DataFrame(presence_rows).drop_duplicates().to_csv(
            os.path.join(processed_folder, f"{subject}_marker_presence_raw.csv"),
            index=False,
        )

    # ---- Split into vessels / cells ----
    general_cols  = ["Experiment", "Patient", "Tissue", "MACSima ROI", "Stroma Area (um2)", "Tumor Area (um2)"]
    vessel_rows   = _filter_vessel_rows(patient_df)
    cell_rows     = _filter_cell_rows(patient_df)
    vessels_cols  = [col for col in patient_df.columns if ("Vessels" in col) or ("Vessel" in col)]
    cells_cols    = [col for col in patient_df.columns if ("Cell" in col) or ("Cells" in col) or col.startswith("Biomarker Intensity (Cell) - ")]
    vessels_keep  = [c for c in (general_cols + vessels_cols) if c in vessel_rows.columns]
    cells_keep    = [c for c in (general_cols + cells_cols)   if c in cell_rows.columns]
    vessels_df    = vessel_rows[vessels_keep].copy() if not vessel_rows.empty else pd.DataFrame(columns=vessels_keep)
    cells_df      = cell_rows[cells_keep].copy()     if not cell_rows.empty  else pd.DataFrame(columns=cells_keep)

    print(f"[INFO] {experiment}/{subject} | vessels={len(vessels_df)} | cells={len(cells_df)}")

    if meta_df is not None:
        vessels_df = merge_metadata(vessels_df, meta_df)
        cells_df   = merge_metadata(cells_df,   meta_df)

    vessels_df.to_csv(os.path.join(processed_folder, f"{subject}_processed_vessels.csv"), index=False)
    cells_df.to_csv(  os.path.join(processed_folder, f"{subject}_processed_cells.csv"),   index=False)
    print(f"Processed data for {experiment}/{subject} saved successfully.")
    return vessels_df, cells_df


# ---------------------------------------------------------------------------
# QuPath loader
# ---------------------------------------------------------------------------

def load_qupath_data(
    base_folder: str,
    processed_folder: str,
    meta_df: Optional[pd.DataFrame] = None,
    region_map: Optional[dict] = None,
    default_region: str = "Cell",
    marker_aliases: Optional[dict] = None,
    clone_selection: Optional[dict] = None,
):
    """
    Process QuPath single-cell CSV exports for one subject.

    Recursively searches base_folder for files matching *SC_intensity.csv.
    Each file represents one ROI. The folder immediately containing the file
    (relative to base_folder) is used as the tissue name; if the file is
    directly inside base_folder the tissue is "NA".

    Column mapping:
      - "{MARKER}: {Region}: Mean" → "Biomarker Intensity (Cell) - {MARKER}"
        (region selected via region_map or default_region)
      - "Centroid X µm" → "Position Coordinates X Cell (microns)"
      - "Centroid Y µm" → "Position Coordinates Y Cell (microns)"

    ROI identification: extracted from the filename with the pattern "ROI(\d+)".
    Falls back to the filename stem if no match is found.

    Parameters
    ----------
    base_folder : str
        Raw data folder for one subject.
    processed_folder : str
        Output folder for processed CSVs.
    meta_df : pd.DataFrame | None
        Pre-loaded metadata. If provided, merged into output dataframe.
    region_map : dict | None
        {marker: region} from parse_region_file(). Use {} or None for defaults.
    default_region : str
        Compartment used for markers not listed in region_map.

    Returns
    -------
    vessels_df : pd.DataFrame   (always empty — QuPath has no vessel objects)
    cells_df   : pd.DataFrame
    """
    os.makedirs(processed_folder, exist_ok=True)
    region_map = region_map or {}

    subject    = os.path.basename(base_folder)
    experiment = os.path.basename(os.path.dirname(base_folder))

    # Regex to detect measurement columns: "{MARKER}: {Region}: {Statistic}"
    _col_pattern = re.compile(
        r"^(.+?):\s+(Nucleus|Cytoplasm|Membrane|Cell):\s+(.+)$",
        re.IGNORECASE,
    )

    all_cells     = []
    presence_rows = []

    for root, dirs, files in os.walk(base_folder):
        for fname in sorted(files):
            if not fname.lower().endswith(".csv"):
                continue

            filepath = os.path.join(root, fname)

            # Derive tissue from path relative to base_folder
            rel_dir = os.path.relpath(root, base_folder)
            tissue  = rel_dir if rel_dir != "." else "NA"

            # Derive ROI from filename
            match = re.search(r"ROI\s*(\d+)", fname, re.IGNORECASE)
            roi   = f"ROI{match.group(1)}" if match else os.path.splitext(fname)[0]

            # Load file — try tab separator first (most QuPath exports), then comma
            try:
                df = pd.read_csv(filepath, sep="\t", low_memory=False)
                if df.shape[1] <= 1:   # tab did not split → try comma
                    df = pd.read_csv(filepath, sep=",", low_memory=False)
            except Exception as e:
                print(f"[WARN] Could not read {filepath}: {e}")
                continue

            # Keep only cell-type rows
            if "Object type" in df.columns:
                df = df[df["Object type"].str.strip().str.lower().isin(["cell", "detection"])].copy()

            if df.empty:
                continue

            # Drop non-preferred clone columns when clone_selection is configured.
            # E.g. clone_selection={"Experiment 2": {"CD8a": "REA601"}} keeps only
            # columns whose raw name contains "REA601" for the "CD8a" marker.
            if clone_selection and experiment in clone_selection:
                for marker_clean, preferred_kw in clone_selection[experiment].items():
                    to_drop = [
                        col for col in df.columns
                        if (m2 := _col_pattern.match(col))
                        and _clean_marker_name(m2.group(1)) == marker_clean
                        and preferred_kw.lower() not in m2.group(1).lower()
                    ]
                    if to_drop:
                        df = df.drop(columns=to_drop)
                        print(f"  [clone_selection] {marker_clean}: dropped {len(to_drop)} "
                              f"columns not matching '{preferred_kw}' in {fname}")

            # Parse measurement columns to find markers and available regions
            markers_available: dict = {}   # clean_marker → {region_title: col_name}
            for col in df.columns:
                m = _col_pattern.match(col)
                if m and m.group(3).strip().lower() == "mean":
                    raw_marker = m.group(1).strip()
                    if "background" in raw_marker.lower():
                        continue  # skip background channels
                    clean_marker = _clean_marker_name(raw_marker)
                    region_name  = m.group(2).strip().title()   # "nucleus" → "Nucleus"
                    markers_available.setdefault(clean_marker, {})[region_name] = col

            if not markers_available:
                print(f"[WARN] No marker measurement columns found in {filepath}")
                continue

            # Build output columns: one "Biomarker Intensity (Cell) - {marker}" per marker
            new_cols: dict = {}
            default_cap    = default_region.strip().title()

            for marker, regions_dict in markers_available.items():
                desired_region = region_map.get(marker, default_region)
                desired_cap    = desired_region.strip().title()

                if desired_cap in regions_dict:
                    source_col = regions_dict[desired_cap]
                elif default_cap in regions_dict:
                    if desired_cap != default_cap:
                        print(f"[WARN] Region '{desired_region}' not found for '{marker}' "
                              f"in {fname}. Using '{default_region}'.")
                    source_col = regions_dict[default_cap]
                else:
                    # Fall back to the first available region
                    source_col = next(iter(regions_dict.values()))
                    print(f"[WARN] Region '{default_region}' not found for '{marker}' "
                          f"in {fname}. Using first available.")

                new_cols[f"Biomarker Intensity (Cell) - {marker}"] = \
                    pd.to_numeric(df[source_col], errors="coerce").values

                presence_rows.append({
                    "Experiment": experiment,
                    "Patient":    subject,
                    "Tissue":     tissue,
                    "MACSima ROI": roi,
                    "marker":     marker,
                    "present":    True,
                })

            cell_df = pd.DataFrame(new_cols, index=df.index)

            # Standardise coordinate column names to match the rest of the pipeline
            if "Centroid X µm" in df.columns:
                cell_df["Position Coordinates X Cell (microns)"] = \
                    pd.to_numeric(df["Centroid X µm"], errors="coerce").values
            if "Centroid Y µm" in df.columns:
                cell_df["Position Coordinates Y Cell (microns)"] = \
                    pd.to_numeric(df["Centroid Y µm"], errors="coerce").values

            cell_df["Experiment"]  = experiment
            cell_df["Patient"]     = subject
            cell_df["Tissue"]      = tissue
            cell_df["MACSima ROI"] = roi

            all_cells.append(cell_df)

    # ---- Concatenate ----
    cells_df   = pd.concat(all_cells, ignore_index=True) if all_cells else pd.DataFrame()
    vessels_df = pd.DataFrame()
    if not cells_df.empty:
        cells_df       = apply_marker_aliases(cells_df, marker_aliases or {})
        presence_rows  = _apply_aliases_to_presence(presence_rows, marker_aliases or {})

    # ---- Save marker presence ----
    if presence_rows:
        pd.DataFrame(presence_rows).drop_duplicates().to_csv(
            os.path.join(processed_folder, f"{subject}_marker_presence_raw.csv"),
            index=False,
        )

    print(f"[INFO] QuPath {experiment}/{subject} | cells={len(cells_df)}")

    if meta_df is not None and not cells_df.empty:
        cells_df = merge_metadata(cells_df, meta_df)

    cells_df.to_csv(os.path.join(processed_folder, f"{subject}_processed_cells.csv"), index=False)
    print(f"Processed data for {experiment}/{subject} saved successfully.")
    return vessels_df, cells_df
