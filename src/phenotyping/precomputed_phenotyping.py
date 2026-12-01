"""precomputed_phenotyping.py"""

"""
Pre-computed phenotyping for Visiopharm exports where Positivity (0/1) columns
have already been assigned by Visiopharm's analysis protocol.

Workflow:
  1. select_positivity_columns  → pick one Positivity column per biomarker using
                                   the same region.txt logic as the GMM route.
  2. assign_phenotypes          → apply IP_phenotype_table hierarchically:
                                   pos/allpos → Positivity == 1
                                   neg        → Positivity == 0
                                   empty/NA   → no condition
  3. run                        → orchestrates 1+2 and writes phenotype_per_cell.csv

Visiopharm Positivity value -1 means "cell not in this region" — treated as 0
(not positive), which is correct: a cell that was not measured in a compartment
is not positive for that marker in that compartment.

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
Last Update May 2026
"""

import os
import re

import pandas as pd

from data_preparation.data_preprocessing import _clean_marker_name


# ---- Regex to parse Positivity column names ----
# Matches:  "Positivity - {MARKER} (Biomarker Intensity ({REGION})...)"
# Group 1 = MARKER,  Group 2 = first region token inside inner parens
_POSITIVITY_BIO_RE = re.compile(
    r"^Positivity - (.+?)\s+\(Biomarker Intensity \((.+?)\)"
)


def _parse_positivity_col(col_name: str):
    """Return (marker_raw, region_lower) for biomarker cols, or None for structural."""
    m = _POSITIVITY_BIO_RE.match(col_name)
    if m:
        return m.group(1).strip(), m.group(2).strip().lower()
    return None


def _pick_region_cols(region_dict: dict, desired: str, default: str, marker: str) -> list:
    """Return list of column names to OR-combine for this marker.

    When the desired region matches exactly one column, returns a single-element
    list. When partial matching finds multiple columns (e.g. 'nuclei' matches both
    'nuclei stroma' and 'nuclei tumor'), returns all of them so the caller can
    OR-combine: a cell is positive if positive in any of the matched regions.
    """
    if desired in region_dict:
        return [region_dict[desired]]

    # Partial match: desired is a substring of a region key
    candidates = sorted(r for r in region_dict if desired in r)
    if candidates:
        cols = [region_dict[r] for r in candidates]
        if len(cols) == 1:
            print(f"[INFO] Positivity '{marker}': region '{desired}' matched '{candidates[0]}'.")
        else:
            print(f"[INFO] Positivity '{marker}': region '{desired}' matched "
                  f"{candidates} — combining with OR.")
        return cols

    if default in region_dict:
        if desired != default:
            print(f"[WARN] Positivity '{marker}': region '{desired}' not found, "
                  f"falling back to '{default}'.")
        return [region_dict[default]]

    # Last resort: combine all available regions
    all_keys = sorted(region_dict)
    print(f"[WARN] Positivity '{marker}': no matching region for '{desired}' or "
          f"'{default}' — combining {all_keys} with OR.")
    return [region_dict[k] for k in all_keys]


def select_positivity_columns(
    cells_df: pd.DataFrame,
    region_map: dict,
    default_region: str = "Cell",
) -> dict:
    """
    Build a dict {marker_clean: pd.Series(0/1)} selecting one Positivity column
    per biomarker according to region_map and default_region.

    Also includes non-biomarker Positivity columns (those without a
    "(Biomarker Intensity ...)" suffix, e.g. "Positivity - Tumor") under their
    plain name so they can be referenced in the IP_phenotype_table.

    Positivity value -1 (Visiopharm "not applicable") is treated as 0.

    Parameters
    ----------
    cells_df : pd.DataFrame
        Cell-level dataframe with "Positivity - ..." columns.
    region_map : dict
        {marker: region} from parse_region_file().
    default_region : str
        Region used when a marker is not in region_map.
    """
    positivity_cols = [c for c in cells_df.columns if c.startswith("Positivity")]
    default_lower   = default_region.lower()

    by_marker  = {}  # {clean_marker: {region_lower: col_name}}
    structural = {}  # {name: col_name}  for non-biomarker cols

    for col in positivity_cols:
        parsed = _parse_positivity_col(col)
        if parsed is None:
            name = col.replace("Positivity - ", "").strip().rstrip("\r")
            structural[name] = col
        else:
            marker_raw, region = parsed
            marker_clean = _clean_marker_name(marker_raw)
            by_marker.setdefault(marker_clean, {})[region] = col

    def _to_binary_combine(col_list: list) -> pd.Series:
        """OR-combine one or more Positivity columns, treating -1 as 0."""
        result = (pd.to_numeric(cells_df[col_list[0]], errors="coerce")
                  .fillna(0).clip(lower=0).astype(int))
        for c in col_list[1:]:
            other = (pd.to_numeric(cells_df[c], errors="coerce")
                     .fillna(0).clip(lower=0).astype(int))
            result = (result | other)
        return result

    selected = {}

    for marker, region_dict in by_marker.items():
        desired = region_map.get(marker, default_region).lower()
        cols    = _pick_region_cols(region_dict, desired, default_lower, marker)
        selected[marker] = _to_binary_combine(cols)

    for name, col in structural.items():
        selected[name] = _to_binary_combine([col])

    return selected


def assign_phenotypes(
    cells_df: pd.DataFrame,
    positivity_by_marker: dict,
    phenotype_table_path: str,
) -> pd.DataFrame:
    """
    Assign a phenotype label per cell using IP_phenotype_table and Positivity cols.

    The phenotype table uses a hierarchical parent–child structure (same as scimap):
      - Rows with parent='all' are processed first (root phenotypes).
      - Child rows are applied only to cells already carrying the parent phenotype.
      - pos / allpos  → Positivity_marker == 1
      - neg           → Positivity_marker == 0
      - empty / NA    → no condition (ignored)
    Cells matching no rule receive "Unknown".

    Parameters
    ----------
    cells_df : pd.DataFrame
        Cell-level dataframe (index preserved).
    positivity_by_marker : dict
        Output of select_positivity_columns().
    phenotype_table_path : str
        Path to IP_phenotype_table.csv (semicolon-separated).
    """
    table = pd.read_csv(phenotype_table_path, sep=";")
    table["parent"]     = table["parent"].astype(str).str.strip()
    table["population"] = table["population"].astype(str).str.strip()

    # Marker columns = everything except parent and population.
    # Strip trailing "+" from header (e.g. "Pan_Cytokeratin+" → "Pan_Cytokeratin").
    # Also strip pandas dedup suffixes (e.g. "IL10.1" → "IL10") that arise when the
    # same marker appears twice in the header.
    marker_cols_raw = [c for c in table.columns if c not in ("parent", "population")]
    marker_col_map  = {c: re.sub(r"\.\d+$", "", c).rstrip("+") for c in marker_cols_raw}

    phenotype = pd.Series("Unknown", index=cells_df.index, dtype=str)

    def _apply_rows(rows: pd.DataFrame) -> None:
        for _, row in rows.iterrows():
            parent_pheno = row["parent"]
            population   = row["population"]

            mask = pd.Series(True, index=cells_df.index)

            if parent_pheno.lower() != "all":
                mask &= phenotype == parent_pheno

            valid = True
            for raw_col in marker_cols_raw:
                val = str(row[raw_col]).strip().lower() if pd.notna(row[raw_col]) else ""
                if val in ("", "nan"):
                    continue

                clean_marker = marker_col_map[raw_col]
                if clean_marker not in positivity_by_marker:
                    print(f"[WARN] Phenotype table marker '{clean_marker}' has no "
                          f"Positivity column — population '{population}' skipped.")
                    valid = False
                    break

                pos_series = positivity_by_marker[clean_marker]
                if val in ("pos", "allpos"):
                    mask &= pos_series == 1
                elif val == "neg":
                    mask &= pos_series == 0

            if valid:
                phenotype[mask] = population

    # Pass 1: root rows (parent == 'all', case-insensitive)
    root_mask  = table["parent"].str.lower() == "all"
    root_rows  = table[root_mask]
    child_rows = table[~root_mask]

    _apply_rows(root_rows)

    # Pass 2+: hierarchical children (iterate until all rows resolved or stuck)
    assigned_populations = set(root_rows["population"].tolist())
    remaining = child_rows.copy()

    for _ in range(10):
        if remaining.empty:
            break
        ready = remaining[remaining["parent"].isin(assigned_populations)]
        if ready.empty:
            print(f"[WARN] Could not resolve parent for phenotypes: "
                  f"{remaining['population'].tolist()}")
            break
        _apply_rows(ready)
        assigned_populations.update(ready["population"].tolist())
        remaining = remaining[~remaining.index.isin(ready.index)]

    cells_df = cells_df.copy()
    cells_df["phenotype"] = phenotype.values
    return cells_df


def run(
    cells_all: pd.DataFrame,
    region_map: dict,
    default_region: str,
    phenotype_table_path: str,
    output_dir: str,
    phenotype_display_names: dict = None,
) -> pd.DataFrame:
    """
    Orchestrate pre-computed phenotyping and write phenotype_per_cell.csv.

    Parameters
    ----------
    cells_all : pd.DataFrame
        Full cell-level dataframe loaded by load_data_if_exists (precomputed=True).
    region_map : dict
        {marker: region} from parse_region_file().
    default_region : str
        Default compartment for markers not in region_map.
    phenotype_table_path : str
        Path to IP_phenotype_table.csv.
    output_dir : str
        Directory where phenotype_per_cell.csv is written.
    phenotype_display_names : dict | None
        Optional {internal_name: display_name} renaming applied after assignment.

    Returns
    -------
    pd.DataFrame
        cells_all with "phenotype" column added.
    """
    os.makedirs(output_dir, exist_ok=True)

    positivity_by_marker = select_positivity_columns(
        cells_all, region_map, default_region
    )
    print(f"[INFO] Positivity columns selected: {sorted(positivity_by_marker.keys())}")

    cells_all = assign_phenotypes(cells_all, positivity_by_marker, phenotype_table_path)

    counts = cells_all["phenotype"].value_counts()
    print("[INFO] Phenotype assignment summary:")
    for pheno, n in counts.items():
        print(f"  {pheno}: {n}")

    if phenotype_display_names:
        cells_all["phenotype"] = cells_all["phenotype"].replace(phenotype_display_names)

    if "X_centroid" not in cells_all.columns:
        cells_all["X_centroid"] = float("nan")
    if "Y_centroid" not in cells_all.columns:
        cells_all["Y_centroid"] = float("nan")

    out_csv = os.path.join(output_dir, "phenotype_per_cell.csv")
    cells_all.to_csv(out_csv, index=True)
    print(f"[DONE] phenotype_per_cell.csv → {out_csv}")

    return cells_all
