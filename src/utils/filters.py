"""filters.py"""

"""
Shared row-filtering helper for named cell subsets.

Used by phenotyping/phenotype_analysis.py (analysis_filters config block) and
analysis/population_vessel_distance.py (population_vessel_distance_analyses
config block) — both take the same {column: value_or_list_of_values} shape.

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
"""

import pandas as pd


def apply_row_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Subset df by AND-ing filter conditions. OR logic within a column if value is a list.

    Args:
        df (pd.DataFrame): Cell-level dataframe.
        filters (dict): {column: value_or_list_of_values}

    Returns:
        pd.DataFrame: Filtered subset (copy).
    """
    mask = pd.Series(True, index=df.index)
    for col, val in filters.items():
        if col not in df.columns:
            print(f"[WARN] Filter column '{col}' not found in data — condition skipped.")
            continue
        col_str = df[col].astype(str)
        if isinstance(val, list):
            mask &= col_str.isin([str(v) for v in val])
        else:
            mask &= col_str == str(val)
    return df[mask].copy()
