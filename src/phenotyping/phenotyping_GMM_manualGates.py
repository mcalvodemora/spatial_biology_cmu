"""phenotyping_GMM_manualGates.py"""

"""
Cell phenotyping using scimap with manual GMM gates.

Loads a normalized AnnData, rescales marker values to [0, 1] using precomputed
GMM thresholds (manual_gate.csv), then assigns a phenotype label to each cell
for every configured "phenotyping axis" — one axis per output column.

An axis groups one or more phenotype-hierarchy tables, each scoped to a subset
of experiments (or to every experiment, if `experiments` is None/omitted). This
supports:
  - The common case: one axis, one table covering everyone (backward compatible).
  - Splitting one lineage into several tables when a marker is only meaningful
    in some experiments (e.g. a marker absent from one batch's panel), while
    still producing a single combined output column across all cells.
  - Extra, independent axes (e.g. a single-marker positive/negative call) that
    apply to every cell regardless of the primary lineage split, optionally
    collapsed to a 0/1 column via `binary_positive_label`.

The GMM rescale itself is always computed ONCE, globally, over the union of
markers needed by every axis/table — so thresholds stay identical regardless
of how many axes or tables are configured. Only the final phenotype_cells call
is split per axis/table.

Outputs:
- adata_phenotypes.h5ad : AnnData with one column per axis in .obs
- phenotype_per_cell.csv : one row per cell with all obs columns (all axes)

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
Last Update July 2026
"""

import os
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
import scimap as sm

warnings.filterwarnings('ignore')

# ---- Paths (used only by the __main__ smoke-test stub below) ----
ANNDATA_PATH     = "output/Low dilatation/phenotyping/anndata/global__GLOBAL.h5ad"
MANUAL_GATE_PATH = "output/Low dilatation/phenotyping/gmm/manual_gate.csv"
OUTPUT_DIR       = "output/Low dilatation/phenotyping"

# ---- Phenotyping parameters ----
IMAGEID_COL    = "ImageID"
EXPERIMENT_COL = "Experiment"
GATE           = 0.5   # threshold after rescaling to call pos/neg


def _read_phenotype_table(path: str) -> pd.DataFrame:
    if str(path).lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=None, engine="python")
    df.fillna("", inplace=True)
    return df


def _table_markers(phenotype_df: pd.DataFrame) -> list:
    return [c for c in phenotype_df.columns if c not in ("parent", "population") and c != ""]


def run(
    anndata_path: str,
    manual_gate_path: str,
    phenotyping_axes: list,
    output_dir: str,
    imageid_col: str = "ImageID",
    experiment_col: str = "Experiment",
    gate: float = 0.5,
) -> None:
    """Run scimap rescaling and cell phenotyping for every axis, save outputs to disk.

    Args:
        anndata_path: Path to the normalized AnnData h5ad file.
        manual_gate_path: Path to the manual_gate.csv with GMM thresholds.
        phenotyping_axes: List of axis dicts, each:
            output_column        : str, name of the .obs column to write (e.g. "phenotype").
            tables                : list of {"path": str, "experiments": list[str] | None}.
                                     "experiments": None (or omitted) means "every experiment
                                     present in the data" — the only entry allowed in that
                                     case (cannot mix with scoped entries in the same axis).
                                     Within one axis, scoped entries must partition every
                                     experiment exactly once (no gaps, no overlaps).
            display_names (opt.)  : dict, internal population name -> display name.
            binary_positive_label (opt.) : str, e.g. "Glut1+". If set, the axis output is
                                     collapsed to 0/1 (1 where the label matches, 0 otherwise)
                                     instead of keeping the raw population string.
        output_dir: Directory where outputs will be saved.
        imageid_col: Column in adata.obs that identifies each image/ROI.
        experiment_col: Column in adata.obs used to scope tables within an axis.
        gate: Threshold applied after rescaling to call pos/neg (default 0.5).

    Returns:
        None
    """
    os.makedirs(output_dir, exist_ok=True)

    adata = sc.read_h5ad(anndata_path)
    print(f"AnnData loaded: {adata.n_obs} cells, {adata.n_vars} markers")
    print(f"var_names: {adata.var_names.tolist()}")

    manual_gate = pd.read_csv(manual_gate_path)
    print(f"\nManual gate loaded ({manual_gate.shape[0]} markers):")
    print(manual_gate)

    # Load every table once (cached by path in case the same file is reused).
    table_cache: dict[str, pd.DataFrame] = {}
    for axis in phenotyping_axes:
        for entry in axis["tables"]:
            if entry["path"] not in table_cache:
                table_cache[entry["path"]] = _read_phenotype_table(entry["path"])
                print(f"\nPhenotype table loaded ({table_cache[entry['path']].shape[0]} "
                      f"populations) from {entry['path']}:")
                print(table_cache[entry["path"]])

    # Filter AnnData to the UNION of markers needed across every axis/table.
    # Markers not needed for phenotyping (e.g. channels absent in some ROIs
    # that produce NaN after z-score normalization) are excluded automatically.
    all_pheno_markers: set = set()
    for df in table_cache.values():
        all_pheno_markers.update(_table_markers(df))

    markers_available = [m for m in all_pheno_markers if m in adata.var_names]
    markers_missing   = [m for m in all_pheno_markers if m not in adata.var_names]
    if markers_missing:
        print(f"[WARN] Markers in phenotype tables but not in AnnData: {markers_missing}")
    adata = adata[:, markers_available].copy()
    print(f"\nAnnData filtered to {len(markers_available)} phenotyping markers: {markers_available}")

    # Fill NaN with 0 in normalized matrix.
    # NaN arises from z-score when all cells in a tissue group have the same value
    # for a marker (std=0, typically because the marker was not expressed in that tissue).
    # Filling with 0 is correct: it represents no normalized signal for those cells.
    # GMM thresholds in manual_gate.csv are NOT affected — only the rescale input is patched.
    X = adata.X.copy()
    any_nan = False
    for i, marker in enumerate(adata.var_names):
        nan_mask = np.isnan(X[:, i])
        if nan_mask.sum() == 0:
            continue
        any_nan = True
        nan_per_roi = adata.obs[nan_mask].groupby(imageid_col).size()
        print(f"  [NaN -> 0] {marker}:")
        for roi, count in nan_per_roi.items():
            print(f"    {roi}: {count} cells with NaN -> will be set to 0 (no signal)")
        X[:, i] = np.nan_to_num(X[:, i], nan=0.0)
    if not any_nan:
        print("  [INFO] No NaN values found in phenotyping markers.")
    adata.X = X

    # Rescale: map normalized values to [0, 1] using manual gate thresholds.
    # Done ONCE, globally, shared by every axis/table below.
    adata_rescaled = sm.pp.rescale(
        adata,
        gate=manual_gate,
        log=False,
        imageid=imageid_col,
        verbose=True,
    )

    all_experiments = set(adata_rescaled.obs[experiment_col].astype(str).unique())
    combined_obs = adata_rescaled.obs.copy()

    for axis in phenotyping_axes:
        out_col = axis["output_column"]
        entries = axis["tables"]
        display_names = axis.get("display_names") or {}
        binary_label  = axis.get("binary_positive_label")

        scoped_entries   = [e for e in entries if e.get("experiments") is not None]
        unscoped_entries = [e for e in entries if e.get("experiments") is None]
        if unscoped_entries and len(entries) > 1:
            raise ValueError(
                f"[{out_col}] an entry with experiments=None (covers every experiment) "
                f"cannot be combined with other scoped entries in the same axis."
            )

        if scoped_entries:
            covered: set = set()
            for e in scoped_entries:
                exps = set(str(x) for x in e["experiments"])
                overlap = covered & exps
                if overlap:
                    raise ValueError(
                        f"[{out_col}] experiments {overlap} assigned to more than one table."
                    )
                covered |= exps
            missing = all_experiments - covered
            if missing:
                raise ValueError(
                    f"[{out_col}] no phenotype table covers experiments {missing}. "
                    f"Every experiment must be covered by exactly one table."
                )

        print(f"\n[AXIS] '{out_col}' — {len(entries)} table(s)")
        axis_obs_parts = []
        for entry in entries:
            phenotype_df = table_cache[entry["path"]]
            table_markers = [m for m in _table_markers(phenotype_df)
                             if m in adata_rescaled.var_names]

            if entry.get("experiments") is None:
                row_mask = np.ones(adata_rescaled.n_obs, dtype=bool)
                scope_label = "ALL experiments"
            else:
                exps = set(str(x) for x in entry["experiments"])
                row_mask = adata_rescaled.obs[experiment_col].astype(str).isin(exps).to_numpy()
                scope_label = f"experiments={sorted(exps)}"
            print(f"  [{out_col}] {entry['path']} -> {scope_label} "
                  f"({int(row_mask.sum())} cells)")

            if row_mask.sum() == 0:
                print(f"  [{out_col}] {entry['path']} -> no cells in scope, skipping "
                      f"(avoids requiring markers only relevant to this table).")
                continue

            subset = adata_rescaled[row_mask, table_markers].copy()
            phenotyped = sm.tl.phenotype_cells(
                subset,
                phenotype=phenotype_df,
                label=out_col,
                gate=gate,
                imageid=imageid_col,
                pheno_threshold_percent=None,
                pheno_threshold_abs=None,
                verbose=True,
            )
            axis_obs_parts.append(phenotyped.obs[[out_col]])

        axis_labels = pd.concat(axis_obs_parts, axis=0)
        if len(axis_labels) != adata_rescaled.n_obs or axis_labels.index.duplicated().any():
            raise ValueError(
                f"[{out_col}] cell alignment broke after per-table classification: "
                f"{len(axis_labels)} labels for {adata_rescaled.n_obs} cells "
                f"(duplicated index: {axis_labels.index.duplicated().any()})."
            )
        axis_labels = axis_labels.reindex(combined_obs.index)

        if binary_label is not None:
            axis_labels[out_col] = (axis_labels[out_col] == binary_label).astype(int)
        elif display_names:
            axis_labels[out_col] = axis_labels[out_col].map(lambda x: display_names.get(x, x))

        combined_obs[out_col] = axis_labels[out_col]
        print(f"\n[{out_col}] counts:")
        print(combined_obs[out_col].value_counts())

    adata_rescaled.obs = combined_obs
    adata_rescaled.write_h5ad(os.path.join(output_dir, "adata_phenotypes.h5ad"))
    combined_obs.to_csv(os.path.join(output_dir, "phenotype_per_cell.csv"))
    print(f"\nOutputs saved to: {output_dir}")


if __name__ == "__main__":
    run(
        anndata_path=ANNDATA_PATH,
        manual_gate_path=MANUAL_GATE_PATH,
        phenotyping_axes=[{
            "output_column": "phenotype",
            "tables": [{"path": "data/raw/IP_phenotype_table.csv", "experiments": None}],
        }],
        output_dir=OUTPUT_DIR,
        imageid_col=IMAGEID_COL,
        experiment_col=EXPERIMENT_COL,
        gate=GATE,
    )
