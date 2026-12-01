"""manual_classifiers.py"""

"""
Cross external per-cell classifiers (manual QuPath annotations exported by a
collaborator) with the phenotyped cells, producing a master per-cell table.

Each classifier file is a QuPath detection export with at least:
    Image, Classification, Centroid X µm, Centroid Y µm
(the QuPath "Object ID" UUID is present but deliberately ignored — see below).

Matching policy
---------------
Cells are matched to our phenotyped cells by NEAREST NEIGHBOUR on centroid
coordinates (µm) WITHIN each ROI, scoped by (Experiment, ROI number):
  * NOT by Object ID  — QuPath UUIDs differ between exports.
  * NOT by the tif filename — a re-cropped image is renamed by QuPath
    (e.g. "..._NewCrop.tif") but keeps the same segmentation and coordinates,
    so the filename would spuriously fail to match while the cells are identical.
The Experiment is read from the classifier file's Image name via a substring
map (e.g. "Multi1" -> "Crystal 1"); the ROI number from the "ROI<n>" prefix.

For each classifier `name`, a 0/1 column is added to the master table:
    1    if the matched cell's class is in `positive_values`
    0    otherwise
    NaN  if no cell matched within `match_tolerance_um`, or the whole ROI failed
         the alignment guard (median NN distance > `max_median_nn_um`).

The alignment guard protects against stale / misaligned data: if a ROI's cells
do not line up with the classifier's cells (median NN distance too large), the
ROI is left unassigned (NaN) and flagged in the QC report instead of producing
silently wrong labels.

Outputs (written to `output_dir`)
---------------------------------
- master_cells.csv           : one row per phenotyped cell — cell_uid + metadata
                               + coordinates + RAW intensities per marker +
                               phenotype + one 0/1 column per classifier.
- manual_classifiers_qc.csv  : per (classifier, Experiment, ROI) — cell counts,
                               NN distance median/max, % matched, bijectivity,
                               and status (assigned / skipped_guard /
                               ambiguous_patient / roi_not_in_classifier).

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
"""

import os
import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# Same internal convention as the rest of the pipeline.
INTENSITY_PREFIX = "Biomarker Intensity (Cell) - "

_ROI_RE = re.compile(r"ROI\s*(\d+)", re.IGNORECASE)

# Default: how to read the Experiment from a classifier file's Image name.
# Case-insensitive substring match. "PILOTO" also catches the re-exported
# "..._Piloto_NewCrop" images (whose name lacks "Y CONTROL").
DEFAULT_EXPERIMENT_KEYWORDS = {
    "Pilot":     "PILOTO",
    "Crystal 1": "Multi1",
    "Crystal 2": "Multi2",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _roi_number(text) -> "int | None":
    """Extract the ROI number from a string like 'ROI13_...' -> 13."""
    m = _ROI_RE.search(str(text))
    return int(m.group(1)) if m else None


def _experiment_from_image(image, keywords: dict) -> "str | None":
    """Map a classifier Image name to an Experiment via case-insensitive
    substring keywords. Returns None if zero or more than one keyword matches."""
    up = str(image).upper()
    hits = [exp for exp, kw in keywords.items() if str(kw).upper() in up]
    return hits[0] if len(hits) == 1 else None


def _load_classifier_file(path: str) -> pd.DataFrame:
    """Read a classifier file (CSV or Excel)."""
    if str(path).lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Master table
# ---------------------------------------------------------------------------

def _build_master_table(phenotype_csv: str, cells_all: pd.DataFrame) -> pd.DataFrame:
    """
    Base = phenotyped cells (one row per cell, from phenotype_per_cell.csv),
    joined with ALL raw intensities from cells_all by cell_uid.

    Raw intensity columns are renamed from
    "Biomarker Intensity (Cell) - {MARKER}" to just "{MARKER}".
    """
    base = pd.read_csv(phenotype_csv, index_col=0)
    base.index.name = "cell_uid"

    intensity_cols = [c for c in cells_all.columns if c.startswith(INTENSITY_PREFIX)]
    if "cell_uid" not in cells_all.columns:
        raise ValueError("cells_all must contain 'cell_uid' to attach raw intensities.")

    inten = (
        cells_all.drop_duplicates("cell_uid")
                 .set_index("cell_uid")[intensity_cols]
                 .copy()
    )
    inten.columns = [c[len(INTENSITY_PREFIX):] for c in intensity_cols]
    # Do not clobber columns already present in the phenotype table.
    inten = inten[[c for c in inten.columns if c not in base.columns]]

    master = base.join(inten, how="left")
    return master


# ---------------------------------------------------------------------------
# One classifier
# ---------------------------------------------------------------------------

def _add_one_classifier(master: pd.DataFrame, cfg: dict,
                        experiment_keywords: dict, qc_rows: list) -> pd.DataFrame:
    """Add one 0/1 classifier column to `master` and append per-ROI QC rows."""
    name       = cfg["name"]
    path       = cfg["path"]
    class_col  = cfg.get("class_column", "Classification")
    pos_values = set(str(v).strip() for v in (cfg.get("positive_values") or []))
    tol        = float(cfg.get("match_tolerance_um", 1.0))
    guard      = float(cfg.get("max_median_nn_um", 1.0))
    image_col  = cfg.get("image_column", "Image")
    x_col      = cfg.get("x_column", "Centroid X µm")
    y_col      = cfg.get("y_column", "Centroid Y µm")

    if not os.path.exists(path):
        print(f"  [WARN] {name}: file not found ({path}) — column set to NaN.")
        master[name] = np.nan
        return master

    jav = _load_classifier_file(path)
    for req in (image_col, class_col, x_col, y_col):
        if req not in jav.columns:
            print(f"  [WARN] {name}: missing column '{req}' in {path} "
                  f"(found {list(jav.columns)}) — column set to NaN.")
            master[name] = np.nan
            return master

    jav = jav.copy()
    jav["_tif"] = jav[image_col].astype(str).str.split(" - ").str[0]
    jav["_exp"] = jav["_tif"].map(lambda s: _experiment_from_image(s, experiment_keywords))
    jav["_roi"] = jav["_tif"].map(_roi_number)

    undet = int(jav["_exp"].isna().sum())
    if undet:
        print(f"  [WARN] {name}: {undet} classifier rows with undetermined experiment "
              f"(Image keyword not matched) — those ROIs will not be crossed.")

    jav_groups = {k: v for k, v in
                  jav.dropna(subset=["_exp", "_roi"]).groupby(["_exp", "_roi"])}

    result = pd.Series(np.nan, index=master.index, dtype="float64")

    m_exp = master["Experiment"].astype(str)
    m_roi = master["MACSima ROI"].map(_roi_number)

    for (exp, roi), grp in master.groupby([m_exp, m_roi]):
        our_idx = grp.index
        j = jav_groups.get((exp, roi))
        n_pat = grp["Patient"].nunique() if "Patient" in grp.columns else 1

        med = nnmax = np.nan
        matchpct = 0.0
        biject = None

        if n_pat > 1:
            status = "ambiguous_patient"
        elif j is None or len(j) == 0:
            status = "roi_not_in_classifier"
        else:
            oc = grp[["X_centroid", "Y_centroid"]].to_numpy(dtype=float)
            jc = j[[x_col, y_col]].to_numpy(dtype=float)
            valid = ~np.isnan(oc).any(axis=1)

            dist = np.full(len(oc), np.nan)
            jidx = np.full(len(oc), -1)
            if valid.any():
                d, ix = cKDTree(jc).query(oc[valid], k=1)
                dist[valid] = d
                jidx[valid] = ix

            finite = np.isfinite(dist)
            med    = float(np.median(dist[finite])) if finite.any() else np.nan
            nnmax  = float(np.max(dist[finite]))    if finite.any() else np.nan
            within = dist <= tol
            matchpct = 100.0 * within.sum() / len(oc)
            matched_j = jidx[within]
            biject = bool(len(matched_j) == len(np.unique(matched_j)))

            if not np.isfinite(med) or med > guard:
                status = "skipped_guard"           # leave NaN (misaligned ROI)
            else:
                status = "assigned"
                cls = j[class_col].astype(str).str.strip().to_numpy()
                vals = np.full(len(oc), np.nan)
                vals[within] = np.array(
                    [1.0 if cls[k] in pos_values else 0.0 for k in jidx[within]],
                    dtype=float,
                )
                result.loc[our_idx] = vals

        qc_rows.append(dict(
            classifier=name, experiment=exp, roi=roi,
            our_n=len(our_idx), classifier_n=0 if j is None else len(j),
            nn_median_um=med, nn_max_um=nnmax, match_pct=matchpct,
            bijective=biject, status=status,
        ))

    master[name] = result
    return master


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run(cells_all: pd.DataFrame, phenotype_csv: str, manual_classifiers: list,
        output_dir: str, experiment_keywords: "dict | None" = None) -> pd.DataFrame:
    """
    Build the master per-cell table and cross every configured manual classifier.

    Parameters
    ----------
    cells_all : pd.DataFrame
        Full cell-level table (in-memory in main.py) with 'cell_uid' and raw
        intensity columns. Source of the raw intensities in the master table.
    phenotype_csv : str
        Path to phenotype_per_cell.csv (one row per phenotyped cell, indexed by
        cell_uid). Source of phenotype + metadata + coordinates.
    manual_classifiers : list of dict
        One entry per classifier (see config `manual_classifiers`).
    output_dir : str
        Directory where master_cells.csv and manual_classifiers_qc.csv are written.
    experiment_keywords : dict | None
        {experiment: image_keyword} substring map. Defaults to
        DEFAULT_EXPERIMENT_KEYWORDS if None.

    Returns
    -------
    pd.DataFrame
        The master table (also written to disk).
    """
    experiment_keywords = experiment_keywords or DEFAULT_EXPERIMENT_KEYWORDS
    os.makedirs(output_dir, exist_ok=True)

    master = _build_master_table(phenotype_csv, cells_all)
    print(f"[manual_classifiers] master base: {master.shape[0]} cells × "
          f"{master.shape[1]} columns (phenotype + metadata + raw intensities).")

    qc_rows: list = []
    for cfg in manual_classifiers:
        name = cfg.get("name", "?")
        print(f"\n[manual_classifiers] Crossing '{name}' ← {cfg.get('path')}")
        master = _add_one_classifier(master, cfg, experiment_keywords, qc_rows)
        col = master[name]
        n_assigned = int(col.notna().sum())
        n_pos = int((col == 1).sum())
        n_zero = int((col == 0).sum())
        print(f"  [{name}] assigned {n_assigned}/{len(col)} cells | "
              f"positives={n_pos} negatives={n_zero} NaN={len(col) - n_assigned}")

    qc = pd.DataFrame(qc_rows)
    if not qc.empty:
        print("\n[manual_classifiers] ROI status summary:")
        for name, sub in qc.groupby("classifier"):
            print(f"  {name}: {sub['status'].value_counts().to_dict()}")
            for _, r in sub[sub["status"] != "assigned"].iterrows():
                print(f"     [!] {r['experiment']} ROI{r['roi']}: {r['status']} "
                      f"(our_n={r['our_n']}, classifier_n={r['classifier_n']})")
            ok = sub[sub["status"] == "assigned"]
            if not ok.empty:
                w = ok.sort_values("match_pct").iloc[0]
                print(f"     worst-aligned assigned ROI: {w['experiment']} ROI{w['roi']} "
                      f"match={w['match_pct']:.1f}% nn_med={w['nn_median_um']:.3f}µm "
                      f"nn_max={w['nn_max_um']:.3f}µm")

    master_path = os.path.join(output_dir, "master_cells.csv")
    qc_path     = os.path.join(output_dir, "manual_classifiers_qc.csv")
    master.to_csv(master_path, index=True)
    qc.to_csv(qc_path, index=False)
    print(f"\n[manual_classifiers] master_cells.csv → {master_path}")
    print(f"[manual_classifiers] manual_classifiers_qc.csv → {qc_path}")

    return master
