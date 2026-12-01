"""phenotyping/clustering.py

Unsupervised cell phenotyping via clustering.

Two methods are provided, both writing their result to adata.obs["cluster"] (integer
labels) and optionally to adata.obs["phenotype"] once the user provides a name mapping.
Output is always compatible with the pipeline's phenotype_per_cell.csv + .tmap flow.

Methods
-------
run_hierarchical(adata, n_clusters, ...)
    Agglomerative hierarchical clustering (Ward linkage, Euclidean distance).
    Works directly on adata.X (arcsinh+zscore normalized intensities).
    Best for small-to-medium datasets with few markers. Produces a dendrogram
    you can cut at different levels to iterate on cluster granularity.

run_leiden(adata, resolution, ...)
    PCA → KNN graph → SNN → Leiden community detection.
    Graph-based, scales to large datasets. Resolution controls granularity
    (higher = more clusters). Standard single-cell bioinformatics approach.

Shared utilities
----------------
cluster_heatmap_df(adata)      → DataFrame (clusters × markers, median expression)
assign_phenotype_names(adata)  → maps cluster int → str name, writes adata.obs["phenotype"]
save_phenotypes(adata, path)   → writes phenotype_per_cell.csv

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
Last Update April 2026
"""

from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
#  METHOD A: Hierarchical (Ward + Euclidean)
# ─────────────────────────────────────────────

def run_hierarchical(
    adata: AnnData,
    n_clusters: int = 30,
    use_layer: str | None = None,
    cluster_key: str = "cluster",
    random_state: int = 0,
) -> AnnData:
    """Agglomerative hierarchical clustering (Ward linkage, Euclidean distance).

    Fits directly on the expression matrix (adata.X or the specified layer).
    With few markers (10-20) and no dimensionality reduction needed, this works
    better than running PCA first.

    Parameters
    ----------
    adata : AnnData
        Input AnnData. adata.X should be arcsinh+zscore normalized intensities.
    n_clusters : int
        Number of clusters to cut the dendrogram at. Start large (20-50) and
        reduce by merging biologically similar clusters in cluster_explorer.
    use_layer : str or None
        If not None, use adata.layers[use_layer] instead of adata.X.
    cluster_key : str
        Column name written to adata.obs (default: "cluster").
    random_state : int
        For reproducibility (not used by Ward itself, kept for API consistency).

    Returns
    -------
    adata : AnnData
        Same object with adata.obs[cluster_key] added (string "C00", "C01", ...).
    """
    from sklearn.cluster import AgglomerativeClustering

    X = np.asarray(adata.layers[use_layer] if use_layer else adata.X, dtype=float)
    # Replace any remaining NaN with 0 (should not happen after pipeline normalization)
    X = np.nan_to_num(X, nan=0.0)

    print(f"[Hierarchical] Fitting Ward clustering: {X.shape[0]} cells × {X.shape[1]} markers → {n_clusters} clusters")
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="euclidean",
        linkage="ward",
    )
    labels = model.fit_predict(X)
    # Zero-padded string labels for consistent sorting (C00, C01, ..., C30)
    n_digits = len(str(n_clusters - 1))
    adata.obs[cluster_key] = [f"C{str(l).zfill(n_digits)}" for l in labels]
    adata.obs[cluster_key] = adata.obs[cluster_key].astype("category")

    counts = adata.obs[cluster_key].value_counts().sort_index()
    print(f"[Hierarchical] Done. Cluster sizes:\n{counts.to_string()}")
    return adata


# ─────────────────────────────────────────────
#  METHOD B: Leiden (PCA → KNN → SNN → Leiden)
# ─────────────────────────────────────────────

def run_leiden(
    adata: AnnData,
    resolution: float = 0.5,
    n_pcs: int = 10,
    n_neighbors: int = 15,
    cluster_key: str = "cluster",
    umap_key: str = "X_umap",
    random_state: int = 0,
    compute_umap: bool = True,
) -> AnnData:
    """Leiden clustering via PCA → KNN → SNN graph → Leiden.

    Standard single-cell workflow (scanpy). The SNN (Shared Nearest Neighbor)
    graph is more robust than raw Euclidean distance: two cells are considered
    similar only if they share many neighbors, downweighting spurious proximity.

    Parameters
    ----------
    adata : AnnData
        Input AnnData. adata.X should be arcsinh+zscore normalized.
    resolution : float
        Leiden resolution. Higher = more clusters. Typical range: 0.2–2.0.
        Start around 0.5 and iterate.
    n_pcs : int
        Number of PCA components. With ~17 markers, 10 is usually sufficient
        (captures most variance without overfitting noise dimensions).
    n_neighbors : int
        Number of neighbors for the KNN graph (used to build the SNN).
        Higher = smoother boundaries, lower = finer-grained clusters.
    cluster_key : str
        Column name written to adata.obs (default: "cluster").
    umap_key : str
        Key in adata.obsm where UMAP coordinates are stored.
    random_state : int
        For PCA, UMAP, and Leiden reproducibility.
    compute_umap : bool
        Whether to compute 2D UMAP for visualization. Set False to skip if
        only cluster labels are needed.

    Returns
    -------
    adata : AnnData
        Same object with:
        - adata.obs[cluster_key]: Leiden cluster labels (string "0", "1", ...)
        - adata.obsm[umap_key]: 2D UMAP coordinates (if compute_umap=True)
        - adata.uns["neighbors"]: KNN/SNN graph metadata
    """
    import scanpy as sc

    X = np.asarray(adata.X, dtype=float)
    X = np.nan_to_num(X, nan=0.0)
    adata.X = X.astype(np.float32)

    n_pcs_actual = min(n_pcs, adata.n_vars - 1, adata.n_obs - 1)
    print(f"[Leiden] n_cells={adata.n_obs}, n_markers={adata.n_vars}")
    print(f"[Leiden] Step 1/4: PCA ({n_pcs_actual} components)")
    sc.pp.pca(adata, n_comps=n_pcs_actual, random_state=random_state)

    print(f"[Leiden] Step 2/4: KNN graph (n_neighbors={n_neighbors}, using PCA)")
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs_actual, random_state=random_state)

    if compute_umap:
        print(f"[Leiden] Step 3/4: UMAP")
        sc.tl.umap(adata, random_state=random_state)
        if "X_umap" in adata.obsm and umap_key != "X_umap":
            adata.obsm[umap_key] = adata.obsm.pop("X_umap")
    else:
        print(f"[Leiden] Step 3/4: UMAP skipped")

    print(f"[Leiden] Step 4/4: Leiden clustering (resolution={resolution})")
    sc.tl.leiden(adata, resolution=resolution, random_state=random_state, key_added=cluster_key)
    adata.obs[cluster_key] = adata.obs[cluster_key].astype("category")

    counts = adata.obs[cluster_key].value_counts().sort_index()
    print(f"[Leiden] Done. {len(counts)} clusters found:\n{counts.to_string()}")
    return adata


# ─────────────────────────────────────────────
#  Shared utilities
# ─────────────────────────────────────────────

def cluster_heatmap_df(
    adata: AnnData,
    cluster_key: str = "cluster",
    use_layer: str | None = None,
    stat: str = "median",
) -> pd.DataFrame:
    """Compute per-cluster expression summary (median or mean) for all markers.

    Parameters
    ----------
    adata : AnnData
        AnnData with adata.obs[cluster_key] set.
    cluster_key : str
        Column in adata.obs with cluster labels.
    use_layer : str or None
        Layer to use. None → adata.X (arcsinh+zscore normalized, recommended).
        Use "raw" to inspect raw intensities.
    stat : str
        Aggregation: "median" (default, robust to outliers) or "mean".

    Returns
    -------
    df : pd.DataFrame
        Shape (n_clusters, n_markers). Rows = clusters, columns = markers.
        Index = cluster labels (same as adata.obs[cluster_key] categories).
    """
    X = np.asarray(adata.layers[use_layer] if use_layer else adata.X, dtype=float)
    df_expr = pd.DataFrame(X, index=adata.obs_names, columns=adata.var_names)
    df_expr[cluster_key] = adata.obs[cluster_key].values

    agg_fn = np.nanmedian if stat == "median" else np.nanmean
    result = df_expr.groupby(cluster_key)[adata.var_names.tolist()].agg(
        lambda col: agg_fn(col)
    )
    return result


def assign_phenotype_names(
    adata: AnnData,
    name_mapping: dict[str, str],
    cluster_key: str = "cluster",
    phenotype_key: str = "phenotype",
) -> AnnData:
    """Map integer/string cluster labels to biological phenotype names.

    Any cluster not in name_mapping keeps its original label (so you can
    partially annotate and iterate).

    Parameters
    ----------
    adata : AnnData
        AnnData with adata.obs[cluster_key] set.
    name_mapping : dict
        E.g. {"C00": "Macrophages(CD68+)", "C01": "T_cytotoxic(CD3+_CD8a+)", ...}
        For Leiden: {"0": "Macrophages(CD68+)", "1": "T_cytotoxic(CD3+_CD8a+)", ...}
    cluster_key : str
        Source column in adata.obs.
    phenotype_key : str
        Target column written in adata.obs.

    Returns
    -------
    adata : AnnData
        Same object with adata.obs[phenotype_key] added.
    """
    adata.obs[phenotype_key] = (
        adata.obs[cluster_key].astype(str).map(lambda x: name_mapping.get(x, x))
    )
    print(f"[assign_phenotype_names] Phenotype counts:")
    print(adata.obs[phenotype_key].value_counts().to_string())
    return adata


def merge_clusters(
    adata: AnnData,
    merge_map: dict[str, str],
    cluster_key: str = "cluster",
) -> AnnData:
    """Merge clusters by reassigning labels in-place.

    Useful to collapse similar clusters after inspecting the heatmap.

    Parameters
    ----------
    merge_map : dict
        E.g. {"C03": "C01", "C07": "C01"} merges C03 and C07 into C01.

    Returns
    -------
    adata : AnnData with updated adata.obs[cluster_key].
    """
    adata.obs[cluster_key] = (
        adata.obs[cluster_key].astype(str).map(lambda x: merge_map.get(x, x))
    ).astype("category")
    print(f"[merge_clusters] Cluster sizes after merge:")
    print(adata.obs[cluster_key].value_counts().sort_index().to_string())
    return adata


def save_phenotypes(
    adata: AnnData,
    output_dir: str,
    phenotype_key: str = "phenotype",
    cluster_key: str = "cluster",
) -> str:
    """Save phenotype assignments to disk.

    Writes:
    - phenotype_per_cell.csv : all obs columns including phenotype + cluster
    - adata_clustering.h5ad  : full AnnData for reloading in explorer

    Parameters
    ----------
    adata : AnnData
    output_dir : str
        Directory where files are written.
    phenotype_key : str
        Column in adata.obs with final phenotype names.
    cluster_key : str
        Column in adata.obs with raw cluster labels (kept for traceability).

    Returns
    -------
    csv_path : str
        Path to the written CSV.
    """
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "phenotype_per_cell.csv")
    adata.obs.to_csv(csv_path)
    h5_path = os.path.join(output_dir, "adata_clustering.h5ad")
    adata.write_h5ad(h5_path)
    print(f"[save_phenotypes] Saved:\n  {csv_path}\n  {h5_path}")
    return csv_path