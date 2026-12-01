"""
gmm.py

Gaussian Mixture Model (GMM) utilities for per-marker thresholding on single-cell intensity data.

Designed for MACSima/Visiopharm pipelines where, for each group (e.g., tissue/ROI/patient),
you want to:
1) Sweep k (number of Gaussian components)
2) Compute:
   - SSQ (reconstruction error via VQ to GMM means)  -> elbow curve
   - Silhouette score                                -> separation quality
   - BIC                                             -> model selection / parsimony
3) Pick an "optimal" k with the ELBOW-FLOOR rule:
   - detect elbow_k on SSQ
   - restrict allowed k to [elbow_k , elbow_k + margin]
   - within allowed ks:
       - candidates: BIC(k) <= BICmin + bic_delta
       - choose k_best by max silhouette (tie -> smaller k)
   - (fallbacks included if allowed range is empty)
4) Fit the final GMM and define the gate/threshold as:
   threshold = mean(means_of_components)

Plots:
- Evaluation plot (SSQ + Silhouette + BIC vs k) saved as SVG
- Histogram-density + GMM components plot for the chosen k saved as SVG

Dependencies:
- numpy, pandas
- matplotlib
- scikit-learn
- scipy (for vq)
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from scipy.cluster.vq import vq


# -----------------------------
# Core computations
# -----------------------------

def _fit_gmm_1d(X: np.ndarray, n_components: int, random_state: int = 10) -> GaussianMixture:
    """
    Fit a 1D GaussianMixture on X (shape: [n_samples, 1]).
    """
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        random_state=random_state,
    )
    gmm.fit(X)
    return gmm


def _ssq_vq_to_means(X: np.ndarray, means: np.ndarray) -> float:
    """
    Compute SSQ reconstruction error by assigning each sample to the nearest GMM mean (VQ),
    then summing squared distances.

    This matches your original logic:
        _, err = vq(X, cluster.means_)
        ssq = sum(err^2)

    Notes:
    - X is shape (n, 1)
    - means is shape (k, 1)
    """
    _, err = vq(X, means)
    return float(np.sum(err ** 2))


def _safe_silhouette_1d(
    X: np.ndarray,
    labels: np.ndarray,
    sample_size: int = 20_000,
    random_state: int = 10,
) -> float:
    """
    Silhouette can fail if only one label is present or if a cluster is too small.
    Return np.nan in those cases.

    sample_size caps the number of cells used for silhouette computation (O(n²)).
    With >100k cells this is essential to avoid multi-hour runtimes.
    """
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return float("nan")
    try:
        n = X.shape[0]
        ss = min(sample_size, n) if n > sample_size else None
        return float(silhouette_score(X, labels, sample_size=ss, random_state=random_state))
    except Exception:
        return float("nan")


def evaluate_gmm_k_sweep(
    values: np.ndarray,
    k_min: int = 2,
    k_max: int = 8,
    random_state: int = 10,
) -> pd.DataFrame:
    """
    Sweep k and compute SSQ, silhouette, and BIC.

    Parameters
    ----------
    values:
        1D array of intensities (raw marker intensities).
    k_min, k_max:
        Range of k to evaluate (inclusive).
    random_state:
        GMM random state.

    Returns
    -------
    pd.DataFrame with columns:
        k, ssq, silhouette, bic
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 10:
        return pd.DataFrame(columns=["k", "ssq", "silhouette", "bic"])

    X = v.reshape(-1, 1)

    rows = []
    for k in range(k_min, k_max + 1):
        gmm = _fit_gmm_1d(X, n_components=k, random_state=random_state)
        labels = gmm.predict(X)

        ssq = _ssq_vq_to_means(X, gmm.means_)
        sil = _safe_silhouette_1d(X, labels, random_state=random_state)
        bic = float(gmm.bic(X))

        rows.append({"k": k, "ssq": ssq, "silhouette": sil, "bic": bic})

    return pd.DataFrame(rows)


# -----------------------------
# Elbow detection (distance-to-line)
# -----------------------------

def detect_elbow_k(k_values: Iterable[int], costs: Iterable[float]) -> int:
    """
    Detect elbow point using "maximum vertical distance to the straight line"
    between the first and last points.

    Parameters
    ----------
    k_values:
        Iterable of k values (e.g., [2,3,4,...]).
    costs:
        Iterable of cost values (e.g., SSQ). Must be same length as k_values.

    Returns
    -------
    elbow_k (int)
    """
    ks = np.asarray(list(k_values), dtype=float)
    cs = np.asarray(list(costs), dtype=float)

    if ks.size < 3:
        return int(ks[0])

    x0, y0 = ks[0], cs[0]
    x1, y1 = ks[-1], cs[-1]

    if x1 == x0:
        return int(ks[0])

    y_line = y0 + (ks - x0) * (y1 - y0) / (x1 - x0)
    residual = np.abs(cs - y_line)

    idx = int(np.argmax(residual))
    return int(ks[idx])


# -----------------------------
# NEW k selection (elbow floor + cap)
# -----------------------------

def choose_optimal_k(
    metrics: pd.DataFrame,
    bic_fraction: float = 0.05,
    elbow_margin: int = 2,
) -> Tuple[int, int, int, pd.DataFrame]:
    """
    NEW logic:
    1) detect elbow_k on SSQ
    2) restrict search window to k in [elbow_k, elbow_k + elbow_margin]
    3) within that window:
        - BICmin
        - candidates: BIC(k) <= BICmin + bic_fraction * BIC_range_global
        - pick max silhouette (tie -> smallest k)
    bic_fraction scales the tolerance with the dataset: if BIC range is 500k,
    bic_fraction=0.05 gives a 25k tolerance (meaningful) vs hardcoded 10 (negligible).
    Returns: chosen_k, elbow_k, k_window_max, candidates_df
    """
    if metrics.empty:
        raise ValueError("metrics is empty: not enough data to select k.")

    m = metrics.copy()
    m["k"] = m["k"].astype(int)
    m["bic"] = pd.to_numeric(m["bic"], errors="coerce")
    m["ssq"] = pd.to_numeric(m["ssq"], errors="coerce")
    m["silhouette"] = pd.to_numeric(m["silhouette"], errors="coerce")

    # 1) elbow_k from SSQ
    elbow_k = detect_elbow_k(m["k"].tolist(), m["ssq"].tolist())

    # 2) window [elbow_k, elbow_k + elbow_margin] (clipped to evaluated range)
    k_min_eval = int(m["k"].min())
    k_max_eval = int(m["k"].max())
    k0 = int(np.clip(elbow_k, k_min_eval, k_max_eval))
    k1 = int(np.clip(elbow_k + int(elbow_margin), k_min_eval, k_max_eval))

    window = m[(m["k"] >= k0) & (m["k"] <= k1)].copy()
    if window.empty:
        window = m.copy()
        k0 = k_min_eval
        k1 = k_max_eval

    # 3) BIC candidates inside window — tolerance scales with dataset range
    bic_range = float(m["bic"].max() - m["bic"].min())
    bic_delta_eff = bic_fraction * bic_range
    bic_min = float(window["bic"].min())
    cand = window[window["bic"] <= bic_min + bic_delta_eff].copy()
    if cand.empty:
        cand = window.copy()

    # pick by silhouette (NaN -> -inf), tie -> smallest k
    cand["_sil"] = cand["silhouette"].fillna(-np.inf)
    cand_sorted = cand.sort_values(["_sil", "k"], ascending=[False, True])
    chosen_k = int(cand_sorted.iloc[0]["k"])

    cand = cand.drop(columns=["_sil"], errors="ignore")
    return chosen_k, int(elbow_k), int(k1), cand

# -----------------------------
# Plotting (SVG)
# -----------------------------

def save_gmm_evaluation_plot_svg(
    metrics: pd.DataFrame,
    outpath_svg: str,
    title: str,
    chosen_k: Optional[int] = None,
    elbow_k: Optional[int] = None,
    k_cap: Optional[int] = None,
) -> None:
    """
    Save evaluation curves (SSQ, Silhouette, BIC) as a single SVG figure.
    """
    os.makedirs(os.path.dirname(outpath_svg) or ".", exist_ok=True)

    m = metrics.sort_values("k")
    ks = m["k"].to_numpy()
    ssq = m["ssq"].to_numpy()
    sil = m["silhouette"].to_numpy()
    bic = m["bic"].to_numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(ks, ssq, marker="o")
    axes[0].set_title("Elbow (SSQ via VQ to means)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("SSQ")

    axes[1].plot(ks, sil, marker="o")
    axes[1].set_title("Silhouette")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Score")

    axes[2].plot(ks, bic, marker="o")
    axes[2].set_title("BIC")
    axes[2].set_xlabel("k")
    axes[2].set_ylabel("BIC")

    for ax in axes:
        if elbow_k is not None:
            ax.axvline(elbow_k, linestyle="--", linewidth=1, label="elbow_k")
        if k_cap is not None:
            ax.axvline(k_cap, linestyle=":", linewidth=1, label="k_cap")
        if chosen_k is not None:
            ax.axvline(chosen_k, linestyle="-", linewidth=1.5, label="chosen_k")

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right")

    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(outpath_svg, format="svg")
    plt.close(fig)


def save_kde_and_gmm_components_svg(
    values: np.ndarray,
    n_components: int,
    outpath_svg: str,
    title: str,
    random_state: int = 10,
    bins: int = 200,
    xlabel: str = "Intensity",
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Fit GMM and plot histogram-density + Gaussian components (SVG).
    Threshold is defined as mean(means).

    Returns
    -------
    threshold, means_sorted, stds
    """
    os.makedirs(os.path.dirname(outpath_svg) or ".", exist_ok=True)

    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 10:
        raise ValueError("Not enough finite values to fit GMM.")

    X = v.reshape(-1, 1)
    gmm = _fit_gmm_1d(X, n_components=n_components, random_state=random_state)

    means_sorted = np.sort(gmm.means_.flatten())
    stds = np.sqrt(gmm.covariances_.reshape(-1))
    threshold = float(np.mean(means_sorted))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(v, bins=bins, density=True, alpha=0.35, label="Histogram (density)")

    x = np.linspace(v.min(), v.max(), 1000)
    weights = gmm.weights_.flatten()
    means0 = gmm.means_.flatten()
    stds0 = np.sqrt(gmm.covariances_.reshape(-1))

    for i in range(n_components):
        mu = means0[i]
        sig = stds0[i]
        w = weights[i]
        y = w * (1.0 / (sig * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sig) ** 2)
        ax.plot(x, y, linewidth=1.5, label=f"Comp {i+1} (μ={mu:.1f}, σ={sig:.1f})")

    ax.axvline(threshold, linestyle="--", linewidth=1.5, label=f"Threshold = mean(μ) = {threshold:.1f}")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outpath_svg, format="svg")
    plt.close(fig)

    return threshold, means_sorted, stds


# -----------------------------
# High-level helper for one marker
# -----------------------------

def gmm_threshold_one_marker(
    values: np.ndarray,
    k_min: int = 2,
    k_max: int = 8,
    bic_fraction: float = 0.05,
    elbow_margin: int = 2,
    random_state: int = 10,
) -> Tuple[float, int, pd.DataFrame]:
    """
    Full pipeline for one marker:
    - evaluate k sweep (SSQ, silhouette, BIC)
    - choose k with choose_optimal_k (elbow floor + cap, then BIC candidates, then silhouette)
    - fit final GMM and return threshold = mean(means)

    Returns
    -------
    threshold, chosen_k, metrics_df
    """
    metrics = evaluate_gmm_k_sweep(values, k_min=k_min, k_max=k_max, random_state=random_state)
    if metrics.empty:
        return float("nan"), k_min, metrics

    chosen_k, elbow_k, k_cap, _cand = choose_optimal_k(
        metrics,
        bic_fraction=bic_fraction,
        elbow_margin=elbow_margin,
    )

    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    X = v.reshape(-1, 1)
    gmm = _fit_gmm_1d(X, n_components=chosen_k, random_state=random_state)

    threshold = float(np.mean(gmm.means_.flatten()))

    metrics = metrics.copy()
    metrics.attrs["chosen_k"] = chosen_k
    metrics.attrs["elbow_k"] = elbow_k
    metrics.attrs["k_cap"] = k_cap

    return threshold, chosen_k, metrics


# -----------------------------
# CSV writer helper (manual_gate)
# -----------------------------

def write_manual_gate_csv(
    thresholds: Dict[str, float],
    out_csv: str,
    marker_col: str = "markers",
    gate_col: str = "gates",
) -> None:
    """
    Write thresholds dict to a CSV with columns: markers, gates.
    """
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df = pd.DataFrame({marker_col: list(thresholds.keys()), gate_col: list(thresholds.values())})
    df.to_csv(out_csv, index=False)
