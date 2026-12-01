"""
Vessel analysis plots — generalizable, grouping_col-driven.

Inputs are the two DataFrames produced by vessels_loader.load_vessels_visiopharm:
  objects_df  – one row per detected vessel
  image_df    – one row per ROI/image

The comparison axis is entirely driven by ``grouping_col`` (e.g. "Group",
"Condition", "Driver").  No column names are hardcoded to any specific project.

Main entry point: ``run()``.

Plot catalogue
--------------
Global plots (one figure each, across all patients):
  1. Summary        – vessel count, total area (ROI-level) and per-vessel
                      area distribution (vessel-level) split by group.
  2. Morphology     – LEN, RAM, ENDS distributions split by group.
  3. LEN vs RAM     – scatter correlation, one panel per group.

Per-patient plots (one figure per patient, written only if per_patient=True):
  4. Summary per patient – rows = ROIs of that patient,
                           cols = count / total-area / per-vessel area violin.

Confocal Microscopy Unit – CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── Visiopharm column names (skeleton APP output) ────────────────────────────
_COL_AREA  = "Vessels Area"
_COL_LEN   = "Vessels Skeleton Mayor Axis Length"
_COL_RAM   = "Numer Ramifications per Vessel"   # Visiopharm typo preserved
_COL_ENDS  = "Number Ends per Vessel"
_ROI_KEY   = ["Experiment", "Patient", "ROI"]


# ── Color utilities ──────────────────────────────────────────────────────────

def _patient_color_map(
    patients: List[str],
) -> Dict[str, Tuple[float, float, float, float]]:
    patients = sorted(set(str(p) for p in patients if pd.notna(p)))
    n = len(patients)
    if n <= 20:
        cmap = plt.get_cmap("tab20")
        return {p: cmap(i % 20) for i, p in enumerate(patients)}
    cmap = plt.get_cmap("turbo")
    return {p: cmap(i / max(1, n - 1)) for i, p in enumerate(patients)}


def _roi_color_map(
    roi_ids: List[str],
) -> Dict[str, Tuple[float, float, float, float]]:
    roi_ids = sorted(set(str(r) for r in roi_ids if pd.notna(r)))
    cmap = plt.get_cmap("tab20")
    return {r: cmap(i % 20) for i, r in enumerate(roi_ids)}


# ── Statistics ───────────────────────────────────────────────────────────────

def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return np.nan
    xr = pd.Series(x[m]).rank(method="average").to_numpy(float)
    yr = pd.Series(y[m]).rank(method="average").to_numpy(float)
    xr -= xr.mean()
    yr -= yr.mean()
    den = np.sqrt((xr**2).sum()) * np.sqrt((yr**2).sum())
    return float((xr * yr).sum() / den) if den > 0 else np.nan


# ── ROI-level aggregation ────────────────────────────────────────────────────

def _agg_roi(objects_df: pd.DataFrame, grouping_col: str) -> pd.DataFrame:
    """
    Aggregate vessel-level data to ROI level (count + sum area).

    When ``analyzed_area_um2`` is present (added by vessels_geofilter), also
    derive normalised metrics:
      - vessel_count_density_per_mm2 = n_vessels / (analysed area in mm²)
      - vessel_area_fraction_pct     = 100 · Σ vessel area / analysed area
    """
    grp = [c for c in _ROI_KEY + [grouping_col, "Patient"]
           if c in objects_df.columns]
    grp = list(dict.fromkeys(grp))   # deduplicate, preserve order
    roi_df = (
        objects_df.groupby(grp, dropna=False)
        .agg(
            n_vessels=(_COL_AREA, "size"),
            sum_vessel_area_um2=(_COL_AREA, "sum"),
        )
        .reset_index()
    )
    if "analyzed_area_um2" in objects_df.columns:
        area = (objects_df.groupby(grp, dropna=False)["analyzed_area_um2"]
                .first().reset_index(name="analyzed_area_um2"))
        roi_df = roi_df.merge(area, on=grp, how="left")
        mm2 = roi_df["analyzed_area_um2"].replace(0, np.nan) / 1e6
        roi_df["vessel_count_density_per_mm2"] = roi_df["n_vessels"] / mm2
        roi_df["vessel_area_fraction_pct"] = (
            100.0 * roi_df["sum_vessel_area_um2"]
            / roi_df["analyzed_area_um2"].replace(0, np.nan)
        )
    return roi_df


def _summary_metrics(roi_df: pd.DataFrame):
    """
    Return (count_col, count_label, area_col, area_label) for the summary panels.

    Uses normalised density/fraction when the geofilter ran, else raw values.
    """
    if "vessel_count_density_per_mm2" in roi_df.columns:
        return ("vessel_count_density_per_mm2", "Vessel density (vessels/mm²)",
                "vessel_area_fraction_pct",     "Vessel area fraction (%)")
    return ("n_vessels", "Total vessel count",
            "sum_vessel_area_um2", "Sum vessel area (µm²)")


def _ordered_groups(df: pd.DataFrame, grouping_col: str) -> List[str]:
    return sorted(df[grouping_col].dropna().astype(str).unique().tolist())


# ── Shared scatter helpers ───────────────────────────────────────────────────

def _group_xmap(groups: List[str]) -> Dict[str, int]:
    return {g: i for i, g in enumerate(groups)}


def _scatter_roi_by_group(
    ax: plt.Axes,
    roi_df: pd.DataFrame,
    y_col: str,
    groups: List[str],
    x_map: Dict[str, int],
    rng: np.random.Generator,
    pat_colors: Dict,
    jitter: float = 0.20,
    point_size: float = 35.0,
    grouping_col: str = "Group",
) -> None:
    """Scatter ROI-level points by group with median bar; dots coloured by Patient."""
    for g in groups:
        sub = roi_df[roi_df[grouping_col].astype(str) == g]
        xs = x_map[g] + rng.uniform(-jitter, jitter, size=len(sub))
        for k, (_, r) in enumerate(sub.iterrows()):
            c = pat_colors.get(str(r.get("Patient", "")), (0.4, 0.4, 0.4, 1.0))
            ax.scatter(xs[k], float(r[y_col]), s=point_size, color=c,
                       alpha=0.85, zorder=3)
        vals = sub[y_col].to_numpy(float)
        if np.isfinite(vals).any():
            med = np.nanmedian(vals)
            ax.plot([x_map[g] - 0.32, x_map[g] + 0.32], [med, med],
                    lw=1.8, color="black", alpha=0.75, zorder=4)
    ax.set_xticks(list(x_map.values()))
    ax.set_xticklabels(list(x_map.keys()), rotation=35, ha="right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.25)


def _violin_vessel_by_group(
    ax: plt.Axes,
    objects_df: pd.DataFrame,
    y_col: str,
    groups: List[str],
    x_map: Dict[str, int],
    rng: np.random.Generator,
    pat_colors: Dict,
    grouping_col: str = "Group",
    jitter: float = 0.22,
    point_size: float = 7.0,
    violin_alpha: float = 0.28,
) -> None:
    """Violin + jittered vessel-level dots by group; dots coloured by Patient."""
    for g in groups:
        sub = objects_df[objects_df[grouping_col].astype(str) == g].copy()
        vals = pd.to_numeric(sub[y_col], errors="coerce").to_numpy(float)
        vals_fin = vals[np.isfinite(vals)]
        if vals_fin.size == 0:
            continue
        parts = ax.violinplot(
            [vals_fin], positions=[x_map[g]], widths=0.7,
            showmeans=False, showmedians=True,
        )
        for pc in parts.get("bodies", []):
            pc.set_alpha(violin_alpha)
        sub2 = sub[np.isfinite(pd.to_numeric(sub[y_col], errors="coerce"))].copy()
        xs = x_map[g] + rng.uniform(-jitter, jitter, size=len(sub2))
        for k, (_, r) in enumerate(sub2.iterrows()):
            c = pat_colors.get(str(r.get("Patient", "")), (0.4, 0.4, 0.4, 1.0))
            ax.scatter(xs[k], float(pd.to_numeric(r[y_col], errors="coerce")),
                       s=point_size, color=c, alpha=0.50, zorder=3)
    ax.set_xticks(list(x_map.values()))
    ax.set_xticklabels(list(x_map.keys()), rotation=35, ha="right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.25)


def _patient_legend(fig: plt.Figure, pat_colors: Dict, max_items: int = 30) -> None:
    handles, labels = [], []
    for p, c in sorted(pat_colors.items()):
        handles.append(
            plt.Line2D([0], [0], marker="o", linestyle="",
                       markerfacecolor=c, markeredgecolor=c, markersize=7)
        )
        labels.append(str(p))
    if len(handles) > max_items:
        handles = handles[:max_items]
        labels  = labels[:max_items] + [f"… ({len(pat_colors) - max_items} more)"]
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               fontsize=8, frameon=False, title="Patient")


# ── 1. Global summary plot ───────────────────────────────────────────────────

def plot_summary_global(
    objects_df: pd.DataFrame,
    outdir: str,
    grouping_col: str,
    marker_name: str = "",
    jitter: float = 0.20,
    save_dpi: int = 220,
) -> str:
    """
    One figure, 3 panels — all patients combined, comparison by grouping_col.

    (A) Vessel count per ROI   (ROI-level, scatter)
    (B) Total vessel area per ROI  (ROI-level, scatter, µm²)
    (C) Per-vessel area distribution   (vessel-level, violin + dots)

    Dots coloured by Patient.  Median bar shown for A/B.
    """
    os.makedirs(outdir, exist_ok=True)

    if grouping_col not in objects_df.columns:
        print(f"[Vessels] WARNING: '{grouping_col}' not in objects_df — skipping summary.")
        return ""

    groups    = _ordered_groups(objects_df, grouping_col)
    x_map     = _group_xmap(groups)
    roi_df    = _agg_roi(objects_df, grouping_col)
    patients  = objects_df["Patient"].dropna().astype(str).unique().tolist()
    pat_colors = _patient_color_map(patients)
    rng       = np.random.default_rng(0)

    count_col, count_lbl, area_col, area_lbl = _summary_metrics(roi_df)

    fig, axes = plt.subplots(1, 3, figsize=(max(12, len(groups) * 3.5), 6))

    # (A) vessel count / density per ROI
    _scatter_roi_by_group(axes[0], roi_df, count_col, groups, x_map, rng,
                          pat_colors, jitter=jitter, grouping_col=grouping_col)
    axes[0].set_title(f"(A) {count_lbl} per ROI", fontsize=12, fontweight="bold")
    axes[0].set_ylabel(count_lbl)
    axes[0].set_xlabel(grouping_col)

    # (B) total vessel area / area fraction per ROI
    _scatter_roi_by_group(axes[1], roi_df, area_col, groups, x_map, rng,
                          pat_colors, jitter=jitter, grouping_col=grouping_col)
    axes[1].set_title(f"(B) {area_lbl} per ROI", fontsize=12, fontweight="bold")
    axes[1].set_ylabel(area_lbl)
    axes[1].set_xlabel(grouping_col)

    # (C) per-vessel area distribution
    _violin_vessel_by_group(axes[2], objects_df, _COL_AREA, groups, x_map, rng,
                            pat_colors, grouping_col=grouping_col)
    axes[2].set_title("(C) Per-vessel area distribution", fontsize=12, fontweight="bold")
    axes[2].set_ylabel("Vessel area (µm²)")
    axes[2].set_xlabel(grouping_col)

    label = f" – {marker_name}" if marker_name else ""
    fig.suptitle(f"Vessel summary{label} | by {grouping_col}",
                 fontsize=14, fontweight="bold", y=1.01)

    _patient_legend(fig, pat_colors)
    fig.tight_layout()

    outpath = os.path.join(outdir, "vessels_summary_global.png")
    fig.savefig(outpath, dpi=save_dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[Vessels] Saved: {outpath}")
    return outpath


# ── 2. Global morphology plot ────────────────────────────────────────────────

def plot_morphology_global(
    objects_df: pd.DataFrame,
    outdir: str,
    grouping_col: str,
    marker_name: str = "",
    save_dpi: int = 220,
) -> str:
    """
    One figure, 3 panels (LEN, RAM, ENDS) — violin + dots by group.

    Dots coloured by Patient.
    """
    os.makedirs(outdir, exist_ok=True)

    if grouping_col not in objects_df.columns:
        print(f"[Vessels] WARNING: '{grouping_col}' not in objects_df — skipping morphology.")
        return ""

    metrics = [
        (_COL_LEN,  "Skeleton major axis length"),
        (_COL_RAM,  "Ramifications per vessel"),
        (_COL_ENDS, "Ends per vessel"),
    ]

    # Coerce metric columns to numeric
    df = objects_df.copy()
    for col, _ in metrics:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    groups    = _ordered_groups(df, grouping_col)
    x_map     = _group_xmap(groups)
    patients  = df["Patient"].dropna().astype(str).unique().tolist()
    pat_colors = _patient_color_map(patients)
    rng       = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 3, figsize=(max(14, len(groups) * 3.5), 6))

    for ax, (col, title) in zip(axes, metrics):
        if col not in df.columns:
            ax.axis("off")
            ax.set_title(title, fontsize=12, fontweight="bold")
            continue
        _violin_vessel_by_group(ax, df, col, groups, x_map, rng,
                                pat_colors, grouping_col=grouping_col)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(grouping_col)

    axes[0].set_ylabel("Length (µm)")
    axes[1].set_ylabel("Ramifications per vessel")
    axes[2].set_ylabel("Ends per vessel")

    label = f" – {marker_name}" if marker_name else ""
    fig.suptitle(f"Vessel morphology{label} | by {grouping_col}",
                 fontsize=14, fontweight="bold", y=1.01)

    _patient_legend(fig, pat_colors)
    fig.tight_layout()

    outpath = os.path.join(outdir, "vessels_morphology_global.png")
    fig.savefig(outpath, dpi=save_dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[Vessels] Saved: {outpath}")
    return outpath


# ── 3. Global LEN vs RAM correlation ─────────────────────────────────────────

def plot_len_vs_ram_global(
    objects_df: pd.DataFrame,
    outdir: str,
    grouping_col: str,
    marker_name: str = "",
    point_size: float = 9.0,
    save_dpi: int = 220,
) -> str:
    """
    One panel per group — LEN vs RAM scatter, dots coloured by Patient.

    Spearman ρ annotated in each panel.
    """
    os.makedirs(outdir, exist_ok=True)

    if grouping_col not in objects_df.columns:
        print(f"[Vessels] WARNING: '{grouping_col}' not in objects_df — skipping correlation.")
        return ""

    df = objects_df.copy()
    for col in [_COL_LEN, _COL_RAM]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[c for c in [_COL_LEN, _COL_RAM] if c in df.columns])
    if df.empty:
        print("[Vessels] No valid LEN/RAM data — skipping correlation plot.")
        return ""

    groups    = _ordered_groups(df, grouping_col)
    patients  = df["Patient"].dropna().astype(str).unique().tolist()
    pat_colors = _patient_color_map(patients)

    ncols = len(groups)
    fig_w = max(5.0 * ncols, 8.0)
    fig, axes = plt.subplots(1, ncols, figsize=(fig_w, 5.5), squeeze=False)

    for j, g in enumerate(groups):
        ax  = axes[0, j]
        sub = df[df[grouping_col].astype(str) == g]

        if sub.empty or _COL_LEN not in sub.columns or _COL_RAM not in sub.columns:
            ax.axis("off")
            ax.set_title(g, fontsize=11, fontweight="bold")
            continue

        for _, r in sub.iterrows():
            c = pat_colors.get(str(r.get("Patient", "")), (0.4, 0.4, 0.4, 1.0))
            ax.scatter(float(r[_COL_LEN]), float(r[_COL_RAM]),
                       s=point_size, color=c, alpha=0.60)

        rho     = _spearman_rho(sub[_COL_LEN].to_numpy(float),
                                sub[_COL_RAM].to_numpy(float))
        rho_txt = f"{rho:.2f}" if np.isfinite(rho) else "NA"

        ax.set_title(g, fontsize=11, fontweight="bold")
        ax.set_xlabel("Skeleton major axis length (µm)", fontsize=9)
        if j == 0:
            ax.set_ylabel("Ramifications per vessel", fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.text(0.03, 0.96, f"Spearman ρ = {rho_txt}",
                transform=ax.transAxes, ha="left", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                          alpha=0.75, linewidth=0.0))

    label = f" – {marker_name}" if marker_name else ""
    fig.suptitle(f"LEN vs RAM correlation{label} | by {grouping_col}",
                 fontsize=13, fontweight="bold", y=1.01)

    _patient_legend(fig, pat_colors)
    fig.tight_layout()

    outpath = os.path.join(outdir, "vessels_len_vs_ram_global.png")
    fig.savefig(outpath, dpi=save_dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[Vessels] Saved: {outpath}")
    return outpath


# ── 4. Per-patient summary ───────────────────────────────────────────────────

def plot_summary_per_patient(
    objects_df: pd.DataFrame,
    patient: str,
    outdir: str,
    grouping_col: str,
    marker_name: str = "",
    jitter: float = 0.18,
    point_size: float = 60.0,
    violin_alpha: float = 0.30,
    save_dpi: int = 220,
) -> Optional[str]:
    """
    One figure per patient — single row, 3 panels.

    All ROIs appear as coloured dots (one colour per ROI) in each panel:
      (A) Vessel count per ROI          (scatter, all ROIs at x=0 with jitter)
      (B) Total vessel area per ROI     (scatter, same layout)
      (C) Per-vessel area distribution  (side-by-side violin, one per ROI)

    A legend maps ROI label → colour.
    """
    sub = objects_df[objects_df["Patient"].astype(str) == str(patient)].copy()
    if sub.empty:
        return None

    roi_labels = sorted(sub["ROI"].dropna().astype(str).unique().tolist())
    if not roi_labels:
        return None

    os.makedirs(outdir, exist_ok=True)

    roi_df     = _agg_roi(sub, grouping_col)
    roi_colors = _roi_color_map(roi_labels)
    rng        = np.random.default_rng(0)

    count_col, count_lbl, area_col, area_lbl = _summary_metrics(roi_df)

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(13.0, 5.0))

    # ── (A) Vessel count / density per ROI ───────────────────────────────────
    for roi in roi_labels:
        row = roi_df[roi_df["ROI"] == roi]
        c   = roi_colors[roi]
        for _, r in row.iterrows():
            x = rng.uniform(-jitter, jitter)
            axA.scatter(x, float(r[count_col]), s=point_size, color=c,
                        alpha=0.90, zorder=3, label=roi)
    # median line across all ROIs for this patient
    all_counts = roi_df[count_col].to_numpy(float)
    if np.isfinite(all_counts).any():
        axA.axhline(np.nanmedian(all_counts), lw=1.5, color="black",
                    alpha=0.6, linestyle="--", zorder=2)
    axA.set_title(f"(A) {count_lbl}", fontsize=11, fontweight="bold")
    axA.set_ylabel(count_lbl)
    axA.set_xticks([])
    axA.set_xlim(-0.6, 0.6)
    axA.grid(True, axis="y", alpha=0.25)

    # ── (B) Total vessel area / area fraction per ROI ────────────────────────
    for roi in roi_labels:
        row = roi_df[roi_df["ROI"] == roi]
        c   = roi_colors[roi]
        for _, r in row.iterrows():
            x = rng.uniform(-jitter, jitter)
            axB.scatter(x, float(r[area_col]), s=point_size,
                        color=c, alpha=0.90, zorder=3)
    all_areas = roi_df[area_col].to_numpy(float)
    if np.isfinite(all_areas).any():
        axB.axhline(np.nanmedian(all_areas), lw=1.5, color="black",
                    alpha=0.6, linestyle="--", zorder=2)
    axB.set_title(f"(B) {area_lbl}", fontsize=11, fontweight="bold")
    axB.set_ylabel(area_lbl)
    axB.set_xticks([])
    axB.set_xlim(-0.6, 0.6)
    axB.grid(True, axis="y", alpha=0.25)

    # ── (C) Per-vessel area distribution — side-by-side violin ───────────────
    x_positions = list(range(len(roi_labels)))
    for xi, roi in zip(x_positions, roi_labels):
        c    = roi_colors[roi]
        vals = pd.to_numeric(sub[sub["ROI"] == roi][_COL_AREA], errors="coerce") \
                 .dropna().to_numpy(float)
        if vals.size == 0:
            continue
        parts = axC.violinplot([vals], positions=[xi], widths=0.7,
                               showmeans=False, showmedians=True)
        for pc in parts.get("bodies", []):
            pc.set_facecolor(c)
            pc.set_alpha(violin_alpha)
        xs = xi + rng.uniform(-0.20, 0.20, size=len(vals))
        axC.scatter(xs, vals, s=5.0, color=c, alpha=0.45, zorder=3)

    axC.set_title("(C) Per-vessel area distribution", fontsize=11, fontweight="bold")
    axC.set_ylabel("Vessel area (µm²)")
    axC.set_xticks(x_positions)
    axC.set_xticklabels(roi_labels, rotation=30, ha="right", fontsize=9)
    axC.grid(True, axis="y", alpha=0.25)

    # ── Legend ────────────────────────────────────────────────────────────────
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="",
                   markerfacecolor=roi_colors[r], markeredgecolor=roi_colors[r],
                   markersize=8)
        for r in roi_labels
    ]
    fig.legend(handles, roi_labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               fontsize=9, frameon=False, title="ROI")

    # ── Title ─────────────────────────────────────────────────────────────────
    grp_vals = sub[grouping_col].dropna().astype(str).unique() \
        if grouping_col in sub.columns else []
    grp_str  = grp_vals[0] if len(grp_vals) == 1 else "; ".join(grp_vals)
    exp_vals = sub["Experiment"].dropna().astype(str).unique()
    exp_str  = exp_vals[0] if len(exp_vals) == 1 else "/".join(exp_vals)
    label    = f" – {marker_name}" if marker_name else ""

    fig.suptitle(
        f"Vessel summary{label}  |  Patient={patient}  |  "
        f"{grouping_col}={grp_str}  |  Exp={exp_str}",
        fontsize=11, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    safe_pid = str(patient).replace(" ", "_").replace("/", "_")
    outpath  = os.path.join(outdir, f"vessels_summary_{safe_pid}.png")
    fig.savefig(outpath, dpi=save_dpi, bbox_inches="tight")
    plt.close(fig)
    return outpath


# ── 5. Per-patient morphology ────────────────────────────────────────────────

def plot_morphology_per_patient(
    objects_df: pd.DataFrame,
    patient: str,
    outdir: str,
    grouping_col: str,
    marker_name: str = "",
    violin_alpha: float = 0.30,
    save_dpi: int = 220,
) -> Optional[str]:
    """
    One figure per patient — single row, 3 panels (LEN, RAM, ENDS).

    Each panel shows side-by-side violins, one per ROI, coloured by ROI.
    Vessel-level dots overlaid on each violin.
    """
    sub = objects_df[objects_df["Patient"].astype(str) == str(patient)].copy()
    if sub.empty:
        return None

    for col in [_COL_LEN, _COL_RAM, _COL_ENDS]:
        if col in sub.columns:
            sub[col] = pd.to_numeric(sub[col], errors="coerce")

    roi_labels = sorted(sub["ROI"].dropna().astype(str).unique().tolist())
    if not roi_labels:
        return None

    os.makedirs(outdir, exist_ok=True)

    roi_colors  = _roi_color_map(roi_labels)
    x_positions = list(range(len(roi_labels)))
    rng         = np.random.default_rng(0)

    metrics = [
        (_COL_LEN,  "Skeleton major axis length (µm)"),
        (_COL_RAM,  "Ramifications per vessel"),
        (_COL_ENDS, "Ends per vessel"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 5.0))

    for ax, (col, ylabel) in zip(axes, metrics):
        if col not in sub.columns:
            ax.axis("off")
            ax.set_title(ylabel, fontsize=11, fontweight="bold")
            continue

        for xi, roi in zip(x_positions, roi_labels):
            c    = roi_colors[roi]
            vals = sub[sub["ROI"] == roi][col].dropna().to_numpy(float)
            if vals.size == 0:
                continue
            parts = ax.violinplot([vals], positions=[xi], widths=0.7,
                                  showmeans=False, showmedians=True)
            for pc in parts.get("bodies", []):
                pc.set_facecolor(c)
                pc.set_alpha(violin_alpha)
            xs = xi + rng.uniform(-0.20, 0.20, size=len(vals))
            ax.scatter(xs, vals, s=5.0, color=c, alpha=0.45, zorder=3)

        ax.set_title(ylabel, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(roi_labels, rotation=30, ha="right", fontsize=9)
        ax.grid(True, axis="y", alpha=0.25)

    # legend
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="",
                   markerfacecolor=roi_colors[r], markeredgecolor=roi_colors[r],
                   markersize=8)
        for r in roi_labels
    ]
    fig.legend(handles, roi_labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               fontsize=9, frameon=False, title="ROI")

    grp_vals = sub[grouping_col].dropna().astype(str).unique() \
        if grouping_col in sub.columns else []
    grp_str  = grp_vals[0] if len(grp_vals) == 1 else "; ".join(grp_vals)
    exp_vals = sub["Experiment"].dropna().astype(str).unique()
    exp_str  = exp_vals[0] if len(exp_vals) == 1 else "/".join(exp_vals)
    label    = f" – {marker_name}" if marker_name else ""

    fig.suptitle(
        f"Vessel morphology{label}  |  Patient={patient}  |  "
        f"{grouping_col}={grp_str}  |  Exp={exp_str}",
        fontsize=11, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    safe_pid = str(patient).replace(" ", "_").replace("/", "_")
    outpath  = os.path.join(outdir, f"vessels_morphology_{safe_pid}.png")
    fig.savefig(outpath, dpi=save_dpi, bbox_inches="tight")
    plt.close(fig)
    return outpath


# ── 6. Per-patient LEN vs RAM correlation ────────────────────────────────────

def plot_len_vs_ram_per_patient(
    objects_df: pd.DataFrame,
    patient: str,
    outdir: str,
    grouping_col: str,
    marker_name: str = "",
    point_size: float = 9.0,
    save_dpi: int = 220,
) -> Optional[str]:
    """
    One figure per patient — one panel per ROI, LEN vs RAM scatter.

    Dots coloured by ROI (consistent with the other per-patient plots).
    Spearman ρ annotated per panel.
    """
    sub = objects_df[objects_df["Patient"].astype(str) == str(patient)].copy()
    if sub.empty:
        return None

    for col in [_COL_LEN, _COL_RAM]:
        if col in sub.columns:
            sub[col] = pd.to_numeric(sub[col], errors="coerce")

    sub = sub.dropna(subset=[c for c in [_COL_LEN, _COL_RAM] if c in sub.columns])
    roi_labels = sorted(sub["ROI"].dropna().astype(str).unique().tolist())
    if not roi_labels or _COL_LEN not in sub.columns or _COL_RAM not in sub.columns:
        return None

    os.makedirs(outdir, exist_ok=True)

    roi_colors = _roi_color_map(roi_labels)
    ncols      = len(roi_labels)
    fig, axes  = plt.subplots(1, ncols, figsize=(max(5.0 * ncols, 6.0), 5.0),
                               squeeze=False)

    for j, roi in enumerate(roi_labels):
        ax  = axes[0, j]
        sub_roi = sub[sub["ROI"] == roi]
        c       = roi_colors[roi]

        ax.scatter(sub_roi[_COL_LEN], sub_roi[_COL_RAM],
                   s=point_size, color=c, alpha=0.60)

        rho     = _spearman_rho(sub_roi[_COL_LEN].to_numpy(float),
                                sub_roi[_COL_RAM].to_numpy(float))
        rho_txt = f"{rho:.2f}" if np.isfinite(rho) else "NA"

        ax.set_title(roi, fontsize=11, fontweight="bold")
        ax.set_xlabel("Skeleton major axis length (µm)", fontsize=9)
        if j == 0:
            ax.set_ylabel("Ramifications per vessel", fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.text(0.03, 0.96, f"Spearman ρ = {rho_txt}",
                transform=ax.transAxes, ha="left", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                          alpha=0.75, linewidth=0.0))

    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="",
                   markerfacecolor=roi_colors[r], markeredgecolor=roi_colors[r],
                   markersize=8)
        for r in roi_labels
    ]
    fig.legend(handles, roi_labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               fontsize=9, frameon=False, title="ROI")

    grp_vals = sub[grouping_col].dropna().astype(str).unique() \
        if grouping_col in sub.columns else []
    grp_str  = grp_vals[0] if len(grp_vals) == 1 else "; ".join(grp_vals)
    exp_vals = sub["Experiment"].dropna().astype(str).unique()
    exp_str  = exp_vals[0] if len(exp_vals) == 1 else "/".join(exp_vals)
    label    = f" – {marker_name}" if marker_name else ""

    fig.suptitle(
        f"LEN vs RAM correlation{label}  |  Patient={patient}  |  "
        f"{grouping_col}={grp_str}  |  Exp={exp_str}",
        fontsize=11, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    safe_pid = str(patient).replace(" ", "_").replace("/", "_")
    outpath  = os.path.join(outdir, f"vessels_len_vs_ram_{safe_pid}.png")
    fig.savefig(outpath, dpi=save_dpi, bbox_inches="tight")
    plt.close(fig)
    return outpath


# ── Main entry point ─────────────────────────────────────────────────────────

def run(
    objects_df: pd.DataFrame,
    image_df: pd.DataFrame,
    outdir: str,
    grouping_col: str,
    marker_name: str = "",
    per_patient: bool = True,
    save_dpi: int = 220,
) -> None:
    """
    Run the full vessel analysis pipeline and save all plots.

    Parameters
    ----------
    objects_df : pd.DataFrame
        One row per vessel (from vessels_loader.load_vessels_visiopharm).
    image_df : pd.DataFrame
        One row per ROI/image (from vessels_loader.load_vessels_visiopharm).
    outdir : str
        Root output directory.  Sub-folders are created automatically:
        ``{outdir}/global/`` and ``{outdir}/per_patient/``.
    grouping_col : str
        Metadata column used as the comparison axis (e.g. ``"Group"``).
    marker_name : str
        Short label included in figure titles (e.g. ``"CD31"``).
    per_patient : bool
        Whether to generate one summary figure per patient.
    save_dpi : int
        DPI for all saved PNGs.
    """
    # ── Apply geofilter results, if present ──────────────────────────────────
    # Keep only vessels the geofilter marked as included (keep) in a validly
    # mapped ROI (mapping_ok), and attach the per-ROI analysed area so the
    # summary panels can report density / area fraction.
    objects_df = objects_df.copy()
    if "keep" in objects_df.columns and "mapping_ok" in objects_df.columns:
        n0 = len(objects_df)
        objects_df = objects_df[objects_df["keep"] & objects_df["mapping_ok"]].copy()
        print(f"[Vessels] Geofilter: {len(objects_df):,}/{n0:,} vessels retained "
              f"(kept & validly mapped).")
    if ("analyzed_area_um2" not in objects_df.columns
            and "analyzed_area_um2" in image_df.columns):
        key = [c for c in ["Experiment", "Patient", "ROI"] if c in objects_df.columns
               and c in image_df.columns]
        objects_df = objects_df.merge(
            image_df[key + ["analyzed_area_um2"]].drop_duplicates(key),
            on=key, how="left")

    global_dir  = os.path.join(outdir, "global")
    patient_dir = os.path.join(outdir, "per_patient")

    os.makedirs(global_dir, exist_ok=True)
    if per_patient:
        os.makedirs(patient_dir, exist_ok=True)

    # ── Global plots ─────────────────────────────────────────────────────────
    print(f"\n[Vessels] Running global summary ({marker_name})...")
    plot_summary_global(
        objects_df=objects_df, outdir=global_dir,
        grouping_col=grouping_col, marker_name=marker_name, save_dpi=save_dpi,
    )

    print(f"[Vessels] Running global morphology ({marker_name})...")
    plot_morphology_global(
        objects_df=objects_df, outdir=global_dir,
        grouping_col=grouping_col, marker_name=marker_name, save_dpi=save_dpi,
    )

    print(f"[Vessels] Running global LEN vs RAM ({marker_name})...")
    plot_len_vs_ram_global(
        objects_df=objects_df, outdir=global_dir,
        grouping_col=grouping_col, marker_name=marker_name, save_dpi=save_dpi,
    )

    # ── Per-patient plots ─────────────────────────────────────────────────────
    if per_patient:
        patients = sorted(objects_df["Patient"].dropna().astype(str).unique().tolist())
        print(f"[Vessels] Generating per-patient plots for {len(patients)} patients...")
        for pat in patients:
            for fn, label in [
                (plot_summary_per_patient,      "summary"),
                (plot_morphology_per_patient,   "morphology"),
                (plot_len_vs_ram_per_patient,   "correlation"),
            ]:
                out = fn(
                    objects_df=objects_df, patient=pat,
                    outdir=patient_dir, grouping_col=grouping_col,
                    marker_name=marker_name, save_dpi=save_dpi,
                )
                if out:
                    print(f"  [Vessels] {label}: {os.path.basename(out)}")

    print(f"[Vessels] Analysis complete. Output: {outdir}")
