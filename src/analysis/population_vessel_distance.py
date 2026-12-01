"""population_vessel_distance.py"""

"""
Per-cell distance from any filtered cell population to the nearest vessel of
any classified GeoJSON vessel mask (CD31, CDH5, ...).

Fully generalised, no population or marker hardcoded:
  - Population selection reuses the same {column: value_or_[values]} AND/OR
    filter semantics as `analysis_filters` (see utils/filters.py) — e.g.
    {Glut1_pos: 1} or {phenotype: ["CD3+CD8+", "CD8+"]}.
  - Vessel marker is picked the same way `vessels_analyses` already does:
    `vessel_class` + `geojson_subdir` (under `annotation_dir`).
One config entry = one population x one vessel marker. Run several entries
to compare populations or markers.

Distance semantics
-------------------
For each cell we compute the distance to EVERY individual vessel in its ROI
(the vessel GeoJSON class is typically one MultiPolygon feature; each part of
it is treated as one vessel) and aggregate per the requested `stats`:
  - "min"  : distance to the nearest vessel (the usual case).
  - "mean" : average distance across every vessel in the ROI.
  - "max"  : distance to the farthest vessel in the ROI.

`shapely.distance(point, polygon)` is NOT a distance to the vessel's
centroid: it is 0 when the point falls inside the polygon, and otherwise the
distance to the polygon's nearest boundary point — i.e. distance to the real
vessel perimeter. Coordinates of that nearest boundary point are recovered
with `shapely.ops.nearest_points` and reported alongside "min" only, since
"mean"/"max" have no single associated point. Cells that fall inside a
vessel keep a real 0 µm distance rather than a separate flag.

Reuses the same ROI lookup and µm -> pixel conversion already validated for
the QuPath TissUUmaps overlay / polygon_classifiers (find_ome_tiff /
find_geojson): QuPath GeoJSON coordinates are in pixels, cell centroids are
in microns, so X_pixel = X_um / px_size_x (isotropic pixel size assumed,
same convention as vessels_geofilter and polygon_classifiers).

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPoly
from shapely.geometry import shape
from shapely.ops import nearest_points, unary_union

from qc.generate_tissuumaps import find_ome_tiff, get_ome_metadata
from qc.tissuumaps_geojson import find_geojson
from utils.filters import apply_row_filters

_VALID_STATS = ("min", "mean", "max")
_GROUP_COLS = ["Experiment", "Patient", "Tissue", "MACSima ROI"]


def _load_vessel_parts(geojson_path: str, vessel_class: str) -> list:
    """Individual vessel polygons for one classification (e.g. "CD31").

    The GeoJSON class is normally exported as a single MultiPolygon feature;
    each of its parts is treated as one vessel. Returns [] if the class has
    no feature in this ROI's GeoJSON (a real "no vessels here", not an error).
    """
    with open(geojson_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    features = data["features"] if isinstance(data, dict) else data

    geoms = []
    for feat in features:
        props = feat.get("properties", {}) or {}
        classification = props.get("classification") or {}
        name = classification.get("name", "") if isinstance(classification, dict) else ""
        if name == vessel_class and feat.get("geometry"):
            geoms.append(shape(feat["geometry"]))
    if not geoms:
        return []

    merged = unary_union(geoms)
    return list(merged.geoms) if hasattr(merged, "geoms") else [merged]


_OVERLAY_MAX_LONG_EDGE_PX = 3000  # cap rendered resolution so files stay manageable
_OVERLAY_DPI = 150


def _save_distance_overlay(
    vessel_parts: list, x_px, y_px, dist_um, W: int, H: int, title: str, outpath: str,
) -> None:
    """Vessel outlines + population cells coloured by distance (µm), continuous colormap.

    Rendered close to the ROI's native pixel resolution (capped at
    _OVERLAY_MAX_LONG_EDGE_PX on the long edge, never upscaled past native) so the
    PNG can actually be zoomed into in an image viewer — a fixed small figsize/dpi
    would downsample a multi-thousand-pixel ROI into a few hundred pixels, making
    every point render as an oversized, indistinguishable blob.
    """
    px_scale = min(1.0, _OVERLAY_MAX_LONG_EDGE_PX / max(W, H))
    fig_w_in = (W * px_scale) / _OVERLAY_DPI
    fig_h_in = (H * px_scale) / _OVERLAY_DPI

    fig, ax = plt.subplots(figsize=(fig_w_in, fig_h_in))
    polys = [MplPoly(np.asarray(p.exterior.coords)) for p in vessel_parts
             if getattr(p, "exterior", None)]
    if polys:
        ax.add_collection(PatchCollection(polys, facecolor="0.85", edgecolor="0.55", lw=0.3))
    sc = ax.scatter(x_px, y_px, s=1.5, c=dist_um, cmap="viridis",
                     edgecolors="none", alpha=0.85)
    fig.colorbar(sc, ax=ax, label="Distance (µm)", shrink=0.8)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath, dpi=_OVERLAY_DPI, bbox_inches="tight")
    plt.close(fig)


def run_population_vessel_distance(entry_cfg: dict, pipeline_cfg: dict) -> pd.DataFrame | None:
    """
    Run one population -> vessel-marker distance analysis.

    entry_cfg keys:
        name             : label used for output files/folders.
        filters          : {column: value_or_[values]} — population selector,
                            same semantics as analysis_filters.
        vessel_class     : classification name in the GeoJSON (e.g. "CD31").
        geojson_subdir   : subdirectory under annotation_dir holding the mask
                            (e.g. "vessels_CD31_ROIs").
        stats            : list subset of ["min", "mean", "max"]. Default ["min"].
        output_dir       : where the per-cell CSV and per-ROI summary CSV go.
        master_cells_path: optional override; defaults to
                            {output_folder}/phenotyping/master_cells.csv.
    pipeline_cfg supplies images_dir, annotation_dir, output_folder.

    Returns the per-cell DataFrame (or None if nothing could be computed).
    """
    name = entry_cfg["name"]
    filters = entry_cfg.get("filters") or {}
    vessel_class = entry_cfg["vessel_class"]
    geojson_subdir = entry_cfg["geojson_subdir"]
    stats = entry_cfg.get("stats") or ["min"]
    output_dir = entry_cfg["output_dir"]

    unknown = set(stats) - set(_VALID_STATS)
    if unknown:
        raise ValueError(f"[{name}] unknown stats {unknown}; must be in {_VALID_STATS}")

    output_folder = pipeline_cfg["output_folder"]
    images_dir = pipeline_cfg["images_dir"]
    annotation_dir = pipeline_cfg["annotation_dir"]
    seg_dir = os.path.join(annotation_dir, geojson_subdir)

    master_cells_path = entry_cfg.get("master_cells_path") or os.path.join(
        output_folder, "phenotyping", "master_cells.csv")

    print(f"\n{'='*60}")
    print(f"  Population -> vessel distance: {name}")
    print(f"{'='*60}")

    cells = pd.read_csv(master_cells_path)
    # "Tissue" is written as the literal string "NA" when a subject has no tissue
    # level (see config comments). pandas.read_csv treats "NA" as a missing-value
    # marker by default, so it comes back as a real NaN — which would then make
    # groupby(..., dropna=True) (the pandas default) silently drop every group.
    if "Tissue" in cells.columns:
        cells["Tissue"] = cells["Tissue"].fillna("NA")
    subset = apply_row_filters(cells, filters)
    print(f"[{name}] {len(subset)}/{len(cells)} cells match filters {filters}")
    if subset.empty:
        print(f"[{name}] no cells matched — skipping.")
        return None

    qc_dir = os.path.join(output_folder, "qc", "distances", name)
    os.makedirs(output_dir, exist_ok=True)

    per_cell_rows = []
    summary_rows = []

    for (experiment, patient, tissue, roi), grp in subset.groupby(_GROUP_COLS):
        tiff_path = find_ome_tiff(images_dir, experiment, patient, tissue, roi)
        geojson_path = find_geojson(seg_dir, experiment, patient, tissue, roi)

        if tiff_path is None or geojson_path is None:
            print(f"  [WARN] {experiment}/{patient}/{tissue}/{roi}: "
                  f"{'no image' if tiff_path is None else 'no GeoJSON'} found "
                  f"— {len(grp)} cell(s) skipped.")
            continue

        px_x, px_y, W, H, _ = get_ome_metadata(tiff_path)
        vessel_parts = _load_vessel_parts(geojson_path, vessel_class)
        if not vessel_parts:
            print(f"  [WARN] {experiment}/{patient}/{tissue}/{roi}: "
                  f"no '{vessel_class}' vessels in mask — {len(grp)} cell(s) skipped.")
            continue

        x_um = grp["X_centroid"].to_numpy(dtype=float)
        y_um = grp["Y_centroid"].to_numpy(dtype=float)
        x_px = x_um / px_x
        y_px = y_um / px_y
        pts = shapely.points(x_px, y_px)

        # cells x vessels distance matrix, in pixel space (vectorized broadcast).
        parts_arr = np.asarray(vessel_parts, dtype=object)
        dist_px = shapely.distance(pts[:, None], parts_arr[None, :])

        roi_df = pd.DataFrame({
            "Experiment": experiment, "Patient": patient, "Tissue": tissue,
            "MACSima ROI": roi, "ImageID": grp["ImageID"].to_numpy(),
            "cell_uid": grp["cell_uid"].to_numpy(),
            "Cell_X_um": x_um, "Cell_Y_um": y_um,
        })

        if "min" in stats:
            idx_min = dist_px.argmin(axis=1)
            dmin_px = dist_px[np.arange(len(pts)), idx_min]
            nearest_x_um = np.empty(len(pts))
            nearest_y_um = np.empty(len(pts))
            for i in range(len(pts)):
                _, nearest_on_part = nearest_points(pts[i], vessel_parts[idx_min[i]])
                nearest_x_um[i] = nearest_on_part.x * px_x
                nearest_y_um[i] = nearest_on_part.y * px_y
            roi_df["Dist_min_px"] = dmin_px
            roi_df["Dist_min_um"] = dmin_px * px_x
            roi_df["Nearest_vessel_X_um"] = nearest_x_um
            roi_df["Nearest_vessel_Y_um"] = nearest_y_um
            roi_df["vessel_part_id"] = idx_min
        if "mean" in stats:
            dmean_px = dist_px.mean(axis=1)
            roi_df["Dist_mean_px"] = dmean_px
            roi_df["Dist_mean_um"] = dmean_px * px_x
        if "max" in stats:
            dmax_px = dist_px.max(axis=1)
            roi_df["Dist_max_px"] = dmax_px
            roi_df["Dist_max_um"] = dmax_px * px_x

        per_cell_rows.append(roi_df)

        summary = {"Experiment": experiment, "Patient": patient, "Tissue": tissue,
                   "MACSima ROI": roi, "n_cells": len(grp), "n_vessels": len(vessel_parts)}
        for stat in stats:
            vals = roi_df[f"Dist_{stat}_um"]
            summary[f"Dist_{stat}_um_mean"] = vals.mean()
            summary[f"Dist_{stat}_um_median"] = vals.median()
            summary[f"Dist_{stat}_um_std"] = vals.std()
        summary_rows.append(summary)

        colour_stat = "min" if "min" in stats else stats[0]
        _save_distance_overlay(
            vessel_parts, x_px, y_px, roi_df[f"Dist_{colour_stat}_um"].to_numpy(), W, H,
            f"{experiment}/{patient} {roi} — {name} (n={len(grp)})",
            os.path.join(qc_dir, experiment, patient, f"{roi}.png"))

    if not per_cell_rows:
        print(f"[{name}] no ROI could be processed — no output written.")
        return None

    per_cell_df = pd.concat(per_cell_rows, ignore_index=True)
    per_cell_path = os.path.join(output_dir, f"{name}_per_cell.csv")
    per_cell_df.to_csv(per_cell_path, index=False)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(output_dir, f"{name}_per_roi_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    print(f"[{name}] {len(per_cell_df)} cell(s) across {len(summary_df)} ROI(s)")
    print(f"[{name}] per-cell CSV   -> {per_cell_path}")
    print(f"[{name}] per-ROI summary -> {summary_path}")
    print(f"[{name}] overlays        -> {qc_dir}")

    return per_cell_df
