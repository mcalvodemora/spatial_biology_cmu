"""polygon_classifiers.py"""

"""
Flag cells whose centroid falls inside a classified region of a per-ROI
QuPath GeoJSON (e.g. a tumor mask, a vessel mask...).

Fully config-driven: this module never hardcodes a classification name
("CK+", "CD31", ...) or a GeoJSON subdirectory — those come from the
`polygon_classifiers` config block (resolved in main.py against
`geojson_conventions`). The function below only knows "does this cell's
centroid fall inside a feature whose classification.name == class_value".

Reuses the same ROI lookup (find_ome_tiff / find_geojson) and the same
µm -> pixel conversion already validated for the QuPath TissUUmaps overlay
(qc/tissuumaps_geojson.py): QuPath GeoJSON coordinates are in pixels, cell
centroids are in microns, so X_pixel = X_um / px_size_x (no offset, no flip
— QuPath keeps a shared top-left origin between the two).

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
"""

import json

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
from shapely.ops import unary_union

from qc.generate_tissuumaps import find_ome_tiff, get_ome_metadata
from qc.tissuumaps_geojson import find_geojson


def _load_class_mask(geojson_path: str, class_value: str):
    """Union of all geometries whose properties.classification.name == class_value.

    Returns None if the file has no feature of that class (a real "no tumor
    here" result, not a lookup failure — the caller treats this as 0, not NaN).
    """
    with open(geojson_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    features = data["features"] if isinstance(data, dict) else data

    geoms = []
    for feat in features:
        props = feat.get("properties", {}) or {}
        classification = props.get("classification") or {}
        name = classification.get("name", "") if isinstance(classification, dict) else ""
        if name == class_value and feat.get("geometry"):
            geoms.append(shape(feat["geometry"]))

    if not geoms:
        return None
    return unary_union(geoms)


def flag_cells_in_geojson_class(
    cells_all: pd.DataFrame,
    images_dir: str,
    segmentation_dir: str,
    class_value: str,
    x_col: str = "Position Coordinates X Cell (microns)",
    y_col: str = "Position Coordinates Y Cell (microns)",
) -> pd.Series:
    """Per-cell 0/1/NaN membership flag for one classified region.

    Args:
        cells_all: Full cell table with Experiment/Patient/Tissue/MACSima ROI
            and the centroid columns (µm).
        images_dir: Root dir with OME-TIFFs, used only to read the pixel size
            needed to convert cell centroids (µm) into the GeoJSON's pixel space.
        segmentation_dir: Root dir with per-ROI GeoJSONs (searched via find_geojson).
        class_value: The properties.classification.name to match in the GeoJSON.
        x_col, y_col: Centroid columns in cells_all (microns).

    Returns:
        pd.Series (float, index-aligned to cells_all):
            1.0 — centroid falls inside a class_value feature
            0.0 — the ROI's GeoJSON was found, but either it has no
                  class_value feature at all, or the cell falls outside it
            NaN — no image or no GeoJSON could be located for that ROI
                  (membership could not be determined)
    """
    result = pd.Series(np.nan, index=cells_all.index, dtype="float64")

    group_cols = ["Experiment", "Patient", "Tissue", "MACSima ROI"]
    for (experiment, patient, tissue, roi), grp in cells_all.groupby(group_cols):
        tiff_path = find_ome_tiff(images_dir, experiment, patient, tissue, roi)
        geojson_path = find_geojson(segmentation_dir, experiment, patient, tissue, roi)

        if tiff_path is None or geojson_path is None:
            print(f"  [WARN] {experiment}/{patient}/{tissue}/{roi}: "
                  f"{'no image' if tiff_path is None else 'no GeoJSON'} found "
                  f"— {len(grp)} cell(s) left as NaN.")
            continue

        px_x, px_y, _, _, _ = get_ome_metadata(tiff_path)
        mask_geom = _load_class_mask(geojson_path, class_value)
        if mask_geom is None:
            # GeoJSON exists but has no feature of this class: a real 0, not NaN.
            result.loc[grp.index] = 0.0
            continue

        x_px = grp[x_col].to_numpy(dtype=float) / px_x
        y_px = grp[y_col].to_numpy(dtype=float) / px_y
        pts = shapely.points(x_px, y_px)
        inside = shapely.contains(mask_geom, pts)
        result.loc[grp.index] = inside.astype(float)

    return result


def run_polygon_classifiers(
    cells_all: pd.DataFrame,
    images_dir: str,
    default_segmentation_dir: str,
    polygon_classifiers: list,
) -> pd.DataFrame:
    """Add one 0/1/NaN column per configured polygon classifier to cells_all.

    Each entry in `polygon_classifiers` (already resolved by the caller, i.e.
    `class_value` filled in) is:
        name             : output column name (e.g. "Tumor").
        class_value      : properties.classification.name to match.
        segmentation_dir : optional override; defaults to default_segmentation_dir.
    """
    cells_all = cells_all.copy()
    for entry in polygon_classifiers:
        name = entry["name"]
        class_value = entry["class_value"]
        seg_dir = entry.get("segmentation_dir") or default_segmentation_dir
        print(f"\n[polygon_classifiers] '{name}' <- class '{class_value}' ({seg_dir})")

        col = flag_cells_in_geojson_class(
            cells_all,
            images_dir=images_dir,
            segmentation_dir=seg_dir,
            class_value=class_value,
        )
        n_pos = int((col == 1).sum())
        n_neg = int((col == 0).sum())
        n_nan = int(col.isna().sum())
        print(f"  [{name}] positive={n_pos} negative={n_neg} unresolved(NaN)={n_nan}")
        cells_all[name] = col

    return cells_all
