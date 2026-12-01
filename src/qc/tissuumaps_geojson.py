"""tissuumaps_geojson.py"""

"""
Experimental extension of generate_tissuumaps.py that adds a GeoJSON
segmentation layer (cytoplasm outlines) to each .tmap project file.

Usage: call run_with_geojson() instead of the original run().

The original generate_tissuumaps.py is NOT modified.
Once validated, the GeoJSON logic can be merged into the original.

GeoJSON folder structure expected:
    segmentation_dir/{experiment}/{subject}/[{tissue}/]{any_name_with_ROI_N}.geojson

The GeoJSON must use pixel coordinates (as exported by QuPath by default).
Only the `geometry` field (cytoplasm outline) of each cell feature is kept.
Classification properties are stripped so all outlines render in a single colour.

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
Last Update April 2026
"""

import json
import os
import re

# Re-use everything from the original script
from qc.generate_tissuumaps import (
    find_ome_tiff,
    get_ome_metadata,
    extract_channels,
    IMAGEID_COL,
    PHENOTYPE_COL,
    X_COL,
    Y_COL,
    EXPERIMENT_COL,
    PATIENT_COL,
    TISSUE_COL,
    ROI_COL,
)

import pandas as pd


# ---------------------------------------------------------------------------
# GeoJSON helpers
# ---------------------------------------------------------------------------

def find_geojson(
    segmentation_dir: str,
    experiment: str,
    patient: str,
    tissue: str,
    roi: str,
) -> str | None:
    """Find a GeoJSON file for a given ROI.

    Two matching strategies, tried in order:

    1. ROI-number pattern (MACSima-style):
       If the ROI name contains "ROI N", search for any .geojson whose filename
       also contains that pattern.

    2. Stem match (COMET-style / long filename):
       Search for a .geojson whose stem exactly matches the ROI name.
       Handles cases where the ROI name IS the filename stem.

    Args:
        segmentation_dir: Root directory for segmentation files.
        experiment: Experiment name.
        patient: Subject ID.
        tissue: Tissue ID, or "NA" if no tissue level.
        roi: MACSima ROI string (e.g. "ROI1" or full filename stem).

    Returns:
        Absolute path to the GeoJSON file, or None if not found.
    """
    search_dirs = []
    if tissue and tissue != "NA":
        search_dirs.append(os.path.join(segmentation_dir, experiment, patient, tissue))
    search_dirs.append(os.path.join(segmentation_dir, experiment, patient))

    def _geojson_files(d: str) -> list[str]:
        return [f for f in os.listdir(d) if f.lower().endswith(".geojson")]

    def _stem(fname: str) -> str:
        return re.sub(r"\.geojson$", "", fname, flags=re.IGNORECASE)

    # Strategy 1: ROI-number pattern
    roi_m = re.search(r"ROI\s*(\d+)", roi, re.IGNORECASE)
    if roi_m:
        roi_number  = roi_m.group(1)
        # (?!\d) instead of \b: a trailing "_" (as in "ROI5_HECG…") is a word char,
        # so \b would fail to match "ROI5" there. (?!\d) still prevents ROI5 → ROI50.
        roi_pattern = re.compile(rf"ROI\s*{roi_number}(?!\d)", re.IGNORECASE)
        for d in search_dirs:
            if not os.path.isdir(d):
                continue
            for fname in _geojson_files(d):
                if roi_pattern.search(fname):
                    return os.path.abspath(os.path.join(d, fname))

    # Strategy 2: stem match
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for fname in _geojson_files(d):
            if _stem(fname) == roi:
                return os.path.abspath(os.path.join(d, fname))

    return None


def prepare_geojson_single_color(src_path: str, out_path: str) -> str:
    """
    Write a cleaned copy of the GeoJSON keeping only cytoplasm outlines.

    - Keeps only features where objectType == "cell".
    - Keeps only the standard `geometry` field (cytoplasm polygon).
    - Strips all classification properties so TissUUmaps renders a single colour.

    Args:
        src_path: Path to the original QuPath GeoJSON.
        out_path: Path where the cleaned GeoJSON will be written.

    Returns:
        out_path
    """
    with open(src_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    clean_features = []
    features_list = data if isinstance(data, list) else data.get("features", [])
    for feat in features_list:
        if feat.get("properties", {}).get("objectType") != "cell":
            continue  # skip boundary annotations and other non-cell objects
        clean_features.append({
            "type": "Feature",
            "geometry": feat["geometry"],
            "properties": {},   # empty → single colour in TissUUmaps
        })

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": clean_features}, f)

    return out_path


def make_tmap_with_geojson(
    channel_layers: list[tuple[str, str]],
    csv_path: str,
    geojson_path: str | None,
    image_id: str,
    mpp: float,
    output_dir: str,
) -> dict:
    """Build a .tmap project dict that includes an optional GeoJSON region layer.

    Identical to the original make_tmap() plus a regionFiles entry when a
    GeoJSON path is provided.

    Args:
        channel_layers: List of (channel_name, abs_path_to_pyramidal_tiff).
        csv_path: Absolute path to the per-ROI cells CSV.
        geojson_path: Absolute path to the cleaned GeoJSON, or None.
        image_id: ROI identifier used as display name.
        mpp: Microns per pixel.
        output_dir: Absolute path to the .tmap output directory.

    Returns:
        TissUUmaps project dictionary.
    """
    output_dir_abs = os.path.abspath(output_dir)

    layers             = []
    layer_opacities    = {}
    layer_visibilities = {}
    layer_filters      = {}

    for idx, (ch_name, ch_path_abs) in enumerate(channel_layers):
        ch_rel = os.path.relpath(ch_path_abs, output_dir_abs)
        layers.append({
            "name": ch_name,
            "tileSource": ch_rel + ".dzi",
            "x": 0.0, "y": 0.0, "rotation": 0.0,
            "flip": False, "scale": 1.0,
        })
        layer_opacities[str(idx)]    = 1.0
        layer_visibilities[str(idx)] = True
        layer_filters[str(idx)]      = []

    csv_rel = os.path.relpath(os.path.abspath(csv_path), output_dir_abs)

    tmap = {
        "schemaVersion": "1.3",
        "filename": image_id,
        "mpp": mpp,
        "compositeMode": "source-over",
        "layers": layers,
        "layerOpacities": layer_opacities,
        "layerVisibilities": layer_visibilities,
        "layerFilters": layer_filters,
        "filters": ["Saturation", "Brightness", "Contrast"],
        "markerFiles": [
            {
                "title": "Phenotypes",
                "comment": "Cell phenotype classification — MACSima spatial pipeline (scimap).",
                "path": csv_rel,
                "autoLoad": True,
                "expectedHeader": {
                    "X": "X_pixel",
                    "Y": "Y_pixel",
                    "gb_col": "phenotype",
                },
            }
        ],
        "plugins": [],
        "settings": [],
        "regions": {},
        "hideTabs": False,
    }

    if geojson_path is not None:
        geojson_rel = os.path.relpath(os.path.abspath(geojson_path), output_dir_abs)
        tmap["regionFiles"] = [
            {
                "path": geojson_rel,
                "title": "Segmentation",
                "autoLoad": True,
            }
        ]

    return tmap


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_with_geojson(
    phenotype_csv: str,
    images_dir: str,
    output_dir: str,
    segmentation_dir: str,
    project_root: str = None,
    data_source: str = "visiopharm",
    imageid_col: str = IMAGEID_COL,
    phenotype_col: str = PHENOTYPE_COL,
    x_col: str = X_COL,
    y_col: str = Y_COL,
    experiment_col: str = EXPERIMENT_COL,
    patient_col: str = PATIENT_COL,
    tissue_col: str = TISSUE_COL,
    roi_col: str = ROI_COL,
    extra_point_cols: list | None = None,
) -> None:
    """Generate .tmap files with image channels + phenotype markers + GeoJSON segmentation.

    Identical to the original run() but additionally looks for a GeoJSON file
    per ROI in segmentation_dir and adds it as a region layer in the .tmap.

    Args:
        phenotype_csv: Path to phenotype_per_cell.csv.
        images_dir: Root directory containing OME-TIFF images.
        output_dir: Directory where .tmap files and per-ROI CSVs are saved.
        segmentation_dir: Root directory containing GeoJSON segmentation files.
            Structure: segmentation_dir/{experiment}/{subject}/[{tissue}/]*.geojson
        project_root: Unused; kept for API compatibility.
        extra_point_cols: Extra columns (if present in phenotype_csv) to carry
            into the per-ROI CSV so TissUUmaps can colour points by them —
            e.g. a polygon-classifier column ("Tumor") or a secondary
            phenotyping axis ("Glut1_pos"). Lets you visually check, cell by
            cell over the real image + GeoJSON region layer, that a derived
            column lines up with what it claims (e.g. "Tumor" cells actually
            falling inside the tumor mask outline).
        Other args: Same as generate_tissuumaps.run().
    """
    extra_point_cols = extra_point_cols or []
    csv_outdir      = os.path.join(output_dir, "csv")
    geojson_outdir  = os.path.join(output_dir, "geojson")
    os.makedirs(csv_outdir,     exist_ok=True)
    os.makedirs(geojson_outdir, exist_ok=True)
    os.makedirs(output_dir,     exist_ok=True)

    df = pd.read_csv(phenotype_csv, index_col=0)
    print(f"Loaded {len(df)} cells from {phenotype_csv}")

    rois = sorted(df[imageid_col].unique())
    print(f"Generating .tmap files (with GeoJSON) for {len(rois)} ROIs...\n")

    skipped = []
    for image_id in rois:
        df_roi = df[df[imageid_col] == image_id].copy()
        row    = df_roi.iloc[0]

        experiment = str(row[experiment_col])
        patient    = str(row[patient_col])
        tissue     = str(row[tissue_col])
        roi        = str(row[roi_col])

        # ---- Find OME-TIFF ----
        tiff_path = find_ome_tiff(images_dir, experiment, patient, tissue, roi)
        if tiff_path is None:
            print(f"  [SKIP] {image_id}: image not found")
            skipped.append(image_id)
            continue

        px_x, px_y, size_x, size_y, channel_names = get_ome_metadata(tiff_path)
        print(f"  {image_id}  cells={len(df_roi)}  px={px_x:.4f}µm  "
              f"size={size_x}x{size_y}  channels={len(channel_names)}")

        # Coordinate conversion → TissUUmaps pixels (top-left origin, Y↓)
        if data_source == "qupath":
            df_roi["X_pixel"] = (df_roi[x_col] / px_x).round(2)
            df_roi["Y_pixel"] = (df_roi[y_col] / px_y).round(2)
        else:
            df_roi["X_pixel"] = (df_roi[x_col] / px_x + size_x / 2).round(2)
            df_roi["Y_pixel"] = (size_y / 2 - df_roi[y_col] / px_y).round(2)

        keep_cols = [c for c in (["X_pixel", "Y_pixel", phenotype_col, imageid_col,
                                   experiment_col, patient_col, tissue_col, roi_col]
                                  + list(extra_point_cols))
                     if c in df_roi.columns]
        csv_path_abs = os.path.abspath(os.path.join(csv_outdir, f"{image_id}_cells.csv"))
        df_roi[keep_cols].to_csv(csv_path_abs, index=False)

        print(f"    Extracting {len(channel_names)} channels (cached if already done)...")
        channel_layers = extract_channels(tiff_path, image_id, output_dir)

        # ---- Find and clean GeoJSON ----
        src_geojson = find_geojson(segmentation_dir, experiment, patient, tissue, roi)
        clean_geojson_path = None
        if src_geojson is not None:
            clean_geojson_path = os.path.join(geojson_outdir, f"{image_id}_segmentation.geojson")
            prepare_geojson_single_color(src_geojson, clean_geojson_path)
            print(f"    GeoJSON: {os.path.basename(src_geojson)} → cleaned ({len(open(clean_geojson_path).read().split('Feature')) - 1} features)")
        else:
            print(f"    [WARN] No GeoJSON found for {image_id} in {segmentation_dir}")

        # ---- Generate .tmap ----
        tmap_dict = make_tmap_with_geojson(
            channel_layers=channel_layers,
            csv_path=csv_path_abs,
            geojson_path=clean_geojson_path,
            image_id=image_id,
            mpp=px_x,
            output_dir=output_dir,
        )
        tmap_path = os.path.join(output_dir, f"{image_id}.tmap")
        with open(tmap_path, "w", encoding="utf-8") as f:
            json.dump(tmap_dict, f, indent=2, ensure_ascii=False)
        print(f"    → {tmap_path}")

    print(f"\nDone. {len(rois) - len(skipped)}/{len(rois)} .tmap files generated.")
    if skipped:
        print(f"[WARN] Skipped (image not found): {skipped}")
