"""
SpatialData-based loader for the MACSima spatial pipeline.

Used when ``measure_intensity: true`` in config.yaml.  Reads multichannel
TIF images and QuPath GeoJSON segmentations, builds a proper SpatialData
object using harpy (as in the spatial-omics summer school notebooks), extracts
mean intensity per cell with ``hp.tb.allocate_intensity``, applies per-ROI
spatial annotation filters using ``obsm["spatial"]`` + shapely (course style),
saves QuPath-compatible raw CSVs and QC annotation-overlay PNGs, and returns a
``cells_all`` DataFrame in the standard pipeline format.

Harpy functions used (notebook 5 – proteomics_macsima):
    hp.im.add_image          – load TIF into sdata image layer
    hp.sh.add_shapes         – load GeoJSON annotations into sdata shapes layer
    hp.tb.allocate_intensity – extract mean intensity per cell from image+labels
    Labels2DModel.parse      – add rasterized cell label image to sdata

Restrictions
------------
* Intensity measured at **cell level only** (whole-cell mean, mode="mean").
  Nucleus / cytoplasm breakdown requires a separate nucleus segmentation
  (future work with cellpose + harpy).
* Cell label images are rasterized from QuPath GeoJSON polygons (skimage).
  There is no harpy function for polygon→label conversion; this step stays
  manual.
* GeoJSON coordinates are in **pixel space** (verified 0..W / 0..H).
  Centroids from obsm["spatial"] are converted to µm with the OME pixel size.
* Annotation filters operate on **centroids** (obsm["spatial"]), matching the
  course approach: points.geometry.within(region_union).

Confocal Microscopy Unit – CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
"""

from __future__ import annotations

import gc
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import geopandas as gpd
import tifffile
import dask.array as da
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize

import harpy as hp
from spatialdata import SpatialData
from spatialdata.models import Labels2DModel
from spatialdata.transformations import Identity
from shapely.ops import unary_union

try:
    from skimage.draw import polygon as sk_polygon
    _HAVE_SKIMAGE = True
except ImportError:
    _HAVE_SKIMAGE = False

try:
    from skimage.segmentation import find_boundaries as _find_boundaries
    _HAVE_FIND_BOUNDARIES = True
except ImportError:
    _HAVE_FIND_BOUNDARIES = False

from data_preparation.data_preprocessing import (
    _clean_marker_name,
    load_patient_metadata,
    merge_metadata,
)

INTENSITY_PREFIX = "Biomarker Intensity (Cell) - "
_ROI_RE = re.compile(r"ROI\s*(\d+)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# TIF helpers (OME metadata)
# ---------------------------------------------------------------------------

def _get_channel_names(tif_path: str) -> list[str]:
    """Extract and clean channel names from OME-TIFF metadata."""
    with tifffile.TiffFile(tif_path) as t:
        if t.ome_metadata:
            root = ET.fromstring(t.ome_metadata)
            ns = {"ome": "http://www.openmicroscopy.org/Schemas/OME/2016-06"}
            chs = root.findall(".//ome:Channel", ns)
            raw = [c.get("Name") or c.get("Fluor") or f"ch{i}" for i, c in enumerate(chs)]
        else:
            n = tifffile.imread(tif_path).shape[0]
            raw = [f"ch{i}" for i in range(n)]
    return [_clean_marker_name(n) for n in raw]


def _get_pixel_size_um(tif_path: str) -> float:
    """Return pixel physical size in µm/pixel from OME metadata (default 1.0)."""
    try:
        with tifffile.TiffFile(tif_path) as t:
            if t.ome_metadata:
                root = ET.fromstring(t.ome_metadata)
                ns = {"ome": "http://www.openmicroscopy.org/Schemas/OME/2016-06"}
                px = root.find(".//ome:Pixels", ns)
                if px is not None:
                    v = px.get("PhysicalSizeX")
                    if v:
                        return float(v)
    except Exception:
        pass
    return 1.0


# ---------------------------------------------------------------------------
# GeoJSON helpers
# ---------------------------------------------------------------------------

def _classification_name(val) -> str:
    if isinstance(val, dict):
        return val.get("name", "")
    return ""


def _add_class_column(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add 'class_name' column parsed from QuPath 'classification' property."""
    gdf = gdf.copy()
    if "classification" in gdf.columns:
        gdf["class_name"] = gdf["classification"].apply(_classification_name)
    else:
        gdf["class_name"] = ""
    return gdf


def _add_object_type_column(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Add 'object_type' column from QuPath's objectType property.

    QuPath GeoJSON exports tag every feature with objectType:
      "detection"  → individual cell segmentation
      "annotation" → tissue outline, tumor mask, hand-drawn ROI, vessel mask

    Defaults to "annotation" if the column is absent (older QuPath exports).
    """
    gdf = gdf.copy()
    if "objectType" in gdf.columns:
        gdf["object_type"] = gdf["objectType"].fillna("annotation")
    else:
        gdf["object_type"] = "annotation"
    return gdf


def _load_cell_tumor_geojson(path: str, conv: dict):
    """
    Parse cell_tumor_segmentation GeoJSON.

    QuPath structure in this file:
      - detections (objectType="detection", class_name="")  → individual cells
      - annotation (objectType="annotation", class_name="CK+")  → tumor mask
      - annotation (objectType="annotation", class_name="")  → tissue/image outline
                                                               (must NOT be treated as a cell)

    Returns
    -------
    gdf_cells : GeoDataFrame  – cell detections only
    gdf_tumor : GeoDataFrame  – tumor annotation
    """
    gdf = gpd.read_file(path)
    gdf = _add_class_column(gdf)
    gdf = _add_object_type_column(gdf)

    cell_class  = conv.get("cells", "")
    tumor_class = conv.get("tumor", "CK+")

    has_detections = (gdf["object_type"] == "detection").any()

    if has_detections:
        # Proper QuPath export: filter strictly by objectType="detection"
        # This excludes the tissue-outline annotation which also has class_name=""
        gdf_cells = gdf[
            (gdf["object_type"] == "detection") &
            (gdf["class_name"] == cell_class) &
            (gdf.geometry.type == "Polygon")
        ].copy().reset_index(drop=True)
    else:
        # Fallback for older exports without objectType: geometry size heuristic
        # (tissue outline >> any single cell — skip features larger than 10 % of total area)
        cell_mask = (gdf["class_name"] == cell_class) & (gdf.geometry.type == "Polygon")
        gdf_cand  = gdf[cell_mask].copy()
        if not gdf_cand.empty:
            areas     = gdf_cand.geometry.area
            threshold = areas.quantile(0.95) * 10   # 10× the 95th percentile cell area
            gdf_cells = gdf_cand[areas < threshold].reset_index(drop=True)
        else:
            gdf_cells = gdf_cand.reset_index(drop=True)

    gdf_tumor = gdf[gdf["class_name"] == tumor_class].copy().reset_index(drop=True)
    return gdf_cells, gdf_tumor


def _load_cd31_rois_geojson(path: str, conv: dict):
    """
    Parse vessels_CD31_ROIs GeoJSON.

    QuPath structure: all features are annotations (objectType="annotation").
      - class_name == "CD31"  → vessel mask
      - class_name == ""      → hand-drawn evaluable/non-evaluable ROI

    Returns
    -------
    gdf_cd31      : GeoDataFrame – vessel annotation
    gdf_hand_rois : GeoDataFrame – hand-drawn ROI annotation
    """
    gdf = gpd.read_file(path)
    gdf = _add_class_column(gdf)
    gdf = _add_object_type_column(gdf)
    vessel_class = conv.get("vessels", "CD31")
    roi_class    = conv.get("hand_rois", "")
    # Only annotations (no detections expected in this file)
    ann = gdf[gdf["object_type"] == "annotation"]
    gdf_cd31      = ann[ann["class_name"] == vessel_class].copy().reset_index(drop=True)
    gdf_hand_rois = ann[
        (ann["class_name"] == roi_class) & (ann.geometry.type == "Polygon")
    ].copy().reset_index(drop=True)
    return gdf_cd31, gdf_hand_rois


def _load_cdh5_geojson(path: str, conv: dict) -> Optional[gpd.GeoDataFrame]:
    """Load CDH5 GeoJSON if the file exists, else return None."""
    if not path or not os.path.exists(path):
        return None
    vessel_class = conv.get("vessels", "CDH5")
    gdf = gpd.read_file(path)
    gdf = _add_class_column(gdf)
    gdf_cdh5 = gdf[gdf["class_name"] == vessel_class].copy().reset_index(drop=True)
    return gdf_cdh5 if not gdf_cdh5.empty else None


# ---------------------------------------------------------------------------
# Rasterization  (GeoJSON polygons → integer label image for harpy)
# ---------------------------------------------------------------------------

def _rasterize_cells(gdf_cells: gpd.GeoDataFrame, H: int, W: int) -> np.ndarray:
    """
    Rasterize cell polygons to a label image (pixel coords = GeoJSON coords).

    Returns int32 (H, W) array: value = 1-based cell index, 0 = background.
    Uses scikit-image draw.polygon; falls back to rasterio if skimage absent.

    This step is manual because harpy has no polygon→label function;
    hp.tb.allocate_intensity then uses this label image for intensity extraction.
    """
    label_img = np.zeros((H, W), dtype=np.int32)
    if _HAVE_SKIMAGE:
        for idx, geom in enumerate(gdf_cells.geometry, start=1):
            if geom is None or geom.is_empty:
                continue
            coords = np.array(geom.exterior.coords)
            rr, cc = sk_polygon(coords[:, 1], coords[:, 0], shape=(H, W))
            bg = label_img[rr, cc] == 0
            label_img[rr[bg], cc[bg]] = idx
    else:
        from rasterio.features import rasterize as rio_rasterize
        from rasterio.transform import from_bounds
        transform = from_bounds(0, 0, W, H, W, H)
        shapes = [
            (geom.__geo_interface__, i + 1)
            for i, geom in enumerate(gdf_cells.geometry)
            if geom is not None and not geom.is_empty
        ]
        label_img = rio_rasterize(shapes, out_shape=(H, W), transform=transform,
                                  fill=0, dtype=np.int32)
    return label_img


# ---------------------------------------------------------------------------
# SpatialData builder  (harpy API — course notebook 5 style)
# ---------------------------------------------------------------------------

def _add_shapes_to_sdata(sdata: SpatialData, gdf: Optional[gpd.GeoDataFrame],
                          name: str) -> SpatialData:
    """Add a GeoDataFrame as a shapes layer to sdata using hp.sh.add_shapes."""
    if gdf is None or gdf.empty:
        return sdata
    # Keep only geometry column; remove CRS (pixel coordinates, no CRS)
    gdf_clean = gdf[["geometry"]].copy()
    if gdf_clean.crs is not None:
        gdf_clean = gdf_clean.set_crs(None, allow_override=True)
    sdata = hp.sh.add_shapes(
        sdata,
        input=gdf_clean,
        output_shapes_name=name,
        transformations={"global": Identity()},
        overwrite=True,
    )
    return sdata


def _build_sdata_for_roi(
    tif_path: str,
    gdf_cells: gpd.GeoDataFrame,
    gdf_tumor: Optional[gpd.GeoDataFrame],
    gdf_cd31: Optional[gpd.GeoDataFrame],
    gdf_hand_rois: Optional[gpd.GeoDataFrame],
    gdf_cdh5: Optional[gpd.GeoDataFrame],
    channel_names: list[str],
) -> SpatialData:
    """
    Build a SpatialData object for one ROI using harpy.

    Steps mirror the course proteomics notebook:
    1. Load TIF → dask array → hp.im.add_image  (image layer)
    2. Rasterize cell GeoJSON polygons → np.int32 label array → Labels2DModel  (labels layer)
    3. Add annotation GeoJSONs → hp.sh.add_shapes  (shapes layers)
    """
    # ── 1. Lazy zarr read — no eager load into RAM ────────────────────────────
    # tifffile exposes the TIF as a zarr store; dask reads chunk-by-chunk on
    # demand (harpy/spatialdata pattern). The store stays alive as long as
    # img_da is referenced (dask task graph holds a reference to it).
    store = tifffile.imread(tif_path, aszarr=True)
    # OME-TIFF zarr hierarchy: root → series(0) → level(0) → array
    # Try '0/0' first (pyramid TIFs); fall back to '0' (single-level)
    for _comp in ("0/0", "0"):
        try:
            img_da = da.from_zarr(store, component=_comp)
            break
        except Exception:
            continue
    else:
        raise RuntimeError(f"Cannot open TIF as zarr array: {tif_path}")

    # Normalise dims to (C, Y, X) — shape is known without computing
    if img_da.ndim == 2:
        img_da = img_da[np.newaxis]
    elif img_da.ndim == 3 and img_da.shape[2] < img_da.shape[0]:
        img_da = img_da.transpose(2, 0, 1)   # (Y, X, C) → (C, Y, X)

    C, H, W = img_da.shape
    # Rechunk to (1, 1024, 1024) and convert lazily — only one chunk is
    # materialised at a time during allocate_intensity
    img_da = img_da.rechunk((1, min(H, 1024), min(W, 1024))).astype(np.float32)

    sdata = SpatialData()

    # ── hp.im.add_image  (no scale_factors — pyramid not needed for intensity
    #    extraction and saves ~33% memory + pyramid-build time)
    sdata = hp.im.add_image(
        sdata,
        arr=img_da,
        dims=("c", "y", "x"),
        output_image_name="image",
        c_coords=channel_names,
        transformations={"global": Identity()},
        overwrite=True,
    )

    # ── 2. Rasterize cells → label image → Labels2DModel ───────────────────
    print(f"  [sdata]   Rasterizing {len(gdf_cells)} cells ({H}×{W} px)...")
    label_img = _rasterize_cells(gdf_cells, H, W)
    label_da  = da.from_array(label_img.astype(np.int32))
    sdata["cell_labels"] = Labels2DModel.parse(
        label_da,
        dims=("y", "x"),
        transformations={"global": Identity()},
    )

    # ── 3. Add annotation shapes  (course: hp.sh.add_shapes) ───────────────
    sdata = _add_shapes_to_sdata(sdata, gdf_tumor,     "tumor")
    sdata = _add_shapes_to_sdata(sdata, gdf_cd31,      "cd31")
    sdata = _add_shapes_to_sdata(sdata, gdf_hand_rois, "hand_rois")
    sdata = _add_shapes_to_sdata(sdata, gdf_cdh5,      "cdh5")

    return sdata, H, W


# ---------------------------------------------------------------------------
# Spatial annotation filter  (course style: obsm["spatial"] + shapely)
# ---------------------------------------------------------------------------

def _apply_spatial_filter(
    sdata: SpatialData,
    ann_type: str,
    ann_cfg: dict,
    pixel_size_um: float,
    n_cells: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply per-ROI spatial filter after hp.tb.allocate_intensity.

    Matches the course pattern (notebook 5):
        points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y))
        in_roi = points.geometry.within(region_union)

    Returns
    -------
    intensities : (n_cells, C) float32  (with NaN for exclude_markers cells)
    x_um        : (n_cells,) float64
    y_um        : (n_cells,) float64
    keep_mask   : (n_cells,) bool
    """
    table  = sdata.tables["table_cells"]
    intens = np.array(table.X, dtype=np.float32)          # (n_cells, C)
    coords = table.obsm["spatial"]                         # (n_cells, 2) pixels

    x_um = coords[:, 0] * pixel_size_um
    y_um = coords[:, 1] * pixel_size_um

    # Centroid-based filter  (course: points.geometry.within(artifacts_union))
    if ann_type in ("keep_inside", "discard_inside", "exclude_markers") \
            and "hand_rois" in sdata.shapes:
        hand_union = unary_union(sdata.shapes["hand_rois"].geometry)
        pts    = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(coords[:, 0], coords[:, 1])
        )
        inside = pts.geometry.within(hand_union).values

        # Debug: print coordinate ranges to diagnose mismatches
        b = sdata.shapes["hand_rois"].total_bounds  # (minx, miny, maxx, maxy)
        print(f"  [DEBUG] hand_rois: {len(sdata.shapes['hand_rois'])} shape(s)  "
              f"bounds X=[{b[0]:.0f},{b[2]:.0f}] Y=[{b[1]:.0f},{b[3]:.0f}]")
        print(f"  [DEBUG] centroids: X=[{coords[:,0].min():.0f},{coords[:,0].max():.0f}] "
              f"Y=[{coords[:,1].min():.0f},{coords[:,1].max():.0f}]")
        print(f"  [DEBUG] inside hand_rois: {inside.sum()}/{len(inside)}")
    else:
        inside = np.zeros(len(intens), dtype=bool)

    if ann_type == "keep_inside":
        keep_mask = inside
    elif ann_type == "discard_inside":
        keep_mask = ~inside
    else:
        keep_mask = np.ones(len(intens), dtype=bool)

    # exclude_markers: NaN intensity inside hand ROI for specific markers
    if ann_type == "exclude_markers":
        excl = ann_cfg.get("markers", [])
        ch_names = list(table.var_names)
        for m in excl:
            if m in ch_names:
                intens[inside, ch_names.index(m)] = np.nan
        if excl:
            print(f"  [sdata]   exclude_markers: {inside.sum()} cells → NaN for {excl}")

    return intens, x_um, y_um, keep_mask


# ---------------------------------------------------------------------------
# Annotation overlay QC plot
# ---------------------------------------------------------------------------

def _find_channel_idx(channel_names: list[str], *candidates: str) -> Optional[int]:
    """Return index of first channel whose name contains any of the candidates (case-insensitive)."""
    for cand in candidates:
        for i, n in enumerate(channel_names):
            if cand.upper() in n.upper():
                return i
    return None


def _draw_channel_panel(ax: plt.Axes, ch_array: np.ndarray, title: str) -> None:
    """
    Display one channel with 99th-percentile normalization, matching the course
    notebook pattern:
        vmax = percentile(channel, q=99)
        norm = Normalize(vmax=vmax, clip=False)
    """
    ch = ch_array.astype(np.float32)
    vmax = float(np.percentile(ch, 99))
    vmax = max(vmax, 1.0)
    norm = Normalize(vmax=vmax, clip=False)
    ax.imshow(ch, cmap="gray", origin="upper", aspect="equal",
              interpolation="none", norm=norm)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.axis("off")


def _draw_shape_outlines(ax: plt.Axes, sdata: SpatialData,
                          layers: list[tuple[str, str, float, str]],
                          legend_patches: list, added: set) -> None:
    """
    Draw annotation outlines on ax for the specified sdata shape layers.
    layers: list of (layer_name, color, linewidth, legend_label)
    """
    for layer, color, lw, ann_label in layers:
        if layer not in sdata.shapes:
            continue
        gdf = sdata.shapes[layer]
        drawn = False
        for geom in gdf.geometry:
            if geom is None or geom.is_empty:
                continue
            parts = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
            for part in parts:
                xs, ys = part.exterior.xy
                ax.plot(xs, ys, color=color, linewidth=lw, alpha=0.9)
                drawn = True
        if drawn and ann_label not in added:
            legend_patches.append(
                mpatches.Patch(edgecolor=color, facecolor="none",
                               linewidth=2.0, label=ann_label)
            )
            added.add(ann_label)


def _save_annotation_overlay(
    img_da: "da.Array",
    label_img: np.ndarray,
    keep_mask: np.ndarray,
    sdata: SpatialData,
    channel_names: list[str],
    title: str,
    outpath: str,
    tumor_class_label: str = "CK+",
) -> None:
    """
    Save a 4-panel QC overlay PNG.

    Panel layout:
      1. DAPI  : DAPI channel (p99 norm) + solid cell fill green=kept / red=discarded
      2. Pan-CK: CK channel (p99 norm) + tumor annotation outline only
      3. CD31  : CD31 channel (p99 norm) + CD31 vessel outline + hand-drawn ROI outline
      4. CDH5  : CDH5 channel (p99 norm) + CDH5 vessel outline

    Channel normalization matches the course notebook:
        vmax = percentile(channel, q=99)
        norm = Normalize(vmax=vmax, clip=False)

    Cells are drawn as solid-fill RGBA (not boundary lines) so they are visible
    at any output resolution.
    """
    os.makedirs(os.path.dirname(outpath), exist_ok=True)

    H, W = label_img.shape

    # ── Solid-fill cell RGBA mask ─────────────────────────────────────────────
    kept_ids = np.where(keep_mask)[0] + 1
    disc_ids = np.where(~keep_mask)[0] + 1
    cell_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    cell_rgba[np.isin(label_img, kept_ids)] = [  0, 210,  80, 180]   # green
    cell_rgba[np.isin(label_img, disc_ids)] = [220,  30,  30, 180]   # red

    # ── Channel indices ───────────────────────────────────────────────────────
    idx_dapi  = _find_channel_idx(channel_names, "DAPI")
    idx_ck    = _find_channel_idx(channel_names, "PANCK", "PAN-CK", "PAN_CK", "CYTOKERATIN", "CK")
    idx_cd31  = _find_channel_idx(channel_names, "CD31")
    idx_cdh5  = _find_channel_idx(channel_names, "CDH5")

    # ── Build figure ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), squeeze=False)
    axes = axes[0]

    legend_patches = [
        mpatches.Patch(color=(0.0, 0.82, 0.31), label=f"Kept (n={keep_mask.sum()})"),
        mpatches.Patch(color=(0.86, 0.12, 0.12), label=f"Discarded (n={(~keep_mask).sum()})"),
    ]
    added_ann: set = set()

    # ── Panel 1: DAPI + cell labels ───────────────────────────────────────────
    ax = axes[0]
    ch_arr = img_da[idx_dapi if idx_dapi is not None else 0].compute()
    _draw_channel_panel(ax, ch_arr, "DAPI + cell labels")
    ax.imshow(cell_rgba, origin="upper", aspect="equal", interpolation="none")

    # ── Panel 2: Pan-CK + tumor annotation ───────────────────────────────────
    ax = axes[1]
    if idx_ck is not None:
        _draw_channel_panel(ax, img_da[idx_ck].compute(), f"Pan-CK + tumor ({tumor_class_label})")
    else:
        ax.set_title("Pan-CK (not found)", fontsize=10)
        ax.axis("off")
    _draw_shape_outlines(ax, sdata,
        [("tumor", "#FF6F00", 2.0, f"Tumor ({tumor_class_label})")],
        legend_patches, added_ann)

    # ── Panel 3: CD31 + vessel + hand ROIs ───────────────────────────────────
    ax = axes[2]
    if idx_cd31 is not None:
        _draw_channel_panel(ax, img_da[idx_cd31].compute(), "CD31 + vessels + hand ROIs")
    else:
        ax.set_title("CD31 (not found)", fontsize=10)
        ax.axis("off")
    _draw_shape_outlines(ax, sdata,
        [("cd31",      "#00D4FF", 1.5, "CD31 vessels"),
         ("hand_rois", "#CC00FF", 2.5, "Hand-drawn ROI")],
        legend_patches, added_ann)

    # ── Panel 4: CDH5 + vessel annotation ────────────────────────────────────
    ax = axes[3]
    if idx_cdh5 is not None:
        _draw_channel_panel(ax, img_da[idx_cdh5].compute(), "CDH5 + vessels")
    else:
        ax.set_title("CDH5 (not found)", fontsize=10)
        ax.axis("off")
    _draw_shape_outlines(ax, sdata,
        [("cdh5", "#FFE000", 1.5, "CDH5 vessels")],
        legend_patches, added_ann)

    fig.suptitle(title, fontsize=8, y=1.01)
    axes[-1].legend(handles=legend_patches, loc="lower right", fontsize=7,
                    framealpha=0.85)
    plt.tight_layout()
    plt.savefig(outpath, dpi=100, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# GeoJSON file matching
# ---------------------------------------------------------------------------

def _find_geojson(folder: str, tif_stem: str) -> Optional[str]:
    """Find the GeoJSON in *folder* whose name starts with *tif_stem*."""
    if not folder or not os.path.isdir(folder):
        return None
    for fname in os.listdir(folder):
        if fname.startswith(tif_stem) and fname.lower().endswith(".geojson"):
            return os.path.join(folder, fname)
    return None


def _roi_label(tif_filename: str) -> str:
    m = _ROI_RE.search(tif_filename)
    return f"ROI{m.group(1)}" if m else Path(tif_filename).stem


def _annotation_key(experiment: str, roi: str) -> str:
    return f"{experiment.replace(' ', '')}_{roi}"


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def _save_qupath_csv(df_roi: pd.DataFrame, channel_names: list[str],
                     outpath: str) -> None:
    """
    Save per-ROI intensities in QuPath SC_intensity.csv format (tab-separated).

    Compatible with load_qupath_data when measure_intensity: false on a future run.
    """
    out = pd.DataFrame()
    out["Image"]        = df_roi["Image"]
    out["Object ID"]    = df_roi["Object ID"]
    out["Object type"]  = "Cell"
    out["Centroid X µm"] = df_roi["Centroid X µm"]
    out["Centroid Y µm"] = df_roi["Centroid Y µm"]
    for ch in channel_names:
        src = f"{INTENSITY_PREFIX}{ch}"
        if src in df_roi.columns:
            out[f"{ch}: Cell: Mean"] = df_roi[src]
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    out.to_csv(outpath, sep="\t", index=False)


# ---------------------------------------------------------------------------
# Per-ROI processing
# ---------------------------------------------------------------------------

def _process_one_roi(
    *,
    tif_path: str,
    cells_geojson: str,
    cd31_rois_geojson: Optional[str],
    cdh5_geojson: Optional[str],
    experiment: str,
    patient: str,
    tissue: str,
    roi_label: str,
    ann_cfg: dict,
    conventions: dict,
    raw_csv_path: str,
    overlay_path: str,
) -> pd.DataFrame:
    """
    Full pipeline for one ROI using harpy:

    load TIFimetadata → load GeoJSONs → build SpatialData (hp.im.add_image +
    hp.sh.add_shapes + rasterize cells) → hp.tb.allocate_intensity → spatial
    filter (obsm["spatial"]+shapely) → overlay PNG → raw CSV → DataFrame.
    """
    print(f"  [sdata] Processing {experiment}/{patient}/{roi_label}...")

    # ── OME metadata ──────────────────────────────────────────────────────────
    channel_names = _get_channel_names(tif_path)
    pixel_size_um = _get_pixel_size_um(tif_path)

    # ── Load GeoJSONs ─────────────────────────────────────────────────────────
    gdf_cells, gdf_tumor = _load_cell_tumor_geojson(
        cells_geojson, conventions.get("cell_tumor_segmentation", {})
    )
    n_cells = len(gdf_cells)
    if n_cells == 0:
        print(f"  [WARN] {roi_label}: no cell polygons in {cells_geojson}")
        return pd.DataFrame()

    gdf_cd31, gdf_hand_rois = (None, None)
    if cd31_rois_geojson and os.path.exists(cd31_rois_geojson):
        gdf_cd31, gdf_hand_rois = _load_cd31_rois_geojson(
            cd31_rois_geojson, conventions.get("vessels_CD31_ROIs", {})
        )
        if gdf_cd31.empty:      gdf_cd31      = None
        if gdf_hand_rois.empty: gdf_hand_rois = None

    gdf_cdh5 = _load_cdh5_geojson(cdh5_geojson, conventions.get("vessels_CDH5", {}))

    # ── Build SpatialData (harpy) ─────────────────────────────────────────────
    sdata, H, W = _build_sdata_for_roi(
        tif_path=tif_path,
        gdf_cells=gdf_cells,
        gdf_tumor=gdf_tumor if gdf_tumor is not None and not gdf_tumor.empty else None,
        gdf_cd31=gdf_cd31,
        gdf_hand_rois=gdf_hand_rois,
        gdf_cdh5=gdf_cdh5,
        channel_names=channel_names,
    )
    # Extract lazy dask array from sdata — used channel-by-channel for overlay
    img_da = sdata.images["image"].data

    # ── hp.tb.allocate_intensity ──────────────────────────────────────────────
    print(f"  [sdata]   allocate_intensity ({n_cells} cells, {len(channel_names)} channels)...")
    sdata = hp.tb.allocate_intensity(
        sdata,
        image_name="image",
        labels_name="cell_labels",
        output_table_name="table_cells",
        mode="mean",
        to_coordinate_system="global",
        overwrite=True,
    )

    # ── Spatial filter (course style: obsm["spatial"] + shapely) ─────────────
    ann_type = ann_cfg.get("type", "none")
    intensities, x_um, y_um, keep_mask = _apply_spatial_filter(
        sdata=sdata,
        ann_type=ann_type,
        ann_cfg=ann_cfg,
        pixel_size_um=pixel_size_um,
        n_cells=n_cells,
    )

    # ── Annotation overlay (4 panels: DAPI/CD31/CDH5/Pan-CK) ─────────────────
    label_img = np.array(sdata["cell_labels"])
    if label_img.ndim == 3:
        label_img = label_img[0]

    _save_annotation_overlay(
        img_da=img_da,
        label_img=label_img,
        keep_mask=keep_mask,
        sdata=sdata,
        channel_names=channel_names,
        title=f"{experiment} / {patient} / {roi_label}   "
              f"[ann={ann_type}]  kept={keep_mask.sum()}/{n_cells}",
        outpath=overlay_path,
        tumor_class_label=conventions.get("cell_tumor_segmentation", {}).get("tumor", "CK+"),
    )
    print(f"  [sdata]   Overlay → {overlay_path}")

    # ── Build kept-cells DataFrame ────────────────────────────────────────────
    channel_names_table = list(sdata.tables["table_cells"].var_names)
    n_kept = int(keep_mask.sum())

    df = pd.DataFrame(index=range(n_kept))
    df["Image"]           = os.path.basename(tif_path)
    df["Object ID"]       = np.where(keep_mask)[0].astype(str)
    df["Centroid X µm"]   = x_um[keep_mask]
    df["Centroid Y µm"]   = y_um[keep_mask]
    df["Experiment"]      = experiment
    df["Patient"]         = patient
    df["Tissue"]          = tissue
    df["MACSima ROI"]     = roi_label

    kept_int = intensities[keep_mask]
    for ch_idx, ch_name in enumerate(channel_names_table):
        df[f"{INTENSITY_PREFIX}{ch_name}"] = kept_int[:, ch_idx]

    # In-tumor flag (centroid inside tumor mask)
    if "tumor" in sdata.shapes and not sdata.shapes["tumor"].empty:
        tumor_union = unary_union(sdata.shapes["tumor"].geometry)
        kept_coords = sdata.tables["table_cells"].obsm["spatial"][keep_mask]
        pts = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(kept_coords[:, 0], kept_coords[:, 1])
        )
        df["in_tumor"] = pts.geometry.within(tumor_union).values
    else:
        df["in_tumor"] = False

    # Pipeline coordinate column aliases
    df["Position Coordinates X Cell (microns)"] = df["Centroid X µm"]
    df["Position Coordinates Y Cell (microns)"] = df["Centroid Y µm"]

    # ── Save raw QuPath-format CSV (cache for measure_intensity: false) ───────
    _save_qupath_csv(df, channel_names_table, raw_csv_path)
    print(f"  [sdata]   Raw CSV → {raw_csv_path}  (kept {n_kept}/{n_cells})")

    # ── Free large objects explicitly to avoid RAM accumulation across ROIs ───
    del sdata, img_da, label_img, intensities
    gc.collect()

    return df


# ---------------------------------------------------------------------------
# Per-ROI cache reload  (skip allocate_intensity when the raw CSV already exists)
# ---------------------------------------------------------------------------

def _load_roi_from_raw_csv(
    *,
    raw_csv_path: str,
    tif_path: str,
    cells_geojson: str,
    experiment: str,
    patient: str,
    tissue: str,
    roi_label: str,
    conventions: dict,
) -> pd.DataFrame:
    """
    Reconstruct the per-ROI DataFrame from an existing ``*_SC_intensity.csv``
    written by a previous run, WITHOUT re-running hp.tb.allocate_intensity or
    loading the (multi-GB) TIF.

    The raw CSV is already post spatial-filter (only kept cells were saved), so
    no roi_annotation filter is re-applied. The returned schema matches
    ``_process_one_roi`` (Image / Object ID / centroids / metadata / intensity
    columns / in_tumor / Position Coordinates aliases). ``in_tumor`` is
    recomputed from the tumor mask only (geojson parse, no image load).
    """
    df_raw = pd.read_csv(raw_csv_path, sep="\t")

    # QuPath-style "{marker}: Cell: Mean" → internal "Biomarker Intensity (Cell) - {marker}"
    ren = {c: f"{INTENSITY_PREFIX}{c[: -len(': Cell: Mean')].strip()}"
           for c in df_raw.columns if c.endswith(": Cell: Mean")}
    df = df_raw.rename(columns=ren).drop(columns=["Object type"], errors="ignore")

    df["Image"]       = os.path.basename(tif_path)
    df["Experiment"]  = experiment
    df["Patient"]     = patient
    df["Tissue"]      = tissue
    df["MACSima ROI"] = roi_label
    df["Position Coordinates X Cell (microns)"] = df["Centroid X µm"]
    df["Position Coordinates Y Cell (microns)"] = df["Centroid Y µm"]

    # Recompute in_tumor (centroid inside tumor mask) — cheap: geojson only.
    df["in_tumor"] = False
    try:
        _, gdf_tumor = _load_cell_tumor_geojson(
            cells_geojson, conventions.get("cell_tumor_segmentation", {})
        )
        if gdf_tumor is not None and not gdf_tumor.empty:
            px = _get_pixel_size_um(tif_path)
            tumor_union = unary_union(gdf_tumor.geometry)
            pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(
                df["Centroid X µm"].to_numpy() / px,
                df["Centroid Y µm"].to_numpy() / px,
            ))
            df["in_tumor"] = pts.geometry.within(tumor_union).values
    except Exception as e:
        print(f"  [WARN] {roi_label}: in_tumor not recomputed from cache "
              f"({type(e).__name__}: {e}).")

    return df


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def load_from_spatialdata(cfg: dict) -> pd.DataFrame:
    """
    Build ``cells_all`` from multichannel TIF images + QuPath GeoJSON segmentations.

    Uses harpy (hp.im.add_image, hp.sh.add_shapes, hp.tb.allocate_intensity)
    following the spatial-omics summer school notebook 5 (proteomics_macsima).

    Traverses ``images_dir/{experiment}/{patient}/[{tissue}/]*.tif``.
    For each TIF:
      1. Builds a SpatialData object with image + cell labels + annotation shapes.
      2. Extracts per-cell mean intensities with hp.tb.allocate_intensity.
      3. Applies per-ROI spatial filter (keep/discard/exclude_markers).
      4. Saves QuPath-format CSV cache to ``base_folder/{exp}/{patient}/``.
      5. Saves annotation-overlay PNG to
         ``{output_folder}/qc/annotation_overlays/{exp}/{patient}/``.
      6. Saves processed CSVs to ``processed_folder/{exp}/{patient}/``.

    Parameters
    ----------
    cfg : dict  – pipeline config from config.yaml.

    Returns
    -------
    cells_all : pd.DataFrame  – standard pipeline DataFrame.
    """
    images_dir        = cfg["images_dir"]
    base_folder       = cfg["base_folder"]
    processed_folder  = cfg["processed_folder"]
    output_folder     = cfg["output_folder"]
    subject_level_name = cfg.get("subject_level_name", "Patient")
    marker_aliases    = cfg.get("marker_aliases") or {}
    roi_annotations   = cfg.get("roi_annotations") or {}
    metadata_roi_col  = cfg.get("metadata_roi_column") or None

    seg_root   = cfg.get("segmentation_dir", "data/segmentation/cell_tumor_segmentation")
    ann_root   = cfg.get("annotation_dir") or str(Path(seg_root).parent)
    cd31_root  = os.path.join(ann_root, "vessels_CD31_ROIs")
    cdh5_root  = os.path.join(ann_root, "vessels_CDH5")

    conventions: dict = cfg.get("geojson_conventions") or {}

    meta_df = None
    meta_path = cfg.get("metadata_path")
    if meta_path and os.path.exists(meta_path):
        meta_df = load_patient_metadata(meta_path, subject_level_name,
                                        roi_column=metadata_roi_col)
        print(f"[INFO] Metadata loaded: {meta_path} | rows={len(meta_df)}")
    elif meta_path:
        print(f"[WARN] Metadata not found (skipping): {meta_path}")

    overlay_root = os.path.join(output_folder, "qc", "annotation_overlays")

    all_dfs: list[pd.DataFrame] = []
    presence_by_subject: dict[tuple, list] = defaultdict(list)

    images_root = Path(images_dir)
    if not images_root.is_dir():
        raise FileNotFoundError(f"images_dir not found: {images_dir}")

    # Collect TIF files grouped by (experiment, patient)
    tif_by_subject: dict[tuple, list] = defaultdict(list)
    for tif_p in sorted(images_root.rglob("*.tif")):
        rel   = tif_p.relative_to(images_root)
        parts = rel.parts
        if len(parts) < 3:
            continue
        exp          = parts[0]
        pat          = parts[1]
        tissue_parts = parts[2:-1]
        tissue       = "_".join(tissue_parts) if tissue_parts else "NA"
        tif_by_subject[(exp, pat)].append((tif_p, tissue, tissue_parts))

    for (experiment, patient), tif_entries in sorted(tif_by_subject.items()):

        proc_dir = os.path.join(processed_folder, experiment, patient)
        raw_dir  = os.path.join(base_folder,       experiment, patient)
        ov_dir   = os.path.join(overlay_root,       experiment, patient)
        os.makedirs(proc_dir, exist_ok=True)
        os.makedirs(raw_dir,  exist_ok=True)

        proc_csv = os.path.join(proc_dir, f"{patient}_processed_cells.csv")
        if os.path.exists(proc_csv):
            cached = pd.read_csv(proc_csv, keep_default_na=False)
            print(f"[CACHE] {experiment}/{patient} | loaded {len(cached)} cells from cache (delete {proc_csv} to reprocess)")
            all_dfs.append(cached)
            continue

        roi_dfs: list[pd.DataFrame] = []

        for tif_path, tissue, tissue_parts in sorted(tif_entries, key=lambda x: str(x[0])):
            tif_fname = tif_path.name
            tif_stem  = tif_path.stem
            roi       = _roi_label(tif_fname)
            ann_key   = _annotation_key(experiment, roi)
            ann_cfg   = roi_annotations.get(ann_key, {"type": "none"})

            # GeoJSON lookup: try tissue subfolder first, then patient level
            def _find_in(root_dir: str) -> Optional[str]:
                candidates = []
                if tissue_parts:
                    candidates.append(os.path.join(root_dir, experiment, patient, *tissue_parts))
                candidates.append(os.path.join(root_dir, experiment, patient))
                for d in candidates:
                    hit = _find_geojson(d, tif_stem)
                    if hit:
                        return hit
                return None

            cells_geojson = _find_in(seg_root)
            if not cells_geojson:
                print(f"  [WARN] No cell GeoJSON for {tif_stem}, skipping.")
                continue

            cd31_geojson = _find_in(cd31_root)
            cdh5_geojson = _find_in(cdh5_root)

            tissue_sub = os.path.join(*tissue_parts) if tissue_parts else ""
            raw_csv  = os.path.join(raw_dir, tissue_sub, f"{tif_stem}_SC_intensity.csv")
            ov_subdir = os.path.join(ov_dir, tissue_sub) if tissue_sub else ov_dir
            overlay  = os.path.join(ov_subdir, f"{roi}.png")
            os.makedirs(os.path.dirname(raw_csv), exist_ok=True)
            os.makedirs(ov_subdir, exist_ok=True)

            # Per-ROI cache: if the single-cell intensity CSV already exists,
            # reuse it and skip the expensive allocate_intensity + TIF load.
            # (The subject-level processed cache only short-circuits once ALL of a
            #  subject's ROIs are done; this lets an interrupted run resume ROI by
            #  ROI without regenerating what is already on disk.)
            df_roi = None
            if os.path.exists(raw_csv):
                try:
                    df_roi = _load_roi_from_raw_csv(
                        raw_csv_path=raw_csv,
                        tif_path=str(tif_path),
                        cells_geojson=cells_geojson,
                        experiment=experiment,
                        patient=patient,
                        tissue=tissue,
                        roi_label=roi,
                        conventions=conventions,
                    )
                    print(f"  [sdata] CACHE hit {experiment}/{patient}/{roi} "
                          f"← {raw_csv} ({len(df_roi)} cells, allocate_intensity skipped)")
                except Exception as e:
                    print(f"  [WARN] {roi}: cache read failed "
                          f"({type(e).__name__}: {e}); regenerating.")
                    df_roi = None

            if df_roi is None:
                df_roi = _process_one_roi(
                    tif_path=str(tif_path),
                    cells_geojson=cells_geojson,
                    cd31_rois_geojson=cd31_geojson,
                    cdh5_geojson=cdh5_geojson,
                    experiment=experiment,
                    patient=patient,
                    tissue=tissue,
                    roi_label=roi,
                    ann_cfg=ann_cfg,
                    conventions=conventions,
                    raw_csv_path=raw_csv,
                    overlay_path=overlay,
                )
            if df_roi.empty:
                continue

            # Collect marker presence rows
            intensity_cols = [c for c in df_roi.columns if c.startswith(INTENSITY_PREFIX)]
            for col in intensity_cols:
                marker = col[len(INTENSITY_PREFIX):]
                presence_by_subject[(experiment, patient)].append({
                    "Experiment": experiment, "Patient": patient,
                    "Tissue": tissue, "MACSima ROI": roi,
                    "marker": marker, "present": True,
                })

            roi_dfs.append(df_roi)

        # ── End of tif loop for this subject ──────────────────────────────
        if not roi_dfs:
            continue

        subject_df = pd.concat(roi_dfs, ignore_index=True)

        if marker_aliases:
            from data_preparation.data_preprocessing import apply_marker_aliases
            subject_df = apply_marker_aliases(subject_df, marker_aliases)

        if meta_df is not None and not subject_df.empty:
            subject_df = merge_metadata(subject_df, meta_df, roi_column=metadata_roi_col)

        proc_csv = os.path.join(proc_dir, f"{patient}_processed_cells.csv")
        subject_df.to_csv(proc_csv, index=False)

        pres_rows = presence_by_subject[(experiment, patient)]
        if pres_rows:
            pres_df = pd.DataFrame(pres_rows).drop_duplicates()
            pres_df.to_csv(
                os.path.join(proc_dir, f"{patient}_marker_presence_raw.csv"),
                index=False,
            )

        print(f"[INFO] {experiment}/{patient} | "
              f"{len(subject_df)} cells across {len(roi_dfs)} ROIs")
        all_dfs.append(subject_df)

    cells_all = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()

    if not cells_all.empty:
        for col in [c for c in cells_all.columns if c.startswith(INTENSITY_PREFIX)]:
            cells_all[col] = pd.to_numeric(cells_all[col], errors="coerce").astype("float32")
        for col in ["Experiment", "Patient", "Tissue", "MACSima ROI"]:
            if col in cells_all.columns:
                cells_all[col] = cells_all[col].astype("string")

    print(f"[INFO] load_from_spatialdata complete | total cells={len(cells_all)}")
    return cells_all
