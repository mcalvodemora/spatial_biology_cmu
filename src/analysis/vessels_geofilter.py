"""
Cross Visiopharm vessel exports with QuPath GeoJSON masks / hand-drawn ROIs.

The Visiopharm skeleton export (vessels_loader) gives per-vessel metrics but no
spatial context.  This module re-attaches that context by matching each Visio
ROI to its TIF (for size / pixel-size) and its QuPath GeoJSON, then:

  1. Validates the Visio↔segmentation mapping per ROI (a sanity check that both
     were run on the same image) and flags grossly misaligned ROIs.
  2. Applies the same spatial include/exclude rules as the cell pipeline
     (``roi_annotations`` → keep_inside / discard_inside relative to the
     hand-drawn ROIs) to decide which vessels enter the analysis.
  3. Computes the effective analysed area per ROI (needed to normalise density).

Coordinate systems
-------------------
Visiopharm centroids are in µm, centred at the image centre.  QuPath GeoJSON is
in pixels from the top-left corner, Y pointing down.  Conversion (validated on
this project, ~97 % of centroids land inside their own mask)::

    px_x = W/2 + X_um / pixel_size
    px_y = H/2 - Y_um / pixel_size          # note the Y flip

W and H are read from the TIF's real axis order (never inferred from which
dimension is larger — portrait images would break that).

Only ``roi_annotations`` discards vessels.  The mapping QC never drops individual
vessels; it only excludes an entire ROI when the ROI is fundamentally broken
(image/segmentation mismatch or a missing vessel class in the GeoJSON).

Confocal Microscopy Unit – CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
"""

from __future__ import annotations

import glob
import json
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shapely
import tifffile
from shapely.geometry import box, shape
from shapely.ops import unary_union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPoly


_ROI_NUM_RE = re.compile(r"ROI[\s_-]*0*(\d+)", re.IGNORECASE)

# Default GeoJSON subdir per vessel class (used when config omits it).
_DEFAULT_GEOJSON_SUBDIR = {
    "CD31": "vessels_CD31_ROIs",
    "CDH5": "vessels_CDH5",
}
# Hand-drawn ROIs live in the CD31 GeoJSON for every marker.
_DEFAULT_HAND_ROI_SUBDIR = "vessels_CD31_ROIs"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _roi_num(name: str) -> Optional[str]:
    """Extract the ROI number as a string ('5') from any ROI-tagged name."""
    m = _ROI_NUM_RE.search(str(name))
    return m.group(1) if m else None


def _pixel_size_wh(tif_path: str) -> Tuple[float, int, int]:
    """
    Return (pixel_size_um, W, H) reading W/H from the TIF's real axis order.

    W = size of the 'X' axis, H = size of the 'Y' axis.  Never infer from the
    larger dimension — portrait images (H > W) would be transposed.
    """
    with tifffile.TiffFile(tif_path) as t:
        ps = 1.0
        if t.ome_metadata:
            root = ET.fromstring(t.ome_metadata)
            ns = {"ome": "http://www.openmicroscopy.org/Schemas/OME/2016-06"}
            px = root.find(".//ome:Pixels", ns)
            if px is not None and px.get("PhysicalSizeX"):
                ps = float(px.get("PhysicalSizeX"))
        shape_ = t.series[0].shape
        axes = t.series[0].axes
    W = shape_[axes.index("X")]
    H = shape_[axes.index("Y")]
    return ps, W, H


def _read_features(path: str) -> list:
    with open(path) as fh:
        d = json.load(fh)
    return d["features"] if isinstance(d, dict) else d


def _feat_class(feat: dict) -> str:
    c = feat.get("properties", {}).get("classification") or {}
    return c.get("name", "") if isinstance(c, dict) else ""


def _load_mask(path: str, vessel_class: str):
    """Return the vessel mask as a single (multi)polygon, or None if absent."""
    geoms = [
        shape(f["geometry"])
        for f in _read_features(path)
        if _feat_class(f) == vessel_class and f.get("geometry")
    ]
    if not geoms:
        return None
    return unary_union(geoms)


def _load_hand_rois(path: str, hand_roi_class: str = ""):
    """
    Return the union of hand-drawn ROI polygons (unclassified Polygons in the
    CD31 GeoJSON), or None if there are none.
    """
    geoms = []
    for f in _read_features(path):
        if _feat_class(f) != hand_roi_class:
            continue
        g = f.get("geometry") or {}
        if g.get("type") == "Polygon":
            geoms.append(shape(g))
    if not geoms:
        return None
    return unary_union(geoms)


def _annotation_key(exp_folder: str, roi_num: str) -> str:
    """Match the cell pipeline convention: '{ExpFolderNoSpaces}_ROI{N}'."""
    return f"{exp_folder.replace(' ', '')}_ROI{roi_num}"


# ---------------------------------------------------------------------------
# Index of TIF + GeoJSON keyed by (patient, roi_num)
# ---------------------------------------------------------------------------

def _build_index(
    images_dir: str,
    mask_root: str,
    hand_root: str,
) -> Dict[Tuple[str, str], dict]:
    """
    Walk images_dir and the two GeoJSON roots; index by (patient, roi_num).

    Patient IDs are unique per experiment in this project, so (patient, roi_num)
    is an unambiguous key.  The experiment folder is recovered from the path.
    """
    index: Dict[Tuple[str, str], dict] = defaultdict(dict)

    for tif in glob.glob(os.path.join(images_dir, "*", "*", "*.tif")):
        parts = Path(tif).relative_to(images_dir).parts
        if len(parts) < 3:
            continue
        exp_folder, patient = parts[0], parts[1]
        rn = _roi_num(Path(tif).name)
        if rn is None:
            continue
        index[(patient, rn)].update(
            tif=tif, exp_folder=exp_folder, patient=patient, roi_num=rn
        )

    for root, key in ((mask_root, "mask_gj"), (hand_root, "hand_gj")):
        for gj in glob.glob(os.path.join(root, "*", "*", "*.geojson")):
            parts = Path(gj).relative_to(root).parts
            if len(parts) < 3:
                continue
            patient = parts[1]
            rn = _roi_num(Path(gj).name)
            if rn is None:
                continue
            index[(patient, rn)][key] = gj

    return index


# ---------------------------------------------------------------------------
# Overlays
# ---------------------------------------------------------------------------

def _mask_parts(mask_geom) -> list:
    return list(mask_geom.geoms) if hasattr(mask_geom, "geoms") else [mask_geom]


def _save_mapping_overlay(mask_geom, vx, vy, aligned, W, H, title, outpath):
    parts = _mask_parts(mask_geom.simplify(3.0))
    fig, ax = plt.subplots(figsize=(6, max(3.0, 6 * H / W)))
    ax.add_collection(PatchCollection(
        [MplPoly(np.asarray(p.exterior.coords)) for p in parts if p.exterior],
        facecolor="0.85", edgecolor="0.55", lw=0.2))
    ax.scatter(vx[aligned],  vy[aligned],  s=3, c="green",
               label=f"aligned ({int(aligned.sum())})")
    ax.scatter(vx[~aligned], vy[~aligned], s=3, c="red",
               label=f"off-mask ({int((~aligned).sum())})")
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath, dpi=95, bbox_inches="tight")
    plt.close(fig)


def _save_filter_overlay(mask_geom, hand_union, vx, vy, keep, W, H, title, outpath):
    """Draw each vessel's real contour coloured by keep/discard + hand ROI outline."""
    parts = _mask_parts(mask_geom)
    tree = shapely.STRtree(parts)
    pts = shapely.points(vx, vy)
    # One nearest mask part per vessel (contains it, or the closest if the
    # centroid falls just outside a curved vessel). tree.nearest → one index each.
    nearest = np.atleast_1d(tree.nearest(pts))
    # Colour only vessel-assigned parts; a part is red if any vessel on it is discarded.
    part_status: Dict[int, bool] = {}
    for idx, k in zip(nearest, keep):
        idx = int(idx)
        part_status[idx] = bool(k) if idx not in part_status \
            else (part_status[idx] and bool(k))

    fig, ax = plt.subplots(figsize=(6, max(3.0, 6 * H / W)))
    for keep_flag, color in ((True, "green"), (False, "red")):
        sel = [parts[i].simplify(3.0) for i, s in part_status.items()
               if s == keep_flag]
        if sel:
            ax.add_collection(PatchCollection(
                [MplPoly(np.asarray(p.exterior.coords)) for p in sel if p.exterior],
                facecolor="none", edgecolor=color, lw=0.6))
    if hand_union is not None:
        for p in _mask_parts(hand_union):
            ax.add_collection(PatchCollection(
                [MplPoly(np.asarray(p.exterior.coords))],
                facecolor="none", edgecolor="#CC00FF", lw=1.4, linestyle="--"))
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig.savefig(outpath, dpi=95, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def apply_geofilter(
    objects_df: pd.DataFrame,
    image_df: pd.DataFrame,
    cfg: dict,
    marker_cfg: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Augment Visio vessel tables with mapping QC, keep/discard flags and area.

    Returns
    -------
    objects_df : with new column ``keep`` (bool) and ``mapping_ok`` (bool).
    image_df   : with new columns ``analyzed_area_um2``, ``pct_aligned``,
                 ``n_vessels_kept``, ``n_vessels_discarded``, ``mapping_ok``.
    """
    objects_df = objects_df.copy()
    image_df = image_df.copy()

    marker_name = marker_cfg.get("marker_name", "")
    vessel_class = marker_cfg.get("vessel_class") or marker_name.upper()
    geojson_subdir = marker_cfg.get("geojson_subdir") \
        or _DEFAULT_GEOJSON_SUBDIR.get(vessel_class, "")
    hand_roi_subdir = marker_cfg.get("hand_roi_subdir") or _DEFAULT_HAND_ROI_SUBDIR

    images_dir = cfg["images_dir"]
    seg_dir = cfg.get("segmentation_dir", "")
    ann_root = cfg.get("annotation_dir") or (
        str(Path(seg_dir).parent) if seg_dir else "")
    roi_annotations = cfg.get("roi_annotations") or {}
    conv = (cfg.get("geojson_conventions") or {}).get(hand_roi_subdir, {})
    hand_roi_class = conv.get("hand_rois", "")
    output_folder = cfg.get("output_folder", "output")

    gf = cfg.get("vessels_geofilter") or {}
    tol_um = float(gf.get("mapping_tolerance_um", 5))
    min_pct = float(gf.get("mapping_min_aligned_pct", 85))

    mask_root = os.path.join(ann_root, geojson_subdir)
    hand_root = os.path.join(ann_root, hand_roi_subdir)
    index = _build_index(images_dir, mask_root, hand_root)

    map_dir = os.path.join(output_folder, "qc", "vessels_mapping",
                           marker_name or vessel_class)
    filt_dir = os.path.join(output_folder, "qc", "vessels_filter",
                            marker_name or vessel_class)

    # Per-vessel outputs default to keep=True, mapping_ok=False until validated.
    keep_col = np.ones(len(objects_df), dtype=bool)
    obj_mapping_ok = np.zeros(len(objects_df), dtype=bool)

    # Locate the ROI-Area column (may carry unit suffix).
    area_col = next((c for c in image_df.columns
                     if c.strip().lower().startswith("roi area")), None)

    qc_rows: List[dict] = []
    img_area_um2 = np.full(len(image_df), np.nan)
    img_pct = np.full(len(image_df), np.nan)
    img_ok = np.zeros(len(image_df), dtype=bool)
    img_ndisc = np.zeros(len(image_df), dtype=int)
    img_nkeep = np.zeros(len(image_df), dtype=int)
    img_ann = np.array(["none"] * len(image_df), dtype=object)

    # Object row lookup by (patient, roi_num) for fast per-ROI assignment.
    obj_rn = objects_df["ROI"].map(_roi_num)
    obj_pat = objects_df["Patient"].astype(str)

    for i, row in image_df.reset_index(drop=True).iterrows():
        patient = str(row.get("Patient", ""))
        rn = _roi_num(row.get("ROI", ""))
        obj_mask = (obj_pat == patient).values & (obj_rn == rn).values
        n_obj = int(obj_mask.sum())

        entry = index.get((patient, rn))
        roi_area = float(row[area_col]) if area_col and pd.notna(row[area_col]) else np.nan

        if not entry or "tif" not in entry or "mask_gj" not in entry:
            qc_rows.append(dict(marker=marker_name, patient=patient, roi=f"ROI{rn}",
                                pct_aligned=np.nan, n_vessels=n_obj,
                                n_discarded=0, analyzed_area_um2=roi_area,
                                mapping_ok=False, note="no TIF/geojson match"))
            img_area_um2[i] = roi_area
            continue

        ps, W, H = _pixel_size_wh(entry["tif"])
        mask_geom = _load_mask(entry["mask_gj"], vessel_class)
        if mask_geom is None:
            qc_rows.append(dict(marker=marker_name, patient=patient, roi=f"ROI{rn}",
                                pct_aligned=np.nan, n_vessels=n_obj,
                                n_discarded=0, analyzed_area_um2=roi_area,
                                mapping_ok=False,
                                note=f"no '{vessel_class}' class in geojson"))
            img_area_um2[i] = roi_area
            continue

        sub = objects_df[obj_mask]
        vx = W / 2 + sub["Centroid X"].to_numpy(float) / ps
        vy = H / 2 - sub["Centroid Y"].to_numpy(float) / ps
        pts = shapely.points(vx, vy)

        # ── Mapping QC: aligned if inside mask or within tolerance of it ──────
        dist = shapely.distance(pts, mask_geom)       # 0 inside; nearest-part dist
        aligned = dist <= (tol_um / ps)
        pct_aligned = 100.0 * aligned.mean() if len(aligned) else np.nan
        mapping_ok = bool(np.isfinite(pct_aligned) and pct_aligned >= min_pct)

        # ── Hand-drawn ROI filter (the only vessel-discarding rule) ──────────
        hand_gj = entry.get("hand_gj")
        hand_union = _load_hand_rois(hand_gj, hand_roi_class) if hand_gj else None
        ann_type = (roi_annotations.get(_annotation_key(entry["exp_folder"], rn))
                    or {"type": "none"}).get("type", "none")

        keep = np.ones(len(sub), dtype=bool)
        if hand_union is not None and ann_type in ("keep_inside", "discard_inside"):
            within = shapely.contains(hand_union, pts)
            keep = within if ann_type == "keep_inside" else ~within

        # ── Effective analysed area ──────────────────────────────────────────
        # Visiopharm's ROI Area equals W·H·px² exactly on every valid ROI, so
        # falling back to the TIF-derived area is exact — not an approximation.
        # Some exports carry a corrupt ROI Area of 0, which would make density
        # divide by zero and silently drop the ROI from the plots.
        if np.isfinite(roi_area) and roi_area > 0:
            base_area = roi_area
        else:
            base_area = W * H * ps * ps
            print(f"  [WARN] {patient} ROI{rn}: Visio ROI Area is "
                  f"{roi_area!r} — falling back to TIF area ({base_area:,.0f} µm²).")
        hand_area = 0.0
        if hand_union is not None:
            hand_clip = hand_union.intersection(box(0, 0, W, H))
            hand_area = hand_clip.area * ps * ps
        if ann_type == "keep_inside":
            analyzed = hand_area
        elif ann_type == "discard_inside":
            analyzed = base_area - hand_area
        else:
            analyzed = base_area

        # ── Write back per-vessel + per-ROI ─────────────────────────────────
        keep_col[obj_mask] = keep
        obj_mapping_ok[obj_mask] = mapping_ok
        img_area_um2[i] = analyzed
        img_pct[i] = pct_aligned
        img_ok[i] = mapping_ok
        img_nkeep[i] = int(keep.sum())
        img_ndisc[i] = int((~keep).sum())
        img_ann[i] = ann_type

        # ── Overlays ─────────────────────────────────────────────────────────
        ov_title = (f"{entry['exp_folder']}/{patient} ROI{rn} — {marker_name}  "
                    f"{pct_aligned:.0f}% aligned"
                    + ("" if mapping_ok else "  [EXCLUDED]"))
        _save_mapping_overlay(
            mask_geom, vx, vy, aligned, W, H, ov_title,
            os.path.join(map_dir, entry["exp_folder"], patient, f"ROI{rn}.png"))
        if ann_type in ("keep_inside", "discard_inside") and hand_union is not None:
            _save_filter_overlay(
                mask_geom, hand_union, vx, vy, keep, W, H,
                f"{entry['exp_folder']}/{patient} ROI{rn} — {ann_type}: "
                f"kept {int(keep.sum())}, discarded {int((~keep).sum())}",
                os.path.join(filt_dir, entry["exp_folder"], patient, f"ROI{rn}.png"))

        qc_rows.append(dict(marker=marker_name, patient=patient, roi=f"ROI{rn}",
                            pct_aligned=pct_aligned, n_vessels=n_obj,
                            n_discarded=int((~keep).sum()),
                            analyzed_area_um2=analyzed, mapping_ok=mapping_ok,
                            note=ann_type))

    objects_df["keep"] = keep_col
    objects_df["mapping_ok"] = obj_mapping_ok
    image_df["analyzed_area_um2"] = img_area_um2
    image_df["pct_aligned"] = img_pct
    image_df["mapping_ok"] = img_ok
    image_df["n_vessels_kept"] = img_nkeep
    image_df["n_vessels_discarded"] = img_ndisc
    image_df["annotation_type"] = img_ann

    # ── QC summary CSV + console report ──────────────────────────────────────
    qc_df = pd.DataFrame(qc_rows)
    qc_path = os.path.join(output_folder, "qc",
                           f"vessels_mapping_qc_{(marker_name or vessel_class).lower()}.csv")
    os.makedirs(os.path.dirname(qc_path), exist_ok=True)
    qc_df.to_csv(qc_path, index=False)

    n_excl = int((~qc_df["mapping_ok"]).sum())
    print(f"[Geofilter:{marker_name}] {len(qc_df)} ROIs | "
          f"median aligned={qc_df['pct_aligned'].median():.1f}% | "
          f"excluded={n_excl} | discarded vessels={int(qc_df['n_discarded'].sum())}")
    if n_excl:
        for _, r in qc_df[~qc_df["mapping_ok"]].iterrows():
            print(f"  [EXCLUDED] {r['patient']} {r['roi']}: {r['note']} "
                  f"(aligned={r['pct_aligned']})")
    print(f"[Geofilter:{marker_name}] QC → {qc_path}")

    return objects_df, image_df
