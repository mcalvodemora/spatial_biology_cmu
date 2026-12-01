"""generate_tissuumaps.py"""

"""
Generate TissUUmaps project files (.tmap) for phenotyping validation.

For each ROI in phenotype_per_cell.csv:
- Finds the corresponding OME-TIFF image under data/images/raw/{dilatation}/
- Reads physical pixel size and image dimensions from OME metadata
- Converts cell coordinates from microns (Visiopharm, origin = image centre) to
  pixels (TissUUmaps, origin = top-left corner)
- Extracts each fluorescence channel as an independent pyramidal TIFF (pyvips)
  so TissUUmaps can show them as separate, toggle-able layers
- Generates a per-ROI CSV with pixel coordinates
- Generates a .tmap project file linking all channel layers + CSV markers

Folder structure expected for images:
    {images_dir}/{Experiment}/Patient {Patient}/{Tissue}/{ROI}.tif
    {images_dir}/{Experiment}/Patient {Patient}/{Tissue}/{ROI}.ome.tif

Open .tmap files in TissUUmaps viewer (tissuumaps env) to visualize phenotype
classifications overlaid on the original multi-channel tissue images.

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
Last Update March 2026
"""

import glob
import json
import os
import re
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pyvips
import tifffile

warnings.filterwarnings('ignore')

# ---- Paths ----
PHENOTYPE_CSV = "output/Low dilatation/phenotyping/phenotype_per_cell.csv"
IMAGES_DIR    = "data/images/raw/Low dilatation"
OUTPUT_DIR    = "output/Low dilatation/phenotyping/tissuumaps"

# ---- Column names ----
IMAGEID_COL    = "ImageID"
PHENOTYPE_COL  = "phenotype"
X_COL          = "X_centroid"   # in microns (Visiopharm, origin = image centre)
Y_COL          = "Y_centroid"   # in microns (Visiopharm, origin = image centre, Y↑ positive)
EXPERIMENT_COL = "Experiment"
PATIENT_COL    = "Patient"
TISSUE_COL     = "Tissue"
ROI_COL        = "MACSima ROI"


def find_ome_tiff(images_dir: str, experiment: str, patient: str, tissue: str, roi: str) -> str | None:
    """Find the OME-TIFF file for a given ROI.

    Two matching strategies, tried in order:

    1. ROI-number pattern (MACSima-style):
       If the ROI name contains "ROI N" (e.g. "ROI2"), search for any .tif/.tiff
       file whose name also contains that pattern.

    2. Stem match (COMET-style / long filename):
       If strategy 1 finds nothing (or the ROI name has no ROI-number), search for
       a .tif/.tiff file whose stem (with any trailing ".ome" stripped) exactly
       matches the ROI name.  This handles cases where the ROI name IS the filename
       (e.g. "FFPE_Melanoma_12RNA_22Protein_background_subtracted").

    Searched directories:
        1. {images_dir}/{experiment}/{patient}/{tissue}/  (when tissue != "NA")
        2. {images_dir}/{experiment}/{patient}/           (always tried as fallback)

    Args:
        images_dir (str): Root images directory.
        experiment (str): Experiment name.
        patient (str): Subject ID.
        tissue (str): Tissue ID, or "NA" if no tissue level.
        roi (str): MACSima ROI string (e.g. "ROI4" or full filename stem).

    Returns:
        str | None: Absolute path to the OME-TIFF, or None if not found.
    """
    search_dirs = []
    if tissue and tissue != "NA":
        search_dirs.append(os.path.join(images_dir, experiment, patient, tissue))
    search_dirs.append(os.path.join(images_dir, experiment, patient))

    def _tif_files(d: str) -> list[str]:
        return [f for f in os.listdir(d) if f.lower().endswith((".tif", ".tiff"))]

    def _stem(fname: str) -> str:
        """Strip .ome.tiff / .ome.tif / .tiff / .tif suffixes."""
        s = re.sub(r"\.ome\.tiff?$", "", fname, flags=re.IGNORECASE)
        s = re.sub(r"\.tiff?$",     "", s,    flags=re.IGNORECASE)
        return s

    def _prefer_ome(candidates: list[str], d: str) -> str:
        ome = [c for c in candidates if ".ome.tif" in c.lower()]
        chosen = ome[0] if ome else candidates[0]
        return os.path.abspath(os.path.join(d, chosen))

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
            cands = [f for f in _tif_files(d) if roi_pattern.search(f)]
            if cands:
                return _prefer_ome(cands, d)

    # Strategy 2: stem match (ROI name == filename stem)
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        cands = [f for f in _tif_files(d) if _stem(f) == roi]
        if cands:
            return _prefer_ome(cands, d)

    return None


def get_ome_metadata(tiff_path: str) -> tuple[float, float, int, int, list[str]]:
    """Read pixel size, image dimensions, and channel names from OME-TIFF metadata.

    Args:
        tiff_path (str): Path to the OME-TIFF file.

    Returns:
        tuple: (px_size_x, px_size_y, size_x, size_y, channel_names)
            px_size_x / px_size_y in µm/pixel.
            size_x / size_y in pixels.
            channel_names: list of channel name strings.
    """
    px_x, px_y = 0.17, 0.17   # known pixel size fallback
    size_x, size_y = None, None
    channel_names = []

    try:
        with tifffile.TiffFile(tiff_path) as tif:
            # Infer dimensions from array shape (C, H, W)
            arr_shape = tif.series[0].shape if tif.series else None
            if arr_shape is not None:
                if len(arr_shape) == 3:
                    _, size_y, size_x = arr_shape
                elif len(arr_shape) == 2:
                    size_y, size_x = arr_shape

            if tif.is_ome and tif.ome_metadata:
                root = ET.fromstring(tif.ome_metadata)
                for ns_uri in [
                    "http://www.openmicroscopy.org/Schemas/OME/2016-06",
                    "http://www.openmicroscopy.org/Schemas/OME/2015-01",
                    "",
                ]:
                    nsd = {"o": ns_uri} if ns_uri else {}
                    tag_px = "o:Pixels" if ns_uri else "Pixels"
                    tag_ch = "o:Channel" if ns_uri else "Channel"
                    px_el = root.find(f".//{tag_px}", nsd) if nsd else root.find(".//Pixels")
                    if px_el is not None:
                        px_x  = float(px_el.get("PhysicalSizeX", px_x))
                        px_y  = float(px_el.get("PhysicalSizeY", px_y))
                        if px_el.get("PhysicalSizeXUnit", "µm").lower() == "nm":
                            px_x /= 1000.0
                        if px_el.get("PhysicalSizeYUnit", "µm").lower() == "nm":
                            px_y /= 1000.0
                        size_x = int(px_el.get("SizeX", size_x or 0)) or size_x
                        size_y = int(px_el.get("SizeY", size_y or 0)) or size_y
                        chs = px_el.findall(tag_ch, nsd) if nsd else px_el.findall("Channel")
                        channel_names = [c.get("Name", f"Ch{i}") for i, c in enumerate(chs)]
                        break
    except Exception:
        pass

    if not channel_names:
        try:
            with tifffile.TiffFile(tiff_path) as tif:
                channel_names = [f"Ch{i}" for i in range(len(tif.pages))]
                if size_x is None:
                    size_x = tif.pages[0].imagewidth
                    size_y = tif.pages[0].imagelength
        except Exception:
            pass

    if size_x is None:
        print(f"    [WARN] Could not read image dimensions from {os.path.basename(tiff_path)}.")
        size_x, size_y = 0, 0

    return px_x, px_y, size_x, size_y, channel_names


def _safe_channel_name(name: str) -> str:
    """Convert a channel name to a filesystem-safe filename stem."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name).strip("_")


def extract_channels(tiff_path: str, image_id: str, output_dir: str) -> list[tuple[str, str]]:
    """Extract each channel of an OME-TIFF as an independent pyramidal TIFF.

    Channels are saved as uint16 grayscale pyramidal TIFFs using pyvips.
    Already-extracted channels are skipped (cached on disk).

    Args:
        tiff_path (str): Path to the source OME-TIFF.
        image_id (str): ROI identifier used to name the output subfolder.
        output_dir (str): Root tissuumaps output directory.

    Returns:
        list[tuple[str, str]]: List of (channel_name, abs_path_to_pyramidal_tiff).
    """
    channels_dir = os.path.join(output_dir, "channels", image_id)
    os.makedirs(channels_dir, exist_ok=True)

    results = []
    with tifffile.TiffFile(tiff_path) as tif:
        arr = tif.asarray()   # shape (C, H, W), dtype uint16
        if arr.ndim == 2:
            arr = arr[np.newaxis]  # single channel

        # Try to get channel names from OME metadata
        channel_names = []
        if tif.is_ome and tif.ome_metadata:
            root = ET.fromstring(tif.ome_metadata)
            for ns_uri in [
                "http://www.openmicroscopy.org/Schemas/OME/2016-06",
                "http://www.openmicroscopy.org/Schemas/OME/2015-01",
                "",
            ]:
                nsd = {"o": ns_uri} if ns_uri else {}
                tag_px = "o:Pixels" if ns_uri else "Pixels"
                tag_ch = "o:Channel" if ns_uri else "Channel"
                px_el = root.find(f".//{tag_px}", nsd) if nsd else root.find(".//Pixels")
                if px_el is not None:
                    chs = px_el.findall(tag_ch, nsd) if nsd else px_el.findall("Channel")
                    channel_names = [c.get("Name", f"Ch{i}") for i, c in enumerate(chs)]
                    break
        if not channel_names:
            channel_names = [f"Ch{i}" for i in range(arr.shape[0])]

        n_channels = arr.shape[0]
        for i in range(n_channels):
            ch_name = channel_names[i] if i < len(channel_names) else f"Ch{i}"
            safe_name = _safe_channel_name(ch_name)
            out_path = os.path.join(channels_dir, f"{safe_name}.tif")

            if not os.path.exists(out_path):
                ch_arr = arr[i]   # (H, W), uint16
                # Percentile normalisation (1–99 %) so low-intensity fluorescence
                # channels display with good contrast without manual adjustment.
                p1  = np.percentile(ch_arr, 1)
                p99 = np.percentile(ch_arr, 99)
                if p99 > p1:
                    ch_norm = np.clip(ch_arr, p1, p99)
                    ch_norm = ((ch_norm - p1) / (p99 - p1) * 65535).astype(np.uint16)
                else:
                    ch_norm = ch_arr.astype(np.uint16)
                H, W = ch_norm.shape
                vi = pyvips.Image.new_from_memory(
                    ch_norm.tobytes(), W, H, 1, "ushort"
                )
                vi.tiffsave(
                    out_path,
                    pyramid=True,
                    tile=True,
                    tile_width=256,
                    tile_height=256,
                    compression="lzw",
                    bigtiff=True,
                )

            results.append((ch_name, os.path.abspath(out_path)))

    return results


def make_tmap(
    channel_layers: list[tuple[str, str]],
    csv_path: str,
    image_id: str,
    mpp: float,
    output_dir: str,
) -> dict:
    """Build the .tmap project dictionary for one ROI.

    Args:
        channel_layers (list): List of (channel_name, abs_path_to_pyramidal_tiff).
        csv_path (str): Absolute path to the per-ROI cells CSV.
        image_id (str): ImageID used as display name (e.g. 'R1_17T1-2_ROI4').
        mpp (float): Microns per pixel, used for scale bar.
        output_dir (str): Absolute path to tissuumaps output directory (.tmap location).

    Returns:
        dict: TissUUmaps project dictionary ready to be saved as JSON.
    """
    output_dir_abs = os.path.abspath(output_dir)

    layers = []
    layer_opacities = {}
    layer_visibilities = {}
    layer_filters = {}

    for idx, (ch_name, ch_path_abs) in enumerate(channel_layers):
        ch_rel = os.path.relpath(ch_path_abs, output_dir_abs)
        layers.append({
            "name": ch_name,
            "tileSource": ch_rel + ".dzi",
            "x": 0.0,
            "y": 0.0,
            "rotation": 0.0,
            "flip": False,
            "scale": 1.0,
        })
        layer_opacities[str(idx)] = 1.0
        layer_visibilities[str(idx)] = True
        layer_filters[str(idx)] = []

    csv_path_abs = os.path.abspath(csv_path)
    csv_rel = os.path.relpath(csv_path_abs, output_dir_abs)

    return {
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


def run(
    phenotype_csv: str,
    images_dir: str,
    output_dir: str,
    project_root: str = None,
    data_source: str = "visiopharm",
    imageid_col: str = "ImageID",
    phenotype_col: str = "phenotype",
    x_col: str = "X_centroid",
    y_col: str = "Y_centroid",
    experiment_col: str = "Experiment",
    patient_col: str = "Patient",
    tissue_col: str = "Tissue",
    roi_col: str = "MACSima ROI",
) -> None:
    """Generate TissUUmaps .tmap project files for all ROIs in phenotype_per_cell.csv.

    Coordinate conversion:
        Visiopharm: µm, origin at image centre, Y↑ positive.
            X_pixel = X_µm / px_size + image_width_px / 2
            Y_pixel = image_height_px / 2 - Y_µm / px_size

        QuPath: µm, origin at top-left corner, Y↓ positive.
            X_pixel = X_µm / px_size
            Y_pixel = Y_µm / px_size

    Args:
        phenotype_csv (str): Path to phenotype_per_cell.csv.
        images_dir (str): Root directory containing OME-TIFF images.
        output_dir (str): Directory where .tmap files and per-ROI CSVs are saved.
        project_root (str): Unused; kept for API compatibility.
        data_source (str): "visiopharm" or "qupath" — controls coordinate conversion.
        imageid_col (str): Column with unique ROI identifier.
        phenotype_col (str): Column with phenotype labels.
        x_col (str): Column with X coordinate in microns.
        y_col (str): Column with Y coordinate in microns.
        experiment_col (str): Column with experiment name.
        patient_col (str): Column with patient ID.
        tissue_col (str): Column with tissue ID.
        roi_col (str): Column with MACSima ROI name (e.g. 'ROI4').

    Returns:
        None
    """
    csv_outdir = os.path.join(output_dir, "csv")
    os.makedirs(csv_outdir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(phenotype_csv, index_col=0)
    print(f"Loaded {len(df)} cells from {phenotype_csv}")

    rois = sorted(df[imageid_col].unique())
    print(f"Generating .tmap files for {len(rois)} ROIs...\n")

    skipped = []
    for image_id in rois:
        df_roi = df[df[imageid_col] == image_id].copy()
        row    = df_roi.iloc[0]

        experiment = str(row[experiment_col])
        patient    = str(row[patient_col])
        tissue     = str(row[tissue_col])
        roi        = str(row[roi_col])

        # Find OME-TIFF
        tiff_path = find_ome_tiff(images_dir, experiment, patient, tissue, roi)
        if tiff_path is None:
            print(f"  [SKIP] {image_id}: image not found at "
                  f"{images_dir}/{experiment}/{patient}/{tissue}/{roi}*.tif")
            skipped.append(image_id)
            continue

        # Read OME metadata: pixel size + image dimensions + channel names
        px_x, px_y, size_x, size_y, channel_names = get_ome_metadata(tiff_path)
        print(f"  {image_id}  cells={len(df_roi)}  px={px_x:.4f}µm  "
              f"size={size_x}x{size_y}  channels={len(channel_names)}")

        # Coordinate conversion → TissUUmaps pixels (top-left origin, Y↓)
        if data_source == "qupath":
            # QuPath: µm from top-left, Y↓ — just divide by pixel size
            df_roi["X_pixel"] = (df_roi[x_col] / px_x).round(2)
            df_roi["Y_pixel"] = (df_roi[y_col] / px_y).round(2)
        else:
            # Visiopharm: µm from image centre, Y↑ — shift to top-left and flip Y
            df_roi["X_pixel"] = (df_roi[x_col] / px_x + size_x / 2).round(2)
            df_roi["Y_pixel"] = (size_y / 2 - df_roi[y_col] / px_y).round(2)

        # Save per-ROI CSV
        keep_cols = [c for c in ["X_pixel", "Y_pixel", phenotype_col, imageid_col,
                                  experiment_col, patient_col, tissue_col, roi_col]
                     if c in df_roi.columns]
        csv_path_abs = os.path.abspath(os.path.join(csv_outdir, f"{image_id}_cells.csv"))
        df_roi[keep_cols].to_csv(csv_path_abs, index=False)

        # Extract channels as individual pyramidal TIFFs
        print(f"    Extracting {len(channel_names)} channels (cached if already done)...")
        channel_layers = extract_channels(tiff_path, image_id, output_dir)

        # Generate and save .tmap
        tmap_dict = make_tmap(
            channel_layers=channel_layers,
            csv_path=csv_path_abs,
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


if __name__ == "__main__":
    run(
        phenotype_csv=PHENOTYPE_CSV,
        images_dir=IMAGES_DIR,
        output_dir=OUTPUT_DIR,
    )
