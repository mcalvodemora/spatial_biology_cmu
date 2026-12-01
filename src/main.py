"""Script main.py"""

"""
Main script for MACSima spatial pipeline.

Reads all parameters from config.yaml at the project root.
Run from the project root: python src/main.py

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
Last Update April 2026
"""
import warnings
warnings.filterwarnings('ignore')

import os
import datetime
import numpy as np
import pandas as pd
import yaml

from data_preparation.data_preprocessing import load_data_if_exists, parse_region_file
from qc.qc import (
    load_marker_presence_from_processed,
    marker_nan_qc,
    apply_marker_exclusions_to_presence,
)
from qc.qc_plots import (
    histgrid_overlay_all_rois_decision_making_html,
    get_intensity_tables_wide,
    resolve_clip_bounds_per_cell,
    validate_clip_rules,
)
try:
    from phenotyping.anndata_builder import build_anndata_per_group, write_anndata_dict
    from phenotyping.gmm import (
        gmm_threshold_one_marker,
        save_gmm_evaluation_plot_svg,
        save_kde_and_gmm_components_svg,
        write_manual_gate_csv,
    )
    from phenotyping.phenotyping_GMM_manualGates import run as run_phenotyping
    from phenotyping.phenotype_analysis import run as run_phenotype_analysis, build_merged_phenotype_table
    from phenotyping.precomputed_phenotyping import run as run_precomputed_phenotyping
    from phenotyping.polygon_classifiers import run_polygon_classifiers
    from qc.generate_tissuumaps import run as run_generate_tissuumaps
    from qc.tissuumaps_geojson import run_with_geojson
    from phenotyping.clustering import (
        run_hierarchical,
        run_leiden,
        cluster_heatmap_df,
        merge_clusters,
        assign_phenotype_names,
        save_phenotypes,
    )
    _PHENOTYPING_AVAILABLE = True
except ImportError as _e:
    print(f"[WARN] Phenotyping/clustering modules not available: {_e}")
    print("[WARN] Running in QC-only mode (spatial_omics env). "
          "Sections 3-9 require MACSima_spatial (scimap, scanpy).")
    _PHENOTYPING_AVAILABLE = False

# Internal convention: intensity columns are always stored with this prefix
# regardless of data source. QuPath and Visiopharm loaders both normalise to it.
INTENSITY_PREFIX = "Biomarker Intensity (Cell) - "

try:
    from analysis.vessels_loader import load_vessels_visiopharm
    from analysis.vessels_analysis import run as run_vessels_plots
    _VESSELS_AVAILABLE = True
except ImportError as _ve:
    print(f"[WARN] Vessel analysis modules not available: {_ve}")
    _VESSELS_AVAILABLE = False

try:
    from analysis.population_vessel_distance import run_population_vessel_distance
    _POPULATION_VESSEL_DISTANCE_AVAILABLE = True
except ImportError as _pvde:
    print(f"[WARN] Population-vessel-distance module not available: {_pvde}")
    _POPULATION_VESSEL_DISTANCE_AVAILABLE = False


def _load_config(path: str = "config.yaml") -> dict:
    """Load pipeline configuration from a YAML file."""
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def run_pipeline(config_path: str = "config.yaml") -> None:
    """Run the full spatial analysis pipeline using parameters from `config_path`."""

    cfg = _load_config(config_path)

    # ---- Paths (from config) ----
    base_folder      = cfg["base_folder"]
    processed_folder = cfg["processed_folder"]
    output_folder    = cfg["output_folder"]
    metadata_path    = cfg["metadata_path"]
    images_dir       = cfg["images_dir"]

    # ---- Data source ----
    data_source        = cfg["data_source"]
    subject_level_name = cfg["subject_level_name"]
    default_region     = cfg.get("default_region", "Cell")

    # ---- Experiment filters ----
    experiments_to_exclude = cfg.get("experiments_to_exclude", [])

    # ---- Normalisation ----
    GMM_GROUPING           = cfg["gmm_grouping"]
    COFACTOR               = cfg["cofactor"]
    INTENSITY_CLIP_MIN     = cfg.get("intensity_clip_min")
    INTENSITY_CLIP_MAX     = cfg.get("intensity_clip_max")
    INTENSITY_CLIP_EXCLUDE = cfg.get("intensity_clip_exclude", [])
    INTENSITY_CLIP         = cfg.get("intensity_clip") or []

    # intensity_clip replaced both per-marker and per-experiment clip keys.
    # Fail loudly rather than silently dropping bounds from an older config.
    for _old_key in ("intensity_clip_per_marker", "intensity_clip_per_experiment_marker"):
        if cfg.get(_old_key):
            raise ValueError(
                f"config: '{_old_key}' is no longer supported — it has been replaced by "
                f"'intensity_clip', where the scope of each entry sets the level "
                f"(experiment / subject / tissue / ROI). See the comments in config.yaml."
            )
    validate_clip_rules(INTENSITY_CLIP)

    # ---- GMM ----
    K_MIN        = cfg["k_min"]
    K_MAX        = cfg["k_max"]
    BIC_FRACTION = cfg["bic_fraction"]
    ELBOW_MARGIN = cfg["elbow_margin"]
    RANDOM_STATE = cfg["random_state"]

    # ---- QC plots ----
    HIST_BINS = cfg["hist_bins"]

    # ---- Phenotyping ----
    # Optional when `phenotyping_axes` is set instead (see section 6 below) —
    # kept here only as the fallback single-table/single-axis default.
    PHENOTYPE_TABLE_PATH    = cfg.get("phenotype_table_path")
    GATE                    = cfg["gate"]
    PHENOTYPE_DISPLAY_NAMES = cfg.get("phenotype_display_names", {})
    MARKER_TOTALS           = cfg.get("marker_totals", [])

    # ---- Analysis ----
    GROUPINGS        = cfg.get("groupings", [])
    GROUPING_COMBINE = cfg.get("grouping_combine", [])

    # ---- Clustering (alternative method) ----
    PHENOTYPING_METHOD = cfg.get("phenotyping_method", "gmm")
    N_CLUSTERS_INIT    = cfg.get("n_clusters_init", 20)
    LEIDEN_RESOLUTION  = cfg.get("leiden_resolution", 0.5)
    LEIDEN_N_PCS       = cfg.get("leiden_n_pcs", 10)
    LEIDEN_N_NEIGHBORS = cfg.get("leiden_n_neighbors", 15)

    # ---- SpatialData / intensity extraction ----
    MEASURE_INTENSITY = cfg.get("measure_intensity", False)

    # ---- Per-experiment marker exclusions ----
    # Markers listed here are set to NaN for the specified experiment after loading.
    # Use when a channel was acquired but the staining is not reliable in that experiment.
    EXPERIMENT_MARKER_EXCLUSIONS = cfg.get("experiment_marker_exclusions") or {}

    # ---- Pre-phenotyped mode ----
    IMPLEMENT_PHENOTYPING = cfg.get("implement_phenotyping", True)
    METADATA_ROI_COLUMN   = cfg.get("metadata_roi_column") or None
    ANALYSIS_FILTERS      = cfg.get("analysis_filters") or []

    # ---- Manual classifiers (external QuPath per-cell annotations) ----
    MANUAL_CLASSIFIERS             = cfg.get("manual_classifiers") or []
    MANUAL_CLASSIFIER_EXP_KEYWORDS = cfg.get("manual_classifier_experiment_keywords") or None

    # ---- region.txt (optional) ----
    region_map  = {}
    region_file = cfg.get("region_file_path")
    if region_file:
        region_map = parse_region_file(region_file)
        print(f"[INFO] Loaded region.txt: {len(region_map)} marker-region mappings")

    # ---- marker aliases (optional) ----
    marker_aliases = cfg.get("marker_aliases") or {}
    if marker_aliases:
        print(f"[INFO] Marker aliases: {marker_aliases}")
    clone_selection = cfg.get("clone_selection") or {}
    if clone_selection:
        print(f"[INFO] Clone selection: {clone_selection}")

    os.makedirs(output_folder, exist_ok=True)

    #### 1. Data loading and processing ####
    if MEASURE_INTENSITY:
        # ── SpatialData path ─────────────────────────────────────────────
        # Extracts per-cell mean intensities directly from multichannel TIF
        # images using QuPath GeoJSON segmentation masks.  Applies per-ROI
        # annotation filters (keep_inside / discard_inside / exclude_markers)
        # defined in roi_annotations config.  Saves QuPath-compatible raw CSVs
        # to base_folder and processed CSVs to processed_folder so a future
        # run with measure_intensity: false reuses the cache unchanged.
        # NOTE: intensities are whole-cell means only (no nucleus/cytoplasm).
        print("[MODE] measure_intensity=true — extracting intensities from images via SpatialData.")
        from data_preparation.spatialdata_loader import load_from_spatialdata
        cells_all = load_from_spatialdata(cfg)
        # Extraction-only run: the single-cell cache is now fully written to
        # processed_folder. Stop here — QC/GMM/scimap (below) need MACSima_spatial,
        # not the spatial_omics env that has harpy/geopandas for extraction.
        # The phenotyping run uses measure_intensity: false to read this cache.
        print("[MODE] Single-cell cache written — stopping before phenotyping "
              "(run with measure_intensity: false in MACSima_spatial to phenotype).")
        return
    else:
        # ── Standard path (QuPath CSVs / Visiopharm TSVs) ────────────────
        # Loads from data/processed/ if already cached, otherwise re-processes from raw.
        cells_all = load_data_if_exists(
            base_folder=base_folder,
            processed_folder=processed_folder,
            meta_path=metadata_path,
            data_source=data_source,
            subject_level_name=subject_level_name,
            region_map=region_map,
            default_region=default_region,
            marker_aliases=marker_aliases,
            clone_selection=clone_selection,
            precomputed=not IMPLEMENT_PHENOTYPING,
            metadata_roi_column=METADATA_ROI_COLUMN,
        )

    # Coalesce any duplicated metadata columns (_x/_y) that appear when metadata
    # was merged both at subject level and at the global level. Includes the
    # grouping columns so a cached (possibly NaN) value is filled from the fresh
    # global metadata merge (combine_first: cache value wins, else metadata).
    _coalesce_cols = list(dict.fromkeys(
        ["Condition", "Driver", "Tumour Type"] + list(GROUPINGS) + list(GROUPING_COMBINE)
    ))
    for col in _coalesce_cols:
        if f"{col}_x" in cells_all.columns:
            cells_all[col] = cells_all[f"{col}_x"].combine_first(cells_all[f"{col}_y"])
            cells_all = cells_all.drop(columns=[f"{col}_x", f"{col}_y"])

    if experiments_to_exclude:
        before = len(cells_all)
        cells_all = cells_all[~cells_all["Experiment"].isin(experiments_to_exclude)].copy()
        print(f"[FILTER] Excluded {experiments_to_exclude}: "
              f"{before - len(cells_all)} cells removed, {len(cells_all)} remaining.")

    # Blank the raw values so they cannot leak into any export. This alone does
    # NOT keep them out of the GMM — the marker must also leave the panel; see
    # apply_marker_exclusions_to_presence, applied to presence_df below.
    if EXPERIMENT_MARKER_EXCLUSIONS:
        for exp, markers in EXPERIMENT_MARKER_EXCLUSIONS.items():
            exp_mask = cells_all["Experiment"] == exp
            n_cells = int(exp_mask.sum())
            nulled = []
            for m in markers:
                col = f"{INTENSITY_PREFIX}{m}"
                if col in cells_all.columns:
                    cells_all.loc[exp_mask, col] = np.nan
                    nulled.append(m)
            if n_cells > 0 and nulled:
                print(f"[FILTER] {exp}: {nulled} → NaN for {n_cells} cells "
                      f"(staining not valid in this experiment).")

    # Re-check the clip rules against the real data now that it is loaded: warns
    # about a scope that matches no cell (typically a misspelled subject or ROI).
    validate_clip_rules(INTENSITY_CLIP, cells_all)

    if "cell_uid" not in cells_all.columns:
        rid = cells_all.index.astype(str)
        for c in ["Experiment", "Patient", "Tissue", "MACSima ROI"]:
            if c not in cells_all.columns:
                cells_all[c] = "NA"
        cells_all["cell_uid"] = (
            cells_all["Experiment"].astype(str) + "|" + cells_all["Patient"].astype(str)
            + "|" + cells_all["Tissue"].astype(str) + "|" + cells_all["MACSima ROI"].astype(str)
            + "|" + rid
        )

    cells_all["ImageID"] = (
        cells_all["Experiment"].astype(str) + "_"
        + cells_all["Patient"].astype(str) + "_"
        + cells_all["Tissue"].astype(str) + "_"
        + cells_all["MACSima ROI"].astype(str)
    )

    # ---- Polygon classifiers (e.g. Tumor mask from a QuPath GeoJSON) ----
    # Config-driven only: no class name or subdirectory is hardcoded here.
    # `class_value` is resolved from geojson_conventions when a polygon_classifiers
    # entry gives {geojson_key, role} instead of a literal class_value.
    POLYGON_CLASSIFIERS_RAW = cfg.get("polygon_classifiers") or []
    POLYGON_CLASSIFIERS = []
    for _pc in POLYGON_CLASSIFIERS_RAW:
        _entry = dict(_pc)
        if "class_value" not in _entry:
            _gj_key = _entry["geojson_key"]
            _role   = _entry["role"]
            _entry["class_value"] = cfg["geojson_conventions"][_gj_key][_role]
        POLYGON_CLASSIFIERS.append(_entry)

    if POLYGON_CLASSIFIERS and _PHENOTYPING_AVAILABLE:
        print(f"\n[START] Polygon classifiers ({len(POLYGON_CLASSIFIERS)})...")
        cells_all = run_polygon_classifiers(
            cells_all,
            images_dir=images_dir,
            default_segmentation_dir=cfg.get("segmentation_dir"),
            polygon_classifiers=POLYGON_CLASSIFIERS,
        )
        print(f"[DONE] Polygon classifiers complete.")

    # =========================================================================
    # BRANCH: implement_phenotyping = false
    # Phenotypes already assigned by Visiopharm — skip QC, GMM, AnnData,
    # TissUUmaps. Assign phenotypes from Positivity columns + phenotype table,
    # then run phenotype analysis plots (+ any analysis_filters).
    # =========================================================================
    if not IMPLEMENT_PHENOTYPING:
        phenotyping_outdir = os.path.join(output_folder, "phenotyping")
        os.makedirs(phenotyping_outdir, exist_ok=True)

        if data_source == "qupath":
            # Phenotype already assigned by load_qupath_phenotyped from filenames.
            # Skip run_precomputed_phenotyping; write phenotype_per_cell.csv directly.
            print("\n[MODE] implement_phenotyping=false + data_source=qupath "
                  "— QuPath pre-phenotyped data.")
            for _coord in ("X_centroid", "Y_centroid"):
                if _coord not in cells_all.columns:
                    cells_all[_coord] = float("nan")
            out_csv = os.path.join(phenotyping_outdir, "phenotype_per_cell.csv")
            cells_all.to_csv(out_csv, index=True)
            print(f"[DONE] phenotype_per_cell.csv → {out_csv}")
        else:
            print("\n[MODE] implement_phenotyping=false — pre-phenotyped Visiopharm data.")
            cells_all = run_precomputed_phenotyping(
                cells_all=cells_all,
                region_map=region_map,
                default_region=default_region,
                phenotype_table_path=PHENOTYPE_TABLE_PATH,
                output_dir=phenotyping_outdir,
                phenotype_display_names=PHENOTYPE_DISPLAY_NAMES,
            )

        print(f"\n[START] Phenotype analysis (pre-phenotyped)...")
        run_phenotype_analysis(
            input_csv=os.path.join(phenotyping_outdir, "phenotype_per_cell.csv"),
            output_dir_csv=phenotyping_outdir,
            output_dir_plots=os.path.join(phenotyping_outdir, "plots"),
            groupings=GROUPINGS,
            grouping_combine=GROUPING_COMBINE,
            analysis_filters=ANALYSIS_FILTERS,
            phenotype_table_path=PHENOTYPE_TABLE_PATH,
            phenotype_display_names=PHENOTYPE_DISPLAY_NAMES,
            marker_totals=MARKER_TOTALS,
        )
        print(f"[DONE] Phenotype analysis complete.")
        return
    # =========================================================================

    ##### 2. QC analyses #####
    qc_dir = os.path.join(output_folder, "qc")
    os.makedirs(qc_dir, exist_ok=True)

    presence_df = load_marker_presence_from_processed(processed_folder)
    presence_df.to_csv(os.path.join(qc_dir, "marker_presence_table.csv"), index=False)

    # Applied after writing the table above, so the CSV keeps recording the panel
    # as acquired while everything downstream runs on the filtered panel.
    presence_df = apply_marker_exclusions_to_presence(presence_df, EXPERIMENT_MARKER_EXCLUSIONS)

    nan_qc_df = marker_nan_qc(cells_all, presence_df)
    nan_qc_df.to_csv(os.path.join(qc_dir, "marker_nan_qc_table.csv"), index=False)

    # Decision-making visualisation: raw intensities overlaid per ROI per marker.
    # Review this BEFORE deciding on gmm_grouping in config.yaml.
    out_decision_html = histgrid_overlay_all_rois_decision_making_html(
        cells_df=cells_all,
        presence_df=presence_df,
        outdir_html=os.path.join(qc_dir, "histgrid_overlay_decision_making_html"),
        bins=HIST_BINS,
        cols=5,
        max_markers=60,
        x_range_raw=(0, 2**16),
        cofactor=COFACTOR,
    )
    print(f"[DONE] Decision-making HTML saved: {out_decision_html}")

    # #### 3. Wide intensity tables + 4. AnnData + 5. GMM ####
    # ── USER DECISION REQUIRED ──────────────────────────────────────────────────
    # 1. Review QC histograms:  output/qc/histgrid_overlay_decision_making_html/
    # 2. Set gmm_grouping in config.yaml: "global" | "tissue" | "patient" | ...
    # 3. Set intensity_clip_min / intensity_clip_max in config.yaml if needed
    # ────────────────────────────────────────────────────────────────────────────
    print(f"\n[CONFIG] gmm_grouping   = '{GMM_GROUPING}'")
    _clip_on = (INTENSITY_CLIP_MIN is not None or INTENSITY_CLIP_MAX is not None
                or bool(INTENSITY_CLIP))
    print(f"[CONFIG] intensity_clip : global min={INTENSITY_CLIP_MIN}  max={INTENSITY_CLIP_MAX}"
          f"  + {len(INTENSITY_CLIP)} scoped rule(s)  ({'applied' if _clip_on else 'disabled'})")
    for _rule in INTENSITY_CLIP:
        print(f"           scope={_rule.get('scope') or 'ALL'} → {_rule.get('markers')}")

    raw_tables, arcsinh_tables, norm_tables = get_intensity_tables_wide(
        cells_df=cells_all, presence_df=presence_df, grouping=GMM_GROUPING,
        prefix=INTENSITY_PREFIX, normalize=True, cofactor=COFACTOR,
        clip_min=INTENSITY_CLIP_MIN, clip_max=INTENSITY_CLIP_MAX,
        clip_exclude=INTENSITY_CLIP_EXCLUDE, clip_rules=INTENSITY_CLIP,
    )
    if GMM_GROUPING == "global":
        raw_tables     = {"GLOBAL": raw_tables}
        arcsinh_tables = {"GLOBAL": arcsinh_tables} if arcsinh_tables is not None else {}
        norm_tables    = {"GLOBAL": norm_tables}    if norm_tables    is not None else {}

    global_raw     = pd.concat(raw_tables.values(),      axis=0)
    global_norm    = pd.concat(norm_tables.values(),     axis=0)
    global_arcsinh = pd.concat(arcsinh_tables.values(),  axis=0) if arcsinh_tables else None

    adata_dict = build_anndata_per_group(
        cells_all=cells_all,
        raw_tables={"GLOBAL": global_raw},
        norm_tables={"GLOBAL": global_norm},
        arcsinh_tables={"GLOBAL": global_arcsinh} if global_arcsinh is not None else None,
        grouping="global",
        intensity_prefix=INTENSITY_PREFIX,
        coords_cols=(
            "Position Coordinates X Cell (microns)",
            "Position Coordinates Y Cell (microns)",
        ),
        # Carry the grouping columns (e.g. "Group") into obs so they survive into
        # phenotype_per_cell.csv and are available to the grouped phenotype plots.
        extra_obs_cols=list(GROUPINGS) + list(GROUPING_COMBINE)
                       + [pc["name"] for pc in POLYGON_CLASSIFIERS],
        drop_all_nan_cells=True,
        drop_all_nan_markers=True,
        use_float32=True,
    )

    adata_outdir = os.path.join(output_folder, "phenotyping", "anndata")
    write_anndata_dict(
        adata_dict=adata_dict,
        outdir=adata_outdir,
        prefix=f"global__{GMM_GROUPING}_normalized",
        compression=None,
    )
    adata_global = adata_dict["GLOBAL"]

    gmm_outdir = os.path.join(output_folder, "phenotyping", "gmm")
    os.makedirs(gmm_outdir, exist_ok=True)
    with open(os.path.join(gmm_outdir, "RUN_INFO.txt"), "w") as _f:
        _f.write(f"timestamp={datetime.datetime.now().isoformat(timespec='seconds')}\n")
        _f.write(f"gmm_grouping={GMM_GROUPING}\ncofactor={COFACTOR}\n")
        _f.write(f"k_min={K_MIN}\nk_max={K_MAX}\nbic_fraction={BIC_FRACTION}\n")
        _f.write(f"elbow_margin={ELBOW_MARGIN}\nrandom_state={RANDOM_STATE}\n")
        _f.write(f"intensity_clip_min={INTENSITY_CLIP_MIN}\nintensity_clip_max={INTENSITY_CLIP_MAX}\n")
        _f.write(f"intensity_clip_exclude={INTENSITY_CLIP_EXCLUDE}\n")
        _f.write(f"intensity_clip={INTENSITY_CLIP}\n")
        _f.write(f"experiment_marker_exclusions={EXPERIMENT_MARKER_EXCLUSIONS}\n")
        _f.write(f"data_source={data_source}\n")
        _f.write(f"n_cells={adata_global.n_obs}\nn_markers={adata_global.n_vars}\n")

    # # ---- GMM fitting (comment out to skip and reuse existing manual_gate.csv) ----
    X_norm   = np.asarray(adata_global.X,             dtype=float)
    X_raw    = np.asarray(adata_global.layers["raw"], dtype=float)
    norm_df  = pd.DataFrame(X_norm, columns=adata_global.var_names, index=adata_global.obs_names)
    raw_df   = pd.DataFrame(X_raw,  columns=adata_global.var_names, index=adata_global.obs_names)

    thresholds = {}
    for marker in adata_global.var_names:
        vals     = norm_df[marker].to_numpy()
        raw_vals = raw_df[marker].to_numpy()
        # Fit the GMM only on the in-clip cells, with bounds resolved per cell
        # from each cell's Experiment/Patient/Tissue/ROI (so scoped/per-ROI clips
        # apply). Out-of-clip cells are NOT dropped from the analysis — they are
        # still classified later by the threshold; they are only kept out of the
        # FIT so background/saturation don't bias it. A marker with no clip
        # resolves to (-inf, +inf) → every cell is used, exactly as before. NaN
        # raw (e.g. CD8a excluded in Experiment 1) falls outside the mask.
        lo, hi = resolve_clip_bounds_per_cell(
            df=adata_global.obs,
            marker=marker,
            clip_rules=INTENSITY_CLIP,
            clip_min=INTENSITY_CLIP_MIN,
            clip_max=INTENSITY_CLIP_MAX,
            clip_exclude=INTENSITY_CLIP_EXCLUDE,
        )
        mask = (raw_vals >= lo) & (raw_vals <= hi)
        vals_gmm = vals[mask]
        if int(mask.sum()) < len(raw_vals):
            print(f"  [GMM] {marker}: fitting on {int(mask.sum())}/{len(raw_vals)} cells "
                  f"(out-of-clip excluded from the fit)")

        thr, k_chosen, metrics = gmm_threshold_one_marker(
            vals_gmm, k_min=K_MIN, k_max=K_MAX,
            bic_fraction=BIC_FRACTION, elbow_margin=ELBOW_MARGIN, random_state=RANDOM_STATE,
        )
        thresholds[marker] = thr
        elbow_k = metrics.attrs.get("elbow_k", None)
        k_cap   = metrics.attrs.get("k_cap", None)
        save_gmm_evaluation_plot_svg(
            metrics,
            outpath_svg=os.path.join(gmm_outdir, f"{marker}__eval.svg"),
            title=f"{marker} | k={k_chosen} | norm per {GMM_GROUPING}",
            chosen_k=k_chosen, elbow_k=elbow_k, k_cap=k_cap,
        )
        save_kde_and_gmm_components_svg(
            vals_gmm, n_components=k_chosen,
            outpath_svg=os.path.join(gmm_outdir, f"{marker}__k{k_chosen}.svg"),
            title=f"{marker} | GMM k={k_chosen} | norm per {GMM_GROUPING}",
            random_state=RANDOM_STATE, bins=HIST_BINS,
            xlabel=f"Intensity (arcsinh+zscore per {GMM_GROUPING})",
        )
        print(f"  [GMM] {marker}: k={k_chosen}, threshold={thr:.4f}")

    write_manual_gate_csv(thresholds, out_csv=os.path.join(gmm_outdir, "manual_gate.csv"))
    # ---- end GMM fitting ----

    # #### 6. Phenotyping: scimap rescale + phenotype_cells ####
    print(f"\n[START] Phenotyping...")
    anndata_path       = os.path.join(
        output_folder, "phenotyping", "anndata",
        f"global__{GMM_GROUPING}_normalized__GLOBAL.h5ad",
    )
    manual_gate_path   = os.path.join(output_folder, "phenotyping", "gmm", "manual_gate.csv")
    phenotyping_outdir = os.path.join(output_folder, "phenotyping")

    # Phenotyping axes: each produces one .obs column. Backward compatible —
    # if config has no `phenotyping_axes`, build the historical single-axis,
    # single-table setup from phenotype_table_path / phenotype_display_names.
    PHENOTYPING_AXES = cfg.get("phenotyping_axes")
    if not PHENOTYPING_AXES:
        PHENOTYPING_AXES = [{
            "output_column": "phenotype",
            "tables": [{"path": PHENOTYPE_TABLE_PATH, "experiments": None}],
            "display_names": PHENOTYPE_DISPLAY_NAMES,
        }]

    run_phenotyping(
        anndata_path=anndata_path,
        manual_gate_path=manual_gate_path,
        phenotyping_axes=PHENOTYPING_AXES,
        output_dir=phenotyping_outdir,
        gate=GATE,
    )
    print(f"[DONE] Phenotyping complete.")

    #### 7. Phenotype analysis and plots ####
    # The primary axis ("phenotype") may be split across several tables (e.g.
    # one per group of experiments). Root/marker totals below need to see the
    # union of every table's parent->population edges, not just one table's,
    # else a root total would miss whichever table's leaf names it doesn't
    # recognise. Single-table configs are unaffected (merge is a no-op).
    _primary_axis  = next(a for a in PHENOTYPING_AXES if a["output_column"] == "phenotype")
    _primary_paths = [t["path"] for t in _primary_axis["tables"]]
    if len(_primary_paths) > 1:
        _merged_hierarchy = build_merged_phenotype_table(_primary_paths)
        PHENOTYPE_TABLE_PATH_FOR_ANALYSIS = os.path.join(
            phenotyping_outdir, "phenotype_table_merged_for_totals.csv")
        _merged_hierarchy.to_csv(PHENOTYPE_TABLE_PATH_FOR_ANALYSIS, index=False)
        print(f"[INFO] Primary phenotype axis has {len(_primary_paths)} tables -- merged "
              f"hierarchy for root/marker totals written to {PHENOTYPE_TABLE_PATH_FOR_ANALYSIS}")
    else:
        PHENOTYPE_TABLE_PATH_FOR_ANALYSIS = _primary_paths[0]

    print(f"\n[START] Phenotype analysis...")
    run_phenotype_analysis(
        input_csv=os.path.join(phenotyping_outdir, "phenotype_per_cell.csv"),
        output_dir_csv=phenotyping_outdir,
        output_dir_plots=os.path.join(phenotyping_outdir, "plots"),
        groupings=GROUPINGS,
        grouping_combine=GROUPING_COMBINE,
        analysis_filters=ANALYSIS_FILTERS,
        phenotype_table_path=PHENOTYPE_TABLE_PATH_FOR_ANALYSIS,
        phenotype_display_names=PHENOTYPE_DISPLAY_NAMES,
        marker_totals=MARKER_TOTALS,
    )
    print(f"[DONE] Phenotype analysis complete.")

    #### 8. Generate TissUUmaps project files for phenotyping validation ####
    # Extra axes (e.g. "Glut1_pos") and polygon classifiers (e.g. "Tumor") are
    # exposed as colourable point columns too, so alignment can be checked
    # visually over the real image + GeoJSON region layer.
    _extra_point_cols = (
        [a["output_column"] for a in PHENOTYPING_AXES if a["output_column"] != "phenotype"]
        + [pc["name"] for pc in POLYGON_CLASSIFIERS]
    )
    print(f"\n[START] Generating TissUUmaps project files...")
    run_with_geojson(
        phenotype_csv=os.path.join(phenotyping_outdir, "phenotype_per_cell.csv"),
        images_dir=images_dir,
        output_dir=os.path.join(phenotyping_outdir, "tissuumaps"),
        segmentation_dir=cfg.get("segmentation_dir", "data/segmentation"),
        data_source=data_source,
        extra_point_cols=_extra_point_cols,
    )
    print(f"[DONE] TissUUmaps project files generated.")

    #### 8b. Cross external manual classifiers (e.g. Javi's QuPath annotations) ####
    # Builds output/{...}/phenotyping/master_cells.csv (per-cell: metadata +
    # coordinates + raw intensities + phenotype + one 0/1 column per classifier)
    # and a QC report. Gated by the `manual_classifiers` config block.
    if MANUAL_CLASSIFIERS:
        from phenotyping.manual_classifiers import run as run_manual_classifiers
        print(f"\n[START] Manual classifiers cross ({len(MANUAL_CLASSIFIERS)} classifier(s))...")
        run_manual_classifiers(
            cells_all=cells_all,
            phenotype_csv=os.path.join(phenotyping_outdir, "phenotype_per_cell.csv"),
            manual_classifiers=MANUAL_CLASSIFIERS,
            output_dir=phenotyping_outdir,
            experiment_keywords=MANUAL_CLASSIFIER_EXP_KEYWORDS,
        )
        print(f"[DONE] Manual classifiers cross complete.")

    # #### 9. Unsupervised clustering (alternative to GMM phenotyping) ####
    # # ── HOW TO USE ────────────────────────────────────────────────────────────
    # # 1. Set phenotyping_method = "hierarchical" or "leiden" in config.yaml.
    # # 2. For parameter tuning on one ROI: set CLUSTERING_ROI_FILTER = "R1_17T1-1_ROI1"
    # #    For production (all cells): set CLUSTERING_ROI_FILTER = None
    # # 3. Run main.py.
    # # 4. Dashboard opens at http://localhost:5007 — assign names, press Save.
    # # 5. Re-run Sections 7 and 8 pointing to the clustering output CSV.
    # # ─────────────────────────────────────────────────────────────────────────
    # if PHENOTYPING_METHOD in ("hierarchical", "leiden"):
    #     import scanpy as sc
    #     from phenotyping.cluster_explorer import ClusterExplorer

    #     anndata_path_clustering = os.path.join(
    #         output_folder, "phenotyping", "anndata",
    #         f"global__{GMM_GROUPING}_normalized__GLOBAL.h5ad",
    #     )
    #     print(f"\n[START] Unsupervised clustering ({PHENOTYPING_METHOD})")
    #     print(f"[INFO]  Loading AnnData: {anndata_path_clustering}")
    #     adata_clust     = sc.read_h5ad(anndata_path_clustering)
    #     rois_available  = sorted(adata_clust.obs["ImageID"].unique().tolist())
    #     print(f"[INFO]  Loaded: {adata_clust.n_obs} cells × {adata_clust.n_vars} markers "
    #           f"({len(rois_available)} ROIs)")

    #     clustering_outdir = os.path.join(output_folder, "phenotyping", "clustering_GLOBAL")
    #     os.makedirs(clustering_outdir, exist_ok=True)

    #     if PHENOTYPING_METHOD == "hierarchical":
    #         print(f"[INFO]  Method: Hierarchical Ward (n_clusters={N_CLUSTERS_INIT})")
    #         adata_clust = run_hierarchical(
    #             adata_clust, n_clusters=N_CLUSTERS_INIT,
    #             cluster_key="cluster", random_state=RANDOM_STATE,
    #         )
    #         has_umap = False
    #     else:  # leiden
    #         print(f"[INFO]  Method: Leiden (resolution={LEIDEN_RESOLUTION}, "
    #               f"n_pcs={LEIDEN_N_PCS}, n_neighbors={LEIDEN_N_NEIGHBORS})")
    #         adata_clust = run_leiden(
    #             adata_clust, resolution=LEIDEN_RESOLUTION,
    #             n_pcs=LEIDEN_N_PCS, n_neighbors=LEIDEN_N_NEIGHBORS,
    #             cluster_key="cluster", compute_umap=True, random_state=RANDOM_STATE,
    #         )
    #         has_umap = True

    #     print(f"\n[INFO]  Opening ClusterExplorer → http://localhost:5007")
    #     print(f"[INFO]  Instructions:")
    #     print(f"          1. Inspect heatmap → identify what each cluster expresses")
    #     print(f"          2. Select cluster(s) → type name → 'Assign name'")
    #     print(f"          3. Merge similar clusters with 'Merge → first selected'")
    #     print(f"          4. When done → 'Save phenotypes'")
    #     print(f"          5. Output: {clustering_outdir}/phenotype_per_cell.csv")
    #     explorer = ClusterExplorer(
    #         adata_clust,
    #         output_dir=clustering_outdir,
    #         cluster_key="cluster",
    #         phenotype_key="phenotype",
    #         spatial_x_col="X_centroid",
    #         spatial_y_col="Y_centroid",
    #         imageid_col="ImageID",
    #         has_umap=has_umap,
    #     )
    #     explorer.show(port=5007)


def run_vessels_analysis(v_cfg: dict, pipeline_cfg: dict):
    """
    Run vessel analysis for one marker (cd31 or cdh5).

    Parameters are read from a ``vessels_analyses`` entry in config:
        data_dir, marker_name, output_dir, grouping_col,
        per_patient, experiment_name_map.
    ``pipeline_cfg`` supplies shared keys such as ``metadata_path``
    and ``subject_level_name``.

    Returns the geofiltered ``(objects_df, image_df)`` (or ``None``) so the
    caller can assemble a combined numeric Excel across markers.
    """
    if not _VESSELS_AVAILABLE:
        print("[Vessels] Skipping — analysis modules not importable.")
        return None

    data_dir      = v_cfg["data_dir"]
    marker_name   = v_cfg.get("marker_name", "")
    output_dir    = v_cfg["output_dir"]
    grouping_col  = v_cfg["grouping_col"]
    per_patient   = v_cfg.get("per_patient", True)
    exp_map       = v_cfg.get("experiment_name_map") or {}

    metadata_path      = pipeline_cfg["metadata_path"]
    subject_level_name = pipeline_cfg.get("subject_level_name", "Patient")

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Vessel analysis: {marker_name or data_dir}")
    print(f"{'='*60}")

    objects_df, image_df = load_vessels_visiopharm(
        data_dir=data_dir,
        metadata_path=metadata_path,
        subject_level_name=subject_level_name,
        experiment_name_map=exp_map,
    )

    # ── Cross with QuPath masks: mapping QC + spatial include/exclude + area ──
    if pipeline_cfg.get("images_dir"):
        try:
            from analysis.vessels_geofilter import apply_geofilter
            objects_df, image_df = apply_geofilter(
                objects_df, image_df, pipeline_cfg, v_cfg)
        except Exception as e:                       # never break the plots
            print(f"[Vessels] Geofilter skipped ({type(e).__name__}: {e}).")

    run_vessels_plots(
        objects_df=objects_df,
        image_df=image_df,
        outdir=output_dir,
        grouping_col=grouping_col,
        marker_name=marker_name,
        per_patient=per_patient,
    )

    # Save the combined vessels DataFrame for downstream use
    objects_df.to_csv(
        os.path.join(output_dir, "vessels_objects.csv"), index=False
    )
    image_df.to_csv(
        os.path.join(output_dir, "vessels_image.csv"), index=False
    )
    print(f"[Vessels] CSVs saved to {output_dir}")

    return objects_df, image_df


if __name__ == "__main__":
    import sys
    # Default to the same config that run_pipeline() uses internally.
    # Pass a different path as the first argument to override:
    #   python src/main.py config.yaml          ← Milton
    #   python src/main.py config_jdenicolas.yaml  ← jdenicolas
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    cfg = _load_config(config_path)

    # ── Main phenotyping pipeline ─────────────────────────────────────────────
    # Comment out to skip and run only downstream analyses.
    run_pipeline(config_path)

    # ── Downstream analyses ───────────────────────────────────────────────────
    for analysis_name in cfg.get("downstream_analyses", []):
        if analysis_name == "vessels":
            vessels_results = {}   # marker_name → (objects_df, image_df)
            for v_cfg in cfg.get("vessels_analyses", []):
                res = run_vessels_analysis(v_cfg, cfg)
                if res is not None:
                    vessels_results[v_cfg.get("marker_name", "vessels")] = res

            # One combined numeric workbook for all markers (per-vessel + per-ROI).
            if vessels_results:
                try:
                    from analysis.vessels_export import write_vessels_excel
                    meta = pd.read_excel(cfg["metadata_path"]) \
                        if str(cfg["metadata_path"]).endswith((".xlsx", ".xls")) \
                        else pd.read_csv(cfg["metadata_path"])
                    meta_cols = [c for c in meta.columns
                                 if c not in ("Experiment", "Patient")]
                    write_vessels_excel(
                        vessels_results,
                        os.path.join(cfg["output_folder"], "vessels_results.xlsx"),
                        meta_cols,
                    )
                except Exception as e:
                    print(f"[Vessels] Excel export skipped ({type(e).__name__}: {e}).")

        elif analysis_name == "population_vessel_distance":
            if not _POPULATION_VESSEL_DISTANCE_AVAILABLE:
                print("[Population-vessel-distance] Skipping — module not importable.")
                continue
            for pvd_cfg in cfg.get("population_vessel_distance_analyses", []):
                run_population_vessel_distance(pvd_cfg, cfg)
