"""phenotyping/cluster_explorer.py

Interactive dashboard for unsupervised cell clustering exploration.

Layout (mirrors MACS iQ View workflow):
┌──────────────────────┬────────────────────────┐
│  Heatmap             │  Spatial image          │
│  (clusters×markers)  │  (cells colored by      │
│                      │   cluster on tissue)     │
├──────────────────────┴────────────────────────┤
│  UMAP scatter (Leiden only)   │ Controls        │
└───────────────────────────────┴────────────────┘

Interactions
------------
- Click a row in the heatmap → highlights those cells in the spatial scatter
- Click a cell in the spatial scatter → highlights its cluster in the heatmap
- Select clusters → type a phenotype name → press "Assign"
- Press "Merge" → collapses selected clusters into the first selected
- Press "Save" → writes phenotype_per_cell.csv + adata_clustering.h5ad

Usage
-----
    from phenotyping.cluster_explorer import ClusterExplorer
    explorer = ClusterExplorer(adata, output_dir="output/Low dilatation/phenotyping")
    explorer.show()   # opens in browser (Panel serve) or Jupyter

Requirements: panel, hvplot, holoviews, bokeh
    conda install -c conda-forge panel hvplot holoviews bokeh

Confocal Microscopy Unit - CNIO : BioImage & Data Analysis
Developer: María Calvo de Mora
Last Update April 2026
"""

from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd
from anndata import AnnData

warnings.filterwarnings("ignore")

try:
    import panel as pn
    import hvplot.pandas  # noqa: F401 (registers .hvplot accessor)
    import holoviews as hv
    from holoviews import opts
    hv.extension("bokeh")
    pn.extension()
    _PANEL_AVAILABLE = True
except ImportError:
    _PANEL_AVAILABLE = False
    print("[cluster_explorer] WARNING: panel/hvplot/holoviews not installed. "
          "Run: conda install -c conda-forge panel hvplot holoviews bokeh")

from phenotyping.clustering import (
    cluster_heatmap_df,
    assign_phenotype_names,
    merge_clusters,
    save_phenotypes,
)

# ── Color palette (up to 40 clusters) ───────────────────────────────────────
_PALETTE_40 = [
    "#e6194B", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
    "#f032e6", "#bfef45", "#fabed4", "#469990", "#dcbeff", "#9A6324", "#fffac8",
    "#800000", "#aaffc3", "#808000", "#ffd8b1", "#000075", "#a9a9a9", "#ffffff",
    "#000000", "#e6beff", "#808080", "#fabebe", "#008080", "#e6194b", "#3cb44b",
    "#ffe119", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45",
    "#fabed4", "#469990", "#dcbeff", "#9A6324", "#fffac8",
]


def _cluster_color_map(clusters: list[str]) -> dict[str, str]:
    cats = sorted(set(clusters))
    return {c: _PALETTE_40[i % len(_PALETTE_40)] for i, c in enumerate(cats)}


class ClusterExplorer:
    """Interactive Panel dashboard for cluster exploration and annotation.

    Parameters
    ----------
    adata : AnnData
        AnnData with adata.obs["cluster"] set (from run_hierarchical or run_leiden).
        Must have X_centroid / Y_centroid in adata.obs (pixel coordinates).
    output_dir : str
        Where phenotype_per_cell.csv and adata_clustering.h5ad will be saved.
    cluster_key : str
        Column in adata.obs with cluster labels (default: "cluster").
    phenotype_key : str
        Column in adata.obs where phenotype names are written (default: "phenotype").
    spatial_x_col : str
        Column in adata.obs with X pixel coordinates.
    spatial_y_col : str
        Column in adata.obs with Y pixel coordinates (note: Y axis is flipped for
        image-space display, i.e. origin top-left).
    imageid_col : str
        Column in adata.obs identifying each ROI/image (used to filter by ROI).
    has_umap : bool
        If True, renders a UMAP panel (requires adata.obsm["X_umap"]).
    """

    def __init__(
        self,
        adata: AnnData,
        output_dir: str,
        cluster_key: str = "cluster",
        phenotype_key: str = "phenotype",
        spatial_x_col: str = "X_centroid",
        spatial_y_col: str = "Y_centroid",
        imageid_col: str = "ImageID",
        has_umap: bool = False,
    ):
        if not _PANEL_AVAILABLE:
            raise ImportError("Install panel, hvplot, holoviews, bokeh first.")

        self.adata = adata.copy()
        self.output_dir = output_dir
        self.cluster_key = cluster_key
        self.phenotype_key = phenotype_key
        self.spatial_x_col = spatial_x_col
        self.spatial_y_col = spatial_y_col
        self.imageid_col = imageid_col
        self.has_umap = has_umap and ("X_umap" in adata.obsm)

        # Build working dataframe (obs + expression)
        self._build_df()
        self._color_map = _cluster_color_map(self.df[cluster_key].tolist())
        self._selected_clusters: list[str] = []
        self._name_mapping: dict[str, str] = {}

        # Heatmap data
        self._heatmap_df = cluster_heatmap_df(self.adata, cluster_key=self.cluster_key)

        # Widgets
        self._build_widgets()

    # ── Data preparation ──────────────────────────────────────────────────────

    def _build_df(self):
        """Merge adata.obs with expression matrix into a flat DataFrame."""
        X = np.asarray(self.adata.X, dtype=float)
        expr_df = pd.DataFrame(X, index=self.adata.obs_names, columns=self.adata.var_names)
        self.df = self.adata.obs.copy()
        for col in self.adata.var_names:
            self.df[col] = expr_df[col].values
        # Flip Y for image space (origin top-left, Y axis down)
        if self.spatial_y_col in self.df.columns:
            self.df["_Y_display"] = self.df[self.spatial_y_col] * -1
        else:
            self.df["_Y_display"] = 0
        if self.spatial_x_col not in self.df.columns:
            self.df[self.spatial_x_col] = 0

    # ── Widgets ───────────────────────────────────────────────────────────────

    def _build_widgets(self):
        clusters_sorted = sorted(self.df[self.cluster_key].unique().tolist())
        rois_sorted = ["ALL"] + sorted(self.df[self.imageid_col].unique().tolist())

        self.w_cluster_select = pn.widgets.MultiSelect(
            name="Select clusters",
            options=clusters_sorted,
            size=min(15, len(clusters_sorted)),
            width=200,
        )
        self.w_phenotype_name = pn.widgets.TextInput(
            name="Phenotype name",
            placeholder="e.g. Macrophages(CD68+)",
            width=200,
        )
        self.w_btn_assign = pn.widgets.Button(
            name="Assign name", button_type="primary", width=200
        )
        self.w_btn_merge = pn.widgets.Button(
            name="Merge → first selected", button_type="warning", width=200
        )
        self.w_btn_save = pn.widgets.Button(
            name="Save phenotypes", button_type="success", width=200
        )
        self.w_roi_select = pn.widgets.Select(
            name="ROI (spatial view)", options=rois_sorted, value="ALL", width=200
        )
        self.w_dot_size = pn.widgets.IntSlider(
            name="Dot size", start=1, end=20, value=4, width=200
        )
        self.w_status = pn.pane.Markdown("_Ready._", width=400)
        self.w_name_table = pn.pane.DataFrame(
            pd.DataFrame(columns=["Cluster", "Phenotype"]),
            width=400,
        )

        # Wire callbacks
        self.w_btn_assign.on_click(self._on_assign)
        self.w_btn_merge.on_click(self._on_merge)
        self.w_btn_save.on_click(self._on_save)
        self.w_cluster_select.param.watch(self._on_cluster_select, "value")

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _on_cluster_select(self, event):
        self._selected_clusters = list(event.new)
        self._refresh_plots()

    def _on_assign(self, event):
        name = self.w_phenotype_name.value.strip()
        if not name or not self._selected_clusters:
            self.w_status.object = "_Select at least one cluster and enter a name._"
            return
        for c in self._selected_clusters:
            self._name_mapping[c] = name
        self.w_status.object = f"Assigned **{name}** to: {', '.join(self._selected_clusters)}"
        self._refresh_name_table()

    def _on_merge(self, event):
        if len(self._selected_clusters) < 2:
            self.w_status.object = "_Select at least 2 clusters to merge._"
            return
        target = self._selected_clusters[0]
        merge_map = {c: target for c in self._selected_clusters[1:]}
        merge_clusters(self.adata, merge_map, cluster_key=self.cluster_key)
        self._build_df()
        self._heatmap_df = cluster_heatmap_df(self.adata, cluster_key=self.cluster_key)
        self._color_map = _cluster_color_map(self.df[self.cluster_key].tolist())
        # Update widget options
        clusters_sorted = sorted(self.df[self.cluster_key].unique().tolist())
        self.w_cluster_select.options = clusters_sorted
        self._selected_clusters = [target]
        self.w_status.object = f"Merged {list(merge_map.keys())} → **{target}**"
        self._refresh_plots()

    def _on_save(self, event):
        if self._name_mapping:
            assign_phenotype_names(
                self.adata,
                name_mapping=self._name_mapping,
                cluster_key=self.cluster_key,
                phenotype_key=self.phenotype_key,
            )
            # Propagate phenotype to self.df too
            self.df[self.phenotype_key] = (
                self.df[self.cluster_key].astype(str).map(
                    lambda x: self._name_mapping.get(x, x)
                )
            )
        else:
            # No names assigned yet — use cluster labels as phenotype
            self.adata.obs[self.phenotype_key] = self.adata.obs[self.cluster_key].astype(str)
        csv_path = save_phenotypes(
            self.adata,
            output_dir=self.output_dir,
            phenotype_key=self.phenotype_key,
            cluster_key=self.cluster_key,
        )
        self.w_status.object = f"Saved to **{csv_path}**"

    # ── Plot builders ─────────────────────────────────────────────────────────

    def _heatmap_plot(self):
        """Clustered heatmap: rows=clusters, cols=markers, color=median expression."""
        df = self._heatmap_df.reset_index()
        df_melt = df.melt(id_vars=self.cluster_key, var_name="Marker", value_name="Median expression")

        # Highlight selected clusters
        highlight = self._selected_clusters
        df_melt["_selected"] = df_melt[self.cluster_key].isin(highlight)

        hm = df_melt.hvplot.heatmap(
            x="Marker",
            y=self.cluster_key,
            C="Median expression",
            colormap="RdBu_r",
            clim=(df_melt["Median expression"].min(), df_melt["Median expression"].max()),
            width=550,
            height=max(300, len(self._heatmap_df) * 22),
            title="Marker expression per cluster (median arcsinh+zscore)",
            xrotation=45,
        ).opts(
            opts.HeatMap(tools=["tap", "hover"], toolbar="above")
        )
        return hm

    def _spatial_plot(self):
        """Scatter of cell positions colored by cluster, filtered by selected ROI."""
        roi = self.w_roi_select.value
        df_plot = self.df if roi == "ALL" else self.df[self.df[self.imageid_col] == roi]

        # Highlight selected clusters vs rest
        if self._selected_clusters:
            df_plot = df_plot.copy()
            df_plot["_alpha"] = df_plot[self.cluster_key].isin(
                self._selected_clusters
            ).map({True: 1.0, False: 0.15})
        else:
            df_plot = df_plot.copy()
            df_plot["_alpha"] = 1.0

        color_vals = df_plot[self.cluster_key].map(self._color_map)
        dot_size = self.w_dot_size.value

        scatter = df_plot.hvplot.scatter(
            x=self.spatial_x_col,
            y="_Y_display",
            color=color_vals.tolist(),
            size=dot_size,
            alpha=df_plot["_alpha"].tolist(),
            hover_cols=[self.cluster_key, self.imageid_col],
            width=550,
            height=500,
            title=f"Spatial: {roi}",
        ).opts(
            opts.Scatter(
                tools=["tap", "box_select", "lasso_select", "hover"],
                toolbar="above",
            )
        )
        return scatter

    def _umap_plot(self):
        """UMAP scatter colored by cluster (Leiden only)."""
        if not self.has_umap:
            return pn.pane.Markdown("_UMAP not available (hierarchical clustering)._")

        umap_coords = self.adata.obsm["X_umap"]
        df_umap = self.df.copy()
        df_umap["UMAP1"] = umap_coords[:, 0]
        df_umap["UMAP2"] = umap_coords[:, 1]

        if self._selected_clusters:
            df_umap["_alpha"] = df_umap[self.cluster_key].isin(
                self._selected_clusters
            ).map({True: 1.0, False: 0.10})
        else:
            df_umap["_alpha"] = 0.7

        color_vals = df_umap[self.cluster_key].map(self._color_map)

        return df_umap.hvplot.scatter(
            x="UMAP1", y="UMAP2",
            color=color_vals.tolist(),
            alpha=df_umap["_alpha"].tolist(),
            size=4,
            hover_cols=[self.cluster_key],
            width=500, height=400,
            title="UMAP colored by cluster",
        ).opts(opts.Scatter(tools=["tap", "box_select", "lasso_select", "hover"]))

    def _refresh_plots(self):
        """Trigger reactive update of the main panels."""
        self._heatmap_pane.object = self._heatmap_plot()
        self._spatial_pane.object = self._spatial_plot()
        if self.has_umap:
            self._umap_pane.object = self._umap_plot()

    def _refresh_name_table(self):
        df = pd.DataFrame(
            list(self._name_mapping.items()), columns=["Cluster", "Phenotype"]
        ).sort_values("Cluster")
        self.w_name_table.object = df

    # ── Layout ────────────────────────────────────────────────────────────────

    def _build_layout(self) -> pn.viewable.Viewable:
        # Reactive panes (updated on interaction)
        self._heatmap_pane = pn.pane.HoloViews(self._heatmap_plot(), width=570)
        self._spatial_pane = pn.pane.HoloViews(self._spatial_plot(), width=570)

        top_row = pn.Row(self._heatmap_pane, self._spatial_pane)

        if self.has_umap:
            self._umap_pane = pn.pane.HoloViews(self._umap_plot(), width=520)
            mid_row = pn.Row(self._umap_pane)
        else:
            mid_row = pn.Row()

        # Controls sidebar
        controls = pn.Column(
            pn.pane.Markdown("### Cluster annotation"),
            self.w_roi_select,
            self.w_dot_size,
            pn.layout.Divider(),
            self.w_cluster_select,
            self.w_phenotype_name,
            self.w_btn_assign,
            self.w_btn_merge,
            pn.layout.Divider(),
            self.w_btn_save,
            pn.layout.Divider(),
            pn.pane.Markdown("**Current assignments:**"),
            self.w_name_table,
            pn.layout.Divider(),
            self.w_status,
            width=240,
        )

        # Wire ROI and dot size to refresh spatial
        self.w_roi_select.param.watch(lambda e: self._refresh_plots(), "value")
        self.w_dot_size.param.watch(lambda e: self._refresh_plots(), "value")

        layout = pn.Row(
            controls,
            pn.Column(top_row, mid_row),
        )
        return pn.template.FastListTemplate(
            title="Cluster Explorer — MACSima Spatial Pipeline",
            main=[layout],
            accent="#2b5797",
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def show(self, port: int = 5007):
        """Launch the dashboard in a browser tab.

        Parameters
        ----------
        port : int
            Port for Panel server (default 5007). Access at http://localhost:{port}
        """
        layout = self._build_layout()
        pn.serve(layout, port=port, show=True)

    def notebook(self):
        """Return the layout for display inside a Jupyter notebook."""
        return self._build_layout()