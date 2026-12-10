"""Every figure. Gene page (as Figures, drawn into a new figure or, for the PDF report, a page's subfigure): spatial
anatomy (pha_plots), bulk PCA, per-sample stripe plots with DESeq, and the overlap of the module sets with the gene's
modules outlined. Modules page (as SVG bytes): overlap between two module sets, and a module's spatial and snRNA-seq
scores and enriched terms. Dataset summary: UMAP and PCA of millions of nuclei / spots, rasterised with numpy.
Figure options (colormaps, tissues, panels hidden for too few samples) live here too."""
import io
import math
import textwrap

import matplotlib

matplotlib.use('Agg')  # pha_plots imports pyplot; never pick a GUI backend on a server

import numpy as np
import pandas as pd
import pha_plots
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, PowerNorm, hsv_to_rgb, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.stats import pearsonr, ttest_ind

CMAP = 'viridis'
# Sequential colormaps offered for counts (matplotlib's perceptually uniform + sequential sets).
CMAPS = ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'Greys', 'Purples', 'Blues', 'Greens',
         'Oranges', 'Reds', 'YlOrBr', 'YlOrRd', 'OrRd', 'PuRd', 'RdPu', 'BuPu', 'GnBu', 'PuBu', 'YlGnBu',
         'PuBuGn', 'BuGn', 'YlGn', 'hot', 'afmhot', 'copper', 'bone', 'pink']
FC_CMAP, FC_NORM = 'RdBu_r', Normalize(-1, 1)
BF_SIG = 3  # regions with a Bayes factor above this are starred
DE_PADJ = 0.05  # DESeq results bold below this
STAR = {'size': 12, 'path_effects': [withStroke(linewidth=2, foreground='white')]}  # visible on any fill

COLORS = {'Control': '#c0c0c0', 'OND': '#add8e6', 'ALS': '#fed976', 'ALSci': '#e2191c',
          'All': '#7f7f7f'}  # All: every diagnosis together (sample metadata, combined)
TABLE_X = [0.2, 0.6, 0.95]  # right edges of the n, log2FC and padj columns beside the stripes
SECTION_SHADE = '#f0f0f0'  # every other cell type's band on the cell subtype figure
SECTION_LINE = {'color': '#555555', 'lw': 1.5}  # between cell types, and their brackets in the key
# Bulk RNA-seq: DESeq tissues and the groups compared within them (both against controls)
BULK_TISSUES = ['Cerebellum', 'Frontal Cortex', 'Motor Cortex', 'Spinal Cord']
BULK_GROUPS = ['Control', 'OND', 'ALS']
# snRNA-seq pseudobulk: tissues offered (same names as spatial `Tissue`) and groups; DESeq is ALS against controls
SN_TISSUES = {'Cortex_Frontal_BA44': 'Frontal BA44', 'Cortex_Frontal_BA46': 'Frontal BA46',
              'Cortex_Frontal_BA9': 'Frontal BA9', 'Cortex_Motor': 'Motor cortex', 'Spinal_Cord': 'Spinal cord',
              'Hippocampus': 'Hippocampus'}
SN_GROUPS = ['Control', 'ALS', 'ALSci']
SN_OMIT = {'AST HEATSHOCK', 'MIG HEATSHOCK'}  # cell subtypes left out of every figure (user choice)
# Subtypes drawn first within their cell type, in this order (user choice); the rest follow alphabetically
SN_SUBTYPE_ORDER = ['AST HOMEOSTATIC', 'AST REACTIVE', 'AST GM SPINAL', 'AST WM SPINAL']
SN_LAST = ['Low-Quality', 'Doublet']  # QC classes of nuclei (only in the library metadata): after the cell types
# snRNA-seq heatmap panels, left to right: (title, group); ALSci has no DESeq, so no panel
SN_HEATMAP_PANELS = [('Control: mean log2(CPM + 1)', 'Control'), ('ALS log2FC: DESeq', 'ALS')]

FRONTAL = ['Layer_1', 'Layer_2', 'Layer_3', 'Layer_4', 'Layer_5', 'Layer_6', 'White_matter']
MOTOR = ['Layer_1', 'Layer_2', 'Layer_3', 'Layer_5', 'Layer_6', 'White_matter']
SPINAL = ['Dors_Edge', 'Lat_Edge', 'Vent_Edge', 'Dors_Med_White', 'Med_Lat_White', 'Vent_Lat_White',
          'Vent_Med_White', 'Dors_Horn', 'Vent_Horn', 'Med_Grey', 'Cent_Can']
# Rows: (tissue in spatial means, tissue in Bayes factors, title, drawing, regions)
TISSUES = [
    ('Cortex_Frontal_BA44', 'Cortex_Frontal_BA44', 'Frontal BA44', pha_plots.draw_frontal_cortex, FRONTAL),
    ('Cortex_Frontal_BA46', 'Cortex_Frontal_BA46', 'Frontal BA46', pha_plots.draw_frontal_cortex, FRONTAL),
    ('Cortex_Frontal_BA9', None, 'Frontal BA9', pha_plots.draw_frontal_cortex, FRONTAL),
    ('Cortex_Motor', 'Cortex_Motor_BA4', 'Motor', pha_plots.draw_motor_cortex, MOTOR),
    ('Spinal_Cord', 'Spinal_Cord_Lumbar', 'Spinal cord', pha_plots.draw_spinal_cord, SPINAL),
]
# Columns: (title, diagnosis, what is drawn)
COLUMNS = [('Control', 'Control', 'mean'), ('ALS', 'ALS', 'mean'), ('ALS log2FC', 'ALS', 'l2fc'),
           ('ALSci', 'ALSci', 'mean'), ('ALSci log2FC', 'ALSci', 'l2fc')]
# (tissue, diagnosis) panels left blank: BA9 is controls only; Motor and Spinal have too few ALSci samples
HIDDEN = {('Cortex_Frontal_BA9', 'ALS'), ('Cortex_Frontal_BA9', 'ALSci'),
          ('Cortex_Motor', 'ALSci'), ('Spinal_Cord', 'ALSci')}

# Sample metadata (QC) figures: column -> (axis label, given the unit's 'one' and 'many' names; log scale)
METADATA_METRICS = {'n_counts': ('mean counts per {one}', True), 'n_spots': ('{many}', True),
                    'proportion': ("proportion of the {whole}'s {many}", True),
                    'mt_fraction': ('mean mitochondrial fraction', False)}
METADATA_METRIC_NAMES = {'n_counts': 'Mean counts per spot / nucleus', 'n_spots': 'Spots / nuclei',
                         'proportion': 'Proportion of the array / library', 'mt_fraction': 'Mitochondrial fraction'}
# Donor figures: trait column -> (column title, axis label); then a column comparing SEXES
DONOR_TRAITS = {'age': ('Age', 'age at death (years)'), 'pmi': ('PMI', 'post-mortem interval (hours)')}
SEXES = ['F', 'M']
DONOR_ROW = 1.8  # inches per region or cell type
NOTE_BOX = {'fc': 'white', 'alpha': 0.7, 'lw': 0, 'pad': 1}  # statistics stay legible over dots
# Spatial rows in this order (outside in, as SPINAL, for the simple spinal regions); others (hippocampus) after
METADATA_REGIONS = [*FRONTAL, *SPINAL, 'Edge', 'White_Matter', 'Gray_Matter', 'Central_Canal']
METADATA_HIDE = {'Pia', 'Meninges'}  # spatial regions left out of the figures (user choice; still in proportions)
# (tissue, cell type) left out of the snRNA-seq figures, subtypes too (user choice; still in proportions)
METADATA_SN_HIDE = {('Spinal_Cord', 'Inhibitory neuron')}
# cell subtype -> the only tissues it is drawn in (user choice; a few stray nuclei elsewhere, still in proportions)
METADATA_SN_ONLY = {'GC': {'Hippocampus'}}
# Dots split into a stripe per diagnosis, or all together (one stripe per row, COLORS['All']); first is the default
METADATA_GROUPS = {'diagnosis': 'By diagnosis', 'combined': 'Combined'}
METADATA_STRIPE, METADATA_ROW = 0.17, 0.4  # inches per stripe (subtype figures have up to ~120), and at least per row
METADATA_DOTS = {'s': 15, 'alpha': 0.8, 'edgecolors': 'grey', 'linewidths': 0.3}
# What a spatial / snRNA-seq row counts, for axis labels: one, many, and what holds them
SPOTS = {'one': 'spot', 'many': 'spots', 'whole': 'array'}
NUCLEI = {'one': 'nucleus', 'many': 'nuclei', 'whole': 'library'}

# Marker dot plots, every donor pooled. The spatial data pools the frontal areas: tissue offered (SN_TISSUES) ->
# the spatial tissue drawn
MARKER_SPATIAL = {'Cortex_Frontal_BA44': 'Frontal_Cortex', 'Cortex_Frontal_BA46': 'Frontal_Cortex',
                  'Cortex_Frontal_BA9': 'Frontal_Cortex', 'Cortex_Motor': 'Motor_Cortex',
                  'Spinal_Cord': 'Spinal_Cord', 'Hippocampus': 'Hippocampus'}
MARKER_NORM = Normalize(0, 2)  # colour range of mean expression in every dot plot (user choice); above: top colour
MARKER_GENES = 100  # most genes in one plot
MARKER_CELL = 0.3  # inches per gene and per row
MARKER_DOT = 180  # dot area (pt²) at a fraction of 1: a little narrower than a cell
# Dot sizes in the legend; dots grow from 0 to the last, larger fractions get the largest dot. Spatial: 0-50% of spots
# (user choice: spots hold several cells, so most genes are found in far more spots than nuclei)
MARKER_FRACTIONS = [0.25, 0.5, 0.75, 1]
MARKER_SPATIAL_FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5]

# Spatial module classes (sets), each an independent clustering of one tissue's spots -> label.
# LSC: lumbar spinal cord, MTC: motor cortex, FTC: frontal cortex.
MODULE_CLASSES = {
    'Barretto_LSC_Spatial_Module': 'Barretto LSC', 'Barretto_MTC_Spatial_Module': 'Barretto MTC',
    'Petrescu_FTC_Spatial_Module': 'Petrescu FTC', 'Sloan_FTC_Spatial_Module': 'Sloan FTC',
}
# Module score figures: spatial rows as in TISSUES (hippocampus is scored, but pha_plots has no drawing of it);
# snRNA-seq tissues as SN_TISSUES less hippocampus (user choice, for now)
MODULE_TISSUES = [(t, t, title, draw, regions) for t, _, title, draw, regions in TISSUES]
MODULE_SN_TISSUES = [t for t in SN_TISSUES if t != 'Hippocampus']
# snRNA-seq heatmap panels, left to right: (title, diagnosis, what is drawn)
MODULE_SN_PANELS = [('Control: mean score', 'Control', 'mean'), ('ALS log2FC', 'ALS', 'l2fc'),
                    ('ALSci log2FC', 'ALSci', 'l2fc')]
PADJ = 0.05  # module score tests starred below this
OVERLAP_CMAP = 'Blues'  # white at zero, as most pairs of modules share no genes
MINE = COLORS['ALSci']  # outlines the gene's own modules
# g:Profiler sources in the module enrichment table, GO first; 'all' ranks the terms of all but NOT_IN_ALL together
ENRICHMENT_SOURCES = {
    'all': 'All sources',
    'GO:BP': 'GO biological process', 'GO:MF': 'GO molecular function', 'GO:CC': 'GO cellular component',
    'REAC': 'Reactome', 'KEGG': 'KEGG', 'WP': 'WikiPathways', 'CORUM': 'CORUM complexes',
    'HP': 'Human Phenotype Ontology', 'HPA': 'Human Protein Atlas', 'TF': 'TRANSFAC motifs', 'MIRNA': 'miRTarBase'}
SOURCE_COLORS = dict(zip(list(ENRICHMENT_SOURCES)[1:], matplotlib.colormaps['Set3'].colors))
# Left out of 'all' (user choice): their many large terms with extreme p would fill every page
NOT_IN_ALL = ['TF', 'MIRNA', 'HPA']
# Largest term offered, in genes (0: any). Root terms are dropped at build (build.GENERIC_TERMS); a cap
# further favours specific terms over broad ones such as regulation of transcription.
TERM_SIZES = {0: 'Any', 2000: '2000', 1000: '1000', 500: '500', 200: '200'}
TERM_SIZE = 0
N_TERMS = [10, 20, 30, 50, 100]  # terms per page of the enrichment figure
ENRICHMENT_TERMS = 20

# Dataset summary: UMAP and PCA of every nucleus / spot (store.PROJECTIONS), or of one cell type's nuclei, coloured
# by one of these (with one cell type, 'type' colours its subtypes)
PROJECTION_COLORINGS = {'type': 'Cell type / region', 'tissue': 'Tissue', 'donor': 'Donor'}
PROJECTION_CELL_TYPES = 'All Cell Types'  # the cell type select's first choice: store.ALL
PROJECTION_PIXELS = 800  # each panel's image, square: about 2x its width on screen, so single points stay fine
# Below this many points, each is drawn wider than a pixel (up to 3), so small cell types do not look faint
PROJECTION_FEW = 200_000
PROJECTION_CELL_TYPE_DOT = 3  # one cell type in its own projection: dots this many times wider (user choice)
PROJECTION_MAX_DOT = 6  # pixels: spinal neurons' dots no wider than endothelial cells' (user choice)
# Fixed layout in inches, so panels are the same size in every figure whatever the legend: square panels, the
# margins around them (left, between, before the legend, bottom, top) and the legend's width
PROJECTION_PANEL = 4.4
PROJECTION_MARGINS = {'left': 0.45, 'between': 0.45, 'legend': 0.3, 'bottom': 0.4, 'top': 0.45}
PROJECTION_LEGEND = 3.2
PROJECTION_LEGEND_ROWS = 20  # past this, another legend column
# Cell type and region colours (user's); regions in legend order: cortex, hippocampus, spinal cord (build pools
# the spinal regions into the four broad ones)
CELL_TYPE_COLORS = {'Astrocyte': '#efa295', 'Endothelial': '#c0b57b', 'Excitatory neuron': '#aa8dbe',
                    'Inhibitory neuron': '#6d6d6e', 'Microglia': '#c88aaf', 'Oligodendrocyte': '#eff0c7',
                    'Oligodendrocyte Progenitor Cell': '#fed37e', 'Spinal neuron': '#C436C7'}
REGION_COLORS = {'Meninges': '#E6D47E', 'Pia': '#C9C091', 'Layer_1': '#00ffff', 'Layer_2': '#6495ed',
                 'Layer_3': '#40e0d0', 'Layer_4': '#0080bf', 'Layer_5': '#00aaaa', 'Layer_6': '#00d594',
                 'White_matter': '#d1d1ed', 'CA4': '#AD0000', 'CA_Pyramidal': '#ED5A5A', 'CA_Radiatum': '#996363',
                 'CA_SLM': '#822424', 'DG_Granular': '#5C6487', 'DG_Molecular': '#444DAD', 'Edge': '#00BD29',
                 'Gray_matter': '#556666', 'Central_Canal': '#AD4492'}
TISSUE_COLORS = dict(zip(SN_TISSUES, matplotlib.colormaps['tab10'].colors))
OTHER_COLOR = '#808080'  # a cell type or region with no colour above


def shown(tissue, dx):
    return (tissue, dx) not in HIDDEN


def anatomy_axes(ax):
    """Fit a pha_plots drawing, without axes."""
    ax.set(xlim=(-0.15, 1.05), ylim=(-0.05, 1.05), aspect='equal')
    ax.axis('off')


def spatial_figure(means, bf, samples, cmap=CMAP, fig=None):
    """Mean expression and Splotch log2FC per region: tissues down, diagnoses across.

    * marks regions with a Bayes factor above BF_SIG on the log2FC panels; N under counts is tissues per panel.
    """
    val = {(r.tissue, r.diagnosis, r.region): r.value for r in means.itertuples()}
    fc = {(r.tissue, r.diagnosis, r.region): r.l2fc for r in bf.itertuples()}
    sig = {(r.tissue, r.diagnosis, r.region) for r in bf.itertuples() if r.bf > BF_SIG}
    n = {(r.tissue, r.diagnosis): r.n for r in samples.itertuples()}
    return anatomy_grid(TISSUES, val, fc, sig, n, cmap, 'mean log2(CPM + 1)', 'log2FC (Splotch)', fig)


def anatomy_grid(rows, val, fc, sig, n, cmap, counts_label, fc_label, fig=None):
    """Figure of anatomy drawings, tissues down and COLUMNS across: val on the counts panels (N under each from n),
    fc on the log2FC panels with * where in sig. Panels in HIDDEN stay blank.

    rows: (tissue, tissue naming fc and sig, title, drawing, regions); val, fc, sig keyed (tissue, diagnosis, region).
    """
    counts = Normalize(0, np.nanmax([0.1, *(val.get((t, dx, r), np.nan) for t, _, _, _, regions in rows
                                            for _, dx, _ in COLUMNS if shown(t, dx) for r in regions)]))
    fig = fig or Figure(figsize=(1.5 * len(COLUMNS) + 2, 1.5 * len(rows)), layout='constrained')
    axes = fig.subplots(len(rows), len(COLUMNS), squeeze=False)
    for row, (tissue, fc_tissue, title, draw, regions) in zip(axes, rows):
        for ax, (_, dx, kind) in zip(row, COLUMNS):
            anatomy_axes(ax)
            if not shown(tissue, dx):
                continue
            data, key, cm, norm = (val, tissue, cmap, counts) if kind == 'mean' else (fc, fc_tissue, FC_CMAP, FC_NORM)
            v = [data.get((key, dx, r), np.nan) for r in regions]
            s = [kind == 'l2fc' and (key, dx, r) in sig for r in regions]
            if draw is pha_plots.draw_spinal_cord:  # takes dicts keyed by region
                v, s = dict(zip(regions, v)), dict(zip(regions, s))
            draw(ax, v, cm, norm.vmin, norm.vmax, is_sig=s, sig_annotation_kwargs=STAR)
            if kind == 'mean':
                ax.text(0.5, 0, f'N={n.get((tissue, dx), 0)}', ha='center', va='top', fontsize=8,
                        transform=ax.transAxes)
        row[0].text(-0.08, 0.5, title, rotation=90, ha='center', va='center', transform=row[0].transAxes)
    for ax, (title, _, _) in zip(axes[0], COLUMNS):
        ax.set_title(title, fontsize=10)
    fig.colorbar(ScalarMappable(counts, cmap), ax=axes, shrink=0.4, label=counts_label)
    fig.colorbar(ScalarMappable(FC_NORM, FC_CMAP), ax=axes, shrink=0.4, extend='both', label=fc_label)
    return fig


def pca_figure(bulk, variance, cmap=CMAP, fig=None):
    """PC1 against PC2 for every bulk sample: coloured by tissue (left) and the gene's log2(CPM + 1) (right).

    Samples outside the DESeq tissues (e.g. temporal cortex, CSF) are drawn grey, underneath.
    """
    fig = fig or Figure(figsize=(10, 4.5), layout='constrained')
    by_tissue, by_gene = fig.subplots(1, 2, sharex=True, sharey=True)
    d = bulk[bulk.tissue.isna()]
    by_tissue.scatter(d.pc1, d.pc2, color='lightgrey', s=6, linewidths=0, rasterized=True, label='Other')
    for color, tissue in zip(matplotlib.colormaps['tab10'].colors, BULK_TISSUES):
        d = bulk[bulk.tissue == tissue]
        by_tissue.scatter(d.pc1, d.pc2, color=color, s=6, linewidths=0, rasterized=True, label=tissue)
    by_tissue.legend(fontsize=8, markerscale=2)
    d = bulk.sort_values('value')  # highest expression drawn on top
    dots = by_gene.scatter(d.pc1, d.pc2, c=d.value, cmap=cmap, s=6, linewidths=0, rasterized=True)
    for ax, title in [(by_tissue, 'Tissue'), (by_gene, 'Expression')]:
        ax.set(title=title, xlabel=f'PC1 ({variance[0]:.0%})', ylabel=f'PC2 ({variance[1]:.0%})', xticks=[], yticks=[])
    fig.colorbar(dots, ax=by_gene, shrink=0.6, label='log2(CPM + 1)')
    return fig


def bulk_figure(bulk, de, fig=None):
    """Bulk samples per tissue and group, with DESeq ALS and OND against controls."""
    return stripes_figure(bulk, 'tissue', BULK_TISSUES, BULK_GROUPS, {(r.tissue, r.grp): r for r in de.itertuples()},
                          fig=fig)


def sn_figure(sn, de, tissue, fig=None):
    """One tissue's pseudobulk samples per cell (sub)type and group, with DESeq ALS against controls.

    Groups with no samples here, or hidden in the spatial figure for too few subjects, are left out.
    """
    d = sn[(sn.tissue == tissue) & ~sn.cell.isin(SN_OMIT)]
    rows = sn_rows(d)
    groups = [g for g in SN_GROUPS if shown(tissue, g) and (d.grp == g).any()]
    stats = {(r.grp, 'ALS'): r for r in de[de.tissue == tissue].itertuples()}
    # few samples: bigger, opaque, outlined dots so the pale group colours stay visible
    return stripes_figure(d, 'cell', rows, groups, stats, sn_sections(d, rows), fig=fig,
                          dots={'s': 16, 'alpha': 1, 'edgecolors': 'grey', 'linewidths': 0.4})


def sn_rows(sn):
    """Cell types, or subtypes grouped by cell type (SN_SUBTYPE_ORDER first, then alphabetically); SN_LAST last."""
    cell_type = sn.drop_duplicates('cell').set_index('cell').cell_type
    rank = {c: i for i, c in enumerate(SN_SUBTYPE_ORDER)}
    last = {t: i + 1 for i, t in enumerate(SN_LAST)}
    return sorted(cell_type.index, key=lambda c: (last.get(cell_type[c], 0), cell_type[c], rank.get(c, len(rank)), c))


def sn_sections(sn, rows):
    """The cell types of subtype rows, as runs; None for cell type rows."""
    if (sn.cell == sn.cell_type).all():
        return None
    cell_type = sn.drop_duplicates('cell').set_index('cell').cell_type
    return runs([cell_type[r] for r in rows])


def sn_heatmap_figure(sn, de, cmap=CMAP, fig=None):
    """Box heatmap of pseudobulk expression in every tissue, laid out as module_sn_svg: cell (sub)types down, a
    column per tissue; control mean log2(CPM + 1), then DESeq log2FC of ALS against controls (* padj < DE_PADJ).
    Subtypes are grouped by cell type as in the stripe plots. Blank boxes: not in that tissue."""
    sn = sn[~sn.cell.isin(SN_OMIT)]
    mean = sn[sn.grp == 'Control'].groupby(['tissue', 'cell']).value.mean().to_dict()
    fc = {(r.tissue, r.grp): r.l2fc for r in de.itertuples() if pd.notna(r.l2fc)}
    sig = {(r.tissue, r.grp) for r in de.itertuples() if r.padj < DE_PADJ}
    n = sn.groupby(['tissue', 'grp', 'cell']).size().groupby(level=[0, 1]).max().to_dict()  # subjects
    cols = {'Control': [t for t in SN_TISSUES if (t, 'Control') in n],
            'ALS': [t for t in SN_TISSUES if shown(t, 'ALS') and any(k[0] == t for k in fc)]}
    panels = [(head, dx) for head, dx in SN_HEATMAP_PANELS if cols[dx]]
    rows = sn_rows(sn)
    sections = sn_sections(sn, rows)
    counts = Normalize(0, max([0.1, *mean.values()]))

    widths = [len(cols[dx]) for _, dx in panels]
    fig = fig or Figure(figsize=(0.45 * sum(widths) + 1.5 * bool(sections) + 4, 0.22 * len(rows) + 2.2),
                        layout='constrained')
    axes = fig.subplots(1, bool(sections) + len(panels), sharey=True, squeeze=False,
                        width_ratios=[3] * bool(sections) + widths)[0]
    key, axes = axes[:bool(sections)], axes[bool(sections):]
    for ax, (head, dx) in zip(axes, panels):
        if dx == 'Control':
            box_panel(ax, head, cols[dx], rows, lambda t, cell: mean.get((t, cell)), cmap, counts, n, dx)
        else:
            box_panel(ax, head, cols[dx], rows, lambda t, cell: fc.get((t, cell)), FC_CMAP, FC_NORM, n, dx,
                      starred=lambda t, cell: (t, cell) in sig)
    axes[0].set_yticks(range(len(rows)), rows, fontsize=8)
    axes[0].tick_params(axis='y', labelleft=True)  # sharey shows labels on the first axes only: the key
    if sections:
        section_key(key[0], axes, sections, shade=False)  # shading would read as a value in blank boxes
    fig.colorbar(ScalarMappable(counts, cmap), ax=axes, shrink=0.6, label='mean log2(CPM + 1) (control)')
    fig.colorbar(ScalarMappable(FC_NORM, FC_CMAP), ax=axes, shrink=0.6, extend='both', label='log2FC (DESeq)')
    return fig


def box_panel(ax, title, tissues, rows, value, cmap, norm, n, dx, starred=lambda tissue, row: False):
    """One panel of a box heatmap: a column per tissue (labelled with its N, n[tissue, dx]) and a row per row, each
    box coloured by value(tissue, row) (no box where None), * where starred(tissue, row)."""
    colors = matplotlib.colormaps[cmap]
    for x, tissue in enumerate(tissues):
        for y, row in enumerate(rows):
            v = value(tissue, row)
            if v is None:
                continue
            ax.add_patch(Rectangle((x - 0.45, y - 0.45), 0.9, 0.9, color=colors(norm(v))))
            if starred(tissue, row):
                ax.text(x, y, '*', ha='center', va='center', **STAR)
    ax.set_xticks(range(len(tissues)), [f'{SN_TISSUES[t]} (N={n[t, dx]})' for t in tissues], rotation=90, fontsize=8)
    ax.set_title(title.replace(': ', '\n'), fontsize=9)
    ax.set(xlim=(-0.5, len(tissues) - 0.5), ylim=(len(rows) - 0.5, -0.5))
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def runs(labels):
    """(label, first index, last index) of each run of equal labels."""
    out = []
    for i, label in enumerate(labels):
        if out and out[-1][0] == label:
            out[-1][2] = i
        else:
            out.append([label, i, i])
    return [tuple(r) for r in out]


def stripes_figure(d, by, rows, groups, stats, sections=None, dots=None, fig=None, xmax=None):
    """Each sample's CPM as jittered dots: a band per row (d[by]) with a stripe per group and its median,
    and beside each stripe its n and DESeq log2FC / padj (bold: padj < DE_PADJ).

    d has 'value' = log2(CPM + 1) and 'grp'; stats maps (row, group) to a DESeq row; sections, if given, are
    (name, first row, last row) of the rows' groups (cell types), named beside the row labels and shaded in turn.
    """
    widths = [0.45, 3, 1] if sections else [3, 1]
    fig = fig or Figure(figsize=(8 + 1.2 * bool(sections), 1.5 + 0.25 * len(rows) * len(groups)),
                        layout='constrained')
    *key, ax, table = fig.subplots(1, len(widths), sharey=True, width_ratios=widths)
    for (row, grp), (y, n) in stripes(ax, d, by, 2 ** d.value - 1, rows, groups, dots).items():
        r = stats.get((row, grp))
        cells = [n, f'{r.l2fc:.2f}' if r else '', f'{r.padj:.2g}' if r else '']
        sig = r and r.padj < DE_PADJ
        for k, (x, cell) in enumerate(zip(TABLE_X, cells)):
            table.text(x, y, cell, ha='right', va='center', fontsize=8, weight='bold' if k and sig else 'normal')
    for x, head in zip(TABLE_X, ['n', 'log2FC', 'padj']):
        table.text(x, -0.65, head, ha='right', va='center', fontsize=8, weight='bold')
    ax.set(yticks=range(len(rows)), yticklabels=rows, xlabel='CPM', xlim=(0, xmax),
           ylim=(len(rows) - 0.5, -0.8))  # inverted: first row, and first group in each, on top
    ax.tick_params(axis='y', length=0, labelleft=True)  # sharey shows labels on the first axes only: the key
    if sections:
        section_key(key[0], [ax, table], sections)
    ax.spines[['top', 'right']].set_visible(False)
    table.set_xlim(0, 1)
    table.axis('off')
    group_legend(fig, groups)
    return fig


def stripes(ax, d, by, values, rows, groups, dots=None, label=True):
    """values (aligned with d) as jittered dots: a band per row (d[by]) holding a stripe per group (d.grp), each with
    its median; first row, and first group in each, on top. Returns {(row, group): (stripe's y, dots)}."""
    rng = np.random.default_rng(0)  # same jitter on every draw
    height = 0.8 / max(len(groups), 1)  # an empty tissue still draws (empty) axes
    out = {}
    for i, row in enumerate(rows):
        for j, grp in enumerate(groups):
            v = values[(d[by] == row) & (d.grp == grp)].to_numpy()
            y = i + (j - (len(groups) - 1) / 2) * height
            ax.scatter(v, y + rng.uniform(-0.35, 0.35, len(v)) * height, color=COLORS[grp], rasterized=True,
                       label=grp if label and i == 0 else None,
                       **{'s': 5, 'alpha': 0.5, 'linewidths': 0, **(dots or {})})
            if len(v):
                ax.vlines(np.median(v), y - 0.4 * height, y + 0.4 * height, color='black', lw=1.5)
            out[row, grp] = y, len(v)
    return out


def group_legend(fig, groups, loc='outside upper center'):
    if groups:
        legend = fig.legend(loc=loc, ncols=len(groups), frameon=False)
        for h in legend.legend_handles:  # legible whatever the size and alpha of the dots
            h.set_sizes([40])
            h.set_alpha(1)


def spatial_metadata_figure(d, tissue, groups='diagnosis', fig=None):
    """QC of one tissue's spatial arrays: a dot per array and region (metadata_figure), regions down."""
    d = drawn_regions(d, tissue)
    return metadata_figure(d, 'region', region_rows(d), None, SPOTS, groups, fig)


def drawn_regions(d, tissue):
    """d's rows of a tissue, less the regions METADATA_HIDE leaves out of every figure."""
    return d[(d.tissue == tissue) & ~d.region.isin(METADATA_HIDE)]


def region_rows(d):
    """d's regions in METADATA_REGIONS order, others (hippocampus) after, alphabetically."""
    rank = {r: i for i, r in enumerate(METADATA_REGIONS)}
    return sorted(set(d.region), key=lambda r: (rank.get(r, len(rank)), r))


def sn_metadata_figure(d, tissue, groups='diagnosis', fig=None):
    """QC of one tissue's snRNA-seq libraries: a dot per library and cell type, or subtype (grouped by cell type, as
    in sn_figure)."""
    d = drawn_cells(d, tissue)
    rows = sn_rows(d)
    return metadata_figure(d, 'cell', rows, sn_sections(d, rows), NUCLEI, groups, fig)


def drawn_cells(d, tissue):
    """d's rows of a tissue, less the cell types and subtypes the sample metadata and marker figures leave out:
    SN_OMIT, the tissue's METADATA_SN_HIDE and subtypes METADATA_SN_ONLY keeps to other tissues."""
    hidden_types = {cell_type for t, cell_type in METADATA_SN_HIDE if t == tissue}
    elsewhere = {c for c, tissues in METADATA_SN_ONLY.items() if tissue not in tissues}
    return d[(d.tissue == tissue) & ~d.cell.isin(SN_OMIT | elsewhere) & ~d.cell_type.isin(hidden_types)]


def metadata_figure(d, by, rows, sections, unit, groups='diagnosis', fig=None):
    """Sample QC as jittered dots: a panel per METADATA_METRICS, sharing a band per row (d[by]) with a stripe per
    diagnosis, or one for all (groups='combined'), each with its median and n beside; sections as in stripes_figure.
    unit names a spot or nucleus and the array or library in the axis labels ('one', 'many', 'whole')."""
    split = groups == 'diagnosis'
    if not split:
        d = d.assign(grp='All')
    groups = [g for g in SN_GROUPS if (d.grp == g).any()] if split else ['All']
    widths = [0.45] * bool(sections) + [2] * len(METADATA_METRICS) + [0.25]
    row = max(METADATA_STRIPE * len(groups), METADATA_ROW)
    fig = fig or Figure(figsize=(11 + 1.2 * bool(sections), 1.5 + row * len(rows)), layout='constrained')
    axes = fig.subplots(1, len(widths), sharey=True, width_ratios=widths)
    key, axes, table = axes[:bool(sections)], axes[bool(sections):-1], axes[-1]
    for k, (ax, (col, (label, log))) in enumerate(zip(axes, METADATA_METRICS.items())):
        ys = stripes(ax, d, by, d[col], rows, groups, METADATA_DOTS, label=k == 0)
        if log and len(d):
            ax.set_xscale('log')
        else:
            ax.set_xlim(left=0)
        ax.set_xlabel(label.format(**unit))
        ax.tick_params(axis='y', length=0)
        ax.spines[['top', 'right']].set_visible(False)
    for y, n in ys.values():
        table.text(0.9, y, n, ha='right', va='center', fontsize=8)
    table.text(0.9, -0.65, 'n', ha='right', va='center', fontsize=8, weight='bold')
    axes[0].set(yticks=range(len(rows)), yticklabels=rows, ylim=(len(rows) - 0.5, -0.8))
    axes[0].tick_params(axis='y', labelleft=True)  # sharey shows labels on the first axes only: the key
    if sections:
        section_key(key[0], [*axes, table], sections)
    table.set_xlim(0, 1)
    table.axis('off')
    if split:
        group_legend(fig, groups)
    return fig


def spatial_donor_figure(d, tissue, metric, groups='diagnosis', fig=None):
    """One QC metric of a tissue's spatial arrays against donor traits (donor_figure), a row per region."""
    d = drawn_regions(d, tissue)
    return donor_figure(d, 'region', region_rows(d), metric, SPOTS, groups, fig)


def sn_donor_figure(d, tissue, metric, groups='diagnosis', fig=None):
    """One QC metric of a tissue's snRNA-seq libraries against donor traits (donor_figure), a row per cell type."""
    d = drawn_cells(d, tissue)
    return donor_figure(d, 'cell', sn_rows(d), metric, NUCLEI, groups, fig)


def donor_figure(d, by, rows, metric, unit, groups='diagnosis', fig=None):
    """A QC metric against each DONOR_TRAITS (least-squares line, Pearson r) and between SEXES (medians, Welch's
    t-test): a row per row of d[by], a dot per donor (their mean over arrays or libraries). Log-scaled metrics are
    fitted and tested on the log scale, as drawn. Dots coloured by diagnosis unless groups='combined'."""
    label, log = METADATA_METRICS[metric]
    label = label.format(**unit)
    v = (d.groupby([by, 'subject'], as_index=False)
         .agg(value=(metric, 'mean'), grp=('grp', 'first'), sex=('sex', 'first'),
              **{t: (t, 'first') for t in DONOR_TRAITS}))
    v = v[v.value > 0] if log else v  # no log of 0 (e.g. a cell type absent from a library)
    v = v.assign(y=np.log10(v.value) if log else v.value)
    split = groups == 'diagnosis'
    if not split:
        v = v.assign(grp='All')
    groups = [g for g in SN_GROUPS if (v.grp == g).any()] if split else ['All']
    rng = np.random.default_rng(0)
    fig = fig or Figure(figsize=(9, 1.2 + DONOR_ROW * max(len(rows), 1)), layout='constrained')
    axes = fig.subplots(max(len(rows), 1), len(DONOR_TRAITS) + 1, squeeze=False, sharex='col', sharey='row')
    for i, (row, row_axes) in enumerate(zip(rows, axes)):
        w = v[v[by] == row]
        for ax, trait in zip(row_axes, DONOR_TRAITS):
            ok = w[w[trait].notna()]
            for g in groups:
                o = ok[ok.grp == g]
                ax.scatter(o[trait], o.value, color=COLORS[g], label=g if i == 0 and trait == 'age' else None,
                           **METADATA_DOTS)
            note = f'n = {len(ok)}'
            if len(ok) >= 3 and np.ptp(ok[trait]) > 0 and np.ptp(ok.y) > 0:
                r, p = pearsonr(ok[trait], ok.y)
                xs = np.array([ok[trait].min(), ok[trait].max()])
                ys = np.polyval(np.polyfit(ok[trait], ok.y, 1), xs)
                ax.plot(xs, 10 ** ys if log else ys, color='black', lw=1)
                note = f'r = {r:.2f}, p = {p:.2g}\n{note}'
            ax.text(0.02, 0.98, note, transform=ax.transAxes, va='top', fontsize=7, bbox=NOTE_BOX)
        ax = row_axes[-1]
        for x, sex in enumerate(SEXES):
            o = w[w.sex == sex]
            ax.scatter(x + rng.uniform(-0.25, 0.25, len(o)), o.value, color=o.grp.map(COLORS), **METADATA_DOTS)
            if len(o):
                ax.hlines(np.median(o.value), x - 0.3, x + 0.3, color='black', lw=1.5)
        a, b = (w.y[w.sex == sex] for sex in SEXES)
        note = ', '.join(f'{sex} n = {len(n)}' for sex, n in zip(SEXES, (a, b)))
        if len(a) >= 2 and len(b) >= 2 and np.ptp(w.y) > 0:
            note += f'\np = {ttest_ind(a, b, equal_var=False).pvalue:.2g}'
        ax.text(0.02, 0.98, note, transform=ax.transAxes, va='top', fontsize=7, bbox=NOTE_BOX)
        row_axes[0].set_ylabel(textwrap.fill(row, 20), fontsize=9, weight='bold')
        if log:  # often less than a decade: label 1, 2, 5 x 10^n in plain numbers, not every minor tick
            ax = row_axes[0]
            ax.set_yscale('log')
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
            ax.yaxis.set_minor_formatter(NullFormatter())
        for ax in row_axes:
            ax.tick_params(labelsize=7)
            ax.spines[['top', 'right']].set_visible(False)
    for ax, title in zip(axes[0], [t for t, _ in DONOR_TRAITS.values()] + ['Sex']):
        ax.set_title(title, fontsize=10)
    for ax, (_, xlabel) in zip(axes[-1], DONOR_TRAITS.values()):
        ax.set_xlabel(xlabel, fontsize=8)
    axes[-1, -1].set(xticks=range(len(SEXES)), xticklabels=SEXES, xlim=(-0.6, len(SEXES) - 0.4))
    fig.suptitle(label, fontsize=10)
    if split:
        group_legend(fig, groups, 'outside lower center')  # the metric is named on top
    return fig


def section_key(key, axes, sections, shade=True):
    """Each section's name, bracketing its rows, in the key axes; a line between sections across axes and, if shade,
    every other section shaded."""
    for k, (name, first, last) in enumerate(sections):
        for ax in axes:
            if shade and k % 2 == 0:
                ax.axhspan(first - 0.5, last + 0.5, color=SECTION_SHADE, lw=0, zorder=0)
            if k:  # over heatmap boxes, which would hide it in their gaps; dots never reach a row's edge
                ax.axhline(first - 0.5, zorder=2.5, **SECTION_LINE)
        key.plot([1, 1], [first - 0.4, last + 0.4], solid_capstyle='butt', **SECTION_LINE)
        key.text(0.9, (first + last) / 2, textwrap.fill(name, 16), ha='right', va='center', fontsize=8,
                 weight='bold', linespacing=1)
    key.set_xlim(0, 1)
    key.axis('off')


def marker_plot(name, d, tissue):
    """What the marker dot plot `name` (one of store.DOTS) of a tissue draws, as dot_figure's arguments: its rows of
    d, the column naming them, their order, sections, unit, title and legend fractions. Spatial: the regions of the
    tissue's spatial data (MARKER_SPATIAL). snRNA-seq: cell types, or subtypes grouped by cell type as in sn_figure;
    hidden ones left out as on the metadata page."""
    if name == 'spatial':
        spatial = MARKER_SPATIAL[tissue]
        d = drawn_regions(d, spatial)
        title = 'Frontal cortex (BA44, BA46 and BA9 pooled)' if spatial == 'Frontal_Cortex' else SN_TISSUES[tissue]
        return {'d': d, 'by': 'region', 'rows': region_rows(d), 'sections': None, 'unit': 'spots', 'title': title,
                'fractions': MARKER_SPATIAL_FRACTIONS}
    d = drawn_cells(d, tissue)
    rows = sn_rows(d)
    return {'d': d, 'by': 'cell', 'rows': rows, 'sections': sn_sections(d, rows), 'unit': 'nuclei',
            'title': SN_TISSUES[tissue], 'fractions': MARKER_FRACTIONS}


def marker_figure(name, d, tissue, genes, cmap=CMAP, fig=None):
    """The marker dot plot `name` of genes ({gene: symbol}) in a tissue: marker_plot drawn by dot_figure."""
    return dot_figure(**marker_plot(name, d, tissue), genes=genes, cmap=cmap, fig=fig)


def dot_size(rows, cols, sections, cell=MARKER_CELL, below=False):
    """(width, height) in inches of a dot plot with cells about `cell` inches square: room besides for the row
    names, cells per row and the legends (on the right, or below)."""
    return cell * cols + 1.2 * bool(sections) + (3 if below else 4.5), cell * rows + (2.8 if below else 2.5)


def dot_figure(d, by, rows, sections, genes, cmap, unit, title, fractions, fig=None, cell=MARKER_CELL, below=False):
    """Genes ({gene: symbol}) across in order, rows (of d[by]) down: dot area grows with the fraction of cells
    (spots) with any counts up to the last of `fractions` (the legend's sizes), colour is the mean expression on
    MARKER_NORM. Cells per row on the right; sections as in stripes_figure. `cell` inches a cell, the legends on
    the right or (below) under the plot, as on a page too narrow for them beside it."""
    cols = list(genes)
    table = lambda col: d.pivot(index=by, columns='gene', values=col).reindex(index=rows, columns=cols)
    mean, fraction = table('mean'), table('fraction').fillna(0)
    top, dot = fractions[-1], MARKER_DOT * (cell / MARKER_CELL) ** 2
    symbols = list(genes.values())
    labels = [f'{s} ({g})' if symbols.count(s) > 1 else s for g, s in genes.items()]

    fig = fig or Figure(figsize=dot_size(len(rows), len(cols), sections, cell, below), layout='constrained')
    axes = fig.subplots(1, 1 + bool(sections), sharey=True, squeeze=False,
                        width_ratios=[1.2] * bool(sections) + [cell * len(cols)])[0]
    key, ax = axes[:-1], axes[-1]
    y, x = np.indices(mean.shape)
    ax.scatter(x.ravel(), y.ravel(), s=np.minimum(fraction.to_numpy().ravel() / top, 1) * dot,
               c=mean.to_numpy().ravel(), cmap=cmap, norm=MARKER_NORM, edgecolors='grey', linewidths=0.3)
    ax.set_xticks(range(len(cols)), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    ax.tick_params(length=0, labelleft=True)  # sharey shows labels on the first axes only: the key
    ax.set(xlim=(-0.5, len(cols) - 0.5), ylim=(max(len(rows), 1) - 0.5, -0.5))
    ax.spines[:].set_visible(False)
    n = d.drop_duplicates(by).set_index(by).n.reindex(rows)
    right = ax.secondary_yaxis('right')
    right.set_yticks(range(len(rows)), [f'{v:,.0f}' for v in n], fontsize=7)
    right.tick_params(length=0)
    right.spines[:].set_visible(False)
    right.set_ylabel(unit, fontsize=8)
    if sections:
        section_key(key[0], [ax], sections, shade=False)
    fig.suptitle(title, fontsize=10)
    sizes = [Line2D([], [], ls='', marker='o', ms=np.sqrt(f / top * dot), mfc=COLORS['All'], mec='grey', mew=0.3)
             for f in fractions]
    labels = [f'{f:.0%}' for f in fractions]
    if top < 1:
        labels[-1] = '≥ ' + labels[-1]
    if below:
        fig.colorbar(ScalarMappable(MARKER_NORM, cmap), ax=axes, location='bottom', shrink=0.4, aspect=30,
                     extend='max', label='mean expression')
        fig.legend(sizes, labels, loc='outside lower center', ncols=len(fractions), frameon=False, fontsize=7,
                   title=f'{unit} with any counts', title_fontsize=7)
    else:
        fig.colorbar(ScalarMappable(MARKER_NORM, cmap), ax=axes, shrink=min(1, 4 / len(rows)) if rows else 1,
                     extend='max', label='mean expression')
        fig.legend(sizes, labels, loc='outside right upper', frameon=False, fontsize=7,
                   title=f'{unit} with\nany counts', title_fontsize=7, labelspacing=1.2)
    return fig


def jaccard(modules):
    """Jaccard index between every two modules (rows and columns: (cls, module)), in the order of an
    average-linkage clustering of the rows, so modules sharing genes sit at matching places in every class."""
    member = pd.crosstab(modules.gene, [modules.cls, modules.module])
    shared = member.T @ member
    n = np.diag(shared)
    j = shared / (n[:, None] + n[None] - shared)
    order = leaves_list(linkage(j.to_numpy(), 'average', optimal_ordering=True))
    return j.iloc[order, order]


def module_overlap_figure(modules, mine, fig=None):
    """Jaccard index between the modules of every two classes, a heatmap per pair (lower triangle).

    modules: (gene, cls, module) of every class; mine: {cls: module} of this gene, outlined.
    """
    j = jaccard(modules)
    classes = [c for c in MODULE_CLASSES if c in j.index]
    order = {c: [m for cc, m in j.index if cc == c] for c in classes}
    rows, cols = classes[1:], classes[:-1]
    norm = PowerNorm(0.5, 0, 1)  # square root: overlaps of 0.1-0.3 still matter

    fig = fig or Figure(figsize=(9, 9), layout='constrained')
    axes = fig.subplots(len(rows), len(cols), squeeze=False, width_ratios=[len(order[c]) for c in cols],
                        height_ratios=[len(order[c]) for c in rows])
    for i, (row, rc) in enumerate(zip(axes, rows)):
        for k, (ax, cc) in enumerate(zip(row, cols)):
            if k > i:
                ax.axis('off')
                continue
            ax.imshow(j.xs(rc).xs(cc, axis=1), OVERLAP_CMAP, norm, aspect='auto', interpolation='nearest')
            ax.set(xticks=[], yticks=[])
            if k == 0:
                ax.set_yticks(range(len(order[rc])), order[rc], fontsize=6)
                ax.set_ylabel(MODULE_CLASSES[rc])
            if i == len(rows) - 1:
                ax.set_xticks(range(len(order[cc])), order[cc], fontsize=6, rotation=90)
                ax.set_xlabel(MODULE_CLASSES[cc])
            ax.tick_params(length=0)
            for labels, c in [(ax.get_yticklabels(), rc), (ax.get_xticklabels(), cc)]:
                for label in labels:
                    if label.get_text() == str(mine.get(c)):
                        label.set(color=MINE, weight='bold')
            if rc in mine:
                y = order[rc].index(mine[rc])
                ax.add_patch(Rectangle((-0.5, y - 0.5), len(order[cc]), 1, fill=False, ec=MINE, lw=1, clip_on=False))
            if cc in mine:
                x = order[cc].index(mine[cc])
                ax.add_patch(Rectangle((x - 0.5, -0.5), 1, len(order[rc]), fill=False, ec=MINE, lw=1, clip_on=False))
    key = axes[0, -1]  # empty upper right corner
    fig.colorbar(ScalarMappable(norm, OVERLAP_CMAP), cax=key.inset_axes([0.05, 0.75, 0.9, 0.08]),
                 orientation='horizontal', label='Jaccard index', ticks=[0, 0.05, 0.2, 0.5, 1])
    if mine:
        key.text(0.05, 0.4, 'Outlined: modules\nholding this gene', color=MINE, va='top', transform=key.transAxes)
    return fig


def pair_jaccard(modules, rows, cols):
    """Jaccard index between the modules of two classes (rows x cols). Rows are ordered by average-linkage
    clustering, and each column follows its best matching row, so matching modules fall on the diagonal."""
    member = pd.crosstab(modules.gene, [modules.cls, modules.module])
    a, b = member[rows], member[cols]
    shared = a.T @ b
    j = shared / (a.sum().to_numpy()[:, None] + b.sum().to_numpy()[None] - shared)
    rank = leaves_list(linkage(j.to_numpy(), 'average', optimal_ordering=True)) if len(j) > 1 else [0]
    j = j.iloc[rank]
    best = np.where(j.max() > 0, j.to_numpy().argmax(0), len(j))  # columns sharing nothing go last
    return j.iloc[:, np.lexsort((-j.max().to_numpy(), best))]


def module_pair_svg(modules, rows, cols):
    """Heatmap of the Jaccard index between the modules of two classes, values of 0.1 and above written in."""
    j = pair_jaccard(modules, rows, cols)
    sizes = modules.groupby(['cls', 'module']).size()
    norm = PowerNorm(0.5, 0, 1)  # as module_overlap_figure
    fig = Figure(figsize=(1.7 + 0.2 * j.shape[1], 1.0 + 0.19 * len(j)), layout='constrained')
    ax = fig.subplots()
    image = ax.imshow(j, OVERLAP_CMAP, norm, aspect='auto', interpolation='nearest')
    for (y, x), v in np.ndenumerate(j.to_numpy()):
        if v >= 0.1:
            ax.text(x, y, f'{v:.2f}'.removeprefix('0'), ha='center', va='center', fontsize=6,
                    color='white' if norm(v) > 0.6 else 'black')
    ax.set_yticks(range(len(j)), [f'{m} ({sizes[rows, m]})' for m in j.index], fontsize=7)
    ax.set_xticks(range(j.shape[1]), [f'{m} ({sizes[cols, m]})' for m in j.columns], fontsize=7, rotation=90)
    ax.set(ylabel=f'{MODULE_CLASSES[rows]} module (genes)', xlabel=f'{MODULE_CLASSES[cols]} module (genes)')
    ax.tick_params(length=0)
    fig.colorbar(image, ax=ax, shrink=0.5, label='Jaccard index', ticks=[0, 0.05, 0.2, 0.5, 1])
    return svg(fig)


def score_dicts(stats):
    """Mean score, log2FC and significant (padj < PADJ) units keyed (tissue, diagnosis, unit), and N subjects
    keyed (tissue, diagnosis), from a module's stats (tissue, unit, diagnosis, n, mean, l2fc, padj)."""
    val = {(r.tissue, r.diagnosis, r.unit): r.mean for r in stats.itertuples()}
    fc = {(r.tissue, r.diagnosis, r.unit): r.l2fc for r in stats.itertuples() if pd.notna(r.l2fc)}
    sig = {(r.tissue, r.diagnosis, r.unit) for r in stats.itertuples() if r.padj < PADJ}
    n = stats.groupby(['tissue', 'diagnosis']).n.max().to_dict()  # subjects; a few lack some regions or cell types
    return val, fc, sig, n


def module_spatial_scores_svg(stats, title, cmap=CMAP):
    """A module's mean score per region and log2FC of ALS and ALSci against controls, laid out as spatial_figure;
    * marks padj < PADJ (Welch's t-test, BH)."""
    present = set(stats.tissue)
    fig = anatomy_grid([r for r in MODULE_TISSUES if r[0] in present], *score_dicts(stats), cmap,
                       'mean module score', 'log2FC vs control')
    fig.suptitle(title, fontsize=10)
    return svg(fig)


def module_sn_svg(stats, title, cmap=CMAP):
    """Box heatmap of a module's snRNA-seq scores, cell types down: control mean scores, then log2FC of ALS, then of
    ALSci against controls (MODULE_SN_PANELS), a column per tissue with data that HIDDEN does not hide;
    * marks padj < PADJ. Blank boxes: cell type not scored."""
    val, fc, sig, n = score_dicts(stats)
    cols = {dx: [t for t in MODULE_SN_TISSUES if shown(t, dx) and (t, dx) in n] for _, dx, _ in MODULE_SN_PANELS}
    panels = [p for p in MODULE_SN_PANELS if cols[p[1]]]
    cells = sorted(stats[stats.tissue.isin(MODULE_SN_TISSUES)].unit.unique())
    controls = [v for (t, dx, _), v in val.items() if dx == 'Control' and t in MODULE_SN_TISSUES]
    counts = Normalize(0, max([0.1, *controls]))

    fig = Figure(figsize=(0.45 * sum(len(cols[dx]) for _, dx, _ in panels) + 4, 0.3 * len(cells) + 2.4),
                 layout='constrained')
    axes = fig.subplots(1, max(len(panels), 1), sharey=True, squeeze=False,
                        width_ratios=[len(cols[dx]) for _, dx, _ in panels] or None)[0]
    for ax, (head, dx, kind) in zip(axes, panels):
        if kind == 'mean':
            box_panel(ax, head, cols[dx], cells, lambda t, cell: val.get((t, dx, cell)), cmap, counts, n, dx)
        else:
            box_panel(ax, head, cols[dx], cells, lambda t, cell: fc.get((t, dx, cell)), FC_CMAP, FC_NORM, n, dx,
                      starred=lambda t, cell: (t, dx, cell) in sig)
    axes[0].set_yticks(range(len(cells)), cells, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.colorbar(ScalarMappable(counts, cmap), ax=axes, shrink=0.6, label='mean module score (control)')
    fig.colorbar(ScalarMappable(FC_NORM, FC_CMAP), ax=axes, shrink=0.6, extend='both', label='log2FC vs control')
    return svg(fig)


def enrichment_svg(terms, title):
    """Bars of -log10 adjusted p for a page of a module's terms (most significant on top), coloured by source and
    annotated with genes in both module and term / genes in the term."""
    fig = Figure(figsize=(9, 1.2 + 0.25 * max(len(terms), 4)), layout='constrained')
    ax = fig.subplots()
    fig.suptitle(title, fontsize=10)  # across the figure: long titles would overflow the bars' axes
    if terms.empty:
        ax.text(0.5, 0.5, 'No significant terms', ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
        return svg(fig)
    score = -np.log10(terms.p_value.clip(lower=1e-300))
    ax.barh(range(len(terms)), score, color=terms.source.map(SOURCE_COLORS), edgecolor='grey', linewidth=0.5)
    for y, (x, t) in enumerate(zip(score, terms.itertuples())):
        ax.text(x, y, f' {t.intersection_size}/{t.term_size}', va='center', fontsize=7)
    names = [f'{n[:57]}...' if len(n) > 60 else n for n in terms.name]
    ax.set_yticks(range(len(terms)), [f'{n} [{t}]' for n, t in zip(names, terms.term)], fontsize=8)
    ax.set(xlabel='-log10(adjusted p)', ylim=(len(terms) - 0.5, -0.5), xlim=(0, score.max() * 1.15))
    ax.tick_params(axis='y', length=0)
    ax.spines[['top', 'right']].set_visible(False)
    sources = [s for s in SOURCE_COLORS if s in set(terms.source)]
    if len(sources) > 1:
        fig.legend([Rectangle((0, 0), 1, 1, fc=SOURCE_COLORS[s], ec='grey', lw=0.5) for s in sources], sources,
                   loc='outside right upper', fontsize=7, title='Source', title_fontsize=7, frameon=False)
    return svg(fig)


def projection_figure(xy, codes, labels, variance, color, cell_type=None, fig=None):
    """UMAP (left) and PC1 against PC2 (right) of the points (xy: UMAP 1, UMAP 2, PC1, PC2), coloured by cell type
    or region, subtype, tissue or donor (codes into labels); a legend of the groups present, but for donors, who are
    too many to name. With cell_type (the points are its nuclei, in its own projection), its name goes before each
    panel's and the dots are PROJECTION_CELL_TYPE_DOT times wider (at most PROJECTION_MAX_DOT)."""
    m = PROJECTION_MARGINS
    width = m['left'] + 2 * PROJECTION_PANEL + m['between'] + m['legend'] + PROJECTION_LEGEND
    height = m['bottom'] + PROJECTION_PANEL + m['top']
    fig = fig or Figure(figsize=(width, height))
    palette, legend = projection_palette(labels, np.bincount(codes, minlength=len(labels)) > 0, color)
    dot = int(np.clip(np.sqrt(PROJECTION_FEW / max(len(codes), 1)), 1, 3))  # wider when there are few points
    dot = min(dot * (PROJECTION_CELL_TYPE_DOT if cell_type else 1), PROJECTION_MAX_DOT)
    for i, name in enumerate(['UMAP', 'PCA']):
        left = m['left'] + i * (PROJECTION_PANEL + m['between'])
        ax = fig.add_axes([left / width, m['bottom'] / height, PROJECTION_PANEL / width, PROJECTION_PANEL / height])
        image, extent = raster(np.asarray(xy[:, 2 * i:2 * i + 2]), palette[codes], PROJECTION_PIXELS, dot)
        ax.imshow(image, extent=extent, interpolation='none', aspect='auto')
        ax.margins(0.02)
        x, y = ('UMAP 1', 'UMAP 2') if i == 0 else (f'PC1 ({variance[0]:.0%})', f'PC2 ({variance[1]:.0%})')
        ax.set(title=f'{cell_type}: {name}' if cell_type else name, xlabel=x, ylabel=y, xticks=[], yticks=[])
    if legend:
        size = matplotlib.rcParams['axes.labelsize']  # as the axis labels
        handles = [Line2D([], [], ls='', marker='o', ms=8, mfc=c, mec='grey', mew=0.3) for c in legend.values()]
        fig.legend(handles, list(legend), loc='center left', frameon=False, fontsize=size,
                   ncols=math.ceil(len(legend) / PROJECTION_LEGEND_ROWS),
                   bbox_to_anchor=((width - PROJECTION_LEGEND) / width, (m['bottom'] + PROJECTION_PANEL / 2) / height))
    return fig


def projection_palette(labels, present, color):
    """Each code's colour (codes x RGB, uint8) and the legend {name: colour} of the labels present, or None for
    donors, whose colours are spread around the hue circle (golden-ratio steps, so neighbours in the list differ)
    at three lightnesses. Subtypes take tab10 (tab20 past 10) in the order of the subtype figures."""
    if color == 'donor':
        n = np.arange(len(labels))
        hsv = np.stack([n * 0.618034 % 1, np.where(n % 2, 0.55, 0.85), np.array([0.95, 0.75, 0.55])[n % 3]], axis=1)
        return (hsv_to_rgb(hsv) * 255).astype(np.uint8), None
    here = [label for label, is_here in zip(labels, present) if is_here]
    if color == 'tissue':
        names = {t: name for t, name in SN_TISSUES.items() if t in here}
        known = TISSUE_COLORS
    elif color == 'subtype':
        rank = {c: i for i, c in enumerate(SN_SUBTYPE_ORDER)}
        names = {c: c for c in sorted(here, key=lambda c: (rank.get(c, len(rank)), c))}
        known = dict(zip(names, matplotlib.colormaps['tab10' if len(names) <= 10 else 'tab20'].colors))
    else:  # cell types or regions, in their colour table's order
        known = CELL_TYPE_COLORS | REGION_COLORS
        names = {label: label.replace('_', ' ') for label in sorted(here, key=[*known, *here].index)}
    colors = [known.get(label, OTHER_COLOR) for label in labels]
    rgb = (np.array([to_rgb(c) for c in colors]).reshape(-1, 3) * 255).round().astype(np.uint8)
    return rgb, {name: colors[labels.index(label)] for label, name in names.items()}


def raster(xy, rgb, size, dot=1):
    """Points (n x 2) as a size x size RGBA image over their extent, for imshow, each a disc dot pixels wide: each
    pixel takes the colour (n x 3) of the last point on it, as a scatter plot would, but in a fraction of the time
    for millions of points."""
    x, y = (np.ascontiguousarray(xy[:, k]) for k in (0, 1))  # reductions over a strided (n, 2) array are slow
    lo, top = np.array([x.min(), y.min()]), np.array([x.max(), y.max()])
    span = np.where(top > lo, top - lo, 1)  # one point (or a line): an extent all the same
    i, j = (((v - low) / s * (size - dot)).astype(np.int64) for v, low, s in zip((x, y), lo, span))
    corner = (size - dot - j) * size + i  # image row 0 is the top
    c = (dot - 1) / 2
    disc = [dy * size + dx for dy in range(dot) for dx in range(dot)
            if (dy - c) ** 2 + (dx - c) ** 2 <= (dot / 2) ** 2]  # pixel offsets of a dot from its corner
    last = np.full(size * size, -1)
    np.maximum.at(last, np.concatenate([corner + d for d in disc]), np.tile(np.arange(len(corner)), len(disc)))
    image = np.zeros((size * size, 4), np.uint8)  # transparent where no point falls
    hit = last >= 0
    image[hit, :3], image[hit, 3] = rgb[last[hit]], 255
    hi = lo + span
    return image.reshape(size, size, 4), (lo[0], hi[0], lo[1], hi[1])


def svg(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='svg', dpi=150)  # dpi only affects rasterized dots
    return buf.getvalue()
