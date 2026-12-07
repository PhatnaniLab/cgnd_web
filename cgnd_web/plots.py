"""Every figure, as SVG bytes. Gene page: spatial anatomy (pha_plots), bulk PCA, per-sample stripe plots with DESeq,
and the gene's spatial modules. Modules page: overlap between two module sets, and a module's spatial and snRNA-seq
scores and enriched terms. Figure options (colormaps, tissues, panels hidden for too few samples) live here too."""
import io

import matplotlib

matplotlib.use('Agg')  # pha_plots imports pyplot; never pick a GUI backend on a server

import numpy as np
import pandas as pd
import pha_plots
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, PowerNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke
from scipy.cluster.hierarchy import leaves_list, linkage

CMAP = 'viridis'
# Sequential colormaps offered for counts (matplotlib's perceptually uniform + sequential sets).
CMAPS = ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'Greys', 'Purples', 'Blues', 'Greens',
         'Oranges', 'Reds', 'YlOrBr', 'YlOrRd', 'OrRd', 'PuRd', 'RdPu', 'BuPu', 'GnBu', 'PuBu', 'YlGnBu',
         'PuBuGn', 'BuGn', 'YlGn', 'hot', 'afmhot', 'copper', 'bone', 'pink']
FC_CMAP, FC_NORM = 'RdBu_r', Normalize(-1, 1)
BF_SIG = 3  # regions with a Bayes factor above this are starred
DE_PADJ = 0.05  # DESeq results bold below this
STAR = {'size': 12, 'path_effects': [withStroke(linewidth=2, foreground='white')]}  # visible on any fill

COLORS = {'Control': '#c0c0c0', 'OND': '#add8e6', 'ALS': '#fed976', 'ALSci': '#e2191c'}
TABLE_X = [0.2, 0.6, 0.95]  # right edges of the n, log2FC and padj columns beside the stripes
# Bulk RNA-seq: DESeq tissues and the groups compared within them (both against controls)
BULK_TISSUES = ['Cerebellum', 'Frontal Cortex', 'Motor Cortex', 'Spinal Cord']
BULK_GROUPS = ['Control', 'OND', 'ALS']
# snRNA-seq pseudobulk: tissues offered (same names as spatial `Tissue`) and groups; DESeq is ALS against controls
SN_TISSUES = {'Cortex_Frontal_BA44': 'Frontal BA44', 'Cortex_Frontal_BA46': 'Frontal BA46',
              'Cortex_Frontal_BA9': 'Frontal BA9', 'Cortex_Motor': 'Motor cortex', 'Spinal_Cord': 'Spinal cord',
              'Hippocampus': 'Hippocampus'}
SN_GROUPS = ['Control', 'ALS', 'ALSci']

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

# Spatial module classes, each an independent clustering of one tissue's spots:
# class -> (label, tissues its profile averages, drawing, regions). LSC: lumbar spinal cord, MTC: motor cortex,
# FTC: frontal cortex, whose profiles average the three frontal areas.
FRONTAL_AREAS = ['Cortex_Frontal_BA44', 'Cortex_Frontal_BA46', 'Cortex_Frontal_BA9']
MODULE_CLASSES = {
    'Barretto_LSC_Spatial_Module': ('Barretto LSC', ['Spinal_Cord'], pha_plots.draw_spinal_cord, SPINAL),
    'Barretto_MTC_Spatial_Module': ('Barretto MTC', ['Cortex_Motor'], pha_plots.draw_motor_cortex, MOTOR),
    'Petrescu_FTC_Spatial_Module': ('Petrescu FTC', FRONTAL_AREAS, pha_plots.draw_frontal_cortex, FRONTAL),
    'Sloan_FTC_Spatial_Module': ('Sloan FTC', FRONTAL_AREAS, pha_plots.draw_frontal_cortex, FRONTAL),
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


def shown(tissue, dx):
    return (tissue, dx) not in HIDDEN


def anatomy_axes(ax):
    """Fit a pha_plots drawing, without axes."""
    ax.set(xlim=(-0.15, 1.05), ylim=(-0.05, 1.05), aspect='equal')
    ax.axis('off')


def spatial_svg(means, bf, samples, cmap=CMAP):
    """SVG of mean expression and Splotch log2FC per region: tissues down, diagnoses across.

    * marks regions with a Bayes factor above BF_SIG on the log2FC panels; N under counts is tissues per panel.
    """
    val = {(r.tissue, r.diagnosis, r.region): r.value for r in means.itertuples()}
    fc = {(r.tissue, r.diagnosis, r.region): r.l2fc for r in bf.itertuples()}
    sig = {(r.tissue, r.diagnosis, r.region) for r in bf.itertuples() if r.bf > BF_SIG}
    n = {(r.tissue, r.diagnosis): r.n for r in samples.itertuples()}
    return svg(anatomy_grid(TISSUES, val, fc, sig, n, cmap, 'mean log2(CPM + 1)', 'log2FC (Splotch)'))


def anatomy_grid(rows, val, fc, sig, n, cmap, counts_label, fc_label):
    """Figure of anatomy drawings, tissues down and COLUMNS across: val on the counts panels (N under each from n),
    fc on the log2FC panels with * where in sig. Panels in HIDDEN stay blank.

    rows: (tissue, tissue naming fc and sig, title, drawing, regions); val, fc, sig keyed (tissue, diagnosis, region).
    """
    counts = Normalize(0, np.nanmax([0.1, *(val.get((t, dx, r), np.nan) for t, _, _, _, regions in rows
                                            for _, dx, _ in COLUMNS if shown(t, dx) for r in regions)]))
    fig = Figure(figsize=(1.5 * len(COLUMNS) + 2, 1.5 * len(rows)), layout='constrained')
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
                ax.text(0.5, 0, f'N={n.get((tissue, dx), 0)}', ha='center', va='top', fontsize=8, transform=ax.transAxes)
        row[0].text(-0.08, 0.5, title, rotation=90, ha='center', va='center', transform=row[0].transAxes)
    for ax, (title, _, _) in zip(axes[0], COLUMNS):
        ax.set_title(title, fontsize=10)
    fig.colorbar(ScalarMappable(counts, cmap), ax=axes, shrink=0.4, label=counts_label)
    fig.colorbar(ScalarMappable(FC_NORM, FC_CMAP), ax=axes, shrink=0.4, extend='both', label=fc_label)
    return fig


def pca_svg(bulk, variance, cmap=CMAP):
    """PC1 against PC2 for every bulk sample: coloured by tissue (left) and the gene's log2(CPM + 1) (right).

    Samples outside the DESeq tissues (e.g. temporal cortex, CSF) are drawn grey, underneath.
    """
    fig = Figure(figsize=(10, 4.5), layout='constrained')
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
    return svg(fig)


def bulk_svg(bulk, de):
    """Bulk samples per tissue and group, with DESeq ALS and OND against controls."""
    return stripes_svg(bulk, 'tissue', BULK_TISSUES, BULK_GROUPS, {(r.tissue, r.grp): r for r in de.itertuples()})


def sn_svg(sn, de, tissue):
    """One tissue's pseudobulk samples per cell (sub)type and group, with DESeq ALS against controls.

    Groups with no samples here, or hidden in the spatial figure for too few subjects, are left out.
    """
    d = sn[sn.tissue == tissue]
    rows = list(d.sort_values(['cell_type', 'cell']).cell.unique())  # subtypes grouped by cell type
    groups = [g for g in SN_GROUPS if shown(tissue, g) and (d.grp == g).any()]
    stats = {(r.grp, 'ALS'): r for r in de[de.tissue == tissue].itertuples()}
    # few samples: bigger, opaque, outlined dots so the pale group colours stay visible
    return stripes_svg(d, 'cell', rows, groups, stats, dots={'s': 16, 'alpha': 1, 'edgecolors': 'grey', 'linewidths': 0.4})


def stripes_svg(d, by, rows, groups, stats, dots=None):
    """Each sample's CPM as jittered dots: a band per row (d[by]) with a stripe per group and its median,
    and beside each stripe its n and DESeq log2FC / padj (bold: padj < DE_PADJ).

    d has 'value' = log2(CPM + 1) and 'grp'; stats maps (row, group) to a DESeq row.
    """
    cpm = 2 ** d.value - 1
    rng = np.random.default_rng(0)  # same jitter on every draw
    height = 0.8 / max(len(groups), 1)  # an empty tissue still draws (empty) axes
    fig = Figure(figsize=(8, 1.5 + 0.25 * len(rows) * len(groups)), layout='constrained')
    ax, table = fig.subplots(1, 2, sharey=True, width_ratios=[3, 1])
    for i, row in enumerate(rows):
        for j, grp in enumerate(groups):
            v = cpm[(d[by] == row) & (d.grp == grp)].to_numpy()
            y = i + (j - (len(groups) - 1) / 2) * height
            ax.scatter(v, y + rng.uniform(-0.35, 0.35, len(v)) * height, color=COLORS[grp], rasterized=True,
                       label=grp if i == 0 else None, **{'s': 5, 'alpha': 0.5, 'linewidths': 0, **(dots or {})})
            if len(v):
                ax.vlines(np.median(v), y - 0.4 * height, y + 0.4 * height, color='black', lw=1.5)
            r = stats.get((row, grp))
            cells = [len(v), f'{r.l2fc:.2f}' if r else '', f'{r.padj:.2g}' if r else '']
            sig = r and r.padj < DE_PADJ
            for k, (x, cell) in enumerate(zip(TABLE_X, cells)):
                table.text(x, y, cell, ha='right', va='center', fontsize=8, weight='bold' if k and sig else 'normal')
    for x, head in zip(TABLE_X, ['n', 'log2FC', 'padj']):
        table.text(x, -0.65, head, ha='right', va='center', fontsize=8, weight='bold')
    ax.set(yticks=range(len(rows)), yticklabels=rows, xlabel='CPM', xlim=(0, None),
           ylim=(len(rows) - 0.5, -0.8))  # inverted: first row, and first group in each, on top
    ax.tick_params(axis='y', length=0)
    ax.spines[['top', 'right']].set_visible(False)
    table.set_xlim(0, 1)
    table.axis('off')
    if groups:
        legend = fig.legend(loc='outside upper center', ncols=len(groups), frameon=False)
        for h in legend.legend_handles:  # legible whatever the size and alpha of the dots
            h.set_sizes([40])
            h.set_alpha(1)
    return svg(fig)


def jaccard(modules):
    """Jaccard index between every two modules (rows and columns: (cls, module)), in the order of an
    average-linkage clustering of the rows, so modules sharing genes sit at matching places in every class."""
    member = pd.crosstab(modules.gene, [modules.cls, modules.module])
    shared = member.T @ member
    n = np.diag(shared)
    j = shared / (n[:, None] + n[None] - shared)
    order = leaves_list(linkage(j.to_numpy(), 'average', optimal_ordering=True))
    return j.iloc[order, order]


def module_overlap_svg(modules, mine):
    """Jaccard index between the modules of every two classes, a heatmap per pair (lower triangle).

    modules: (gene, cls, module) of every class; mine: {cls: module} of this gene, outlined.
    """
    j = jaccard(modules)
    classes = [c for c in MODULE_CLASSES if c in j.index]
    order = {c: [m for cc, m in j.index if cc == c] for c in classes}
    rows, cols = classes[1:], classes[:-1]
    norm = PowerNorm(0.5, 0, 1)  # square root: overlaps of 0.1-0.3 still matter

    fig = Figure(figsize=(9, 9), layout='constrained')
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
                ax.set_ylabel(MODULE_CLASSES[rc][0])
            if i == len(rows) - 1:
                ax.set_xticks(range(len(order[cc])), order[cc], fontsize=6, rotation=90)
                ax.set_xlabel(MODULE_CLASSES[cc][0])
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
    return svg(fig)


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
    norm = PowerNorm(0.5, 0, 1)  # as module_overlap_svg
    fig = Figure(figsize=(1.7 + 0.2 * j.shape[1], 1.0 + 0.19 * len(j)), layout='constrained')
    ax = fig.subplots()
    image = ax.imshow(j, OVERLAP_CMAP, norm, aspect='auto', interpolation='nearest')
    for (y, x), v in np.ndenumerate(j.to_numpy()):
        if v >= 0.1:
            ax.text(x, y, f'{v:.2f}'.removeprefix('0'), ha='center', va='center', fontsize=6,
                    color='white' if norm(v) > 0.6 else 'black')
    ax.set_yticks(range(len(j)), [f'{m} ({sizes[rows, m]})' for m in j.index], fontsize=7)
    ax.set_xticks(range(j.shape[1]), [f'{m} ({sizes[cols, m]})' for m in j.columns], fontsize=7, rotation=90)
    ax.set(ylabel=f'{MODULE_CLASSES[rows][0]} module (genes)', xlabel=f'{MODULE_CLASSES[cols][0]} module (genes)')
    ax.tick_params(length=0)
    fig.colorbar(image, ax=ax, shrink=0.5, label='Jaccard index', ticks=[0, 0.05, 0.2, 0.5, 1])
    return svg(fig)


def module_spatial_svg(profiles, mine, sizes):
    """The gene's module in each class, drawn on that class's tissue as the mean over the module's genes of
    their z-scored control expression (from profiles: cls, module, tissue, region, value).

    mine: {cls: module} of this gene; sizes: genes per (cls, module).
    """
    values = {}
    for cls, (_, tissues, _, regions) in MODULE_CLASSES.items():
        p = profiles[(profiles.cls == cls) & profiles.tissue.isin(tissues)].groupby('region').value.mean()
        values[cls] = [p.get(r, np.nan) for r in regions]
    lim = np.nanmax([0.5, *(abs(v) for vs in values.values() for v in vs)])
    norm = Normalize(-lim, lim)

    fig = Figure(figsize=(2.2 * len(MODULE_CLASSES) + 1, 2.6), layout='constrained')
    axes = fig.subplots(1, len(MODULE_CLASSES), squeeze=False)[0]
    for ax, (cls, (label, _, draw, regions)) in zip(axes, MODULE_CLASSES.items()):
        anatomy_axes(ax)
        if cls not in mine:
            ax.set_title(f'{label}\nnot in a module', fontsize=9)
            continue
        v = values[cls]
        draw(ax, dict(zip(regions, v)) if draw is pha_plots.draw_spinal_cord else v, FC_CMAP, norm.vmin, norm.vmax)
        ax.set_title(f'{label}\nmodule {mine[cls]} ({sizes[cls, mine[cls]]} genes)', fontsize=9)
    fig.colorbar(ScalarMappable(norm, FC_CMAP), ax=axes, shrink=0.7, label='mean z-score')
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
    """A module's mean score per region and log2FC of ALS and ALSci against controls, laid out as spatial_svg;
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
    counts = Normalize(0, max([0.1, *(v for (t, dx, _), v in val.items() if dx == 'Control' and t in MODULE_SN_TISSUES)]))

    fig = Figure(figsize=(0.45 * sum(len(cols[dx]) for _, dx, _ in panels) + 4, 0.3 * len(cells) + 2.4),
                 layout='constrained')
    axes = fig.subplots(1, max(len(panels), 1), sharey=True, squeeze=False,
                        width_ratios=[len(cols[dx]) for _, dx, _ in panels] or None)[0]
    for ax, (head, dx, kind) in zip(axes, panels):
        data, cm, norm = (val, matplotlib.colormaps[cmap], counts) if kind == 'mean' else (
            fc, matplotlib.colormaps[FC_CMAP], FC_NORM)
        for x, tissue in enumerate(cols[dx]):
            for y, cell in enumerate(cells):
                v = data.get((tissue, dx, cell))
                if v is None:
                    continue
                ax.add_patch(Rectangle((x - 0.45, y - 0.45), 0.9, 0.9, color=cm(norm(v))))
                if kind == 'l2fc' and (tissue, dx, cell) in sig:
                    ax.text(x, y, '*', ha='center', va='center', **STAR)
        ax.set_xticks(range(len(cols[dx])), [f'{SN_TISSUES[t]} (N={n[t, dx]})' for t in cols[dx]],
                      rotation=90, fontsize=8)
        ax.set_title(head.replace(': ', '\n'), fontsize=9)
        ax.set(xlim=(-0.5, len(cols[dx]) - 0.5), ylim=(len(cells) - 0.5, -0.5))
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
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


def svg(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='svg', dpi=150)  # dpi only affects rasterized dots
    return buf.getvalue()
