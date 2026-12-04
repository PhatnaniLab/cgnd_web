"""Gene figures: spatial anatomy (pha_plots), bulk PCA, and per-sample stripe plots."""
import io

import matplotlib

matplotlib.use('Agg')  # pha_plots imports pyplot; never pick a GUI backend on a server

import numpy as np
import pha_plots
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

CMAP = 'viridis'
# Sequential colormaps offered for counts (matplotlib's perceptually uniform + sequential sets).
CMAPS = ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'Greys', 'Purples', 'Blues', 'Greens',
         'Oranges', 'Reds', 'YlOrBr', 'YlOrRd', 'OrRd', 'PuRd', 'RdPu', 'BuPu', 'GnBu', 'PuBu', 'YlGnBu',
         'PuBuGn', 'BuGn', 'YlGn', 'hot', 'afmhot', 'copper', 'bone', 'pink']
FC_CMAP, FC_NORM = 'RdBu_r', Normalize(-1, 1)
BF_SIG = 3  # regions with a Bayes factor above this are starred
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


def shown(tissue, dx):
    return (tissue, dx) not in HIDDEN


def spatial_svg(means, bf, samples, cmap=CMAP):
    """SVG of mean expression and Splotch log2FC per region: tissues down, diagnoses across.

    * marks regions with a Bayes factor above BF_SIG on the log2FC panels; N under counts is tissues per panel.
    """
    val = {(r.tissue, r.diagnosis, r.region): r.value for r in means.itertuples()}
    fc = {(r.tissue, r.diagnosis, r.region): r.l2fc for r in bf.itertuples()}
    sig = {(r.tissue, r.diagnosis, r.region) for r in bf.itertuples() if r.bf > BF_SIG}
    n = {(r.tissue, r.diagnosis): r.n for r in samples.itertuples()}
    counts = Normalize(0, np.nanmax([0.1, *(val.get((t, dx, r), np.nan) for t, _, _, _, regions in TISSUES
                                            for _, dx, _ in COLUMNS if shown(t, dx) for r in regions)]))

    fig = Figure(figsize=(1.5 * len(COLUMNS) + 2, 1.5 * len(TISSUES)), layout='constrained')
    axes = fig.subplots(len(TISSUES), len(COLUMNS), squeeze=False)
    for row, (tissue, bf_tissue, title, draw, regions) in zip(axes, TISSUES):
        for ax, (_, dx, kind) in zip(row, COLUMNS):
            ax.set(xlim=(-0.15, 1.05), ylim=(-0.05, 1.05), aspect='equal')
            ax.axis('off')
            if not shown(tissue, dx):
                continue
            data, key, cm, norm = (val, tissue, cmap, counts) if kind == 'mean' else (fc, bf_tissue, FC_CMAP, FC_NORM)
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
    fig.colorbar(ScalarMappable(counts, cmap), ax=axes, shrink=0.4, label='mean log2(CPM + 1)')
    fig.colorbar(ScalarMappable(FC_NORM, FC_CMAP), ax=axes, shrink=0.4, extend='both', label='log2FC (Splotch)')

    return svg(fig)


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
    and beside each stripe its n and DESeq log2FC / padj (bold: padj < 0.05).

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
            sig = r and r.padj < 0.05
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


def svg(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='svg', dpi=150)  # dpi only affects rasterized dots
    return buf.getvalue()
