"""Spatial expression figures drawn with pha_plots."""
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

    buf = io.BytesIO()
    fig.savefig(buf, format='svg')
    return buf.getvalue()
