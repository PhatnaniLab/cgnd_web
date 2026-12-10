import numpy as np
import pytest

from cgnd_web import plots
from cgnd_web.store import Store


@pytest.fixture(scope='module')
def store(db):
    return Store(db)


def dots(fig):
    """The dot plot's axes (the one with dots), its row labels and its gene labels."""
    ax = next(a for a in fig.axes if a.collections)
    return ax, [t.get_text() for t in ax.get_yticklabels()], [t.get_text() for t in ax.get_xticklabels()]


def test_dot_values_are_mean_and_fraction_of_cells(store):
    d = store.dot_values('spatial', ['ENSG04', 'ENSG01', 'ENSG99']).set_index(['gene', 'region'])
    assert len(d) == 8  # 4 rows x the 2 known genes
    assert np.allclose(d.loc[('ENSG01', 'Cent_Can'), ['mean', 'fraction', 'n']].tolist(), [1, 0.2, 10])  # float32
    assert d.loc[('ENSG04', 'Vent_Horn'), ['mean', 'fraction']].tolist() == [1, 0.5]
    assert store.dot_values('sn_fine', []).empty
    rows = store.dot_rows['sn_fine']
    assert rows[['cell', 'cell_type']].iloc[0].tolist() == ['MIG1', 'Microglia']


def test_find_genes_in_order_with_misses_and_duplicates(store):
    genes, missing, ambiguous, cut = store.find_genes(' gfap, stmn2;NOPE\n DUP ENSG01  ', 10)
    assert genes == {'ENSG04': 'GFAP', 'ENSG01': 'STMN2', 'ENSG02': 'DUP'}  # ENSG01 twice: once
    assert missing == ['NOPE'] and ambiguous == {'DUP': ['ENSG02', 'ENSG03']} and not cut
    assert store.find_genes('GFAP STMN2 DUP', 2)[0] == {'ENSG04': 'GFAP', 'ENSG01': 'STMN2'}
    assert store.find_genes('GFAP STMN2 DUP', 2)[3]
    assert store.find_genes(' , ', 10) == ({}, [], {}, False)


def test_spatial_marker_figure(store):
    genes = {'ENSG01': 'STMN2', 'ENSG04': 'GFAP'}
    d = store.dot_values('spatial', genes)
    ax, rows, cols = dots(plots.marker_figure('spatial', d, 'Spinal_Cord', genes))
    assert rows == ['Vent_Horn', 'Cent_Can'] and cols == ['STMN2', 'GFAP']  # SPINAL order, no pia; genes as given
    sizes = ax.collections[0].get_sizes() / plots.MARKER_DOT
    assert np.allclose(sizes, [1, 1, 0.4, 1])  # row by row: full size from 50% of spots (fractions 1, .5, .2, 1)
    assert np.allclose(ax.collections[0].get_array(), [3, 1, 1, 2])
    assert ax.collections[0].norm is plots.MARKER_NORM and plots.MARKER_NORM.vmax == 2
    assert [t.get_text() for t in ax.child_axes[0].get_yticklabels()] == ['20', '10']  # spots per region
    fig = plots.marker_figure('spatial', d, 'Cortex_Frontal_BA9', genes)
    assert dots(fig)[1] == ['Layer_1'] and 'pooled' in fig.get_suptitle()
    assert [t.get_text() for t in fig.legends[0].texts] == ['10%', '20%', '30%', '40%', '≥ 50%']


def test_sn_marker_figures_omit_subtypes(store):
    genes = {'ENSG02': 'DUP', 'ENSG03': 'DUP'}
    d = store.dot_values('sn_fine', genes)
    _, rows, cols = dots(plots.marker_figure('sn_fine', d, 'Spinal_Cord', genes))
    assert rows == ['MIG1'] and cols == ['DUP (ENSG02)', 'DUP (ENSG03)']  # no heat shock; duplicates told apart
    assert dots(plots.marker_figure('sn_fine', d, 'Hippocampus', genes))[1] == ['GC']
    # GC is drawn in the hippocampus only: no rows
    assert b'<svg' in plots.svg(plots.marker_figure('sn_fine', d, 'Cortex_Motor', genes))
    genes = {'ENSG01': 'STMN2', 'ENSG04': 'GFAP'}
    fig = plots.marker_figure('sn_coarse', store.dot_values('sn_coarse', genes), 'Spinal_Cord', genes)
    ax, rows, _ = dots(fig)
    assert rows == ['Astrocyte', 'Microglia']  # no spinal inhibitory neurons
    assert np.allclose(ax.collections[0].get_sizes() / plots.MARKER_DOT, [1, 0.5, 0.2, 1])  # 0-100% of nuclei
    assert [t.get_text() for t in fig.legends[0].texts] == ['25%', '50%', '75%', '100%']
