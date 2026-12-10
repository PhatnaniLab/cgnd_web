import numpy as np
import pandas as pd
import pytest

from cgnd_web import build, plots
from cgnd_web.store import Store


@pytest.fixture(scope='module')
def store(db):
    return Store(db)


def test_spatial_means_are_mean_log2_cpm(store):
    df = store.spatial('ENSG01').set_index(['tissue', 'region', 'diagnosis']).value
    assert df['Spinal_Cord', 'Vent_Horn', 'ALS'] == pytest.approx(1.5)  # mean of log2(1 + 1) and log2(3 + 1)
    assert df['Cortex_Motor', 'Layer_5', 'ALS'] == pytest.approx(4)
    assert len(df) == 4  # one row per observed group


def test_samples_count_tissues_not_arrays(store):
    n = store.samples().set_index(['tissue', 'diagnosis']).n
    assert n['Spinal_Cord', 'ALS'] == 1 and len(n) == 4


def test_bulk_values_tissues_and_groups(store):
    b = store.expression('bulk', 'ENSG01')
    assert b.value.tolist() == [2, 1, 0, 3]
    assert b.tissue.tolist()[:3] == ['Spinal Cord', 'Spinal Cord', 'Cerebellum'] and b.tissue.isna()[3]
    assert b.grp.tolist()[:3] == ['ALS', 'Control', 'OND'] and b.grp.isna()[3]  # pre-fALS has no group
    assert store.pca_variance == [0.6, 0.2] and store.expression('bulk', 'NOPE') is None


def test_sn_cell_types_sum_subtype_counts(store):
    fine = store.expression('sn_fine', 'ENSG01')
    assert (2 ** fine.value - 1).tolist() == pytest.approx([20000, 10000, 10000], rel=1e-4)
    coarse = store.expression('sn_coarse', 'ENSG01')
    assert (2 ** coarse.value - 1).tolist() == pytest.approx([12500, 10000], rel=1e-4)
    assert coarse[['grp', 'cell']].values.tolist() == [['ALS', 'Astrocyte'], ['Control', 'Astrocyte']]


def test_find_by_symbol_or_id_ignoring_case(store):
    assert store.find('stmn2') == [('ENSG01', 'STMN2')]
    assert store.find(' ensg04 ') == [('ENSG04', 'GFAP')]
    assert store.find('DUP') == [('ENSG02', 'DUP'), ('ENSG03', 'DUP')]
    assert store.find('nope') == []


def test_suggest_prefix_and_wildcards(store):
    assert store.suggest('st') == ['STMN2']
    assert store.suggest('%') == []


def test_de_and_bf(store):
    assert set(store.de('ENSG01', 'sn_fine').grp) == {'ALS', 'OND'}
    assert store.de('ENSG04', 'bulk').empty
    assert sorted(store.bf('ENSG01').diagnosis) == ['ALS', 'ALSci']  # both Bayes factor files


def test_gene_modules_and_sizes(store):
    sloan = 'Sloan_FTC_Spatial_Module'
    assert store.gene_modules('ENSG02') == {**{c: 1 for c in plots.MODULE_CLASSES}, sloan: 2}
    assert store.gene_modules('ENSG04') == {}
    assert store.module_sizes[sloan, 2] == 2 and store.module_sizes['Barretto_LSC_Spatial_Module', 1] == 2


def test_enrichment_top_terms_by_p_and_size_cap(store):
    lsc = 'Barretto_LSC_Spatial_Module'
    assert store.enrichment(lsc, 1, ['GO:BP']).term.tolist() == ['GO:1', 'GO:2', 'GO:3']
    assert store.enrichment(lsc, 1, ['GO:BP'], max_size=500).term.tolist() == ['GO:2', 'GO:3']
    assert store.enrichment(lsc, 1, ['GO:BP'], limit=1).term.tolist() == ['GO:1']
    assert store.enrichment(lsc, 2, ['GO:BP']).empty


def test_enrichment_several_sources_pages_and_count(store):
    lsc, both = 'Barretto_LSC_Spatial_Module', ['GO:BP', 'REAC']
    assert store.enrichment(lsc, 1, both).term.tolist() == ['GO:1', 'GO:2', 'REAC:1', 'GO:3']  # by p across sources
    assert store.enrichment(lsc, 1, both, limit=2, offset=2).term.tolist() == ['REAC:1', 'GO:3']
    assert store.enrichment_count(lsc, 1, both) == 4 and store.enrichment_count(lsc, 1, ['GO:BP'], 500) == 2


def test_module_stats_per_dataset(store):
    d = store.module_stats('spatial', 'Barretto_LSC_Spatial_Module', 1).set_index(['tissue', 'unit', 'diagnosis'])
    assert d['mean']['Spinal_Cord', 'Vent_Horn', 'ALS'] == 0.2 and d.n['Spinal_Cord', 'Vent_Horn', 'Control'] == 1
    assert d.l2fc['Spinal_Cord', 'Vent_Horn', 'ALS'] == pytest.approx(np.log2(0.2 / 0.6))
    assert d.p.isna().all()  # one subject a side: no test
    assert ('Cortex_Motor', 'Layer_5', 'ALS') in d.index  # file's Motor_Cortex renamed
    sn = store.module_stats('sn', 'Barretto_LSC_Spatial_Module', 1)
    assert sn[['unit', 'diagnosis']].values.tolist() == [['Astrocyte', 'ALS'], ['Astrocyte', 'Control']]
    assert store.module_stats('spatial', 'Barretto_LSC_Spatial_Module', 0).empty  # NaN layer column dropped


def test_runs_of_labels():
    assert plots.runs(['A', 'A', 'B', 'A']) == [('A', 0, 1), ('B', 2, 2), ('A', 3, 3)]
    assert plots.runs([]) == []


def test_cell_subtypes_are_keyed_by_cell_type(store):
    # matplotlib writes each text's string as an SVG comment; AST1 and AST2 are both astrocytes
    fine = plots.svg(plots.sn_figure(store.expression('sn_fine', 'ENSG01'), store.de('ENSG01', 'sn_fine'),
                                     'Spinal_Cord'))
    assert fine.count(b'<!-- Astrocyte -->') == 1 and b'<!-- AST1 -->' in fine
    coarse = plots.svg(plots.sn_figure(store.expression('sn_coarse', 'ENSG01'), store.de('ENSG01', 'sn_coarse'),
                                       'Spinal_Cord'))
    assert coarse.count(b'<!-- Astrocyte -->') == 1  # the row label only: no key without subtypes


def test_sn_rows_omit_and_order_subtypes():
    sn = pd.DataFrame({'cell': ['AST WM SPINAL', 'MIG A', 'AST GM SPINAL', 'AST REACTIVE', 'AST X', 'AST HOMEOSTATIC'],
                       'cell_type': ['Astrocyte', 'Microglia'] + ['Astrocyte'] * 4})
    assert plots.sn_rows(sn) == ['AST HOMEOSTATIC', 'AST REACTIVE', 'AST GM SPINAL', 'AST WM SPINAL', 'AST X', 'MIG A']
    assert plots.SN_OMIT == {'AST HEATSHOCK', 'MIG HEATSHOCK'}


def test_sn_heatmap(store):
    fine = plots.svg(plots.sn_heatmap_figure(store.expression('sn_fine', 'ENSG01'), store.de('ENSG01', 'sn_fine')))
    assert fine.count(b'<!-- Astrocyte -->') == 1 and b'<!-- AST2 -->' in fine  # subtypes keyed by cell type
    assert b'<!-- Spinal cord (N=1) -->' in fine and b'Hippocampus' not in fine  # tissues with samples only


def test_array_metadata_takes_tissue_and_diagnosis_from_expression(store):
    d = store.metadata['spatial'].set_index(['sample', 'region'])
    assert d.loc[('T3 A', 'Layer_5'), ['tissue', 'grp']].tolist() == ['Cortex_Motor', 'ALS']
    assert d.grp['T1 A', 'Vent_Horn'] == 'ALS' and d.n_spots['T2 A', 'Vent_Horn'] == 200
    assert d.proportion['T2 A', 'Vent_Horn'] == pytest.approx(0.8)
    assert d.proportion['T1 A', 'Cent_Can'] == pytest.approx(1 / 11)


def test_library_metadata_pools_subtypes_by_nuclei(store):
    fine, coarse = store.metadata['sn_fine'], store.metadata['sn_coarse'].set_index(['sample', 'cell'])
    assert len(fine) == 5 and set(fine.grp) == {'ALS', 'Control'}  # A is ALS in the pseudobulk, whatever the TSV says
    a = coarse.loc['L1', 'Astrocyte']
    assert (a.n_spots, a.n_counts, a.mt_fraction, a.proportion) == pytest.approx((4, 1750, 0.175, 4 / 6))
    assert fine.set_index('cell').proportion['DBLT'] == pytest.approx(2 / 6)  # of all the library's nuclei
    assert coarse.loc[('L1', 'Doublet'), 'n_spots'] == 2 and len(coarse) == 4


def test_metadata_counts(store):
    counts = store.metadata_counts()
    assert counts['spatial', 'Spinal_Cord', 'ALS'] == (1, 1)  # one array, two regions
    assert counts['sn', 'Spinal_Cord', 'ALS'] == (1, 1) and ('sn', 'Cortex_Motor', 'ALS') not in counts


def test_metadata_figures_order_rows(store):
    fig = plots.sn_metadata_figure(store.metadata['sn_fine'], 'Spinal_Cord')
    assert [t.get_text() for t in fig.axes[1].get_yticklabels()] == ['AST1', 'AST2', 'DBLT']  # QC classes last
    fig = plots.spatial_metadata_figure(store.metadata['spatial'], 'Spinal_Cord')
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ['Vent_Horn', 'Cent_Can']  # as in SPINAL; no Pia
    assert len(fig.axes) == 1 + len(plots.METADATA_METRICS) and len(fig.legends) == 1
    fig = plots.spatial_metadata_figure(store.metadata['spatial'], 'Spinal_Cord', 'combined')
    n = [t.get_text() for t in fig.axes[-1].texts]
    assert n == ['2', '1', 'n'] and not fig.legends  # one stripe per region, all diagnoses
    assert b'<svg' in plots.svg(plots.spatial_metadata_figure(store.metadata['spatial'], 'Hippocampus'))  # no data
    fig = plots.spatial_metadata_figure(store.metadata['spatial_simple'], 'Spinal_Cord')
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ['Gray_Matter', 'Central_Canal']
    assert store.metadata['spatial_simple'].grp.tolist() == ['ALS', 'ALS']  # from the expression obs


def test_spinal_inhibitory_neurons_hidden_from_spinal_cord_only(store):
    coarse = store.metadata['sn_coarse']
    rows = lambda d, t: [x.get_text() for x in plots.sn_metadata_figure(d, t).axes[0].get_yticklabels()]
    assert rows(coarse, 'Spinal_Cord') == ['Astrocyte', 'Doublet']
    assert rows(coarse.assign(tissue='Cortex_Motor'), 'Cortex_Motor') == ['Astrocyte', 'Inhibitory neuron', 'Doublet']


def test_metadata_carries_donor_traits(store):
    d = store.metadata['spatial'].set_index(['sample', 'region'])
    assert d.loc[('T1 A', 'Vent_Horn'), ['sex', 'age', 'pmi']].tolist() == ['M', 60, 12]
    assert np.isnan(d.pmi['T2 A', 'Vent_Horn'])  # blank PMI
    coarse = store.metadata['sn_coarse'].set_index(['sample', 'cell'])
    assert coarse.loc[('L1', 'Astrocyte'), ['sex', 'age', 'pmi']].tolist() == ['F', 50, 8]
    assert np.isnan(coarse.pmi['L2', 'Astrocyte'])  # kept, though its PMI is blank


def donor_text(fig):
    return [t.get_text() for ax in fig.axes for t in ax.texts]


def test_donor_figure_is_per_donor_with_pearson_and_welch():
    # 5 donors, value = age / 10 exactly; donor 0 has two arrays (0.5 and 1.5: mean 1.0, its age / 10); no PMI for 4
    d = pd.DataFrame({'subject': [0, 0, 1, 2, 3, 4], 'region': 'Layer_1', 'tissue': 'T', 'grp': 'Control',
                      'sex': ['F', 'F', 'F', 'M', 'M', 'M'], 'age': [10., 10, 20, 30, 40, 50],
                      'pmi': [5., 5, 4, 3, 2, np.nan], 'mt_fraction': [0.5, 1.5, 2, 3, 4, 5]})
    text = donor_text(plots.donor_figure(d, 'region', ['Layer_1'], 'mt_fraction', {}))
    assert text[0] == 'r = 1.00, p = 0\nn = 5' and text[1].startswith('r = -1.00') and text[1].endswith('n = 4')
    from scipy.stats import ttest_ind
    assert text[2] == f'F n = 2, M n = 3\np = {ttest_ind([1, 2], [3, 4, 5], equal_var=False).pvalue:.2g}'
    logged = donor_text(plots.donor_figure(d.assign(n_counts=10 ** d.age), 'region', ['Layer_1'], 'n_counts',
                                           {'one': 'spot'}, 'combined'))
    assert logged[0].startswith('r = 1.00')  # fitted on the log scale, where log10(counts) = age exactly


def test_donor_figures_on_store_data(store):
    fig = plots.spatial_donor_figure(store.metadata['spatial'], 'Spinal_Cord', 'n_spots')
    assert [ax.get_ylabel() for ax in fig.axes[::3]] == ['Vent_Horn', 'Cent_Can']  # no Pia
    assert donor_text(fig)[0] == 'n = 2'  # two donors: too few for a fit
    fig = plots.sn_donor_figure(store.metadata['sn_coarse'], 'Spinal_Cord', 'proportion', 'combined')
    assert [ax.get_ylabel() for ax in fig.axes[::3]] == ['Astrocyte', 'Doublet']  # no inhibitory neurons
    assert b'<svg' in plots.svg(plots.sn_donor_figure(store.metadata['sn_coarse'], 'Hippocampus', 'n_counts'))  # none


def test_gc_drawn_in_hippocampus_only():
    d = pd.DataFrame({'sample': 'L', 'subject': 'A', 'tissue': 'Cortex_Motor', 'grp': 'Control',
                      'cell': ['GC', 'L5 IT'], 'cell_type': 'Excitatory neuron', 'n_counts': 1.0, 'n_spots': 1,
                      'proportion': 0.5, 'mt_fraction': 0.1})
    rows = lambda t: [x.get_text() for x in plots.sn_metadata_figure(d.assign(tissue=t), t).axes[1].get_yticklabels()]
    assert rows('Cortex_Motor') == ['L5 IT'] and rows('Hippocampus') == ['GC', 'L5 IT']


def test_projections(store):
    xy, codes, labels, variance = store.projection('sn', 'type')
    assert len(xy) == 3 and labels == ['Astrocyte', 'Microglia'] and variance == pytest.approx([0.3, 0.1])  # no doublet
    assert sorted(map(tuple, xy.tolist())) == [(0, 1, 0, -1), (2, 3, -2, -3), (4, 5, -4, -5)]  # UMAP, then PCA
    assert store.projection_cell_types('sn') == ['Astrocyte', 'Microglia']
    assert store.projection_cell_types('spatial') == []
    xy, codes, labels, variance = store.projection('sn', 'subtype', 'Astrocyte')  # in its own projection
    assert sorted(map(tuple, xy.tolist())) == [(100, 101, -100, -101), (104, 105, -104, -105)]
    assert sorted(labels[c] for c in codes) == ['AST HOMEOSTATIC', 'AST REACTIVE']
    assert variance == pytest.approx([0.5, 0.2])
    xy, codes, labels, _ = store.projection('spatial', 'type')
    assert len(xy) == 4 and sorted(labels) == ['Edge', 'Gray_matter', 'Layer_5', 'Pia']  # the unannotated spot left out
    _, codes, labels, _ = store.projection('spatial', 'tissue')
    assert labels == ['Cortex_Motor', 'Spinal_Cord']  # from the expression obs, not the file's Tissue Type
    assert store.projection('spatial', 'donor')[2] == ['A', 'B', 'C']
    counts = store.projection_counts.set_index(['dataset', 'tissue'])
    columns = ['n', 'control', 'control_arrays', 'als', 'als_arrays']
    # T1 is ALS and T2 Control in the expression obs; the unannotated spot is T1's too
    assert counts.loc[('spatial', 'Spinal_Cord'), columns].tolist() == [2, 1, 1, 1, 1]
    # A is ALS (arrays T1 A, T3 A); B, C Control (T2 B, T4 A)
    assert counts.loc[('spatial', 'all'), columns].tolist() == [4, 2, 2, 1, 2]
    # pseudobulk diagnoses: A ALS, B Control
    assert counts.loc[('sn', 'Cortex_Motor'), ['n', 'control', 'als']].tolist() == [2, 1, 1]
    assert np.isnan(counts.loc[('sn', 'all'), 'als_arrays'])


def test_projection_figure_legends(store):
    fig = plots.projection_figure(*store.projection('spatial', 'type'), 'type')
    assert [t.get_text() for t in fig.legends[0].texts] == ['Pia', 'Layer 5', 'Edge', 'Gray matter']
    assert [ax.get_title() for ax in fig.axes] == ['UMAP', 'PCA'] and fig.axes[1].get_xlabel() == 'PC1 (30%)'
    size = fig.axes[0].xaxis.label.get_fontsize()
    assert {t.get_fontsize() for t in fig.legends[0].texts} == {size}
    sn = plots.projection_figure(*store.projection('sn', 'tissue'), 'tissue')
    assert [t.get_text() for t in sn.legends[0].texts] == ['Motor cortex', 'Spinal cord']
    # panels the same size and place whatever the legend
    assert [ax.get_position().bounds for ax in sn.axes] == [ax.get_position().bounds for ax in fig.axes]
    assert sn.get_size_inches().tolist() == fig.get_size_inches().tolist()
    assert not plots.projection_figure(*store.projection('sn', 'donor'), 'donor').legends
    fig = plots.projection_figure(*store.projection('sn', 'subtype', 'Astrocyte'), 'subtype', 'Astrocyte')
    assert [t.get_text() for t in fig.legends[0].texts] == ['AST HOMEOSTATIC', 'AST REACTIVE']  # present, in order
    assert fig.axes[0].get_title() == 'Astrocyte: UMAP' and fig.axes[1].get_xlabel() == 'PC1 (50%)'
    # two nuclei, each a 3 pixel dot (few points), 3 times wider for a cell type but at most 6: 6 pixel discs
    disc = ((np.indices((6, 6)) - 2.5) ** 2).sum(axis=0) <= 3 ** 2
    assert (fig.axes[0].images[0].get_array()[..., 3] > 0).sum() == 2 * disc.sum() < 2 * 36


def test_raster_keeps_the_last_point_on_a_pixel():
    xy = np.array([[0., 0], [0, 0], [1, 1]])
    rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
    image, extent = plots.raster(xy, rgb, 2)
    assert extent == (0, 1, 0, 1)
    assert image[1, 0].tolist() == [0, 255, 0, 255] and image[0, 1].tolist() == [0, 0, 255, 255]  # y up
    assert image[0, 0, 3] == 0  # no point: transparent


def test_raster_dots():
    image, _ = plots.raster(np.array([[0., 0], [1, 1]]), np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8), 4, 2)
    assert (image[2:, :2, 0] == 255).all() and (image[:2, 2:, 2] == 255).all()  # 2 x 2 squares in the corners
    assert (image[:2, :2, 3] == 0).all()


def test_projection_counts_put_alsci_in_als():
    groups = pd.DataFrame({'donor': ['A', 'A', 'B', 'C', 'D'], 'diagnosis': ['ALS', 'ALS', 'ALSci', 'Control', 'ALSci'],
                           'array': ['a1', 'a2', 'b', 'c', 'd']})
    assert build.projection_counts(groups.drop(columns='array')).iloc[0].to_dict() == {'n': 5, 'control': 1, 'als': 3}
    assert build.projection_counts(groups).iloc[0].to_dict() == {'n': 5, 'control': 1, 'control_arrays': 1, 'als': 3,
                                                                 'als_arrays': 4}
