import numpy as np
import pytest

from cgnd_web import plots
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
    fine = plots.sn_svg(store.expression('sn_fine', 'ENSG01'), store.de('ENSG01', 'sn_fine'), 'Spinal_Cord')
    assert fine.count(b'<!-- Astrocyte -->') == 1 and b'<!-- AST1 -->' in fine
    coarse = plots.sn_svg(store.expression('sn_coarse', 'ENSG01'), store.de('ENSG01', 'sn_coarse'), 'Spinal_Cord')
    assert coarse.count(b'<!-- Astrocyte -->') == 1  # the row label only: no key without subtypes
