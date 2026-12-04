import pytest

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
