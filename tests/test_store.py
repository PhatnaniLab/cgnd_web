import numpy as np
import pytest

from cgnd_web.store import Store


@pytest.fixture(scope='module')
def store(db):
    return Store(db)


def test_spatial_means_are_mean_log2_cpm(store):
    df = store.spatial('ENSG01').set_index(['tissue', 'region', 'diagnosis']).value
    assert df['Spinal_Cord', 'Vent_Horn', 'ALS'] == pytest.approx(np.mean(np.log2([2, 4])))
    assert df['Cortex_Motor', 'Layer_5', 'ALS'] == pytest.approx(4)
    assert len(df) == 4  # one row per observed group


def test_samples_count_tissues_not_arrays(store):
    n = store.samples().set_index(['tissue', 'diagnosis']).n
    assert n['Spinal_Cord', 'ALS'] == 1 and len(n) == 4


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
