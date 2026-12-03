"""A tiny synthetic raw_data tree, built once into a database for all tests."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from cgnd_web import build

GENES = pd.DataFrame({'common_name': ['STMN2', 'DUP', 'DUP', 'GFAP']},
                     index=['ENSG01', 'ENSG02', 'ENSG03', 'ENSG04'])
OBS = pd.DataFrame({'Tissue': ['Spinal_Cord'] * 3 + ['Cortex_Motor'] * 2,
                    'AAR': ['Vent_Horn', 'Vent_Horn', 'Cent_Can', 'Layer_5', 'Layer_5'],
                    'Diagnosis': ['ALS', 'ALS', 'Control', 'ALS', 'Control'],
                   'Internal tissue ID': ['T1', 'T1', 'T2', 'T3', 'T4']},  # s0, s1: two arrays of one tissue
                   index=[f's{i}' for i in range(5)])
X = np.array([[1, 0, 0, 3], [3, 0, 0, 7], [0, 1, 0, 0], [15, 0, 0, 0], [7, 0, 0, 0]], dtype=float)


def de_table(group, **extra):
    return pd.DataFrame({'baseMean': 10.0, 'log2FoldChange': [1.5, -0.5], 'pvalue': 1e-4, 'padj': [0.01, 0.2],
                         group: ['ALS', 'OND'], 'Gene': 'ENSG01', 'common_name': 'STMN2',
                         'Tissue': ['Spinal Cord', 'Spinal Cord'], **extra})


@pytest.fixture(scope='session')
def db(tmp_path_factory):
    raw = tmp_path_factory.mktemp('raw')
    (raw / 'expression').mkdir()
    (raw / 'differential_expression').mkdir()
    ad.AnnData(X, obs=OBS, var=GENES).write_h5ad(raw / build.SPATIAL)
    for path, dx, tissue, region in zip(build.BAYES, ['ALS', 'ALSci'], ['Spinal_Cord_Lumbar', 'Cortex_Frontal_BA44'],
                                        ['Vent_Horn', 'Layer_5']):
        pd.DataFrame({'Region': region, 'gene_id': 'ENSG01', 'BF': 5.0, 'l2fc': 1.0, 'Diagnosis': dx,
                      'Tissue': tissue, 'common_name': 'STMN2'}, index=[0]).to_csv(raw / path, sep='\t', index=False)
    for path, group in build.DE.values():
        de_table(group).to_csv(raw / path, sep='\t', index=False)
    path = tmp_path_factory.mktemp('data') / 'cgnd.sqlite'
    build.build(raw, path, block=2)  # small block exercises the blockwise sum
    return path
