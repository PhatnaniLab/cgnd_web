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
BULK_OBS = pd.DataFrame({
    'Sample Source': ['Spinal_Cord_Lumbar', 'Spinal_Cord_Cervical', 'Cerebellum', 'Cortex_Temporal'],
    'Diagnosis': ['ALS', 'Control', 'Control', 'Control'],
    'Subject_Group': ['ALS Spectrum MND', 'Non-Neurological Control', 'Other Neurological Disorders', 'Pre-fALS']},
    index=[f'b{i}' for i in range(4)])
BULK_X = np.array([[3, 0, 0, 1], [1, 0, 0, 1], [0, 0, 0, 1], [7, 0, 0, 1]], dtype=float)  # ENSG01: log2 2, 1, 0, 3
# snRNA pseudobulk: subject A has two astrocyte subtypes. X = counts / (subset counts / 1e6), as in the real file:
# ENSG01 counts 2, 3, 1 over subset counts 100, 300, 100 -> fine CPM 20000, 10000, 10000; A's astrocytes 5/400e-6
SN_SUBSET = np.array([100., 300., 100.])
SN_OBS = pd.DataFrame({
    'Subject ID': ['A', 'A', 'B'], 'Tissue Type': 'Spinal_Cord_Lumbar', 'Tissue': 'Spinal_Cord',
    'Diagnosis': ['ALS', 'ALS', 'Control'], 'Cell_Type': 'Astrocyte', 'Cell_Subtype': ['AST1', 'AST2', 'AST1'],
    'X_subset_counts': SN_SUBSET, 'X_size_factor': SN_SUBSET / 1e6}, index=[f'n{i}' for i in range(3)])
SN_X = np.array([[2, 0, 0, 1], [3, 0, 0, 1], [1, 0, 0, 1]], dtype=float) / (SN_SUBSET[:, None] / 1e6)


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
    ad.AnnData(BULK_X, obs=BULK_OBS, var=GENES, obsm={'X_pca': np.arange(8.).reshape(4, 2)},
               uns={'pca': {'variance_ratio': np.array([0.6, 0.2])}}).write_h5ad(raw / build.BULK)
    ad.AnnData(SN_X, obs=SN_OBS, var=GENES).write_h5ad(raw / build.SN)
    for path, dx, tissue, region in zip(build.BAYES, ['ALS', 'ALSci'], ['Spinal_Cord_Lumbar', 'Cortex_Frontal_BA44'],
                                        ['Vent_Horn', 'Layer_5']):
        pd.DataFrame({'Region': region, 'gene_id': 'ENSG01', 'BF': 5.0, 'l2fc': 1.0, 'Diagnosis': dx,
                      'Tissue': tissue, 'common_name': 'STMN2'}, index=[0]).to_csv(raw / path, sep='\t', index=False)
    for path, group in build.DE.values():
        de_table(group).to_csv(raw / path, sep='\t', index=False)
    path = tmp_path_factory.mktemp('data') / 'cgnd.sqlite'
    build.build(raw, path, block=2)  # small block exercises the blockwise sum
    return path
