"""A tiny synthetic raw_data tree, built once into a database for all tests."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from cgnd_web import build, plots

GENES = pd.DataFrame({'common_name': ['STMN2', 'DUP', 'DUP', 'GFAP']},
                     index=['ENSG01', 'ENSG02', 'ENSG03', 'ENSG04'])
OBS = pd.DataFrame({'Tissue': ['Spinal_Cord'] * 3 + ['Cortex_Motor'] * 2,
                    'AAR': ['Vent_Horn', 'Vent_Horn', 'Cent_Can', 'Layer_5', 'Layer_5'],
                    'Diagnosis': ['ALS', 'ALS', 'Control', 'ALS', 'Control'],
                   'Internal tissue ID': ['T1', 'T1', 'T2', 'T3', 'T4'],  # s0, s1: two arrays of one tissue
                   'Subject ID': ['A', 'A', 'B', 'A', 'C']},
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
# Every class puts ENSG01 and ENSG02 together, except the last, which splits them; GFAP (ENSG04) is in no module
MODULES = pd.DataFrame([(g, c, m) for c in plots.MODULE_CLASSES
                        for g, m in [('ENSG01', 1), ('ENSG02', 1), ('ENSG03', 2)]],
                       columns=['id', 'Module_Class', 'Module'])
MODULES.loc[MODULES.index[-2], 'Module'] = 2
LSC = 'Barretto_LSC_Spatial_Module'
# g:Profiler output for LSC module 1: a generic root term (filtered out), one huge GO:BP term, two smaller ones,
# a Reactome term, and a TF motif (not in 'all')
ONTOLOGY = pd.DataFrame({
    'source': ['GO:BP', 'GO:BP', 'GO:BP', 'GO:BP', 'REAC', 'TF'],
    'native': ['GO:0008150', 'GO:1', 'GO:2', 'GO:3', 'REAC:1', 'TF:1'],
    'name': ['biological_process', 'cellular process', 'axon guidance', 'synapse assembly', 'Axon guidance', 'motif'],
    'p_value': [1e-80, 1e-50, 1e-5, 1e-3, 1e-4, 1e-90], 'significant': True,
    'term_size': [17000, 16000, 300, 100, 500, 15000],
    'query_size': 2, 'intersection_size': 2, 'effective_domain_size': 100, 'Spatial_Module': 1,
    'Spatial_Module_Category': LSC})
# Spatial module scores per subject x tissue x region, a layer per class over module ids 0-2; no class has module 0
# (NaN). Module 1: A (ALS) and B (Control) in the ventral horn (0.2, 0.6), A in motor layer 5 (1.0), A in
# hippocampus (0.5). snRNA-seq: the same per subject x tissue x cell type, A and B spinal astrocytes.
SCORES_OBS = pd.DataFrame({'Subject ID': ['A', 'B', 'A', 'A'],
                           'Tissue': ['Spinal_Cord', 'Spinal_Cord', 'Motor_Cortex', 'Hippocampus'],
                           'AAR': ['Vent_Horn', 'Vent_Horn', 'Layer_5', 'CA4']}, index=[f'm{i}' for i in range(4)])
SCORES = np.array([[np.nan, 0.2, 0.0], [np.nan, 0.6, 1.0], [np.nan, 1.0, 0.3], [np.nan, 0.5, 0.5]])
SN_SCORES_OBS = pd.DataFrame({'Subject ID': ['A', 'B'], 'Tissue': 'Spinal_Cord', 'Cell_Type': 'Astrocyte'},
                             index=['c0', 'c1'])
# Sample QC. Arrays: tissue and diagnosis come from the spatial expression obs (T1 is ALS there, T3 Cortex_Motor).
# Libraries: subject A's astrocytes pool to 4 nuclei, mean counts (1000 + 3 * 2000) / 4, mt (0.1 + 3 * 0.2) / 4.
# T2's pia is never drawn but counts towards its vent horn's proportion (200 / 250).
ARRAY_META = pd.DataFrame({
    'Subject ID': ['A', 'A', 'B', 'B', 'A'], 'Internal tissue ID': ['T1', 'T1', 'T2', 'T2', 'T3'], 'Array': 'A',
    'Tissue': ['Spinal_Cord'] * 4 + ['Motor_Cortex'], 'AAR': ['Vent_Horn', 'Cent_Can', 'Vent_Horn', 'Pia', 'Layer_5'],
    'Diagnosis': ['ALS Spectrum MND, Other Neurological Disorders'] * 2 + ['Non-neurological control'] * 2 + ['ALS'],
    'Sex': ['M', 'M', 'F', 'F', 'M'], 'Age at Death': [60.0, 60.0, 70.0, 70.0, 60.0],
    'PMI': [12.0, 12.0, np.nan, np.nan, 12.0], 'n_counts': [2000., 1000., 3000., 100., 500.],
    'n_spots': [100, 10, 200, 50, 50], 'mt_fraction': [0.2, 0.3, 0.1, 0.4, 0.25]})
# B's spinal inhibitory neurons are never drawn (plots.METADATA_SN_HIDE).
LIBRARY_META = pd.DataFrame({
    'Subject ID': ['A', 'A', 'A', 'B', 'B'], 'library_name': ['L1', 'L1', 'L1', 'L2', 'L2'],
    'Tissue Type': 'Spinal_Cord_Lumbar', 'Tissue': 'Spinal_Cord',
    'Cell_Type': ['Astrocyte', 'Astrocyte', 'Doublet', 'Astrocyte', 'Inhibitory neuron'],
    'Cell_Subtype': ['AST1', 'AST2', 'DBLT', 'AST1', 'SST'],
    'Diagnosis': ['ALS-FTD'] * 3 + ['Non-neurological control'] * 2,
    'Sex': ['F'] * 3 + ['M'] * 2, 'Age at Death': [50.0] * 3 + [40.0] * 2, 'PMI': [8.0] * 3 + [np.nan] * 2,
    'n_counts': [1000., 2000., 5000., 500., 800.], 'n_spots': [1, 3, 2, 4, 4],
    'mt_fraction': [0.1, 0.2, 0.05, 0.3, 0.1]})
# T1's spots again in the simple spinal regions
SIMPLE_META = ARRAY_META.iloc[:2].drop(columns='AAR').assign(AAR_SIMPLE=['Gray_Matter', 'Central_Canal'])
# Marker dot plots: X = mean expression, nonzeros of n_cells. Pia is never drawn; nor are heat-shock subtypes, GC
# outside the hippocampus, or spinal cord inhibitory neurons.
DOT_X = np.array([[1., 0, 0, 2], [3, 0, 0, 1], [0, 0, 0, 0], [5, 0, 0, 5]])
DOT_NONZEROS = np.array([[2., 0, 0, 10], [20, 0, 0, 10], [0, 0, 0, 0], [4, 0, 0, 4]])
DOT_SPATIAL = pd.DataFrame({'Tissue': ['Spinal_Cord'] * 3 + ['Frontal_Cortex'],
                            'AAR': ['Cent_Can', 'Vent_Horn', 'Pia', 'Layer_1'], 'n_counts': 100,
                            'n_cells': [10, 20, 5, 4]})
DOT_SN_COARSE = pd.DataFrame({'Tissue': ['Spinal_Cord', 'Spinal_Cord', 'Cortex_Motor', 'Spinal_Cord'],
                              'Cell_Type': ['Microglia', 'Astrocyte', 'Excitatory neuron', 'Inhibitory neuron'],
                              'n_counts': 100, 'n_cells': [10, 20, 5, 4]})
DOT_SN_FINE = DOT_SN_COARSE.assign(Tissue=['Spinal_Cord', 'Spinal_Cord', 'Cortex_Motor', 'Hippocampus'],
                                   Cell_Type=['Microglia', 'Astrocyte', 'Excitatory neuron', 'Excitatory neuron'],
                                   Cell_Subtype=['MIG1', 'AST HEATSHOCK', 'GC', 'GC'])
# Projections. Nuclei: the doublet has no clean projection (NaN), so it is left out; astrocytes and microglia also
# have their own (ast_*, mig_*: the clean coordinates + 100, NaN for other nuclei). Spots: tissue from the spatial
# expression obs by Internal tissue ID (T1, T2 spinal cord, T3, T4 motor cortex), whatever the file's Tissue Type,
# and so are diagnoses (nuclei: from the pseudobulk obs by Subject ID);
# spinal regions pooled (Vent_Horn -> Gray_matter, Dors_Edge -> Edge); the spot in no region is left out.
PROJ_SN_OBS = pd.DataFrame({'Cell_Type': ['Astrocyte', 'Doublet', 'Microglia', 'Astrocyte'],
                            'Cell_Subtype': ['AST REACTIVE', 'DBLT', 'MIG1', 'AST HOMEOSTATIC'],
                            'Tissue': ['Spinal_Cord', 'Spinal_Cord', 'Cortex_Motor', 'Cortex_Motor'],
                            'Subject ID': ['A', 'A', 'B', 'A']}, index=[f'p{i}' for i in range(4)])
PROJ_SN_XY = np.array([[0., 1], [np.nan, np.nan], [2, 3], [4, 5]])
PROJ_SN_OWN = {prefix: np.where((PROJ_SN_OBS.Cell_Type == cell_type).to_numpy()[:, None], PROJ_SN_XY + 100, np.nan)
               for cell_type, prefix in [('Astrocyte', 'ast'), ('Microglia', 'mig')]}
PROJ_SPATIAL_OBS = pd.DataFrame({'AAR': ['Vent_Horn', None, 'Dors_Edge', 'Layer_5', 'Pia'],
                                 'Internal tissue ID': ['T1', 'T1', 'T2', 'T3', 'T4'],
                                 'Array': ['A', 'A', 'B', 'A', 'A'], 'Tissue Type': 'Frontal_Cortex',
                                 'Subject ID': ['A', 'A', 'B', 'A', 'C']}, index=[f'q{i}' for i in range(5)])
PROJ_SPATIAL_XY = np.arange(10.).reshape(5, 2)


GENERIC = """FILTER_ONTOLOGIES = [
    'GO:0008150',  # biological_process
    'GO:0008150'
]
"""


def de_table(group, **extra):
    return pd.DataFrame({'baseMean': 10.0, 'log2FoldChange': [1.5, -0.5], 'pvalue': 1e-4, 'padj': [0.01, 0.2],
                         group: ['ALS', 'OND'], 'Gene': 'ENSG01', 'common_name': 'STMN2',
                         'Tissue': ['Spinal Cord', 'Spinal Cord'], **extra})


@pytest.fixture(scope='session')
def db(tmp_path_factory):
    raw = tmp_path_factory.mktemp('raw')
    (raw / 'expression').mkdir()
    (raw / 'differential_expression').mkdir()
    (raw / 'modules').mkdir()
    (raw / 'library_metadata').mkdir()
    (raw / 'projections').mkdir()
    variance = {'variance_ratio': np.array([0.3, 0.1, 0.05])}
    own = {f'{p}_{kind}': xy if kind == 'umap' else -xy for p, xy in PROJ_SN_OWN.items() for kind in ['umap', 'pca']}
    ad.AnnData(obs=PROJ_SN_OBS, obsm={'clean_umap': PROJ_SN_XY, 'clean_pca': -PROJ_SN_XY, **own},
               uns={'clean_pca': variance, 'ast_pca': {'variance_ratio': np.array([0.5, 0.2])}, 'mig_pca': variance}
               ).write_h5ad(raw / build.PROJECTION_FILES['sn']['path'])
    ad.AnnData(obs=PROJ_SPATIAL_OBS, obsm={'X_umap': PROJ_SPATIAL_XY, 'X_pca': -PROJ_SPATIAL_XY}, uns={'pca': variance}
               ).write_h5ad(raw / build.PROJECTION_FILES['spatial']['path'])
    ARRAY_META.to_csv(raw / build.ARRAYS, sep='\t', index=False)
    LIBRARY_META.to_csv(raw / build.LIBRARIES, sep='\t', index=False)
    SIMPLE_META.to_csv(raw / build.SIMPLE_ARRAYS, sep='\t', index=False)
    MODULES.to_csv(raw / build.MODULES, sep='\t', index=False)
    ONTOLOGY.to_csv(raw / build.ONTOLOGY, sep='\t')  # unnamed index column, as in the real file
    (raw / build.GENERIC_TERMS).write_text(GENERIC)
    for (path, _, _), obs, x in [(build.SCORES['spatial'], SCORES_OBS, SCORES),
                                 (build.SCORES['sn'], SN_SCORES_OBS, SCORES[:2])]:
        ad.AnnData(np.zeros_like(x), obs=obs, var=pd.DataFrame(index=['0', '1', '2']),
                   layers={c: x for c in plots.MODULE_CLASSES}).write_h5ad(raw / path)
    ad.AnnData(X, obs=OBS, var=GENES).write_h5ad(raw / build.SPATIAL)
    ad.AnnData(BULK_X, obs=BULK_OBS, var=GENES, obsm={'X_pca': np.arange(8.).reshape(4, 2)},
               uns={'pca': {'variance_ratio': np.array([0.6, 0.2])}}).write_h5ad(raw / build.BULK)
    ad.AnnData(SN_X, obs=SN_OBS, var=GENES).write_h5ad(raw / build.SN)
    for name, obs in [('spatial', DOT_SPATIAL), ('sn_coarse', DOT_SN_COARSE), ('sn_fine', DOT_SN_FINE)]:
        ad.AnnData(DOT_X, obs=obs.set_axis(list(map(str, range(4)))), var=GENES,
                   layers={'nonzeros': DOT_NONZEROS}).write_h5ad(raw / build.DOT_FILES[name][0])
    for path, dx, tissue, region in zip(build.BAYES, ['ALS', 'ALSci'], ['Spinal_Cord_Lumbar', 'Cortex_Frontal_BA44'],
                                        ['Vent_Horn', 'Layer_5']):
        pd.DataFrame({'Region': region, 'gene_id': 'ENSG01', 'BF': 5.0, 'l2fc': 1.0, 'Diagnosis': dx,
                      'Tissue': tissue, 'common_name': 'STMN2'}, index=[0]).to_csv(raw / path, sep='\t', index=False)
    for path, group in build.DE.values():
        de_table(group).to_csv(raw / path, sep='\t', index=False)
    path = tmp_path_factory.mktemp('data') / 'cgnd.sqlite'
    build.build(raw, path, block=2)  # small block exercises the blockwise sum
    return path
