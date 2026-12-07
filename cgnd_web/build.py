"""Precompute the per-gene lookup database from raw_data.

    python -m cgnd_web.build [raw_data] [data/cgnd.sqlite]
"""
import argparse
import ast
import sqlite3
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats

from .store import MATRICES, matrix_path

SPATIAL = 'expression/PHA_ALL_SPATIAL_BULK.h5ad'
BULK = 'expression/PHA_RNASEQ_2020A.h5ad'
SN = 'expression/PHA_ALL_2026_03_16_BULK.h5ad'  # snRNA-seq pseudobulk per subject, tissue and cell subtype
MODULES = 'modules/ALL_MODULES.tsv'  # each gene's module in each class (an independent spatial clustering)
ONTOLOGY = 'modules/SPATIAL_MODULE_ONTOLOGY.tsv.gz'  # g:Profiler results per module, significant terms only
# Module scores, one layer per class, min-max scaled per module: dataset -> (file, column of the scored unit,
# file whose obs give each Subject ID's diagnosis)
SCORES = {'spatial': ('modules/AGGREGATE_MODULE_SCORES.h5ad', 'AAR', SPATIAL),
          'sn': ('modules/AGGREGATE_SNRNA_MODULE_SCORES.h5ad', 'Cell_Type', SN)}
# Spatial score tissue names -> expression names (the snRNA ones already match)
SCORE_TISSUES = {'Motor_Cortex': 'Cortex_Motor'}
MIN_N = 3  # subjects in each group for a t-test
GENERIC_TERMS = 'modules/filter_ontologies.py'  # FILTER_ONTOLOGIES: broad GO terms left out of enrichment
# Left out of module profiles: not drawn, and their low counts would dominate every gene's z-score
MODULE_SKIP = ['Pia', 'Meninges']
# Bulk Sample Source -> DESeq tissue; other sources only appear in the PCA
BULK_TISSUES = {
    'Cerebellum': 'Cerebellum',
    'Frontal_Cortex': 'Frontal Cortex', 'Cortex_Frontal_BA44': 'Frontal Cortex', 'Cortex_Frontal_BA46': 'Frontal Cortex',
    'Cortex_Motor_BA4': 'Motor Cortex', 'Cortex_Motor_Lateral': 'Motor Cortex', 'Cortex_Motor_Medial': 'Motor Cortex',
    'Spinal_Cord_Cervical': 'Spinal Cord', 'Spinal_Cord_Lumbar': 'Spinal Cord', 'Spinal_Cord_Thoracic': 'Spinal Cord',
    'Spinal_Cord_Unspecified': 'Spinal Cord',
}
# Non-ALS bulk groups by Subject_Group, as in the DESeq comparisons; other MND and pre-fALS get no group
BULK_CONTROLS = {'Non-Neurological Control': 'Control', 'Other Neurological Disorders': 'OND'}
BAYES = ['differential_expression/SPATIAL_SPLOTCH_BAYES_FACTORS.tsv.gz',  # ALS
         'differential_expression/SPATIAL_SPLOTCH_ALSCI_BAYES_FACTORS.tsv.gz']
# dataset -> (file, column holding the group each row compares)
DE = {
    'bulk': ('differential_expression/RNASEQ_DESEQ.tsv.gz', 'ALS_Diagnosis'),
    'sn_coarse': ('differential_expression/SNRNASEQ_COARSE_DESEQ.tsv.gz', 'Cell_Type'),
    'sn_fine': ('differential_expression/SNRNASEQ_FINE_DESEQ.tsv.gz', 'Cell_Subtype'),
}
INDEXES = """
CREATE UNIQUE INDEX genes_gene ON genes(gene);
CREATE INDEX genes_symbol ON genes(symbol COLLATE NOCASE);
CREATE INDEX spatial_gene ON spatial(gene);
CREATE INDEX bf_gene ON bf(gene);
CREATE INDEX de_gene ON de(gene, dataset);
CREATE INDEX modules_gene ON modules(gene);
CREATE INDEX module_spatial_module ON module_spatial(cls, module);
CREATE INDEX enrichment_module ON enrichment(cls, module, source, p_value);
CREATE INDEX module_stats_module ON module_stats(dataset, cls, module);
""" + ''.join(f'CREATE UNIQUE INDEX {m}_genes_gene ON {m}_genes(gene);\n' for m in MATRICES)


def spatial_means(path, block=256):
    """Mean log2(CPM + 1) of every gene per tissue/region/diagnosis in long format, the gene symbols,
    and the number of tissues (not arrays) per tissue/diagnosis.

    X is dense and stored row-major, so it is read in row blocks and summed per group.
    """
    a = ad.read_h5ad(path, backed='r')
    groups = a.obs.groupby(['Tissue', 'AAR', 'Diagnosis'], observed=True)
    sizes = groups.size()
    onehot = (groups.ngroup().to_numpy() == np.arange(len(sizes))[:, None]).astype(float)
    sums = np.zeros((len(sizes), a.n_vars))
    for i in range(0, a.n_obs, block):
        sums += onehot[:, i:i + block] @ np.log2(a.X[i:i + block] + 1)
    means = pd.DataFrame(sums / sizes.to_numpy()[:, None], index=sizes.index,
                         columns=pd.Index(a.var_names, name='gene'))
    long = means.stack().rename('value').reset_index()
    long.columns = ['tissue', 'region', 'diagnosis', 'gene', 'value']
    genes = a.var['common_name'].rename('symbol').rename_axis('gene').reset_index()
    samples = a.obs.groupby(['Tissue', 'Diagnosis'], observed=True)['Internal tissue ID'].nunique()
    samples = samples.rename('n').reset_index().set_axis(['tissue', 'diagnosis', 'n'], axis=1)
    return long, genes, samples


def bulk(path, block=256):
    """Bulk log2(CPM + 1) as a genes x samples float32 matrix, so one gene is one contiguous row,
    plus the sample table (tissue, group, PCs) in column order, PCA variance ratios and gene rows."""
    a = ad.read_h5ad(path, backed='r')
    matrix = np.empty((a.n_vars, a.n_obs), dtype=np.float32)
    for i in range(0, a.n_obs, block):
        matrix[:, i:i + block] = np.log2(a.X[i:i + block] + 1).T
    o, pcs = a.obs, a.obsm['X_pca']
    samples = pd.DataFrame({
        'idx': range(a.n_obs), 'sample': o.index, 'source': o['Sample Source'].astype(str),
        'tissue': o['Sample Source'].astype(str).map(BULK_TISSUES),
        'grp': np.where(o.Diagnosis == 'ALS', 'ALS', o.Subject_Group.astype(str).map(BULK_CONTROLS)),
        'pc1': pcs[:, 0], 'pc2': pcs[:, 1]})
    variance = pd.DataFrame({'pc': range(1, pcs.shape[1] + 1), 'variance_ratio': a.uns['pca']['variance_ratio']})
    return matrix, samples, variance


def sn(path, block=256):
    """snRNA-seq pseudobulk log2(CPM + 1) as genes x samples matrices with their sample tables:
    sn_fine is per cell subtype as stored; sn_coarse sums each sample's subtypes into its cell type.

    X is counts / X_size_factor (X_subset_counts / 1e6), so cell types are normalised the same way:
    summed counts over summed subset counts.
    """
    a = ad.read_h5ad(path, backed='r')
    o = a.obs
    groups = o.groupby(['Subject ID', 'Tissue Type', 'Tissue', 'Diagnosis', 'Cell_Type'], observed=True)
    keys = groups.size().index.to_frame(index=False)
    onehot = (groups.ngroup().to_numpy() == np.arange(len(keys))[:, None]).astype(float)
    size_factor = o.X_size_factor.to_numpy()[:, None]
    fine = np.empty((a.n_vars, a.n_obs), dtype=np.float32)
    counts = np.zeros((len(keys), a.n_vars))
    for i in range(0, a.n_obs, block):
        x = a.X[i:i + block]
        fine[:, i:i + block] = np.log2(x + 1).T
        counts += onehot[:, i:i + block] @ (x * size_factor[i:i + block])
    cpm = counts / (onehot @ o.X_subset_counts.to_numpy())[:, None] * 1e6
    coarse = np.log2(cpm + 1).T.astype(np.float32)

    def table(d, cell):
        return pd.DataFrame({'idx': range(len(d)), 'tissue': d.Tissue.astype(str).to_numpy(),
                             'grp': d.Diagnosis.astype(str).to_numpy(), 'cell': d[cell].astype(str).to_numpy(),
                             'cell_type': d.Cell_Type.astype(str).to_numpy()})
    return {'sn_coarse': (coarse, table(keys, 'Cell_Type')), 'sn_fine': (fine, table(o, 'Cell_Subtype'))}


def gene_rows(path):
    """Each gene's row in that file's matrix, and its symbol."""
    var = ad.read_h5ad(path, backed='r').var
    return (pd.DataFrame({'gene': var.index, 'idx': range(len(var))}),
            var['common_name'].rename('symbol').rename_axis('gene').reset_index())


def load_de(path, group):
    d = pd.read_csv(path, sep='\t')
    de = pd.DataFrame({'gene': d.Gene, 'tissue': d.Tissue, 'grp': d[group], 'base_mean': d.baseMean,
                       'l2fc': d.log2FoldChange, 'pvalue': d.pvalue, 'padj': d.padj})
    return de, d[['Gene', 'common_name']].set_axis(['gene', 'symbol'], axis=1)


def modules(path, spatial):
    """Module membership (gene, cls, module), and each module's spatial profile: the mean over its genes of
    their control expression z-scored across the regions of each tissue."""
    m = pd.read_csv(path, sep='\t').set_axis(['gene', 'cls', 'module'], axis=1)
    c = spatial[(spatial.diagnosis == 'Control') & ~spatial.region.isin(MODULE_SKIP)]
    wide = c.set_index(['gene', 'tissue', 'region']).value.unstack(['tissue', 'region'])
    # regions x genes per tissue; a gene flat across a tissue gets NaN there, which the mean skips
    z = wide.T.groupby(level='tissue').transform(lambda x: (x - x.mean()) / x.std()).T
    profiles = z.reindex(m.gene).groupby([m.cls.to_numpy(), m.module.to_numpy()]).mean().rename_axis(['cls', 'module'])
    return m, profiles.stack(['tissue', 'region'], future_stack=True).dropna().rename('value').reset_index()


def module_scores(path, unit, metadata):
    """Every module's score per subject, tissue and unit (region or cell type) in long format, with the subject's
    diagnosis from the metadata file's obs. A class's layer is NaN for module ids it lacks, which are dropped."""
    a = ad.read_h5ad(path)
    diagnosis = ad.read_h5ad(metadata, backed='r').obs.groupby('Subject ID', observed=True).Diagnosis.first()
    rows = pd.MultiIndex.from_arrays([a.obs['Subject ID'].astype(str), a.obs.Tissue.astype(str).replace(SCORE_TISSUES),
                                      a.obs[unit].astype(str)], names=['subject', 'tissue', 'unit'])
    long = pd.concat({cls: pd.DataFrame(np.asarray(a.layers[cls]), index=rows, columns=a.var_names.astype(int))
                      .rename_axis(columns='module').stack().rename('score')
                      for cls in a.layers if cls is not None}, names=['cls'])  # None: the empty X
    long = long.dropna().reset_index()  # stack keeps NaN
    long['diagnosis'] = long.subject.map(diagnosis.astype(str))
    return long[['cls', 'module', 'subject', 'diagnosis', 'tissue', 'unit', 'score']]


def module_stats(scores):
    """Per module, tissue, unit and diagnosis: subjects (n) and mean score; for each other diagnosis against
    controls, log2 of the ratio of means and Welch's t-test p (at least MIN_N subjects a side), with padj
    Benjamini-Hochberg over every test in the table."""
    keys = ['cls', 'module', 'tissue', 'unit']
    g = scores.groupby([*keys, 'diagnosis']).score.agg(n='size', mean='mean', var='var').reset_index()
    t = g.merge(g[g.diagnosis == 'Control'].drop(columns='diagnosis'), on=keys, how='left', suffixes=('', '_c'))
    case = t.diagnosis != 'Control'
    a, b = t['var'] / t.n, t.var_c / t.n_c
    with np.errstate(divide='ignore', invalid='ignore'):
        welch = (t['mean'] - t.mean_c) / np.sqrt(a + b)
        df = (a + b) ** 2 / (a ** 2 / (t.n - 1) + b ** 2 / (t.n_c - 1))
        l2fc = np.log2(t['mean'] / t.mean_c)
    t['p'] = pd.Series(2 * stats.t.sf(np.abs(welch), df), t.index).where(case & (t.n >= MIN_N) & (t.n_c >= MIN_N))
    t['l2fc'] = l2fc.where(case & np.isfinite(l2fc))
    tested = t.p.notna()
    t.loc[tested, 'padj'] = stats.false_discovery_control(t.p[tested])
    return t[[*keys, 'diagnosis', 'n', 'mean', 'l2fc', 'p', 'padj']]


def generic_terms(path):
    """The FILTER_ONTOLOGIES list from a Python file, read as data: raw_data is never executed."""
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and [t.id for t in node.targets] == ['FILTER_ONTOLOGIES']:
            return set(ast.literal_eval(node.value))
    raise ValueError(f'{path}: no FILTER_ONTOLOGIES list')


def enrichment(path, generic=()):
    """g:Profiler terms enriched in each module, less the generic ones: (cls, module, source, term, name, p_value,
    term_size, intersection_size); p_value is g:Profiler's multiple-testing adjusted p."""
    cols = {'Spatial_Module_Category': 'cls', 'Spatial_Module': 'module', 'source': 'source', 'native': 'term',
            'name': 'name', 'p_value': 'p_value', 'term_size': 'term_size', 'intersection_size': 'intersection_size'}
    d = pd.read_csv(path, sep='\t', usecols=list(cols)).rename(columns=cols)[list(cols.values())]
    return d[~d.term.isin(generic)]


def build(raw, db, block=256):
    raw, db = Path(raw), Path(db)
    spatial, genes, samples = spatial_means(raw / SPATIAL, block)
    names = [genes]
    print(f'spatial: {len(spatial):,} region means')
    module_genes, module_spatial = modules(raw / MODULES, spatial)
    print(f'modules: {module_genes.groupby("cls").module.nunique().to_dict()}')
    terms = enrichment(raw / ONTOLOGY, generic_terms(raw / GENERIC_TERMS))
    print(f'enrichment: {len(terms):,} terms')
    scores = pd.concat(module_stats(module_scores(raw / f, unit, raw / meta)).assign(dataset=name)
                       for name, (f, unit, meta) in SCORES.items())
    print(f'module stats: {scores.groupby("dataset").p.count().to_dict()} tests')

    # Each per-sample matrix goes to a temp file now, to free its memory, and into place with the database.
    db.parent.mkdir(parents=True, exist_ok=True)
    tables, moves = [], []

    def save(name, matrix, samples_, source):
        tmp = matrix_path(db, name).with_suffix('.tmp.npy')
        np.save(tmp, matrix)
        moves.append((tmp, matrix_path(db, name)))
        rows, symbols = gene_rows(raw / source)
        tables.extend([(f'{name}_samples', samples_), (f'{name}_genes', rows)])
        names.append(symbols)
        print(f'{name}: {len(samples_):,} samples')

    matrix, bulk_samples, bulk_pca = bulk(raw / BULK, block)
    save('bulk', matrix, bulk_samples, BULK)
    for name, (matrix, samples_) in sn(raw / SN, block).items():
        save(name, matrix, samples_, SN)
    del matrix

    bf = pd.concat(pd.read_csv(raw / f, sep='\t') for f in BAYES)
    names.append(bf[['gene_id', 'common_name']].set_axis(['gene', 'symbol'], axis=1))
    bf = bf.rename(columns={'gene_id': 'gene', 'Tissue': 'tissue', 'Region': 'region',
                            'Diagnosis': 'diagnosis', 'BF': 'bf'})
    bf = bf[['gene', 'tissue', 'region', 'diagnosis', 'bf', 'l2fc']]

    de = []
    for name, (path, group) in DE.items():
        d, n = load_de(raw / path, group)
        de.append(d.assign(dataset=name))
        names.append(n)
        print(f'{name}: {len(d):,} DE rows')

    genes = pd.concat(names).drop_duplicates('gene')
    genes['symbol'] = genes.symbol.fillna(genes.gene)

    # Write to temp files so a running server never sees a half-built database.
    tmp = db.with_suffix('.tmp')
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    for table, df in [('genes', genes), ('spatial', spatial), ('samples', samples), ('bf', bf), ('de', pd.concat(de)),
                      ('bulk_pca', bulk_pca), ('modules', module_genes), ('module_spatial', module_spatial),
                      ('enrichment', terms), ('module_stats', scores), *tables]:
        df.to_sql(table, con, index=False)
    con.executescript(INDEXES)
    con.close()
    for src, dst in moves:
        src.replace(dst)
    tmp.replace(db)
    print(f'{len(genes):,} genes -> {db}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('raw', nargs='?', default='raw_data')
    p.add_argument('db', nargs='?', default='data/cgnd.sqlite')
    build(**vars(p.parse_args()))
