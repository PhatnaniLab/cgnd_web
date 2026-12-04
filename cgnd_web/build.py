"""Precompute the per-gene lookup database from raw_data.

    python -m cgnd_web.build [raw_data] [data/cgnd.sqlite]
"""
import argparse
import sqlite3
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from .store import MATRICES, matrix_path

SPATIAL = 'expression/PHA_ALL_SPATIAL_BULK.h5ad'
BULK = 'expression/PHA_RNASEQ_2020A.h5ad'
SN = 'expression/PHA_ALL_2026_03_16_BULK.h5ad'  # snRNA-seq pseudobulk per subject, tissue and cell subtype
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


def build(raw, db, block=256):
    raw, db = Path(raw), Path(db)
    spatial, genes, samples = spatial_means(raw / SPATIAL, block)
    names = [genes]
    print(f'spatial: {len(spatial):,} region means')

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
                      ('bulk_pca', bulk_pca), *tables]:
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
