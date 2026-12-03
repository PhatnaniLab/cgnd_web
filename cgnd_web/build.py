"""Precompute the per-gene lookup database from raw_data.

    python -m cgnd_web.build [raw_data] [data/cgnd.sqlite]
"""
import argparse
import sqlite3
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

SPATIAL = 'expression/PHA_ALL_SPATIAL_BULK.h5ad'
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
"""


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

    # Write to a temp file so a running server never sees a half-built database.
    db.parent.mkdir(parents=True, exist_ok=True)
    tmp = db.with_suffix('.tmp')
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    for table, df in [('genes', genes), ('spatial', spatial), ('samples', samples), ('bf', bf), ('de', pd.concat(de))]:
        df.to_sql(table, con, index=False)
    con.executescript(INDEXES)
    con.close()
    tmp.replace(db)
    print(f'{len(genes):,} genes -> {db}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('raw', nargs='?', default='raw_data')
    p.add_argument('db', nargs='?', default='data/cgnd.sqlite')
    build(**vars(p.parse_args()))
