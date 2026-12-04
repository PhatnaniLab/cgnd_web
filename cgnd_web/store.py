"""Read-only queries against the database made by cgnd_web.build."""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


MATRICES = ['bulk', 'sn_coarse', 'sn_fine']  # per-sample log2(CPM + 1), genes x samples, beside the database


def matrix_path(db, name):
    return Path(db).with_suffix(f'.{name}.npy')


class Store:
    def __init__(self, path):
        uri = Path(path).resolve().as_uri() + '?mode=ro'
        self.con = sqlite3.connect(uri, uri=True, check_same_thread=False)
        # memory-mapped: a gene's row is read from disk only when asked for
        self.matrices = {m: np.load(matrix_path(path, m), mmap_mode='r') for m in MATRICES}
        self.sample_tables = {m: self._df(f'SELECT * FROM {m}_samples ORDER BY idx') for m in MATRICES}
        self.pca_variance = self._df('SELECT variance_ratio FROM bulk_pca ORDER BY pc').variance_ratio.tolist()

    def _df(self, sql, *args):
        return pd.read_sql_query(sql, self.con, params=args)

    def find(self, q):
        """(gene, symbol) pairs whose Ensembl id or symbol is q, ignoring case."""
        q = q.strip()
        return self.con.execute(
            'SELECT gene, symbol FROM genes WHERE gene = upper(?) OR symbol = ? COLLATE NOCASE ORDER BY gene',
            (q, q)).fetchall()

    def suggest(self, prefix, limit=20):
        """Symbols starting with prefix, shortest first."""
        like = prefix.strip().replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_') + '%'
        rows = self.con.execute(
            "SELECT DISTINCT symbol FROM genes WHERE symbol LIKE ? ESCAPE '\\' ORDER BY length(symbol), symbol LIMIT ?",
            (like, limit))
        return [r[0] for r in rows]

    def symbol(self, gene):
        row = self.con.execute('SELECT symbol FROM genes WHERE gene = ?', (gene,)).fetchone()
        return row and row[0]

    def spatial(self, gene):
        return self._df('SELECT tissue, region, diagnosis, value FROM spatial WHERE gene = ?', gene)

    def samples(self):
        """Number of tissues per spatial tissue/diagnosis."""
        return self._df('SELECT tissue, diagnosis, n FROM samples')

    def bf(self, gene):
        return self._df('SELECT tissue, region, diagnosis, bf, l2fc FROM bf WHERE gene = ?', gene)

    def expression(self, matrix, gene):
        """The matrix's samples with this gene's log2(CPM + 1) as 'value', or None if it was not measured."""
        row = self.con.execute(f'SELECT idx FROM {matrix}_genes WHERE gene = ?', (gene,)).fetchone()
        return row and self.sample_tables[matrix].assign(value=self.matrices[matrix][row[0]])

    def de(self, gene, dataset):
        return self._df('SELECT tissue, grp, base_mean, l2fc, pvalue, padj FROM de WHERE gene = ? AND dataset = ?',
                        gene, dataset)
