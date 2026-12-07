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
        self.modules = self._df('SELECT gene, cls, module FROM modules')  # small, and every module figure uses it all
        self.module_sizes = self.modules.groupby(['cls', 'module']).size()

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

    def gene_modules(self, gene):
        """{module class: module} for every class that put this gene in a module."""
        return dict(self.con.execute('SELECT cls, module FROM modules WHERE gene = ?', (gene,)).fetchall())

    def module_spatial(self, gene):
        """Spatial profiles (cls, module, tissue, region, value) of the modules holding this gene."""
        return self._df('SELECT s.cls, s.module, s.tissue, s.region, s.value FROM modules m '
                        'JOIN module_spatial s USING (cls, module) WHERE m.gene = ?', gene)

    def module_stats(self, dataset, cls, module):
        """The module's score statistics in one dataset ('spatial' or 'sn') per tissue, unit (region or cell type)
        and diagnosis: subjects, mean, and against controls log2FC, Welch p and BH padj."""
        d = self._df('SELECT tissue, unit, diagnosis, n, mean, l2fc, p, padj FROM module_stats '
                     'WHERE dataset = ? AND cls = ? AND module = ?', dataset, cls, module)
        return d.astype({'l2fc': float, 'p': float, 'padj': float})  # all NULL (nothing tested) reads as None

    def _enrichment(self, select, cls, module, sources, max_size, tail='', *args):
        """Rows of a module's terms from the given sources, of at most max_size genes (0: any size)."""
        marks = ', '.join('?' * len(sources))
        return self._df(f'SELECT {select} FROM enrichment WHERE cls = ? AND module = ? AND source IN ({marks}) '
                        f'AND (? = 0 OR term_size <= ?) {tail}', cls, module, *sources, max_size, max_size, *args)

    def enrichment(self, cls, module, sources, max_size=0, limit=20, offset=0):
        """A page of the module's terms, most significant first (ties by term, so pages never overlap)."""
        return self._enrichment('source, term, name, p_value, term_size, intersection_size', cls, module, sources,
                                max_size, 'ORDER BY p_value, term LIMIT ? OFFSET ?', limit, offset)

    def enrichment_count(self, cls, module, sources, max_size=0):
        return int(self._enrichment('count(*) AS n', cls, module, sources, max_size).n[0])

    def de(self, gene, dataset):
        return self._df('SELECT tissue, grp, base_mean, l2fc, pvalue, padj FROM de WHERE gene = ? AND dataset = ?',
                        gene, dataset)
