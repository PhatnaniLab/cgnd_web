"""Read-only queries against the database made by cgnd_web.build."""
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


MATRICES = ['bulk', 'sn_coarse', 'sn_fine']  # per-sample log2(CPM + 1), genes x samples, beside the database
# Marker dot plots (matrices dots_{name}): genes x rows (tissue and region or cell (sub)type) x (mean expression,
# fraction of cells with any counts), every donor pooled
DOTS = ['spatial', 'sn_coarse', 'sn_fine']
# Sample QC tables ({name}_metadata): spatial per array and region (spatial_simple: spinal cord, broader regions),
# snRNA-seq per library and cell (sub)type
METADATA = ['spatial', 'spatial_simple', 'sn_coarse', 'sn_fine']
# UMAP and PCA of every snRNA-seq nucleus and spatial spot (matrices projection_{name}: points x (UMAP 1, UMAP 2, PC1,
# PC2; sn then the same in the nucleus's own cell type projection), and projection_{name}_codes: points x COLORINGS,
# codes into the projection_labels table), in drawing order
PROJECTIONS = ['sn', 'spatial']
COLORINGS = ['type', 'subtype', 'tissue', 'donor']  # cell type or region, cell subtype (spatial: region), tissue, donor
ALL = 'all'  # the projection of every point, rather than of one cell type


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
        self.metadata = {m: self._df(f'SELECT * FROM {m}_metadata') for m in METADATA}  # a few thousand rows each
        self.dots = {m: np.load(matrix_path(path, f'dots_{m}'), mmap_mode='r') for m in DOTS}
        self.dot_rows = {m: self._df(f'SELECT * FROM dots_{m}_samples ORDER BY idx') for m in DOTS}
        self.dot_genes = {m: dict(self.con.execute(f'SELECT gene, idx FROM dots_{m}_genes')) for m in DOTS}
        self.projections = {p: (np.load(matrix_path(path, f'projection_{p}'), mmap_mode='r'),
                                np.load(matrix_path(path, f'projection_{p}_codes'), mmap_mode='r'))
                            for p in PROJECTIONS}
        labels = self._df('SELECT dataset, color, label FROM projection_labels ORDER BY dataset, color, code')
        self.projection_labels = {k: d.label.tolist() for k, d in labels.groupby(['dataset', 'color'])}
        variance = self._df('SELECT dataset, subset, variance_ratio FROM projection_variance ORDER BY dataset, pc')
        self.projection_variance = {k: d.variance_ratio.tolist() for k, d in variance.groupby(['dataset', 'subset'])}
        # points, Control and ALS donors and (spatial; NULL for sn) their arrays, per dataset and tissue or ALL tissues
        self.projection_counts = self._df('SELECT * FROM projection_counts')
        self.data_version = self.con.execute('SELECT data_version FROM about').fetchone()[0]  # build.DATA_VERSION

    def projection_cell_types(self, name):
        """The cell types with a projection of their own, in label order."""
        return [t for t in self.projection_labels[name, 'type'] if (name, t) in self.projection_variance]

    def projection(self, name, color, cell_type=ALL):
        """(coordinates: points x (UMAP 1, UMAP 2, PC1, PC2), each point's code in this colouring, the codes' labels,
        PC1 and PC2 variance ratios) of every point, or of one cell type's nuclei in its own projection."""
        xy, codes = self.projections[name]
        color_codes, labels = codes[:, COLORINGS.index(color)], self.projection_labels[name, color]
        if cell_type == ALL:
            return xy[:, :4], color_codes, labels, self.projection_variance[name, ALL]
        rows = codes[:, COLORINGS.index('type')] == self.projection_labels[name, 'type'].index(cell_type)
        return xy[rows, 4:], color_codes[rows], labels, self.projection_variance[name, cell_type]

    def _df(self, sql, *args):
        return pd.read_sql_query(sql, self.con, params=args)

    def find(self, q):
        """(gene, symbol) pairs whose Ensembl id or symbol is q, ignoring case."""
        q = q.strip()
        return self.con.execute(
            'SELECT gene, symbol FROM genes WHERE gene = upper(?) OR symbol = ? COLLATE NOCASE ORDER BY gene',
            (q, q)).fetchall()

    def find_genes(self, text, limit):
        """The genes named in text (symbols or Ensembl ids, split at commas, semicolons and white space), in order
        and once each, as {gene: symbol}; the names that match nothing; {name: its genes} for names that match
        several (the first is taken); and whether names past the first `limit` were left out."""
        names = list(dict.fromkeys(n.upper() for n in re.split(r'[\s,;]+', text) if n))
        genes, missing, ambiguous = {}, [], {}
        for name in names[:limit]:
            found = self.find(name)
            if not found:
                missing.append(name)
                continue
            if len(found) > 1:
                ambiguous[name] = [g for g, _ in found]
            genes.setdefault(*found[0])
        return genes, missing, ambiguous, len(names) > limit

    def symbols(self, genes):
        """{gene: symbol} for these genes, in their order."""
        found = dict(self.con.execute(f'SELECT gene, symbol FROM genes WHERE gene IN ({", ".join("?" * len(genes))})',
                                      list(genes)))
        return {g: found[g] for g in genes if g in found}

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

    def dot_values(self, name, genes):
        """The dot plot's rows for each of these genes it has, with 'gene', 'mean' (expression) and 'fraction' (of
        cells with any counts), in long format."""
        rows, index, matrix = self.dot_rows[name], self.dot_genes[name], self.dots[name]
        return pd.concat([rows.assign(gene=g, mean=matrix[index[g], :, 0], fraction=matrix[index[g], :, 1])
                          for g in genes if g in index] or [rows.assign(gene='', mean=0.0, fraction=0.0)[:0]],
                         ignore_index=True)

    def gene_modules(self, gene):
        """{module class: module} for every class that put this gene in a module."""
        return dict(self.con.execute('SELECT cls, module FROM modules WHERE gene = ?', (gene,)).fetchall())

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

    def metadata_counts(self):
        """{(dataset, tissue, diagnosis): (arrays or libraries, subjects)} for 'spatial' and 'sn'."""
        return {(name, tissue, grp): (d['sample'].nunique(), d.subject.nunique())
                for name, m in [('spatial', 'spatial'), ('sn', 'sn_fine')]
                for (tissue, grp), d in self.metadata[m].groupby(['tissue', 'grp'])}

    def de(self, gene, dataset):
        return self._df('SELECT tissue, grp, base_mean, l2fc, pvalue, padj FROM de WHERE gene = ? AND dataset = ?',
                        gene, dataset)
