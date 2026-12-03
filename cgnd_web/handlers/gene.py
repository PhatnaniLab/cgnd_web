from concurrent.futures import ThreadPoolExecutor

from tornado.escape import url_escape
from tornado.ioloop import IOLoop
from tornado.web import HTTPError

from .. import plots
from . import BaseHandler

# (dataset, heading, what each row compares)
DE_TABLES = [
    ('bulk', 'Bulk RNA-seq', 'Group'),
    ('sn_coarse', 'snRNA-seq: cell types', 'Cell type'),
    ('sn_fine', 'snRNA-seq: cell subtypes', 'Cell subtype'),
]
PLOTTER = ThreadPoolExecutor(1)  # matplotlib is not thread safe: draw one figure at a time


def grid(df):
    """Pivot a long DE table into (tissues, {group: {tissue: row}})."""
    rows = {}
    for r in df.sort_values('grp').itertuples():
        rows.setdefault(r.grp, {})[r.tissue] = r
    return sorted(df.tissue.unique()), rows


def fc_color(l2fc, lim=2):
    """Background for a log2 fold change: red up, blue down, stronger up to |lim|."""
    if l2fc != l2fc:
        return 'transparent'
    alpha = min(abs(l2fc) / lim, 1) * 0.6
    return f'rgba(214,39,40,{alpha:.2f})' if l2fc > 0 else f'rgba(31,119,180,{alpha:.2f})'


class GeneHandler(BaseHandler):
    def get(self, gene):
        symbol = self.store.symbol(gene)
        if symbol is None:  # a symbol or lower-case id: let search resolve it
            return self.redirect(f'/search?q={url_escape(gene)}')
        tables = [(title, label, *grid(self.store.de(gene, ds))) for ds, title, label in DE_TABLES]
        self.render('gene.html', gene=gene, symbol=symbol, tables=tables, fc_color=fc_color,
                    bf_sig=plots.BF_SIG, cmaps=plots.CMAPS, cmap=plots.CMAP)


class SpatialHandler(BaseHandler):
    async def get(self, gene):
        if self.store.symbol(gene) is None:
            raise HTTPError(404)
        cmap = self.get_argument('cmap', plots.CMAP)
        if cmap not in plots.CMAPS:
            raise HTTPError(400, reason=f'Unknown colormap {cmap}')
        svg = await IOLoop.current().run_in_executor(
            PLOTTER, plots.spatial_svg, self.store.spatial(gene), self.store.bf(gene), self.store.samples(), cmap)
        self.set_header('Content-Type', 'image/svg+xml')
        self.set_header('Cache-Control', 'public, max-age=86400')
        self.write(svg)
