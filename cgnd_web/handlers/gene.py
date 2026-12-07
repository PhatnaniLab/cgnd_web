from tornado.escape import url_escape
from tornado.web import HTTPError

from .. import plots
from . import BaseHandler

# Figure name -> (draw function, *its arguments) for a store, gene, colormap and snRNA-seq tissue
FIGURES = {
    'spatial': lambda s, gene, cmap, tissue: (plots.spatial_svg, s.spatial(gene), s.bf(gene), s.samples(), cmap),
    'pca': lambda s, gene, cmap, tissue: (plots.pca_svg, s.expression('bulk', gene), s.pca_variance, cmap),
    'bulk': lambda s, gene, cmap, tissue: (plots.bulk_svg, s.expression('bulk', gene), s.de(gene, 'bulk')),
    'sn_coarse': lambda s, gene, cmap, tissue: (
        plots.sn_svg, s.expression('sn_coarse', gene), s.de(gene, 'sn_coarse'), tissue),
    'sn_fine': lambda s, gene, cmap, tissue: (
        plots.sn_svg, s.expression('sn_fine', gene), s.de(gene, 'sn_fine'), tissue),
    'module_overlap': lambda s, gene, cmap, tissue: (plots.module_overlap_svg, s.modules, s.gene_modules(gene)),
    'module_spatial': lambda s, gene, cmap, tissue: (
        plots.module_spatial_svg, s.module_spatial(gene), s.gene_modules(gene), s.module_sizes),
}


class GeneHandler(BaseHandler):
    def get(self, gene):
        symbol = self.store.symbol(gene)
        if symbol is None:  # a symbol or lower-case id: let search resolve it
            return self.redirect(f'/search?q={url_escape(gene)}')
        mine = self.store.gene_modules(gene)
        modules = [(label, mine.get(cls), self.store.module_sizes.get((cls, mine.get(cls))))
                   for cls, (label, *_) in plots.MODULE_CLASSES.items()]
        self.render('gene.html', gene=gene, symbol=symbol, bulk=self.store.expression('bulk', gene) is not None,
                    bf_sig=plots.BF_SIG, cmaps=plots.CMAPS, cmap=plots.CMAP, sn_tissues=plots.SN_TISSUES,
                    modules=modules, in_modules=bool(mine), version=self.settings['figure_version'])


class FigureHandler(BaseHandler):
    async def get(self, gene, name):
        if self.store.symbol(gene) is None:
            raise HTTPError(404)
        cmap = self.get_argument('cmap', plots.CMAP)
        tissue = self.get_argument('tissue', next(iter(plots.SN_TISSUES)))
        if cmap not in plots.CMAPS or tissue not in plots.SN_TISSUES:
            raise HTTPError(400, reason='Unknown colormap or tissue')
        draw, *args = FIGURES[name](self.store, gene, cmap, tissue)
        if any(a is None for a in args):  # e.g. a gene missing from bulk RNA-seq
            raise HTTPError(404)
        await self.write_svg(draw, *args)
