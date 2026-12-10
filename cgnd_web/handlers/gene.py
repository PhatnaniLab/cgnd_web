from tornado.escape import url_escape
from tornado.web import HTTPError

from .. import plots, report
from . import BaseHandler

# Figure name -> (draw function returning a Figure, *its arguments) for a store, gene, colormap and snRNA-seq tissue
FIGURES = {
    'spatial': lambda s, gene, cmap, tissue: (plots.spatial_figure, s.spatial(gene), s.bf(gene), s.samples(), cmap),
    'pca': lambda s, gene, cmap, tissue: (plots.pca_figure, s.expression('bulk', gene), s.pca_variance, cmap),
    'bulk': lambda s, gene, cmap, tissue: (plots.bulk_figure, s.expression('bulk', gene), s.de(gene, 'bulk')),
    'sn_coarse': lambda s, gene, cmap, tissue: (
        plots.sn_figure, s.expression('sn_coarse', gene), s.de(gene, 'sn_coarse'), tissue),
    'sn_fine': lambda s, gene, cmap, tissue: (
        plots.sn_figure, s.expression('sn_fine', gene), s.de(gene, 'sn_fine'), tissue),
    'sn_coarse_heatmap': lambda s, gene, cmap, tissue: (
        plots.sn_heatmap_figure, s.expression('sn_coarse', gene), s.de(gene, 'sn_coarse'), cmap),
    'sn_fine_heatmap': lambda s, gene, cmap, tissue: (
        plots.sn_heatmap_figure, s.expression('sn_fine', gene), s.de(gene, 'sn_fine'), cmap),
    'module_overlap': lambda s, gene, cmap, tissue: (plots.module_overlap_figure, s.modules, s.gene_modules(gene)),
}


class GeneHandler(BaseHandler):
    def get(self, gene):
        symbol = self.store.symbol(gene)
        if symbol is None:  # a symbol or lower-case id: let search resolve it
            return self.redirect(f'/search?q={url_escape(gene)}')
        mine = self.store.gene_modules(gene)
        modules = [(label, mine.get(cls), self.store.module_sizes.get((cls, mine.get(cls))))
                   for cls, label in plots.MODULE_CLASSES.items()]
        self.render('gene.html', gene=gene, symbol=symbol, bulk=self.store.expression('bulk', gene) is not None,
                    notes=report.NOTES, pdf_name=report.filename(symbol), cmaps=plots.CMAPS, cmap=plots.CMAP,
                    sn_tissues=plots.SN_TISSUES, modules=modules, in_modules=bool(mine),
                    version=self.settings['figure_version'])


class FigureHandler(BaseHandler):
    async def get(self, gene, name):
        if self.store.symbol(gene) is None:
            raise HTTPError(404)
        cmap = self.option('cmap', plots.CMAPS, plots.CMAP)
        tissue = self.option('tissue', plots.SN_TISSUES, next(iter(plots.SN_TISSUES)))
        draw, *args = FIGURES[name](self.store, gene, cmap, tissue)
        if any(a is None for a in args):  # e.g. a gene missing from bulk RNA-seq
            raise HTTPError(404)
        await self.write_svg(lambda: plots.svg(draw(*args)))


class ReportHandler(BaseHandler):
    """The gene page as a PDF download named after the gene's symbol, counts coloured by ?cmap= as on the page."""

    async def get(self, gene):
        symbol = self.store.symbol(gene)
        if symbol is None:
            raise HTTPError(404)
        cmap = self.option('cmap', plots.CMAPS, plots.CMAP)
        pdf = await self.plot(report.gene_pdf, symbol, gene, report.gene_data(self.store, gene), cmap)
        self.set_header('Content-Type', 'application/pdf')
        self.set_header('Content-Disposition', f'attachment; filename="{report.filename(symbol)}"')
        self.set_header('Cache-Control', 'public, max-age=86400')  # the page versions the URL, as for figures
        self.write(pdf)
