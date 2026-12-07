from .. import build, plots
from . import BaseHandler

CLASSES = list(plots.MODULE_CLASSES)
# Sources ranked together under 'all'
ALL_SOURCES = [s for s in plots.SOURCE_COLORS if s not in plots.NOT_IN_ALL]


class ModulesHandler(BaseHandler):
    """Summary of the module sets, with the selects driving the overlap, score and enrichment figures."""

    def get(self):
        sizes = self.store.module_sizes
        self.render('modules.html', sets=[(cls, label, sizes[cls]) for cls, (label, *_) in plots.MODULE_CLASSES.items()],
                    genes=self.store.modules.groupby('cls').gene.nunique(), cmaps=plots.CMAPS, cmap=plots.CMAP,
                    padj=plots.PADJ, min_n=build.MIN_N, sources=plots.ENRICHMENT_SOURCES,
                    not_in_all=[plots.ENRICHMENT_SOURCES[s] for s in plots.NOT_IN_ALL],
                    term_sizes=plots.TERM_SIZES, term_size=plots.TERM_SIZE,
                    n_terms=plots.N_TERMS, n_term=plots.ENRICHMENT_TERMS, version=self.settings['figure_version'])


class OverlapHandler(BaseHandler):
    async def get(self):
        rows = self.option('rows', CLASSES, CLASSES[0])
        cols = self.option('cols', CLASSES, CLASSES[1])
        await self.write_svg(plots.module_pair_svg, self.store.modules, rows, cols)


class ModuleHandler(BaseHandler):
    """Figures of one module, named by ?module=<class>:<module> (one select carries both)."""

    def module(self):
        """(class, module) from ?module=; the first module of the first class if absent."""
        modules = {f'{cls}:{m}': (cls, m) for cls, m in self.store.module_sizes.index}
        return modules[self.option('module', modules, next(iter(modules)))]

    def title(self, cls, module):
        return f'{plots.MODULE_CLASSES[cls][0]} module {module} ({self.store.module_sizes[cls, module]} genes)'


class ModuleScoresHandler(ModuleHandler):
    """A module's scores in spatial (anatomy drawings) or snRNA-seq data (box heatmap)."""
    DRAW = {'spatial': plots.module_spatial_scores_svg, 'sn': plots.module_sn_svg}

    async def get(self, dataset):
        cls, module = self.module()
        cmap = self.option('cmap', plots.CMAPS, plots.CMAP)
        stats = self.store.module_stats(dataset, cls, module)
        await self.write_svg(self.DRAW[dataset], stats, self.title(cls, module), cmap)


class EnrichmentHandler(ModuleHandler):
    """A page of a module's enriched terms as a figure, or (.json) how many terms there are to page through."""

    async def get(self, ext):
        cls, module = self.module()
        source = self.option('source', plots.ENRICHMENT_SOURCES, 'all')
        max_size = self.option('max_size', plots.TERM_SIZES, plots.TERM_SIZE, int)
        sources = ALL_SOURCES if source == 'all' else [source]
        total = self.store.enrichment_count(cls, module, sources, max_size)
        if ext == 'json':
            return self.write({'total': total})

        n = self.option('n', plots.N_TERMS, plots.ENRICHMENT_TERMS, int)
        offset = self.option('offset', range(max(total, 1)), 0, int)
        terms = self.store.enrichment(cls, module, sources, max_size, n, offset)
        title = (f'{self.title(cls, module)}\n{plots.ENRICHMENT_SOURCES[source]}'
                 + (f', terms of at most {max_size} genes' if max_size else '')
                 + (f': terms {offset + 1}-{offset + len(terms)} of {total}' if len(terms) else ''))
        await self.write_svg(plots.enrichment_svg, terms, title)
