from tornado.web import HTTPError

from .. import build, plots
from . import BaseHandler

CLASSES = list(plots.MODULE_CLASSES)


class ModulesHandler(BaseHandler):
    """Summary of the module sets, with selects for the overlap and enrichment figures."""

    def get(self):
        sizes = self.store.module_sizes
        sets = [(cls, label, sizes[cls]) for cls, (label, *_) in plots.MODULE_CLASSES.items()]
        self.render('modules.html', sets=sets, not_in_all=[plots.ENRICHMENT_SOURCES[s] for s in plots.NOT_IN_ALL], genes=self.store.modules.groupby('cls').gene.nunique(),
                    sources=plots.ENRICHMENT_SOURCES, term_sizes=plots.TERM_SIZES, term_size=plots.TERM_SIZE,
                    n_terms=plots.N_TERMS, n_term=plots.ENRICHMENT_TERMS, cmaps=plots.CMAPS, cmap=plots.CMAP,
                    padj=plots.PADJ, min_n=build.MIN_N,
                    version=self.settings['figure_version'])


class OverlapHandler(BaseHandler):
    async def get(self):
        rows, cols = self.get_argument('rows', CLASSES[0]), self.get_argument('cols', CLASSES[1])
        if rows not in CLASSES or cols not in CLASSES:
            raise HTTPError(400, reason='Unknown module set')
        await self.write_svg(plots.module_pair_svg, self.store.modules, rows, cols)


class ModuleHandler(BaseHandler):
    """Figures of one module, named by ?module=<class>:<module> (one select carries both)."""

    def module(self):
        """(class, module) from ?module=; the first module of the first class if not given."""
        first = self.store.module_sizes.index[0]
        cls, _, module = self.get_argument('module', f'{first[0]}:{first[1]}').rpartition(':')
        if not module.isdigit() or (cls, int(module)) not in self.store.module_sizes:
            raise HTTPError(400, reason='Unknown module')
        return cls, int(module)

    def number(self, name, default):
        value = self.get_argument(name, str(default))
        if not value.isdigit():
            raise HTTPError(400, reason=f'{name} must be a whole number')
        return int(value)

    def title(self, cls, module):
        return f'{plots.MODULE_CLASSES[cls][0]} module {module} ({self.store.module_sizes[cls, module]} genes)'


class ModuleScoresHandler(ModuleHandler):
    """A module's scores in spatial (anatomy drawings) or snRNA-seq data (box heatmap)."""
    DRAW = {'spatial': plots.module_spatial_scores_svg, 'sn': plots.module_sn_svg}

    async def get(self, dataset):
        cls, module = self.module()
        cmap = self.get_argument('cmap', plots.CMAP)
        if cmap not in plots.CMAPS:
            raise HTTPError(400, reason='Unknown colormap')
        stats = self.store.module_stats(dataset, cls, module)
        await self.write_svg(self.DRAW[dataset], stats, self.title(cls, module), cmap)


class EnrichmentHandler(ModuleHandler):
    """A page of a module's enriched terms as a figure, or (.json) how many terms there are to page through."""

    async def get(self, ext):
        cls, module = self.module()
        source = self.get_argument('source', next(iter(plots.ENRICHMENT_SOURCES)))
        max_size = self.number('max_size', plots.TERM_SIZE)
        if source not in plots.ENRICHMENT_SOURCES or max_size not in plots.TERM_SIZES:
            raise HTTPError(400, reason='Unknown source or term size')
        sources = [s for s in plots.SOURCE_COLORS if s not in plots.NOT_IN_ALL] if source == 'all' else [source]
        total = self.store.enrichment_count(cls, module, sources, max_size)
        if ext == 'json':
            return self.write({'total': total})

        n, offset = self.number('n', plots.ENRICHMENT_TERMS), self.number('offset', 0)
        if n not in plots.N_TERMS:
            raise HTTPError(400, reason='Unknown number of terms')
        terms = self.store.enrichment(cls, module, sources, max_size, n, offset)
        title = (f'{self.title(cls, module)}\n{plots.ENRICHMENT_SOURCES[source]}'
                 + (f', terms of at most {max_size} genes' if max_size else '')
                 + (f': terms {offset + 1}-{offset + len(terms)} of {total}' if len(terms) else ''))
        await self.write_svg(plots.enrichment_svg, terms, title)
