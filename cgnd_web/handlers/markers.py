import tomllib
from pathlib import Path

from tornado.web import HTTPError

from .. import plots, report
from ..store import DOTS
from . import BaseHandler

LISTS = Path(__file__).parent.parent / 'content/markers.toml'
FIGURES = DOTS  # a dot plot per dataset, named after it


def gene_lists():
    """{name: genes as text, on one line} from content/markers.toml, read on every request so edits show without a
    restart. A list may be one string (over several lines too) or an array of names."""
    with LISTS.open('rb') as f:
        lists = tomllib.load(f)
    return {name: ' '.join((v if isinstance(v, str) else ', '.join(v)).split()) for name, v in lists.items()}


class MarkersHandler(BaseHandler):
    """The gene list form: ?list= names a preset list; empty (Custom), or absent with ?genes=, it plots the genes typed
    into ?genes=. Names are resolved here, so the figure URLs carry Ensembl ids and the page reports misses."""

    def get(self):
        lists = gene_lists()
        custom = self.get_argument('genes', None) is not None
        name = self.option('list', [*lists, ''], '' if custom else next(iter(lists), ''))
        text = lists[name] if name else self.get_argument('genes', '')
        genes, missing, ambiguous, cut = self.store.find_genes(text, plots.MARKER_GENES)
        self.render('markers.html', lists=lists, name=name, text=text, genes=genes, missing=missing,
                    ambiguous=ambiguous, cut=cut, limit=plots.MARKER_GENES, tissues=plots.SN_TISSUES,
                    cmaps=plots.CMAPS, cmap=plots.CMAP, notes=report.MARKER_NOTES,
                    version=self.settings['figure_version'])


class MarkerHandler(BaseHandler):
    """What the figures and the PDF share: ?genes=, ?tissue= and ?cmap=."""

    def genes(self):
        """?genes=: comma-separated Ensembl ids, every one known, at most MARKER_GENES. Free text never reaches a
        figure: the page resolves it (option() cannot list every combination, so this checks it instead)."""
        genes = list(dict.fromkeys(self.get_argument('genes', '').split(',')))
        if len(genes) > plots.MARKER_GENES or len(self.store.symbols(genes)) != len(genes):
            raise HTTPError(400, reason='Unknown genes')
        return genes

    def choices(self):  # not options(): that would answer HTTP OPTIONS requests
        """(tissue, cmap)."""
        return (self.option('tissue', plots.SN_TISSUES, next(iter(plots.SN_TISSUES))),
                self.option('cmap', plots.CMAPS, plots.CMAP))


class MarkerFigureHandler(MarkerHandler):
    async def get(self, name):
        genes = self.genes()
        tissue, cmap = self.choices()
        d, symbols = self.store.dot_values(name, genes), self.store.symbols(genes)
        await self.write_svg(lambda: plots.svg(plots.marker_figure(name, d, tissue, symbols, cmap)))


class MarkerReportHandler(MarkerHandler):
    """The page's dot plots for one tissue as a PDF download; ?list= names the gene list in it ('' for typed genes)."""

    async def get(self):
        genes = self.genes()
        tissue, cmap = self.choices()
        name = self.option('list', [*gene_lists(), ''], '')
        data, symbols = report.marker_data(self.store, genes)
        pdf = await self.plot(report.marker_pdf, data, symbols, tissue, name, cmap)
        self.set_header('Content-Type', 'application/pdf')
        self.set_header('Content-Disposition', f'attachment; filename="{report.marker_filename(name, tissue)}"')
        self.set_header('Cache-Control', 'public, max-age=86400')  # the page versions the URL, as for figures
        self.write(pdf)
