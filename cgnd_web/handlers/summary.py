from .. import plots
from ..store import ALL, PROJECTIONS
from . import BaseHandler

FIGURES = PROJECTIONS  # a figure per dataset, named after it
# The counts tables: dataset -> (title, what its points are)
TABLES = {'sn': ('snRNA-seq', 'Nuclei'), 'spatial': ('Spatial transcriptomics', 'Spots')}


def count_rows(counts, dataset):
    """The rows of a dataset's counts table: tissue, points, and Control and ALS donors (spatial: with their arrays
    in brackets); a row per tissue, then the total ('All')."""
    rows = []
    for tissue, name in {**plots.SN_TISSUES, ALL: 'All'}.items():
        c = counts.get((dataset, tissue))
        if c is None:
            rows.append([name, '–', '–', '–'])
            continue
        donors = [f'{int(getattr(c, dx))}' for dx in ['control', 'als']]
        if dataset == 'spatial':
            donors = [f'{d} ({int(getattr(c, f"{dx}_arrays"))})' for d, dx in zip(donors, ['control', 'als'])]
        rows.append([name, f'{int(c.n):,}', *donors])
    return rows


class SummaryHandler(BaseHandler):
    """Nuclei, spots, donors and arrays per tissue, and the colouring and cell type selects driving the UMAP / PCA
    figures."""

    def get(self):
        counts = {(r.dataset, r.tissue): r for r in self.store.projection_counts.itertuples()}
        tables = [(title, points, 'donors (arrays)' if dataset == 'spatial' else 'donors', count_rows(counts, dataset))
                  for dataset, (title, points) in TABLES.items()]
        cell_types = {ALL: plots.PROJECTION_CELL_TYPES, **{t: t for t in self.store.projection_cell_types('sn')}}
        self.render('summary.html', tables=tables, cell_types=cell_types, colorings=plots.PROJECTION_COLORINGS,
                    data_version=self.store.data_version, version=self.settings['figure_version'])


class ProjectionHandler(BaseHandler):
    """/summary/{sn,spatial}.svg?color=&cell_type=: a dataset's UMAP and PCA, of every point or (sn) of one cell
    type in its own projection, which 'type' colours by subtype."""

    async def get(self, name):
        color = self.option('color', plots.PROJECTION_COLORINGS, next(iter(plots.PROJECTION_COLORINGS)))
        cell_type = self.option('cell_type', [ALL, *self.store.projection_cell_types(name)], ALL)
        if color == 'type' and cell_type != ALL:
            color = 'subtype'
        args = (*self.store.projection(name, color, cell_type), color, None if cell_type == ALL else cell_type)
        await self.write_svg(lambda: plots.svg(plots.projection_figure(*args)))
