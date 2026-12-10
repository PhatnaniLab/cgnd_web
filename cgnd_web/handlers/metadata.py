from .. import plots
from . import BaseHandler

# Figure name -> (draw function returning a Figure, the store's metadata table it draws)
FIGURES = {'spatial': (plots.spatial_metadata_figure, 'spatial'),
           'spatial_simple': (plots.spatial_metadata_figure, 'spatial_simple'),
           'sn_coarse': (plots.sn_metadata_figure, 'sn_coarse'), 'sn_fine': (plots.sn_metadata_figure, 'sn_fine')}
# The same for the donor figures, which also take ?metric=
DONOR_FIGURES = {'spatial_donors': (plots.spatial_donor_figure, 'spatial'),
                 'sn_donors': (plots.sn_donor_figure, 'sn_coarse')}


class MetadataHandler(BaseHandler):
    """Sample QC: arrays and libraries per tissue and diagnosis, and the tissue select, grouping radio buttons and
    metric select driving the QC and donor figures."""

    def get(self):
        self.render('metadata.html', tissues=plots.SN_TISSUES, groups=plots.SN_GROUPS, views=plots.METADATA_GROUPS,
                    metrics=plots.METADATA_METRIC_NAMES, counts=self.store.metadata_counts(),
                    version=self.settings['figure_version'])


class MetadataFigureHandler(BaseHandler):
    async def get(self, name):
        tissue = self.option('tissue', plots.SN_TISSUES, next(iter(plots.SN_TISSUES)))
        groups = self.option('groups', plots.METADATA_GROUPS, next(iter(plots.METADATA_GROUPS)))
        if name in DONOR_FIGURES:
            draw, table = DONOR_FIGURES[name]
            args = (tissue, self.option('metric', plots.METADATA_METRICS, 'n_counts'))
        else:
            draw, table = FIGURES[name]
            args = (tissue,)
        await self.write_svg(lambda: plots.svg(draw(self.store.metadata[table], *args, groups)))
