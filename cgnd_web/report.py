"""Pages as PDFs of US letter pages, with their notes. The gene page: both tabs' figures (snRNA-seq as the
heatmaps of every tissue; not the module overlap). The markers page: its three dot plots for the chosen tissue.

Headings, notes and figures are blocks of fixed height flowed down the pages; each figure is drawn into its block's
subfigure, so the PDF stays vector.
"""
import io
import math
import re
import textwrap
from datetime import date, datetime
from functools import partial

import matplotlib
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from . import plots
from .store import DOTS

PAGE_W, PAGE_H = 8.5, 11  # inches
SIDE, TOP, BOTTOM = 0.6, 0.8, 0.7  # margins: the running header and the page number sit in the top and bottom ones
WIDTH, HEIGHT = PAGE_W - 2 * SIDE, PAGE_H - TOP - BOTTOM  # the content area
STRIPE, STRIPES_BASE = 0.17, 1.0  # stripe plots: inches per stripe (row x group), and for the legend and x axis
HEATMAP_ROW, HEATMAP_BASE = 0.16, 2.3  # snRNA-seq heatmaps: inches per row, and for titles and tissue names
GREY = '#666666'
LINE = 1.4  # line height, in font sizes

# The gene page's notes under each heading (shared with gene.html, so the page and the PDF say the same)
NOTES = {
    'spatial': f'Counts: mean log2(CPM + 1) per region. log2FC: Splotch fold change; * marks a Bayes factor above '
               f'{plots.BF_SIG}. Grey: no data.',
    'bulk': f'PCA: every sample, coloured by tissue (grey: other sources) and by log2(CPM + 1); stripes: CPM, one dot '
            f'per sample. Control: non-neurological controls; OND: other neurological disorders. Bars are medians. '
            f'Beside each stripe: samples (n) and DESeq log2 fold change and padj against controls; bold is padj < '
            f'{plots.DE_PADJ}.',
    'sn': f'Pseudobulk CPM, one dot per subject and tissue; cell types sum their subtypes. Bars are medians. Beside '
          f'each stripe: samples (n) and DESeq log2 fold change and padj for ALS against controls; bold is padj < '
          f'{plots.DE_PADJ}. Cell subtypes are grouped by cell type, named on the left and shaded in turn.',
    'sn_heatmap': f'Pseudobulk, a box per cell type or subtype and tissue. Control: mean log2(CPM + 1) over control '
                  f'subjects. ALS log2FC: DESeq ALS against controls (no DESeq for ALSci); * marks padj < '
                  f'{plots.DE_PADJ}. N: subjects. Blank: not found in that tissue. Cell subtypes are grouped by cell '
                  f'type, named on the left.',
    'modules': 'Four independent spatial clusterings of genes: Barretto lumbar spinal cord (LSC) and motor cortex '
               '(MTC), and two of frontal cortex (FTC).',
    'overlap': 'Jaccard index (genes shared / genes in either) between the modules of each pair of classes. Modules '
               'are ordered by clustering their overlaps, so matching modules fall on a diagonal.',
}

# The markers page's notes (shared with markers.html)
MARKER_NOTES = {
    'about': 'Expression of a list of genes in each spatial region and each snRNA-seq cell type and subtype of a '
             'tissue, every donor pooled (controls and patients alike). Dot size: the fraction of spots or nuclei '
             'with any counts of the gene; colour: its mean expression, on the same scale (0 to 2) in every figure.',
    'spatial': 'Spots per region on the right. Dots reach full size at 50% of spots, as spots hold several cells. '
               'The three frontal areas are pooled; pia and meninges are left out.',
    'sn_coarse': 'Nuclei per cell type on the right.',
    'sn_fine': 'Nuclei per subtype on the right. Heat-shock subtypes are left out, as on the gene pages; granule '
               'cells (GC) are left out of every tissue but the hippocampus, and inhibitory neurons (10 nuclei) out '
               'of the spinal cord.',
}
MARKER_SECTIONS = {'spatial': 'Spatial regions', 'sn_coarse': 'snRNA-seq cell types',
                   'sn_fine': 'snRNA-seq cell subtypes'}
MARKER_CELL = 0.2  # inches per gene and row: smaller than on the web, to fit the page
MARKER_GENES = 20  # most genes in one figure; longer lists are split evenly over several


def gene_data(store, gene):
    """Everything the report draws, read from the store up front, so drawing (in the plotter thread) never queries."""
    return {
        'spatial': store.spatial(gene), 'bf': store.bf(gene), 'samples': store.samples(),
        'bulk': store.expression('bulk', gene), 'pca_variance': store.pca_variance, 'bulk_de': store.de(gene, 'bulk'),
        **{m: store.expression(m, gene) for m in ['sn_coarse', 'sn_fine']},
        **{f'{m}_de': store.de(gene, m) for m in ['sn_coarse', 'sn_fine']},
        'mine': store.gene_modules(gene), 'module_sizes': store.module_sizes,
    }


def filename(symbol):
    """{symbol}.pdf, with anything but letters, digits, '.', '-' and '_' replaced (it goes in a header)."""
    return re.sub(r'[^\w.-]', '_', symbol, flags=re.ASCII) + '.pdf'


class Pages:
    """Blocks (height in inches, draw(fig=subfigure)) flowed down pages in order."""

    def __init__(self):
        self.pages = [[]]

    def space(self):
        return HEIGHT - sum(h for h, _ in self.pages[-1])

    def fresh(self):
        return not self.pages[-1]

    def new_page(self):
        if not self.fresh():
            self.pages.append([])

    def add(self, height, draw, keep=0):
        """Add a block: on a new page unless it, and `keep` inches of what must follow it, fit on this one."""
        if height + keep > self.space():
            self.new_page()
        self.pages[-1].append((height, draw))

    def text(self, s, size, keep=0, wrap=None, gap=0.08, **style):
        """A paragraph, wrapped to `wrap` characters a line, with `gap` inches below."""
        s = textwrap.fill(s, wrap) if wrap else s
        height = (s.count('\n') + 1) * size * LINE / 72 + gap
        self.add(height, lambda fig: fig.text(0, 1, s, va='top', fontsize=size, linespacing=LINE, **style), keep)

    def heading(self, s, level=1, keep=2.5):
        """A heading kept on a page with `keep` inches of what follows; level 1 is a section, 2 a figure."""
        size, gap = (13, 0.1) if level == 1 else (10.5, 0.04)
        self.text(s, size, keep=keep, gap=gap, weight='bold')

    def note(self, s, keep=0):
        self.text(s, 8.5, keep=keep, wrap=118, gap=0.12, color=GREY)

    def table(self, head, rows, widths, keep=0):
        """Rows of text in columns `widths` inches wide, the head bold and ruled off."""
        lines = [head, *rows]
        step = 0.22

        def draw(fig):
            y = lambda i: 1 - i * step / height
            for i, row in enumerate(lines):
                x = 0
                for cell, w in zip(row, widths):
                    fig.text(x / WIDTH, y(i), str(cell), va='top', fontsize=9, weight='bold' if i == 0 else 'normal')
                    x += w
            for i in range(1, len(lines)):
                fig.add_artist(Line2D([0, sum(widths) / WIDTH], [y(i) + 0.04 / height] * 2, color='#dddddd', lw=0.6))

        height = len(lines) * step + 0.15
        self.add(height, draw, keep)

    def render(self, header, title, now=None):
        """The pages as PDF bytes, each with the running header, and in the footer 'Page n of N' and when they were
        generated (now: the server's local time, unless given)."""
        generated = generated_at(now or datetime.now())
        buf = io.BytesIO()
        rect = (SIDE / PAGE_W, BOTTOM / PAGE_H, WIDTH / PAGE_W, HEIGHT / PAGE_H)
        with matplotlib.rc_context({'pdf.fonttype': 42}), \
                PdfPages(buf, metadata={'Title': title, 'Creator': 'CGND'}) as pdf:  # 42: TrueType, selectable
            for n, blocks in enumerate(self.pages, 1):
                fig = Figure(figsize=(PAGE_W, PAGE_H),
                             layout=ConstrainedLayoutEngine(rect=rect, h_pad=0.02, w_pad=0.02, hspace=0, wspace=0))
                # Blocks stacked from the top of the content area, a filler below. The filler holds a blank axes:
                # constrained layout, which keeps the blocks in rect, does nothing on a page without axes.
                filler = max(HEIGHT - sum(h for h, _ in blocks), 1e-3)
                *subs, rest = fig.subfigures(len(blocks) + 1, 1, height_ratios=[h for h, _ in blocks] + [filler],
                                             hspace=0, squeeze=False)[:, 0]
                rest.add_subplot().set_axis_off()
                for sub, (_, draw) in zip(subs, blocks):
                    draw(fig=sub)
                top = 1 - (TOP - 0.3) / PAGE_H
                fig.text(SIDE / PAGE_W, top, header, fontsize=8, color=GREY, va='bottom')
                fig.text(1 - SIDE / PAGE_W, top, 'CGND', fontsize=8, color=GREY, va='bottom', ha='right')
                fig.add_artist(Line2D([SIDE / PAGE_W, 1 - SIDE / PAGE_W], [top - 0.05 / PAGE_H] * 2, color='#cccccc',
                                      lw=0.6))
                bottom = (BOTTOM - 0.35) / PAGE_H
                fig.text(SIDE / PAGE_W, bottom, generated, fontsize=8, color=GREY)
                fig.text(0.5, bottom, f'Page {n} of {len(self.pages)}', fontsize=8, color=GREY, ha='center')
                pdf.savefig(fig)
        return buf.getvalue()


def generated_at(now):
    """The footer's 'Generated DD/MM/YYYY HH:MM' (user's format)."""
    return f'Generated {now:%d/%m/%Y %H:%M}'


def stripes_height(rows, groups):
    return STRIPES_BASE + STRIPE * len(rows) * len(groups)


def stripes(draw, *args, **kwargs):
    """A stripe plot's draw, with fewer CPM ticks than on the web: on the narrower page their labels would touch."""
    def go(fig):
        for ax in draw(*args, fig=fig, **kwargs).axes:
            if ax.get_xlabel() == 'CPM':
                ax.xaxis.set_major_locator(MaxNLocator(5))
    return go


def heatmap_height(sn):
    """A snRNA-seq heatmap's height: a row per cell (sub)type, at most a page below its heading."""
    return min(HEATMAP_BASE + HEATMAP_ROW * sn.cell.nunique(), HEIGHT - 0.3)


def gene_pdf(symbol, gene, data, cmap=plots.CMAP):
    """The report for one gene as PDF bytes; data from gene_data, cmap colours counts as on the page."""
    p = Pages()
    p.text(symbol, 22, gap=0.02, weight='bold')
    p.text(f'{gene}  ·  CGND gene expression report  ·  {date.today():%Y-%m-%d}', 10, gap=0.2, color=GREY)

    p.heading('Spatial expression')
    p.note(NOTES['spatial'])
    p.add(6.8, partial(plots.spatial_figure, data['spatial'], data['bf'], data['samples'], cmap))

    p.heading('Bulk RNA-seq')
    if data['bulk'] is None:
        p.note('Not measured in bulk RNA-seq.')
    else:
        p.note(NOTES['bulk'], keep=3.4)
        p.add(3.4, partial(plots.pca_figure, data['bulk'], data['pca_variance'], cmap))
        p.add(stripes_height(plots.BULK_TISSUES, plots.BULK_GROUPS),
              stripes(plots.bulk_figure, data['bulk'], data['bulk_de']))

    p.new_page()
    p.heading('snRNA-seq')
    if data['sn_coarse'] is None:
        p.note('Not measured in snRNA-seq.')
    else:
        p.note(NOTES['sn_heatmap'])
        for m, name in [('sn_coarse', 'Cell types'), ('sn_fine', 'Cell subtypes')]:
            height = heatmap_height(data[m])
            p.heading(name, level=2, keep=height)
            p.add(height, partial(plots.sn_heatmap_figure, data[m], data[f'{m}_de'], cmap))

    p.new_page()
    p.heading('Spatial gene modules')
    p.note(NOTES['modules'])
    mine, sizes = data['mine'], data['module_sizes']
    p.table(['Class', 'Module', 'Genes'],
            [[label, mine.get(cls, '–'), sizes.get((cls, mine.get(cls)), '')] for cls, label in
             plots.MODULE_CLASSES.items()], [1.8, 1, 1])
    if not mine:  # the overlap figure stays on the web page only (user choice)
        p.note(f'{symbol} is in no module.')
    return p.render(f'{symbol}  ·  {gene}', f'{symbol} ({gene}): CGND gene expression report')


def marker_data(store, genes):
    """Everything marker_pdf draws: each dot plot's values for these genes, and their symbols in order."""
    return {m: store.dot_values(m, genes) for m in DOTS}, store.symbols(genes)


def chunks(items, most):
    """items split into the fewest runs of at most `most`, as even as can be."""
    size = math.ceil(len(items) / math.ceil(len(items) / most)) if items else 1
    return [items[i:i + size] for i in range(0, len(items), size)]


def marker_dots(plot, genes, title, cmap, width, fig):
    """A dot plot in the left `width` inches of its block, so its cells keep their size whatever the genes."""
    left, _ = fig.subfigures(1, 2, width_ratios=[width, max(WIDTH - width, 1e-3)], wspace=0)
    plots.dot_figure(**{**plot, 'title': title}, genes=genes, cmap=cmap, fig=left, cell=MARKER_CELL, below=True)


def marker_pdf(data, symbols, tissue, list_name='', cmap=plots.CMAP):
    """The markers page for one tissue as PDF bytes: data and symbols from marker_data; list_name names the gene list
    ('' for genes typed in); cmap as on the page. Lists of more than MARKER_GENES genes take several figures."""
    p = Pages()
    source = list_name or 'Custom genes'
    p.text('Cell Type and Region Markers', 22, gap=0.02, weight='bold')
    p.text(f'{source}  ·  {plots.SN_TISSUES[tissue]}  ·  CGND  ·  {date.today():%Y-%m-%d}', 10, gap=0.2, color=GREY)
    p.note(MARKER_NOTES['about'])
    p.note(f'Genes ({len(symbols)}): {", ".join(symbols.values())}')
    parts = chunks(list(symbols), MARKER_GENES)
    for name, heading in MARKER_SECTIONS.items():
        plot = plots.marker_plot(name, data[name], tissue)
        first = 0
        for i, part in enumerate(parts):
            width, height = plots.dot_size(len(plot['rows']), len(part), plot['sections'], MARKER_CELL, below=True)
            height = min(height, HEIGHT - 1)  # with its heading and note, on one page
            title = plot['title']
            if len(parts) > 1:
                title += f': genes {first + 1}–{first + len(part)} of {len(symbols)}'
            if i == 0:
                p.heading(heading, keep=height + 0.5)
                p.note(MARKER_NOTES[name], keep=height)
            p.add(height, partial(marker_dots, plot, {g: symbols[g] for g in part}, title, cmap, min(width, WIDTH)))
            first += len(part)
    return p.render(f'Cell Type and Region Markers  ·  {source}  ·  {plots.SN_TISSUES[tissue]}',
                    f'CGND cell type and region markers: {source}, {plots.SN_TISSUES[tissue]}')


def marker_filename(list_name, tissue):
    return filename(f'CGND markers {list_name or "custom"} {tissue}')
