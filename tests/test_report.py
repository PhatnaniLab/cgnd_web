import re

import pytest

from cgnd_web import report
from cgnd_web.store import Store


@pytest.fixture(scope='module')
def store(db):
    return Store(db)


def media_boxes(pdf):
    return re.findall(rb'/MediaBox \[ ?([\d. ]+?) ?\]', pdf)


@pytest.mark.parametrize('gene', ['ENSG01', 'ENSG04'])  # STMN2 in modules, GFAP in none
def test_report_is_letter_pages(store, gene):
    pdf = report.gene_pdf(store.symbol(gene), gene, report.gene_data(store, gene), 'magma')
    boxes = media_boxes(pdf)
    assert pdf.startswith(b'%PDF') and len(boxes) >= 3 and set(boxes) == {b'0 0 612 792'}  # 8.5 x 11 in


def test_filename():
    assert report.filename('HLA-A') == 'HLA-A.pdf' and report.filename('a"b/c é') == 'a_b_c__.pdf'


def test_marker_report_is_letter_pages(store):
    pdf = report.marker_pdf(*report.marker_data(store, ['ENSG01', 'ENSG04']), 'Spinal_Cord', 'Major cell types')
    assert pdf.startswith(b'%PDF') and set(media_boxes(pdf)) == {b'0 0 612 792'}  # 8.5 x 11 in


def test_long_marker_list_takes_several_figures(store):
    data, _ = report.marker_data(store, ['ENSG01'])
    symbols = {f'G{i}': f'S{i}' for i in range(23)}  # not in the data: blank columns
    one = report.marker_pdf(data, {'ENSG01': 'STMN2'}, 'Spinal_Cord')
    two = report.marker_pdf(data, symbols, 'Spinal_Cord')
    assert set(media_boxes(two)) == {b'0 0 612 792'} and len(media_boxes(two)) > len(media_boxes(one))


def test_marker_chunks_and_filename():
    assert [len(c) for c in report.chunks(list(range(31)), 20)] == [16, 15]
    assert [len(c) for c in report.chunks(list(range(20)), 20)] == [20]
    assert report.chunks([], 20) == []
    name = report.marker_filename('Major cell types', 'Cortex_Motor')
    assert name == 'CGND_markers_Major_cell_types_Cortex_Motor.pdf'
    assert report.marker_filename('', 'Spinal_Cord') == 'CGND_markers_custom_Spinal_Cord.pdf'


def test_footer_says_when_generated():
    from datetime import datetime
    assert report.generated_at(datetime(2026, 3, 4, 9, 5)) == 'Generated 04/03/2026 09:05'
