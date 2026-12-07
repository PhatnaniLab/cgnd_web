import asyncio
import json

import pytest
from tornado.httpclient import AsyncHTTPClient
from tornado.httpserver import HTTPServer
from tornado.testing import bind_unused_port

from cgnd_web import handlers
from cgnd_web.app import make_app


@pytest.fixture(scope='module')
def fetch(db):
    app = make_app(db)

    async def go(path):
        sock, port = bind_unused_port()
        server = HTTPServer(app)
        server.add_sockets([sock])
        try:
            return await AsyncHTTPClient().fetch(f'http://127.0.0.1:{port}{path}',
                                                 raise_error=False, follow_redirects=False)
        finally:
            server.stop()

    return lambda path: asyncio.run(go(path))


def test_home_renders_markdown(fetch):
    r = fetch('/')
    assert r.code == 200 and b'<a href="/gene">Gene Expression</a></strong>' in r.body


def test_gene_search_page(fetch):
    r = fetch('/gene')
    assert r.code == 200 and b'class="search"' in r.body


def test_unknown_url_gets_site_error_page(fetch):
    r = fetch('/no/such/page')
    assert r.code == 404 and b'class="brand"' in r.body and b'404: Not Found' in r.body


def test_search_single_match_redirects_to_gene(fetch):
    r = fetch('/search?q=stmn2')
    assert (r.code, r.headers['Location']) == (302, '/gene/ENSG01')


def test_search_lists_duplicates_and_misses(fetch):
    assert b'ENSG03' in fetch('/search?q=DUP').body
    r = fetch('/search?q=STM')
    assert r.code == 404 and b'STMN2' in r.body  # suggested


def test_gene_page(fetch):
    r = fetch('/gene/ENSG01')
    assert r.code == 200 and b'STMN2' in r.body and b'data-param="tissue"' in r.body
    assert b'spatial.svg?v=' in r.body  # versioned so browsers refetch after updates
    assert fetch('/gene/stmn2').headers['Location'] == '/search?q=stmn2'
    assert b'Spatial Gene Modules' in r.body and b'module_overlap.svg' in r.body and b'in no module' not in r.body
    r = fetch('/gene/ENSG04')
    assert b'in no module' in r.body and b'module_overlap.svg' in r.body


def test_spatial_svg(fetch):
    r = fetch('/gene/ENSG01/spatial.svg')
    assert r.headers['Content-Type'] == 'image/svg+xml' and b'<svg' in r.body
    assert fetch('/gene/ENSG01/spatial.svg?cmap=magma').code == 200
    assert fetch('/gene/ENSG01/spatial.svg?cmap=bogus').code == 400
    for name in ['pca.svg', 'bulk.svg', 'sn_coarse.svg', 'sn_fine.svg?tissue=Spinal_Cord', 'sn_fine.svg?tissue=Hippocampus',
                 'module_overlap.svg']:
        assert b'<svg' in fetch(f'/gene/ENSG01/{name}').body, name
    assert fetch('/gene/ENSG01/sn_fine.svg?tissue=bogus').code == 400
    assert b'<svg' in fetch('/gene/ENSG04/module_overlap.svg').body  # in no module: nothing outlined
    assert fetch('/gene/NOPE/spatial.svg').code == 404


def test_modules_page_and_figures(fetch):
    r = fetch('/modules')
    assert r.code == 200 and b'Barretto LSC' in r.body and b'value="Sloan_FTC_Spatial_Module:2"' in r.body
    assert b'data-param="offset"' in r.body and b'<option value="all">All sources' in r.body
    lsc, sloan = 'Barretto_LSC_Spatial_Module', 'Sloan_FTC_Spatial_Module'
    for q in ['overlap.svg', f'overlap.svg?rows={sloan}&cols={lsc}', f'overlap.svg?rows={lsc}&cols={lsc}',
              'enrichment.svg', f'enrichment.svg?module={lsc}:1&source=REAC&max_size=0',
              f'enrichment.svg?module={lsc}:1&n=10&offset=2',
              'spatial.svg', f'spatial.svg?module={sloan}:2&cmap=magma', f'sn.svg?module={lsc}:1']:
        r = fetch(f'/modules/{q}')
        assert r.code == 200 and b'<svg' in r.body, q
    assert b'terms 3-4 of 4' in fetch(f'/modules/enrichment.svg?module={lsc}:1&n=10&offset=2').body
    total = lambda q: json.loads(fetch(f'/modules/enrichment.json?module={lsc}:1&{q}').body)['total']
    assert (total('max_size=500'), total('source=all'), total('source=TF')) == (3, 4, 1)  # 'all' leaves out TF
    for q in ['overlap.svg?rows=bogus', f'enrichment.svg?module={lsc}:99', f'enrichment.svg?module={lsc}:x',
              'enrichment.svg?source=bogus', 'enrichment.svg?max_size=7', 'enrichment.svg?max_size=-1',
              'enrichment.svg?n=7', 'enrichment.svg?offset=-1', f'enrichment.svg?module={lsc}:1&offset=4', 'enrichment.json?source=bogus',
              'spatial.svg?cmap=bogus', f'spatial.svg?module={lsc}:0', 'sn.svg?cmap=bogus']:
        assert fetch(f'/modules/{q}').code == 400, q


def test_suggest_api(fetch):
    assert json.loads(fetch('/api/suggest?q=gf').body) == {'symbols': ['GFAP']}


def test_hostile_arguments_get_a_clean_400(fetch):
    lsc = 'Barretto_LSC_Spatial_Module'
    for q in ['/modules/enrichment.svg?offset=%C2%B2',  # '²': isdigit() but not int()
              '/modules/enrichment.svg?offset=99999999999999999999999',  # past SQLite integers
              f'/modules/enrichment.svg?module={lsc}:99999999999999999999999', f'/modules/spatial.svg?module={lsc}:%C2%B2',
              '/modules/enrichment.svg?n=%C2%B2', '/modules/enrichment.svg?max_size=1e3',
              '/search?q=%ff', '/gene/ENSG01/spatial.svg?tissue=%ff']:  # invalid UTF-8
        r = fetch(q)
        assert r.code == 400 and b'class="brand"' in r.body, q  # the site's error page, not a crash
    assert fetch('/modules?q=%ff').code == 200  # an unused malformed argument is ignored


def test_query_is_escaped(fetch):
    r = fetch('/search?q=%3Cscript%3Ealert(1)%3C/script%3E')
    assert b'<script>alert' not in r.body and b'&lt;script&gt;alert(1)' in r.body
    assert fetch('/gene/%3Cscript%3E').headers['Location'] == '/search?q=%3Cscript%3E'
    assert json.loads(fetch('/api/suggest?q=%25').body) == {'symbols': []}  # LIKE wildcards are literal


def test_security_headers(fetch):
    page, figure = fetch('/gene/ENSG01'), fetch('/gene/ENSG01/spatial.svg')
    assert "script-src" not in page.headers['Content-Security-Policy']  # default-src 'self' covers scripts
    assert "default-src 'self'" in page.headers['Content-Security-Policy']
    assert figure.headers['Content-Security-Policy'].startswith("default-src 'none'")
    for r in [page, figure, fetch('/no/such/page')]:
        assert r.headers['X-Content-Type-Options'] == 'nosniff' and r.headers['Server'] == 'CGND'


def test_busy_plotter_refuses_figures(fetch, monkeypatch):
    monkeypatch.setattr(handlers, 'MAX_QUEUED', 0)
    assert fetch('/gene/ENSG01/spatial.svg').code == 503
    assert fetch('/gene/ENSG01').code == 200  # pages still served
