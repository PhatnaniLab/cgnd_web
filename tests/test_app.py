import asyncio
import json

import pytest
from tornado.httpclient import AsyncHTTPClient
from tornado.httpserver import HTTPServer
from tornado.testing import bind_unused_port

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


def test_index(fetch):
    assert fetch('/').code == 200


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


def test_spatial_svg(fetch):
    r = fetch('/gene/ENSG01/spatial.svg')
    assert r.headers['Content-Type'] == 'image/svg+xml' and b'<svg' in r.body
    assert fetch('/gene/ENSG01/spatial.svg?cmap=magma').code == 200
    assert fetch('/gene/ENSG01/spatial.svg?cmap=bogus').code == 400
    for name in ['pca.svg', 'bulk.svg', 'sn_coarse.svg', 'sn_fine.svg?tissue=Spinal_Cord', 'sn_fine.svg?tissue=Hippocampus']:
        assert b'<svg' in fetch(f'/gene/ENSG01/{name}').body, name
    assert fetch('/gene/ENSG01/sn_fine.svg?tissue=bogus').code == 400
    assert fetch('/gene/NOPE/spatial.svg').code == 404


def test_suggest_api(fetch):
    assert json.loads(fetch('/api/suggest?q=gf').body) == {'symbols': ['GFAP']}
