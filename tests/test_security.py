"""Hostile input: every route answers with a page or a 4xx, never a server error, and never echoes markup."""
import asyncio

import pytest
from tornado.httpclient import AsyncHTTPClient
from tornado.httpserver import HTTPServer
from tornado.testing import bind_unused_port

from cgnd_web.app import make_app

HOSTILE = ['', '%20', '%00', '%ff', '%0d%0aX-Injected:%201', '%C2%B2', '%D9%A3', '-1', '1e3', '9' * 5000,
           '%3Cscript%3Ealert(1)%3C/script%3E', "'%20OR%201=1--", '..%2F..%2Fetc%2Fpasswd', 'a' * 20000]
ROUTES = ['/', '/gene', '/search?q={}', '/api/suggest?q={}', '/gene/{}', '/gene/ENSG01/spatial.svg?cmap={}',
          '/gene/ENSG01/sn_fine.svg?tissue={}', '/gene/{}/report.pdf', '/gene/ENSG01/report.pdf?cmap={}',
          '/markers?genes={}', '/markers?list={}', '/markers/spatial.svg?genes={}',
          '/markers/sn_coarse.svg?genes=ENSG01&tissue={}', '/markers/report.pdf?genes=ENSG01&list={}',
          '/modules/overlap.svg?rows={}', '/modules/spatial.svg?module={}', '/modules/enrichment.svg?offset={}',
          '/modules/enrichment.json?max_size={}', '/modules/enrichment.svg?n={}', '/metadata/spatial.svg?tissue={}',
          '/metadata/sn_donors.svg?metric={}', '/summary/sn.svg?color={}', '/summary/sn.svg?cell_type={}',
          '/summary/spatial.svg?cell_type={}', '/static/{}', '/{}']


@pytest.fixture(scope='module')
def fetch_all(db):
    app = make_app(db)

    async def go(paths):
        sock, port = bind_unused_port()
        server = HTTPServer(app)
        server.add_sockets([sock])
        client = AsyncHTTPClient()
        try:
            return {p: await client.fetch(f'http://127.0.0.1:{port}{p}', raise_error=False, follow_redirects=False)
                    for p in paths}
        finally:
            server.stop()

    return lambda paths: asyncio.run(go(paths))


def test_no_server_errors(fetch_all):
    paths = [route.format(value) for route in ROUTES for value in HOSTILE] + [
        '/markers?genes=ENSG01&genes=ENSG04', '/gene/ENSG01/spatial.svg?cmap=viridis&cmap=bogus',
        '/static/../cgnd_web/app.py', '/static/%2e%2e/app.py', '/gene/..%2f..%2fapp.py']
    for path, r in fetch_all(paths).items():
        assert r.code < 500, (path[:100], r.code)
        assert b'<script>alert' not in r.body, path[:100]
        assert 'X-Injected' not in r.headers, path[:100]
        if r.code < 400 and path.startswith('/static/'):
            pytest.fail(f'{path} served')
