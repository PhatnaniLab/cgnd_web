import argparse
import asyncio
from pathlib import Path

import tornado.web

from .handlers.gene import GeneHandler, SpatialHandler
from .handlers.search import IndexHandler, SearchHandler, SuggestHandler
from .store import Store

HERE = Path(__file__).parent


def make_app(db, debug=False):
    return tornado.web.Application([
        (r'/', IndexHandler),
        (r'/search', SearchHandler),
        (r'/api/suggest', SuggestHandler),
        (r'/gene/([^/]+)', GeneHandler),
        (r'/gene/([^/]+)/spatial\.svg', SpatialHandler),
    ], template_path=HERE / 'templates', static_path=HERE / 'static', store=Store(db),
        compress_response=True, debug=debug)


async def serve(port, db, debug):
    if not Path(db).exists():
        raise SystemExit(f'{db} not found: build it with python -m cgnd_web.build')
    make_app(db, debug).listen(port)
    print(f'Serving on http://localhost:{port}')
    await asyncio.Event().wait()


def main():
    p = argparse.ArgumentParser(description='CGND gene expression web server')
    p.add_argument('--port', type=int, default=8888)
    p.add_argument('--db', default='data/cgnd.sqlite')
    p.add_argument('--debug', action='store_true', help='autoreload and no template caching')
    asyncio.run(serve(**vars(p.parse_args())))
