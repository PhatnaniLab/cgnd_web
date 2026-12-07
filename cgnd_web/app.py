import argparse
import asyncio
import hashlib
import logging
from pathlib import Path

import tornado.web

from .handlers import NotFoundHandler
from .handlers.gene import FIGURES, FigureHandler, GeneHandler
from .handlers.home import HomeHandler
from .handlers.modules import EnrichmentHandler, ModuleScoresHandler, ModulesHandler, OverlapHandler
from .handlers.search import GeneSearchHandler, SearchHandler, SuggestHandler
from .store import Store

HERE = Path(__file__).parent


def figure_version(db):
    """Changes whenever the plotting code or the database does, so browsers drop cached figures."""
    stamp = (HERE / 'plots.py').read_bytes() + str(Path(db).stat().st_mtime_ns).encode()
    return hashlib.sha1(stamp).hexdigest()[:8]


def make_app(db, debug=False):
    return tornado.web.Application([
        (r'/', HomeHandler),
        (r'/gene', GeneSearchHandler),
        (r'/search', SearchHandler),
        (r'/api/suggest', SuggestHandler),
        (r'/gene/([^/]+)', GeneHandler),
        (rf'/gene/([^/]+)/({"|".join(FIGURES)})\.svg', FigureHandler),
        (r'/modules', ModulesHandler),
        (r'/modules/overlap\.svg', OverlapHandler),
        (r'/modules/enrichment\.(svg|json)', EnrichmentHandler),
        (r'/modules/(spatial|sn)\.svg', ModuleScoresHandler),
    ], template_path=HERE / 'templates', static_path=HERE / 'static', store=Store(db),
        figure_version=figure_version(db), default_handler_class=NotFoundHandler,
        compress_response=True, debug=debug)


async def serve(port, address, db, debug):
    if not Path(db).exists():
        raise SystemExit(f'{db} not found: build it with python -m cgnd_web.build')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')  # access log too
    make_app(db, debug).listen(port, address, max_body_size=64 * 1024)  # no page takes a request body
    logging.info(f'Serving on http://{address or "localhost"}:{port}')
    await asyncio.Event().wait()


def main():
    p = argparse.ArgumentParser(description='CGND gene expression web server')
    p.add_argument('--port', type=int, default=8888)
    p.add_argument('--address', default='', help='interface to listen on (default: all); 127.0.0.1 behind a proxy')
    p.add_argument('--db', default='data/cgnd.sqlite')
    p.add_argument('--debug', action='store_true', help='autoreload and no template caching; never in production')
    asyncio.run(serve(**vars(p.parse_args())))
