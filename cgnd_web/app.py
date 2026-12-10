import argparse
import asyncio
import hashlib
import logging
import ssl
from pathlib import Path

import tornado.web

from .handlers import NotFoundHandler, StaticHandler
from .handlers.gene import FIGURES, FigureHandler, GeneHandler, ReportHandler
from .handlers.home import HomeHandler
from .handlers.markers import FIGURES as MARKER_FIGURES, MarkerFigureHandler, MarkerReportHandler, MarkersHandler
from .handlers.metadata import DONOR_FIGURES, FIGURES as METADATA_FIGURES, MetadataFigureHandler, MetadataHandler
from .handlers.modules import EnrichmentHandler, ModuleScoresHandler, ModulesHandler, OverlapHandler
from .handlers.search import GeneSearchHandler, SearchHandler, SuggestHandler
from .handlers.summary import FIGURES as SUMMARY_FIGURES, ProjectionHandler, SummaryHandler
from .store import Store

HERE = Path(__file__).parent


def figure_version(db):
    """Changes whenever the plotting code or the database does, so browsers drop cached figures and PDFs."""
    code = (HERE / 'plots.py').read_bytes() + (HERE / 'report.py').read_bytes()
    stamp = code + str(Path(db).stat().st_mtime_ns).encode()
    return hashlib.sha1(stamp).hexdigest()[:8]


def make_app(db, debug=False):
    return tornado.web.Application([
        (r'/', HomeHandler),
        (r'/gene', GeneSearchHandler),
        (r'/search', SearchHandler),
        (r'/api/suggest', SuggestHandler),
        (r'/gene/([^/]+)', GeneHandler),
        (rf'/gene/([^/]+)/({"|".join(FIGURES)})\.svg', FigureHandler),
        (r'/gene/([^/]+)/report\.pdf', ReportHandler),
        (r'/markers', MarkersHandler),
        (rf'/markers/({"|".join(MARKER_FIGURES)})\.svg', MarkerFigureHandler),
        (r'/markers/report\.pdf', MarkerReportHandler),
        (r'/modules', ModulesHandler),
        (r'/modules/overlap\.svg', OverlapHandler),
        (r'/modules/enrichment\.(svg|json)', EnrichmentHandler),
        (r'/modules/(spatial|sn)\.svg', ModuleScoresHandler),
        (r'/metadata', MetadataHandler),
        (rf'/metadata/({"|".join([*METADATA_FIGURES, *DONOR_FIGURES])})\.svg', MetadataFigureHandler),
        (r'/summary', SummaryHandler),
        (rf'/summary/({"|".join(SUMMARY_FIGURES)})\.svg', ProjectionHandler),
    ], template_path=HERE / 'templates', static_path=HERE / 'static',
        static_handler_class=StaticHandler, store=Store(db),
        figure_version=figure_version(db), default_handler_class=NotFoundHandler,
        compress_response=True, debug=debug)


def tls_context(certfile, keyfile=None):
    """Server TLS from a PEM certificate chain (e.g. Let's Encrypt fullchain.pem) and its private key, which may
    be in the certificate file instead. Python's defaults: TLS 1.2 or later and its secure cipher list."""
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    context.load_cert_chain(certfile, keyfile)
    return context


async def serve(port, address, db, certfile, keyfile, debug):
    if not Path(db).exists():
        raise SystemExit(f'{db} not found: build it with python -m cgnd_web.build')
    if keyfile and not certfile:
        raise SystemExit('--keyfile needs --certfile')
    try:
        tls = certfile and tls_context(certfile, keyfile)
    except (OSError, ssl.SSLError) as e:  # missing, unreadable, or a key that does not match the certificate
        raise SystemExit(f'Cannot load the TLS certificate: {e}')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')  # access log too
    # no page takes a request body
    make_app(db, debug).listen(port, address, ssl_options=tls or None, max_body_size=64 * 1024)
    logging.info(f'Serving on {"https" if tls else "http"}://{address or "localhost"}:{port}')
    await asyncio.Event().wait()


def main():
    p = argparse.ArgumentParser(description='CGND gene expression web server')
    p.add_argument('--port', type=int, default=8888)
    p.add_argument('--address', default='', help='interface to listen on (default: all); 127.0.0.1 behind a proxy')
    p.add_argument('--db', default='data/cgnd.sqlite')
    p.add_argument('--certfile', help='serve HTTPS with this PEM certificate chain (e.g. fullchain.pem)')
    p.add_argument('--keyfile', help="the certificate's private key (e.g. privkey.pem), unless it is in --certfile")
    p.add_argument('--debug', action='store_true', help='autoreload and no template caching; never in production')
    asyncio.run(serve(**vars(p.parse_args())))
