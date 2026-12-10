"""What every handler shares: the store, checked query arguments, figure drawing, security headers and error pages."""
from concurrent.futures import ThreadPoolExecutor

import tornado.web
from tornado.ioloop import IOLoop
from tornado.web import HTTPError

PLOTTER = ThreadPoolExecutor(1)  # matplotlib is not thread safe: draw one figure at a time, for every page
MAX_QUEUED = 50  # figures waiting for the plotter; past this, refuse (503) rather than fall ever further behind
# Pages use only this site's own scripts, styles, images and requests, and no other site may frame them.
PAGE_POLICY = ("default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'self'; "
               "frame-ancestors 'none'")
# matplotlib SVGs hold inline styles and data: images; nothing else may load or run if one is opened on its own.
SVG_POLICY = "default-src 'none'; style-src 'unsafe-inline'; img-src data:"
queued = 0  # figures asked for and not yet sent


class BaseHandler(tornado.web.RequestHandler):
    @property
    def store(self):
        return self.settings['store']

    def set_default_headers(self):
        self.set_header('Server', 'CGND')  # rather than the tornado version
        self.set_header('Content-Security-Policy', PAGE_POLICY)
        self.set_header('X-Content-Type-Options', 'nosniff')
        self.set_header('Referrer-Policy', 'same-origin')

    def option(self, name, allowed, default, convert=str):
        """Query argument `name` converted by `convert`, which must be in `allowed`; `default` when absent.
        Every query argument a handler uses goes through here, so nothing unchecked reaches the store or a figure."""
        value = self.get_argument(name, None)
        if value is None:
            return default
        try:
            value = convert(value)
        except ValueError:
            value = None
        if value not in allowed:
            raise HTTPError(400, reason=f'Unknown {name}')
        return value

    def get_template_namespace(self):
        # The search box shows the last query. Error pages render this too, so a malformed q (the error) is dropped.
        try:
            q = self.get_argument('q', '')
        except HTTPError:
            q = ''
        return {**super().get_template_namespace(), 'q': q}

    def write_error(self, status_code, **kwargs):
        # Never a traceback, even with --debug: the page shows only the status and its reason.
        self.render('error.html', status=status_code, reason=self._reason)

    async def plot(self, draw, *args):
        """draw(*args), run in the plotter thread."""
        global queued
        if queued >= MAX_QUEUED:
            raise HTTPError(503, reason='Busy drawing figures: please reload in a moment')
        queued += 1
        try:
            return await IOLoop.current().run_in_executor(PLOTTER, draw, *args)
        finally:
            queued -= 1

    async def write_svg(self, draw, *args):
        """Draw a figure in the plotter thread and send it, cached for a day (pages version figure URLs)."""
        svg = await self.plot(draw, *args)
        self.set_header('Content-Type', 'image/svg+xml')
        self.set_header('Content-Security-Policy', SVG_POLICY)
        self.set_header('Cache-Control', 'public, max-age=86400')
        self.write(svg)


class NotFoundHandler(BaseHandler):
    """Unmatched URLs get the site's error page rather than tornado's bare one."""

    def prepare(self):
        raise HTTPError(404)


class StaticHandler(tornado.web.StaticFileHandler):
    """CSS and scripts, with the same security headers as pages."""
    set_default_headers = BaseHandler.set_default_headers
