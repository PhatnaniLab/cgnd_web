from concurrent.futures import ThreadPoolExecutor

import tornado.web
from tornado.ioloop import IOLoop

PLOTTER = ThreadPoolExecutor(1)  # matplotlib is not thread safe: draw one figure at a time, for every page


class BaseHandler(tornado.web.RequestHandler):
    @property
    def store(self):
        return self.settings['store']

    def get_template_namespace(self):
        return {**super().get_template_namespace(), 'q': self.get_argument('q', '')}

    def write_error(self, status_code, **kwargs):
        self.render('error.html', status=status_code, reason=self._reason)

    async def write_svg(self, draw, *args):
        """Draw a figure in the plotter thread and send it, cached for a day (pages version figure URLs)."""
        svg = await IOLoop.current().run_in_executor(PLOTTER, draw, *args)
        self.set_header('Content-Type', 'image/svg+xml')
        self.set_header('Cache-Control', 'public, max-age=86400')
        self.write(svg)


class NotFoundHandler(BaseHandler):
    """Unmatched URLs get the site's error page rather than tornado's bare one."""

    def prepare(self):
        raise tornado.web.HTTPError(404)
