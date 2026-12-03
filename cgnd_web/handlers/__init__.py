import tornado.web


class BaseHandler(tornado.web.RequestHandler):
    @property
    def store(self):
        return self.settings['store']

    def get_template_namespace(self):
        return {**super().get_template_namespace(), 'q': self.get_argument('q', '')}

    def write_error(self, status_code, **kwargs):
        self.render('error.html', status=status_code, reason=self._reason)
