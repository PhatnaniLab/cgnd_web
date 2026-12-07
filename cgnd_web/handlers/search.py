from tornado.escape import url_escape

from . import BaseHandler


class GeneSearchHandler(BaseHandler):
    def get(self):
        self.render('gene_search.html')


class SearchHandler(BaseHandler):
    """Go straight to a single match; otherwise list the matches or near misses."""

    def get(self):
        q = self.get_argument('q', '').strip()
        hits = self.store.find(q) if q else []
        if len(hits) == 1:
            return self.redirect(f'/gene/{url_escape(hits[0][0])}')
        if not hits:
            self.set_status(404)
        self.render('search.html', hits=hits, suggestions=[] if hits or not q else self.store.suggest(q))


class SuggestHandler(BaseHandler):
    def get(self):
        q = self.get_argument('q', '').strip()
        self.write({'symbols': self.store.suggest(q) if q else []})
