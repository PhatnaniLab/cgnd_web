from pathlib import Path

import mistune
from tornado.escape import url_escape

from . import BaseHandler

HOME = Path(__file__).parent.parent / 'content/home.md'
markdown = mistune.create_markdown(escape=False, plugins=['table', 'url'])  # the file is trusted, maintainer-written


class HomeHandler(BaseHandler):
    """The landing page: a Markdown file, read on every request so edits show without a restart."""

    def get(self):
        self.render('home.html', content=markdown(HOME.read_text()))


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
