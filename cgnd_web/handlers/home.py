from pathlib import Path

import mistune

from . import BaseHandler

HOME = Path(__file__).parent.parent / 'content/home.md'
# Raw HTML is passed through: the file is written by the site's maintainers, never by visitors (and the page's
# Content-Security-Policy still blocks inline scripts and other sites' content in it).
markdown = mistune.create_markdown(escape=False, plugins=['table', 'url'])


class HomeHandler(BaseHandler):
    """The landing page: content/home.md, read on every request so edits show without a restart."""

    def get(self):
        self.render('home.html', content=markdown(HOME.read_text()))
