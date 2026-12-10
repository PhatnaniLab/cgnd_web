# cgnd_web

The CGND web interface for summary data: look up a gene to see its spatial, bulk and single-nucleus expression in
ALS, compare marker genes across spatial regions and cell types, browse the spatial gene expression modules, see UMAP
and PCA projections of every nucleus and spot, and see quality metrics of the spatial arrays and snRNA-seq
libraries. A [Tornado](https://www.tornadoweb.org) server draws every figure with matplotlib from a database
precomputed from `raw_data/`.

## Setup

Python 3.13 with the packages in `pyproject.toml`. `pha_plots` (the anatomy drawings) is installed from
PhatnaniLab/phatnani_transcriptome_plots rather than PyPI. Development uses a conda env:

    conda run -n cgnd_web <command>

## Build the database

    python -m cgnd_web.build [raw_data] [data/cgnd.sqlite]

Set `DATA_VERSION` at the top of `cgnd_web/build.py` first when the inputs have changed: the Dataset Summary page
shows it as the database version. This reads the h5ad/tsv inputs in `raw_data/` (about 9 GB, not in git) and writes `data/cgnd.sqlite` plus
`data/cgnd.*.npy` matrices (about 2.5 GB together). Only `build.py` reads `raw_data/`. It writes to temporary files
and moves them into place at the end, so a running server is never shown a half-built database. Restart the
server after a rebuild. Browsers then fetch new figures automatically, because figure URLs carry a version that
changes with the database, `plots.py` and `report.py`.

## Run

    python -m cgnd_web [--port 8888] [--address 127.0.0.1] [--db data/cgnd.sqlite]
                       [--certfile fullchain.pem --keyfile privkey.pem]

Relative paths are taken from the directory the server starts in. The `.npy` matrices must sit beside the database
and share its name (`data/cgnd.bulk.npy`, ...).

`--debug` reloads code and templates on change. Use it for development only.

## Edit the landing page

The home page is `cgnd_web/content/home.md`, in Markdown. It is read on every request, so edits show on the next
reload without a restart. Raw HTML is allowed in it. The site's Content-Security-Policy blocks scripts and inline
styles, and only images from this site load. Put any images in `cgnd_web/static/` and link to them as
`/static/<file>`.

## Edit the marker gene lists

The gene lists offered on the Cell Type and Region Markers page are in `cgnd_web/content/markers.toml`, one per
line: `"List name" = "GENE1, GENE2 GENE3"` (symbols or Ensembl IDs, separated by commas or spaces, plotted in that
order; only the first 100 are plotted). The first list is the default. The file is read on every request, so edits show on the
next reload; names that match no gene are listed on the page.

## Deploying publicly

- HTTPS, either way:
  - directly: `--certfile` (PEM certificate chain, e.g. Let's Encrypt `fullchain.pem`) and `--keyfile` (its
    private key, unless it is in the certificate file). The server accepts TLS 1.2 and 1.3 only. The certificate
    is read at startup, so restart after each renewal (e.g. a certbot deploy hook). Port 443 needs root or
    `CAP_NET_BIND_SERVICE`. Nothing answers plain HTTP. The server sends no `Strict-Transport-Security` header,
    because the domain is on the browsers' HSTS preload list; add one if it is ever served from another domain.
  - or behind a reverse proxy (e.g. nginx) that terminates TLS, with the server bound to `--address 127.0.0.1`
    so only the proxy can reach it.
- Never use `--debug` in production.
- Figures are drawn one at a time (matplotlib is not thread safe), at roughly 0.1-1.5 s each. The Dataset
  Summary projections are the largest responses (up to about 1 MB gzipped: images of millions of points). Once 50 are queued,
  the server answers 503 rather than falling further behind. Rate limiting per client at the proxy is still
  worthwhile. Figure responses are cacheable for a day (`Cache-Control: public`), so a caching proxy also helps.
- The server only reads data: the database is opened read-only, and there are no forms that change anything,
  no logins and no cookies. Every query argument is checked against a fixed list of allowed values
  (`BaseHandler.option`). Gene ids and searches go to SQLite as bound parameters, and templates escape all
  output.
- Logs (an access log line per request) go to stderr.

## Tests

    pytest

The tests build a tiny synthetic dataset (`tests/conftest.py`); they do not need `raw_data/`.
`tests/test_security.py` sends hostile input (invalid UTF-8, control characters, markup, huge numbers, path
traversal) to every route and checks that none causes a server error or comes back unescaped; add new routes to it.

## Layout

    cgnd_web/
      build.py      raw_data -> data/cgnd.sqlite (+ .npy matrices)
      store.py      read-only queries -> DataFrames
      plots.py      every figure, and the figure options (colormaps, tissues, hidden panels, enrichment sources)
      report.py     the gene and marker pages as PDFs of letter pages (their PDF buttons; matplotlib only), and
                    the pages' notes
      app.py        routes and the command line
      handlers/     request handlers, kept thin; __init__.py has the shared argument checks, headers and errors
      content/      home.md, the landing page; markers.toml, the marker page's gene lists
      templates/    pages (base.html holds the header)
      static/       css, and js: search autocomplete, figure options, gene page tabs, module page selects/pager, marker gene lists
    tests/
