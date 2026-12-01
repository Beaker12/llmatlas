"""Give the book's root URL the same link-preview tags as its landing page.

Jupyter Book's root `index.html` is a bare `<meta http-equiv="Refresh">` stub that
sends browsers to the root document (`intro.html`). Link-preview crawlers (LinkedIn,
Slack, X) read the page they are given and do not follow that redirect, so a link to
https://beaker12.github.io/llmatlas/ previewed as an empty card.

After the HTML build this extension rewrites the stub: it copies the description,
Open Graph and Twitter tags that sphinxext-opengraph wrote into the landing page,
points og:url at the site root, adds a canonical link to the landing page, and keeps
the same redirect. Any other `index.html` (one that is not the short stub) is left
alone.
"""
import html
import re
from pathlib import Path

STUB_MAX_BYTES = 512
REFRESH = re.compile(r'http-equiv="Refresh"\s+content="0;\s*url=([^"\s]+)"', re.I)
PREVIEW_META = re.compile(r'<meta\s+(?:property="og:[^"]+"|name="description"|name="twitter:[^"]+")[^>]*>')
OG_URL = re.compile(r'(<meta\s+property="og:url"\s+content=")[^"]*(")')
TITLE = re.compile(r"<title>(.*?)</title>", re.S)


def root_page(landing: str, site_url: str, target: str) -> str:
    """Return the replacement root page that redirects to `target` (whose HTML is `landing`)."""
    metas = [OG_URL.sub(lambda m: m.group(1) + html.escape(site_url) + m.group(2), tag)
             for tag in PREVIEW_META.findall(landing)]
    found = TITLE.search(landing)
    title = found.group(1).strip() if found else "Redirecting"
    head = "\n".join(f"  {tag}" for tag in metas)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        f"  <title>{title}</title>\n"
        f'  <link rel="canonical" href="{html.escape(site_url + target)}" />\n'
        f"{head}\n"
        f'  <meta http-equiv="Refresh" content="0; url={html.escape(target)}" />\n'
        "</head>\n"
        f'<body><p><a href="{html.escape(target)}">{title}</a></p></body>\n'
        "</html>\n"
    )


def _rewrite_root(app, exception):
    if exception is not None or app.builder.format != "html":
        return
    outdir = Path(app.outdir)
    index = outdir / "index.html"
    if not index.is_file() or index.stat().st_size > STUB_MAX_BYTES:
        return
    stub = index.read_text(encoding="utf-8")
    match = REFRESH.search(stub)
    if not match:
        return
    target = match.group(1)
    landing = outdir / target
    if not landing.is_file():
        return
    site_url = app.config.ogp_site_url or ""
    index.write_text(root_page(landing.read_text(encoding="utf-8"), site_url, target),
                     encoding="utf-8")


def setup(app):
    # Run after sphinx-external-toc (default priority 500) has written the stub.
    app.connect("build-finished", _rewrite_root, priority=900)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
