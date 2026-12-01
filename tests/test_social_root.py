"""The `_ext/social_root.py` build hook that gives the site root link-preview tags."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_ext"))

import social_root  # noqa: E402

SITE = "https://example.org/book/"
STUB = '<meta http-equiv="Refresh" content="0; url=intro.html" />'
LANDING = """<html><head>
<title>My Book &#8212; Intro</title>
<meta name="description" content="What the book is about." />
<meta property="og:title" content="My Book" />
<meta property="og:url" content="https://example.org/book/intro.html" />
<meta property="og:image" content="https://example.org/book/_static/card.png" />
<meta name="twitter:card" content="summary_large_image" />
<meta name="viewport" content="width=device-width" />
</head><body>Intro</body></html>"""


def _build(tmp_path, index_text, exception=None, fmt="html"):
    (tmp_path / "index.html").write_text(index_text, encoding="utf-8")
    (tmp_path / "intro.html").write_text(LANDING, encoding="utf-8")
    app = SimpleNamespace(outdir=str(tmp_path), builder=SimpleNamespace(format=fmt),
                          config=SimpleNamespace(ogp_site_url=SITE))
    social_root._rewrite_root(app, exception)
    return (tmp_path / "index.html").read_text(encoding="utf-8")


def test_stub_gets_the_landing_page_preview_tags(tmp_path):
    page = _build(tmp_path, STUB)
    assert '<meta property="og:title" content="My Book" />' in page
    assert '<meta property="og:image" content="https://example.org/book/_static/card.png" />' in page
    assert '<meta name="description" content="What the book is about." />' in page
    assert '<meta name="twitter:card" content="summary_large_image" />' in page
    assert "viewport" not in page


def test_og_url_points_at_the_site_root_and_canonical_at_the_landing_page(tmp_path):
    page = _build(tmp_path, STUB)
    assert f'<meta property="og:url" content="{SITE}" />' in page
    assert f'<link rel="canonical" href="{SITE}intro.html" />' in page


def test_redirect_and_title_are_kept(tmp_path):
    page = _build(tmp_path, STUB)
    assert '<meta http-equiv="Refresh" content="0; url=intro.html" />' in page
    assert "<title>My Book &#8212; Intro</title>" in page


def test_a_real_index_page_is_left_alone(tmp_path):
    real = "<html><head><title>Home</title></head><body>" + "x" * 1000 + "</body></html>"
    assert _build(tmp_path, real) == real


def test_nothing_happens_after_a_failed_or_non_html_build(tmp_path):
    assert _build(tmp_path, STUB, exception=RuntimeError("boom")) == STUB
    assert _build(tmp_path, STUB, fmt="latex") == STUB
