"""Regression checks for Markdown/TeX preservation and built document links."""
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

from build_site import ROOT, render_markdown, rewrite_links


class Document(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.math = []
        self.links = []
        self.active = None
        self.expected = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "data-math-expected" in attrs:
            self.expected = int(attrs["data-math-expected"])
        if "data-math-id" in attrs:
            self.active = []
        elif self.active is not None:
            raise AssertionError("Markdown inserted an HTML element inside TeX")
        for name in ("href", "src"):
            if name in attrs:
                self.links.append(attrs[name])

    def handle_endtag(self, tag):
        if self.active is not None:
            self.math.append("".join(self.active))
            self.active = None

    def handle_data(self, data):
        if self.active is not None:
            self.active.append(data)


def main():
    inline = r"\tau_* + w_{SA} + \text{a < b}"
    block = "\\begin{aligned}\na&=b\\\\\nc&=d\n\\end{aligned}"
    source = f"Inline ${inline}$. Legacy $${inline}$$.\n\n$$\n{block}\n$$\n\n"
    source += "Literal `$not_math$`.\n\n```bash\necho $NOT_MATH\n```\n"
    rendered, count = render_markdown(source)
    parsed = Document()
    parsed.feed(rendered)
    assert count == 3 and parsed.math == [r"\(" + inline + r"\)", r"\(" + inline + r"\)", r"\[" + block + r"\]"]
    assert '<code>$not_math$</code>' in rendered and 'echo $NOT_MATH' in rendered
    assert 'src="assets/taylor.svg"' in rewrite_links('<img src="project4-lbend/assets/taylor.svg">')
    destination = ROOT / "_site"
    pages = list(destination.glob("*.html"))
    assert len(pages) >= 6
    for page in pages:
        html = page.read_text(encoding="utf-8")
        parsed = Document()
        parsed.feed(html)
        assert parsed.expected == len(parsed.math), (page.name, "missing math")
        assert not re.search(r"(?:TEXPLACEHOLDER|P4MATHTOKEN)\d+", html)
        for link in parsed.links:
            target = urlsplit(link)
            if target.scheme or target.netloc or not target.path:
                continue
            assert (page.parent / unquote(target.path)).exists(), (page.name, "broken local link", link)
        if page.name != "index.html":
            assert 'src="assets/viewer.js"' not in html, (page.name, "viewer loaded on document page")
        print(f"PASS {page.name}: {len(parsed.math)} intact expressions; all local links resolve")
    print("PASS code spans, dollar dialects, aligned equations, HTML escaping and report image paths")


if __name__ == "__main__":
    main()
