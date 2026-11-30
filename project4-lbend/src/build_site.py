"""Build every report Markdown page with the same math-preserving renderer."""
from html import escape
from pathlib import Path
import re
import shutil
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
# Protect code first: shell variables and literal TeX examples are not math.
TOKENS = re.compile(
    r"(?P<code>^```[^\n]*\n.*?^```[ \t]*$|`[^`\n]*`)"
    r"|(?P<double>\$\$.*?\$\$)"
    r"|(?P<inline>(?<![\\$])\$(?!\$)(?:\\.|[^$\\\n])+\$(?!\$))",
    re.M | re.S,
)
PAGES = {
    "index.md": "index.html", "REPORT.md": "REPORT.html",
    "README.md": "README.html", "AUDIT.md": "AUDIT.html",
    "SOL_RUN.md": "SOL_RUN.html", "project4-lbend/README.md": "MODEL_README.html",
}


def render_markdown(source):
    """Preserve both Kramdown $$inline$$ and GitHub $inline$ mathematics."""
    sys.path.insert(0, str(ROOT.parent / ".site-deps"))
    import markdown
    formulas = []
    if "P4MATHTOKEN" in source:
        raise ValueError("Reserved math placeholder in document")
    source = source.replace("{% raw %}", "").replace("{% endraw %}", "")

    def protect(match):
        if match.lastgroup == "code":
            return match.group()
        double = match.lastgroup == "double"
        raw = match.group()[2:-2] if double else match.group()[1:-1]
        display = double and "\n" in raw
        # Escape aligned's & and comparisons before restoring TeX into HTML.
        tex = escape(raw.strip(), quote=False)
        delimiters = (r"\[", r"\]") if display else (r"\(", r"\)")
        tag = "div" if display else "span"
        index = len(formulas)
        formulas.append((display, f'<{tag} class="math-{tag}" data-math-id="{index}">{delimiters[0]}{tex}{delimiters[1]}</{tag}>'))
        return f"P4MATHTOKEN{index}END"

    protected = TOKENS.sub(protect, source)
    html = markdown.markdown(protected, extensions=["tables", "fenced_code", "md_in_html"])
    for index, (display, formula) in enumerate(formulas):
        token = f"P4MATHTOKEN{index}END"
        if display:
            html = html.replace(f"<p>{token}</p>", formula)
        html = html.replace(token, formula)
    return html, len(formulas)


def rewrite_links(html):
    def replace(match):
        attribute, quote, target = match.groups()
        parts = urlsplit(target)
        if parts.scheme or parts.netloc or not parts.path:
            return match.group()
        path = parts.path
        if path.startswith("project4-lbend/assets/"):
            path = path.removeprefix("project4-lbend/")
        elif path in PAGES:
            path = PAGES[path]
        elif path.startswith("../") and path[3:] in PAGES:
            path = PAGES[path[3:]]
        elif path.startswith("project4-lbend/") or path.startswith(".github/"):
            path = "https://github.com/evl-jack/Turbulant-Manifold/blob/main/" + path
        suffix = ("?" + parts.query if parts.query else "") + ("#" + parts.fragment if parts.fragment else "")
        return f"{attribute}={quote}{path}{suffix}{quote}"
    return re.sub(r"(href|src)=([\"'])(.*?)[\"']", replace, html)


def main():
    destination = ROOT / "_site"
    destination.mkdir(exist_ok=True)
    layout = (ROOT / "_layouts/default.html").read_text(encoding="utf-8")
    sources = [(ROOT / "index.md", "index.html")]
    sources += [(ROOT.parent / name, output) for name, output in PAGES.items()
                if name not in ("index.md", "project4-lbend/README.md")]
    sources.append((ROOT / "README.md", "MODEL_README.html"))
    for source_path, output in sources:
        if not source_path.exists():
            continue
        source = source_path.read_text(encoding="utf-8")
        if source.startswith("---"):
            source = source.split("---", 2)[2]
        body, math_count = render_markdown(source)
        body = rewrite_links(body)
        interactive = output == "index.html"
        title = "The cost of a corner | L-bend optimization" if interactive else re.search(r"^#\s+(.+)$", source, re.M).group(1)
        page = layout.replace("{{ content }}", body).replace("{{ page.title | default: site.title }}", escape(title))
        page = page.replace("<main>", f'<main data-math-expected="{math_count}" class="{"interactive-report" if interactive else "document"}">')
        if not interactive:
            page = page.replace('  <script type="module" src="assets/viewer.js"></script>', "")
        (destination / output).write_text(page, encoding="utf-8")
        print(f"Built {output}: {math_count} protected math expressions")
    shutil.copytree(ROOT / "assets", destination / "assets", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("progress-*.json", "results-before-full-study.json"))
    for name in ("README.md", "REPORT.md", "AUDIT.md", "SOL_RUN.md"):
        if (ROOT.parent / name).exists():
            shutil.copy2(ROOT.parent / name, destination / name)
    if (ROOT.parent / "evidence").exists():
        shutil.copytree(ROOT.parent / "evidence", destination / "evidence", dirs_exist_ok=True)
    (destination / ".nojekyll").touch()


if __name__ == "__main__":
    main()
