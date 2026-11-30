"""Local preview of the Jekyll report; GitHub Pages builds index.md itself."""
from pathlib import Path
import re
import shutil
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    # Sol can install the supplied build wheel offline into this directory.
    sys.path.insert(0, str(root.parent/".site-deps"))
    import markdown
    source = (root/"index.md").read_text(encoding="utf-8")
    if source.startswith("---"):
        source = source.split("---", 2)[2]
    source = source.replace("{% raw %}", "").replace("{% endraw %}", "")
    # Preserve MathJax delimiters and TeX before Markdown processes escapes.
    formulas = []
    def protect(match):
        raw = match.group(0)[2:-2]
        formulas.append((r"\["+raw+r"\]") if "\n" in raw else (r"\("+raw+r"\)"))
        return f"TEXPLACEHOLDER{len(formulas)-1}END"
    # Kramdown uses $$ for both inline and block math. Match its generated
    # MathJax delimiters while using Python Markdown for the local preview.
    source = re.sub(r"\$\$.*?\$\$", protect, source, flags=re.S)
    html = markdown.markdown(source, extensions=["tables", "fenced_code", "md_in_html"])
    for i, formula in enumerate(formulas):
        html = html.replace(f"TEXPLACEHOLDER{i}END", formula)
    layout = (root/"_layouts/default.html").read_text(encoding="utf-8")
    html = layout.replace("{{ content }}", html).replace("{{ page.title | default: site.title }}", "The cost of a corner | L-bend optimization")
    destination = root/"_site"
    destination.mkdir(exist_ok=True)
    (destination/"index.html").write_text(html, encoding="utf-8")
    shutil.copytree(root/"assets", destination/"assets", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("progress-*.json", "results-before-full-study.json"))
    readme = root.parent/"README.md" if (root.parent/"README.md").exists() else root/"README.md"
    shutil.copy2(readme, destination/"README.md")
    report = root/"REPORT.md" if (root/"REPORT.md").exists() else root.parent/"REPORT.md"
    if report.exists():
        shutil.copy2(report, destination/"REPORT.md")
    if (root.parent/"AUDIT.md").exists():
        shutil.copy2(root.parent/"AUDIT.md", destination/"AUDIT.md")
    (destination/".nojekyll").touch()
    print(f"Built {destination / 'index.html'}")


if __name__ == "__main__":
    main()
