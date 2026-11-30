"""Local preview of the Jekyll report; GitHub Pages builds index.md itself."""
from pathlib import Path
import re
import shutil


def main():
    import markdown
    root = Path(__file__).resolve().parents[1]
    source = (root/"index.md").read_text(encoding="utf-8")
    if source.startswith("---"):
        source = source.split("---", 2)[2]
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
    shutil.copytree(root/"assets", destination/"assets", dirs_exist_ok=True)
    shutil.copy2(root/"README.md", destination/"README.md")
    report = root/"REPORT.md" if (root/"REPORT.md").exists() else root.parent/"REPORT.md"
    if report.exists():
        shutil.copy2(report, destination/"REPORT.md")
    (destination/".nojekyll").touch()
    print(f"Built {destination / 'index.html'}")


if __name__ == "__main__":
    main()
