"""One command for numerical study, report, plots, static site and source audit."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maxiter", type=int, default=50)
    p.add_argument("--saved-only", action="store_true", help="Regenerate documents from saved evidence without CFD")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    def run(name, *options):
        subprocess.run([sys.executable, "-B", str(root/"src"/name), *map(str, options)], check=True)
    if not args.saved_only:
        run("full_study.py", "--maxiter", args.maxiter)
    run("validate_results.py")
    run("write_report.py", "--output", root.parent/"REPORT.md")
    run("audit.py")
    run("build_site.py")
    run("check_markdown.py")


if __name__ == "__main__":
    main()
