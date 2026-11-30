"""Evidence-based rubric audit; reports gaps, never awards a numerical grade."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import hashlib

ROOT = Path(__file__).resolve().parents[1]
SPEC_URL = "https://designinformaticslab.github.io/DesignOptimization2025/project4.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser-evidence", type=Path)
    args = parser.parse_args()
    data = json.loads((ROOT/"assets/results.json").read_text(encoding="utf-8"))
    page = (ROOT/"index.md").read_text(encoding="utf-8")
    viewer = (ROOT/"assets/viewer.js").read_text(encoding="utf-8")
    layout = (ROOT/"_layouts/default.html").read_text(encoding="utf-8")
    geom = (ROOT/"src/geometry.py").read_text(encoding="utf-8")
    solver = (ROOT/"src/solver.py").read_text(encoding="utf-8")
    browser_path = args.browser_evidence or ROOT/"assets/browser-check.json"
    browser = json.loads(browser_path.read_text(encoding="utf-8")) if browser_path.exists() else {}
    browser_current = (browser.get("results_sha256") == hashlib.sha256((ROOT/"assets/results.json").read_bytes()).hexdigest()
                       and browser.get("viewer_sha256") == hashlib.sha256((ROOT/"assets/viewer.js").read_bytes()).hexdigest())
    if not browser_current:
        browser["passed"] = False
    math_check = browser.get("markdown_rendering", {})
    if math_check:
        text_hash = lambda path: hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        math_current = all(text_hash(ROOT.parent / name) == digest
                           for name, digest in math_check.get("source_sha256", {}).items())
        browser["passed"] = bool(browser.get("passed") and math_check.get("passed") and math_current)
    runs, v = data.get("runs", {}), data.get("verification", {})
    rows = []
    def check(group, item, passed, evidence, note=""):
        rows.append(dict(group=group, item=item, status="PASS" if passed else "FAIL", evidence=evidence, note=note))
    check("custom", "PDE objective and two PDE constraints", all(k in (ROOT/"src/functionals.py").read_text() for k in ("objective=f", "g1=g1", "g2=g2")), "src/functionals.py:evaluate")
    check("custom", "Twenty design variables", "N_DESIGN = 20" in geom, "src/geometry.py:N_DESIGN")
    check("custom", "N2 and linear comparison", "custom_vjp" in solver and set(runs) >= {"stokes", "rans"}, "src/solver.py; results.json:runs")
    check("custom", "True circular 3D display", "np.cos(theta)" in (ROOT/"src/export_3d.py").read_text(), "src/export_3d.py:sweep")
    check("custom", "One-command study entry point", (ROOT/"src/reproduce.py").exists(), "README.md; src/reproduce.py", "Fresh numerical component and saved-data wrapper execution are recorded separately")
    check("viewer", "Linked initial/final views", "camera.position.copy(camera.position)" in viewer and "view-grid" in page, "assets/viewer.js:createView")
    check("viewer", "True 3D geometry and mapping caveat", "circular" in page and "not a 3D CFD" in page, "index.md:viewer; src/export_3d.py")
    check("viewer", "Sequential colors and color bar", "Cividis" in viewer and 'id="colorbar"' in page, "assets/viewer.js:palette; index.md:legend")
    check("viewer", "Q1 cross-section field interpolation", "np.interp" in (ROOT/"src/export_3d.py").read_text(), "src/export_3d.py:sweep")
    check("viewer", "Iteration animation", "setInterval" in viewer and 'id="play"' in page, "assets/viewer.js:play handler")
    check("viewer", "Raycaster inspection", "Raycaster" in viewer and "bary" in viewer, "assets/viewer.js:inspect")
    check("viewer", "All-constraint values and badges", all(k in viewer for k in ("limits.epsilon_uniformity", "limits.tau_max", "minimum_clearance", "FAIL")), "assets/viewer.js:addMetric")
    unguarded = re.sub(r"\{% raw %\}.*?\{% endraw %\}", "", page, flags=re.S)
    check("viewer", "Relative data path and pinned libraries", "fetch('assets/results.json')" in viewer and "three@0.160.0" in layout and "mathjax@3.2.2" in layout and "{{" not in unguarded and "{%" not in unguarded,
          "assets/viewer.js:init; _layouts/default.html", "No unsafe Liquid delimiters occur in the report math")
    sections = ("Structure and formulation", "Analysis model", "Verification", "Verification and sensitivities",
                "Optimization and nonlinear comparison", "Nonlinear component comparison", "Evidence at a glance", "Bonus scope", "Limitations", "AI-use statement")
    for title in sections:
        check("report", title, "## "+title in page, "index.md:"+title)
    check("report", "Summary and 3D comparison at top", 'id="headline-results"' in page and 'class="viewer"' in page, "index.md:opening summary and viewer")
    check("browser", "Local HTTP / WebGL / controls / phone layout", bool(browser.get("passed")), "assets/browser-check.json", "Requires observed browser results, not source inspection")
    check("browser", "Rendered Markdown math and standalone documents", bool(math_check.get("passed")) and bool(browser.get("passed")),
          "assets/browser-check.json:markdown_rendering; src/check_markdown.py", "Expected/observed MathJax counts, phone equation layout, figures and local links")
    timing_ok = all(v.get("timings", {}).get(mode, {}).get("fd_forward_solves") == 40 for mode in ("stokes", "rans"))
    gradient_ok = timing_ok and all(max(v["timings"][mode]["full_gradient_relative_errors"]) < .005 for mode in ("stokes", "rans"))
    kkt_ok = all(r.get("status") == "converged" and r.get("kkt") and r["kkt"]["primal_violation"] <= 1e-5
                 and r["kkt"]["stationarity_inf"] <= 1e-3 and r["kkt"]["complementarity_inf"] <= 1e-4 for r in runs.values()) and len(runs) == 2
    structural_viewer = all(r["status"] == "PASS" for r in rows if r["group"] == "viewer")
    structural_custom = all(r["status"] == "PASS" for r in rows if r["group"] == "custom")
    categories = [
        ("Structure and formulation", 10, structural_custom and "## Structure and formulation" in page, "index.md:Structure and formulation", "Exploratory limits are identified; human engineering acceptance remains necessary"),
        ("Analysis code and verification", 20, bool(v.get("passed")) and bool(v.get("nonlinear_benchmark_passed")), "src/full_study.py; REPORT.md:Verification ladder", "Element, exact linear/nonlinear flow, refinement, balance, invariance and gradient checks; turbulent closure validation remains a limitation"),
        ("Sensitivity analysis", 20, gradient_ok and "Explicit adjoint right-hand sides" in page and (ROOT/"assets/taylor.svg").exists(), "index.md:Verification and sensitivities; results.json:verification.timings", "All responses and all 20 shape variables checked; no forced second-order trend"),
        ("Optimization", 15, kkt_ok, "REPORT.md:Optimization termination and KKT evidence", "Requires both convergence and the stated KKT tolerances; no assumption about active multipliers"),
        ("Nonlinear component", 15, kkt_ok and bool(v.get("nonlinear_benchmark_passed")), "index.md:Nonlinear component comparison", "Nonlinear inertia benchmark and both designs; model-specific caps are disclosed and cross-evaluations separate geometry from physics"),
        ("Website and 3D comparison", 10, structural_viewer and bool(browser.get("passed")), "index.md:viewer; assets/browser-check.json", "Source checks plus observed browser behavior"),
        ("Reproducibility", 5, (ROOT/"src/reproduce.py").exists() and (ROOT.parent/"REPORT.md").exists() and data.get("status") != "running", "README.md; src/reproduce.py; results.json:provenance", "Numerical and saved-data executions documented; environment dependencies required"),
        ("Presentation and clarity", 5, all("## "+s in page for s in sections), "index.md; REPORT.md", "Automated section coverage; readability still needs human review"),
        ("N2 bonus", 5, bool(v.get("nonlinear_benchmark_passed")), "index.md:Bonus scope", "Exact Kovasznay inertia benchmark; SA=0 there, so this does not validate a turbulent closure"),
    ]
    def repository_path(evidence):
        evidence = re.sub(r"(?<![/\w])results\.json", "assets/results.json", evidence)
        return re.sub(r"(?<![/\w])(?=(?:src/|assets/|index\.md|_layouts/))", "project4-lbend/", evidence)
    for row in rows:
        row["evidence"] = repository_path(row["evidence"])
    result = dict(specification=SPEC_URL, audited_at=datetime.now(timezone.utc).isoformat(), checks=rows,
                  categories=[dict(category=n, points=p, status="PASS" if ok else "FAIL", evidence=repository_path(e), note=note) for n,p,ok,e,note in categories],
                  grading_note="Checklist evidence, not an awarded grade. No Canvas submission, instructor approval, or independent human verification is assumed.")
    (ROOT/"assets/audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Project 4 self-audit", "", f"Specification: {SPEC_URL}", "", result["grading_note"], "",
             "| Rubric category | Available points | Status | Evidence | Remaining issue / scope |", "|---|---:|---|---|---|"]
    lines += [f"| {r['category']} | {r['points']} | {r['status']} | {r['evidence']} | {r['note']} |" for r in result["categories"]]
    lines += ["", "## Individual checklist", "", "| Group | Check | Status | Evidence |", "|---|---|---|---|"]
    lines += [f"| {r['group']} | {r['item']} | {r['status']} | {r['evidence']} |" for r in rows]
    (ROOT.parent/"AUDIT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    for row in result["categories"]:
        print(f"{row['status']:4} {row['category']} ({row['points']} available): {row['evidence']}")


if __name__ == "__main__":
    main()
