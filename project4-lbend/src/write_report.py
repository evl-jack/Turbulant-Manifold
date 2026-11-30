"""Render a standalone engineering report from the same JSON as the viewer."""
import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def number(value):
    return f"{value:.7g}" if isinstance(value, (float, int)) else "—"


def render():
    data = json.loads((ROOT/"assets/results.json").read_text(encoding="utf-8"))
    lines = ["# Turbulent L-bend shape optimization — engineering report", "",
             "Generated from `project4-lbend/assets/results.json`, the same evidence used by the interactive viewer.", "",
             f"**Saved study status: {data['status']}.** Reynolds number: {number(data['Re'])}. "
             "These are coarse diagnostic runs. No physically validated turbulent optimum is claimed.", "",
             "## Saved results", "",
             "| Model | Design | Pressure loss (m²/s²) | Outlet non-uniformity | KS shear (m²/s²) | Mass error | Constraint status |",
             "|---|---|---:|---:|---:|---:|---|"]
    for mode, run in data["runs"].items():
        for key in ("initial", "final", "sharp"):
            rec = run.get(key)
            if not rec or not rec.get("metrics"):
                continue
            m = rec["metrics"]
            passed = max(m["g1"], m["g2"]) <= 1e-5 and rec.get("geometry", {}).get("valid", True)
            values = " | ".join(number(m[k]) for k in ("objective", "outlet_uniformity", "ks_wall_shear", "mass_error"))
            lines.append(f"| {mode} | {key} | {values} | {'PASS' if passed else 'FAIL'} |")
    lines += ["", f"Limits: outlet non-uniformity ≤ {data['limits']['epsilon_uniformity']}; "
              f"KS shear ≤ {data['limits']['tau_max']}; KS aggregation parameter = {data['limits']['ks_rho']}.", "",
              "## Optimization termination and KKT evidence", ""]
    for mode, run in data["runs"].items():
        lines += [f"### {mode.title()}", "", f"Status: **{run.get('status')}**. {run.get('message', run.get('error', ''))}", ""]
        if run.get("final") and run.get("initial"):
            change = 100*(run["final"]["metrics"]["objective"]/run["initial"]["metrics"]["objective"]-1)
            lines += [f"The final attempted design changes the objective by {change:+.4g}% relative to the rounded start. "
                      "Constraint violation prevents interpreting this as a successful optimum.", ""]
        kkt = run.get("kkt")
        if kkt:
            lines += [f"Recovered KKT stationarity infinity norm: {number(kkt['stationarity_inf'])}; "
                      f"primal violation: {number(kkt['primal_violation'])}; "
                      f"complementarity infinity norm: {number(kkt['complementarity_inf'])}.", "",
                      "| Active constraint | Slack | Recovered multiplier |", "|---|---:|---:|"]
            lines += [f"| {a['name']} | {number(a['slack'])} | {number(a['multiplier'])} |" for a in kkt["active"]]
            lines += ["", "Multipliers are nonnegative least-squares estimates for the scaled objective, including active bounds. "
                      "SciPy QP multipliers are retained in the JSON. Infeasible iterates do not satisfy KKT optimality.", ""]
    v = data.get("verification", {})
    lines += ["## Verification evidence", "",
              f"Saved discrete verification at Re = {v.get('Re', 'not recorded')}: **{'PASS' if v.get('passed') else 'INCOMPLETE / FAIL'}**. "
              "This checks the implemented discrete equations and sensitivities, not turbulent physical accuracy.", "",
              "| Component | Saved value |", "|---|---:|"]
    for key, val in v.get("components", {}).items():
        if isinstance(val, (float, int)) and not isinstance(val, bool):
            lines.append(f"| {key} | {number(val)} |")
    lines += ["", f"### Response gradient checks at Re = {number(data['Re'])}", "",
              "Centered differences and full coupled adjoints use the same reproducible unit direction in the 20 scaled variables.", "",
              "| Model | Step | Objective relative error | Uniformity relative error | Shear relative error |",
              "|---|---:|---:|---:|---:|"]
    for mode, run in data["runs"].items():
        for row in run.get("gradient_check", {}).get("rows", []):
            lines.append(f"| {mode} | {row['epsilon']:.0e} | " + " | ".join(number(x) for x in row["relative_error"]) + " |")
    lines += ["", "### Final forward solves", "",
              "| Model | Final residual | Residual tolerance | Minimum SA variable | Maximum SA variable |",
              "|---|---:|---:|---:|---:|"]
    for mode, run in data["runs"].items():
        diag = (run.get("final") or {}).get("diagnostics") or {}
        lines.append(f"| {mode} | " + " | ".join(number(diag.get(k)) for k in ("final_residual", "tolerance", "minimum_nu_tilde", "maximum_nu_tilde")) + " |")
    lines += ["", "Full Newton residual histories, line-search steps, iteration meshes, geometry gates, and design vectors are retained in the JSON.", ""]
    # Keep mathematical formulation and modeling assumptions consistent with
    # the web report, without embedding its browser-only HTML controls.
    source = (ROOT/"index.md").read_text(encoding="utf-8")
    prose = source[source.index("## Structure and formulation"):]
    prose = re.sub(r"<(div|details)\b[^>]*>.*?</\1>\s*", "", prose, flags=re.S)
    prose = re.sub(r"<[^>]+>", "", prose)
    prose = prose.replace("[README.md](README.md)", "[README.md](README.md)")
    # GitHub Markdown uses single-dollar inline math, unlike Kramdown's $$.
    prose = re.sub(r"\$\$([^\n]*?)\$\$", lambda m: "$"+m.group(1)+"$", prose)
    lines += [prose.strip(), ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"REPORT.md")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = render()
    if args.check:
        if not args.output.exists() or args.output.read_text(encoding="utf-8") != report:
            raise SystemExit("Report is stale: regenerate it from assets/results.json")
        print("Report matches saved evidence")
    else:
        args.output.write_text(report, encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
