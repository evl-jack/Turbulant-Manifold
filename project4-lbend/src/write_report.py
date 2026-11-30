"""Render a standalone engineering report from the same JSON as the viewer."""
import argparse
import json
from pathlib import Path
import re
try:
    from .plots import taylor_svg
except ImportError:
    from plots import taylor_svg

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
    lines += ["", "Mode-specific limits (measured baseline policy, not outcome fitting):", "",
              "| Model | Uniformity cap | KS shear cap |", "|---|---:|---:|"]
    for mode, run in data["runs"].items():
        limit = run.get("limits") or data["limits"].get("by_mode", {}).get(mode) or data["limits"]
        lines.append(f"| {mode} | {number(limit.get('epsilon_uniformity'))} | {number(limit.get('tau_max'))} |")
    lines += ["", "KS aggregation parameter is 50 in reciprocal kinematic-shear units. Geometry requires clearance ≥ 0.5D, positive quad corners and no wall intersections.", "",
              "## Optimization termination and KKT evidence", ""]
    for mode, run in data["runs"].items():
        lines += [f"### {mode.title()}", "", f"Status: **{run.get('status')}**. {run.get('message', run.get('error', ''))}", ""]
        if (run.get("final") or {}).get("metrics") and (run.get("initial") or {}).get("metrics"):
            change = 100*(run["final"]["metrics"]["objective"]/run["initial"]["metrics"]["objective"]-1)
            lines += [f"The final attempted design changes the objective by {change:+.4g}% relative to the rounded start. " +
                      ("SLSQP reports convergence; assess residuals and physical validation separately." if run.get("status") == "converged" else "Termination and feasibility do not establish a converged optimum."), ""]
            final = run["final"]
            geometry = final.get("geometry", {})
            lines += [f"Final minimum clearance: {number(geometry.get('minimum_clearance'))}; "
                      f"minimum corner cross-product: {number(geometry.get('minimum_corner_jacobian'))}; "
                      f"geometry valid: {geometry.get('valid')}. "
                      f"Uniformity residual g1={number(final['metrics'].get('g1'))}; shear residual g2={number(final['metrics'].get('g2'))}.", ""]
        kkt = run.get("kkt")
        if kkt:
            lines += [f"Recovered KKT stationarity infinity norm: {number(kkt['stationarity_inf'])}; "
                      f"primal violation: {number(kkt['primal_violation'])}; "
                      f"complementarity infinity norm: {number(kkt['complementarity_inf'])}.", "",
                      "| Active constraint | Slack | Recovered multiplier |", "|---|---:|---:|"]
            lines += [f"| {a['name']} | {number(a['slack'])} | {number(a['multiplier'])} |" for a in kkt["active"]]
            lines += ["", "Multipliers are nonnegative least-squares estimates for the scaled objective, including active bounds. "
                      "SciPy QP multipliers are retained in the JSON. Infeasible iterates do not satisfy KKT optimality.", ""]
            uniformity_multiplier = next((a["multiplier"] for a in kkt["active"] if a["name"] == "outlet_uniformity"), 0.)
            lines += [(f"A local uniformity-cap relaxation of 0.001 predicts pressure-loss change "
                       f"{number(-.001*uniformity_multiplier*run['objective_scale'])} m²/s² from the recovered multiplier. "
                       "This is a local first-order estimate, not a new optimization run." if uniformity_multiplier > 0 else
                       "The recovered outlet-uniformity constraint is inactive; the listed design bounds determine the active restrictions."), ""]
    v = data.get("verification", {})
    lines += ["## Verification evidence", "",
              f"Saved discrete verification at Re = {v.get('Re', 'not recorded')}: **{'PASS' if v.get('passed') else 'INCOMPLETE / FAIL'}**. "
              "This checks the implemented discrete equations and sensitivities, not turbulent physical accuracy.", "",
              "| Component | Saved value |", "|---|---:|"]
    for key, val in v.get("components", {}).items():
        if isinstance(val, (float, int)) and not isinstance(val, bool):
            lines.append(f"| {key} | {number(val)} |")
    lines += ["", "### Verification ladder", "",
              "| Test | Computed | Exact | Error | Acceptance | Status |", "|---|---:|---:|---:|---:|---|"]
    for item in v.get("ladder", []):
        lines.append(f"| {item['test']} | {number(item['computed'])} | {number(item['exact'])} | {number(item['relative_error'])} | {number(item['tolerance'])} | {'PASS' if item['passed'] else 'FAIL'} |")
    lines += ["", v.get("zero_reference_error_convention", "Zero references use the named absolute/normalized discrepancy."), "",
              "### Analytical Poiseuille refinement", "", v.get("poiseuille_boundary_conditions", "Not run"), "",
              "| Axial × across cells | Computed pressure drop | Exact | Relative error |", "|---|---:|---:|---:|"]
    for level in v.get("poiseuille_levels", []):
        lines.append(f"| {level['nx']} × {level['ny']} | {number(level['computed'])} | {number(level['exact'])} | {number(level['relative_error'])} |")
    nonlinear = v.get("nonlinear_benchmark", {})
    lines += ["", "### Exact nonlinear Navier–Stokes benchmark", "", nonlinear.get("scope", "Not run"), "",
              "| Cells per direction | Velocity relative L2 error | Pressure relative L2 error | Observed Newton orders |", "|---|---:|---:|---|"]
    for level in nonlinear.get("levels", []):
        lines.append(f"| {level['cells']} | {number(level['velocity_relative_L2_error'])} | {number(level['pressure_relative_L2_error'])} | " + ", ".join(number(x) for x in level["newton_orders"]) + " |")
    if nonlinear.get("reference"):
        lines += ["", f"[Original Kovasznay reference]({nonlinear['reference']}). Exact velocity is imposed on the full boundary and one analytical pressure gauge is fixed. No volume forcing is manufactured.", ""]
    lines += ["", "### Cross-evaluation of final geometries", "",
              "| Evaluation physics | Geometry optimized with | Pressure loss | Outlet non-uniformity |", "|---|---|---:|---:|"]
    for physics, designs in data.get("cross_evaluation", {}).items():
        for design, values in designs.items():
            lines.append(f"| {physics} | {design} | " + ("PDE did not converge | Not evaluated |" if values.get("error") else f"{number(values.get('objective'))} | {number(values.get('outlet_uniformity'))} |"))
    lines += ["", f"### Response gradient checks at Re = {number(data['Re'])}", "",
              "Centered differences and full coupled adjoints use the same reproducible unit direction in the 20 scaled variables.", "",
              "| Model | Step | Objective relative error | Uniformity relative error | Shear relative error |",
              "|---|---:|---:|---:|---:|"]
    for mode, run in data["runs"].items():
        for row in run.get("gradient_check", {}).get("rows", []):
            lines.append(f"| {mode} | {row['epsilon']:.0e} | " + " | ".join(number(x) for x in row["relative_error"]) + " |")
    lines += ["", "![Measured gradient-error step sweep with an O(epsilon²) reference](project4-lbend/assets/taylor.svg)", "",
              "The reference line has arbitrary vertical placement. Flat/upturned data at tiny steps are reported as measured, "
              "not forced to second order; float64 cancellation and Newton stopping error may dominate. "
              "The all-20-variable FD check is reported separately from the directional step sweep.", "",
              "### Post-JIT wall-clock cost", "",
              "| Model | One forward (s) | Three adjoints + VJPs (s) | Forty FD solves (s) | FD / (forward + adjoints) |", "|---|---:|---:|---:|---:|"]
    for mode, cost in v.get("timings", {}).items():
        lines.append(f"| {mode} | " + " | ".join(number(cost.get(key)) for key in ("t_forward_sec", "t_adjoint_3_responses_sec", "t_fd_20vars_sec", "speedup_ratio")) + " |")
    lines += ["", "Ratios above one favor adjoints; ratios below one favor FD. The complete AD geometry path can cost more than forty very small linear solves. No speed advantage is assumed.", ""]
    lines += ["", "These are actual forty-solve measurements after warm-up. Both caches are cleared before every timed "
              "forward solve; all timed solves use the same zero/Stokes/Re-continuation initialization. "
              "Adjoint costs cover the complete production reduced-gradient path with the forward state cached: "
              "three sparse transposes, residual VJPs, direct functional geometry and spline/distance design pullbacks. "
              "FD mesh construction/materialization and JIT compilation are excluded. Core-only timings are retained separately. "
              "Complete timing scopes, hardware provenance and transpose residuals are saved in the JSON.", ""]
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
        svg_path = ROOT/"assets/taylor.svg"
        if not svg_path.exists() or svg_path.read_text(encoding="utf-8") != taylor_svg(json.loads((ROOT/"assets/results.json").read_text(encoding="utf-8"))):
            raise SystemExit("Taylor SVG is stale: regenerate it from assets/results.json")
        print("Report matches saved evidence")
    else:
        args.output.write_text(report, encoding="utf-8")
        (ROOT/"assets/taylor.svg").write_text(taylor_svg(json.loads((ROOT/"assets/results.json").read_text(encoding="utf-8"))), encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
