# Project 4 self-audit

Specification: https://designinformaticslab.github.io/DesignOptimization2025/project4.html

Checklist evidence, not an awarded grade. No Canvas submission, instructor approval, or independent human verification is assumed.

| Rubric category | Available points | Status | Evidence | Remaining issue / scope |
|---|---:|---|---|---|
| Structure and formulation | 10 | PASS | project4-lbend/index.md:Structure and formulation | Exploratory limits are identified; human engineering acceptance remains necessary |
| Analysis code and verification | 20 | PASS | project4-lbend/src/full_study.py; REPORT.md:Verification ladder | Element, exact linear/nonlinear flow, refinement, balance, invariance and gradient checks; turbulent closure validation remains a limitation |
| Sensitivity analysis | 20 | PASS | project4-lbend/index.md:Verification and sensitivities; project4-lbend/assets/results.json:verification.timings | All responses and all 20 shape variables checked; no forced second-order trend |
| Optimization | 15 | PASS | REPORT.md:Optimization termination and KKT evidence | Requires both convergence and the stated KKT tolerances; no assumption about active multipliers |
| Nonlinear component | 15 | PASS | project4-lbend/index.md:Nonlinear component comparison | Nonlinear inertia benchmark and both designs; model-specific caps are disclosed and cross-evaluations separate geometry from physics |
| Website and 3D comparison | 10 | PASS | project4-lbend/index.md:viewer; project4-lbend/assets/browser-check.json | Source checks plus observed browser behavior |
| Reproducibility | 5 | PASS | README.md; project4-lbend/src/reproduce.py; project4-lbend/assets/results.json:provenance | Numerical and saved-data executions documented; environment dependencies required |
| Presentation and clarity | 5 | PASS | project4-lbend/index.md; REPORT.md | Automated section coverage; readability still needs human review |
| N2 bonus | 5 | PASS | project4-lbend/index.md:Bonus scope | Exact Kovasznay inertia benchmark; SA=0 there, so this does not validate a turbulent closure |

## Individual checklist

| Group | Check | Status | Evidence |
|---|---|---|---|
| custom | PDE objective and two PDE constraints | PASS | project4-lbend/src/functionals.py:evaluate |
| custom | Twenty design variables | PASS | project4-lbend/src/geometry.py:N_DESIGN |
| custom | N2 and linear comparison | PASS | project4-lbend/src/solver.py; project4-lbend/assets/results.json:runs |
| custom | True circular 3D display | PASS | project4-lbend/src/export_3d.py:sweep |
| custom | One-command study entry point | PASS | README.md; project4-lbend/src/reproduce.py |
| viewer | Linked initial/final views | PASS | project4-lbend/assets/viewer.js:createView |
| viewer | True 3D geometry and mapping caveat | PASS | project4-lbend/index.md:viewer; project4-lbend/src/export_3d.py |
| viewer | Sequential colors and color bar | PASS | project4-lbend/assets/viewer.js:palette; project4-lbend/index.md:legend |
| viewer | Q1 cross-section field interpolation | PASS | project4-lbend/src/export_3d.py:sweep |
| viewer | Iteration animation | PASS | project4-lbend/assets/viewer.js:play handler |
| viewer | Raycaster inspection | PASS | project4-lbend/assets/viewer.js:inspect |
| viewer | All-constraint values and badges | PASS | project4-lbend/assets/viewer.js:addMetric |
| viewer | Relative data path and pinned libraries | PASS | project4-lbend/assets/viewer.js:init; project4-lbend/_layouts/default.html |
| report | Structure and formulation | PASS | project4-lbend/index.md:Structure and formulation |
| report | Analysis model | PASS | project4-lbend/index.md:Analysis model |
| report | Verification | PASS | project4-lbend/index.md:Verification |
| report | Verification and sensitivities | PASS | project4-lbend/index.md:Verification and sensitivities |
| report | Optimization and nonlinear comparison | PASS | project4-lbend/index.md:Optimization and nonlinear comparison |
| report | Nonlinear component comparison | PASS | project4-lbend/index.md:Nonlinear component comparison |
| report | Evidence at a glance | PASS | project4-lbend/index.md:Evidence at a glance |
| report | Bonus scope | PASS | project4-lbend/index.md:Bonus scope |
| report | Limitations | PASS | project4-lbend/index.md:Limitations |
| report | AI-use statement | PASS | project4-lbend/index.md:AI-use statement |
| report | Summary and 3D comparison at top | PASS | project4-lbend/index.md:opening summary and viewer |
| browser | Local HTTP / WebGL / controls / phone layout | PASS | project4-lbend/assets/browser-check.json |
| browser | Rendered Markdown math and standalone documents | PASS | project4-lbend/assets/browser-check.json:markdown_rendering; project4-lbend/src/check_markdown.py |
