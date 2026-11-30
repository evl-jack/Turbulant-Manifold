# Turbulent Manifold — L-bend shape optimization

A project-owned, differentiable 2D channel solver and 20-variable shape
optimization study, with a circular 3D comparison viewer for GitHub Pages.

**[Open the report and interactive viewer](https://evl-jack.github.io/Turbulant-Manifold/)** ·
**[Engineering report](REPORT.md)** ·
**[Saved numerical evidence](project4-lbend/assets/results.json)**

## Current result

The coupled Navier–Stokes / Spalart–Allmaras solver converged on a small
diagnostic mesh at Reynolds number 20,000. Geometry, sparse-Jacobian, and
response-adjoint checks passed. The short Stokes and turbulent SLSQP runs
both violate the prescribed outlet-uniformity limit. They are saved as
**incomplete or infeasible**, not successful optima. Mesh convergence and
turbulent physical validation remain outstanding.

## Repository organization

```text
README.md                      Start here: status, setup, publishing
REPORT.md                      Generated engineering report with result tables
.github/workflows/pages.yml    Builds and deploys the website on main
project4-lbend/
  src/                         Geometry, solver, adjoints, driver, exports
  assets/results.json          Shared source for report tables and viewer
  assets/verification.json     Saved discrete verification evidence
  assets/viewer.js              Three.js comparison and iteration playback
  assets/site.css              Responsive report styling
  _layouts/default.html        Report layout, MathJax, pinned Three.js imports
  index.md                     Web report source and embedded viewer
  requirements.txt             Numerical dependencies
  requirements-build.txt       Lightweight website dependency
  README.md                    Detailed numerical interface and assumptions
```

The source retains the requested `project4-lbend` structure. Generated Python
caches, virtual environments, and `_site` build output are not tracked.

## Run locally

Use Python 3.12 and an activated virtual environment. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv/Scripts/Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r project4-lbend/requirements.txt -r project4-lbend/requirements-build.txt
cd project4-lbend
python -B -m src.verify --Re 100
python -B -m src.optimize --coarse --Re 20000 --maxiter 5
cd ..
python project4-lbend/src/write_report.py --output REPORT.md
python project4-lbend/src/build_site.py
python -m http.server 8044 --directory project4-lbend/_site
```

Open <http://localhost:8044>. The coarse mesh is deliberately inexpensive and
is intended for discrete verification. Omit `--coarse` to use the larger
default mesh; it still needs refinement studies before turbulent acceptance.
The browser requires WebGL and access to the pinned Three.js/MathJax CDNs.

To build the website from saved evidence without installing or rerunning CFD:

```bash
python -m pip install -r project4-lbend/requirements-build.txt
python project4-lbend/src/write_report.py --output REPORT.md --check
python project4-lbend/src/build_site.py
```

## GitHub Pages

Pages uses **GitHub Actions** as its publishing source. A push to `main`, or
a manual run of **Deploy L-bend report**, checks the standalone report,
builds the static site from saved JSON, and publishes it. The publishing
workflow never runs a fresh CFD or optimization job.

After new numerical runs, regenerate `REPORT.md` and commit it with
`project4-lbend/assets/results.json` and any updated verification evidence.
The build rejects stale report tables. All viewer paths are relative so the
site works at the repository's `/Turbulant-Manifold/` project URL.

## Model and visualization

- Own float64 Python/JAX/SciPy Q1 SUPG/PSPG solver; no external CFD solver.
- Full coupled implicit adjoints through velocity, pressure, SA state, mesh,
  wall distance, stabilization, and boundary data.
- Tangent-locked cubic spline walls, tanh-clustered quad mesh, geometry gates.
- Flux-weighted kinematic total pressure loss; outlet RMS and KS shear limits.
- Linked 3D views, Cividis color scale, iteration scrubber/playback, field
  inspection, constraint badges, and KKT diagnostics.

The circular pipe is a **visualization of a 2D field**, not a 3D CFD solution.
See the [engineering report](REPORT.md) for equations, verification results,
assumptions, limitations, and the AI-use statement.
