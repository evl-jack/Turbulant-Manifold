# Turbulent Manifold — L-bend design study

[Interactive report and viewer](https://evl-jack.github.io/Turbulant-Manifold/) · [Engineering report](REPORT.md) · [Rubric self-audit](AUDIT.md)

[Executed Sol jobs and provenance](SOL_RUN.md). The local final audit also
checks field-array lengths, mesh indices, finite values and timing ratios;
the Pages build rejects inconsistent evidence and stale report tables.

This repository contains an own float64 Python/JAX/SciPy Q1 SUPG/PSPG solver,
20 spline-wall design variables, coupled SA-neg RANS implicit adjoints, and
SLSQP comparisons against Stokes. No external CFD solver is used.

`project4-lbend/assets/results.json` is the shared numerical source for the
report, SVG plots, browser tables, and 3D comparison. Read its saved status
and [AUDIT.md](AUDIT.md) before interpreting the result. Converged coarse
optimization is separate from turbulent physical validation.

## Reproduce everything with one command

Use Python 3.12 in an activated virtual environment. Install once:

```bash
python -m pip install -r project4-lbend/requirements.txt -r project4-lbend/requirements-build.txt
```

Then run the complete numerical study, report, plots, website and source audit:

```bash
python project4-lbend/src/reproduce.py --maxiter 50
```

For report/site regeneration from existing evidence without new CFD:

```bash
python project4-lbend/src/reproduce.py --saved-only
python -m http.server 8000 --bind 127.0.0.1 --directory project4-lbend/_site
```

Open <http://127.0.0.1:8000>. WebGL and access to the pinned Three.js 0.160.0
and MathJax 3.2.2 CDNs are required. Opening the HTML through `file://` cannot
fetch its JSON reliably.

The build also renders the engineering report, audit, reproduction notes,
Sol record and model README as HTML pages with working document navigation.
It preserves both Markdown math dialects before parsing, checks local links
and figures, and keeps the `.md` sources available for download. Browser QA
checks actual MathJax output in addition to these build-time checks.

## Sol execution

The executed numerical study uses the small 12 × 4 bend mesh to finish in
minutes. `project4-lbend/full_study_sol.slurm` requests one CPU, 12 GB and a
30-minute ceiling, sets numerical thread counts to one, and executes the
same reproduction command. Check the Python environment path in that script
for another account. An optional `build-dependencies/` directory containing
the Markdown wheel permits an offline report build on Sol.

```bash
sbatch project4-lbend/full_study_sol.slurm
```

The pipeline runs exact Poiseuille refinement, an exact nonlinear Kovasznay
benchmark, element/invariance checks, both optimizations, all-variable FD
checks, and actual forty-solve timing comparisons. Compilation is warmed
before timing and solution caches are cleared. Each phase writes evidence;
iteration progress files are checkpoints, not separate report sources.

Stokes uses a cap of 1.02 times its measured initial uniformity. RANS uses
0.33. These requirements are different, so cross-evaluations report each
final geometry under both physics models. The shear cap is an exploratory
0.2 in kinematic units. No convergence or active multiplier is assumed.

## Files

- `REPORT.md`: generated engineering report, tables and static gradient plot.
- `AUDIT.md`: generated checklist mapped to the official rubric; not a grade.
- `project4-lbend/index.md`, `_layouts/`, `_config.yml`: report/site sources.
- `project4-lbend/assets/`: shared JSON, generated SVG and interactive viewer.
- `project4-lbend/src/geometry.py`: spline walls, TFI, distance and geometry gates.
- `project4-lbend/src/solver.py`: sparse Newton and coupled implicit adjoint.
- `project4-lbend/src/functionals.py`: objective and two PDE constraints.
- `project4-lbend/src/full_study.py`: complete measured numerical pipeline.
- `project4-lbend/src/nonlinear_benchmark.py`: exact nonlinear flow test.
- `project4-lbend/src/reproduce.py`: one-command orchestration.
- `project4-lbend/src/audit.py`: evidence checks; browser evidence is recorded separately.
- `.github/workflows/pages.yml`: builds saved evidence and deploys Pages on `main`.

After numerical changes, regenerate `REPORT.md`, `assets/taylor.svg` and the
shared JSON before committing. The Pages workflow rejects stale report tables.
Generated virtual environments, Python caches, progress checkpoints and `_site`
are ignored. The circular pipe is a visualization of 2D fields, not 3D CFD.

The analytical Kovasznay case checks nonlinear inertia in the laminar SA=0
limit. It does not validate a nonzero-SA turbulent closure. Bend mesh
convergence, wall-resolution acceptance, model validation, global optimality,
and human review of the expected benchmark values remain limitations.
