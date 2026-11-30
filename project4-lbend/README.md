# Project 4: differentiable turbulent L-bend

This directory is independent of the older `l_bend` laminar project. All PDE
assembly, Newton solves and implicit adjoints here use project-owned Python,
JAX float64, and SciPy sparse algebra. No external CFD solver is called.

See the [repository README](../README.md) for installation, executed Sol jobs,
and publication. From **this directory**, in an activated Python 3.12 environment:

```bash
python -m pip install -r requirements.txt -r requirements-build.txt
python -B src/reproduce.py --maxiter 50
python -m http.server 8044 --bind 127.0.0.1 --directory _site
```

Open <http://127.0.0.1:8044>. The preview requires HTTP; direct `file://`
loading prevents the JSON fetch. Three.js 0.160.0 and MathJax 3.2.2 load from
the pinned CDN. WebGL is required for the two interactive pipes.

The complete reproduction command uses 12 × 4 bend cells. Separately,
`python src/optimize.py --coarse` uses this same mesh for optimization alone.
It does **not** resolve turbulent boundary layers. Omit it for the default
44 × 8 mesh, which also requires refinement studies before physical acceptance.
For an inexpensive field-free preview, use `--geometry-only` instead of a solve.
`--mode stokes` or `--mode rans` runs one comparison. `--maxiter` limits SLSQP,
not Newton; unconverged PDE roots are rejected. The legacy 0.08 outlet limit
can be infeasible, especially in the long Stokes outlet. Do not call a failed
or infeasible run an optimum. Example limits can be changed explicitly with
`--epsilon-uniformity` and `--tau-max`; the output records the chosen values.

## Reproduction and evidence

- `src/geometry.py`: 20 physical controls, 14 controls/wall, cubic clamped
  B-splines, 0.15D tangent locks, 4D/8D extensions, tanh-clustered quad TFI,
  smooth segment wall distance, and hard validity checks.
- `src/solver.py`: coupled Q1 SUPG/PSPG NS + standard SA-neg; four Gauss points;
  sparse Newton with Reynolds continuation; full implicit `jax.custom_vjp`.
- `src/functionals.py`: signed flux-weighted total pressure loss, outlet RMS
  non-uniformity, and unnormalized KS of kinematic wall shear (rho=50).
- `src/optimize.py`: scaled SLSQP, same zero start, sharp-reference evaluation,
  histories, three-step directional adjoint checks, recovered KKT multipliers.
- `src/export_3d.py`: 24-sided circular sweep of the paired wall centerline,
  with 2D diameter field interpolation. This is not 3D CFD.
- `src/verify.py`: geometry/distance derivatives, tangent locks, sparse coupled
  residual Jacobian, nonzero SA wall-distance action, flow balance, and all
  three response adjoints. `--components-only` skips PDE response checks.

`assets/results.json` is the website's single numerical source. It embeds
`assets/verification.json` when the latter exists at run startup. Regenerate
results after new verification so both the report and the viewer see it.
Writes are atomic. Geometry-only data has null fields and metrics; failed
solves retain failure status rather than manufactured pressure/velocity.
`_site` is an ignored local build, recreated by `src.build_site`.

## Solver contract

```python
from src.solver import solve_pde, diagnostics
w = solve_pde(nodes, elems, d_wall, Re, mode="rans")
# nodes: (n,2), float64; elems: (ne,4), integer CCW; distance: (n,)
# w: (n,4), float64, columns u, v, p=P/rho, nu_tilde
```

Topology is the geometry module's structured `(axial, across)` C-order. Elements
are `[i,j; i+1,j; i+1,j+1; i,j+1]`. Port and wall masks are derived from this
fixed topology. Modes are `stokes` (zero convection/eddy viscosity and exactly
zero SA state) and `rans` (fully coupled momentum, continuity and SA-neg).
The inlet mean speed parameter is fixed to 1, `nu=D/Re`, wall no-slip/SA=0,
inlet parabolic velocity/SA=3nu, and outlet p=0. SA-neg is used to permit
Newton undershoots; its source, damping and diffusion are differentiated.
The residual includes a constant pressure-test lift to enforce global mass.

The adjoint convention is `R_w.T @ lambda = J_w`, followed by
`J_m - R_m.T @ lambda`. A negative adjoint RHS must be paired with a positive
residual pullback instead. The handoff's two negative signs would give the
wrong implicit derivative. `Re` gradients are supported; element topology is
nondifferentiable. Newton residuals, step lengths, and SA extrema are available
through `diagnostics`. Geometry and wall distance must be passed together;
neither is detached from the AD graph.

## GitHub Pages

Use this directory as the Jekyll source in your Pages build (or place its
contents in your configured Pages source). It has `_config.yml`,
`_layouts/default.html`, `index.md`, and relative `assets/` paths. A repository
using GitHub Actions can run Jekyll with `--source project4-lbend`; alternatively
publish the `_site` static artifact from `python -m src.build_site`.
The repository already has a Pages deployment workflow. See the root README for publication and current audit instructions.

## Interpretation limits

Discrete residual/gradient convergence is separate from physical validation.
The report includes analytical Poiseuille and nonlinear Kovasznay refinement.
It records the missing bend mesh convergence, y-plus audit, and turbulent
bend validation. The unnormalized KS depends
on the wall sample count. 2D RANS misses 3D bend secondary flows, and the 3D
surface is an illustration of a planar field. Read the saved solver and
optimizer status before interpreting any design difference.

## Complete measured study

Use the root README's `python project4-lbend/src/reproduce.py --maxiter 50`
command for the complete pipeline, including the analytical linear/nonlinear
benchmarks, both optimizations, actual 40-solve FD timing per model, report,
SVG and site generation, and the source audit. `--saved-only` skips CFD.
The analytical channel test uses exact velocity at both ports and one pressure
gauge; the bend retains its existing no-slip/inlet/outlet conditions. The
Kovasznay test checks nonlinear inertia in the laminar SA=0 limit.
Failed Newton trial states receive an analytic restoration penalty inside
SLSQP, but never receive manufactured physical metrics in exported histories.
Read `AUDIT.md` and the root README for the complete evidence and limitations.
