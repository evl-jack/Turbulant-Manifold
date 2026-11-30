# Turbulent L-bend shape optimization — engineering report

Generated from `project4-lbend/assets/results.json`, the same evidence used by the interactive viewer.

**Saved study status: partial.** Reynolds number: 20000. These are coarse diagnostic runs. No physically validated turbulent optimum is claimed.

## Saved results

| Model | Design | Pressure loss (m²/s²) | Outlet non-uniformity | KS shear (m²/s²) | Mass error | Constraint status |
|---|---|---:|---:|---:|---:|---|
| stokes | initial | 0.005482754 | 0.448868 | 0.06381665 | 1.032545e-13 | FAIL |
| stokes | final | 0.005688711 | 0.4487938 | 0.06381332 | 1.500065e-15 | FAIL |
| stokes | sharp | 0.005535875 | 0.4488556 | 0.06378135 | 1.320057e-13 | FAIL |
| rans | initial | 0.8808146 | 0.369128 | 0.06391002 | 0 | FAIL |
| rans | final | 1.064577 | 0.3157782 | 0.06386319 | 5.000217e-16 | FAIL |
| rans | sharp | 1.094694 | 0.3388954 | 0.06384948 | 2.500108e-16 | FAIL |

Limits: outlet non-uniformity ≤ 0.08; KS shear ≤ 0.2; KS aggregation parameter = 50.0.

## Optimization termination and KKT evidence

### Stokes

Status: **incomplete_or_infeasible**. Iteration limit reached

The final attempted design changes the objective by +3.756% relative to the rounded start. Constraint violation prevents interpreting this as a successful optimum.

Recovered KKT stationarity infinity norm: 0.1645959; primal violation: 0.3687938; complementarity infinity norm: 618.524.

| Active constraint | Slack | Recovered multiplier |
|---|---:|---:|
| outlet_uniformity | -0.3687938 | 1677.154 |
| lower_bound_14 | 4.748368e-12 | 0 |
| lower_bound_15 | 4.850037e-12 | 0 |
| lower_bound_16 | 5.708128e-12 | 0.07050452 |
| lower_bound_17 | 5.387357e-12 | 0.03294762 |

Multipliers are nonnegative least-squares estimates for the scaled objective, including active bounds. SciPy QP multipliers are retained in the JSON. Infeasible iterates do not satisfy KKT optimality.

### Rans

Status: **incomplete_or_infeasible**. Iteration limit reached

The final attempted design changes the objective by +20.86% relative to the rounded start. Constraint violation prevents interpreting this as a successful optimum.

Recovered KKT stationarity infinity norm: 1.189583; primal violation: 0.2357782; complementarity infinity norm: 0.

| Active constraint | Slack | Recovered multiplier |
|---|---:|---:|
| outlet_uniformity | -0.2357782 | 0 |

Multipliers are nonnegative least-squares estimates for the scaled objective, including active bounds. SciPy QP multipliers are retained in the JSON. Infeasible iterates do not satisfy KKT optimality.

## Verification evidence

Saved discrete verification at Re = 100.0: **PASS**. This checks the implemented discrete equations and sensitivities, not turbulent physical accuracy.

| Component | Saved value |
|---|---:|
| tangent_error | 0 |
| geometry_directional_error | 4.24281e-10 |
| sparse_jacobian_error | 6.588876e-11 |
| SA_wall_distance_action_norm | 0.2119618 |
| smooth_distance_max_relative_bias | 0.1090142 |

### Response gradient checks at Re = 20000

Centered differences and full coupled adjoints use the same reproducible unit direction in the 20 scaled variables.

| Model | Step | Objective relative error | Uniformity relative error | Shear relative error |
|---|---:|---:|---:|---:|
| stokes | 1e-05 | 4.31053e-08 | 7.695935e-08 | 4.254483e-09 |
| stokes | 1e-06 | 4.534409e-07 | 8.839407e-07 | 4.254483e-09 |
| stokes | 1e-07 | 1.688159e-05 | 1.964231e-06 | 2.055007e-06 |
| rans | 1e-05 | 7.671381e-05 | 3.223088e-05 | 0.0005220728 |
| rans | 1e-06 | 0.0002992198 | 0.0001256497 | 0.002034744 |
| rans | 1e-07 | 2.999442e-05 | 1.255926e-05 | 0.0002439482 |

### Final forward solves

| Model | Final residual | Residual tolerance | Minimum SA variable | Maximum SA variable |
|---|---:|---:|---:|---:|
| stokes | 6.843484e-15 | 2e-09 | 0 | 0 |
| rans | 1.185968e-12 | 2e-09 | -0.0003989283 | 0.004531296 |

Full Newton residual histories, line-search steps, iteration meshes, geometry gates, and design vectors are retained in the JSON.

## Structure and formulation

The planar channel turns from horizontal flow into a downward outlet. Its fixed straight extensions are $4D$ and $8D$; its two bend walls are clamped cubic B-splines. Each wall has 14 controls: the first two and last two lock the endpoint position and tangent, and ten interior controls move along reference normals. Thus $d\in\mathbb R^{20}$, with $-0.25D\le d_k\le0.35D$. The optimizer uses dimensionless variables $x=d/D$.

The inlet pair differs by $(0.15D,0)$, and the final pair by $(0,-0.15D)$. These conditions give exact tangent continuity with the straight walls. All four corner cross-products of every quad must remain positive. Segment intersection checks and a minimum segment-to-segment wall separation of $0.5D$ form a hard geometry gate. A conservative smooth clearance and the corner cross-products are also SLSQP constraints.

Let $t=p+\tfrac12\vert\mathbf u\vert^2$, where $p=P/\rho$. With the inlet normal pointing **into** the domain and the outlet normal pointing **out**, the objective is

$$
f=\frac{\int_{\Gamma_{in}}t(\mathbf u\cdot\mathbf n_{in})\,ds-\int_{\Gamma_{out}}t(\mathbf u\cdot\mathbf n_{out})\,ds}{Q_{in}},\qquad Q_{in}=\int_{\Gamma_{in}}\mathbf u\cdot\mathbf n_{in}\,ds.
$$

The outlet mean speed is $U_{out}=Q_{out}/L_{patch}$. The two PDE constraints are

$$
g_1=\frac{\sqrt{L_{patch}^{-1}\int_{\Gamma_{out}}(\mathbf u\cdot\mathbf n_{out}-U_{out})^2\,ds}}{\vertU_{out}\vert}-\epsilon_{unif}\le0,
$$

$$
\tau_w=(\nu+\nu_t)\vert\partial_n u_t\vert,\quad \mathrm{KS}_{\rho}(\tau)=\frac1\rho\log\sum_k e^{\rho\tau_k},\quad g_2=\frac{\mathrm{KS}_{50}(\tau_w)}{\tau_{max}}-1\le0.
$$

The unnormalized KS bounds the discrete maximum from above, with a mesh-dependent offset of at most $\log(N_w)/50$. Here $\rho$ has reciprocal kinematic-shear units. The defaults $\epsilon_{unif}=0.08$ and $\tau_{max}=0.2$ are exploratory design limits, not experimentally established allowables. The active limits are loaded from the results file.

## Analysis model

The state is $w=(u,v,p,\tilde\nu)$. The steady incompressible equations and the nonnegative branch of the SA-neg closure are

$$
\nabla\cdot\mathbf u=0,\qquad \mathbf u\cdot\nabla\mathbf u+\nabla p-\nabla\cdot[(\nu+\nu_t)(\nabla\mathbf u+\nabla\mathbf u^T)]=0,
$$

$$
\mathbf u\cdot\nabla\tilde\nu= c_{b1}(1-f_{t2})\tilde S\tilde\nu+\frac1\sigma\{\nabla\cdot[(\nu+\tilde\nu)\nabla\tilde\nu]+c_{b2}\vert\nabla\tilde\nu\vert^2\}-[c_{w1}f_w-c_{b1}f_{t2}/\kappa^2](\tilde\nu/d_{wall})^2.
$$

The coefficients and negative-state extension follow the [Spalart–Allmaras model reference](https://tmbwg.github.io/turbmodels/spalart.html). The $\tilde S$ safeguard uses the reference's continuous correction with $c_2=0.7,c_3=0.9$. Negative Newton states use the SA-neg source and diffusion, and zero eddy viscosity; all these terms are differentiated. The final negative-state minimum is logged. Momentum diffusion uses the full symmetric Boussinesq stress.

The inlet has a parabolic velocity profile with nominal mean $1$, $v=0$, and $\tilde\nu=3\nu$. Walls impose no slip and $\tilde\nu=0$; outlet pressure is zero, with natural velocity and SA conditions. Since the inlet profile is represented by Q1 nodal interpolation, its integrated discrete flux can differ from the analytic mean. Both models use identical prescribed inlet data. $Re=UD/\nu$, and Stokes suppresses both convection and eddy viscosity.

The project-owned Q1 quadrilateral scheme uses four Gauss points, SUPG for transport, and PSPG for pressure. Stabilization includes pressure gradients, convection, and the SA source terms, but omits viscous second derivatives from the strong residual. One interior pressure test is replaced by the constant pressure test to enforce global mass balance while imposing pressure on all outlet nodes. Local incompressibility must still be assessed on mesh refinement. The tanh TFI grid clusters nodes near both walls.

Wall distance is a regularized inverse-power smooth minimum of distances to both discrete wall polylines. It stays positive in the interior and is exactly zero on walls. Its bias depends on the number of segments and smoothing power; it remains in the differentiation graph.

## Verification and sensitivities

The residual is $R(w,m)=0$, where $m=(\text{nodes},d_{wall})$. For each of the three responses $J$, solve

$$
R_w^T\lambda=J_w^T,\qquad \frac{dJ}{dx}=J_x-\lambda^T\left(R_{nodes}\frac{d\,nodes}{dx}+R_{d_{wall}}\frac{d\,d_{wall}}{dx}\right).
$$

The custom VJP wraps the converged Newton solve and calls a sparse transpose solve. Its Jacobian includes the coupled SA state, eddy viscosity, stabilization parameters, and distance-dependent destruction. No turbulence field is frozen. The negative sign in the gradient is essential: using both a negative adjoint right-hand side and a negative residual pullback would reverse the implicit contribution. See [JAX custom VJP](https://docs.jax.dev/en/latest/_autosummary/jax.custom_vjp.html).

The automatic verification ladder checks spline tangents, geometry and distance derivatives, element directional derivatives, mass balance, and centered finite differences against all three adjoints. The three required perturbations are $10^{-5},10^{-6},10^{-7}$ in a reproducible unit design direction. Finite differences need two forward solves per direction; an adjoint needs one transpose solve per response after the forward state. A full finite-difference gradient for 20 variables needs 40 forward solves. The saved timings include compilation overhead unless stated otherwise.

## Optimization and nonlinear comparison

Both SLSQP runs start at $x=0$, with objective divided by its initial absolute value and physical bounds scaled by $D$. Constraints are passed in SciPy's nonnegative convention. The sharp bend is evaluated separately and uses the same ports and domain extensions. Accepted-iterate states, designs, and metrics are saved for the scrubber.

The report retains SciPy's [QP multipliers](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html) and independently recovers nonnegative active multipliers, including design bounds. The stationarity, primal feasibility, and complementarity residuals measure KKT quality. Recovered multipliers are estimates, not proof of an optimum.

## Limitations and AI use

This is a research implementation. A coarse diagnostic mesh cannot establish turbulent accuracy. Mesh convergence, wall resolution (including $y^+$), a straight-channel benchmark, and turbulent bend validation are needed before claiming a reliable Re = 20,000 optimum. The long laminar outlet naturally develops a nonuniform profile, so the example uniformity limit can be infeasible. SA-neg, a prescribed parabolic inlet, 2D flow, and a circular visualization omit important 3D secondary-flow physics.

The coding agent wrote the geometry, coupled solver, functionals, adjoint wrapper, driver, verification code, and website. Automatically executed checks are listed above; human derivation and engineering validation have not been claimed. An early coarse solve exposed a large mass error when pressure boundary rows removed the constant continuity test. The pressure test lift now enforces global conservation; its effect on local accuracy remains a verification item.

Reproduce the saved status and limits using the commands in [README.md](README.md). No displayed pressure or velocity field is synthesized when a solve fails.
