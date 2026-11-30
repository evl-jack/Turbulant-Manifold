---
layout: default
title: "The cost of a corner \vert L-bend optimization"
---

<div class="eyebrow">A PDE-CONSTRAINED SHAPE STUDY</div>

# The cost of a corner.

Twenty wall controls. One right-angle turn. Compare a linear Stokes model with a fully coupled turbulent model, then inspect what the equations actually support.

<div id="study-status" class="notice" role="status">Loading numerical evidence…</div>

<section class="viewer" aria-label="Interactive pipe comparison">
<div class="toolbar">
  <label>Model <select id="model"><option value="rans">Turbulent RANS</option><option value="stokes">Linear Stokes</option></select></label>
  <label>Reference <select id="reference"><option value="baseline">Rounded baseline</option><option value="sharp">Sharp corner</option></select></label>
  <label>Surface <select id="field"><option value="total_pressure">Kinematic total pressure</option><option value="velocity">Velocity magnitude</option></select></label>
  <button id="reset" type="button">Reset view</button>
</div>
<div class="view-grid">
  <div class="view"><div class="view-title"><span>REFERENCE</span><strong id="left-label">Initial bend</strong></div><div id="left-canvas" class="canvas" aria-label="Reference pipe, drag to rotate"></div></div>
  <div class="view"><div class="view-title"><span>DESIGN HISTORY</span><strong id="right-label">Awaiting solve</strong></div><div id="right-canvas" class="canvas" aria-label="Current design pipe, drag to rotate"></div></div>
</div>
<div class="legend"><span id="legend-low">—</span><div id="colorbar"></div><span id="legend-high">—</span><span id="legend-unit">No solved field</span></div>
<div class="playback"><button id="play" type="button" disabled>Play</button><label for="iteration">Iteration</label><input id="iteration" type="range" min="0" max="0" value="0" disabled><output id="iteration-value">—</output></div>
<p class="hint">Drag to orbit · scroll to zoom · hover or click to inspect · cameras are linked. The circular sweep displays interpolated 2D fields; it is not a 3D CFD calculation.</p>
<div id="tooltip" role="tooltip" hidden></div>
</section>

## Evidence at a glance

All numerical values below come from **assets/results.json**. “Incomplete” and “Fail” are retained when an optimizer stops or a design violates a constraint. A Newton root alone does not establish physical accuracy.

<div class="table-wrap"><table><thead><tr><th>Design / model</th><th>Total pressure loss</th><th>Outlet non-uniformity</th><th>KS wall shear</th><th>Mass error</th><th>Constraints</th></tr></thead><tbody id="metrics-body"><tr><td colspan="6">Awaiting evidence</td></tr></tbody></table></div>

<div id="run-notes" class="run-notes"></div>

## Structure and formulation

The planar channel turns from horizontal flow into a downward outlet. Its fixed straight extensions are $$4D$$ and $$8D$$; its two bend walls are clamped cubic B-splines. Each wall has 14 controls: the first two and last two lock the endpoint position and tangent, and ten interior controls move along reference normals. Thus $$d\in\mathbb R^{20}$$, with $$-0.25D\le d_k\le0.35D$$. The optimizer uses dimensionless variables $$x=d/D$$.

The inlet pair differs by $$(0.15D,0)$$, and the final pair by $$(0,-0.15D)$$. These conditions give exact tangent continuity with the straight walls. All four corner cross-products of every quad must remain positive. Segment intersection checks and a minimum segment-to-segment wall separation of $$0.5D$$ form a hard geometry gate. A conservative smooth clearance and the corner cross-products are also SLSQP constraints.

Let $$t=p+\tfrac12\vert\mathbf u\vert^2$$, where $$p=P/\rho$$. With the inlet normal pointing **into** the domain and the outlet normal pointing **out**, the objective is

$$
f=\frac{\int_{\Gamma_{in}}t(\mathbf u\cdot\mathbf n_{in})\,ds-\int_{\Gamma_{out}}t(\mathbf u\cdot\mathbf n_{out})\,ds}{Q_{in}},\qquad Q_{in}=\int_{\Gamma_{in}}\mathbf u\cdot\mathbf n_{in}\,ds.
$$

The outlet mean speed is $$U_{out}=Q_{out}/L_{patch}$$. The two PDE constraints are

$$
g_1=\frac{\sqrt{L_{patch}^{-1}\int_{\Gamma_{out}}(\mathbf u\cdot\mathbf n_{out}-U_{out})^2\,ds}}{\vertU_{out}\vert}-\epsilon_{unif}\le0,
$$

$$
\tau_w=(\nu+\nu_t)\vert\partial_n u_t\vert,\quad \mathrm{KS}_{\rho}(\tau)=\frac1\rho\log\sum_k e^{\rho\tau_k},\quad g_2=\frac{\mathrm{KS}_{50}(\tau_w)}{\tau_{max}}-1\le0.
$$

The unnormalized KS bounds the discrete maximum from above, with a mesh-dependent offset of at most $$\log(N_w)/50$$. Here $$\rho$$ has reciprocal kinematic-shear units. The defaults $$\epsilon_{unif}=0.08$$ and $$\tau_{max}=0.2$$ are exploratory design limits, not experimentally established allowables. The active limits are loaded from the results file.

## Analysis model

The state is $$w=(u,v,p,\tilde\nu)$$. The steady incompressible equations and the nonnegative branch of the SA-neg closure are

$$
\nabla\cdot\mathbf u=0,\qquad \mathbf u\cdot\nabla\mathbf u+\nabla p-\nabla\cdot[(\nu+\nu_t)(\nabla\mathbf u+\nabla\mathbf u^T)]=0,
$$

$$
\mathbf u\cdot\nabla\tilde\nu= c_{b1}(1-f_{t2})\tilde S\tilde\nu+\frac1\sigma\{\nabla\cdot[(\nu+\tilde\nu)\nabla\tilde\nu]+c_{b2}\vert\nabla\tilde\nu\vert^2\}-[c_{w1}f_w-c_{b1}f_{t2}/\kappa^2](\tilde\nu/d_{wall})^2.
$$

The coefficients and negative-state extension follow the [Spalart–Allmaras model reference](https://tmbwg.github.io/turbmodels/spalart.html). The $$\tilde S$$ safeguard uses the reference's continuous correction with $$c_2=0.7,c_3=0.9$$. Negative Newton states use the SA-neg source and diffusion, and zero eddy viscosity; all these terms are differentiated. The final negative-state minimum is logged. Momentum diffusion uses the full symmetric Boussinesq stress.

The inlet has a parabolic velocity profile with nominal mean $$1$$, $$v=0$$, and $$\tilde\nu=3\nu$$. Walls impose no slip and $$\tilde\nu=0$$; outlet pressure is zero, with natural velocity and SA conditions. Since the inlet profile is represented by Q1 nodal interpolation, its integrated discrete flux can differ from the analytic mean. Both models use identical prescribed inlet data. $$Re=UD/\nu$$, and Stokes suppresses both convection and eddy viscosity.

The project-owned Q1 quadrilateral scheme uses four Gauss points, SUPG for transport, and PSPG for pressure. Stabilization includes pressure gradients, convection, and the SA source terms, but omits viscous second derivatives from the strong residual. One interior pressure test is replaced by the constant pressure test to enforce global mass balance while imposing pressure on all outlet nodes. Local incompressibility must still be assessed on mesh refinement. The tanh TFI grid clusters nodes near both walls.

Wall distance is a regularized inverse-power smooth minimum of distances to both discrete wall polylines. It stays positive in the interior and is exactly zero on walls. Its bias depends on the number of segments and smoothing power; it remains in the differentiation graph.

## Verification and sensitivities

The residual is $$R(w,m)=0$$, where $$m=(\text{nodes},d_{wall})$$. For each of the three responses $$J$$, solve

$$
R_w^T\lambda=J_w^T,\qquad \frac{dJ}{dx}=J_x-\lambda^T\left(R_{nodes}\frac{d\,nodes}{dx}+R_{d_{wall}}\frac{d\,d_{wall}}{dx}\right).
$$

The custom VJP wraps the converged Newton solve and calls a sparse transpose solve. Its Jacobian includes the coupled SA state, eddy viscosity, stabilization parameters, and distance-dependent destruction. No turbulence field is frozen. The negative sign in the gradient is essential: using both a negative adjoint right-hand side and a negative residual pullback would reverse the implicit contribution. See [JAX custom VJP](https://docs.jax.dev/en/latest/_autosummary/jax.custom_vjp.html).

<div id="verification-summary" class="notice">Verification not yet loaded.</div>
<div class="table-wrap"><table><thead><tr><th>Model</th><th>FD step</th><th>Objective error</th><th>Uniformity error</th><th>Shear error</th></tr></thead><tbody id="gradient-body"><tr><td colspan="5">No gradient check yet</td></tr></tbody></table></div>
<div id="taylor-chart" class="chart" aria-label="Taylor remainder check"></div>
<details><summary>Newton residuals and verification evidence</summary><pre id="diagnostics">No diagnostic data</pre></details>

The automatic verification ladder checks spline tangents, geometry and distance derivatives, element directional derivatives, mass balance, and centered finite differences against all three adjoints. The three required perturbations are $$10^{-5},10^{-6},10^{-7}$$ in a reproducible unit design direction. Finite differences need two forward solves per direction; an adjoint needs one transpose solve per response after the forward state. A full finite-difference gradient for 20 variables needs 40 forward solves. The saved timings include compilation overhead unless stated otherwise.

## Optimization and nonlinear comparison

Both SLSQP runs start at $$x=0$$, with objective divided by its initial absolute value and physical bounds scaled by $$D$$. Constraints are passed in SciPy's nonnegative convention. The sharp bend is evaluated separately and uses the same ports and domain extensions. Accepted-iterate states, designs, and metrics are saved for the scrubber.

The report retains SciPy's [QP multipliers](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html) and independently recovers nonnegative active multipliers, including design bounds. The stationarity, primal feasibility, and complementarity residuals measure KKT quality. Recovered multipliers are estimates, not proof of an optimum.

<div id="kkt" class="run-notes">No KKT evidence yet.</div>

## Limitations and AI use

This is a research implementation. A coarse diagnostic mesh cannot establish turbulent accuracy. Mesh convergence, wall resolution (including $$y^+$$), a straight-channel benchmark, and turbulent bend validation are needed before claiming a reliable Re = 20,000 optimum. The long laminar outlet naturally develops a nonuniform profile, so the example uniformity limit can be infeasible. SA-neg, a prescribed parabolic inlet, 2D flow, and a circular visualization omit important 3D secondary-flow physics.

The coding agent wrote the geometry, coupled solver, functionals, adjoint wrapper, driver, verification code, and website. Automatically executed checks are listed above; human derivation and engineering validation have not been claimed. An early coarse solve exposed a large mass error when pressure boundary rows removed the constant continuity test. The pressure test lift now enforces global conservation; its effect on local accuracy remains a verification item.

Reproduce the saved status and limits using the commands in [README.md](README.md). No displayed pressure or velocity field is synthesized when a solve fails.
