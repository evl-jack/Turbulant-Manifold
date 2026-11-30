---
layout: default
title: "The cost of a corner | L-bend optimization"
---

<div class="eyebrow">A PDE-CONSTRAINED SHAPE STUDY</div>

# The cost of a corner.

Twenty wall controls. One right-angle turn. Compare a linear Stokes model with a fully coupled turbulent model, then inspect what the equations actually support.

Pressure loss sets the pumping-power burden of a coolant passage. Outlet uniformity is a proxy for downstream flow distribution; wall shear is a separate load constraint. This study explores their tradeoff under explicit, illustrative limits rather than asserting a validated coolant-system design.

<div id="study-status" class="notice" role="status">Loading numerical evidence…</div>
<div id="headline-results" class="run-notes" aria-label="Measured summary"></div>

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
<p class="hint">Velocity and nonnegative fields use Cividis. Signed total pressure uses blue–neutral–brown with zero at the neutral point; the shared legend states which scale is active. Constraint failures are labeled in text below.</p>
<div id="tooltip" role="tooltip" hidden></div>
</section>

## Evidence at a glance

All numerical values below come from **assets/results.json**. “Incomplete” and “Fail” are retained when an optimizer stops or a design violates a constraint. A Newton root alone does not establish physical accuracy.

<div class="table-wrap"><table><thead><tr><th>Design / model</th><th>Total pressure loss</th><th>Outlet non-uniformity / limit</th><th>KS shear / limit</th><th>Clearance / minimum</th><th>Mass error</th><th>Constraints</th></tr></thead><tbody id="metrics-body"><tr><td colspan="7">Awaiting evidence</td></tr></tbody></table></div>

<div id="run-notes" class="run-notes"></div>

## Structure and formulation

The planar channel turns from horizontal flow into a downward outlet. Its fixed straight extensions are $$4D$$ and $$8D$$; its two bend walls are clamped cubic B-splines. Each wall has 14 controls: the first two and last two lock the endpoint position and tangent, and ten interior controls move along reference normals. Thus $$d\in\mathbb R^{20}$$, with $$-0.25D\le d_k\le0.35D$$. The optimizer uses dimensionless variables $$x=d/D$$.

The inlet pair differs by $$(0.15D,0)$$, and the final pair by $$(0,-0.15D)$$. These conditions give exact tangent continuity with the straight walls. All four corner cross-products of every quad must remain positive. Segment intersection checks and a minimum segment-to-segment wall separation of $$0.5D$$ form a hard geometry gate. A conservative smooth clearance and the corner cross-products are also SLSQP constraints.

Let $$t=p+\tfrac12\vert\mathbf u\vert^2$$, where $$p=P/\rho$$. With the inlet normal pointing **into** the domain and the outlet normal pointing **out**, the objective is

$$
\begin{aligned}
E_{\gamma}&=\int_{\Gamma_{\gamma}}t(\mathbf u\cdot\mathbf n_{\gamma})\,ds,\quad\gamma\in\{in,out\},\\
Q_{in}&=\int_{\Gamma_{in}}\mathbf u\cdot\mathbf n_{in}\,ds,\\
f&=\frac{E_{in}-E_{out}}{Q_{in}}.
\end{aligned}
$$

The outlet mean speed is $$U_{out}=Q_{out}/L_{patch}$$. The two PDE constraints are

$$
\begin{aligned}
\sigma_{out}&=\sqrt{\frac1{L_{patch}}\int_{\Gamma_{out}}(\mathbf u\cdot\mathbf n_{out}-U_{out})^2\,ds},\\
g_1&=\frac{\sigma_{out}}{\lvert U_{out}\rvert}-\epsilon_{unif}\le0.
\end{aligned}
$$

$$
\begin{aligned}
\tau_w&=(\nu+\nu_t)\vert\partial_n u_t\vert,\\
\mathrm{KS}_{\rho}(\tau)&=\frac1\rho\log\sum_k e^{\rho\tau_k},\\
g_2&=\frac{\mathrm{KS}_{50}(\tau_w)}{\tau_{max}}-1\le0.
\end{aligned}
$$

The unnormalized KS bounds the discrete maximum from above, with a mesh-dependent offset of at most $$\log(N_w)/50$$. Here $$\rho$$ has reciprocal kinematic-shear units. The Stokes uniformity limit is $$1.02$$ times its measured initial value; the RANS limit is $$0.33$$. The shear limit is $$\tau_{max}=0.2$$. These are exploratory design requirements, not experimentally established allowables. Mode-specific values are loaded from the results file. Because the two physics models have different uniformity limits, their design difference reflects both physics and requirements; it is not a controlled isolation of inertia alone.

## Analysis model

The state is $$w=(u,v,p,\tilde\nu)$$. The steady incompressible equations and the nonnegative branch of the SA-neg closure are

$$
\begin{aligned}
\nabla\cdot\mathbf u&=0,\\
\mathbf S&=\nabla\mathbf u+\nabla\mathbf u^T,\\
\mathbf u\cdot\nabla\mathbf u+\nabla p&=\nabla\cdot[(\nu+\nu_t)\mathbf S].
\end{aligned}
$$

$$
\begin{aligned}
\mathbf u\cdot\nabla\tilde\nu
&=c_{b1}(1-f_{t2})\tilde S\tilde\nu\\
&\quad+\frac1\sigma\nabla\cdot[(\nu+\tilde\nu)\nabla\tilde\nu]\\
&\quad+\frac{c_{b2}}\sigma\vert\nabla\tilde\nu\vert^2\\
&\quad-[c_{w1}f_w-c_{b1}f_{t2}/\kappa^2](\tilde\nu/d_{wall})^2.
\end{aligned}
$$

The coefficients and negative-state extension follow the [Spalart–Allmaras model reference](https://tmbwg.github.io/turbmodels/spalart.html). The $$\tilde S$$ safeguard uses the reference's continuous correction with $$c_2=0.7,c_3=0.9$$. Negative Newton states use the SA-neg source and diffusion, and zero eddy viscosity; all these terms are differentiated. The final negative-state minimum is logged. Momentum diffusion uses the full symmetric Boussinesq stress.

The inlet has a parabolic velocity profile with nominal mean $$1$$, $$v=0$$, and $$\tilde\nu=3\nu$$. Walls impose no slip and $$\tilde\nu=0$$; outlet pressure is zero, with natural velocity and SA conditions. Since the inlet profile is represented by Q1 nodal interpolation, its integrated discrete flux can differ from the analytic mean. Both models use identical prescribed inlet data. $$Re=UD/\nu$$, and Stokes suppresses both convection and eddy viscosity.

The project-owned Q1 quadrilateral scheme uses four Gauss points, SUPG for transport, and PSPG for pressure. Stabilization includes pressure gradients, convection, and the SA source terms, but omits viscous second derivatives from the strong residual. One interior pressure test is replaced by the constant pressure test to enforce global mass balance while imposing pressure on all outlet nodes. Local incompressibility must still be assessed on mesh refinement. The tanh TFI grid clusters nodes near both walls.

Wall distance is a regularized inverse-power smooth minimum of distances to both discrete wall polylines. It stays positive in the interior and is exactly zero on walls. Its bias depends on the number of segments and smoothing power; it remains in the differentiation graph.

## Verification

The ladder distinguishes exact physical benchmarks from internal consistency checks. For a zero exact answer, the error column uses the named test's absolute or normalized discrepancy, rather than division by zero. The straight-channel pressure benchmark prescribes the exact parabolic velocity at **both** ports and fixes one pressure gauge. This matches plane Poiseuille flow under the full symmetric stress: a zero tangential-traction outlet would not match that exact solution. No analytical interior forcing is inserted.

$$
\begin{aligned}
u(y)&=6U_m(y/D)(1-y/D),\quad v=0,\\
\Delta p_{exact}&=12\nu L U_m/D^2,\quad L=4D.
\end{aligned}
$$

<div id="verification-summary" class="notice">Verification not yet loaded.</div>
<div class="table-wrap"><table><thead><tr><th>Test</th><th>Computed</th><th>Exact</th><th>Error</th><th>Status</th></tr></thead><tbody id="ladder-body"></tbody></table></div>
<div id="benchmark-notes" class="run-notes"></div>
<div id="nonlinear-benchmark" class="run-notes"></div>

The independent nonlinear benchmark uses the [exact Kovasznay flow](https://www.cambridge.org/core/journals/mathematical-proceedings-of-the-cambridge-philosophical-society/article/abs/laminar-flow-behind-a-twodimensional-grid/03BC4D2F30B9593E721076C87F5CDFCD) at $$Re=40$$, with its analytical velocity on every boundary and one pressure gauge:

$$
\begin{aligned}
\lambda&=\tfrac12 Re-\sqrt{\tfrac14 Re^2+4\pi^2},\\
u&=1-e^{\lambda x}\cos(2\pi y),\\
v&=\frac{\lambda}{2\pi}e^{\lambda x}\sin(2\pi y),\\
p&=\tfrac12(1-e^{2\lambda x}).
\end{aligned}
$$

It tests convective inertia, nonlinear Newton convergence and mesh refinement in the laminar $$\tilde\nu=0$$ limit. It does not physically validate the nonzero-SA turbulent closure; the separate coupled Jacobian, distance-action and full-gradient checks address that code's discrete consistency.

## Verification and sensitivities

The residual is $$R(w,m)=0$$, where $$m=(\text{nodes},d_{wall})$$. For each of the three responses $$J$$, solve

$$
\begin{aligned}
R_w^T\lambda&=J_w^T,\\
\frac{dJ}{dx}&=J_x-\lambda^T R_{nodes}\frac{d\,nodes}{dx}\\
&\quad-\lambda^T R_{d_{wall}}\frac{d\,d_{wall}}{dx}.
\end{aligned}
$$

The custom VJP wraps the converged Newton solve and calls a sparse transpose solve. Its Jacobian includes the coupled SA state, eddy viscosity, stabilization parameters, and distance-dependent destruction. No turbulence field is frozen. The negative sign in the gradient is essential: using both a negative adjoint right-hand side and a negative residual pullback would reverse the implicit contribution. See [JAX custom VJP](https://docs.jax.dev/en/latest/_autosummary/jax.custom_vjp.html).

### Explicit adjoint right-hand sides

These are partial state derivatives at **fixed geometry**. Let $$q=\mathbf u\cdot\mathbf n$$, $$t=p+\tfrac12\mathbf u\cdot\mathbf u$$, and $$Q=Q_{in}$$. The inlet normal is inward; the outlet normal is outward. Since $$\delta t=\delta p+\mathbf u\cdot\delta\mathbf u$$ and $$\delta q=\mathbf n\cdot\delta\mathbf u$$, the quotient rule gives

$$
\begin{aligned}
\delta f&=\frac1Q\int_{in}\left[q\,\delta p+\{q\mathbf u+(t-f)\mathbf n_{in}\}\cdot\delta\mathbf u\right]ds\\
&\quad-\frac1Q\int_{out}\left[q\,\delta p+\{q\mathbf u+t\mathbf n_{out}\}\cdot\delta\mathbf u\right]ds.
\end{aligned}
$$

Thus the boundary velocity RHS density is $$[q\mathbf u+(t-f)\mathbf n]/Q$$ at the inlet and $$-[q\mathbf u+t\mathbf n]/Q$$ at the outlet. The pressure RHS density is respectively $$q/Q$$ and $$-q/Q$$; the direct SA-state derivative is zero. Multiply each density by edge shape functions and quadrature weights to assemble the nodal RHS. Prescribed-velocity rows are handled by the same constrained residual as the forward solve.

For outlet uniformity, define $$\ell=L_{patch}$$, $$U=\ell^{-1}\int q\,ds$$, $$A=\ell^{-1}\int(q-U)^2ds$$, $$\sigma=\sqrt{A+\eta}$$, and $$H=\sqrt{U^2+\eta}$$ with the code's tiny regularizer $$\eta=10^{-28}$$. Because $$\int(q-U)ds=0$$,

$$
\begin{aligned}
\delta A&=\frac2\ell\int(q-U)\delta q\,ds,\\
\delta g_1&=\int_{out}\left[\frac{q-U}{\ell\sigma H}-\frac{\sigma U}{\ell H^3}\right]\mathbf n_{out}\cdot\delta\mathbf u\,ds.
\end{aligned}
$$

The pressure and direct SA entries of this RHS are zero. For positive $$U$$ and negligible regularization, the density reduces to $$(q-U)/(\ell\sigma U)-\sigma/(\ell U^2)$$. The second term must be retained: the mean outlet flow is state-dependent. Subtracting a fixed design limit does not change the RHS; a normalized constraint would additionally divide it by that limit.

For wall sample $$k$$, write $$a_k=\mathbf t_k^T\nabla\mathbf u\,\mathbf n_k=B_k w_u$$, $$h_k=\sqrt{a_k^2+\eta}$$, and $$s_k=N_k w_{SA}$$. Then $$\tau_k=[\nu+\nu_t(s_k)]h_k$$. Stable log-sum-exp gives

$$
\begin{aligned}
\omega_k&=\frac{e^{\rho(\tau_k-\tau_*)}}{\sum_j e^{\rho(\tau_j-\tau_*)}},\\
\delta\tau_k&=(\nu+\nu_t)\frac{a_k}{h_k}B_k\delta w_u\\
&\quad+h_k\nu_t'(s_k)N_k\delta w_{SA},\\
\delta g_2&=\frac1{\tau_{max}}\sum_k\omega_k\,\delta\tau_k.
\end{aligned}
$$

Here $$\tau_*$$ is any common shift, such as the maximum. With $$\chi=s/\nu$$ and $$c=c_{v1}^3$$, for $$s>0$$,

$$
\nu_t'(s)=\frac{\chi^3}{\chi^3+c}+\frac{3s\chi^2c}{\nu(\chi^3+c)^2}.
$$

The SA-neg eddy-viscosity derivative is zero for $$s\le0$$. The direct pressure RHS is zero. At a no-slip SA wall, $$s=0$$ makes the direct viscosity derivative vanish, but the coupled adjoint still propagates through interior eddy viscosity and all SA equations. Geometry derivatives of $$B_k,\mathbf t_k,\mathbf n_k,N_k$$ and wall distance enter the separate explicit/implicit geometry terms; they are not frozen.

<div class="table-wrap"><table><thead><tr><th>Model</th><th>FD step</th><th>Objective error</th><th>Uniformity error</th><th>Shear error</th></tr></thead><tbody id="gradient-body"><tr><td colspan="5">No gradient check yet</td></tr></tbody></table></div>
<label>Gradient-error response <select id="taylor-response"><option value="0">Pressure loss</option><option value="1">Outlet uniformity</option><option value="2">KS wall shear</option></select></label>
<div id="taylor-chart" class="chart" aria-label="Relative gradient error versus finite-difference step"></div>
<p>The dashed reference has slope two; its vertical placement is arbitrary. The measured curve is shown without forcing a trend. At small perturbations, float64 cancellation and the Newton stopping tolerance can cause a floor or an upturn. A flat curve alone does not establish correctness: the independent residual-Jacobian and all-variable gradient checks must also pass.</p>
<div class="table-wrap"><table><thead><tr><th>Model</th><th>Forward [s]</th><th>3 adjoints + VJPs [s]</th><th>40 FD solves [s]</th><th>FD / (forward + adjoints)</th></tr></thead><tbody id="timing-body"></tbody></table></div>
<p>A cost ratio above one favors adjoints; below one favors finite differences. On very small linear systems, AD/geometry overhead can outweigh the saved forward solves. The measured result, not an assumed speed advantage, determines the comparison.</p>
<p>Timing starts after kernel warm-up. Solution caches are cleared for each measured forward solve; every forward solve uses the same zero/Stokes/Re-continuation initialization policy. Forty solves are executed, not extrapolated. Adjoint timing measures the complete three-response reduced-gradient path: transpose solves, direct geometry terms, residual VJPs, and spline/wall-distance design pullbacks, with the already-solved forward state cached. FD mesh construction is excluded. A separate core-only transpose timing is retained in JSON; it is not used to inflate the displayed speedup.</p>
<details><summary>Newton residuals and verification evidence</summary><pre id="diagnostics">No diagnostic data</pre></details>

The automatic verification ladder checks geometry, distance derivatives, coupled residual Jacobians, invariance, analytical channel flow, mass balance, and all 20 columns of all three response gradients. The step sweep uses $$10^{-5},10^{-6},10^{-7}$$ in a reproducible unit design direction. Reported original gradient-check elapsed times may include compilation; the separate cost table explicitly excludes warm-up.

## Optimization and nonlinear comparison

Both SLSQP runs start at $$x=0$$, with objective divided by its initial absolute value and physical bounds scaled by $$D$$. Constraints are passed in SciPy's nonnegative convention. The sharp bend is evaluated separately and uses the same ports and domain extensions. Accepted-iterate states, designs, and metrics are saved for the scrubber.

The report retains SciPy's [QP multipliers](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html) when the installed version exposes them, and independently recovers nonnegative active multipliers including design bounds. Sol's recorded SciPy version can omit native QP multipliers; an empty native array is not a zero-multiplier result. The stationarity, primal feasibility, and complementarity residuals measure KKT quality. Recovered multipliers are estimates, not proof of an optimum.

<div id="kkt" class="run-notes">No KKT evidence yet.</div>
<div id="optimization-chart" class="chart" aria-label="Measured optimization history"></div>

## Nonlinear component comparison

<div id="nonlinear-comparison" class="run-notes"></div>
<div class="table-wrap"><table><thead><tr><th>Evaluation physics</th><th>Geometry optimized with</th><th>Pressure loss</th><th>Outlet uniformity</th></tr></thead><tbody id="cross-body"></tbody></table></div>

Both models use the same 20 controls, geometry bounds, nominal inlet flow, Reynolds parameter, and shear cap. Stokes suppresses convective inertia and eddy viscosity; RANS solves the coupled nonlinear SA-neg system. The different uniformity caps are explicitly reported. A failed or unconverged nonlinear design does not constitute evidence of a reliable nonlinear optimum.

Cross-evaluation failures mean the Newton procedure did not find a converged state for that geometry; they do not prove that a physical steady solution cannot exist. The two models' own converged optimizations and the failed off-diagonal solves are reported separately.

## Bonus scope

N2 is implemented with Newton and a full implicit adjoint. The exact Kovasznay benchmark checks nonlinear inertia; its measured status is listed above and in the audit. This supports the N2 verification claim when it passes, with the explicit limitation that SA is zero in that benchmark. Final bonus credit is the instructor's decision. No path-dependent, topology, surrogate, or uncertainty bonus is claimed.

## Limitations

This is a research implementation. A coarse diagnostic mesh cannot establish turbulent accuracy. The straight-channel refinement test verifies one linear-flow case; it does not replace bend-mesh convergence, wall resolution (including $$y^+$$), or turbulent bend validation. SA-neg, a prescribed parabolic inlet, 2D flow, and a circular visualization omit important 3D secondary-flow physics. Single-start SLSQP gives a local result. Different model-specific uniformity limits prevent attributing the entire design difference to nonlinearity.

## AI-use statement

The coding agent wrote the geometry, coupled solver, functionals, adjoint wrapper, driver, verification code, and website. Automatically executed checks are listed above; human derivation and engineering validation have not been claimed. An early coarse solve exposed a large mass error when pressure boundary rows removed the constant continuity test. The pressure test lift now enforces global conservation; its effect on local accuracy remains a verification item.

Reproduce the saved status and limits using the commands in [README.md](README.md). No displayed pressure or velocity field is synthesized when a solve fails.
