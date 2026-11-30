# Turbulent L-bend shape optimization — engineering report

Generated from `project4-lbend/assets/results.json`, the same evidence used by the interactive viewer.

**Saved study status: completed.** Reynolds number: 20000. These are coarse diagnostic runs. No physically validated turbulent optimum is claimed.

## Saved results

| Model | Design | Pressure loss (m²/s²) | Outlet non-uniformity | KS shear (m²/s²) | Mass error | Constraint status |
|---|---|---:|---:|---:|---:|---|
| stokes | initial | 0.005482754 | 0.448868 | 0.06381665 | 8.812882e-14 | PASS |
| stokes | final | 0.004882029 | 0.4489634 | 0.06373825 | 1.250054e-16 | PASS |
| stokes | sharp | 0.005535875 | 0.4488556 | 0.06378135 | 1.050046e-13 | PASS |
| rans | initial | 0.8808146 | 0.369128 | 0.06391002 | 2.500108e-16 | FAIL |
| rans | final | 0.6476387 | 0.33 | 0.06386433 | 1.250054e-16 | PASS |
| rans | sharp | 1.094694 | 0.3388954 | 0.06384948 | 1.250054e-16 | FAIL |

Mode-specific limits (measured baseline policy, not outcome fitting):

| Model | Uniformity cap | KS shear cap |
|---|---:|---:|
| stokes | 0.4578453 | 0.2 |
| rans | 0.33 | 0.2 |

KS aggregation parameter is 50 in reciprocal kinematic-shear units. Geometry requires clearance ≥ 0.5D, positive quad corners and no wall intersections.

## Optimization termination and KKT evidence

### Stokes

Status: **converged**. Optimization terminated successfully

The final attempted design changes the objective by -10.96% relative to the rounded start. SLSQP reports convergence; assess residuals and physical validation separately.

Final minimum clearance: 1; minimum corner cross-product: 0.007595317; geometry valid: True. Uniformity residual g1=-0.008881908; shear residual g2=-0.6813088.

Recovered KKT stationarity infinity norm: 0.0003281107; primal violation: 0; complementarity infinity norm: 1.476008e-17.

| Active constraint | Slack | Recovered multiplier |
|---|---:|---:|
| lower_bound_1 | 2.775558e-17 | 0.0001956549 |
| lower_bound_2 | 1.665335e-16 | 0.001066741 |
| lower_bound_3 | 3.053113e-16 | 0.001345978 |
| lower_bound_4 | 0 | 0.001887311 |
| lower_bound_5 | 0 | 0.001706059 |
| lower_bound_6 | 5.551115e-17 | 0.007567257 |
| lower_bound_7 | 8.326673e-17 | 0.02621919 |
| lower_bound_8 | 1.110223e-16 | 0.132947 |
| lower_bound_9 | 5.551115e-17 | 0.05389109 |
| upper_bound_10 | 2.775558e-16 | 0.004417385 |
| upper_bound_11 | 1.110223e-16 | 0.01076793 |
| upper_bound_12 | 0 | 0.003836777 |
| upper_bound_13 | 0 | 0.00401129 |
| upper_bound_14 | 5.551115e-17 | 0.004419916 |
| upper_bound_15 | 5.551115e-17 | 0.005380229 |
| upper_bound_16 | 2.775558e-16 | 0.003394921 |
| upper_bound_17 | 0 | 0.004336758 |
| upper_bound_18 | 3.330669e-16 | 0.02657137 |
| upper_bound_19 | 0 | 0.01155539 |

Multipliers are nonnegative least-squares estimates for the scaled objective, including active bounds. SciPy QP multipliers are retained in the JSON. Infeasible iterates do not satisfy KKT optimality.

The recovered outlet-uniformity constraint is inactive; the listed design bounds determine the active restrictions.

### Rans

Status: **converged**. Optimization terminated successfully

The final attempted design changes the objective by -26.47% relative to the rounded start. SLSQP reports convergence; assess residuals and physical validation separately.

Final minimum clearance: 0.7257964; minimum corner cross-product: 0.005104353; geometry valid: True. Uniformity residual g1=-1.639456e-09; shear residual g2=-0.6806783.

Recovered KKT stationarity infinity norm: 0.0002552909; primal violation: 0; complementarity infinity norm: 3.063024e-08.

| Active constraint | Slack | Recovered multiplier |
|---|---:|---:|
| outlet_uniformity | 1.639456e-09 | 18.68318 |
| lower_bound_5 | 0 | 0.009945586 |
| lower_bound_6 | 8.326673e-17 | 0.001733006 |
| lower_bound_10 | 0 | 0.001555742 |
| lower_bound_13 | 0 | 0.008503624 |
| lower_bound_14 | 2.775558e-17 | 0.05413279 |
| lower_bound_15 | 0 | 0.04673812 |
| lower_bound_18 | 0 | 0.01761098 |
| lower_bound_19 | 0 | 0.007166588 |
| upper_bound_0 | 0 | 0.004186028 |
| upper_bound_2 | 0 | 0.00189602 |
| upper_bound_9 | 0 | 0.01089804 |

Multipliers are nonnegative least-squares estimates for the scaled objective, including active bounds. SciPy QP multipliers are retained in the JSON. Infeasible iterates do not satisfy KKT optimality.

A local uniformity-cap relaxation of 0.001 predicts pressure-loss change -0.01645642 m²/s² from the recovered multiplier. This is a local first-order estimate, not a new optimization run.

## Verification evidence

Saved discrete verification at Re = 100.0: **PASS**. This checks the implemented discrete equations and sensitivities, not turbulent physical accuracy.

| Component | Saved value |
|---|---:|
| tangent_error | 0 |
| geometry_directional_error | 3.953061e-10 |
| sparse_jacobian_error | 9.601958e-11 |
| SA_wall_distance_action_norm | 0.2119618 |
| smooth_distance_max_relative_bias | 0.1090142 |

### Verification ladder

| Test | Computed | Exact | Error | Acceptance | Status |
|---|---:|---:|---:|---:|---|
| One-element exact shear patch | 0.01414214 | 0.01414214 | 1.734723e-16 | 1e-12 | PASS |
| Spline tangent lock | 0 | 0 | 0 | 1e-12 | PASS |
| Tangent control length / D | 0.15 | 0.15 | 0 | 1e-12 | PASS |
| Geometry and wall-distance directional derivative | 3.953061e-10 | 0 | 3.953061e-10 | 1e-06 | PASS |
| Sparse residual Jacobian | 9.601958e-11 | 0 | 9.601958e-11 | 1e-06 | PASS |
| Rigid rotation of coupled element | 8.944097e-17 | 0 | 8.944097e-17 | 1e-10 | PASS |
| Poiseuille pressure loss | 0.4622147 | 0.48 | 0.03705275 | 0.05 | PASS |
| Kovasznay nonlinear velocity L2 error | 0.01179576 | 0 | 0.01179576 | 0.05 | PASS |
| Kovasznay nonlinear pressure L2 error | 0.08755524 | 0 | 0.08755524 | 0.1 | PASS |
| stokes: mass balance | 8.812882e-14 | 0 | 8.812882e-14 | 1e-07 | PASS |
| stokes: all 20 response gradient columns | 1.160326e-05 | 0 | 1.160326e-05 | 0.005 | PASS |
| rans: mass balance | 2.500108e-16 | 0 | 2.500108e-16 | 1e-07 | PASS |
| rans: all 20 response gradient columns | 2.832346e-08 | 0 | 2.832346e-08 | 0.005 | PASS |

Absolute error, or normalized discrepancy defined by the named test; never divide by a zero exact answer

### Analytical Poiseuille refinement

Exact parabolic velocity at both ports, no-slip walls, one pressure gauge; full symmetric stress

| Axial × across cells | Computed pressure drop | Exact | Relative error |
|---|---:|---:|---:|
| 12 × 8 | 0.3937828 | 0.48 | 0.1796191 |
| 24 × 16 | 0.4472174 | 0.48 | 0.06829709 |
| 48 × 24 | 0.4622147 | 0.48 | 0.03705275 |

### Exact nonlinear Navier–Stokes benchmark

Nonlinear inertia in the laminar SA=0 limit; not validation of a turbulent closure

| Cells per direction | Velocity relative L2 error | Pressure relative L2 error | Observed Newton orders |
|---|---:|---:|---|
| 8 | 0.06506144 | 0.302056 | 1.286621, 2.044949 |
| 16 | 0.023183 | 0.1410515 | 1.692076, 1.808587 |
| 24 | 0.01179576 | 0.08755524 | 1.996708, 1.918201 |

[Original Kovasznay reference](https://www.cambridge.org/core/journals/mathematical-proceedings-of-the-cambridge-philosophical-society/article/abs/laminar-flow-behind-a-twodimensional-grid/03BC4D2F30B9593E721076C87F5CDFCD). Exact velocity is imposed on the full boundary and one analytical pressure gauge is fixed. No volume forcing is manufactured.


### Cross-evaluation of final geometries

| Evaluation physics | Geometry optimized with | Pressure loss | Outlet non-uniformity |
|---|---|---:|---:|
| stokes | stokes | 0.004882029 | 0.4489634 |
| stokes | rans | 0.006037505 | 0.4488537 |
| rans | stokes | PDE did not converge | Not evaluated |
| rans | rans | 0.6476387 | 0.33 |

### Response gradient checks at Re = 20000

Centered differences and full coupled adjoints use the same reproducible unit direction in the 20 scaled variables.

| Model | Step | Objective relative error | Uniformity relative error | Shear relative error |
|---|---:|---:|---:|---:|
| stokes | 1e-05 | 1.298488e-07 | 1.796915e-08 | 4.24975e-09 |
| stokes | 1e-06 | 2.140569e-06 | 4.092565e-07 | 4.24975e-09 |
| stokes | 1e-07 | 4.167087e-07 | 1.702331e-05 | 1.377089e-06 |
| rans | 1e-05 | 7.671225e-05 | 3.22313e-05 | 0.0005220728 |
| rans | 1e-06 | 0.0002992225 | 0.0001256493 | 0.002030815 |
| rans | 1e-07 | 2.980349e-05 | 1.25825e-05 | 0.0002439482 |

![Measured gradient-error step sweep with an O(epsilon²) reference](project4-lbend/assets/taylor.svg)

The reference line has arbitrary vertical placement. Flat/upturned data at tiny steps are reported as measured, not forced to second order; float64 cancellation and Newton stopping error may dominate. The all-20-variable FD check is reported separately from the directional step sweep.

### Post-JIT wall-clock cost

| Model | One forward (s) | Three adjoints + VJPs (s) | Forty FD solves (s) | FD / (forward + adjoints) |
|---|---:|---:|---:|---:|
| stokes | 0.006523475 | 0.3358452 | 0.2282109 | 0.6665647 |
| rans | 0.1866751 | 0.3511688 | 7.337991 | 13.64335 |

Ratios above one favor adjoints; ratios below one favor FD. The complete AD geometry path can cost more than forty very small linear solves. No speed advantage is assumed.


These are actual forty-solve measurements after warm-up. Both caches are cleared before every timed forward solve; all timed solves use the same zero/Stokes/Re-continuation initialization. Adjoint costs cover the complete production reduced-gradient path with the forward state cached: three sparse transposes, residual VJPs, direct functional geometry and spline/distance design pullbacks. FD mesh construction/materialization and JIT compilation are excluded. Core-only timings are retained separately. Complete timing scopes, hardware provenance and transpose residuals are saved in the JSON.


### Final forward solves

| Model | Final residual | Residual tolerance | Minimum SA variable | Maximum SA variable |
|---|---:|---:|---:|---:|
| stokes | 1.176836e-14 | 2e-09 | 0 | 0 |
| rans | 1.355339e-13 | 2e-09 | -1.60841e-22 | 0.007509698 |

Full Newton residual histories, line-search steps, iteration meshes, geometry gates, and design vectors are retained in the JSON.

## Structure and formulation

The planar channel turns from horizontal flow into a downward outlet. Its fixed straight extensions are $4D$ and $8D$; its two bend walls are clamped cubic B-splines. Each wall has 14 controls: the first two and last two lock the endpoint position and tangent, and ten interior controls move along reference normals. Thus $d\in\mathbb R^{20}$, with $-0.25D\le d_k\le0.35D$. The optimizer uses dimensionless variables $x=d/D$.

The inlet pair differs by $(0.15D,0)$, and the final pair by $(0,-0.15D)$. These conditions give exact tangent continuity with the straight walls. All four corner cross-products of every quad must remain positive. Segment intersection checks and a minimum segment-to-segment wall separation of $0.5D$ form a hard geometry gate. A conservative smooth clearance and the corner cross-products are also SLSQP constraints.

Let $t=p+\tfrac12\vert\mathbf u\vert^2$, where $p=P/\rho$. With the inlet normal pointing **into** the domain and the outlet normal pointing **out**, the objective is

$$
\begin{aligned}
E_{\gamma}&=\int_{\Gamma_{\gamma}}t(\mathbf u\cdot\mathbf n_{\gamma})\,ds,\quad\gamma\in\{in,out\},\\
Q_{in}&=\int_{\Gamma_{in}}\mathbf u\cdot\mathbf n_{in}\,ds,\\
f&=\frac{E_{in}-E_{out}}{Q_{in}}.
\end{aligned}
$$

The outlet mean speed is $U_{out}=Q_{out}/L_{patch}$. The two PDE constraints are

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

The unnormalized KS bounds the discrete maximum from above, with a mesh-dependent offset of at most $\log(N_w)/50$. Here $\rho$ has reciprocal kinematic-shear units. The Stokes uniformity limit is $1.02$ times its measured initial value; the RANS limit is $0.33$. The shear limit is $\tau_{max}=0.2$. These are exploratory design requirements, not experimentally established allowables. Mode-specific values are loaded from the results file. Because the two physics models have different uniformity limits, their design difference reflects both physics and requirements; it is not a controlled isolation of inertia alone.

## Analysis model

The state is $w=(u,v,p,\tilde\nu)$. The steady incompressible equations and the nonnegative branch of the SA-neg closure are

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

The coefficients and negative-state extension follow the [Spalart–Allmaras model reference](https://tmbwg.github.io/turbmodels/spalart.html). The $\tilde S$ safeguard uses the reference's continuous correction with $c_2=0.7,c_3=0.9$. Negative Newton states use the SA-neg source and diffusion, and zero eddy viscosity; all these terms are differentiated. The final negative-state minimum is logged. Momentum diffusion uses the full symmetric Boussinesq stress.

The inlet has a parabolic velocity profile with nominal mean $1$, $v=0$, and $\tilde\nu=3\nu$. Walls impose no slip and $\tilde\nu=0$; outlet pressure is zero, with natural velocity and SA conditions. Since the inlet profile is represented by Q1 nodal interpolation, its integrated discrete flux can differ from the analytic mean. Both models use identical prescribed inlet data. $Re=UD/\nu$, and Stokes suppresses both convection and eddy viscosity.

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

The independent nonlinear benchmark uses the [exact Kovasznay flow](https://www.cambridge.org/core/journals/mathematical-proceedings-of-the-cambridge-philosophical-society/article/abs/laminar-flow-behind-a-twodimensional-grid/03BC4D2F30B9593E721076C87F5CDFCD) at $Re=40$, with its analytical velocity on every boundary and one pressure gauge:

$$
\begin{aligned}
\lambda&=\tfrac12 Re-\sqrt{\tfrac14 Re^2+4\pi^2},\\
u&=1-e^{\lambda x}\cos(2\pi y),\\
v&=\frac{\lambda}{2\pi}e^{\lambda x}\sin(2\pi y),\\
p&=\tfrac12(1-e^{2\lambda x}).
\end{aligned}
$$

It tests convective inertia, nonlinear Newton convergence and mesh refinement in the laminar $\tilde\nu=0$ limit. It does not physically validate the nonzero-SA turbulent closure; the separate coupled Jacobian, distance-action and full-gradient checks address that code's discrete consistency.

## Verification and sensitivities

The residual is $R(w,m)=0$, where $m=(\text{nodes},d_{wall})$. For each of the three responses $J$, solve

$$
\begin{aligned}
R_w^T\lambda&=J_w^T,\\
\frac{dJ}{dx}&=J_x-\lambda^T R_{nodes}\frac{d\,nodes}{dx}\\
&\quad-\lambda^T R_{d_{wall}}\frac{d\,d_{wall}}{dx}.
\end{aligned}
$$

The custom VJP wraps the converged Newton solve and calls a sparse transpose solve. Its Jacobian includes the coupled SA state, eddy viscosity, stabilization parameters, and distance-dependent destruction. No turbulence field is frozen. The negative sign in the gradient is essential: using both a negative adjoint right-hand side and a negative residual pullback would reverse the implicit contribution. See [JAX custom VJP](https://docs.jax.dev/en/latest/_autosummary/jax.custom_vjp.html).

### Explicit adjoint right-hand sides

These are partial state derivatives at **fixed geometry**. Let $q=\mathbf u\cdot\mathbf n$, $t=p+\tfrac12\mathbf u\cdot\mathbf u$, and $Q=Q_{in}$. The inlet normal is inward; the outlet normal is outward. Since $\delta t=\delta p+\mathbf u\cdot\delta\mathbf u$ and $\delta q=\mathbf n\cdot\delta\mathbf u$, the quotient rule gives

$$
\begin{aligned}
\delta f&=\frac1Q\int_{in}\left[q\,\delta p+\{q\mathbf u+(t-f)\mathbf n_{in}\}\cdot\delta\mathbf u\right]ds\\
&\quad-\frac1Q\int_{out}\left[q\,\delta p+\{q\mathbf u+t\mathbf n_{out}\}\cdot\delta\mathbf u\right]ds.
\end{aligned}
$$

Thus the boundary velocity RHS density is $[q\mathbf u+(t-f)\mathbf n]/Q$ at the inlet and $-[q\mathbf u+t\mathbf n]/Q$ at the outlet. The pressure RHS density is respectively $q/Q$ and $-q/Q$; the direct SA-state derivative is zero. Multiply each density by edge shape functions and quadrature weights to assemble the nodal RHS. Prescribed-velocity rows are handled by the same constrained residual as the forward solve.

For outlet uniformity, define $\ell=L_{patch}$, $U=\ell^{-1}\int q\,ds$, $A=\ell^{-1}\int(q-U)^2ds$, $\sigma=\sqrt{A+\eta}$, and $H=\sqrt{U^2+\eta}$ with the code's tiny regularizer $\eta=10^{-28}$. Because $\int(q-U)ds=0$,

$$
\begin{aligned}
\delta A&=\frac2\ell\int(q-U)\delta q\,ds,\\
\delta g_1&=\int_{out}\left[\frac{q-U}{\ell\sigma H}-\frac{\sigma U}{\ell H^3}\right]\mathbf n_{out}\cdot\delta\mathbf u\,ds.
\end{aligned}
$$

The pressure and direct SA entries of this RHS are zero. For positive $U$ and negligible regularization, the density reduces to $(q-U)/(\ell\sigma U)-\sigma/(\ell U^2)$. The second term must be retained: the mean outlet flow is state-dependent. Subtracting a fixed design limit does not change the RHS; a normalized constraint would additionally divide it by that limit.

For wall sample $k$, write $a_k=\mathbf t_k^T\nabla\mathbf u\,\mathbf n_k=B_k w_u$, $h_k=\sqrt{a_k^2+\eta}$, and $s_k=N_k w_{SA}$. Then $\tau_k=[\nu+\nu_t(s_k)]h_k$. Stable log-sum-exp gives

$$
\begin{aligned}
\omega_k&=\frac{e^{\rho(\tau_k-\tau_*)}}{\sum_j e^{\rho(\tau_j-\tau_*)}},\\
\delta\tau_k&=(\nu+\nu_t)\frac{a_k}{h_k}B_k\delta w_u\\
&\quad+h_k\nu_t'(s_k)N_k\delta w_{SA},\\
\delta g_2&=\frac1{\tau_{max}}\sum_k\omega_k\,\delta\tau_k.
\end{aligned}
$$

Here $\tau_*$ is any common shift, such as the maximum. With $\chi=s/\nu$ and $c=c_{v1}^3$, for $s>0$,

$$
\nu_t'(s)=\frac{\chi^3}{\chi^3+c}+\frac{3s\chi^2c}{\nu(\chi^3+c)^2}.
$$

The SA-neg eddy-viscosity derivative is zero for $s\le0$. The direct pressure RHS is zero. At a no-slip SA wall, $s=0$ makes the direct viscosity derivative vanish, but the coupled adjoint still propagates through interior eddy viscosity and all SA equations. Geometry derivatives of $B_k,\mathbf t_k,\mathbf n_k,N_k$ and wall distance enter the separate explicit/implicit geometry terms; they are not frozen.

Gradient-error response Pressure lossOutlet uniformityKS wall shear
The dashed reference has slope two; its vertical placement is arbitrary. The measured curve is shown without forcing a trend. At small perturbations, float64 cancellation and the Newton stopping tolerance can cause a floor or an upturn. A flat curve alone does not establish correctness: the independent residual-Jacobian and all-variable gradient checks must also pass.
A cost ratio above one favors adjoints; below one favors finite differences. On very small linear systems, AD/geometry overhead can outweigh the saved forward solves. The measured result, not an assumed speed advantage, determines the comparison.
Timing starts after kernel warm-up. Solution caches are cleared for each measured forward solve; every forward solve uses the same zero/Stokes/Re-continuation initialization policy. Forty solves are executed, not extrapolated. Adjoint timing measures the complete three-response reduced-gradient path: transpose solves, direct geometry terms, residual VJPs, and spline/wall-distance design pullbacks, with the already-solved forward state cached. FD mesh construction is excluded. A separate core-only transpose timing is retained in JSON; it is not used to inflate the displayed speedup.
The automatic verification ladder checks geometry, distance derivatives, coupled residual Jacobians, invariance, analytical channel flow, mass balance, and all 20 columns of all three response gradients. The step sweep uses $10^{-5},10^{-6},10^{-7}$ in a reproducible unit design direction. Reported original gradient-check elapsed times may include compilation; the separate cost table explicitly excludes warm-up.

## Optimization and nonlinear comparison

Both SLSQP runs start at $x=0$, with objective divided by its initial absolute value and physical bounds scaled by $D$. Constraints are passed in SciPy's nonnegative convention. The sharp bend is evaluated separately and uses the same ports and domain extensions. Accepted-iterate states, designs, and metrics are saved for the scrubber.

The report retains SciPy's [QP multipliers](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html) when the installed version exposes them, and independently recovers nonnegative active multipliers including design bounds. Sol's recorded SciPy version can omit native QP multipliers; an empty native array is not a zero-multiplier result. The stationarity, primal feasibility, and complementarity residuals measure KKT quality. Recovered multipliers are estimates, not proof of an optimum.

## Nonlinear component comparison

Both models use the same 20 controls, geometry bounds, nominal inlet flow, Reynolds parameter, and shear cap. Stokes suppresses convective inertia and eddy viscosity; RANS solves the coupled nonlinear SA-neg system. The different uniformity caps are explicitly reported. A failed or unconverged nonlinear design does not constitute evidence of a reliable nonlinear optimum.

Cross-evaluation failures mean the Newton procedure did not find a converged state for that geometry; they do not prove that a physical steady solution cannot exist. The two models' own converged optimizations and the failed off-diagonal solves are reported separately.

## Bonus scope

N2 is implemented with Newton and a full implicit adjoint. The exact Kovasznay benchmark checks nonlinear inertia; its measured status is listed above and in the audit. This supports the N2 verification claim when it passes, with the explicit limitation that SA is zero in that benchmark. Final bonus credit is the instructor's decision. No path-dependent, topology, surrogate, or uncertainty bonus is claimed.

## Limitations

This is a research implementation. A coarse diagnostic mesh cannot establish turbulent accuracy. The straight-channel refinement test verifies one linear-flow case; it does not replace bend-mesh convergence, wall resolution (including $y^+$), or turbulent bend validation. SA-neg, a prescribed parabolic inlet, 2D flow, and a circular visualization omit important 3D secondary-flow physics. Single-start SLSQP gives a local result. Different model-specific uniformity limits prevent attributing the entire design difference to nonlinearity.

## AI-use statement

The coding agent wrote the geometry, coupled solver, functionals, adjoint wrapper, driver, verification code, and website. Automatically executed checks are listed above; human derivation and engineering validation have not been claimed. An early coarse solve exposed a large mass error when pressure boundary rows removed the constant continuity test. The pressure test lift now enforces global conservation; its effect on local accuracy remains a verification item.

Reproduce the saved status and limits using the commands in [README.md](README.md). No displayed pressure or velocity field is synthesized when a solve fails.
