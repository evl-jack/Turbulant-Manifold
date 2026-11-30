"""Own float64 Q1 SUPG/PSPG incompressible NS + Spalart--Allmaras solver.

The converged residual is differentiated, never the Newton iterations. A
custom VJP uses a sparse transpose solve and differentiates every residual
term, including SA destruction, stabilization, boundary data and wall distance.
SA uses the standard negative extension (SA-neg) for Newton robustness.
This small research discretization needs mesh/physical validation before use
as turbulent-flow evidence. No external CFD package is used.
"""
from functools import lru_cache, partial
import hashlib
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from .functionals import eddy_viscosity

jax.config.update("jax_enable_x64", True)
TOL = 2e-9
MAX_NEWTON = 65
_LAST = {}
_WARM = {}


class ConvergenceError(RuntimeError):
    pass


def _shape(xi, eta):
    sx, sy = jnp.array([-1., 1., 1., -1.]), jnp.array([-1., -1., 1., 1.])
    return (.25*(1+sx*xi)*(1+sy*eta),
            .25*jnp.stack((sx*(1+sy*eta), sy*(1+sx*xi)), -1))


_GAUSS = [_shape(a/jnp.sqrt(3.), b/jnp.sqrt(3.)) for a in (-1, 1) for b in (-1, 1)]


def _element(w, xy, distance, Re, D, convection, turbulence):
    nu = D/Re  # U_mean=1
    residual = jnp.zeros((4, 4), dtype=jnp.float64)
    for N, dN in _GAUSS:
        jac = xy.T@dN
        weight = jnp.linalg.det(jac)
        gradN = dN@jnp.linalg.inv(jac)
        value, grad = N@w, w.T@gradN
        u, nt = value[:2], value[3]
        grad_u, grad_p, grad_nt = grad[:2], grad[2], grad[3]
        nut = turbulence*eddy_viscosity(nt, nu)
        visc = nu+nut
        adv_test = gradN@u
        adv_u = convection*(grad_u@u)
        strong_u = adv_u+grad_p
        h = 2/jnp.sqrt(jnp.sum(gradN**2))
        speed2 = jnp.sum(u*u)
        tau = 1/jnp.sqrt(4*convection**2*speed2/h**2+16*visc**2/h**4+1e-24)
        # Weak momentum with the full symmetric Boussinesq viscous stress.
        mom = visc*(gradN@(grad_u+grad_u.T))-value[2]*gradN+N[:, None]*adv_u
        mom += convection*tau*adv_test[:, None]*strong_u
        continuity = N*jnp.trace(grad_u)+tau*(gradN@strong_u)
        # Standard SA-neg, including ft2 and the negative extension. The
        # latter permits Newton undershoots without clipping the state.
        chi = nt/nu
        chip = jnp.maximum(chi, 0.)
        ntp = jnp.maximum(nt, 0.)
        fv1 = chip**3/(chip**3+7.1**3)
        fv2 = 1-chip/(1+chip*fv1)
        omega = jnp.sqrt((grad_u[1, 0]-grad_u[0, 1])**2+1e-20)
        dw = jnp.maximum(N@distance, 1e-12*D)
        kappa, cb1, cb2, sigma, cw2, cw3 = .41, .1355, .622, 2/3, .3, 2.
        cw1 = cb1/kappa**2+(1+cb2)/sigma
        sbar = ntp*fv2/(kappa*dw)**2
        c2, c3 = .7, .9
        lower_s = omega+omega*(c2*c2*omega+c3*sbar)/jnp.maximum((c3-2*c2)*omega-sbar, 1e-20)
        stilde = jnp.maximum(jnp.where(sbar >= -c2*omega, omega+sbar, lower_s), 1e-12)
        r = jnp.minimum(ntp/(stilde*(kappa*dw)**2), 10.)
        g = r+cw2*(r**6-r)
        fw = g*((1+cw3**6)/(g**6+cw3**6))**(1/6)
        ft2 = 1.2*jnp.exp(-.5*chip**2)
        production = jnp.where(nt >= 0, cb1*(1-ft2)*stilde*nt, cb1*(1-1.2)*omega*nt)
        destruction = jnp.where(nt >= 0, (cw1*fw-cb1/kappa**2*ft2)*(nt/dw)**2,
                                 -cw1*(nt/dw)**2)
        chin = jnp.minimum(chi, 0.)
        fn = (16+chin**3)/(16-chin**3)
        sa_diffusion = jnp.where(nt >= 0, nu+nt, nu+nt*fn)/sigma
        cross_diffusion = cb2/sigma*jnp.sum(grad_nt**2)
        strong_sa = u@grad_nt-production+destruction-cross_diffusion
        sa = N*strong_sa+sa_diffusion*(gradN@grad_nt)
        tau_sa = 1/jnp.sqrt(4*speed2/h**2+16*sa_diffusion**2/h**4+1e-24)
        sa += tau_sa*adv_test*strong_sa
        residual = residual.at[:, :2].add(weight*mom)
        residual = residual.at[:, 2].add(weight*continuity)
        residual = residual.at[:, 3].add(weight*turbulence*sa)
    return residual


@lru_cache(maxsize=32)
def _topology(n, elem_bytes):
    elems = np.frombuffer(elem_bytes, dtype=np.int32).reshape(-1, 4).copy()
    edges = np.sort(np.concatenate([elems[:, [i, (i+1)%4]] for i in range(4)]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[counts == 1]
    return elems, np.unique(boundary), boundary


def _boundary_data(nodes, elems):
    n = len(nodes)
    e, boundary_nodes, boundary_edges = _topology(n, np.asarray(elems, np.int32).tobytes())
    # Structured C-order topology is part of the geometry/solver contract.
    # Classify ports topologically, so mesh derivatives never change a mask.
    nj = int(e[0, 1]-e[0, 0])
    if nj < 3 or n % nj:
        raise ValueError("Expected structured (axial, across) C-order nodes")
    inlet = np.arange(nj)
    outlet = np.arange(n-nj, n)
    walls = np.setdiff1d(boundary_nodes, np.r_[inlet, outlet])
    # Port corner nodes also belong to a wall.
    corner = np.r_[inlet[0], inlet[-1], outlet[0], outlet[-1]]
    walls = np.union1d(walls, corner)
    return e, inlet, outlet, walls


@lru_cache(maxsize=16)
def _operators(n, elem_bytes, inlet_key, outlet_key, wall_key, poiseuille_ports=False):
    e = jnp.asarray(np.frombuffer(elem_bytes, dtype=np.int32).reshape(-1, 4))
    inlet, outlet, walls = map(jnp.asarray, (inlet_key, outlet_key, wall_key))
    interior = np.setdiff1d(np.arange(n), np.r_[inlet_key, outlet_key, wall_key])
    if not len(interior):
        raise ValueError("Mesh must contain interior pressure nodes")
    conservation_node = None if poiseuille_ports else int(interior[len(interior)//2])
    def conditions(nodes, Re):
        edge = nodes[inlet[-1]]-nodes[inlet[0]]
        D = jnp.linalg.norm(edge)
        eta = (nodes[inlet]-nodes[inlet[0]])@edge/D**2
        normal = jnp.array([edge[1], -edge[0]])/D
        target = jnp.zeros((n, 4), dtype=jnp.float64)
        target = target.at[inlet, :2].set(6*eta[:, None]*(1-eta[:, None])*normal)
        target = target.at[inlet, 3].set(3*D/Re)
        if poiseuille_ports:
            # Straight-channel benchmark: exact velocity at BOTH ports.
            outlet_eta = (nodes[outlet]-nodes[outlet[0]])@edge/D**2
            target = target.at[outlet, :2].set(6*outlet_eta[:, None]*(1-outlet_eta[:, None])*normal)
        target = target.at[walls, :2].set(0).at[walls, 3].set(0)
        return target, D

    mask = np.zeros((n, 4), dtype=bool)
    mask[np.asarray(inlet), :2] = True
    mask[np.asarray(inlet), 3] = True
    mask[np.asarray(walls), :2] = True
    mask[np.asarray(walls), 3] = True
    mask[np.asarray(outlet), 2] = True
    if poiseuille_ports:
        mask[np.asarray(outlet), :2] = True
        mask[np.asarray(outlet), 2] = False
        # With velocity prescribed on the whole boundary, fix only one
        # pressure gauge. A global mass row would be redundant in this case.
        mask[int(outlet[len(outlet)//2]), 2] = True
    mask = jnp.asarray(mask)
    local = jax.vmap(_element, in_axes=(0, 0, 0, None, None, None, None))
    local_jac = jax.jit(jax.vmap(jax.jacfwd(_element, 0), in_axes=(0, 0, 0, None, None, None, None)))

    def residual(w, nodes, distance, Re, convection, turbulence):
        target, D = conditions(nodes, Re)
        r = jnp.zeros_like(w).at[e].add(local(w[e], nodes[e], distance[e], Re, D, convection, turbulence))
        # Pressure test lift: replace one interior nodal pressure test with
        # the constant test. This retains global mass conservation despite
        # imposing p=0 on the complete outlet. SUPG/PSPG sums to zero here.
        if conservation_node is not None:
            r = r.at[conservation_node, 2].set(jnp.sum(r[:, 2]))
        # Stokes has no turbulence equation and nu_tilde is exactly zero.
        r = r.at[:, 3].set(jnp.where(turbulence > 0, r[:, 3], w[:, 3]))
        target = target.at[:, 3].set(target[:, 3]*turbulence)
        active = mask.at[:, 3].set(mask[:, 3] | (turbulence == 0))
        return jnp.where(active, w-target, r)

    @jax.jit
    def entries(w, nodes, distance, Re, convection, turbulence):
        target, D = conditions(nodes, Re)
        return local_jac(w[e], nodes[e], distance[e], Re, D, convection, turbulence)

    def geom_pullback(w, nodes, distance, Re, convection, turbulence, adjoint):
        _, pullback = jax.vjp(lambda xy, dw: residual(w, xy, dw, Re, convection, turbulence), nodes, distance)
        return pullback(adjoint)

    return (jax.jit(residual), entries, jax.jit(conditions), np.asarray(mask), jax.jit(geom_pullback), conservation_node)


def _system(nodes, elems):
    e, inlet, outlet, walls = _boundary_data(nodes, elems)
    ops = _operators(len(nodes), e.tobytes(), tuple(inlet), tuple(outlet), tuple(walls))
    return e, ops


def _jacobian(w, nodes, distance, Re, conv, turb, e, ops):
    dofs = (4*e[..., None]+np.arange(4)).reshape(len(e), 16)
    rows = np.broadcast_to(dofs[:, :, None], (len(e), 16, 16)).ravel()
    cols = np.broadcast_to(dofs[:, None, :], (len(e), 16, 16)).ravel()
    entries = np.asarray(ops[1](w, nodes, distance, Re, conv, turb)).reshape(-1)
    matrix = coo_matrix((entries, (rows, cols)), shape=(w.size, w.size)).tocsr()
    if ops[5] is not None:
        conservation_row = np.asarray(matrix[2::4].sum(axis=0)).ravel()
        matrix = matrix.tolil()
        lift = 4*ops[5]+2
        nonzero = np.flatnonzero(abs(conservation_row) > 1e-20)
        matrix.rows[lift] = nonzero.tolist()
        matrix.data[lift] = conservation_row[nonzero].tolist()
        matrix = matrix.tocsr()
    mask = ops[3].copy()
    if not turb:
        mask[:, 3] = True
    free = (~mask.ravel()).astype(float)
    return (diags(free)@matrix+diags(1-free)).tocsc()


def _newton(nodes, distance, Re, conv, turb, e, ops, initial):
    w = np.array(initial, dtype=float, copy=True)
    history, steps = [], []
    # SA values are much smaller than momentum values; fixed equation scaling
    # changes Newton conditioning, never the converged root or its adjoint.
    scale = np.tile([1., 1., 1., 50. if turb else 1.], len(w))
    for iteration in range(MAX_NEWTON):
        r = np.asarray(ops[0](w, nodes, distance, Re, conv, turb)).ravel()
        norm = float(np.linalg.norm(scale*r, ord=np.inf))
        history.append(norm)
        if not np.isfinite(norm):
            raise ConvergenceError("Nonfinite Newton residual")
        if norm < TOL:
            return w, dict(Re=float(Re), convection=float(conv), turbulence=float(turb),
                           residuals=history, step_lengths=steps, converged=True)
        A = _jacobian(w, nodes, distance, Re, conv, turb, e, ops)
        delta = spsolve(A, -r).reshape(w.shape)
        if not np.isfinite(delta).all():
            raise ConvergenceError("Nonfinite sparse Newton step")
        alpha = 1.
        accepted = False
        for _ in range(24):
            trial = w+alpha*delta
            rt = np.asarray(ops[0](trial, nodes, distance, Re, conv, turb)).ravel()
            nt = np.linalg.norm(scale*rt, ord=np.inf)
            if np.isfinite(nt) and (nt <= (1-1e-4*alpha)*norm or nt < TOL):
                accepted = True
                break
            alpha *= .5
        if not accepted:
            raise ConvergenceError(f"Newton line search stalled at Re={Re:g}, residual={norm:.3e}")
        steps.append(alpha)
        w = trial
    raise ConvergenceError(f"Newton exceeded {MAX_NEWTON} steps, residual={history[-1]:.3e}")


def _key(nodes, elems, distance, Re, mode):
    h = hashlib.sha256()
    for a in (nodes, elems, distance):
        h.update(np.asarray(a).tobytes())
    return (h.hexdigest(), float(Re), mode)


def _forward(nodes, elems, distance, Re, mode):
    if mode not in ("stokes", "rans") or float(Re) <= 0:
        raise ValueError("mode must be stokes/rans and Re must be positive")
    nodes, distance = np.asarray(nodes, float), np.asarray(distance, float)
    elems = np.asarray(elems, np.int32)
    key = _key(nodes, elems, distance, Re, mode)
    if key in _LAST:
        return _LAST[key][0].copy()
    started = time.perf_counter()
    e, ops = _system(nodes, elems)
    stages = []
    w = np.zeros((len(nodes), 4))
    warm_key = (len(nodes), e.tobytes(), float(Re), mode)
    warm = _WARM.get(warm_key)
    use_warm = False
    if warm is not None and np.max(np.linalg.norm(nodes-warm[0], axis=1)) < .15:
        try:
            w, info = _newton(nodes, distance, float(Re), float(mode == "rans"), float(mode == "rans"), e, ops, warm[1])
            info["initialization"] = "nearby converged geometry; reconverged at exact new inputs"
            stages.append(info)
            use_warm = True
        except ConvergenceError:
            w = np.zeros_like(w)
    # Continuation starts with a Stokes root, followed by fully coupled SA.
    start_re = min(float(Re), 100.)
    if not use_warm:
        w, info = _newton(nodes, distance, float(Re) if mode == "stokes" else start_re, 0., 0., e, ops, w)
        stages.append(info)
    if mode == "rans" and not use_warm:
        target, _ = ops[2](nodes, start_re)
        # Positive seed avoids stalling at the boundary of the positive SA
        # branch. Every boundary value is still enforced by the residual.
        w[:, 3] = 3/start_re*np.maximum(distance, 0.)
        mask_sa = ops[3][:, 3]
        w[mask_sa, 3] = np.asarray(target)[mask_sa, 3]
        for re in sorted(set([start_re]+[r for r in (300., 1000., 3000., 7000., 12000., 20000.)
                                                      if start_re < r < float(Re)]+[float(Re)])):
            w, info = _newton(nodes, distance, re, 1., 1., e, ops, w)
            stages.append(info)
    final_residual = float(np.max(np.abs(ops[0](w, nodes, distance, float(Re),
                                                                float(mode == "rans"), float(mode == "rans")))))
    if final_residual > TOL:
        raise ConvergenceError(f"Final residual {final_residual:g} exceeds {TOL:g}")
    diagnostics = dict(converged=True, final_residual=final_residual, tolerance=TOL,
                       residual_history=stages, forward_seconds=time.perf_counter()-started,
                       minimum_nu_tilde=float(w[:, 3].min()),
                       maximum_nu_tilde=float(w[:, 3].max()), turbulence_model="SA-neg",
                       adjoint="full coupled discrete residual; sparse transpose solve")
    # Small exact-input cache; never treat a nearby geometry as converged.
    if len(_LAST) >= 6:
        _LAST.pop(next(iter(_LAST)))
    _LAST[key] = (w.copy(), diagnostics)
    _WARM[warm_key] = (nodes.copy(), w.copy())
    return w


def diagnostics(nodes, elems, d_wall, Re, mode="rans"):
    _forward(nodes, elems, d_wall, Re, mode)
    return _LAST[_key(nodes, np.asarray(elems, np.int32), d_wall, Re, mode)][1]


@partial(jax.custom_vjp, nondiff_argnums=(4,))
def solve_pde(nodes, elems, d_wall, Re, mode="rans"):
    """Return (n_nodes,4) [u,v,p,nu_tilde]; p=P/rho, outlet p=0."""
    return jax.pure_callback(lambda xy, el, dw, re: _forward(xy, el, dw, re, mode),
                             jax.ShapeDtypeStruct((nodes.shape[0], 4), jnp.float64),
                             nodes, elems, d_wall, Re)


def _solve_fwd(nodes, elems, d_wall, Re, mode):
    w = solve_pde(nodes, elems, d_wall, Re, mode)
    return w, (w, nodes, elems, d_wall, Re)


def _solve_bwd(mode, saved, w_bar):
    w, nodes, elems, distance, Re = saved
    def callback(w, xy, el, dw, re, bar):
        e, ops = _system(xy, el)
        conv = turb = float(mode == "rans")
        A = _jacobian(w, xy, dw, re, conv, turb, e, ops)
        # R_w^T lambda = J_w; dJ/dm = J_m - R_m^T lambda.
        lam = spsolve(A.T.tocsc(), np.asarray(bar).ravel()).reshape(w.shape)
        xy_bar, dw_bar = ops[4](w, xy, dw, re, conv, turb, lam)
        # Re is a prescribed, nondesign parameter in this project. Compute
        # its derivative too so the advertised solve remains composable.
        _, re_pullback = jax.vjp(lambda rr: ops[0](w, xy, dw, rr, conv, turb), jnp.asarray(re))
        re_bar = re_pullback(jnp.asarray(lam))[0]
        return -np.asarray(xy_bar), -np.asarray(dw_bar), -np.asarray(re_bar)
    shapes = (jax.ShapeDtypeStruct(nodes.shape, jnp.float64),
              jax.ShapeDtypeStruct(distance.shape, jnp.float64),
              jax.ShapeDtypeStruct((), jnp.float64))
    xy_bar, dw_bar, re_bar = jax.pure_callback(callback, shapes, w, nodes, elems, distance, Re, w_bar)
    return xy_bar, None, dw_bar, re_bar if jnp.issubdtype(jnp.asarray(Re).dtype, jnp.floating) else None


solve_pde.defvjp(_solve_fwd, _solve_bwd)
