"""Differentiable boundary quadrature in kinematic pressure/stress units."""
from dataclasses import dataclass

import jax.numpy as jnp
from jax.scipy.special import logsumexp


@dataclass(frozen=True)
class Limits:
    epsilon_uniformity: float = .08
    tau_max: float = .2
    ks_rho: float = 50.0

    def __post_init__(self):
        if min(self.epsilon_uniformity, self.tau_max, self.ks_rho) <= 0:
            raise ValueError("All functional limits must be positive")


def eddy_viscosity(nu_tilde, nu):
    positive = jnp.maximum(nu_tilde, 0.)
    chi3 = (positive/nu)**3
    return positive*chi3/(chi3+7.1**3)


def patch_integrals(points, state):
    """Inlet inward / outlet outward normal: clockwise rotation of j-edge.

    Two Gauss points integrate Q1 velocity * total pressure exactly on each
    straight boundary edge. Keep signed fluxes; separately report backflow.
    """
    delta = points[1:]-points[:-1]
    length = jnp.linalg.norm(delta, axis=1)
    normal = jnp.stack((delta[:, 1], -delta[:, 0]), -1)/length[:, None]
    t = jnp.array([.5-.5/jnp.sqrt(3.), .5+.5/jnp.sqrt(3.)])
    w = (1-t[None, :, None])*state[:-1, None]+t[None, :, None]*state[1:, None]
    un = jnp.sum(w[..., :2]*normal[:, None], -1)
    total = w[..., 2]+.5*jnp.sum(w[..., :2]**2, -1)
    weight = .5*length[:, None]*jnp.ones((1, 2))
    Q = jnp.sum(weight*un)
    L = jnp.sum(length)
    mean = Q/L
    variance = jnp.sum(weight*(un-mean)**2)
    return dict(flux=Q, energy=jnp.sum(weight*un*total), length=L,
                uniformity=jnp.sqrt(variance/L+1e-28)/jnp.sqrt(mean**2+1e-28),
                backflow=jnp.sum(weight*jnp.maximum(-un, 0)))


def wall_shear(mesh, state, Re, mode="rans"):
    """Q1 physical gradient at each inner/outer wall-edge midpoint."""
    ni, nj = mesh.spec.shape
    quads = mesh.elems.reshape(ni-1, nj-1, 4)
    samples = []
    nu = mesh.spec.D/Re  # fixed U_mean=1 m/s
    for wall, element_ids, eta in ((mesh.inner, quads[:, 0], -1.),
                                    (mesh.outer, quads[:, -1], 1.)):
        xi = 0.
        sx = jnp.array([-1., 1., 1., -1.])
        sy = jnp.array([-1., -1., 1., 1.])
        N = .25*(1+sx*xi)*(1+sy*eta)
        dN = .25*jnp.stack((sx*(1+sy*eta), sy*(1+sx*xi)), -1)
        coords, values = mesh.nodes[element_ids], state[element_ids]
        jac = jnp.einsum("eia,ib->eab", coords, dN)
        gradN = jnp.einsum("ib,eba->eia", dN, jnp.linalg.inv(jac))
        gradU = jnp.einsum("eic,eia->eca", values[..., :2], gradN)
        tangent = wall[1:]-wall[:-1]
        tangent = tangent/jnp.linalg.norm(tangent, axis=1)[:, None]
        normal = jnp.stack((-tangent[:, 1], tangent[:, 0]), -1)
        derivative = jnp.einsum("ec,eca,ea->e", tangent, gradU, normal)
        nt = jnp.einsum("i,ei->e", N, values[..., 3])
        nut = eddy_viscosity(nt, nu) if mode == "rans" else 0.
        samples.append((nu+nut)*jnp.sqrt(derivative**2+1e-28))
    return jnp.concatenate(samples)


def evaluate(mesh, state, Re, mode="rans", limits=Limits()):
    w = state.reshape((*mesh.spec.shape, 4))
    inlet, outlet = patch_integrals(mesh.grid[0], w[0]), patch_integrals(mesh.grid[-1], w[-1])
    # Positive inward inlet flux and positive outward outlet flux.
    f = (inlet["energy"]-outlet["energy"])/inlet["flux"]
    tau = wall_shear(mesh, state, Re, mode)
    # Unnormalized KS is a conservative upper bound on the discrete maximum.
    ks = logsumexp(limits.ks_rho*tau)/limits.ks_rho
    g1 = outlet["uniformity"]-limits.epsilon_uniformity
    g2 = ks/limits.tau_max-1
    return dict(objective=f, g1=g1, g2=g2, outlet_uniformity=outlet["uniformity"],
                peak_wall_shear=jnp.max(tau), ks_wall_shear=ks,
                Q_in=inlet["flux"], Q_out=outlet["flux"],
                mass_error=jnp.abs(inlet["flux"]-outlet["flux"])/jnp.abs(inlet["flux"]),
                outlet_backflow=outlet["backflow"])


def response_vector(mesh, state, Re, mode="rans", limits=Limits()):
    values = evaluate(mesh, state, Re, mode, limits)
    return jnp.stack([values[k] for k in ("objective", "g1", "g2")])
