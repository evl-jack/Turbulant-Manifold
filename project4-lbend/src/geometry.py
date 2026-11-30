"""Twenty physical wall offsets, tangent-locked cubic splines, and quad TFI.

Node ordering is (axial station, cross-channel station), C order. Elements
are counterclockwise [i,j; i+1,j; i+1,j+1; i,j+1]. Dimensions are in metres
when D is in metres; the default D=1 uses nondimensional coordinates.
"""
from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import BSpline
from jax.scipy.special import logsumexp

jax.config.update("jax_enable_x64", True)
N_DESIGN = 20


@dataclass(frozen=True)
class MeshSpec:
    D: float = 1.0
    inlet: int = 8
    bend: int = 20
    outlet: int = 16
    across: int = 8
    beta_wall: float = 1.8
    distance_power: float = 16.0

    def __post_init__(self):
        if self.D <= 0 or min(self.inlet, self.outlet, self.across) < 2 or self.bend < 4:
            raise ValueError("D>0, >=2 straight/across cells, and >=4 bend cells required")
        if self.bend % 2 or self.beta_wall < 0 or self.distance_power < 2:
            raise ValueError("Use an even bend count, beta_wall>=0 and distance_power>=2")

    @property
    def shape(self):
        return (self.inlet + self.bend + self.outlet + 1, self.across + 1)


@dataclass
class Mesh:
    nodes: object
    elems: object
    d_wall: object
    inner: object
    outer: object
    spec: MeshSpec

    @property
    def grid(self):
        return self.nodes.reshape((*self.spec.shape, 2))


@lru_cache(maxsize=24)
def _constants(spec):
    knots = np.r_[np.zeros(4), np.arange(1, 11)/11, np.ones(4)]
    basis = BSpline(knots, np.eye(14), 3)(np.linspace(0, 1, spec.bend+1))
    idx = np.arange(np.prod(spec.shape)).reshape(spec.shape)
    elems = np.stack((idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]), -1).reshape(-1, 4)
    return jnp.asarray(basis), jnp.asarray(elems, dtype=jnp.int32)


def control_points(design, spec=MeshSpec()):
    d = jnp.asarray(design, dtype=jnp.float64)
    if d.shape != (20,):
        raise ValueError("Expected 20 physical offsets (d=D*x)")
    angle = jnp.concatenate((jnp.array([0., 0.]), jnp.linspace(.40, jnp.pi/2-.40, 10),
                             jnp.array([jnp.pi/2, jnp.pi/2])))
    normals = jnp.stack((jnp.sin(angle), jnp.cos(angle)), -1)
    controls = []
    for k, r in enumerate((.5, 1.5)):
        p = spec.D * (r*normals + jnp.array([0., -.5]))
        p = p.at[1].set(p[0]+jnp.array([.15*spec.D, 0.]))
        p = p.at[12].set(p[13]+jnp.array([0., .15*spec.D]))
        p = p.at[2:12].add(d[k*10:(k+1)*10, None]*normals[2:12])
        controls.append(p)
    return jnp.stack(controls)


def wall_curves(design, spec=MeshSpec(), *, sharp=False):
    basis, _ = _constants(spec)
    cp = control_points(design, spec)
    t = jnp.linspace(0, 1, spec.bend+1)
    walls = []
    for k, r in enumerate((.5, 1.5)):
        if sharp:
            bend = spec.D*jnp.stack((r*jnp.minimum(2*t, 1),
                                     -.5+r*(1-jnp.maximum(2*t-1, 0))), -1)
        else:
            bend = basis@cp[k]
        inlet = jnp.stack((jnp.linspace(-4*spec.D, 0, spec.inlet+1),
                           jnp.full(spec.inlet+1, (r-.5)*spec.D)), -1)
        outlet = jnp.stack((jnp.full(spec.outlet+1, r*spec.D),
                            jnp.linspace(-.5*spec.D, -8.5*spec.D, spec.outlet+1)), -1)
        walls.append(jnp.concatenate((inlet[:-1], bend, outlet[1:])))
    return tuple(walls)


def point_segment_squared(points, start, end):
    delta = end-start
    offset = points[:, None, :]-start[None, :, :]
    t = jnp.clip(jnp.sum(offset*delta, -1)/jnp.sum(delta*delta, -1), 0, 1)
    return jnp.sum((offset-t[..., None]*delta)**2, -1)


def wall_distance(nodes, inner, outer, *, power=16., D=1.):
    """Positive inverse-power smooth minimum of distances to wall segments.

    This underestimates the exact minimum; power controls its bias. A tiny
    regularized norm avoids singular derivatives. Boundary nodes are set to
    exactly zero by make_mesh. All segment coordinates remain in the AD graph.
    """
    a = jnp.concatenate((inner[:-1], outer[:-1]))
    b = jnp.concatenate((inner[1:], outer[1:]))
    squared = point_segment_squared(nodes, a, b)
    log_dist = .5*jnp.log(squared+(1e-12*D)**2)
    return jnp.exp(-logsumexp(-power*log_dist, axis=1)/power)


def make_mesh(design=None, spec=MeshSpec(), *, sharp=False):
    d = jnp.zeros(20, dtype=jnp.float64) if design is None else design
    inner, outer = wall_curves(d, spec, sharp=sharp)
    eta = jnp.linspace(0, 1, spec.across+1)
    if spec.beta_wall:
        eta = .5*(1+jnp.tanh(spec.beta_wall*(2*eta-1))/jnp.tanh(spec.beta_wall))
    # Full Coons TFI reduces to this ruled map: both end curves are linear,
    # and their two contributions cancel the bilinear corner correction.
    grid = (1-eta[None, :, None])*inner[:, None]+eta[None, :, None]*outer[:, None]
    nodes = grid.reshape(-1, 2)
    distance = wall_distance(nodes, inner, outer, power=spec.distance_power, D=spec.D)
    distance = distance.reshape(spec.shape).at[:, 0].set(0).at[:, -1].set(0).reshape(-1)
    return Mesh(nodes, _constants(spec)[1], distance, inner, outer, spec)


def cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def corner_jacobians(nodes, elems):
    q = nodes[elems]
    return jnp.stack([cross(q[:, (k+1)%4]-q[:, k], q[:, (k-1)%4]-q[:, k])
                      for k in range(4)], -1)


def geometry_constraints(design, spec=MeshSpec()):
    """g>=0: scaled corner areas and conservative smooth wall clearance."""
    mesh = make_mesh(design, spec)
    distances = jnp.concatenate((
        point_segment_squared(mesh.inner, mesh.outer[:-1], mesh.outer[1:]).ravel(),
        point_segment_squared(mesh.outer, mesh.inner[:-1], mesh.inner[1:]).ravel()))
    clearance = jnp.exp(-logsumexp(-.5*64*jnp.log(distances+1e-24*spec.D**2))/64)
    return jnp.concatenate((corner_jacobians(mesh.nodes, mesh.elems).ravel()/spec.D**2-1e-10,
                             jnp.array([clearance/spec.D-.5])))


def _intersections(a, b, c, d, tol):
    """Closed-segment intersections, including collinear overlaps and touching."""
    o1, o2 = np.asarray(cross(b-a, c-a)), np.asarray(cross(b-a, d-a))
    o3, o4 = np.asarray(cross(d-c, a-c)), np.asarray(cross(d-c, b-c))
    proper = (o1*o2 < 0) & (o3*o4 < 0)
    def on(p, q, x, orient):
        return ((abs(orient) <= tol) & np.all(x >= np.minimum(p, q)-tol, -1)
                & np.all(x <= np.maximum(p, q)+tol, -1))
    return proper | on(a, b, c, o1) | on(a, b, d, o2) | on(c, d, a, o3) | on(c, d, b, o4)


def validate_mesh(mesh):
    """Hard gate on the actual discrete walls, including all segment pairs."""
    nodes, elems = np.asarray(mesh.nodes), np.asarray(mesh.elems)
    inner, outer = np.asarray(mesh.inner), np.asarray(mesh.outer)
    D = mesh.spec.D
    minimum_j = float(np.min(corner_jacobians(nodes, elems)))
    self_intersection = False
    for wall in (inner, outer):
        n = len(wall)-1
        hit = _intersections(wall[:-1, None], wall[1:, None], wall[None, :-1], wall[None, 1:], 1e-12*D**2)
        remote = abs(np.arange(n)[:, None]-np.arange(n)[None, :]) > 1
        self_intersection |= bool(np.any(hit & remote))
    between = _intersections(inner[:-1, None], inner[1:, None], outer[None, :-1], outer[None, 1:], 1e-12*D**2)
    clearance = float(np.sqrt(min(np.min(point_segment_squared(inner, outer[:-1], outer[1:])),
                                   np.min(point_segment_squared(outer, inner[:-1], inner[1:])))))
    if np.any(between):
        clearance = 0.
    valid = bool(np.isfinite(nodes).all() and minimum_j > 1e-12*D**2
                 and not self_intersection and clearance >= (.5-1e-10)*D)
    return dict(valid=valid, minimum_corner_jacobian=minimum_j,
                minimum_clearance=clearance, wall_self_intersection=self_intersection,
                walls_intersect=bool(np.any(between)))
