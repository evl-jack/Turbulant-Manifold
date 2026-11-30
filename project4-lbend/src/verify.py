"""Small reproducible verification ladder; failures remain in exported evidence."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from .geometry import (MeshSpec, make_mesh, control_points, validate_mesh,
                       wall_distance, point_segment_squared)
from .optimize import DesignProblem, ROOT, write_json
from .functionals import Limits, evaluate
from . import solver


def components(spec):
    x = jnp.zeros(20)
    direction = np.random.default_rng(123).normal(size=20)
    direction /= np.linalg.norm(direction)
    cp = np.asarray(control_points(x, spec))
    tangent_error = float(max(np.max(abs((cp[:, 1]-cp[:, 0])[:, 1])),
                              np.max(abs((cp[:, 13]-cp[:, 12])[:, 0]))))
    tangent_lengths = [float(np.linalg.norm(cp[0, 1]-cp[0, 0])),
                       float(np.linalg.norm(cp[0, 13]-cp[0, 12]))]
    def geometry(y):
        m = make_mesh(spec.D*y, spec)
        return jnp.concatenate((m.nodes.ravel(), m.d_wall))
    _, differential = jax.jvp(geometry, (x,), (jnp.asarray(direction),))
    eps = 1e-6
    fd = (geometry(x+eps*direction)-geometry(x-eps*direction))/(2*eps)
    derivative_error = float(jnp.linalg.norm(differential-fd)/jnp.linalg.norm(fd))
    m = make_mesh(spec=spec)
    idx = np.arange(len(m.nodes)).reshape(spec.shape)[:, 1:-1].ravel()
    exact_distance = np.sqrt(np.minimum(np.min(point_segment_squared(m.nodes, m.inner[:-1], m.inner[1:]), axis=1),
                                        np.min(point_segment_squared(m.nodes, m.outer[:-1], m.outer[1:]), axis=1)))
    smooth_bias = float(np.max(abs(np.asarray(m.d_wall)[idx]/exact_distance[idx]-1)))
    gate = validate_mesh(m)
    sharp_gate = validate_mesh(make_mesh(spec=spec, sharp=True))
    # Verify assembly and sparse linearization against a residual directional
    # derivative at a nontrivial state, including all four coupled variables.
    e, ops = solver._system(np.asarray(m.nodes), np.asarray(m.elems))
    rng = np.random.default_rng(4)
    w = rng.normal(size=(len(m.nodes), 4))*.01
    w[:, 3] = abs(w[:, 3])+.002
    dw = rng.normal(size=w.shape)*.01
    A = solver._jacobian(w, m.nodes, m.d_wall, 100., 1., 1., e, ops)
    rplus = np.asarray(ops[0](w+eps*dw, m.nodes, m.d_wall, 100., 1., 1.))
    rminus = np.asarray(ops[0](w-eps*dw, m.nodes, m.d_wall, 100., 1., 1.))
    fd_state = ((rplus-rminus)/(2*eps)).ravel()
    assembled = A@dw.ravel()
    assembly_error = float(np.linalg.norm(assembled-fd_state)/np.linalg.norm(fd_state))
    # Residual wall-distance sensitivity must be nonzero in the SA equation.
    distance_direction = jnp.asarray(np.maximum(np.asarray(m.d_wall), 0.))
    _, distance_action = jax.jvp(lambda dd: ops[0](w, m.nodes, dd, 100., 1., 1.),
                               (m.d_wall,), (distance_direction,))
    wall_sensitivity = float(jnp.linalg.norm(distance_action[:, 3]))
    passed = (gate["valid"] and sharp_gate["valid"] and tangent_error < 1e-12
              and max(abs(v/spec.D-.15) for v in tangent_lengths) < 1e-12
              and derivative_error < 1e-6 and assembly_error < 1e-6 and wall_sensitivity > 1e-10)
    return dict(passed=bool(passed), tangent_error=tangent_error, tangent_lengths=tangent_lengths,
                geometry_directional_error=derivative_error, sparse_jacobian_error=assembly_error,
                SA_wall_distance_action_norm=wall_sensitivity, smooth_distance_max_relative_bias=smooth_bias,
                rounded=gate, sharp=sharp_gate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--Re", type=float, default=100.)
    parser.add_argument("--mode", choices=["stokes", "rans", "both"], default="both")
    parser.add_argument("--components-only", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT/"assets/verification.json")
    args = parser.parse_args()
    spec = MeshSpec(inlet=2, bend=6, outlet=4, across=4)
    started = time.perf_counter()
    result = dict(Re=args.Re, mesh_spec=asdict(spec), scope="coarse discrete equations and gradients; not turbulent validation",
                  components=components(spec), models={}, passed=False)
    write_json(args.output, result)
    if not args.components_only:
        for mode in (("stokes", "rans") if args.mode == "both" else (args.mode,)):
            try:
                p = DesignProblem(mode, args.Re, spec, Limits())
                m = make_mesh(spec=spec)
                w = solver.solve_pde(m.nodes, m.elems, m.d_wall, args.Re, mode)
                metrics = {k: float(v) for k, v in evaluate(m, w, args.Re, mode).items()}
                check = p.gradient_check(np.zeros(20))
                info = solver.diagnostics(m.nodes, m.elems, m.d_wall, args.Re, mode)
                result["models"][mode] = dict(passed=check["passed"] and metrics["mass_error"] < 1e-7,
                    metrics=metrics, gradient_check=check, diagnostics=info,
                    physical_validation_passed=False)
            except Exception as exc:
                result["models"][mode] = dict(passed=False, error=str(exc).split("--------------------")[0][-2500:])
            write_json(args.output, result)
    result["passed"] = result["components"]["passed"] and all(m["passed"] for m in result["models"].values())
    result["elapsed_seconds"] = time.perf_counter()-started
    write_json(args.output, result)
    print(json.dumps(result, indent=2), flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
