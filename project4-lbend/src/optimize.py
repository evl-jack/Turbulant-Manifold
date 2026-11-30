"""Scaled SLSQP, full implicit response gradients, evidence and JSON export.

Run from project4-lbend: python -m src.optimize --help
Use --geometry-only for a truthful, field-free website before PDE verification.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize, nnls

from .geometry import MeshSpec, make_mesh, validate_mesh, geometry_constraints
from .functionals import Limits, evaluate, response_vector
from .export_3d import sweep
from . import solver

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("objective", "g1", "g2")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class DesignProblem:
    def __init__(self, mode, Re, spec, limits):
        self.mode, self.Re, self.spec, self.limits = mode, Re, spec, limits
        self.history, self.cache = [], {}
        def responses(x):
            m = make_mesh(spec.D*x, spec)
            w = solver.solve_pde(m.nodes, m.elems, m.d_wall, Re, mode)
            return response_vector(m, w, Re, mode, limits)
        self.responses = responses
        # Three reverse sweeps share one forward state, using the exact cache.
        def value_jac(x):
            value, pullback = jax.vjp(responses, jnp.asarray(x))
            jac = jnp.stack([pullback(jnp.eye(3)[i])[0] for i in range(3)])
            return value, jac
        self.value_jac = value_jac
        self.geo = jax.jit(lambda x: geometry_constraints(spec.D*x, spec))
        self.geo_jac = jax.jit(jax.jacfwd(self.geo))
        self.objective_scale = 1.
        self.rejected_trials = 0
        self.pde_failures = []
        self.last_valid_x = np.zeros(20)

    def values(self, x, gradient=False):
        x = np.asarray(x, float)
        key = x.tobytes()
        old = self.cache.get(key)
        if old is not None and (not gradient or old[1] is not None):
            return old if gradient else old[0]
        mesh = make_mesh(self.spec.D*x, self.spec)
        gate = validate_mesh(mesh)
        if not gate["valid"]:
            # Invalid trial geometries are restoration points, not PDE results.
            self.rejected_trials += 1
            def penalty(y):
                g = self.geo(y)
                return 1e4+1e4*jnp.sum(jnp.minimum(g, 0.)**2)
            p, dp = jax.value_and_grad(penalty)(jnp.asarray(x))
            v = np.array([p, p, p], float)
            dv = np.tile(np.asarray(dp), (3, 1))
        else:
            try:
                if gradient:
                    v, dv = (np.asarray(a) for a in self.value_jac(x))
                else:
                    v, dv = np.asarray(self.responses(jnp.asarray(x))), None
                self.last_valid_x = x.copy()
            except Exception as exc:
                if "Newton" not in str(exc) and "ConvergenceError" not in str(exc):
                    raise
                self.pde_failures.append(dict(x=x.tolist(), reason=str(exc)[-1600:]))
                # Analytic restoration penalty, not a manufactured PDE result.
                # Drive SLSQP back toward its most recent converged geometry.
                dx = x-self.last_valid_x
                norm2 = dx@dx
                v = np.array([self.objective_scale*(1000+100*norm2), 1+norm2, 1+norm2])
                dv = np.vstack((self.objective_scale*200*dx, 2*dx, 2*dx))
        self.cache[key] = (v, dv)
        if len(self.cache) > 8:
            self.cache.pop(next(iter(self.cache)))
        return (v, dv) if gradient else v

    def snapshot(self, x, label):
        m = make_mesh(self.spec.D*jnp.asarray(x), self.spec)
        gate = validate_mesh(m)
        record = dict(label=label, x=np.asarray(x).tolist(), geometry=gate, metrics=None,
                      diagnostics=None, mesh=sweep(m))
        if not gate["valid"]:
            record["label"] = label+" · rejected geometry"
        if gate["valid"]:
            try:
                w = solver.solve_pde(m.nodes, m.elems, m.d_wall, self.Re, self.mode)
            except Exception as exc:
                if "Newton" not in str(exc) and "ConvergenceError" not in str(exc):
                    raise
                record.update(label=label+" · PDE failed", diagnostics=dict(converged=False, error=str(exc)[-1600:]))
                return record
            metrics = {k: float(v) for k, v in evaluate(m, w, self.Re, self.mode, self.limits).items()}
            record.update(metrics=metrics, mesh=sweep(m, w),
                          diagnostics=solver.diagnostics(m.nodes, m.elems, m.d_wall, self.Re, self.mode))
        return record

    def callback(self, x):
        record = self.snapshot(x, f"Iteration {len(self.history)}")
        record["iteration"] = len(self.history)
        self.history.append(record)
        print(f"{self.mode}: iteration {record['iteration']} metrics={record['metrics']}", flush=True)

    def gradient_check(self, x):
        x = np.asarray(x, float)
        started = time.perf_counter()
        value, jac = self.values(x, gradient=True)
        reverse_seconds = time.perf_counter()-started
        direction = np.random.default_rng(42).normal(size=20)
        direction /= np.linalg.norm(direction)
        exact = jac@direction
        rows = []
        for eps in (1e-5, 1e-6, 1e-7):
            started = time.perf_counter()
            plus, minus = self.values(x+eps*direction), self.values(x-eps*direction)
            fd = (plus-minus)/(2*eps)
            error = np.abs(fd-exact)/np.maximum(np.maximum(abs(fd), abs(exact)), 1e-8)
            rows.append(dict(epsilon=eps, adjoint=exact.tolist(), finite_difference=fd.tolist(),
                             relative_error=error.tolist(), seconds=time.perf_counter()-started,
                             taylor_remainder=np.abs(plus-value-eps*exact).tolist()))
        return dict(response_names=NAMES, direction=direction.tolist(), rows=rows,
                    passed=bool(np.max(rows[0]["relative_error"]) < 5e-3),
                    adjoint_seconds=reverse_seconds,
                    method="centered directional finite differences; all three full coupled adjoints",
                    jacobian=jac.tolist())

    def kkt(self, x):
        v, jac = self.values(x, gradient=True)
        # Standard constraints c>=0, L=f-lambda*c, lambda>=0.
        c = np.r_[-v[1:], np.asarray(self.geo(x)), x+.25, .35-x]
        dc = np.vstack((-jac[1:], np.asarray(self.geo_jac(x)), np.eye(20), -np.eye(20)))
        names = (["outlet_uniformity", "wall_shear"]+
                 [f"geometry_{i}" for i in range(len(c)-42)]+
                 [f"lower_bound_{i}" for i in range(20)]+[f"upper_bound_{i}" for i in range(20)])
        active = np.flatnonzero(c < 2e-5)
        multipliers = np.zeros(len(c))
        grad = jac[0]/self.objective_scale
        if len(active):
            multipliers[active] = nnls(dc[active].T, grad, maxiter=10000)[0]
        residual = grad-dc.T@multipliers
        return dict(method="NNLS recovery including active design bounds; scaled objective",
                    stationarity_inf=float(np.linalg.norm(residual, np.inf)),
                    primal_violation=float(max(0., -c.min())),
                    complementarity_inf=float(np.max(abs(c*multipliers))),
                    active=[dict(name=names[i], slack=float(c[i]), multiplier=float(multipliers[i])) for i in active])


def run_model(mode, Re, spec, limits, maxiter):
    started = time.perf_counter()
    p = DesignProblem(mode, Re, spec, limits)
    x0 = np.zeros(20)
    initial = p.snapshot(x0, "Initial rounded bend")
    check = p.gradient_check(x0)
    if not check["passed"]:
        return dict(mode=mode, status="gradient_check_failed", initial=initial,
                    final=None, history=[initial], gradient_check=check)
    p.objective_scale = max(abs(initial["metrics"]["objective"]), 1e-8)
    p.callback(x0)
    result = minimize(lambda x: p.values(x)[0]/p.objective_scale, x0,
                      jac=lambda x: p.values(x, True)[1][0]/p.objective_scale,
                      method="SLSQP", bounds=[(-.25, .35)]*20,
                      constraints=[dict(type="ineq", fun=lambda x: -p.values(x)[1:],
                                        jac=lambda x: -p.values(x, True)[1][1:]),
                                   dict(type="ineq", fun=p.geo, jac=p.geo_jac)],
                      callback=p.callback, options=dict(maxiter=maxiter, ftol=1e-7, disp=True))
    final = p.snapshot(result.x, f"{mode.title()} final")
    p.cache.pop(np.asarray(result.x, float).tobytes(), None)
    kkt = p.kkt(result.x) if final["metrics"] is not None else None
    feasible = (final["geometry"]["valid"] and final["metrics"] is not None and
                max(final["metrics"]["g1"], final["metrics"]["g2"]) <= 1e-5 and
                np.min(p.geo(result.x)) >= -1e-5)
    return dict(mode=mode, status="converged" if result.success and feasible else "incomplete_or_infeasible",
                optimizer_success=bool(result.success), message=str(result.message),
                iterations=int(result.nit), elapsed_seconds=time.perf_counter()-started,
                objective_scale=p.objective_scale, initial=initial, final=final,
                history=p.history, gradient_check=check, kkt=kkt,
                slsqp_qp_multipliers=np.asarray(result.get("multipliers", [])).tolist(),
                rejected_geometry_trials=p.rejected_trials, pde_trial_failures=p.pde_failures,
                limits=asdict(limits), constraint_feasible=bool(feasible))


def geometry_preview(spec):
    return {name: dict(label=label, mesh=sweep(m), geometry=validate_mesh(m), metrics=None)
            for name, label, m in (("sharp", "Sharp reference", make_mesh(spec=spec, sharp=True)),
                                   ("baseline", "Initial rounded bend", make_mesh(spec=spec)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"assets/results.json")
    parser.add_argument("--Re", type=float, default=20000.)
    parser.add_argument("--maxiter", type=int, default=50)
    parser.add_argument("--mode", choices=["both", "stokes", "rans"], default="both")
    parser.add_argument("--coarse", action="store_true", help="Diagnostic mesh only: 2/6/4/4 cells")
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--epsilon-uniformity", type=float, default=None,
                        help="Override mode defaults: Stokes 1.02*measured baseline; RANS 0.33")
    parser.add_argument("--tau-max", type=float, default=.2)
    args = parser.parse_args()
    spec = MeshSpec(inlet=2, bend=6, outlet=4, across=4) if args.coarse else MeshSpec()
    limits = Limits(epsilon_uniformity=args.epsilon_uniformity or .33, tau_max=args.tau_max)
    data = dict(schema_version=1, generated_at=datetime.now(timezone.utc).isoformat(),
                status="geometry_only" if args.geometry_only else "running", Re=args.Re,
                mesh_spec=asdict(spec), limits=asdict(limits), designs=geometry_preview(spec), runs={},
                assumptions=["2D steady incompressible RANS, SA-neg with ft2, no trip term",
                             "U_mean=1, D=1 by default; kinematic pressure and shear",
                             "Circular 3D sweep is a display of 2D fields, not a 3D solve",
                             "Q1 SUPG/PSPG with four-point quadrature; stabilization omits viscous strong residual",
                             "Prescribed design limits are examples, not material/code allowables"],
                limitations=["No mesh-convergence, y-plus or turbulent benchmark acceptance yet",
                             "Constraint feasibility is measured on the chosen discrete mesh"],
                verification={})
    verification_path = ROOT/"assets/verification.json"
    if verification_path.exists():
        data["verification"] = json.loads(verification_path.read_text(encoding="utf-8"))
    write_json(args.output, data)
    if args.geometry_only:
        return
    modes = ("stokes", "rans") if args.mode == "both" else (args.mode,)
    for mode in modes:
        try:
            if args.epsilon_uniformity is None:
                m0 = make_mesh(spec=spec)
                w0 = solver.solve_pde(m0.nodes, m0.elems, m0.d_wall, args.Re, mode)
                u0 = float(evaluate(m0, w0, args.Re, mode)["outlet_uniformity"])
                limits = Limits(epsilon_uniformity=1.02*u0 if mode == "stokes" else .33, tau_max=args.tau_max)
            data["limits"].setdefault("by_mode", {})[mode] = asdict(limits)
            data["runs"][mode] = run_model(mode, args.Re, spec, limits, args.maxiter)
            sharp = make_mesh(spec=spec, sharp=True)
            w = solver.solve_pde(sharp.nodes, sharp.elems, sharp.d_wall, args.Re, mode)
            data["runs"][mode]["sharp"] = dict(label="Sharp reference", mesh=sweep(sharp, w),
                    metrics={k: float(v) for k, v in evaluate(sharp, w, args.Re, mode, limits).items()},
                    diagnostics=solver.diagnostics(sharp.nodes, sharp.elems, sharp.d_wall, args.Re, mode))
        except Exception as exc:
            data["runs"].setdefault(mode, {}).update(status="failed", error=str(exc).split("--------------------")[0][-2500:])
        write_json(args.output, data)
    data["status"] = "completed" if all(r.get("status") == "converged" for r in data["runs"].values()) else "partial"
    write_json(args.output, data)
    print(f"Saved {args.output}: {data['status']}", flush=True)


if __name__ == "__main__":
    main()
