"""One-command complete, measured study; intended to run on a Sol CPU node.

python src/full_study.py --maxiter 50
Numerics use the small reproducible mesh. Compilation is warmed before timing;
40 centered-difference forward solves are actually executed for each model.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

import jax
import jax.numpy as jnp
import numpy as np
import scipy
from scipy.sparse.linalg import spsolve

from . import solver, optimize
from .geometry import Mesh, MeshSpec, make_mesh, validate_mesh
from .functionals import Limits, evaluate, response_vector
from .verify import components
from .export_3d import sweep
from .nonlinear_benchmark import benchmark as nonlinear_benchmark

ROOT = Path(__file__).resolve().parents[1]


def poiseuille():
    """Exact velocity at both ports, no-slip walls, one pressure gauge.

    The full symmetric viscous stress has nonzero tangential traction at a
    Poiseuille outlet. Prescribing both port velocities avoids pretending a
    zero-traction boundary is compatible. No analytical interior load is used.
    """
    levels = []
    D, L, Re, U = 1., 4., 100., 1.
    for nx, ny in ((12, 8), (24, 16), (48, 24)):
        x, y = np.linspace(0, L, nx+1), np.linspace(0, D, ny+1)
        xy = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
        ids = np.arange(len(xy)).reshape(nx+1, ny+1)
        e = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), -1).reshape(-1, 4).astype(np.int32)
        _, inlet, outlet, walls = solver._boundary_data(xy, e)
        ops = solver._operators(len(xy), e.tobytes(), tuple(inlet), tuple(outlet), tuple(walls), True)
        distance = np.minimum(xy[:, 1], D-xy[:, 1])
        started = time.perf_counter()
        w, info = solver._newton(xy, distance, Re, 0., 0., e, ops, np.zeros((len(xy), 4)))
        # Trapezoidal pressure averages are exact for the boundary Q1 field.
        def average(port):
            return float(np.sum(.5*(w[port[:-1], 2]+w[port[1:], 2])*np.diff(y))/D)
        computed = average(inlet)-average(outlet)
        exact = 12*(U*D/Re)*L*U/D**2
        rel = abs(computed-exact)/abs(exact)
        levels.append(dict(nx=nx, ny=ny, computed=computed, exact=exact, relative_error=rel,
                           residual=info["residuals"][-1], newton_steps=len(info["step_lengths"]),
                           seconds=time.perf_counter()-started))
        print(f"Poiseuille {nx}x{ny}: computed={computed:.10g}, exact={exact:g}, error={rel:.3g}", flush=True)
    last = levels[-1]
    return dict(poiseuille_computed=last["computed"], poiseuille_exact=last["exact"],
                poiseuille_rel_err=last["relative_error"], poiseuille_levels=levels,
                poiseuille_passed=bool(last["relative_error"] < .05),
                poiseuille_boundary_conditions="Exact parabolic velocity at both ports, no-slip walls, one pressure gauge; full symmetric stress",
                poiseuille_acceptance_relative_error=.05)


def invariance_check():
    xy = jnp.array([[0., 0.], [1., 0.], [1., .5], [0., .5]])
    w = jnp.asarray(np.random.default_rng(23).normal(size=(4, 4))*.01)
    w = w.at[:, 3].set(jnp.abs(w[:, 3])+.001)
    distance = jnp.array([.1, .15, .2, .15])
    angle = .731
    Q = jnp.array([[jnp.cos(angle), -jnp.sin(angle)], [jnp.sin(angle), jnp.cos(angle)]])
    r = solver._element(w, xy, distance, 100., 1., 1., 1.)
    wr = w.at[:, :2].set(w[:, :2]@Q.T)
    rr = solver._element(wr, xy@Q.T, distance, 100., 1., 1., 1.)
    expected = r.at[:, :2].set(r[:, :2]@Q.T)
    err = float(jnp.linalg.norm(rr-expected)/jnp.linalg.norm(expected))
    return dict(computed=err, exact=0., relative_error=err, tolerance=1e-10, passed=err < 1e-10)


def element_patch():
    xy = jnp.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    w = jnp.zeros((4, 4)).at[:, 0].set(xy[:, 1])
    value = np.asarray(solver._element(w, xy, jnp.ones(4), 100., 1., 0., 0.))
    expected = np.array([[-.005, -.005, 0., 0.], [-.005, .005, 0., 0.],
                         [.005, .005, 0., 0.], [.005, -.005, 0., 0.]])
    error = float(np.linalg.norm(value-expected)/np.linalg.norm(expected))
    return dict(computed=float(np.linalg.norm(value)), exact=float(np.linalg.norm(expected)),
                relative_error=error, description="Unit-square u=y shear patch; exact integrated symmetric viscous nodal forces at nu=0.01")


def measured_cost(mode, spec, limits, Re=20000.):
    m = make_mesh(spec=spec)
    xy, el, dw = map(np.asarray, (m.nodes, m.elems, m.d_wall))
    def cold(mesh):
        solver._LAST.clear()
        solver._WARM.clear()
        return solver._forward(np.asarray(mesh.nodes), np.asarray(mesh.elems), np.asarray(mesh.d_wall), Re, mode)
    def response(xy, w):
        grid = xy.reshape((*spec.shape, 2))
        mm = Mesh(xy, m.elems, m.d_wall, grid[:, 0], grid[:, -1], spec)
        return response_vector(mm, w, Re, mode, limits)
    response_jit = jax.jit(response)
    rhs = jax.jit(jax.jacrev(lambda state: response_jit(m.nodes, state)))
    w = cold(m)
    np.asarray(response_jit(xy, w))
    np.asarray(rhs(w))
    e, ops = solver._system(xy, el)
    conv = turb = float(mode == "rans")
    # Warm the same adjoint kernels and full custom-VJP design pullbacks.
    problem = optimize.DesignProblem(mode, Re, spec, limits)
    np.asarray(problem.value_jac(np.zeros(20))[1])
    A = solver._jacobian(w, xy, dw, Re, conv, turb, e, ops)
    np.asarray(ops[4](w, xy, dw, Re, conv, turb, np.ones_like(w))[0])
    started = time.perf_counter()
    w = cold(m)
    forward_sec = time.perf_counter()-started
    # Three factorizations/transpose solves, as in the production custom VJP.
    started = time.perf_counter()
    sources = np.asarray(rhs(w))
    adjoint_residuals = []
    for source in sources:
        A = solver._jacobian(w, xy, dw, Re, conv, turb, e, ops)
        lam = spsolve(A.T.tocsc(), source.ravel()).reshape(w.shape)
        adjoint_residuals.append(float(np.linalg.norm(A.T@lam.ravel()-source.ravel())/max(np.linalg.norm(source), 1e-30)))
        node_bar, distance_bar = ops[4](w, xy, dw, Re, conv, turb, lam)
        np.asarray(node_bar); np.asarray(distance_bar)
    adjoint_sec = time.perf_counter()-started
    # Also time the COMPLETE production reduced-gradient path. This includes
    # direct functional geometry terms and the spline/distance design map,
    # not just the sparse transpose and residual-to-mesh VJPs above.
    started = time.perf_counter()
    _, reduced_jacobian = problem.value_jac(np.zeros(20))
    np.asarray(reduced_jacobian)
    reduced_adjoint_sec = time.perf_counter()-started
    # All 20 columns are checked, not just a directional projection.
    perturbations = []
    eps = 1e-5
    for k in range(20):
        for sign in (1., -1.):
            x = np.zeros(20); x[k] = sign*eps
            perturbations.append(make_mesh(spec.D*jnp.asarray(x), spec))
    for mesh in perturbations:
        np.asarray(mesh.nodes); np.asarray(mesh.elems); np.asarray(mesh.d_wall)
    values = []
    started = time.perf_counter()
    for i, mesh in enumerate(perturbations):
        state = cold(mesh)
        values.append(np.asarray(response_jit(mesh.nodes, state)))
        if (i+1) % 10 == 0:
            print(f"{mode}: measured FD solve {i+1}/40", flush=True)
    fd_sec = time.perf_counter()-started
    fd = ((np.asarray(values)[::2]-np.asarray(values)[1::2])/(2*eps)).T
    solver._LAST.clear(); solver._WARM.clear()
    _, exact = problem.value_jac(np.zeros(20))
    exact = np.asarray(exact)
    errors = np.linalg.norm(fd-exact, axis=1)/np.maximum(np.linalg.norm(exact, axis=1), 1e-12)
    return dict(t_forward_sec=forward_sec, t_adjoint_3_responses_sec=reduced_adjoint_sec,
                t_core_3_transposes_and_residual_vjps_sec=adjoint_sec,
                t_fd_20vars_sec=fd_sec, speedup_ratio=fd_sec/(forward_sec+reduced_adjoint_sec),
                time_forward_and_3_adjoints_sec=forward_sec+reduced_adjoint_sec,
                time_40_fd_solves_sec=fd_sec, fd_forward_solves=40, timing_kind="measured, not estimated",
                initialization="All timed forward solves start from zero/Stokes/Re continuation; both solution caches cleared; compiled kernels retained",
                included="Forward: Newton/continuation. Adjoint: complete production three-response reduced-gradient path with cached forward state, including direct geometry terms, three transposes, residual VJPs and spline/wall-distance pullbacks. FD: forty solves and response evaluations; mesh construction/materialization excluded. Separate core-only timing retained",
                jit_compilation_excluded=True, full_gradient_relative_errors=errors.tolist(),
                transpose_relative_residuals=adjoint_residuals, fd_step=eps)


def ladder(data):
    v = data["verification"]
    c = v["components"]
    def row(name, actual, exact, err, tolerance, scope):
        return dict(test=name, computed=float(actual), exact=float(exact), relative_error=float(err),
                    tolerance=tolerance, passed=bool(err <= tolerance), scope=scope)
    rows = [row("Spline tangent lock", c["tangent_error"], 0., c["tangent_error"], 1e-12, "geometry"),
            row("Tangent control length / D", c["tangent_lengths"][0], .15, abs(c["tangent_lengths"][0]/.15-1), 1e-12, "geometry"),
            row("Geometry and wall-distance directional derivative", c["geometry_directional_error"], 0., c["geometry_directional_error"], 1e-6, "FD consistency"),
            row("Sparse residual Jacobian", c["sparse_jacobian_error"], 0., c["sparse_jacobian_error"], 1e-6, "FD consistency"),
            row("Rigid rotation of coupled element", v["rotation"]["computed"], 0., v["rotation"]["relative_error"], 1e-10, "invariance"),
            row("Poiseuille pressure loss", v["poiseuille_computed"], v["poiseuille_exact"], v["poiseuille_rel_err"], .05, "analytical PDE benchmark")]
    patch = v["element_patch"]
    rows.insert(0, row("One-element exact shear patch", patch["computed"], patch["exact"], patch["relative_error"], 1e-12, "closed-form element forces"))
    nonlinear = v.get("nonlinear_benchmark", {})
    if nonlinear.get("levels"):
        last = nonlinear["levels"][-1]
        rows += [row("Kovasznay nonlinear velocity L2 error", last["velocity_relative_L2_error"], 0., last["velocity_relative_L2_error"], .05, "independent exact nonlinear NS"),
                 row("Kovasznay nonlinear pressure L2 error", last["pressure_relative_L2_error"], 0., last["pressure_relative_L2_error"], .10, "independent exact nonlinear NS")]
    for mode, r in data["runs"].items():
        if r.get("initial", {}).get("metrics"):
            mass = r["initial"]["metrics"]["mass_error"]
            rows.append(row(f"{mode}: mass balance", mass, 0., mass, 1e-7, "global conservation"))
        timing = v.get("timings", {}).get(mode, {})
        if "full_gradient_relative_errors" in timing:
            err = max(timing["full_gradient_relative_errors"])
            rows.append(row(f"{mode}: all 20 response gradient columns", err, 0., err, .005, "all three responses"))
    v["ladder"] = rows
    # A zero reference uses the documented normalized/absolute error, not a
    # mathematically undefined division by zero.
    v["zero_reference_error_convention"] = "Absolute error, or normalized discrepancy defined by the named test; never divide by a zero exact answer"
    v["nonlinear_benchmark_passed"] = bool(nonlinear.get("passed"))
    v["nonlinear_benchmark_note"] = "Independent exact nonlinear inertia benchmark in the laminar SA=0 limit; nonzero-SA turbulent physical validation remains outstanding"
    v["passed"] = bool(all(r["passed"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maxiter", type=int, default=50)
    args = parser.parse_args()
    path = ROOT/"assets/results.json"
    old = path.with_name("results-before-full-study.json")
    if path.exists() and not old.exists():
        old.write_bytes(path.read_bytes())
    spec = MeshSpec(inlet=2, bend=6, outlet=4, across=4)
    started = time.perf_counter()
    data = dict(schema_version=1, generated_at=datetime.now(timezone.utc).isoformat(), status="running", Re=20000.,
                mesh_spec=asdict(spec), limits=dict(epsilon_uniformity=None, tau_max=.2, ks_rho=50., by_mode={}),
                designs=optimize.geometry_preview(spec), runs={}, verification={},
                provenance=dict(host=socket.gethostname(), python=platform.python_version(), jax=jax.__version__,
                    scipy=scipy.__version__, numpy=np.__version__, job_id=os.environ.get("SLURM_JOB_ID")),
                assumptions=["Same coarse diagnostic mesh for both models", "U_mean=1, D=1; kinematic pressure/shear",
                             "Stokes limit is 1.02 times its measured baseline; RANS limit is 0.33"],
                limitations=["No turbulent bend validation or y-plus acceptance", "Analytical nonlinear benchmark tests inertia in the SA=0 limit",
                             "Different model limits confound a pure effect-of-physics comparison", "Single-start local optimization"])
    optimize.write_json(path, data)
    data["verification"] = dict(Re=100., scope="discrete verification plus analytical straight-channel test",
                                 components=components(spec), rotation=invariance_check(), element_patch=element_patch(), timings={})
    data["verification"].update(poiseuille())
    data["verification"]["nonlinear_benchmark"] = nonlinear_benchmark()
    optimize.write_json(path, data)
    checks = data["verification"]
    if not (checks["components"]["passed"] and checks["rotation"]["passed"]
            and checks["element_patch"]["relative_error"] <= 1e-12
            and checks["poiseuille_passed"] and checks["nonlinear_benchmark"]["passed"]):
        data["status"] = "verification_failed"
        checks["passed"] = False
        optimize.write_json(path, data)
        raise SystemExit("Verification failed; optimization was not started")
    # Save every phase before beginning the next one.
    for mode in ("stokes", "rans"):
        m = make_mesh(spec=spec)
        w = solver.solve_pde(m.nodes, m.elems, m.d_wall, 20000., mode)
        base = float(evaluate(m, w, 20000., mode)["outlet_uniformity"])
        limits = Limits(epsilon_uniformity=1.02*base if mode == "stokes" else .33)
        data["limits"]["by_mode"][mode] = asdict(limits)
        initial_problem = optimize.DesignProblem(mode, 20000., spec, limits)
        initial = initial_problem.snapshot(np.zeros(20), "Initial rounded bend")
        original = optimize.DesignProblem.callback
        def checkpoint(problem, x, model=mode):
            original(problem, x)
            optimize.write_json(ROOT/"assets"/f"progress-{model}.json",
                                dict(mode=model, history=problem.history, limits=asdict(limits)))
        optimize.DesignProblem.callback = checkpoint
        try:
            result = optimize.run_model(mode, 20000., spec, limits, args.maxiter)
        except Exception as exc:
            result = dict(mode=mode, status="failed", error=str(exc)[-2500:], initial=initial,
                          final=None, history=[initial], kkt=None, limits=asdict(limits))
        finally:
            optimize.DesignProblem.callback = original
        data["runs"][mode] = result
        try:
            sharp = make_mesh(spec=spec, sharp=True)
            ws = solver.solve_pde(sharp.nodes, sharp.elems, sharp.d_wall, 20000., mode)
            result["sharp"] = dict(label="Sharp reference", mesh=sweep(sharp, ws), geometry=validate_mesh(sharp),
                metrics={k: float(v) for k, v in evaluate(sharp, ws, 20000., mode, limits).items()})
        except Exception as exc:
            result["sharp_error"] = str(exc)[-1500:]
        optimize.write_json(path, data)
        try:
            data["verification"]["timings"][mode] = measured_cost(mode, spec, limits)
        except Exception as exc:
            data["verification"]["timings"][mode] = dict(error=str(exc)[-2500:])
        optimize.write_json(path, data)
    data["cross_evaluation"] = {}
    for model in ("stokes", "rans"):
        data["cross_evaluation"][model] = {}
        for design in ("stokes", "rans"):
            rec = data["runs"][design].get("final")
            if not rec or not rec.get("metrics"):
                continue
            try:
                mm = make_mesh(spec.D*jnp.asarray(rec["x"]), spec)
                ww = solver.solve_pde(mm.nodes, mm.elems, mm.d_wall, 20000., model)
                ll = Limits(**data["limits"]["by_mode"][model])
                data["cross_evaluation"][model][design] = {k: float(v) for k,v in evaluate(mm, ww, 20000., model, ll).items()}
            except Exception as exc:
                data["cross_evaluation"][model][design] = dict(error=str(exc)[-1500:])
    ladder(data)
    data["status"] = "completed" if all(r.get("status") == "converged" for r in data["runs"].values()) else "partial"
    data["elapsed_seconds"] = time.perf_counter()-started
    optimize.write_json(path, data)
    optimize.write_json(ROOT/"assets/verification.json", data["verification"])
    subprocess.run([sys.executable, str(ROOT/"src/write_report.py"), "--output", str(ROOT.parent/"REPORT.md")], check=True)
    print(f"Full numerical study finished: {data['status']}; {data['elapsed_seconds']:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
