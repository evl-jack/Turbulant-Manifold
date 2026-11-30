"""Isolated Sol constraint study using the existing verified solver.

This runner does not claim the planned Poiseuille or timing upgrades exist.
Each array task writes its own result and progress checkpoint.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import socket
import os

import jax
import numpy as np
import scipy

from .geometry import MeshSpec, make_mesh
from .functionals import Limits, evaluate
from . import solver, optimize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("stokes", "rans"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--maxiter", type=int, default=60)
    args = parser.parse_args()
    verification = json.loads(args.verification.read_text(encoding="utf-8"))
    if not verification.get("passed"):
        raise SystemExit("Discrete verification did not pass; optimization refused")
    spec = MeshSpec(inlet=2, bend=6, outlet=4, across=4)
    Re = 20000.
    data = dict(schema_version=1, generated_at=datetime.now(timezone.utc).isoformat(),
                status="running", Re=Re, mesh_spec=asdict(spec), limits={},
                designs=optimize.geometry_preview(spec), verification=verification, runs={},
                provenance=dict(host=socket.gethostname(), python=platform.python_version(),
                    jax=jax.__version__, numpy=np.__version__, scipy=scipy.__version__,
                    slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                    slurm_array_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
                    source_bundle="source.tar.gz"),
                limitations=["Coarse 12 x 4 diagnostic mesh; no turbulent physical validation",
                             "New Poiseuille benchmark, warmed timing study and report derivations remain pending"],
                assumptions=["Same solver, geometry, Re and shear limit as the published diagnostic study",
                             "Stokes uniformity limit is 1.02 times the initial value measured in this job",
                             "RANS uniformity limit is 0.33; feasibility and optimality are measured outcomes"])
    optimize.write_json(args.output, data)
    mesh = make_mesh(spec=spec)
    w = solver.solve_pde(mesh.nodes, mesh.elems, mesh.d_wall, Re, args.mode)
    baseline = {k: float(v) for k, v in evaluate(mesh, w, Re, args.mode).items()}
    threshold = 1.02*baseline["outlet_uniformity"] if args.mode == "stokes" else .33
    limits = Limits(epsilon_uniformity=threshold, tau_max=.2)
    data.update(limits=asdict(limits), measured_baseline=baseline)
    optimize.write_json(args.output, data)
    print(f"{args.mode}: baseline uniformity={baseline['outlet_uniformity']:.12g}, limit={threshold:.12g}", flush=True)

    original = optimize.DesignProblem.callback
    def checkpoint(problem, x):
        original(problem, x)
        optimize.write_json(args.output.with_suffix(".progress.json"),
                            dict(mode=args.mode, limits=asdict(limits), history=problem.history,
                                 status="running", slurm_job_id=os.environ.get("SLURM_JOB_ID")))
    optimize.DesignProblem.callback = checkpoint
    try:
        run = optimize.run_model(args.mode, Re, spec, limits, args.maxiter)
        data["runs"][args.mode] = run
        sharp = make_mesh(spec=spec, sharp=True)
        w_sharp = solver.solve_pde(sharp.nodes, sharp.elems, sharp.d_wall, Re, args.mode)
        from .export_3d import sweep
        run["sharp"] = dict(label="Sharp reference", mesh=sweep(sharp, w_sharp),
            metrics={k: float(v) for k, v in evaluate(sharp, w_sharp, Re, args.mode, limits).items()},
            diagnostics=solver.diagnostics(sharp.nodes, sharp.elems, sharp.d_wall, Re, args.mode))
        data["status"] = "completed" if run.get("status") == "converged" else "partial"
    except Exception as exc:
        data["status"] = "failed"
        data["runs"].setdefault(args.mode, {}).update(status="failed", error=str(exc)[-4000:])
        raise
    finally:
        optimize.write_json(args.output, data)
    print(f"Saved {args.output}: {data['status']}", flush=True)


if __name__ == "__main__":
    main()
