"""Independent exact Kovasznay Navier--Stokes benchmark, Re=40.

The laminar SA=0 limit tests nonlinear convective inertia, not turbulent
closure validation. Analytical velocity is prescribed on the full boundary,
with one exact pressure gauge. No manufactured volume forcing is inserted.
"""
import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

import jax
import jax.numpy as jnp
import numpy as np
from . import solver

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "https://www.cambridge.org/core/journals/mathematical-proceedings-of-the-cambridge-philosophical-society/article/abs/laminar-flow-behind-a-twodimensional-grid/03BC4D2F30B9593E721076C87F5CDFCD"


def exact(xy, Re=40.):
    lam = Re/2-np.sqrt(Re**2/4+4*np.pi**2)
    x, y = xy[..., 0], xy[..., 1]
    e = np.exp(lam*x)
    return np.stack((1-e*np.cos(2*np.pi*y), lam/(2*np.pi)*e*np.sin(2*np.pi*y),
                     .5*(1-e*e), np.zeros_like(x)), -1)


def benchmark():
    levels = []
    for n in (8, 16, 24):
        x, y = np.linspace(-.5, 1., n+1), np.linspace(-.5, .5, n+1)
        xy = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
        ids = np.arange(len(xy)).reshape(n+1, n+1)
        e = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), -1).reshape(-1, 4).astype(np.int32)
        _, inlet, outlet, walls = solver._boundary_data(xy, e)
        base = solver._operators(len(xy), e.tobytes(), tuple(inlet), tuple(outlet), tuple(walls), True)
        boundary = np.union1d(np.r_[inlet, outlet], walls)
        gauge = int(outlet[len(outlet)//2])
        target = jnp.asarray(exact(xy))
        def residual(w, nodes, distance, Re, convection, turbulence):
            r = base[0](w, nodes, distance, Re, convection, turbulence)
            r = r.at[boundary, :2].set(w[boundary, :2]-target[boundary, :2])
            return r.at[gauge, 2].set(w[gauge, 2]-target[gauge, 2])
        ops = (jax.jit(residual), base[1], base[2], base[3], base[4], None)
        distance = np.full(len(xy), .5)
        started = time.perf_counter()
        ws, _ = solver._newton(xy, distance, 40., 0., 0., e, ops, np.zeros((len(xy), 4)))
        w, info = solver._newton(xy, distance, 40., 1., 0., e, ops, ws)
        numerator, denominator = np.zeros(2), np.zeros(2)
        for N, dN in solver._GAUSS:
            N, dN = np.asarray(N), np.asarray(dN)
            point = np.einsum("i,eia->ea", N, xy[e])
            computed = np.einsum("i,eic->ec", N, w[e])
            target_value = exact(point)
            jac = np.einsum("eia,ib->eab", xy[e], dN)
            area = np.linalg.det(jac)
            numerator[0] += np.sum(area*np.sum((computed[:, :2]-target_value[:, :2])**2, axis=1))
            numerator[1] += np.sum(area*(computed[:, 2]-target_value[:, 2])**2)
            denominator[0] += np.sum(area*np.sum(target_value[:, :2]**2, axis=1))
            denominator[1] += np.sum(area*target_value[:, 2]**2)
        error = np.sqrt(numerator/denominator)
        residuals = np.asarray(info["residuals"])
        orders = [float(np.log(c/b)/np.log(b/a)) for a, b, c in zip(residuals[:-2], residuals[1:-1], residuals[2:])
                  if a > b > c > 1e-12 and b/a < .95]
        levels.append(dict(cells=n, velocity_relative_L2_error=float(error[0]), pressure_relative_L2_error=float(error[1]),
                           newton_residuals=info["residuals"], newton_orders=orders,
                           seconds=time.perf_counter()-started))
        print(f"Kovasznay {n}x{n}: velocity error={error[0]:.6g}; pressure error={error[1]:.6g}; orders={orders}", flush=True)
    passed = levels[-1]["velocity_relative_L2_error"] < .05 and levels[-1]["pressure_relative_L2_error"] < .10
    return dict(name="Kovasznay exact nonlinear Navier-Stokes flow", Re=40., levels=levels, passed=bool(passed),
                reference=REFERENCE, velocity_error_tolerance=.05, pressure_error_tolerance=.10,
                scope="Nonlinear inertia in the laminar SA=0 limit; not validation of a turbulent closure",
                boundary_conditions="Exact analytical velocity at every boundary node; one exact pressure gauge")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT/"assets/nonlinear-benchmark.json")
    args = p.parse_args()
    result = benchmark()
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
