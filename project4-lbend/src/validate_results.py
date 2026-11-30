"""Check saved evidence coherence without running or importing the PDE solver."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def validate():
    path = ROOT / "assets/results.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    def finite(value):
        if isinstance(value, float):
            assert math.isfinite(value), "Non-finite numerical evidence"
        elif isinstance(value, dict):
            for item in value.values():
                finite(item)
        elif isinstance(value, list):
            for item in value:
                finite(item)

    finite(data)
    meshes = 0
    for mode, run in data["runs"].items():
        records = [run.get(key) for key in ("initial", "final", "sharp")]
        records += run.get("history", [])
        for record in filter(None, records):
            if "x" in record:
                assert len(record["x"]) == 20, (mode, "design size")
            mesh = record.get("mesh")
            if not mesh:
                continue
            n = len(mesh["positions"])
            assert n > 0 and all(len(point) == 3 for point in mesh["positions"])
            assert all(isinstance(i, int) and 0 <= i < n for i in mesh["indices"])
            assert len(mesh["indices"]) % 3 == 0
            assert len(mesh["axial_station"]) == len(mesh["diameter"]) == n
            fields = mesh.get("fields") or {}
            assert all(len(field) == n for field in fields.values())
            if record.get("metrics"):
                assert set(fields) >= {"velocity", "pressure", "total_pressure"}
            meshes += 1
        if run.get("status") == "converged":
            final = run["final"]
            assert run["optimizer_success"] and run["constraint_feasible"]
            assert final["geometry"]["valid"] and final["diagnostics"]["converged"]
            assert min(final["x"]) >= -.25 - 1e-8 and max(final["x"]) <= .35 + 1e-8
            assert max(final["metrics"]["g1"], final["metrics"]["g2"]) <= 1e-5
            assert final["diagnostics"]["final_residual"] <= final["diagnostics"]["tolerance"]
    verification = data["verification"]
    assert verification == json.loads((ROOT / "assets/verification.json").read_text(encoding="utf-8"))
    for mode, cost in verification.get("timings", {}).items():
        if "error" in cost:
            continue
        total = cost["t_forward_sec"] + cost["t_adjoint_3_responses_sec"]
        assert total > 0 and cost["t_fd_20vars_sec"] > 0
        assert math.isclose(cost["speedup_ratio"], cost["t_fd_20vars_sec"] / total, rel_tol=1e-12)
        assert cost["fd_forward_solves"] == 40
        assert len(cost["full_gradient_relative_errors"]) == 3
    return dict(meshes_checked=meshes, results_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    print("PASS saved evidence coherence:", validate())
