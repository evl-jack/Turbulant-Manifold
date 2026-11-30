"""Remeasure full reduced-gradient costs without rerunning optimization."""
from pathlib import Path
import sys
import json
import os

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .full_study import measured_cost, ladder, ROOT
from .geometry import MeshSpec
from .functionals import Limits
from .optimize import write_json


def main():
    path = ROOT/"assets/results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    spec = MeshSpec(**data["mesh_spec"])
    data["verification"].setdefault("previous_core_only_cost_measurements", json.loads(json.dumps(data["verification"]["timings"])))
    for mode in ("stokes", "rans"):
        limits = Limits(**data["limits"]["by_mode"][mode])
        data["verification"]["timings"][mode] = measured_cost(mode, spec, limits, data["Re"])
        write_json(path, data)
    data["provenance"]["full_gradient_timing_job"] = os.environ.get("SLURM_JOB_ID")
    ladder(data)
    write_json(path, data)
    write_json(ROOT/"assets/verification.json", data["verification"])


if __name__ == "__main__":
    main()
