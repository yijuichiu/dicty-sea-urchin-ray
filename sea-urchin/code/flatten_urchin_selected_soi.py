"""Flatten the saved user SOI with a free-boundary, flip-avoiding conformal map.

The linear spectral solution is retained as a diagnostic only when it folds.
SLIM starts from a positive mean-value map; no selected face or nucleus is cut.
"""
from pathlib import Path
import sys
import json
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor" / "libigl"))
import igl
from build_urchin_nuclei_atlas import flatten_patch
from build_urchin_conformal_atlas import simple_boundary
from try_urchin_spectral_chart import geometry

SOI = ROOT / "results/st11_405_full_3d/surface_poisson_trial/soi_selection/selections/SOI_001"
OUT = SOI / "flattening"


def solve(max_iterations=300):
    a = np.load(SOI / "soi_mesh.npz")
    v, f, boundary = a["vertices"], a["faces"], a["boundary_vertex_indices"]
    _, local, uv, *_ = flatten_patch(v, f, np.arange(len(f)), boundary)
    assert np.array_equal(local, f)
    start = geometry(v, f, uv)
    # The 3D unit change is only a solver conditioning operation.
    scale = np.sqrt(start["area_3d"].sum() / (start["signed"].sum()/2))
    state = igl.slim_precompute(v / scale, f.astype(np.int32), uv,
                               igl.MappingEnergyType.CONFORMAL,
                               np.empty(0, dtype=np.int32), np.empty((0, 2)), 0.)
    history = []
    previous_energy = np.inf
    t0 = time.monotonic()
    for iteration in range(10, max_iterations + 1, 10):
        uv = np.asarray(igl.slim_solve(state, 10))
        g = geometry(v, f, uv)
        assert np.isfinite(uv).all() and (g["signed"] > 0).all()
        k = g["anisotropy"]
        energy = float(np.average((k + 1/k)/2, weights=g["area_3d"]))
        row = dict(iteration=iteration, area_weighted_conformal_energy=energy,
                   anisotropy_percentiles_50_90_95_99_max=np.percentile(k,[50,90,95,99,100]).tolist(),
                   min_signed_uv_double_area=float(g["signed"].min()),
                   seconds=round(time.monotonic()-t0, 2))
        history.append(row)
        print(json.dumps(row), flush=True)
        np.savez_compressed(OUT / "slim_checkpoint.npz", uv=uv)
        if iteration >= 50 and abs(previous_energy-energy) < 1e-8:
            break
        previous_energy = energy
    # Fix the arbitrary similarity gauge without changing shape or angles.
    uv -= uv[boundary].mean(axis=0)
    uv /= np.linalg.norm(uv, axis=1).max()
    g = geometry(v, f, uv)
    is_simple = bool(simple_boundary(uv, boundary))
    assert is_simple, "The optimized boundary is not simple"
    assert (g["signed"] > 0).all()
    np.savez_compressed(OUT / "selected_soi_conformal_mesh.npz",
                        vertices_um=v, faces=f, uv=uv, boundary_vertex_indices=boundary,
                        source_vertex_indices=a["source_vertex_indices"],
                        source_face_indices=a["source_face_indices"],
                        original_mesh_face_indices=a["original_mesh_face_indices"],
                        metric=g["metric"], area_3d_um2=g["area_3d"],
                        area_uv=g["signed"]/2, area_scale=g["area_scale"],
                        anisotropy=g["anisotropy"])
    report = dict(method="libigl 2.6.3 SLIM, CONFORMAL energy, free boundary, no pins",
                  initialization="Positive mean-value coordinates with an arc-length circle boundary; circle released in optimization",
                  spectral_diagnostic="Unweighted SCP has 19 folded faces, inverse-area SCP has 12; neither is delivered",
                  iterations=history[-1]["iteration"], vertex_count=len(v), face_count=len(f),
                  flipped_faces=int((g["signed"] < 0).sum()), collapsed_faces=int((g["signed"] == 0).sum()),
                  boundary_simple=is_simple, boundary_fixed=False, pinned_vertex_count=0,
                  anisotropy_percentiles_50_90_95_99_max=np.percentile(g["anisotropy"],[50,90,95,99,100]).tolist(),
                  area_weighted_conformal_energy=history[-1]["area_weighted_conformal_energy"],
                  history=history)
    (OUT / "selected_soi_solver.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("COMPLETE", json.dumps({k:x for k,x in report.items() if k != "history"}), flush=True)
    return report


if __name__ == "__main__":
    solve()
