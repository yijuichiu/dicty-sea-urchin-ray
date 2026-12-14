"""Paper-aligned spectral conformal trial on unchanged approved surface patches.

Mullen et al., CGF 2008, equations (5)-(6): H z = lambda B z,
with boundary-only mass B and boundary-mean-zero constraints. A complex
Hermitian representation is equivalent to the real two-coordinate system.
Interior variables are eliminated exactly by a Schur complement; no vertices
are pinned and no boundary shape is prescribed. Optional inverse-triangle-area
weighting implements section 4.1 of that paper, and is labeled explicitly.

This is an independent numerical implementation of the parameterization used
by the arbitrary-surface branch of Heemskerk & Streichan 2015, not ImSAnE itself.
It does not implement Ricci flow or image-volume pullbacks.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os

# Keep dense boundary eigenproblems from oversubscribing the desktop CPU.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/st11_405_full_3d/surface_poisson_trial/nuclei_projection_atlas"
OUT = SOURCE.parent / "spectral_conformal_trial"


def conformal_matrix(vertices, faces, inverse_area=False):
    """H=L+iK: 1/2 z*H z is Dirichlet energy minus oriented UV area."""
    p = vertices[faces]
    double_area = np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)
    assert np.all(double_area > 0)
    # A common multiplier leaves the eigenvectors unchanged; median scaling
    # avoids unnecessary magnification of inverse-area coefficients.
    weight = np.median(double_area)/double_area if inverse_area else np.ones(len(faces))
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j, q = faces[:, k], faces[:, (k+1) % 3], faces[:, (k+2) % 3]
        a, b = vertices[i]-vertices[q], vertices[j]-vertices[q]
        cot = np.einsum("ij,ij->i", a, b)/double_area
        w = 0.5*cot*weight
        rows.extend([i, j, i, j]); cols.extend([i, j, j, i]); vals.extend([w, w, -w, -w])
        # Each positively oriented triangle contributes its oriented area;
        # unweighted internal edges cancel automatically.
        rows.extend([i, j]); cols.extend([j, i]); vals.extend([0.5j*weight, -0.5j*weight])
    h = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(len(vertices), len(vertices)), dtype=complex).tocsc()
    assert np.max(np.abs((h-h.conj().T).data), initial=0) < 1e-9
    return h


def spectral_conformal(vertices, faces, boundary, inverse_area=False):
    h = conformal_matrix(vertices, faces, inverse_area)
    boundary = np.asarray(boundary)
    interior = np.setdiff1d(np.arange(len(vertices)), boundary)
    # H_II is nonsingular on a connected disk with nonempty boundary.
    hib = h[interior][:, boundary].toarray()
    harmonic_extension = splu(h[interior][:, interior]).solve(-hib)
    schur = h[boundary][:, boundary].toarray() + h[boundary][:, interior] @ harmonic_extension
    schur = (schur+schur.conj().T)/2
    # Orthonormal basis perpendicular to the constant boundary vector.
    n = len(boundary)
    a = np.ones(n)/np.sqrt(n); a[0] += 1; a /= np.linalg.norm(a)
    basis = (np.eye(n)-2*np.outer(a, a))[:, 1:]
    reduced = basis.T @ schur @ basis
    values, vectors = eigh(reduced, subset_by_index=[0, min(4, n-2)])
    z = np.empty(len(vertices), dtype=complex)
    z[boundary] = basis @ vectors[:, 0]
    z[interior] = harmonic_extension @ z[boundary]
    mass_z = np.zeros_like(z); mass_z[boundary] = z[boundary]
    residual = h @ z-values[0]*mass_z
    relative_residual = np.linalg.norm(residual)/max(np.linalg.norm(h.data)*np.linalg.norm(z), 1e-30)
    # Rotation and a common scale only; these do not change conformality.
    anchor = np.argmax(np.abs(z[boundary])); z *= np.exp(-1j*np.angle(z[boundary[anchor]]))
    z /= np.max(np.abs(z))
    uv = np.c_[z.real, z.imag]
    return uv, dict(eigenvalues=values.tolist(), relative_eigen_residual=float(relative_residual),
                    boundary_coordinate_mean_norm=float(np.linalg.norm(uv[boundary].mean(0))),
                    inverse_triangle_area_weighting=bool(inverse_area), pinned_vertices=0,
                    prescribed_boundary_shape=False, solver="complex Hermitian Schur reduction of SCP equations 5-6")


def geometry(vertices, faces, uv):
    p = vertices[faces]; t = uv[faces]
    e1, e2 = t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]
    signed = e1[:, 0]*e2[:, 1]-e1[:, 1]*e2[:, 0]
    spatial = np.stack([p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]], axis=2)
    planar = np.stack([e1, e2], axis=2)
    jacobian = spatial @ np.linalg.inv(planar)
    metric = np.einsum("nki,nkj->nij", jacobian, jacobian)
    # SVD is stable even for narrow triangles near a patch boundary.
    stretch = np.linalg.svd(jacobian, compute_uv=False)
    k = stretch[:, 0]/stretch[:, 1]
    area3 = np.linalg.norm(np.cross(spatial[:, :, 0], spatial[:, :, 1]), axis=1)/2
    area_scale = stretch[:, 0]*stretch[:, 1]
    area_error = np.max(np.abs(np.abs(signed)/2*area_scale-area3)/area3)
    # Exact bound for the largest angle change under each affine triangle map.
    angle_bound_deg = np.degrees(2*np.arcsin(np.clip((k-1)/(k+1), 0, 1)))
    return dict(signed=signed, metric=metric, anisotropy=k, area_3d=area3,
                area_scale=area_scale, angle_bound_deg=angle_bound_deg,
                area_metric_maximum_relative_error=float(area_error))


def boundary_intersections(uv, boundary):
    p = uv[boundary]; q = np.roll(p, -1, axis=0)
    pairs = []
    def orient(a, b, c):
        u, v = b-a, c-a
        return u[0]*v[1]-u[1]*v[0]
    for i in range(len(p)):
        for j in range(i+2, len(p)):
            if i == 0 and j == len(p)-1:
                continue
            if np.any(np.maximum(p[i], q[i]) < np.minimum(p[j], q[j])) or np.any(np.maximum(p[j], q[j]) < np.minimum(p[i], q[i])):
                continue
            if orient(p[i], q[i], p[j])*orient(p[i], q[i], q[j]) < 0 and orient(p[j], q[j], p[i])*orient(p[j], q[j], q[i]) < 0:
                pairs.append([i, j])
    return pairs


def run_chart(data, index, inverse_area):
    chart = data["charts"][index]
    vertices = np.asarray(data["mesh_vertices"])[chart["vertex_indices"]]
    faces = np.asarray(chart["triangles"])
    boundary = np.searchsorted(chart["vertex_indices"], chart["boundary_vertex_indices"])
    uv, solver = spectral_conformal(vertices, faces, boundary, inverse_area)
    new = geometry(vertices, faces, uv)
    old = geometry(vertices, faces, np.asarray(chart["uv"]))
    rows = np.asarray(chart["nucleus_indices"])
    global_to_local = np.full(len(data["mesh_faces"]), -1, dtype=int)
    global_to_local[chart["face_indices"]] = np.arange(len(faces))
    local_faces = global_to_local[np.asarray(data["face_index"])[rows]]
    bary = np.asarray(data["barycentric"])[rows]
    nucleus_uv = np.einsum("ni,nij->nj", bary, uv[faces[local_faces]])
    u0 = uv[faces[local_faces, 0]]
    planar = np.stack([uv[faces[local_faces, 1]]-u0, uv[faces[local_faces, 2]]-u0], axis=2)
    recovered = np.linalg.solve(planar, (nucleus_uv-u0)[:, :, None])[:, :, 0]
    recovered_bary = np.c_[1-recovered.sum(1), recovered]
    xyz = np.einsum("ni,nij->nj", recovered_bary, vertices[faces[local_faces]])
    roundtrip = float(np.max(np.linalg.norm(xyz-np.asarray(data["projected_xyz"])[rows], axis=1)))
    crossings = boundary_intersections(uv, boundary)
    stats = dict(chart_id=index+1, nuclei=len(rows), faces=len(faces), vertices=len(vertices),
                 flipped_faces=int(np.count_nonzero(new["signed"] < 0)),
                 collapsed_faces=int(np.count_nonzero(np.abs(new["signed"]) < 1e-18)),
                 boundary_proper_intersections=len(crossings),
                 uv_to_projected_xyz_maximum_error_um=roundtrip,
                 original_geometry_unchanged=True, original_nucleus_coordinates_unchanged=True,
                 solver=solver)
    for name, g in [("spectral", new), ("fixed_circle_mean_value", old)]:
        stats[name] = dict(anisotropy_percentiles_50_90_95_99_max=np.percentile(g["anisotropy"], [50, 90, 95, 99, 100]).tolist(),
                           area_weighted_mean_anisotropy=float(np.average(g["anisotropy"], weights=g["area_3d"])),
                           angle_error_bound_percentiles_deg=np.percentile(g["angle_bound_deg"], [50, 90, 95, 99, 100]).tolist(),
                           area_metric_maximum_relative_error=g["area_metric_maximum_relative_error"])
    valid = not (stats["flipped_faces"] or stats["collapsed_faces"] or crossings) and roundtrip < 1e-6
    stats["passed_geometric_validation"] = valid
    suffix = "inverse_area" if inverse_area else "unweighted"
    stem = f"chart_{index+1:02d}_{suffix}"
    np.savez_compressed(OUT / f"{stem}.npz", vertex_indices=chart["vertex_indices"], faces=faces,
                        face_indices=chart["face_indices"], uv=uv, old_uv=chart["uv"],
                        boundary=boundary, nucleus_indices=rows, nucleus_uv=nucleus_uv,
                        metric=new["metric"], anisotropy=new["anisotropy"],
                        area_scale=new["area_scale"], area_3d=new["area_3d"])
    (OUT / f"{stem}_validation.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(json.dumps(stats, allow_nan=False), flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", type=int, default=7)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--inverse-area", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads((SOURCE / "surface_atlas.json").read_text())
    indices = range(len(data["charts"])) if args.all else [args.chart-1]
    for index in indices:
        run_chart(data, index, args.inverse_area)


if __name__ == "__main__":
    main()
