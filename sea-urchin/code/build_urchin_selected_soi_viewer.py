"""Validate and export the user's entire single SOI and its linked 3D/2D map."""
from pathlib import Path
import base64
import gzip
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs
from flatten_urchin_selected_soi import SOI, OUT, ROOT
from build_urchin_poisson_viewer import balanced_colors
from build_urchin_conformal_atlas import simple_boundary
from try_urchin_spectral_chart import geometry
from urchin_soi_io import model


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    paths = [SOI/"soi_mesh.npz", SOI/"soi_nuclei.csv", SOI/"soi_selection.json"]
    hashes = {p.name:digest(p) for p in paths}
    original = np.load(paths[0])
    a = np.load(OUT/"selected_soi_conformal_mesh.npz")
    v, f, uv, b = a["vertices_um"], a["faces"], a["uv"], a["boundary_vertex_indices"]
    assert np.array_equal(v, original["vertices"]) and np.array_equal(f, original["faces"])
    table = pd.read_csv(paths[1], dtype={"nucleus_id":str}, float_precision="round_trip")
    assert len(table) == 2616 and table.nucleus_id.is_unique
    fi = table.soi_face_index.to_numpy(dtype=int)
    w = table[[f"barycentric_w{i}" for i in range(3)]].to_numpy()
    xyz = table[[f"{c}_um" for c in "xyz"]].to_numpy()
    projected = table[[f"projected_{c}_um" for c in "xyz"]].to_numpy()
    nuv = np.einsum("ni,nij->nj", w, uv[f[fi]])
    g = geometry(v, f, uv)
    assert (g["signed"] > 0).all() and simple_boundary(uv,b)
    assert np.abs(w.sum(1)-1).max() < 1e-12 and w.min() > -1e-12
    # Independently recover barycentric coordinates in 2D and return to 3D.
    t = uv[f[fi]]
    edge = np.stack([t[:,1]-t[:,0], t[:,2]-t[:,0]],axis=2)
    pair = np.linalg.solve(edge, nuv-t[:,0])
    recovered = np.c_[1-pair.sum(1),pair]
    recovered_xyz = np.einsum("ni,nij->nj", recovered, v[f[fi]])
    uv_roundtrip_error = float(np.linalg.norm(recovered_xyz-projected,axis=1).max())
    barycentric_error = float(np.abs(recovered-w).max())
    assert uv_roundtrip_error < 1e-8 and barycentric_error < 1e-9
    signed_polygon_area = abs(np.cross(uv[b],uv[np.roll(b,-1)]).sum())/2
    polygon_area_error = float(abs(g["signed"].sum()/2-signed_polygon_area)/signed_polygon_area)
    assert polygon_area_error < 1e-10
    assert g["area_metric_maximum_relative_error"] < 1e-8
    # Recheck ALL faces with an interior probe, including faces with no nuclei.
    probe = uv[f].mean(1)
    t_all = uv[f]
    edges_all = np.stack([t_all[:,1]-t_all[:,0],t_all[:,2]-t_all[:,0]],axis=2)
    pair_all = np.linalg.solve(edges_all,probe-t_all[:,0])
    w_all = np.c_[1-pair_all.sum(1),pair_all]
    all_face_error = float(np.linalg.norm(np.einsum("ni,nij->nj",w_all,v[f])-v[f].mean(1),axis=1).max())
    assert all_face_error < 1e-8
    table["soi_u"], table["soi_v"] = nuv.T
    table["soi_face_anisotropy"] = g["anisotropy"][fi]
    table["soi_area_scale_um2_per_uv2"] = g["area_scale"][fi]
    csv_path = OUT/"st11_SOI_001_nuclei_2d_3d.csv"
    table.to_csv(csv_path,index=False,float_format="%.17g")
    reloaded = pd.read_csv(csv_path,dtype={"nucleus_id":str},float_precision="round_trip")
    source_table = pd.read_csv(paths[1],dtype={"nucleus_id":str},float_precision="round_trip")
    assert reloaded.nucleus_id.tolist() == source_table.nucleus_id.tolist()
    assert np.array_equal(reloaded[[f"{c}_um" for c in "xyz"]].to_numpy(),xyz)
    assert np.array_equal(reloaded[[f"projected_{c}_um" for c in "xyz"]].to_numpy(),projected)
    metric = g["metric"]
    pd.DataFrame(dict(soi_face_index=np.arange(len(f)),mesh_face_index=a["source_face_indices"],
                      original_mesh_face_index=a["original_mesh_face_indices"],
                      g_uu_um2=metric[:,0,0],g_uv_um2=metric[:,0,1],g_vv_um2=metric[:,1,1],
                      area_3d_um2=g["area_3d"],area_uv=g["signed"]/2,
                      area_scale_um2_per_uv2=g["area_scale"],anisotropy=g["anisotropy"])).to_csv(
                          OUT/"st11_SOI_001_face_geometry.csv",index=False,float_format="%.17g")
    solver = json.loads((OUT/"selected_soi_solver.json").read_text())
    report = dict(status="passed",single_continuous_map=True,nucleus_count=len(table),
                  vertex_count=len(v),face_count=len(f),boundary_vertices=len(b),
                  flipped_faces=0,collapsed_faces=0,boundary_simple=True,
                  triangle_area_vs_boundary_area_relative_error=polygon_area_error,
                  maximum_nuclear_uv_to_xyz_roundtrip_error_um=uv_roundtrip_error,
                  maximum_nuclear_barycentric_roundtrip_error=barycentric_error,
                  maximum_all_face_probe_roundtrip_error_um=all_face_error,
                  area_metric_maximum_relative_error=g["area_metric_maximum_relative_error"],
                  source_geometry_unchanged=True,all_source_nuclei_retained=True,
                  selected_source_sha256=hashes,
                  anisotropy_percentiles_50_90_95_99_max=solver["anisotropy_percentiles_50_90_95_99_max"],
                  faces_with_anisotropy_gt2=int((g["anisotropy"]>2).sum()),
                  area_percent_with_anisotropy_gt2=float(100*g["area_3d"][g["anisotropy"]>2].sum()/g["area_3d"].sum()),
                  nuclei_on_faces_with_anisotropy_gt2=int((g["anisotropy"][fi]>2).sum()),
                  solver=solver,uv_units="dimensionless; use per-face metric or retained XYZ for physical measurements",
                  raw_image_pullback_performed=False)
    (OUT/"validation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    m = model()
    assert np.array_equal(v,m["v"][original["source_vertex_indices"]])
    outside = np.setdiff1d(np.arange(len(m["f"])),original["source_face_indices"])
    tri = v[f]
    facing = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]).sum(0)
    facing /= np.linalg.norm(facing)
    payload = dict(vertices=v.tolist(),faces=f.tolist(),uv=uv.tolist(),boundary=b.tolist(),
                   vertex_colors=balanced_colors(v,f),context_vertices=m["v"].tolist(),
                   context_faces=m["f"][outside].tolist(),context_colors=balanced_colors(m["v"],m["f"]),
                   ids=table.nucleus_id.tolist(),original_xyz=xyz.tolist(),projected_xyz=projected.tolist(),
                   nucleus_uv=nuv.tolist(),nucleus_faces=fi.tolist(),
                   projection_distance=table.projection_distance_um.tolist(),
                   anisotropy=g["anisotropy"].tolist(),facing=facing.tolist(),
                   percentiles=report["anisotropy_percentiles_50_90_95_99_max"],
                   csv=csv_path.read_text(encoding="utf-8"))
    voronoi_path=OUT/"st11_SOI_001_voronoi.json"
    if voronoi_path.exists():
        voronoi=json.loads(voronoi_path.read_text(encoding="utf-8"))
        assert voronoi["source_nucleus_ids"]==table.nucleus_id.tolist()
        voronoi_sites=np.asarray([c["site_uv"] for c in voronoi["cells"]])
        assert np.array_equal(voronoi_sites[np.asarray(voronoi["nucleus_site_ids"])-1],nuv)
        payload["voronoi"]=voronoi
    packed = base64.b64encode(gzip.compress(json.dumps(payload,separators=(",",":"),allow_nan=False).encode(),mtime=0)).decode()
    shell = (ROOT/"urchin_selected_soi_viewer.html").read_text(encoding="utf-8")
    runtime = (ROOT/"urchin_selected_soi_viewer.js").read_text(encoding="utf-8")
    target = OUT/"st11_SOI_001_flattened.html"
    target.write_text(shell.replace("__PLOTLY__",get_plotlyjs()).replace("__DATA__",packed).replace("__RUNTIME__",runtime),encoding="utf-8")
    desktop=Path(r"C:\Users\User\Desktop\Urchin_HTML")
    if desktop.exists():
        shutil.copyfile(target,desktop/"SOI_001_Flattened.html")
        assert digest(target)==digest(desktop/"SOI_001_Flattened.html")
    (OUT/"README.txt").write_text("""SOI_001 — one continuous 2D nuclear map of the user's saved selection

Open st11_SOI_001_flattened.html. All 2,616 selected nuclei and all 11,291
selected triangular faces are retained. The original 3D mesh is unchanged.
Click either view or search an ID to select the same nucleus in both views.
The original nucleus and its closest-surface projection are distinct data;
the mapping uses that retained projection, not a new segmentation.

Method: libigl 2.6.3 SLIM with CONFORMAL energy, 300 iterations, no fixed
vertices and no prescribed final boundary. A positive mean-value circle map
is used ONLY as a feasible initialization; the boundary is released during
optimization. A final similarity transformation sets dimensionless UV units.
This is an independently implemented conformal workflow with a flip-avoiding
refinement. It is not the exact 2015 ImSAnE software or 2023 Ricci flow.
The direct 2015-style spectral conformal solution had 19 folded faces (12
with inverse-area weighting); those diagnostic maps are NOT approved outputs.

Validation: no flipped/collapsed faces; simple boundary; one continuous map.
This is approximately conformal, not distortion-free. Anisotropy K=1 means
angle preserving. Median K=1.023, 95th percentile=1.138, maximum=16.579.
88 faces (0.636% of selected 3D area), containing 2 nuclear projections,
have K>2. They are retained, not hidden. The viewer's Color menu exposes K
and projection distance. These are independent quantities.

UV distances/areas are NOT micrometers. Use the per-face metric g or the
retained 3D coordinates for physical measurements; e.g. dL^2=duv^T g duv.
The metric is defined for the linear triangular surface, not unsampled
subcellular geometry. Mapping internal nuclei to the exterior is geometric
association and does not establish a biological surface-layer identity.

Files:
  st11_SOI_001_nuclei_2d_3d.csv — unchanged IDs, original/projected XYZ,
    barycentric weights, source face IDs; added soi_u/v and face geometry.
  st11_SOI_001_face_geometry.csv — per-face metric tensor, areas and stretch.
  selected_soi_conformal_mesh.npz — original XYZ, connectivity, UV and metric.
  validation.json — integrity, topology, round trips and distortion.
  selected_soi_solver.json — optimizer settings and iteration history.

All numerical mesh indices are zero-based. soi_face_index refers to the
selected local mesh; mesh_face_index refers to the full working mesh.
Source selection and projection data are unchanged. No raw fluorescence
image pullback, temporal registration or new biological classification.

References:
https://doi.org/10.1038/nmeth.3648
https://www.geometry.caltech.edu/pubs/MTAD08.pdf
https://igl.ethz.ch/projects/slim/
https://libigl.github.io/libigl-python-bindings/api/igl/
""",encoding="utf-8")
    assert all(digest(p)==hashes[p.name] for p in paths)
    print(json.dumps(dict(html=str(target),bytes=target.stat().st_size,
                          validation={k:v for k,v in report.items() if k != "solver"}),allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
