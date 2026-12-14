"""Reproducible screened-Poisson trial on the manually curated st11 nuclear cloud."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/st11_405_full_3d/surface_poisson_trial"
SOURCE = ROOT / "results/st11_405_full_3d/filtered_contours_rechecked/z421-425_excluded_trial/manually_curated/st11_405_manually_curated_centroids.csv"
EXECUTABLE = ROOT / "tools/poisson_recon_v18_76/PoissonRecon.exe"
sys.path.insert(0, str(ROOT / "pointcloud_surface_generators/alpha"))
from generate_surface import tetrahedron_geometry, component_labels, OPPOSITE_FACES, outer_surface


def all_component_envelope(points, triangulation, radius_values, cutoff):
    """Retain all occupied components when proposing surface samples, including sparse arms."""
    tetrahedra, neighbors = triangulation.simplices, triangulation.neighbors
    occupied = radius_values <= cutoff
    empty = ~occupied
    labels = component_labels(empty, neighbors)
    hull_empty = empty & (neighbors < 0).any(axis=1)
    exterior = empty & np.isin(labels, labels[hull_empty])
    inside = ~exterior
    cell, opposite = np.where(inside[:, None] & ((neighbors < 0) | exterior[neighbors]))
    faces = tetrahedra[cell[:, None], OPPOSITE_FACES[opposite]].copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    toward_inside = points[tetrahedra[cell, opposite]] - a
    flip = np.einsum("ij,ij->i", np.cross(b-a, c-a), toward_inside) > 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    covered = np.unique(tetrahedra[inside])
    boundary = np.unique(faces)
    uncovered = np.setdiff1d(np.arange(len(points)), covered)
    return faces, boundary, uncovered


def propose_normals(points, triangulation, radii, seed_radius=30, neighbors=16):
    faces, boundary, uncovered = all_component_envelope(points, triangulation, radii, seed_radius)
    selected = np.union1d(boundary, uncovered)
    reference = np.zeros_like(points)
    a, b, c = points[faces].transpose(1, 0, 2)
    triangle_normals = np.cross(b-a, c-a)
    for corner in faces.T:
        np.add.at(reference, corner, triangle_normals)
    lengths = np.linalg.norm(reference, axis=1)
    good = np.flatnonzero(lengths > 1e-10)
    missing = np.flatnonzero(lengths <= 1e-10)
    if len(missing):
        nearest = cKDTree(points[good]).query(points[missing])[1]
        reference[missing] = reference[good[nearest]]
    reference /= np.maximum(np.linalg.norm(reference, axis=1, keepdims=True), 1e-30)
    local = points[selected][cKDTree(points[selected]).query(points[selected], k=neighbors)[1]]
    centered = local - local.mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", centered, centered) / neighbors
    values, vectors = np.linalg.eigh(covariance)
    normals = vectors[:, :, 0]
    agreement = np.einsum("ij,ij->i", normals, reference[selected])
    normals[agreement < 0] *= -1
    return selected, normals, dict(
        seed_alpha_radius_um=seed_radius, local_pca_neighbors=neighbors,
        surface_candidate_count=len(selected), boundary_count=len(boundary),
        uncovered_points_retained=len(uncovered),
        absolute_orientation_agreement_percentiles=np.percentile(np.abs(agreement), [5, 50, 95]).tolist(),
        smallest_to_middle_covariance_ratio_percentiles=np.percentile(values[:, 0]/np.maximum(values[:, 1], 1e-20), [5,50,95]).tolist(),
        note="Alpha is used only to propose exterior samples and reference normal orientation. All components and all uncovered points participate; no coordinate is moved.",
    )


def read_ascii_ply(path):
    with path.open("r", encoding="utf-8") as stream:
        header = []
        while True:
            line = stream.readline().strip(); header.append(line)
            if line == "end_header": break
        assert "format ascii 1.0" in header
        counts = {line.split()[1]: int(line.split()[2]) for line in header if line.startswith("element ")}
        vertices = np.array([[float(x) for x in stream.readline().split()[:3]] for _ in range(counts["vertex"])])
        faces = []
        for _ in range(counts["face"]):
            record = [int(x) for x in stream.readline().split()]
            assert record[0] == 3
            faces.append(record[1:4])
        return vertices, np.asarray(faces, dtype=np.int32)


def write_mesh(path, vertices, faces):
    with path.open("wb") as stream:
        stream.write(("ply\nformat binary_little_endian 1.0\ncomment XYZ in micrometers\n"
            f"element vertex {len(vertices)}\nproperty double x\nproperty double y\nproperty double z\n"
            f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        np.asarray(vertices, dtype="<f8").tofile(stream)
        records = np.empty(len(faces), dtype=[("count", "u1"), ("indices", "<i4", (3,))])
        records["count"] = 3; records["indices"] = faces; records.tofile(stream)


def analyze_mesh(vertices, faces):
    directed = faces[:, [[0,1], [1,2], [2,0]]].reshape(-1,2)
    edges, incidence = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    a,b = edges.T
    adjacency = coo_matrix((np.ones(len(a)*2), (np.r_[a,b], np.r_[b,a])), shape=(len(vertices),len(vertices))).tocsr()
    _, labels = connected_components(adjacency, directed=False)
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]), axis=1)/2
    component_area = np.bincount(labels[faces[:,0]], weights=area)
    component_faces = np.bincount(labels[faces[:,0]])
    used = np.unique(faces)
    component_count = np.count_nonzero(component_faces)
    euler = len(used)-len(edges)+len(faces)
    volume = np.einsum("ij,ij->i", tri[:,0], np.cross(tri[:,1],tri[:,2])).sum()/6
    stats = dict(vertices=len(used),faces=len(faces),components=int(component_count),
        boundary_edges=int(np.count_nonzero(incidence==1)),nonmanifold_edges=int(np.count_nonzero(incidence>2)),
        euler_characteristic=int(euler),
        total_genus_if_closed_orientable=float((2*component_count-euler)/2),
        volume_um3=float(abs(volume)),area_um2=float(area.sum()),
        component_area_um2=sorted(component_area[component_area>0].tolist(),reverse=True))
    main = component_area.argmax()
    keep = labels[faces[:,0]] == main
    old, local = np.unique(faces[keep], return_inverse=True)
    return stats, vertices[old], local.reshape(-1,3)


def point_mesh_distance(query, vertices, faces):
    """Exact candidate pruning using triangle bounding spheres, then plane/edge distances."""
    tri = vertices[faces]
    center = tri.mean(1)
    maximum_radius = np.linalg.norm(tri-center[:,None,:],axis=2).max()
    upper = cKDTree(vertices).query(query)[0]
    tree = cKDTree(center)
    result = np.empty(len(query))
    for index, p in enumerate(query):
        candidates = tree.query_ball_point(p, upper[index]+maximum_radius+1e-9)
        a,b,c = tri[candidates].transpose(1,0,2)
        ab,ac,ap = b-a,c-a,p-a
        n = np.cross(ab,ac); nn = np.einsum("ij,ij->i",n,n)
        plane = np.einsum("ij,ij->i",ap,n)/np.maximum(nn,1e-30)
        projected = p-plane[:,None]*n
        v = projected-a
        d00 = np.einsum("ij,ij->i",ab,ab); d01 = np.einsum("ij,ij->i",ab,ac)
        d11 = np.einsum("ij,ij->i",ac,ac); d20 = np.einsum("ij,ij->i",v,ab); d21 = np.einsum("ij,ij->i",v,ac)
        determinant = d00*d11-d01*d01
        u = (d11*d20-d01*d21)/np.maximum(determinant,1e-30)
        w = (d00*d21-d01*d20)/np.maximum(determinant,1e-30)
        inside = (u>=0)&(w>=0)&(u+w<=1)&(determinant>1e-25)
        distances = np.where(inside,plane*plane*nn,np.inf)
        for start,end in [(a,b),(b,c),(c,a)]:
            edge=end-start
            t=np.clip(np.einsum("ij,ij->i",p-start,edge)/np.maximum(np.einsum("ij,ij->i",edge,edge),1e-30),0,1)
            delta=p-(start+t[:,None]*edge)
            distances=np.minimum(distances,np.einsum("ij,ij->i",delta,delta))
        result[index]=np.sqrt(distances.min())
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    table = pd.read_csv(SOURCE); points = table[["x_um","y_um","z_um"]].to_numpy()
    original_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    triangulation,volumes,radii = tetrahedron_geometry(points)
    selected,normals,normal_stats = propose_normals(points,triangulation,radii)
    samples = np.column_stack([points[selected],normals])
    sample_path=OUT/"oriented_surface_samples.bnpts"; samples.astype("<f4").tofile(sample_path)
    sample_table=table.iloc[selected].copy()
    sample_table["source_index"]=selected
    sample_table[["nx","ny","nz"]]=normals
    sample_table.to_csv(OUT/"oriented_surface_samples.csv",index=False)
    table.to_csv(OUT/"all_nuclear_centroids.csv",index=False)
    print("NORMALS",json.dumps(normal_stats),flush=True)
    report=dict(input_csv=str(SOURCE),input_sha256=original_hash,point_count=len(points),
        solver_version="18.76",solver_sha256=hashlib.sha256(EXECUTABLE.read_bytes()).hexdigest(),
        solver_source="https://www.cs.jhu.edu/~misha/Code/PoissonRecon/Version18.76/",normal_estimation=normal_stats,models=[])
    configurations=[("poisson_balanced",7,4,2.0),("poisson_detailed",8,8,1.5)]
    env=os.environ.copy();env["OMP_NUM_THREADS"]="4"
    for name,depth,weight,samples_per_node in configurations:
        raw_path=OUT/f"{name}_raw.ply"
        cmd=[str(EXECUTABLE),"--in",str(sample_path),"--out",str(raw_path),"--depth",str(depth),
            "--pointWeight",str(weight),"--samplesPerNode",str(samples_per_node),"--scale","1.3",
            "--bType","2","--maxMemory","1","--ascii","--performance"]
        start=time.monotonic()
        run=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",env=env,timeout=240)
        (OUT/f"{name}_solver.log").write_text(run.stdout+run.stderr,encoding="utf-8")
        print("SOLVER",name,"exit",run.returncode,"seconds",round(time.monotonic()-start,2),flush=True)
        if run.returncode or not raw_path.exists():raise RuntimeError(run.stdout+run.stderr)
        vertices,faces=read_ascii_ply(raw_path)
        raw_stats,vertices,faces=analyze_mesh(vertices,faces)
        stats,_,_=analyze_mesh(vertices,faces)
        if stats["volume_um3"] and np.einsum("ij,ij->i",vertices[faces[:,0]],np.cross(vertices[faces[:,1]],vertices[faces[:,2]])).sum()<0:
            faces=faces[:,[0,2,1]]
        distances=point_mesh_distance(points,vertices,faces)
        stats.update(name=name,depth=depth,point_weight=weight,samples_per_node=samples_per_node,
            raw_mesh=raw_stats,selected_sample_distance_um_percentiles=np.percentile(distances[selected],[50,90,95,99,100]).tolist(),
            all_nuclei_distance_um_percentiles=np.percentile(distances,[50,90,95,99,100]).tolist(),
            convex_hull_volume_fraction=stats["volume_um3"]/ConvexHull(vertices).volume,
            command=cmd,normal_input="oriented_surface_samples.csv")
        write_mesh(OUT/f"{name}.ply",vertices,faces)
        np.savez_compressed(OUT/f"{name}.npz",vertices=vertices,faces=faces)
        pd.DataFrame(dict(nucleus_id=table.nucleus_id,source_index=np.arange(len(points)),surface_sample=np.isin(np.arange(len(points)),selected),distance_um=distances)).to_csv(OUT/f"{name}_point_distances.csv",index=False)
        report["models"].append(stats)
        print("MESH",json.dumps(stats),flush=True)
        (OUT/"reconstruction_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    for radius in [30,45]:
        f,s=outer_surface(points,triangulation,volumes,radii,radius)
        original,local=np.unique(f,return_inverse=True)
        np.savez_compressed(OUT/f"alpha{radius}_baseline.npz",vertices=points[original],faces=local.reshape(-1,3))
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==original_hash
    print("FINISHED",OUT,flush=True)


if __name__=="__main__":main()
