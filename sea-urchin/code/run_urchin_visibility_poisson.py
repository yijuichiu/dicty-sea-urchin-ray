"""Exterior sample proposals from multiview hidden-point removal, then screened Poisson."""
import hashlib
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, cKDTree

import run_urchin_screened_poisson as common


def exterior_samples(points, factor, views=96, k=24):
    center=(points.min(0)+points.max(0))/2
    scale=np.linalg.norm(points.max(0)-points.min(0))
    index=np.arange(views); z=1-2*(index+.5)/views; angle=index*np.pi*(3-np.sqrt(5))
    directions=np.c_[np.sqrt(1-z*z)*np.cos(angle),np.sqrt(1-z*z)*np.sin(angle),z]
    votes=np.zeros(len(points),dtype=int); reference=np.zeros_like(points)
    for direction in directions:
        camera=center+direction*scale*2
        q=points-camera; length=np.linalg.norm(q,axis=1)
        flipped=q*(2*length.max()*factor/length-1)[:,None]
        hull=ConvexHull(np.vstack([flipped,np.zeros(3)]))
        visible=hull.vertices[hull.vertices<len(points)]
        votes[visible]+=1
        reference[visible]+=-q[visible]/length[visible,None]
    selected=np.flatnonzero(votes>0)
    local=points[selected][cKDTree(points[selected]).query(points[selected],k=k)[1]]
    centered=local-local.mean(1,keepdims=True)
    values,vectors=np.linalg.eigh(np.einsum("nki,nkj->nij",centered,centered))
    normals=vectors[:,:,0]
    agreement=np.einsum("ij,ij->i",normals,reference[selected])
    normals[agreement<0]*=-1
    normalized_agreement=np.abs(agreement)/np.maximum(np.linalg.norm(reference[selected],axis=1),1e-20)
    return selected,normals,votes,dict(
        method="multiview_hidden_point_removal_then_local_PCA",sphere_radius_factor=factor,
        views=views,camera_distance_in_bbox_diagonals=2,local_pca_neighbors=k,surface_candidate_count=len(selected),
        orientation_agreement_percentiles=np.percentile(normalized_agreement,[5,50,95]).tolist(),
        visibility_source="https://www.weizmann.ac.il/math/ronen/sites/math.ronen/files/uploads/katz_tal_basri_-_direct_visibility_of_point_sets.pdf")


def main():
    out=common.OUT;out.mkdir(parents=True,exist_ok=True)
    table=pd.read_csv(common.SOURCE);points=table[["x_um","y_um","z_um"]].to_numpy()
    original_hash=hashlib.sha256(common.SOURCE.read_bytes()).hexdigest()
    report=dict(input_csv=str(common.SOURCE),input_sha256=original_hash,point_count=len(points),
        solver_version="18.76",solver_source="https://www.cs.jhu.edu/~misha/Code/PoissonRecon/Version18.76/",
        solver_sha256=hashlib.sha256(common.EXECUTABLE.read_bytes()).hexdigest(),models=[])
    env=os.environ.copy();env["OMP_NUM_THREADS"]="4"
    for factor,k in [(10,24),(30,24),(100,24),(60,24),(100,48)]:
        name=f"poisson_visibility{factor}" + (f"_k{k}" if (factor,k) in [(60,24),(100,48)] else "")
        selected,normals,votes,normal_stats=exterior_samples(points,factor,k=k)
        print("SAMPLES",name,len(selected),flush=True)
        samples=out/f"{name}_samples.bnpts";np.column_stack([points[selected],normals]).astype("<f4").tofile(samples)
        mapping=table.iloc[selected].copy();mapping["source_index"]=selected;mapping[["nx","ny","nz"]]=normals;mapping["visible_views"]=votes[selected]
        mapping.to_csv(out/f"{name}_samples.csv",index=False)
        raw=out/f"{name}_raw.ply"
        cmd=[str(common.EXECUTABLE),"--in",str(samples),"--out",str(raw),"--depth","8","--pointWeight","4",
            "--samplesPerNode","1.5","--scale","1.3","--bType","2","--maxMemory","1","--ascii","--performance"]
        t=time.monotonic();run=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",env=env,timeout=240)
        (out/f"{name}_solver.log").write_text(run.stdout+run.stderr,encoding="utf-8")
        if run.returncode:raise RuntimeError(run.stdout+run.stderr)
        vertices,faces=common.read_ascii_ply(raw)
        raw_stats,vertices,faces=common.analyze_mesh(vertices,faces)
        stats,_,_=common.analyze_mesh(vertices,faces)
        distances=common.point_mesh_distance(points,vertices,faces)
        stats.update(name=name,normal_estimation=normal_stats,raw_mesh=raw_stats,
            depth=8,point_weight=4,samples_per_node=1.5,command=cmd,
            selected_sample_distance_um_percentiles=np.percentile(distances[selected],[50,90,95,99,100]).tolist(),
            all_nuclei_distance_um_percentiles=np.percentile(distances,[50,90,95,99,100]).tolist(),
            convex_hull_volume_fraction=stats["volume_um3"]/ConvexHull(vertices).volume,
            main_component_area_fraction=stats["area_um2"]/raw_stats["area_um2"])
        common.write_mesh(out/f"{name}.ply",vertices,faces)
        np.savez_compressed(out/f"{name}.npz",vertices=vertices,faces=faces)
        pd.DataFrame(dict(nucleus_id=table.nucleus_id,source_index=np.arange(len(points)),surface_sample=np.isin(np.arange(len(points)),selected),distance_um=distances)).to_csv(out/f"{name}_point_distances.csv",index=False)
        report["models"].append(stats)
        (out/"visibility_reconstruction_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print("RESULT",name,"genus",stats["total_genus_if_closed_orientable"],"boundary",stats["boundary_edges"],"nm",stats["nonmanifold_edges"],"area_fraction",stats["main_component_area_fraction"],"sample_distance",stats["selected_sample_distance_um_percentiles"],"seconds",round(time.monotonic()-t,2),flush=True)
    assert hashlib.sha256(common.SOURCE.read_bytes()).hexdigest()==original_hash


if __name__=="__main__":main()
