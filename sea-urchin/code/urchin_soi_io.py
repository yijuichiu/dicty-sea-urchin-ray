"""Exact ring + side-seed selection on the unchanged genus-zero surface."""
from pathlib import Path
from functools import lru_cache
import hashlib,json,threading
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT=Path(__file__).resolve().parent
BASE=ROOT/"results/st11_405_full_3d/surface_poisson_trial"
SOURCE=BASE/"nuclei_projection_atlas"
OUT=BASE/"soi_selection"
SAVE_LOCK=threading.Lock()


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def model():
    a=np.load(SOURCE/"surface_detail_atlas_mesh.npz")
    v,f=a["vertices"],a["faces"]
    table=pd.read_csv(SOURCE/"nuclei_projected_to_detail_surface.csv",dtype={"nucleus_id":str},float_precision="round_trip")
    edges=np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    unique,inverse,count=np.unique(edges,axis=0,return_inverse=True,return_counts=True)
    assert np.all(count==2) and len(v)-len(unique)+len(f)==2
    order=np.argsort(inverse,kind="stable").reshape(-1,2)
    face_pairs=np.repeat(np.arange(len(f)),3)[order]
    neighbor=np.empty(len(f)*3,np.int32)
    neighbor[order[:,0]]=face_pairs[:,1];neighbor[order[:,1]]=face_pairs[:,0]
    keys=unique[:,0]*len(v)+unique[:,1]
    weights=np.linalg.norm(v[unique[:,0]]-v[unique[:,1]],axis=1)
    graph=coo_matrix((np.r_[weights,weights],(np.r_[unique[:,0],unique[:,1]],np.r_[unique[:,1],unique[:,0]])),shape=(len(v),len(v))).tocsr()
    normal=np.zeros_like(v);cross=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    for corner in f.T:np.add.at(normal,corner,cross)
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-30)
    return dict(v=v,f=f,table=table,edges=unique,edge_keys=keys,edge_faces=face_pairs,
                neighbor=neighbor.reshape(-1,3),face_keys=keys[inverse].reshape(-1,3),graph=graph,
                normals=normal,face_to_original=a["working_face_to_original"],
                mesh_sha256=digest(SOURCE/"surface_detail_atlas_mesh.ply"),
                nuclei_sha256=digest(SOURCE/"nuclei_projected_to_detail_surface.csv"))


def validated_region(payload):
    m=model();v,f=m["v"],m["f"]
    if payload.get("mesh_sha256")!=m["mesh_sha256"] or payload.get("nuclei_sha256")!=m["nuclei_sha256"]:
        raise ValueError("This selection refers to a different mesh or nucleus dataset")
    values=payload.get("boundary_vertex_indices")
    if not isinstance(values,list) or not 3<=len(values)<=len(v):raise ValueError("A closed boundary with at least three vertices is required")
    if any(type(x) is not int or not 0<=x<len(v) for x in values):raise ValueError("Invalid boundary vertex index")
    ring=np.asarray(values,np.int32)
    if len(np.unique(ring))!=len(ring):raise ValueError("Boundary must be a simple cycle without repeated vertices")
    pairs=np.sort(np.c_[ring,np.roll(ring,-1)],axis=1);keys=pairs[:,0]*len(v)+pairs[:,1]
    positions=np.searchsorted(m["edge_keys"],keys)
    if np.any(positions>=len(m["edge_keys"])) or not np.array_equal(m["edge_keys"][positions],keys):raise ValueError("Boundary leaves the mesh edge graph")
    seed=payload.get("seed_face_index")
    if type(seed) is not int or not 0<=seed<len(f):raise ValueError("Pick a surface seed on the side to keep")
    blocked=np.isin(m["edge_keys"],keys);pairs=m["edge_faces"][~blocked]
    graph=coo_matrix((np.ones(len(pairs)*2),(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=(len(f),len(f))).tocsr()
    n,labels=connected_components(graph,directed=False)
    if n!=2:raise ValueError(f"The boundary creates {n} regions; a separating simple ring must create two")
    selected=np.flatnonzero(labels==labels[seed]);sf=f[selected]
    gv,local=np.unique(sf,return_inverse=True);local=local.reshape(-1,3)
    e,c=np.unique(np.sort(local[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0,return_counts=True)
    boundary=e[c==1]
    chi=len(gv)-len(e)+len(local)
    actual=gv[boundary];actual_keys=np.minimum(actual[:,0],actual[:,1])*len(v)+np.maximum(actual[:,0],actual[:,1])
    if chi!=1 or not np.array_equal(np.sort(actual_keys),np.sort(keys)):
        raise ValueError("The selected side is not a disk bounded by exactly this ring")
    area=np.linalg.norm(np.cross(v[sf[:,1]]-v[sf[:,0]],v[sf[:,2]]-v[sf[:,0]]),axis=1).sum()/2
    return dict(face_indices=selected,vertex_indices=gv,faces=local,ring=ring,seed=seed,area_um2=float(area),euler_characteristic=chi)


def write_ply(path,v,f):
    with path.open("wb") as out:
        out.write(("ply\nformat binary_little_endian 1.0\ncomment SOI coordinates in micrometers; unchanged source geometry\n"
                   f"element vertex {len(v)}\nproperty double x\nproperty double y\nproperty double z\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        np.asarray(v,dtype="<f8").tofile(out)
        a=np.empty(len(f),dtype=[("count","u1"),("index","<i4",(3,))]);a["count"]=3;a["index"]=f;a.tofile(out)


def save_selection(payload):
    import re
    m=model();r=validated_region(payload)
    name=str(payload.get("name","SOI"))[:48];name=re.sub(r"[^\w\-]","_",name).strip("_.") or "SOI"
    test=payload.get("is_test") is True
    parent=OUT/("tests" if test else "selections");parent.mkdir(parents=True,exist_ok=True)
    with SAVE_LOCK:
        number=1
        while (parent/f"{name}_{number:03d}").exists():number+=1
        folder=parent/f"{name}_{number:03d}";folder.mkdir()
    # The destination is always beneath this explicit SOI workspace.
    assert OUT.resolve() in folder.resolve().parents
    ids=r["face_indices"];gv=r["vertex_indices"];selected=np.isin(m["table"].mesh_face_index.to_numpy(),ids)
    table=m["table"].loc[selected].copy().drop(columns=["primary_chart_id","atlas_u","atlas_v"],errors="ignore")
    table["soi_face_index"]=np.searchsorted(ids,table.mesh_face_index.to_numpy())
    table.to_csv(folder/"soi_nuclei.csv",index=False,float_format="%.17g")
    np.savez_compressed(folder/"soi_mesh.npz",vertices=m["v"][gv],faces=r["faces"],
        source_vertex_indices=gv,source_face_indices=ids,original_mesh_face_indices=m["face_to_original"][ids],
        boundary_vertex_indices=np.searchsorted(gv,r["ring"]))
    write_ply(folder/"soi_mesh_um.ply",m["v"][gv],r["faces"])
    record=dict(format="urchin_ring_seed_soi",version=1,name=name,is_test=test,units="um",index_base=0,
        mesh_sha256=m["mesh_sha256"],nuclei_sha256=m["nuclei_sha256"],boundary_vertex_indices=r["ring"].tolist(),
        boundary_xyz_um=m["v"][r["ring"]].tolist(),seed_face_index=r["seed"],selected_face_indices=ids.tolist(),
        selected_nucleus_ids=table.nucleus_id.tolist(),selected_faces=len(ids),selected_vertices=len(gv),selected_nuclei=len(table),
        area_um2=r["area_um2"],connected_components=1,boundary_loops=1,euler_characteristic=r["euler_characteristic"],
        original_geometry_unchanged=True,selection_method="Simple mesh-edge ring plus seed-side face flood fill",
        camera=payload.get("camera"),source_mesh=str(SOURCE/"surface_detail_atlas_mesh.ply"),folder=str(folder))
    (folder/"soi_selection.json").write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding="utf-8")
    (folder/"README.txt").write_text("Manually selected surface of interest: ring + side seed.\nCoordinates in micrometers, array indices zero-based.\nOriginal mesh geometry and nuclear coordinates are unchanged.\nNuclei are associated using their saved nearest-surface face; this is not a new cell segmentation or surface-cell classifier.\nNo UV map has yet been generated for this selected SOI.\n",encoding="utf-8")
    if not test:(OUT/"latest_user_soi.json").write_text(json.dumps(record,ensure_ascii=False),encoding="utf-8")
    return dict(ok=True,folder=str(folder),selected_faces=len(ids),selected_nuclei=len(table),area_um2=r["area_um2"],
                relative_json=str((folder/"soi_selection.json").relative_to(OUT)).replace("\\","/"))
