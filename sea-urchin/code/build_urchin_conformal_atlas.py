"""Build a fold-free overlapping spectral conformal atlas of the unchanged mesh.

Independent implementation of Mullen et al. 2008 equations 5-6, as cited in
the arbitrary-surface workflow of Heemskerk & Streichan 2015. Patch selection
is adapted automatically to this closed sea-urchin surface. No Ricci flow,
fluorescence pullback, or surface-cell classification is claimed.
"""
from pathlib import Path
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("MKL_NUM_THREADS","2")
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra,connected_components
from build_urchin_nuclei_atlas import face_graph,disk_patch
from try_urchin_spectral_chart import spectral_conformal,geometry

ROOT=Path(__file__).resolve().parent
BASE=ROOT/"results/st11_405_full_3d/surface_poisson_trial"
SOURCE=BASE/"nuclei_projection_atlas"
OUT=BASE/"nuclei_projection_atlas_conformal"
QUALITY=1.30


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def simple_boundary(uv,boundary):
    """Reject proper intersections, nonadjacent touches, and edge retracing."""
    a=uv[boundary];b=np.roll(a,-1,axis=0);n=len(a);tol=2e-12
    if np.min(np.linalg.norm(b-a,axis=1))<1e-11:return False
    cross=lambda x,y:x[...,0]*y[...,1]-x[...,1]*y[...,0]
    ab=b-a
    o1=cross(ab[:,None,:],a[None,:,:]-a[:,None,:])
    o2=cross(ab[:,None,:],b[None,:,:]-a[:,None,:])
    o3=cross(ab[None,:,:],a[:,None,:]-a[None,:,:])
    o4=cross(ab[None,:,:],b[:,None,:]-a[None,:,:])
    bbox=np.all(np.maximum(a,b)[:,None,:]+tol>=np.minimum(a,b)[None,:,:],axis=2)&np.all(np.maximum(a,b)[None,:,:]+tol>=np.minimum(a,b)[:,None,:],axis=2)
    proper=((o1>tol)&(o2<-tol)|(o1<-tol)&(o2>tol))&((o3>tol)&(o4<-tol)|(o3<-tol)&(o4>tol))
    def on(point,start,end,orientation):
        return (np.abs(orientation)<=tol)&np.all(point>=np.minimum(start,end)-tol,axis=2)&np.all(point<=np.maximum(start,end)+tol,axis=2)
    touch=on(a[None,:,:],a[:,None,:],b[:,None,:],o1)|on(b[None,:,:],a[:,None,:],b[:,None,:],o2)|on(a[:,None,:],a[None,:,:],b[None,:,:],o3)|on(b[:,None,:],a[None,:,:],b[None,:,:],o4)
    pairs=np.triu(np.ones((n,n),dtype=bool),2);pairs[0,-1]=False
    if np.any(pairs&bbox&(proper|touch)):return False
    incoming=a-np.roll(a,1,axis=0);outgoing=b-a
    retrace=(np.abs(cross(incoming,outgoing))<=tol)&(np.einsum("ij,ij->i",incoming,outgoing)<-tol)
    return not np.any(retrace)


def make_chart(vertices,faces,ids,boundary,seed,uv=None,solver=None):
    gv,inverse=np.unique(faces[ids],return_inverse=True);lf=inverse.reshape(-1,3)
    lb=np.searchsorted(gv,boundary);p=vertices[gv]
    edges,counts=np.unique(np.sort(lf[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0,return_counts=True)
    if len(gv)-len(edges)+len(lf)!=1 or counts.max()>2:raise ValueError("Non-disk chart")
    if uv is None:uv,solver=spectral_conformal(p,lf,lb)
    geom=geometry(p,lf,uv)
    if not np.isfinite(uv).all() or np.min(geom["signed"])<=1e-18:raise ValueError("UV flip or collapse")
    if not simple_boundary(uv,lb):raise ValueError("UV boundary intersection or touch")
    if geom["area_metric_maximum_relative_error"]>1e-7:raise ValueError("Metric area inconsistency")
    return dict(vertex_indices=gv,face_indices=ids,triangles=lf,uv=uv,boundary_vertex_indices=boundary,
                metric=np.c_[geom["metric"][:,0,0],geom["metric"][:,0,1],geom["metric"][:,1,1]],
                area_scale=geom["area_scale"],anisotropy=geom["anisotropy"],area_3d=geom["area_3d"],
                seed_face_index=int(seed),solver=solver,
                minimum_uv_double_area=float(geom["signed"].min()),area_metric_maximum_relative_error=geom["area_metric_maximum_relative_error"])


def save_chart(c,index):
    arrays={key:value for key,value in c.items() if isinstance(value,np.ndarray)}
    meta={key:value for key,value in c.items() if not isinstance(value,np.ndarray)}
    np.savez_compressed(OUT/f"chart_cache_{index:03d}.npz",**arrays,metadata=json.dumps(meta,allow_nan=False))


def load_chart(path):
    a=np.load(path);c=json.loads(str(a["metadata"]))
    for name in a.files:
        if name!="metadata":c[name]=a[name]
    return c


def build_charts(data,vertices,faces,graph):
    charts=[];cover=np.zeros(len(faces),int);owner=np.full(len(faces),-1,int);score=np.full(len(faces),-np.inf)
    attempts=OUT/"chart_attempts.json"
    rejected=json.loads(attempts.read_text()) if attempts.exists() else []
    area=np.linalg.norm(np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],vertices[faces[:,2]]-vertices[faces[:,0]]),axis=1)/2
    def add(c,cache=True):
        ids=c["face_indices"];gv=c["vertex_indices"];lf=c["triangles"]
        lb=np.searchsorted(gv,c["boundary_vertex_indices"])
        boundary_faces=np.flatnonzero(np.isin(lf,lb).any(1))
        margin=dijkstra(graph[ids][:,ids],indices=boundary_faces,directed=False,min_only=True)
        c["boundary_distance_um"]=margin
        eligible=c["anisotropy"]<=QUALITY
        candidate=(margin+.1*np.sqrt(area[ids]))/c["anisotropy"]**4
        improve=eligible&(candidate>score[ids]);owner[ids[improve]]=len(charts)+1;score[ids[improve]]=candidate[improve]
        cover[ids]+=1;charts.append(c)
        if cache:save_chart(c,len(charts))
        print(json.dumps(dict(stage="chart",chart=len(charts),faces=len(ids),good_coverage=int(np.count_nonzero(owner>0)),total_faces=len(faces),anisotropy95=float(np.percentile(c["anisotropy"],95)))),flush=True)
    cached=sorted(OUT.glob("chart_cache_*.npz"))
    if cached:
        for path in cached:
            old=load_chart(path)
            verified=make_chart(vertices,faces,old["face_indices"],old["boundary_vertex_indices"],old["seed_face_index"],old["uv"],old["solver"])
            add(verified,cache=False)
    else:
        for number in [6,9,11,15]:
            old=data["charts"][number-1];a=np.load(BASE/f"spectral_conformal_trial/chart_{number:02d}_unweighted.npz")
            previous=json.loads((BASE/f"spectral_conformal_trial/chart_{number:02d}_unweighted_validation.json").read_text())
            try:
                c=make_chart(vertices,faces,a["face_indices"],np.asarray(old["boundary_vertex_indices"]),old["stats"]["seed_face_index"],a["uv"],previous["solver"])
                add(c)
            except (ValueError,AssertionError,np.linalg.LinAlgError) as exc:
                rejected.append(dict(initial_chart=number,error=str(exc)))
    while np.any(owner<0):
        known=np.flatnonzero(owner>0)
        if len(known):gap=dijkstra(graph,indices=known,directed=False,min_only=True)
        else:gap=np.ones(len(faces))
        gap[owner>0]=-1;seed=int(np.argmax(gap));distance=dijkstra(graph,indices=seed,directed=False)
        start=min(260.,max(16.,2.2*float(gap[seed])+35.))
        radii=sorted(set([start*f for f in [1,.72,.5,.34,.22,.14,.09,.05]]+[8.,3.]),reverse=True)
        accepted=False;seen=set()
        masks=[distance<=r for r in radii]
        for count in [24,12,6,3,1]:
            mask=np.zeros(len(faces),bool);mask[np.argsort(distance)[:count]]=True;masks.append(mask)
        for mask in masks:
            try:
                ids,boundary=disk_patch(mask,graph,faces)
                key=hashlib.sha256(ids.tobytes()).hexdigest()
                if key in seen:continue
                seen.add(key)
                c=make_chart(vertices,faces,ids,boundary,seed)
                if c["anisotropy"][np.searchsorted(ids,seed)]>QUALITY:raise ValueError("Seed distortion exceeds primary-chart limit")
                add(c);accepted=True;break
            except (ValueError,AssertionError,RuntimeError,np.linalg.LinAlgError) as exc:
                rejected.append(dict(seed_face_index=seed,requested_faces=int(mask.sum()),error=str(exc)))
        if not accepted:raise RuntimeError(f"Could not parameterize even seed triangle {seed}")
        if len(charts)>600:raise RuntimeError("Unexpectedly many charts; stop rather than silently degrade the map")
        (OUT/"chart_attempts.json").write_text(json.dumps(rejected,indent=2),encoding="utf-8")
    return charts,cover,owner,rejected


def export(data,charts,cover,owner,rejected,vertices,faces):
    points=np.asarray(data["original_xyz"]);projected=np.asarray(data["projected_xyz"])
    pf=np.asarray(data["face_index"]);bary=np.asarray(data["barycentric"])
    original=pd.read_csv(SOURCE/"nuclei_projected_to_detail_surface.csv",dtype={"nucleus_id":str},float_precision="round_trip")
    assert original.nucleus_id.tolist()==data["nucleus_ids"] and len(points)==7902
    primary=owner[pf];primary_uv=np.full((len(points),2),np.nan)
    memberships=[];metric_tables=[];vertex_tables=[];packed=dict(vertices=vertices,faces=faces,
        original_xyz=points,projected_xyz=projected,projection_face_index=pf,projection_barycentric=bary,
        primary_chart_id=primary,face_primary_chart_id=owner)
    payload_charts=[];stats=[];max_roundtrip=0.;max_area_error=0.;best_k=np.zeros(len(faces))
    for number,c in enumerate(charts,1):
        ids=c["face_indices"];gv=c["vertex_indices"];lf=c["triangles"];uv=c["uv"];g=c["metric"]
        lookup=np.full(len(faces),-1,int);lookup[ids]=np.arange(len(ids));rows=np.flatnonzero(lookup[pf]>=0);local=lookup[pf[rows]]
        nuv=np.einsum("ni,nij->nj",bary[rows],uv[lf[local]])
        chosen=primary[rows]==number;primary_uv[rows[chosen]]=nuv[chosen]
        # Recover barycentric coordinates from exported UV, independently of the
        # forward projection, and test all faces and all chart memberships.
        tri=uv[lf];u0=tri[:,0];U=np.stack([tri[:,1]-u0,tri[:,2]-u0],axis=2)
        probes=np.einsum("i,nij->nj",np.array([.19,.37,.44]),tri)
        recovered=np.linalg.solve(U,(probes-u0)[:,:,None])[:,:,0]
        weights=np.c_[1-recovered.sum(1),recovered]
        actual=np.einsum("ni,nij->nj",weights,vertices[faces[ids]])
        expected=np.einsum("i,nij->nj",np.array([.19,.37,.44]),vertices[faces[ids]])
        roundtrip=float(np.max(np.linalg.norm(actual-expected,axis=1),initial=0))
        if len(rows):
            recovered=np.linalg.solve(U[local],(nuv-u0[local])[:,:,None])[:,:,0]
            weights=np.c_[1-recovered.sum(1),recovered]
            actual=np.einsum("ni,nij->nj",weights,vertices[faces[pf[rows]]])
            roundtrip=max(roundtrip,float(np.max(np.linalg.norm(actual-projected[rows],axis=1))))
        assert roundtrip<1e-6
        determinant=g[:,0]*g[:,2]-g[:,1]**2
        assert np.all(determinant>0)
        signed=U[:,0,0]*U[:,1,1]-U[:,0,1]*U[:,1,0]
        err=float(np.max(np.abs(signed/2*np.sqrt(determinant)-c["area_3d"])/c["area_3d"]))
        assert err<1e-6
        max_roundtrip=max(max_roundtrip,roundtrip);max_area_error=max(max_area_error,err)
        own=owner[ids]==number;best_k[ids[own]]=c["anisotropy"][own]
        statrow=dict(chart_id=number,seed_face_index=c["seed_face_index"],vertices=len(gv),faces=len(ids),boundary_vertices=len(c["boundary_vertex_indices"]),
            nuclei_memberships=len(rows),primary_nuclei=int(chosen.sum()),euler_characteristic=1,
            uv_flipped_or_degenerate_faces=0,boundary_self_intersections_or_touches=0,
            minimum_uv_double_area=c["minimum_uv_double_area"],uv_to_3d_maximum_error_um=roundtrip,
            area_metric_maximum_relative_error=err,anisotropy_percentiles=np.percentile(c["anisotropy"],[50,90,95,99,100]).tolist(),
            solver=c["solver"])
        stats.append(statrow)
        payload_charts.append(dict(stats=statrow,vertex_indices=gv.tolist(),face_indices=ids.tolist(),triangles=lf.tolist(),uv=uv.tolist(),
            boundary_vertex_indices=c["boundary_vertex_indices"].tolist(),nucleus_indices=rows.tolist(),nucleus_uv=nuv.tolist(),
            metric=g.tolist(),area_scale=c["area_scale"].tolist(),anisotropy=c["anisotropy"].tolist()))
        memberships.append(pd.DataFrame(dict(nucleus_id=original.nucleus_id.iloc[rows].to_numpy(),source_index=rows,chart_id=number,
            mesh_face_index=pf[rows],chart_face_index=local,u=nuv[:,0],v=nuv[:,1],
            area_scale_um2_per_uv2=c["area_scale"][local],anisotropy=c["anisotropy"][local],is_primary_chart=chosen)))
        ft=pd.DataFrame(dict(chart_id=number,chart_face_index=np.arange(len(ids)),mesh_face_index=ids,
            g_uu_um2=g[:,0],g_uv_um2=g[:,1],g_vv_um2=g[:,2],area_3d_um2=c["area_3d"],
            area_scale_um2_per_uv2=c["area_scale"],anisotropy=c["anisotropy"],is_primary_chart=own))
        for k in range(3):ft[f"u{k}"]=tri[:,k,0];ft[f"v{k}"]=tri[:,k,1]
        metric_tables.append(ft)
        vertex_tables.append(pd.DataFrame(dict(chart_id=number,chart_vertex_index=np.arange(len(gv)),mesh_vertex_index=gv,u=uv[:,0],v=uv[:,1],
            x_um=vertices[gv,0],y_um=vertices[gv,1],z_um=vertices[gv,2])))
        for key in ["vertex_indices","face_indices","triangles","uv","metric","area_scale","anisotropy","boundary_vertex_indices"]:packed[f"chart_{number}_{key}"]=c[key]
    assert np.isfinite(primary_uv).all() and np.all(owner>0) and np.all(best_k<=QUALITY+1e-12)
    original["primary_chart_id"]=primary;original[["atlas_u","atlas_v"]]=primary_uv
    original.to_csv(OUT/"nuclei_projected_to_detail_surface.csv",index=False,float_format="%.17g")
    member=pd.concat(memberships,ignore_index=True)
    assert member.groupby("source_index").is_primary_chart.sum().eq(1).all()
    member.to_csv(OUT/"nuclei_atlas_coordinates.csv",index=False,float_format="%.17g")
    pd.concat(metric_tables,ignore_index=True).to_csv(OUT/"atlas_faces_and_metrics.csv.gz",index=False,float_format="%.17g",compression="gzip")
    pd.concat(vertex_tables,ignore_index=True).to_csv(OUT/"atlas_vertices.csv.gz",index=False,float_format="%.17g",compression="gzip")
    area=np.linalg.norm(np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],vertices[faces[:,2]]-vertices[faces[:,0]]),axis=1)/2
    pd.DataFrame(dict(mesh_face_index=np.arange(len(faces)),original_mesh_face_index=data["working_face_to_original"],primary_chart_id=owner,
        area_3d_um2=area,primary_chart_anisotropy=best_k)).to_csv(OUT/"mesh_faces_primary_chart.csv",index=False,float_format="%.17g")
    packed["primary_uv"]=primary_uv;np.savez_compressed(OUT/"surface_atlas_arrays.npz",**packed)
    overlaps=[]
    for i,a in enumerate(charts):
        for j in range(i+1,len(charts)):
            shared=np.intersect1d(a["face_indices"],charts[j]["face_indices"])
            if len(shared):overlaps.append(dict(chart_a=i+1,chart_b=j+1,shared_faces=len(shared),
                shared_nuclei=int(np.isin(pf,shared).sum())))
    pd.DataFrame(overlaps).to_csv(OUT/"atlas_chart_overlaps.csv",index=False)
    payload={key:data[key] for key in ["mesh_vertices","mesh_faces","working_face_to_original","nucleus_ids","original_xyz","projected_xyz",
        "projection_distance","face_index","barycentric","surface_fitting_candidate","projection_coincident_count","mesh_cleanup","provenance"]}
    payload.update(format="nuclear_surface_atlas",version=2,units="um",uv_units="dimensionless",index_base=0,
        parameterization="Spectral conformal parameterization (Mullen et al. 2008, equations 5-6)",
        primary_chart_id=primary.tolist(),primary_uv=primary_uv.tolist(),face_primary_chart_id=owner.tolist(),
        default_chart=int(np.argmax([s["primary_nuclei"] for s in stats])),charts=payload_charts)
    (OUT/"surface_atlas.json").write_text(json.dumps(payload,separators=(",",":"),allow_nan=False),encoding="utf-8")
    report=dict(status="complete",method=payload["parameterization"],workflow_reference="Heemskerk & Streichan 2015, arbitrary-surface atlas",
        source_nuclei=len(points),exported_nuclei=len(original),dropped_nuclei=0,original_nuclei_unchanged=True,
        original_projections_unchanged=True,approved_surface_geometry_unchanged=True,
        source_provenance=data["provenance"],mesh_vertices=len(vertices),mesh_faces=len(faces),charts=len(charts),
        covered_mesh_faces=int(np.count_nonzero(cover)),uncovered_mesh_faces=int(np.count_nonzero(cover==0)),
        coverage_minimum=int(cover.min()),coverage_maximum=int(cover.max()),
        flipped_or_collapsed_triangles=0,boundary_self_intersections_or_touches=0,
        primary_chart_anisotropy_limit=QUALITY,primary_anisotropy_percentiles_50_90_95_99_max=np.percentile(best_k,[50,90,95,99,100]).tolist(),
        maximum_uv_to_3d_error_um=max_roundtrip,maximum_metric_area_relative_error=max_area_error,
        primary_area_sum_um2=float(area.sum()),nucleus_chart_memberships=len(member),overlapping_chart_pairs=len(overlaps),
        rejected_chart_attempts=len(rejected),chart_stats=stats,ricci_flow_performed=False,image_volume_pullback_performed=False,
        surface_cell_classification_performed=False,notes=[
            "All curated nuclei are retained, including internal nuclei and coincident surface projections.",
            "Primary chart membership is a disjoint face partition; overlapping chart rows must not be summed to count nuclei.",
            "The accepted detailed surface is unchanged; only chart boundaries and UV coordinates are adapted.",
            "This is an independent SCP implementation, not the original ImSAnE package or the 2023 Ricci-flow workflow.",
            "Discrete conformality is approximate. Use the metric/3D triangles for physical measurements, not uncorrected UV distances."])
    (OUT/"conformal_atlas_validation.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(dict(stage="complete",charts=len(charts),nuclei=len(original),covered_faces=len(faces),primary_anisotropy95=float(np.percentile(best_k,95)),roundtrip_um=max_roundtrip)),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    input_path=SOURCE/"surface_atlas.json";input_sha=sha(input_path)
    guard=OUT/"chart_cache_provenance.json"
    expected=dict(input_atlas_sha256=input_sha,primary_anisotropy_limit=QUALITY,method="SCP equations 5-6")
    if guard.exists():
        assert json.loads(guard.read_text())==expected,"Checkpoint dataset or parameters differ"
    else:
        assert not any(OUT.glob("chart_cache_*.npz")),"Existing checkpoints need provenance before reuse"
        guard.write_text(json.dumps(expected,indent=2),encoding="utf-8")
    data=json.loads(input_path.read_text(encoding="utf-8"));vertices=np.asarray(data["mesh_vertices"]);faces=np.asarray(data["mesh_faces"])
    graph,_=face_graph(vertices,faces)
    charts,cover,owner,rejected=build_charts(data,vertices,faces,graph)
    export(data,charts,cover,owner,rejected,vertices,faces)
    assert sha(input_path)==input_sha
    print(str(OUT),flush=True)


if __name__=="__main__":main()
