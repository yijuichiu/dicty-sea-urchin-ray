"""Project all curated nuclei onto the selected detail mesh and build an overlapping UV atlas."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parent
SURFACE=ROOT/"results/st11_405_full_3d/surface_poisson_trial"
OUT=SURFACE/"nuclei_projection_atlas"
SOURCE=ROOT/"results/st11_405_full_3d/filtered_contours_rechecked/z421-425_excluded_trial/manually_curated/st11_405_manually_curated_centroids.csv"
MODEL=SURFACE/"poisson_visibility100_k48.npz"


def atlas_working_mesh(original_vertices,original_faces):
    """Weld identical coordinates only; preserve the approved geometry exactly."""
    _,first,old_to_sorted=np.unique(original_vertices,axis=0,return_index=True,return_inverse=True)
    order=np.argsort(first);sorted_to_new=np.empty(len(order),dtype=int);sorted_to_new[order]=np.arange(len(order))
    original_to_working=sorted_to_new[old_to_sorted]
    working_to_original=first[order]
    vertices=original_vertices[working_to_original]
    remapped=original_to_working[original_faces]
    keep=(remapped[:,0]!=remapped[:,1])&(remapped[:,1]!=remapped[:,2])&(remapped[:,2]!=remapped[:,0])
    faces=remapped[keep];face_to_original=np.flatnonzero(keep)
    assert np.array_equal(vertices[original_to_working],original_vertices)
    assert np.array_equal(vertices[faces],original_vertices[original_faces[face_to_original]])
    assert (np.linalg.norm(np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],vertices[faces[:,2]]-vertices[faces[:,0]]),axis=1)>0).all()
    np.savez_compressed(OUT/"surface_detail_atlas_mesh.npz",vertices=vertices,faces=faces,
        original_vertex_to_working=original_to_working,working_vertex_to_original=working_to_original,
        working_face_to_original=face_to_original)
    pd.DataFrame(dict(original_vertex_index=np.arange(len(original_vertices)),atlas_vertex_index=original_to_working)).to_csv(OUT/"original_to_atlas_vertices.csv",index=False)
    pd.DataFrame(dict(atlas_face_index=np.arange(len(faces)),original_face_index=face_to_original)).to_csv(OUT/"atlas_to_original_faces.csv",index=False)
    with (OUT/"surface_detail_atlas_mesh.ply").open("wb") as stream:
        stream.write(("ply\nformat binary_little_endian 1.0\ncomment identical coordinates welded; geometry unchanged; XYZ in micrometers\n"
            f"element vertex {len(vertices)}\nproperty double x\nproperty double y\nproperty double z\n"
            f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        np.asarray(vertices,dtype="<f8").tofile(stream)
        records=np.empty(len(faces),dtype=[("count","u1"),("indices","<i4",(3,))]);records["count"]=3;records["indices"]=faces;records.tofile(stream)
    return vertices,faces,face_to_original,dict(duplicate_coordinate_vertices_merged=len(original_vertices)-len(vertices),
        collapsed_zero_area_faces_removed=len(original_faces)-len(faces),maximum_vertex_position_change_um=0.,
        original_vertices=len(original_vertices),original_faces=len(original_faces),atlas_vertices=len(vertices),atlas_faces=len(faces))


def closest_candidates(p,tri):
    a,b,c=tri.transpose(1,0,2)
    ab,ac,ap=b-a,c-a,p-a
    n=np.cross(ab,ac);nn=np.einsum("ij,ij->i",n,n)
    distance_to_plane=np.einsum("ij,ij->i",ap,n)/np.maximum(nn,1e-300)
    plane_point=p-distance_to_plane[:,None]*n
    aq=plane_point-a
    d00=np.einsum("ij,ij->i",ab,ab);d01=np.einsum("ij,ij->i",ab,ac)
    d11=np.einsum("ij,ij->i",ac,ac);d20=np.einsum("ij,ij->i",aq,ab);d21=np.einsum("ij,ij->i",aq,ac)
    determinant=d00*d11-d01*d01
    u=(d11*d20-d01*d21)/np.maximum(determinant,1e-300)
    w=(d00*d21-d01*d20)/np.maximum(determinant,1e-300)
    inside=(u>=0)&(w>=0)&(u+w<=1)&(determinant>1e-25)
    barycentric=np.column_stack([1-u-w,u,w])
    closest=plane_point.copy()
    squared=np.where(inside,distance_to_plane**2*nn,np.inf)
    for i,j in [(0,1),(1,2),(2,0)]:
        start,end=tri[:,i],tri[:,j];edge=end-start
        t=np.clip(np.einsum("ij,ij->i",p-start,edge)/np.maximum(np.einsum("ij,ij->i",edge,edge),1e-300),0,1)
        q=start+t[:,None]*edge;delta=p-q;d=np.einsum("ij,ij->i",delta,delta)
        take=d<squared
        closest[take]=q[take];squared[take]=d[take]
        barycentric[take]=0;barycentric[take,i]=1-t[take];barycentric[take,j]=t[take]
    best=int(np.argmin(squared))
    return closest[best],barycentric[best],float(np.sqrt(squared[best])),best


def project_points(points,vertices,faces):
    triangles=vertices[faces];centers=triangles.mean(1)
    radius=np.linalg.norm(triangles-centers[:,None,:],axis=2).max()
    tree=cKDTree(centers);upper=cKDTree(vertices).query(points)[0]
    projected=np.empty_like(points);barycentric=np.empty_like(points)
    distance=np.empty(len(points));face_ids=np.empty(len(points),dtype=np.int32)
    for i,p in enumerate(points):
        candidates=np.asarray(sorted(tree.query_ball_point(p,upper[i]+radius+1e-9)),dtype=np.int32)
        q,b,d,local=closest_candidates(p,triangles[candidates])
        projected[i]=q;barycentric[i]=b;distance[i]=d;face_ids[i]=candidates[local]
    rng=np.random.default_rng(20261123)
    brute_error=0.
    for i in rng.choice(len(points),size=min(80,len(points)),replace=False):
        _,_,d,_=closest_candidates(points[i],triangles)
        brute_error=max(brute_error,abs(d-distance[i]))
    assert brute_error<1e-8
    return projected,barycentric,distance,face_ids,brute_error


def face_graph(vertices,faces):
    centers=vertices[faces].mean(1)
    edges=np.sort(faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
    unique,inverse,counts=np.unique(edges,axis=0,return_inverse=True,return_counts=True)
    assert (counts==2).all()
    pair=np.repeat(np.arange(len(faces)),3)[np.argsort(inverse,kind="stable")].reshape(-1,2)
    a,b=pair.T;weight=np.linalg.norm(centers[a]-centers[b],axis=1)
    graph=coo_matrix((np.r_[weight,weight],(np.r_[a,b],np.r_[b,a])),shape=(len(faces),len(faces))).tocsr()
    return graph,centers


def disk_patch(mask,graph,faces):
    mask=mask.copy()
    for iteration in range(24):
        outside=np.flatnonzero(~mask)
        if not len(outside):raise ValueError("A chart consumed the complete closed surface")
        components,labels=connected_components(graph[outside][:,outside],directed=False)
        if components>1:
            largest=np.bincount(labels).argmax();mask[outside[labels!=largest]]=True
        ids=np.flatnonzero(mask);patch=faces[ids]
        edges,count=np.unique(np.sort(patch[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0,return_counts=True)
        boundary=edges[count==1]
        b,degree=np.unique(boundary,return_counts=True)
        bad=b[degree!=2]
        if len(bad):
            mask[np.isin(faces,bad).any(1)]=True
            continue
        neighbors={}
        for a,c in boundary:
            neighbors.setdefault(int(a),[]).append(int(c));neighbors.setdefault(int(c),[]).append(int(a))
        start=int(b.min());ordered=[start];previous=-1;current=start
        while True:
            choices=neighbors[current];nxt=choices[0] if choices[0]!=previous else choices[1]
            if nxt==start:break
            ordered.append(nxt);previous,current=current,nxt
            if len(ordered)>len(b):raise ValueError("Invalid chart boundary")
        chi=len(np.unique(patch))-len(edges)+len(patch)
        components,_=connected_components(graph[ids][:,ids],directed=False)
        assert chi==1 and components==1 and len(ordered)==len(b)
        return ids,np.asarray(ordered,dtype=np.int32)
    raise RuntimeError("Could not make a disk chart")


def flatten_patch(vertices,faces,face_ids,boundary):
    global_vertices,local=np.unique(faces[face_ids],return_inverse=True)
    local_faces=local.reshape(-1,3);p=vertices[global_vertices]
    local_boundary=np.searchsorted(global_vertices,boundary)
    lengths=np.linalg.norm(vertices[np.roll(boundary,-1)]-vertices[boundary],axis=1)
    angle=2*np.pi*np.r_[0,np.cumsum(lengths[:-1])]/lengths.sum()
    uv=np.zeros((len(p),2));uv[local_boundary]=np.c_[np.cos(angle),np.sin(angle)]
    rows=[];columns=[];weights=[]
    # Floater mean-value coordinates: directed positive weights at each corner.
    for corner in range(3):
        i=local_faces[:,corner];j=local_faces[:,(corner+1)%3];k=local_faces[:,(corner+2)%3]
        a=p[j]-p[i];b=p[k]-p[i]
        la=np.linalg.norm(a,axis=1);lb=np.linalg.norm(b,axis=1)
        sine=np.linalg.norm(np.cross(a,b),axis=1)
        tangent=sine/np.maximum(la*lb+np.einsum("ij,ij->i",a,b),1e-300)
        for other,length in [(j,la),(k,lb)]:
            rows.append(i);columns.append(other);weights.append(tangent/np.maximum(length,1e-300))
    adjacency=coo_matrix((np.concatenate(weights),(np.concatenate(rows),np.concatenate(columns))),shape=(len(p),len(p))).tocsr()
    laplacian=diags(np.asarray(adjacency.sum(1)).ravel())-adjacency
    interior=np.setdiff1d(np.arange(len(p)),local_boundary)
    uv[interior]=spsolve(laplacian[interior][:,interior],-laplacian[interior][:,local_boundary]@uv[local_boundary])
    u=uv[local_faces[:,1]]-uv[local_faces[:,0]];w=uv[local_faces[:,2]]-uv[local_faces[:,0]]
    signed=u[:,0]*w[:,1]-u[:,1]*w[:,0]
    if np.median(signed)<0:
        uv[:,1]*=-1;u[:,1]*=-1;w[:,1]*=-1;signed*=-1
    assert signed.min()>1e-18,("UV fold or collapsed triangle",signed.min())
    # dX/d(u,v) and its first fundamental form, exact per linear triangle.
    U=np.stack([u,w],axis=2)
    P=np.stack([p[local_faces[:,1]]-p[local_faces[:,0]],p[local_faces[:,2]]-p[local_faces[:,0]]],axis=2)
    J=P@np.linalg.inv(U)
    metric=np.einsum("nki,nkj->nij",J,J)
    eigen=np.linalg.eigvalsh(metric)
    assert (eigen>0).all() and np.isfinite(metric).all()
    area3=np.linalg.norm(np.cross(P[:,:,0],P[:,:,1]),axis=1)/2
    area_uv=signed/2;area_scale=np.sqrt(np.linalg.det(metric))
    anisotropy=np.sqrt(eigen[:,1]/eigen[:,0])
    relative_error=np.max(np.abs(area_uv*area_scale-area3)/np.maximum(area3,1e-30))
    assert relative_error<1e-7
    return global_vertices,local_faces,uv,metric,area3,area_uv,area_scale,anisotropy,relative_error


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    table=pd.read_csv(SOURCE,dtype={"nucleus_id":str})
    points=table[["x_um","y_um","z_um"]].to_numpy();model=np.load(MODEL)
    original_vertices,original_faces=model["vertices"],model["faces"]
    source_hash=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    mesh_hash=hashlib.sha256((SURFACE/"st11_poisson_detail_um.ply").read_bytes()).hexdigest()
    assert len(points)==7902 and len(original_vertices)==18339 and len(original_faces)==36674
    vertices,faces,face_to_original,mesh_cleanup=atlas_working_mesh(original_vertices,original_faces)
    print("PROJECTING",len(points),"nuclei onto",len(faces),"faces",flush=True)
    projected,bary,distance,face_ids,brute_error=project_points(points,vertices,faces)
    reconstruction=np.einsum("ni,nij->nj",bary,vertices[faces[face_ids]])
    roundtrip=np.linalg.norm(projected-reconstruction,axis=1).max()
    assert roundtrip<1e-8 and abs(bary.sum(1)-1).max()<1e-12 and bary.min()>-1e-12
    previous=pd.read_csv(SURFACE/"poisson_visibility100_k48_point_distances.csv")
    assert np.max(np.abs(previous.distance_um.to_numpy()-distance))<1e-8
    original_candidates=set(pd.read_csv(SURFACE/"poisson_visibility100_k48_samples.csv").source_index)
    sample_flags=np.array([i in original_candidates for i in range(len(points))])
    normals=np.zeros_like(vertices)
    tri=vertices[faces];face_normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    face_normals/=np.linalg.norm(face_normals,axis=1,keepdims=True)
    for corner in faces.T:np.add.at(normals,corner,face_normals)
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-30)
    projected_normals=np.einsum("ni,nij->nj",bary,normals[faces[face_ids]])
    projected_normals/=np.linalg.norm(projected_normals,axis=1,keepdims=True)
    projection_table=table.copy();projection_table["source_index"]=np.arange(len(points))
    for i,axis in enumerate("xyz"):
        projection_table[f"projected_{axis}_um"]=projected[:,i]
        projection_table[f"surface_n{axis}"]=projected_normals[:,i]
    projection_table["projection_distance_um"]=distance
    projection_table["local_face_normal_offset_um"]=np.einsum("ij,ij->i",points-projected,face_normals[face_ids])
    projection_table["mesh_face_index"]=face_ids
    projection_table["original_mesh_face_index"]=face_to_original[face_ids]
    for i in range(3):projection_table[f"barycentric_w{i}"]=bary[:,i]
    projection_table["was_surface_fitting_candidate"]=sample_flags
    _,coincident_inverse,coincident_counts=np.unique(np.round(projected,8),axis=0,return_inverse=True,return_counts=True)
    coincident_group=np.zeros(len(coincident_counts),dtype=int)
    repeated=coincident_counts>1;coincident_group[repeated]=np.arange(1,np.count_nonzero(repeated)+1)
    projection_table["projection_coincident_count"]=coincident_counts[coincident_inverse]
    projection_table["projection_collision_group"]=coincident_group[coincident_inverse]
    print("PROJECTION distances",np.percentile(distance,[0,50,90,95,99,100]).tolist(),flush=True)

    graph,centers=face_graph(vertices,faces)
    minimum=np.full(len(faces),np.inf);seed=int(centers[:,2].argmax());seeds=[];distances=[]
    for _ in range(16):
        d=dijkstra(graph,indices=seed,directed=False);seeds.append(seed);distances.append(d)
        minimum=np.minimum(minimum,d);seed=int(minimum.argmax())
    radius=float(minimum.max()*1.25)
    print("ATLAS 16 charts, graph cover radius",minimum.max(),"patch radius",radius,flush=True)
    charts=[];cover=np.zeros(len(faces),dtype=int)
    face_primary=np.full(len(faces),-1,dtype=int);face_best_score=np.full(len(faces),-np.inf)
    best_score=np.full(len(points),-np.inf);primary=np.full(len(points),-1,dtype=int);primary_uv=np.zeros((len(points),2))
    memberships=[];face_tables=[];vertex_tables=[];maximum_area_error=0.;maximum_roundtrip=0.
    packed=dict(vertices=vertices,faces=faces,original_xyz=points,projected_xyz=projected,
        projection_face_index=face_ids,projection_barycentric=bary,projection_distance_um=distance)
    for i,d in enumerate(distances):
        chart_id=i+1
        patch_ids,boundary=disk_patch(d<=radius,graph,faces)
        gv,lf,uv,g,a3,au,scale,anisotropy,area_error=flatten_patch(vertices,faces,patch_ids,boundary)
        maximum_area_error=max(maximum_area_error,float(area_error));cover[patch_ids]+=1
        local_face_of_global=np.full(len(faces),-1,dtype=int);local_face_of_global[patch_ids]=np.arange(len(patch_ids))
        rows=np.flatnonzero(local_face_of_global[face_ids]>=0);local_faces=local_face_of_global[face_ids[rows]]
        nucleus_uv=np.einsum("ni,nij->nj",bary[rows],uv[lf[local_faces]])
        chart_centers=uv[lf].mean(1)
        face_score=(1-np.linalg.norm(chart_centers,axis=1))/np.sqrt(anisotropy)
        face_improve=face_score>face_best_score[patch_ids]
        face_primary[patch_ids[face_improve]]=chart_id;face_best_score[patch_ids[face_improve]]=face_score[face_improve]
        score=(1-np.linalg.norm(nucleus_uv,axis=1))/np.sqrt(anisotropy[local_faces])
        improve=score>best_score[rows]
        primary[rows[improve]]=chart_id;primary_uv[rows[improve]]=nucleus_uv[improve];best_score[rows[improve]]=score[improve]
        # Independently recover barycentric coordinates from UV for a round-trip test.
        u0=uv[lf[local_faces,0]]
        U=np.stack([uv[lf[local_faces,1]]-u0,uv[lf[local_faces,2]]-u0],axis=2)
        recovered=np.linalg.solve(U,(nucleus_uv-u0)[:,:,None])[:,:,0]
        bary2=np.c_[1-recovered.sum(1),recovered]
        xyz2=np.einsum("ni,nij->nj",bary2,vertices[faces[face_ids[rows]]])
        error=float(np.linalg.norm(xyz2-projected[rows],axis=1).max())
        maximum_roundtrip=max(maximum_roundtrip,error);assert error<1e-6
        memberships.append(pd.DataFrame(dict(nucleus_id=table.nucleus_id.iloc[rows].to_numpy(),source_index=rows,
            chart_id=chart_id,mesh_face_index=face_ids[rows],chart_face_index=local_faces,u=nucleus_uv[:,0],v=nucleus_uv[:,1],
            area_scale_um2_per_uv2=scale[local_faces],anisotropy=anisotropy[local_faces],chart_score=score)))
        ft=pd.DataFrame(dict(chart_id=chart_id,chart_face_index=np.arange(len(patch_ids)),mesh_face_index=patch_ids,
            mesh_vertex0=faces[patch_ids,0],mesh_vertex1=faces[patch_ids,1],mesh_vertex2=faces[patch_ids,2],
            g_uu_um2=g[:,0,0],g_uv_um2=g[:,0,1],g_vv_um2=g[:,1,1],
            area_3d_um2=a3,area_uv=au,area_scale_um2_per_uv2=scale,anisotropy=anisotropy))
        for corner in range(3):
            ft[f"u{corner}"]=uv[lf[:,corner],0];ft[f"v{corner}"]=uv[lf[:,corner],1]
        face_tables.append(ft)
        vertex_tables.append(pd.DataFrame(dict(chart_id=chart_id,chart_vertex_index=np.arange(len(gv)),mesh_vertex_index=gv,
            u=uv[:,0],v=uv[:,1],x_um=vertices[gv,0],y_um=vertices[gv,1],z_um=vertices[gv,2])))
        stats=dict(chart_id=chart_id,seed_face_index=seeds[i],vertices=len(gv),faces=len(patch_ids),boundary_vertices=len(boundary),
            nuclei_memberships=len(rows),euler_characteristic=1,uv_flipped_or_degenerate_faces=0,
            minimum_uv_double_area=float((au*2).min()),area_metric_maximum_relative_error=float(area_error),
            uv_to_3d_maximum_error_um=error,area_um2=float(a3.sum()),anisotropy_percentiles=np.percentile(anisotropy,[50,90,95,99,100]).tolist())
        print("CHART",chart_id,"faces",len(patch_ids),"points",len(rows),"anisotropy95",round(stats["anisotropy_percentiles"][2],3),flush=True)
        charts.append(dict(stats=stats,vertex_indices=gv.tolist(),face_indices=patch_ids.tolist(),triangles=lf.tolist(),uv=uv.tolist(),
            boundary_vertex_indices=boundary.tolist(),nucleus_indices=rows.tolist(),nucleus_uv=nucleus_uv.tolist(),
            metric=np.c_[g[:,0,0],g[:,0,1],g[:,1,1]].tolist(),area_scale=scale.tolist(),anisotropy=anisotropy.tolist()))
        packed[f"chart_{chart_id}_vertex_indices"]=gv;packed[f"chart_{chart_id}_face_indices"]=patch_ids
        packed[f"chart_{chart_id}_uv"]=uv;packed[f"chart_{chart_id}_faces"]=lf;packed[f"chart_{chart_id}_metric"]=g
    assert cover.min()>=1 and primary.min()>=1 and face_primary.min()>=1
    # Use the same disjoint face ownership for nuclei and areas, so overlap never
    # causes inconsistent primary-chart counts in later quantitative analysis.
    primary=face_primary[face_ids]
    for c in charts:
        rows=np.flatnonzero(primary==c["stats"]["chart_id"])
        positions=np.searchsorted(c["nucleus_indices"],rows)
        assert np.array_equal(np.asarray(c["nucleus_indices"])[positions],rows)
        primary_uv[rows]=np.asarray(c["nucleus_uv"])[positions]
    projection_table["primary_chart_id"]=primary;projection_table[["atlas_u","atlas_v"]]=primary_uv
    projection_table.to_csv(OUT/"nuclei_projected_to_detail_surface.csv",index=False,float_format="%.17g")
    membership=pd.concat(memberships,ignore_index=True);membership["is_primary_chart"]=membership.chart_id.to_numpy()==primary[membership.source_index.to_numpy()]
    assert membership.groupby("source_index").is_primary_chart.sum().eq(1).all()
    membership.to_csv(OUT/"nuclei_atlas_coordinates.csv",index=False,float_format="%.17g")
    face_table=pd.concat(face_tables,ignore_index=True)
    face_table["is_primary_chart"]=face_table.chart_id.to_numpy()==face_primary[face_table.mesh_face_index.to_numpy()]
    assert face_table.groupby("mesh_face_index").is_primary_chart.sum().eq(1).all()
    face_table.to_csv(OUT/"atlas_faces_and_metrics.csv",index=False,float_format="%.17g")
    face_area=np.linalg.norm(np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],vertices[faces[:,2]]-vertices[faces[:,0]]),axis=1)/2
    pd.DataFrame(dict(mesh_face_index=np.arange(len(faces)),original_mesh_face_index=face_to_original,
        primary_chart_id=face_primary,area_3d_um2=face_area)).to_csv(OUT/"mesh_faces_primary_chart.csv",index=False,float_format="%.17g")
    pd.concat(vertex_tables,ignore_index=True).to_csv(OUT/"atlas_vertices.csv",index=False,float_format="%.17g")
    packed["primary_chart_id"]=primary;packed["primary_uv"]=primary_uv;packed["face_primary_chart_id"]=face_primary;np.savez_compressed(OUT/"surface_atlas_arrays.npz",**packed)
    overlaps=[]
    for i in range(len(charts)):
        for j in range(i+1,len(charts)):
            overlap=np.intersect1d(charts[i]["face_indices"],charts[j]["face_indices"])
            if len(overlap):overlaps.append(dict(chart_a=i+1,chart_b=j+1,shared_faces=len(overlap)))
    pd.DataFrame(overlaps).to_csv(OUT/"atlas_chart_overlaps.csv",index=False)
    coincident=np.unique(np.round(projected,8),axis=0,return_counts=True)[1]
    report=dict(source_csv=str(SOURCE),source_csv_sha256=source_hash,
        approved_detail_mesh_file=str(SURFACE/"st11_poisson_detail_um.ply"),approved_detail_mesh_sha256=mesh_hash,
        mesh_file=str(OUT/"surface_detail_atlas_mesh.ply"),mesh_sha256=hashlib.sha256((OUT/"surface_detail_atlas_mesh.ply").read_bytes()).hexdigest(),
        exact_coordinate_cleanup=mesh_cleanup,
        source_points=len(points),projected_points=len(projected),dropped_nuclei=0,
        projection_method="Euclidean nearest point on the complete triangle mesh; conservative bounding-sphere pruning",
        original_positions_unchanged=True,nearest_projection_bruteforce_check_points=80,nearest_projection_bruteforce_maximum_error_um=brute_error,
        barycentric_xyz_reconstruction_maximum_error_um=float(roundtrip),projection_distance_um_percentiles=np.percentile(distance,[0,50,90,95,99,100]).tolist(),
        coincident_projection_groups_at_1e_minus8_um=int(np.count_nonzero(coincident>1)),
        chart_count=len(charts),parameterization="Positive mean-value convex-combination map with arc-length circular boundary",
        chart_uv_units="dimensionless",face_graph_cover_radius_um=float(minimum.max()),chart_initial_geodesic_radius_um=radius,
        chart_seeds_face_indices=seeds,all_mesh_faces_covered=True,face_coverage_minimum=int(cover.min()),face_coverage_maximum=int(cover.max()),
        total_chart_nucleus_memberships=len(membership),primary_chart_rows=len(points),primary_chart_faces=len(faces),uv_to_3d_roundtrip_maximum_error_um=maximum_roundtrip,
        area_metric_maximum_relative_error=maximum_area_error,charts=[c["stats"] for c in charts],
        notes=["All nuclei are retained, including nuclei far from the outer surface. A projection is a geometric association, not proof that a nucleus belongs to the exterior layer.",
            "Multiple internal nuclei can project to the same surface location. Original positions and projection distances remain available.",
            "UV charts are not assumed to preserve area or angles. Use the per-face metric and original 3D triangle geometry for physical measurements.",
            "Chart overlaps duplicate entries by design. Count nuclei by source_index or primary chart, not by summing all chart rows.",
            "Chart construction changes chart boundaries only; the approved detail mesh is not modified."])
    for c in charts:c["stats"]["primary_nuclei"]=int(np.count_nonzero(primary==c["stats"]["chart_id"]))
    default_chart=int(np.argmax([c["stats"]["primary_nuclei"] for c in charts]))
    payload=dict(format="nuclear_surface_atlas",version=1,units="um",uv_units="dimensionless",index_base=0,
        mesh_vertices=vertices.tolist(),mesh_faces=faces.tolist(),working_face_to_original=face_to_original.tolist(),nucleus_ids=table.nucleus_id.tolist(),original_xyz=points.tolist(),
        projected_xyz=projected.tolist(),projection_distance=distance.tolist(),face_index=face_ids.tolist(),barycentric=bary.tolist(),
        surface_fitting_candidate=sample_flags.astype(int).tolist(),projection_coincident_count=coincident_counts[coincident_inverse].tolist(),primary_chart_id=primary.tolist(),primary_uv=primary_uv.tolist(),face_primary_chart_id=face_primary.tolist(),default_chart=default_chart,
        charts=charts,mesh_cleanup=mesh_cleanup,provenance=dict(source_csv_sha256=source_hash,
            approved_detail_mesh_sha256=mesh_hash,atlas_mesh_sha256=report["mesh_sha256"]))
    (OUT/"surface_atlas.json").write_text(json.dumps(payload,separators=(",",":"),allow_nan=False),encoding="utf-8")
    (OUT/"projection_atlas_validation.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==source_hash
    assert hashlib.sha256((SURFACE/"st11_poisson_detail_um.ply").read_bytes()).hexdigest()==mesh_hash
    print("COMPLETE",OUT,"memberships",len(membership),"maximum roundtrip",maximum_roundtrip,flush=True)


if __name__=="__main__":main()
