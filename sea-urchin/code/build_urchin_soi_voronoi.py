"""Euclidean Voronoi on the existing SOI_001 UV chart, clipped to its boundary.

Exactly coincident projected nuclei share a site; every source ID is retained.
This does not estimate geodesic cells or modify the selected mesh/UV mapping.
"""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"vendor/shapely"))
import shapely
from shapely.geometry import Polygon, MultiPoint, Point, box

OUT=ROOT/"results/st11_405_full_3d/surface_poisson_trial/soi_selection/selections/SOI_001/flattening"


def polygon_parts(g):
    if g.geom_type=="Polygon":return [g]
    return [p for part in g.geoms for p in polygon_parts(part)] if hasattr(g,"geoms") else []


def main():
    sources=[OUT/"selected_soi_conformal_mesh.npz",OUT/"st11_SOI_001_nuclei_2d_3d.csv"]
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    a=np.load(sources[0]);t=pd.read_csv(sources[1],dtype={"nucleus_id":str},float_precision="round_trip")
    xy=t[["soi_u","soi_v"]].to_numpy()
    sites,inverse,counts=np.unique(xy,axis=0,return_inverse=True,return_counts=True)
    domain=Polygon(a["uv"][a["boundary_vertex_indices"]])
    assert domain.is_valid and domain.area>0 and domain.geom_type=="Polygon"
    assert np.max(shapely.distance(shapely.points(xy),domain))<1e-10
    diagram=shapely.voronoi_polygons(MultiPoint(sites),tolerance=0.,extend_to=box(*domain.bounds),ordered=True)
    assert len(diagram.geoms)==len(sites)
    cells=shapely.intersection(np.asarray(diagram.geoms,dtype=object),domain)
    assert shapely.is_valid(cells).all() and (shapely.area(cells)>0).all()
    assert np.max(shapely.distance(shapely.points(sites),cells))<1e-10
    union=shapely.union_all(cells)
    missing=domain.difference(union).area/domain.area
    outside=union.difference(domain).area/domain.area
    overlap=max(0.,(shapely.area(cells).sum()-union.area)/domain.area)
    assert max(missing,outside,overlap)<1e-9
    probes=np.asarray([c.representative_point().coords[0] for c in cells])
    nearest=cKDTree(sites).query(probes)[1]
    own_distance=np.linalg.norm(probes-sites,axis=1)
    nearest_distance=np.linalg.norm(probes-sites[nearest],axis=1)
    nearest_error=float(np.max(own_distance-nearest_distance))
    assert nearest_error<1e-10
    tree=shapely.STRtree(cells)
    neighbors=[[] for _ in sites]
    boundary_flags=[]
    for i,c in enumerate(cells):
        boundary_flags.append(c.boundary.intersection(domain.boundary).length>1e-12)
        for j in tree.query(c):
            if j<=i:continue
            if c.boundary.intersection(cells[j].boundary).length>1e-12:
                neighbors[i].append(int(j));neighbors[j].append(i)
    rows_by_site=[np.flatnonzero(inverse==i) for i in range(len(sites))]
    records=[]
    for i,c in enumerate(cells):
        records.append(dict(site_id=i+1,site_uv=sites[i].tolist(),
                            nucleus_ids=t.nucleus_id.iloc[rows_by_site[i]].tolist(),
                            polygons=[dict(exterior=np.asarray(p.exterior.coords).tolist(),
                                           holes=[np.asarray(h.coords).tolist() for h in p.interiors]) for p in polygon_parts(c)],
                            area_uv2=float(c.area),touches_soi_boundary=bool(boundary_flags[i]),
                            neighbor_site_ids=sorted(j+1 for j in neighbors[i])))
    # Merge duplicate shared edges for a thin, evenly rendered line overlay.
    lines=shapely.union_all(shapely.boundary(cells))
    line_parts=list(lines.geoms) if hasattr(lines,"geoms") else [lines]
    packed_lines=[np.asarray(line.coords).tolist() for line in line_parts]
    result=dict(format="urchin_chart_voronoi",version=1,coordinate_system="SOI_001 dimensionless UV",
                distance_definition="2D Euclidean distance in the existing SLIM chart",
                source_nucleus_ids=t.nucleus_id.tolist(),nucleus_site_ids=(inverse+1).tolist(),
                shared_site_count=int((counts>1).sum()),shared_site_nuclei=int(counts[counts>1].sum()),
                site_count=len(sites),nucleus_count=len(t),cells=records,edge_lines=packed_lines,
                biological_interpretation="Nucleus-based planar territories; not measured cell membrane boundaries or geodesic territories")
    (OUT/"st11_SOI_001_voronoi.json").write_text(json.dumps(result,separators=(",",":"),allow_nan=False),encoding="utf-8")
    # One CSV row per original nucleus, including all co-located IDs.
    summary=t.copy();summary["voronoi_site_id"]=inverse+1
    summary["voronoi_shared_nuclei"]=counts[inverse]
    summary["voronoi_area_uv2"]=shapely.area(cells)[inverse]
    summary["voronoi_touches_soi_boundary"]=np.asarray(boundary_flags)[inverse]
    summary["voronoi_neighbor_sites"]=np.asarray([len(n) for n in neighbors])[inverse]
    summary.to_csv(OUT/"st11_SOI_001_voronoi_nuclei.csv",index=False,float_format="%.17g")
    assert summary.nucleus_id.tolist()==t.nucleus_id.tolist() and len(summary)==2616
    report=dict(status="passed",method="Shapely 2.1.2 / GEOS ordered planar Euclidean Voronoi, intersected with exact SOI UV boundary",
                source_sha256=hashes,all_source_nuclei_retained=True,sites_moved_or_jittered=False,
                site_count=len(sites),nucleus_count=len(t),shared_site_count=result["shared_site_count"],
                shared_site_nuclei=result["shared_site_nuclei"],maximum_nuclei_per_site=int(counts.max()),
                clipped_cell_polygon_parts=sum(len(r["polygons"]) for r in records),
                boundary_cells=int(sum(boundary_flags)),missing_area_fraction=float(missing),
                outside_area_fraction=float(outside),overlap_area_fraction=float(overlap),
                maximum_representative_point_nearest_site_distance_error=nearest_error,
                source_uv_and_xyz_unchanged=True,physical_area_computed=False)
    (OUT/"voronoi_validation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    (OUT/"VORONOI_README.txt").write_text("""SOI_001 planar Voronoi

Uses the existing selected SLIM chart and all 2,616 nuclear IDs. There are
2,422 distinct projected UV sites. 214 nuclei in 20 exactly coincident site
groups share cells. No IDs are removed and no coordinates are jittered.
Site membership is explicit in JSON and the per-nucleus CSV; a shared cell's
area is repeated for each associated ID, so do not sum the per-nucleus column.

Each 2D Euclidean Voronoi polygon is intersected with the original nonconvex
UV boundary. All disconnected polygon parts are retained. Cells touching
the SOI boundary are flagged and should not be treated as full cell areas.
Neighbor relations refer to shared positive-length edges after clipping.

This is Euclidean Voronoi in the UV chart. Conformal mapping does not preserve
distances, so this is not intrinsic/geodesic Voronoi on the 3D tissue and not
a measurement of biological cell membrane boundaries. Areas are UV squared,
not square micrometers. No mesh, UV, nuclear position or segmentation changed.

st11_SOI_001_voronoi.json — all clipped polygon rings and site/ID associations.
st11_SOI_001_voronoi_nuclei.csv — one row per original ID with site properties.
voronoi_validation.json — coverage, overlap, identity and nearest-site checks.
The linked HTML viewer can toggle Voronoi and nuclear points, select the same
nucleus/cell in 2D and 3D, and download both source CSV and Voronoi JSON.
""",encoding="utf-8")
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==hashes[p.name] for p in sources)
    print(json.dumps(report),flush=True)


if __name__=="__main__":main()
