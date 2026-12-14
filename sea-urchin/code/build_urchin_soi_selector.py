"""Package a fully local 3D ring-and-seed SOI selection tool."""
from pathlib import Path
import base64,gzip,hashlib,json,re
import numpy as np
from urchin_soi_io import ROOT,OUT,model


def array(a,dtype):return base64.b64encode(np.asarray(a,dtype=dtype).tobytes()).decode()


def bvh(v,f,center):
    t=v[f]-center;lo=t.min(1);hi=t.max(1);centers=(lo+hi)/2
    boxes=[];children=[];starts=[];counts=[];ordered=[]
    def build(ids):
        node=len(boxes);boxes.append(np.r_[lo[ids].min(0),hi[ids].max(0)].tolist());children.append([-1,-1]);starts.append(-1);counts.append(0)
        if len(ids)<=8:starts[node]=len(ordered);counts[node]=len(ids);ordered.extend(ids.tolist())
        else:
            axis=int(np.ptp(centers[ids],axis=0).argmax());k=len(ids)//2;part=ids[np.argpartition(centers[ids,axis],k)]
            children[node]=[build(part[:k]),build(part[k:])]
        return node
    build(np.arange(len(f)))
    return dict(bvh_boxes=array(boxes,"<f8"),bvh_children=array(children,"<i4"),bvh_start=array(starts,"<i4"),
                bvh_count=array(counts,"<i4"),bvh_faces=array(ordered,"<u4"))


def classic_libraries():
    folder=ROOT/"results/public_reference_3d/viewer_vendor"
    manifest=json.loads((folder/"three_asset_manifest.json").read_text())
    for item in manifest["assets"]:
        assert hashlib.sha256((folder/item["file"]).read_bytes()).hexdigest()==item["sha256"]
    three=(folder/"three.module.js").read_text(encoding="utf-8")
    match=re.search(r"\bexport\s*\{([^}]+)\}\s*;?\s*$",three);assert match
    names=[]
    for name in match.group(1).split(","):
        parts=re.split(r"\s+as\s+",name.strip());names.append(parts[-1]+":"+parts[0] if len(parts)>1 else parts[0])
    three=three[:match.start()]+"return {"+",".join(names)+"};"
    orbit=(folder/"OrbitControls.js").read_text(encoding="utf-8")
    orbit,n=re.subn(r"import\s*\{([\s\S]*?)\}\s*from\s*['\"]three['\"]\s*;",r"const {\1}=THREE;",orbit,count=1);assert n==1
    orbit,n=re.subn(r"export\s*\{\s*OrbitControls\s*\}\s*;?\s*$","return OrbitControls;",orbit);assert n==1
    return "const THREE=(()=>{\n"+three+"\n})();\nconst OrbitControls=(()=>{\n"+orbit+"\n})();",manifest


def main():
    OUT.mkdir(parents=True,exist_ok=True);m=model();v,f,table=m["v"],m["f"],m["table"]
    center=(v.min(0)+v.max(0))/2;span=float(np.max(np.ptp(v,axis=0)))
    p=table[["projected_x_um","projected_y_um","projected_z_um"]].to_numpy()
    bary=table[[f"barycentric_w{i}" for i in range(3)]].to_numpy();pf=table.mesh_face_index.to_numpy()
    normal=np.einsum("ni,nij->nj",bary,m["normals"][f[pf]])
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-30)
    payload=dict(format="urchin_soi_model",version=1,units="um",vertices_count=len(v),faces_count=len(f),nuclei_count=len(table),center=center.tolist(),span=span,
        mesh_sha256=m["mesh_sha256"],nuclei_sha256=m["nuclei_sha256"],
        vertices=array(v,"<f8"),faces=array(f,"<u4"),normals=array(m["normals"],"<f4"),
        vertex_offsets=array(m["graph"].indptr,"<u4"),vertex_neighbors=array(m["graph"].indices,"<u4"),vertex_lengths=array(m["graph"].data,"<f8"),
        face_neighbors=array(m["neighbor"],"<i4"),face_edge_keys=array(m["face_keys"],"<u4"),
        nucleus_ids=table.nucleus_id.tolist(),projected_xyz=array(p,"<f8"),original_xyz=array(table[["x_um","y_um","z_um"]].to_numpy(),"<f8"),
        projected_normals=array(normal,"<f4"),nucleus_face_indices=array(pf,"<u4"),**bvh(v,f,center))
    packed=base64.b64encode(gzip.compress(json.dumps(payload,separators=(",",":"),allow_nan=False).encode(),mtime=0)).decode()
    libraries,manifest=classic_libraries()
    runtime=(ROOT/"urchin_soi_selector.js").read_text(encoding="utf-8")
    page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sea urchin SOI selector</title>
<style>:root{color-scheme:dark;font:14px system-ui;background:#0c141c;color:#d7e6ef}*{box-sizing:border-box}body{margin:0;height:100dvh;display:flex;flex-direction:column;overflow:hidden}header{padding:10px 14px;flex:none}.controls{display:flex;gap:7px;align-items:center;flex-wrap:wrap}button,select,input[type=text]{font:inherit;color:inherit;background:#203140;border:1px solid #4b6579;border-radius:4px;padding:6px 9px;min-height:32px}button{cursor:pointer}button:disabled{opacity:.4;cursor:default}input[type=text]{width:115px}label{white-space:nowrap}.status{font-size:13px;color:#adc4d3;padding-top:7px;min-height:23px;overflow-wrap:anywhere}#viewport{flex:1;min-height:0;position:relative}canvas{display:block;width:100%;height:100%;touch-action:none}#saved a{color:#a8e7e8}#saved{font-size:12px;overflow-wrap:anywhere}#seed-mode{border-color:#709b9e}button.active{background:#245665;border-color:#9bd8dd}input[type=checkbox]{accent-color:#8ed1dc}</style></head>
<body><header><div class="controls">
<button id="boundary-mode" class="active" disabled>Boundary</button><button id="close-ring" disabled>Close Ring</button><button id="seed-mode" disabled>Seed</button><button id="flip-side" disabled>Flip Side</button><button id="undo" disabled>Undo</button><button id="clear" disabled>Clear</button>
<select id="view" aria-label="View" disabled><option value="oblique">Oblique</option><option value="front">−Y</option><option value="back">+Y</option><option value="top">+Z</option><option value="bottom">−Z</option></select>
<label><input id="show-nuclei" type="checkbox" checked disabled>Nuclei</label><label><input id="solo" type="checkbox" disabled>Only SOI</label>
<input id="name" type="text" value="SOI" aria-label="SOI name" disabled><button id="save" disabled>Save SOI</button><button id="download" disabled>Download JSON</button>
</div><div id="status" class="status" role="status">Loading…</div><div id="saved"></div></header><main id="viewport" aria-label="3D surface; click boundary points, close the ring, then select a seed; drag to rotate"></main>
<script>__LIBRARIES__</script><script>const modelPacked="__MODEL__";__RUNTIME__</script></body></html>'''
    page=page.replace("__LIBRARIES__",libraries).replace("__MODEL__",packed).replace("__RUNTIME__",runtime)
    target=OUT/"st11_soi_selector.html";target.write_text(page,encoding="utf-8")
    (OUT/"viewer_libraries.js").write_text(libraries,encoding="utf-8")
    provenance=dict(mesh_sha256=m["mesh_sha256"],nuclei_sha256=m["nuclei_sha256"],vertices=len(v),faces=len(f),nuclei=len(table),surface_euler_characteristic=2,
        three_version=manifest["version"],three_integrity_verified=True,source_geometry_unchanged=True,selection="simple mesh-edge ring plus side seed")
    (OUT/"model_provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf-8")
    (OUT/"README.txt").write_text("Surface of interest selector — ring + side seed\n\nRun: python -B serve_urchin_soi.py\nOpen http://127.0.0.1:8930/st11_soi_selector.html\n\n1. In Boundary mode, click points on the actual 3D surface. Drag rotates the model.\n2. Close Ring joins the last point to the first along mesh edges, avoiding the existing path.\n3. Click the desired side in Seed mode. The complete connected side is selected.\n4. Rotate to inspect, use Flip Side if needed, then Save SOI.\n\nThe closed simple ring is cut in the face adjacency graph. This sphere-topology surface splits into exactly two disk regions; the seed chooses one. The server independently recomputes this selection and checks its boundary and topology before saving. No nuclei or geometry are moved. Nuclei in a SOI are associated using their existing nearest-surface face, without distance filtering.\n\nSave SOI writes JSON, selected mesh NPZ/PLY and nucleus CSV under selections on D:. It does not yet flatten the selected SOI. latest_user_soi.json identifies the latest user save. Tests stay in tests and do not replace latest_user_soi.json. The standalone file can export a JSON selection; direct D: saving requires the local server.\n\nThe embedded Three.js r160.1 assets are reused from the already verified official npm package. All rendering and data storage stay local. Source coordinates are preserved as float64; GPU display is float32. Projected nucleus markers have a 0.35 micrometer visualization offset to avoid z-fighting; saved nuclear positions are unchanged.\n",encoding="utf-8")
    print(json.dumps(dict(file=str(target),bytes=target.stat().st_size,**provenance)),flush=True)


if __name__=="__main__":main()
