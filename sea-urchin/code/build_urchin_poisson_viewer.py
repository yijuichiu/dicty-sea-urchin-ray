"""Build the offline comparison of closed Poisson reconstructions and the old alpha shell."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/st11_405_full_3d/surface_poisson_trial"
sys.path.insert(0,str(ROOT/"pointcloud_surface_generators/alpha"))
from generate_surface import vertex_colors, camera


def balanced_colors(vertices,faces):
    a,b,c=vertices[faces].transpose(1,0,2)
    normals=np.zeros_like(vertices)
    cross=np.cross(b-a,c-a)
    for corner in faces.T:np.add.at(normals,corner,cross)
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-20)
    key=np.array([.3,-.8,.72]);key/=np.linalg.norm(key)
    fill=np.array([-.7,.32,.55]);fill/=np.linalg.norm(fill)
    shade=np.clip(.38+.43*np.abs(normals@key)+.16*np.abs(normals@fill),0,1)
    rgb=np.rint(shade[:,None]*[194,205,211]).astype(int)
    return [f"rgb({r},{g},{b})" for r,g,b in rgb]


def main():
    models=[("poisson_visibility100_k48","Poisson · detail"),("poisson_visibility60_k24","Poisson · balanced"),("alpha45_baseline","Alpha 45 µm")]
    figure=go.Figure()
    for index,(stem,label) in enumerate(models):
        data=np.load(OUT/f"{stem}.npz");vertices,faces=data["vertices"],data["faces"]
        signed_volume=np.einsum("ij,ij->i",vertices[faces[:,0]],np.cross(vertices[faces[:,1]],vertices[faces[:,2]])).sum()/6
        if signed_volume<0:faces=faces[:,[0,2,1]]
        figure.add_trace(go.Mesh3d(x=vertices[:,0],y=vertices[:,1],z=vertices[:,2],
            i=faces[:,0],j=faces[:,1],k=faces[:,2],vertexcolor=balanced_colors(vertices,faces),
            lighting=dict(ambient=1,diffuse=0,specular=0),visible=index==0,hoverinfo="skip",name=label))
    table=pd.read_csv(OUT/"all_nuclear_centroids.csv")
    figure.add_trace(go.Scatter3d(x=table.x_um,y=table.y_um,z=table.z_um,mode="markers",
        marker=dict(size=2,color="#7898ae",opacity=1),visible=False,customdata=table.nucleus_id,
        hovertemplate="Nucleus %{customdata}<extra></extra>",name="Nuclei"))
    views={"angled":camera((.89,-1.18,.68)),"side":camera((1.45,0,0)),
        "bottom":camera((0,0,-1.45),(0,1,0)),"top":camera((0,0,1.45),(0,1,0))}
    figure.update_layout(template="none",showlegend=False,paper_bgcolor="#0e151d",
        scene=dict(bgcolor="#0e151d",aspectmode="data",camera=views["angled"],xaxis=dict(visible=False),
            yaxis=dict(visible=False),zaxis=dict(visible=False),dragmode="orbit"),
        margin=dict(l=5,r=5,t=5,b=5),uirevision="poisson-comparison")
    script=r'''
const graph=document.getElementById('{plot_id}');
const model=document.getElementById('model'),view=document.getElementById('view');
const surface=document.getElementById('surface'),points=document.getElementById('points'),opacity=document.getElementById('opacity');
const views=__VIEWS__;
function updateLayers(){const active=Number(model.value);Plotly.restyle(graph,{visible:[0,1,2].map(i=>surface.checked&&i===active).concat([points.checked])});}
[model,surface,points].forEach(control=>control.addEventListener('change',updateLayers));
opacity.addEventListener('change',()=>Plotly.restyle(graph,{opacity:Number(opacity.value)},[0,1,2]));
let changing=false;
view.addEventListener('change',async()=>{if(view.value==='custom')return;changing=true;try{await Plotly.relayout(graph,{'scene.camera':views[view.value]});}finally{changing=false;}});
graph.on('plotly_relayout',event=>{if(!changing&&Object.keys(event).some(key=>key.startsWith('scene.camera')))view.value='custom';});
document.getElementById('download').addEventListener('click',()=>{
 const mesh=graph.data[Number(model.value)],n=mesh.x.length,f=mesh.i.length;
 const head=['ply','format binary_little_endian 1.0','comment XYZ in micrometers',`element vertex ${n}`,
 'property double x','property double y','property double z',`element face ${f}`,'property list uchar int vertex_indices','end_header',''].join('\n');
 const buffer=new ArrayBuffer(n*24+f*13),out=new DataView(buffer);let p=0;
 for(let i=0;i<n;i++)for(const axis of ['x','y','z']){out.setFloat64(p,mesh[axis][i],true);p+=8;}
 for(let i=0;i<f;i++){out.setUint8(p++,3);for(const axis of ['i','j','k']){out.setInt32(p,mesh[axis][i],true);p+=4;}}
 const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([head,buffer],{type:'application/octet-stream'}));
 link.download=['st11_poisson_detail_um.ply','st11_poisson_balanced_um.ply','st11_alpha45_um.ply'][Number(model.value)];link.click();setTimeout(()=>URL.revokeObjectURL(link.href),30000);
});
'''.replace("__VIEWS__",json.dumps(views))
    plot=figure.to_html(full_html=False,include_plotlyjs=True,default_height="100%",div_id="poisson-plot",
        config=dict(displayModeBar=False,responsive=True,scrollZoom=True),post_script=script)
    shell='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Surface comparison</title><style>
:root{color-scheme:dark;font:15px system-ui,sans-serif;background:#0e151d;color:#e0eaf5}
body{margin:0;display:flex;flex-direction:column;height:100dvh}header{padding:12px 18px 8px;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
select,button{font:inherit;color:inherit;padding:6px 9px;background:#203040;border:1px solid #435b70;border-radius:4px}label{white-space:nowrap}
main{flex:1;min-height:0;width:100%}main>div{height:100%}
</style></head><body><header>
<select id="model" aria-label="Reconstruction">__MODELS__</select>
<select id="view" aria-label="View"><option value="angled" selected>Oblique</option><option value="side">Side</option><option value="bottom">Bottom (−Z)</option><option value="top">Top (+Z)</option><option value="custom">Custom</option></select>
<label><input id="surface" type="checkbox" checked>Surface</label><label><input id="points" type="checkbox">Nuclei</label>
<select id="opacity" aria-label="Surface opacity"><option value="1">Opaque</option><option value="0.35">Translucent</option><option value="0.12">Faint</option></select>
<button id="download" type="button">Download PLY</button>
</header><main>__PLOT__</main></body></html>'''
    choices="".join(f'<option value="{i}">{label}</option>' for i,(_,label) in enumerate(models))
    page=shell.replace("__MODELS__",choices).replace("__PLOT__",plot)
    (OUT/"st11_405_poisson_comparison.html").write_text(page,encoding="utf-8")
    print(OUT/"st11_405_poisson_comparison.html")


if __name__=="__main__":main()
