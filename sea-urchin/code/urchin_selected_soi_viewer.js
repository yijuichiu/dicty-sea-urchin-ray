const $=id=>document.getElementById(id),surface=$("surface"),map=$("map");
const bg="#0e151d",config={responsive:true,displayModeBar:false,scrollZoom:true};
const xyz=p=>({x:p.map(a=>a[0]),y:p.map(a=>a[1]),z:p.map(a=>a[2])});
let D,selected=null;
function voronoiCell(i){return D.voronoi?D.voronoi.cells[D.voronoi.nucleus_site_ids[i]-1]:null;}
function voronoiLines(){const x=[],y=[];if(D.voronoi)for(const line of D.voronoi.edge_lines){for(const p of line){x.push(p[0]);y.push(p[1]);}x.push(null);y.push(null);}return {x,y};}
function marker(size=4,scale=true){
  const type=$("color").value;
  if(type==="uniform")return {size,color:"#91adbf",opacity:1};
  const values=type==="distance"?D.projection_distance:D.nucleus_faces.map(i=>D.anisotropy[i]);
  return {size,color:values,cmin:type==="distance"?0:1,cmax:type==="distance"?70:2,colorscale:[[0,"#496b85"],[.5,"#91bfcf"],[1,"#e6eff4"]],opacity:1,showscale:scale,colorbar:{title:{text:type==="distance"?"Projection (µm)":"Anisotropy K",font:{size:11}},thickness:10,len:.6}};
}
function status(extra=""){
  $("status").textContent=selected===null?`SOI 001 · ${D.ids.length.toLocaleString()} nuclei · ${D.voronoi?`${D.voronoi.site_count.toLocaleString()} Voronoi cells · ${D.voronoi.shared_site_count} shared sites`:`${D.faces.length.toLocaleString()} triangles · 0 folds`}`:`Nucleus ${D.ids[selected]} · u ${D.nucleus_uv[selected][0].toFixed(5)}, v ${D.nucleus_uv[selected][1].toFixed(5)} · projection ${D.projection_distance[selected].toFixed(3)} µm · K ${D.anisotropy[D.nucleus_faces[selected]].toFixed(3)}`;
  if(selected!==null&&D.voronoi){const c=voronoiCell(selected);$("status").textContent+=` · Voronoi ${c.site_id} · ${c.nucleus_ids.length} ${c.nucleus_ids.length===1?"nucleus":"nuclei"}${c.touches_soi_boundary?" · boundary cell":""}`;}
  if(extra)$("status").textContent+=` · ${extra}`;
}
function facing(){const n=D.facing;return {eye:{x:n[0]*1.9,y:n[1]*1.9,z:n[2]*1.9},up:Math.abs(n[2])>.92?{x:0,y:1,z:0}:{x:0,y:0,z:1},projection:{type:"orthographic"}};}
async function selection(){
  const p=selected===null?null:D.nucleus_uv[selected];
  await Plotly.restyle(map,{x:[p?[p[0]]:[]],y:[p?[p[1]]:[]]},[3]);
  const cx=[],cy=[];
  if(selected!==null&&D.voronoi)for(const polygon of voronoiCell(selected).polygons)for(const ring of [polygon.exterior,...polygon.holes]){for(const q of ring){cx.push(q[0]);cy.push(q[1]);}cx.push(null);cy.push(null);}
  await Plotly.restyle(map,{x:[cx],y:[cy]},[5]);
  const axes=xyz(selected===null?[]:[D.original_xyz[selected],D.projected_xyz[selected]]);
  await Plotly.restyle(surface,{x:[axes.x],y:[axes.y],z:[axes.z]},[5]);status();
}
async function select(i){if(!Number.isInteger(i)||i<0||i>=D.ids.length)return;selected=i;$("id").value=D.ids[i];await selection();}
async function points(){
  const choice=$("points").value;
  await Plotly.restyle(surface,{visible:choice==="projected"||choice==="both"},[2]);
  await Plotly.restyle(surface,{visible:choice==="original"||choice==="both"},[3]);
}
async function color(){await Plotly.restyle(map,{marker:marker()},[2]);await Plotly.restyle(surface,{marker:marker(2.4,false)},[2]);}
function reset(){
  const xs=D.uv.map(p=>p[0]),ys=D.uv.map(p=>p[1]),mid=[(Math.max(...xs)+Math.min(...xs))/2,(Math.max(...ys)+Math.min(...ys))/2];
  const radius=.57*Math.max(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys));
  return Plotly.relayout(map,{"xaxis.autorange":false,"yaxis.autorange":false,"xaxis.range":[mid[0]-radius,mid[0]+radius],"yaxis.range":[mid[1]-radius,mid[1]+radius]});
}
$("face").addEventListener("click",()=>Plotly.relayout(surface,{"scene.camera":facing()}));
$("reset").addEventListener("click",reset);
$("surfaceVisible").addEventListener("change",()=>Plotly.restyle(surface,{visible:$("surfaceVisible").checked},[0]));
$("context").addEventListener("change",()=>Plotly.restyle(surface,{visible:$("context").checked},[1]));
$("mesh").addEventListener("change",()=>{
  const x=[],y=[];if($("mesh").checked)for(const f of D.faces){for(const i of f.concat(f.slice(0,1))){x.push(D.uv[i][0]);y.push(D.uv[i][1]);}x.push(null);y.push(null);}
  Plotly.restyle(map,{x:[x],y:[y]},[0]);
});
$("points").addEventListener("change",points);$("color").addEventListener("change",color);
$("voronoi").addEventListener("change",()=>Plotly.restyle(map,{visible:$("voronoi").checked},[4,5]));
$("nuclei2d").addEventListener("change",()=>Plotly.restyle(map,{visible:$("nuclei2d").checked},[2]));
$("find").addEventListener("click",()=>{const i=D.ids.indexOf($("id").value.trim());if(i<0){status("ID not in this SOI");return;}select(i);});
$("id").addEventListener("keydown",e=>{if(e.key==="Enter")$("find").click();});
$("clear").addEventListener("click",async()=>{selected=null;$("id").value="";await selection();});
$("download").addEventListener("click",()=>{const url=URL.createObjectURL(new Blob([D.csv],{type:"text/csv;charset=utf-8"})),a=document.createElement("a");a.href=url;a.download="st11_SOI_001_nuclei_2d_3d.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);});
$("download-voronoi").addEventListener("click",()=>{if(!D.voronoi)return;const url=URL.createObjectURL(new Blob([JSON.stringify(D.voronoi)],{type:"application/json"})),a=document.createElement("a");a.href=url;a.download="st11_SOI_001_voronoi.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);});
new ResizeObserver(()=>{if(D){Plotly.Plots.resize(surface);Plotly.Plots.resize(map);}}).observe(document.querySelector("main"));
(async()=>{
  const bytes=Uint8Array.from(atob(packed),c=>c.charCodeAt(0));D=JSON.parse(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).text());
  const mesh=(v,f,colors)=>({type:"mesh3d",...xyz(v),i:f.map(t=>t[0]),j:f.map(t=>t[1]),k:f.map(t=>t[2]),vertexcolor:colors,lighting:{ambient:1,diffuse:0,specular:0},hoverinfo:"skip"});
  const boundary=D.boundary.concat(D.boundary.slice(0,1));
  const custom=D.ids.map((_,i)=>i);
  await Plotly.newPlot(surface,[
    mesh(D.vertices,D.faces,D.vertex_colors),
    {...mesh(D.context_vertices,D.context_faces,D.context_colors),visible:false},
    {type:"scatter3d",...xyz(D.projected_xyz),mode:"markers",marker:marker(2.4,false),customdata:custom,text:D.ids,hovertemplate:"Projected nucleus %{text}<extra></extra>"},
    {type:"scatter3d",...xyz(D.original_xyz),mode:"markers",visible:false,marker:{size:2.4,color:"#637e93",opacity:1},customdata:custom,text:D.ids,hovertemplate:"Original nucleus %{text}<extra></extra>"},
    {type:"scatter3d",...xyz(boundary.map(i=>D.vertices[i])),mode:"lines",line:{width:4,color:"#80b9c5"},hoverinfo:"skip"},
    {type:"scatter3d",x:[],y:[],z:[],mode:"lines+markers",marker:{size:5,color:"#a2f8f5"},line:{width:4,color:"#a2f8f5"},hoverinfo:"skip"}
  ],{paper_bgcolor:bg,showlegend:false,margin:{l:0,r:0,t:0,b:0},scene:{bgcolor:bg,aspectmode:"data",camera:facing(),xaxis:{visible:false},yaxis:{visible:false},zaxis:{visible:false},dragmode:"orbit"},uirevision:"selected-soi-3d"},config);
  await Plotly.newPlot(map,[
    {type:"scatter",x:[],y:[],mode:"lines",line:{color:"#3e5567",width:.5},hoverinfo:"skip"},
    {type:"scatter",x:boundary.map(i=>D.uv[i][0]),y:boundary.map(i=>D.uv[i][1]),mode:"lines",line:{color:"#79a7b9",width:1.2},hoverinfo:"skip"},
    {type:"scatter",x:D.nucleus_uv.map(p=>p[0]),y:D.nucleus_uv.map(p=>p[1]),mode:"markers",marker:marker(),customdata:custom,text:D.ids,hovertemplate:"Nucleus %{text}<br>u %{x:.5f}, v %{y:.5f}<extra></extra>"},
    {type:"scatter",x:[],y:[],mode:"markers",marker:{size:14,color:"#a2f8f5",symbol:"circle-open",line:{width:2}},hoverinfo:"skip"},
    {type:"scatter",...voronoiLines(),visible:!!D.voronoi,mode:"lines",line:{color:"#6d899b",width:.7},hoverinfo:"skip"},
    {type:"scatter",x:[],y:[],visible:!!D.voronoi,mode:"lines",fill:"toself",fillcolor:"rgba(110,214,218,.24)",line:{color:"#a2f8f5",width:2},hoverinfo:"skip"}
  ],{paper_bgcolor:bg,plot_bgcolor:bg,font:{color:"#b9cbd6"},showlegend:false,margin:{l:45,r:25,t:8,b:35},xaxis:{title:"u",showgrid:false,zeroline:false},yaxis:{title:"v",scaleanchor:"x",scaleratio:1,showgrid:false,zeroline:false},dragmode:"pan",uirevision:"selected-soi-2d"},config);
  await reset();
  surface.on("plotly_click",e=>{const p=e.points[0];if([2,3].includes(p.curveNumber))select(p.customdata);});
  map.on("plotly_click",e=>{const p=e.points[0];if(p.curveNumber===2)select(p.customdata);});
  // Also allow picking a cell interior when nuclear markers are hidden.
  let mapDown=null;
  map.addEventListener("pointerdown",e=>{if(e.button===0)mapDown=[e.clientX,e.clientY];});
  map.addEventListener("pointerup",e=>{
    if(!mapDown||Math.hypot(e.clientX-mapDown[0],e.clientY-mapDown[1])>4){mapDown=null;return;}mapDown=null;
    if(!D.voronoi||!$("voronoi").checked)return;
    const r=map.getBoundingClientRect(),l=map._fullLayout,px=e.clientX-r.left-l.xaxis._offset,py=e.clientY-r.top-l.yaxis._offset;
    if(px<0||py<0||px>l.xaxis._length||py>l.yaxis._length)return;
    const u=l.xaxis.p2d(px),v=l.yaxis.p2d(py);let inside=false;
    for(let i=0,j=D.boundary.length-1;i<D.boundary.length;j=i++){const a=D.uv[D.boundary[i]],b=D.uv[D.boundary[j]];if((a[1]>v)!==(b[1]>v)&&u<(b[0]-a[0])*(v-a[1])/(b[1]-a[1])+a[0])inside=!inside;}
    if(!inside)return;
    let nearest=-1,best=Infinity;for(let i=0;i<D.nucleus_uv.length;i++){const p=D.nucleus_uv[i],d=(p[0]-u)**2+(p[1]-v)**2;if(d<best){best=d;nearest=i;}}
    select(nearest);
  });
  $("quality").textContent=`Anisotropy K · median ${D.percentiles[0].toFixed(3)} · 95th percentile ${D.percentiles[2].toFixed(3)} · max ${D.percentiles[4].toFixed(3)} · UV units: dimensionless`;
  document.querySelectorAll("header select,header button,header input").forEach(e=>e.disabled=false);
  if(!D.voronoi){$("voronoi").checked=false;$("voronoi").disabled=true;$("download-voronoi").disabled=true;}
  status();document.body.dataset.ready="true";
})().catch(e=>{$("status").id="error";$("error").textContent=`Load failed: ${e.message}`;console.error(e);});
