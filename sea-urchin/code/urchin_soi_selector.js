/* Local mesh-edge ring + side-seed selection. No segmentation or geometry edits. */
class SOIHeap{
 constructor(){this.a=[];}
 push(cost,node){const a=this.a;let i=a.length;a.push([cost,node]);while(i){const p=(i-1)>>1;if(a[p][0]<cost||(a[p][0]===cost&&a[p][1]<=node))break;a[i]=a[p];i=p;}a[i]=[cost,node];}
 pop(){const a=this.a,out=a[0],last=a.pop();if(a.length){let i=0;while(true){let j=i*2+1;if(j>=a.length)break;if(j+1<a.length&&(a[j+1][0]<a[j][0]||(a[j+1][0]===a[j][0]&&a[j+1][1]<a[j][1])))j++;if(a[j][0]>last[0]||(a[j][0]===last[0]&&a[j][1]>=last[1]))break;a[i]=a[j];i=j;}a[i]=last;}return out;}
 get length(){return this.a.length;}
}
function soiArray(text,Type){const bytes=Uint8Array.from(atob(text),c=>c.charCodeAt(0));return new Type(bytes.buffer);}
class SOIGeometry{
 constructor(m){
  this.m=m;this.v=soiArray(m.vertices,Float64Array);this.f=soiArray(m.faces,Uint32Array);this.p=new Float64Array(this.v.length);
  for(let i=0;i<this.p.length;i++)this.p[i]=this.v[i]-m.center[i%3];
  this.offset=soiArray(m.vertex_offsets,Uint32Array);this.neighbor=soiArray(m.vertex_neighbors,Uint32Array);this.length=soiArray(m.vertex_lengths,Float64Array);
  this.fn=soiArray(m.face_neighbors,Int32Array);this.fk=soiArray(m.face_edge_keys,Uint32Array);
  this.box=soiArray(m.bvh_boxes,Float64Array);this.child=soiArray(m.bvh_children,Int32Array);this.start=soiArray(m.bvh_start,Int32Array);this.count=soiArray(m.bvh_count,Int32Array);this.order=soiArray(m.bvh_faces,Uint32Array);
 }
 point(i){return [this.p[3*i],this.p[3*i+1],this.p[3*i+2]];}
 nearest(o,d,only=null){
  let best=Infinity,face=-1,bary=null;const stack=[0],p=this.p,f=this.f,box=this.box;
  while(stack.length){const n=stack.pop(),b=n*6;let near=0,far=best;
   for(let k=0;k<3;k++){if(Math.abs(d[k])<1e-16){if(o[k]<box[b+k]||o[k]>box[b+3+k]){far=-1;break;}}else{let a=(box[b+k]-o[k])/d[k],c=(box[b+3+k]-o[k])/d[k];if(a>c)[a,c]=[c,a];near=Math.max(near,a);far=Math.min(far,c);}}
   if(far<near)continue;
   if(!this.count[n]){stack.push(this.child[2*n+1],this.child[2*n]);continue;}
   for(let z=this.start[n];z<this.start[n]+this.count[n];z++){
    const id=this.order[z];if(only&&!only[id])continue;const a=3*f[3*id],b=3*f[3*id+1],c=3*f[3*id+2];
    const x1=p[b]-p[a],y1=p[b+1]-p[a+1],z1=p[b+2]-p[a+2],x2=p[c]-p[a],y2=p[c+1]-p[a+1],z2=p[c+2]-p[a+2];
    const px=d[1]*z2-d[2]*y2,py=d[2]*x2-d[0]*z2,pz=d[0]*y2-d[1]*x2,det=x1*px+y1*py+z1*pz;
    if(Math.abs(det)<1e-16)continue;const tx=o[0]-p[a],ty=o[1]-p[a+1],tz=o[2]-p[a+2],inv=1/det,u=(tx*px+ty*py+tz*pz)*inv;
    if(u<-1e-10||u>1+1e-10)continue;const qx=ty*z1-tz*y1,qy=tz*x1-tx*z1,qz=tx*y1-ty*x1,v=(d[0]*qx+d[1]*qy+d[2]*qz)*inv;
    if(v<-1e-10||u+v>1+1e-10)continue;const t=(x2*qx+y2*qy+z2*qz)*inv;
    if(t>=0&&t<best){best=t;face=id;bary=[1-u-v,u,v];}
   }
  }
  return face<0?null:{face,point:o.map((x,k)=>x+best*d[k]),distance:best,bary};
 }
 path(a,b,blocked=new Set()){
  if(a===b)return[a];const n=this.m.vertices_count,dist=new Float64Array(n);dist.fill(Infinity);const prev=new Int32Array(n);prev.fill(-1);const heap=new SOIHeap();dist[a]=0;heap.push(0,a);
  while(heap.length){const [cost,u]=heap.pop();if(cost!==dist[u])continue;if(u===b)break;
   for(let k=this.offset[u];k<this.offset[u+1];k++){const v=this.neighbor[k];if(v!==b&&v!==a&&blocked.has(v))continue;const next=cost+this.length[k];if(next<dist[v]-1e-12){dist[v]=next;prev[v]=u;heap.push(next,v);}}
  }
  if(!Number.isFinite(dist[b]))return null;const result=[];for(let u=b;u>=0;u=prev[u]){result.push(u);if(u===a)break;}return result.reverse();
 }
 split(path){
  if(path.length<4||path[0]!==path[path.length-1])throw Error("Close the boundary ring first");
  const ring=path.slice(0,-1);if(new Set(ring).size!==ring.length)throw Error("Boundary repeats a vertex");const cuts=new Set(),n=this.m.vertices_count;
  for(let i=0;i<ring.length;i++){const a=ring[i],b=ring[(i+1)%ring.length];let valid=false;for(let k=this.offset[a];k<this.offset[a+1];k++)if(this.neighbor[k]===b){valid=true;break;}if(!valid)throw Error("Boundary leaves the surface edge graph");cuts.add(Math.min(a,b)*n+Math.max(a,b));}
  const labels=new Int32Array(this.m.faces_count);labels.fill(-1);const queue=new Int32Array(labels.length),sizes=[];
  for(let seed=0;seed<labels.length;seed++)if(labels[seed]<0){const label=sizes.length;let head=0,tail=1;queue[0]=seed;labels[seed]=label;while(head<tail){const u=queue[head++];for(let k=3*u;k<3*u+3;k++){const v=this.fn[k];if(v>=0&&!cuts.has(this.fk[k])&&labels[v]<0){labels[v]=label;queue[tail++]=v;}}}sizes.push(tail);}
  if(sizes.length!==2)throw Error(`Boundary creates ${sizes.length} regions; adjust it to one simple ring`);
  return {labels,sizes};
 }
}
globalThis.UrchinSOIGeometry=SOIGeometry;

async function startSOI(){
 const $=id=>document.getElementById(id),viewport=$("viewport");
 const packed=Uint8Array.from(atob(modelPacked),c=>c.charCodeAt(0));
 const m=JSON.parse(await new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"))).text());
 const G=new SOIGeometry(m),T=THREE,scene=new T.Scene();scene.background=new T.Color("#0c141c");
 const renderer=new T.WebGLRenderer({antialias:true,powerPreference:"high-performance"});renderer.setPixelRatio(Math.min(devicePixelRatio||1,2));renderer.outputColorSpace=T.SRGBColorSpace;renderer.toneMapping=T.ACESFilmicToneMapping;renderer.toneMappingExposure=1.1;
 renderer.domElement.setAttribute("aria-label","SOI surface selection canvas");viewport.append(renderer.domElement);
 const radius=Math.hypot(...[0,1,2].map(k=>{let lo=Infinity,hi=-Infinity;for(let i=k;i<G.p.length;i+=3){lo=Math.min(lo,G.p[i]);hi=Math.max(hi,G.p[i]);}return hi-lo;}))*.56;
 const camera=new T.OrthographicCamera(-radius,radius,radius,-radius,.01,m.span*40);camera.up.set(0,0,1);
 const orbit=new OrbitControls(camera,renderer.domElement);orbit.enableDamping=false;orbit.screenSpacePanning=true;
 const normal=soiArray(m.normals,Float32Array),pos=new Float32Array(G.f.length*3),norm=new Float32Array(pos.length),colors=new Float32Array(pos.length);
 for(let i=0;i<G.f.length;i++){const v=G.f[i];for(let k=0;k<3;k++){pos[3*i+k]=G.p[3*v+k];norm[3*i+k]=normal[3*v+k];}}
 const geo=new T.BufferGeometry();geo.setAttribute("position",new T.BufferAttribute(pos,3));geo.setAttribute("normal",new T.BufferAttribute(norm,3));geo.setAttribute("color",new T.BufferAttribute(colors,3));
 const material=new T.MeshStandardMaterial({vertexColors:true,roughness:.9,metalness:0,side:T.DoubleSide,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1});const surface=new T.Mesh(geo,material);scene.add(surface);
 const soloGeo=new T.BufferGeometry();soloGeo.setAttribute("position",geo.attributes.position);soloGeo.setAttribute("normal",geo.attributes.normal);soloGeo.setAttribute("color",geo.attributes.color);const soloMesh=new T.Mesh(soloGeo,material);soloMesh.visible=false;scene.add(soloMesh);
 scene.add(new T.HemisphereLight(0xe5f2ff,0x202b36,1.1));const key=new T.DirectionalLight(0xffffff,2.2);key.position.set(m.span*.5,-m.span,m.span*1.7);scene.add(key);const fill=new T.DirectionalLight(0xa0bad1,.8);fill.position.set(-m.span,m.span*.3,m.span*.4);scene.add(fill);
 const projected=soiArray(m.projected_xyz,Float64Array),pn=soiArray(m.projected_normals,Float32Array),pf=soiArray(m.nucleus_face_indices,Uint32Array);
 const pointPos=new Float32Array(projected.length),pointColors=new Float32Array(projected.length);
 for(let i=0;i<pointPos.length;i++)pointPos[i]=projected[i]-m.center[i%3]+pn[i]*.35;
 const pointGeo=new T.BufferGeometry();pointGeo.setAttribute("position",new T.BufferAttribute(pointPos,3));pointGeo.setAttribute("color",new T.BufferAttribute(pointColors,3));
 const points=new T.Points(pointGeo,new T.PointsMaterial({size:2.5,sizeAttenuation:false,vertexColors:true,depthTest:true,depthWrite:false}));scene.add(points);
 const line=new T.Line(new T.BufferGeometry(),new T.LineBasicMaterial({color:0xa2e3e8,depthTest:true}));scene.add(line);
 const pins=new T.Points(new T.BufferGeometry(),new T.PointsMaterial({color:0xd8f8fa,size:6,sizeAttenuation:false,depthTest:true}));scene.add(pins);
 const seedMarker=new T.Points(new T.BufferGeometry(),new T.PointsMaterial({color:0xffffff,size:9,sizeAttenuation:false,depthTest:true}));seedMarker.visible=false;scene.add(seedMarker);
 const gray=new T.Color("#a1acb7"),cyan=new T.Color("#68bac8"),dotGray=new T.Color("#6d8da6"),dotCyan=new T.Color("#c1f4f4");
 let S={anchors:[],path:[],closed:false,seedFace:null,seedPoint:null},history=[],split=null,selected=new Uint8Array(m.faces_count),mode="boundary",down=null,ready=false;
 const isQA=new URL(location.href).searchParams.get("qa")==="1";
 const initialSOI=typeof embeddedSavedSOI==="undefined"?null:embeddedSavedSOI;
 const storageKey="urchin-ring-seed:"+m.mesh_sha256+(isQA?":qa":"")+(initialSOI?":saved:"+initialSOI.source_selection_sha256:""),ray=new T.Raycaster(),ndc=new T.Vector2();
 const status=text=>{$("status").textContent=text;};
 function render(){renderer.render(scene,camera);}
 function cameraState(){return {position:camera.position.toArray(),up:camera.up.toArray(),target:orbit.target.toArray(),zoom:camera.zoom};}
 function persist(){try{localStorage.setItem(storageKey,JSON.stringify({mesh_sha256:m.mesh_sha256,state:S,camera:cameraState()}));}catch{}}
 function restoreSavedSOI(){
  if(!initialSOI)return;
  if(initialSOI.mesh_sha256!==m.mesh_sha256||initialSOI.nuclei_sha256!==m.nuclei_sha256)throw Error("Saved SOI belongs to a different source dataset");
  const ring=initialSOI.boundary_vertex_indices,path=ring.concat(ring[0]),cut=G.split(path),seed=initialSOI.seed_face_index;
  if(!Number.isInteger(seed)||seed<0||seed>=m.faces_count)throw Error("Saved SOI has an invalid seed face");
  const label=cut.labels[seed],ids=[];
  for(let i=0;i<cut.labels.length;i++)if(cut.labels[i]===label)ids.push(i);
  const expected=initialSOI.selected_face_indices;
  if(ids.length!==expected.length||ids.some((x,i)=>x!==expected[i]))throw Error("Saved SOI boundary and selected faces disagree");
  const nucleusIds=[];for(let i=0;i<pf.length;i++)if(cut.labels[pf[i]]===label)nucleusIds.push(m.nucleus_ids[i]);
  if(nucleusIds.length!==initialSOI.selected_nucleus_ids.length||nucleusIds.some((x,i)=>x!==initialSOI.selected_nucleus_ids[i]))throw Error("Saved SOI nucleus associations disagree");
  // The original seed face is exact. Its centroid locates the display marker;
  // the original click's sub-face coordinates were not stored in the record.
  S={anchors:[],path,closed:true,seedFace:seed,seedPoint:[0,1,2].map(k=>[0,1,2].reduce((sum,j)=>sum+G.p[3*G.f[3*seed+j]+k],0)/3)};
  mode="seed";$("name").value=initialSOI.display_name;$("solo").checked=false;
  if(initialSOI.camera){const c=initialSOI.camera;camera.position.fromArray(c.position);camera.up.fromArray(c.up);orbit.target.fromArray(c.target);camera.zoom=c.zoom;camera.updateProjectionMatrix();orbit.update();}
  $("saved").textContent=`Loaded ${initialSOI.display_name} · original saved boundary and region`;
  viewport.dataset.savedSelection=initialSOI.display_name;
 }
 function remember(){history.push(JSON.parse(JSON.stringify(S)));if(history.length>60)history.shift();}
 function resetCamera(value="oblique"){
  const dirs={oblique:[.9,-1.4,.85],front:[0,-2.5,.001],back:[0,2.5,.001],top:[.001,0,2.5],bottom:[.001,0,-2.5]};
  camera.up.set(0,0,1);if(value==="top"||value==="bottom")camera.up.set(0,1,0);orbit.target.set(0,0,0);camera.position.set(...dirs[value]).multiplyScalar(m.span);camera.zoom=1;camera.updateProjectionMatrix();orbit.update();render();
 }
 function update(){
  selected.fill(0);let count=0,nuclei=0;
  if(S.closed){split=G.split(S.path);if(S.seedFace!==null){const label=split.labels[S.seedFace];for(let i=0;i<selected.length;i++)if(split.labels[i]===label){selected[i]=1;count++;}}}else split=null;
  for(let i=0;i<selected.length;i++){const c=selected[i]?cyan:gray;for(let k=0;k<3;k++)colors.set([c.r,c.g,c.b],9*i+3*k);}geo.attributes.color.needsUpdate=true;
  for(let i=0;i<pf.length;i++){const yes=selected[pf[i]];if(yes)nuclei++;const c=yes?dotCyan:dotGray;pointColors.set([c.r,c.g,c.b],3*i);}pointGeo.attributes.color.needsUpdate=true;
  const indexes=[];for(let i=0;i<selected.length;i++)if(selected[i])indexes.push(3*i,3*i+1,3*i+2);soloGeo.setIndex(indexes);
  if(!count)$("solo").checked=false;surface.visible=!$("solo").checked;soloMesh.visible=$("solo").checked;
  if($("solo").checked){const idx=[];for(let i=0;i<pf.length;i++)if(selected[pf[i]])idx.push(i);pointGeo.setIndex(idx);}else pointGeo.setIndex(null);
  const lp=S.path.flatMap(i=>G.point(i));line.geometry.dispose();line.geometry=new T.BufferGeometry();line.geometry.setAttribute("position",new T.Float32BufferAttribute(lp,3));
  pins.geometry.dispose();pins.geometry=new T.BufferGeometry();pins.geometry.setAttribute("position",new T.Float32BufferAttribute(S.anchors.flatMap(i=>G.point(i)),3));
  seedMarker.geometry.dispose();seedMarker.geometry=new T.BufferGeometry();seedMarker.geometry.setAttribute("position",new T.Float32BufferAttribute(S.seedPoint||[],3));
  $("close-ring").disabled=S.closed||S.anchors.length<3;$("seed-mode").disabled=!S.closed;$("flip-side").disabled=!count;$("undo").disabled=!history.length;$("solo").disabled=!count;$("save").disabled=!count;$("download").disabled=!count;
  $("boundary-mode").classList.toggle("active",mode==="boundary");$("seed-mode").classList.toggle("active",mode==="seed");
  if(count)status(`SOI: ${count.toLocaleString()} faces · ${nuclei.toLocaleString()} associated nuclei · one connected region`);
  else if(S.closed)status("Ring closed · click the side to keep in Seed mode");
  else status(`Boundary: ${S.anchors.length} points · click on the surface · drag to rotate`);
  viewport.dataset.selectedFaces=String(count);viewport.dataset.selectedNuclei=String(nuclei);viewport.dataset.ringVertices=String(S.closed?S.path.length-1:S.path.length);
  persist();render();
 }
 function hitAt(event){const r=renderer.domElement.getBoundingClientRect();ndc.set((event.clientX-r.left)/r.width*2-1,-(event.clientY-r.top)/r.height*2+1);ray.setFromCamera(ndc,camera);return G.nearest(ray.ray.origin.toArray(),ray.ray.direction.toArray(),$("solo").checked?selected:null);}
 function addBoundary(hit){
  if(S.closed){status("Ring is closed · use Seed, Undo or Clear");return;}
  let nearest=-1,dist=Infinity;for(let k=0;k<3;k++){const id=G.f[3*hit.face+k],p=G.point(id),d=p.reduce((s,x,j)=>s+(x-hit.point[j])**2,0);if(d<dist){dist=d;nearest=id;}}
  if(S.anchors.length&&nearest===S.anchors[0]){if(S.anchors.length>=3)closeRing();return;}
  if(S.path.includes(nearest)){status("This point is already on the boundary · choose another point or Undo");return;}
  const segment=S.path.length?G.path(S.path[S.path.length-1],nearest,new Set(S.path)):[nearest];if(!segment){status("No noncrossing surface path · use Undo and move the last point");return;}
  remember();S.anchors.push(nearest);S.path.push(...(S.path.length?segment.slice(1):segment));$("saved").textContent="";update();
 }
 function closeRing(){
  if(S.closed||S.anchors.length<3)return;const last=S.path[S.path.length-1],first=S.path[0];const segment=G.path(last,first,new Set(S.path));
  if(!segment){status("Could not close without crossing · Undo the last point and try again");return;}
  const path=S.path.concat(segment.slice(1));try{G.split(path);}catch(e){status(e.message);return;}
  remember();S.path=path;S.closed=true;S.seedFace=null;S.seedPoint=null;mode="seed";update();
 }
 function setSeed(hit){
  if(!S.closed){status("Close the ring before choosing its side");return;}
  const cut=new Set();for(let i=0;i<S.path.length-1;i++){const a=S.path[i],b=S.path[i+1];cut.add(Math.min(a,b)*m.vertices_count+Math.max(a,b));}
  for(let k=0;k<3;k++)if(hit.bary[k]<1e-8){const a=G.f[3*hit.face+(k+1)%3],b=G.f[3*hit.face+(k+2)%3];if(cut.has(Math.min(a,b)*m.vertices_count+Math.max(a,b))){status("Place the seed away from the ring");return;}}
  remember();S.seedFace=hit.face;S.seedPoint=hit.point;$("saved").textContent="";update();
 }
 function payload(){if(!S.closed||S.seedFace===null)throw Error("Choose a closed ring and a seed first");return {format:"urchin_ring_seed_soi",version:1,name:$("name").value||"SOI",mesh_sha256:m.mesh_sha256,nuclei_sha256:m.nuclei_sha256,
  boundary_vertex_indices:S.path.slice(0,-1),anchor_vertex_indices:S.anchors,seed_face_index:S.seedFace,
  seed_xyz_um:S.seedPoint.map((x,k)=>x+m.center[k]),camera:cameraState(),is_test:isQA};}
 $("boundary-mode").onclick=()=>{mode="boundary";update();};$("seed-mode").onclick=()=>{mode="seed";update();};$("close-ring").onclick=closeRing;
 $("flip-side").onclick=()=>{if(S.seedFace===null)return;remember();const label=split.labels[S.seedFace];S.seedFace=split.labels.findIndex(x=>x!==label);const ids=Array.from(G.f.slice(3*S.seedFace,3*S.seedFace+3));S.seedPoint=[0,1,2].map(k=>ids.reduce((s,i)=>s+G.p[3*i+k],0)/3);update();};
 $("undo").onclick=()=>{if(!history.length)return;S=history.pop();mode=S.closed?"seed":"boundary";update();};
 $("clear").onclick=()=>{remember();S={anchors:[],path:[],closed:false,seedFace:null,seedPoint:null};mode="boundary";$("saved").textContent="";update();};
 if($("restore-saved"))$("restore-saved").onclick=()=>{remember();restoreSavedSOI();update();};
 $("view").onchange=()=>{resetCamera($("view").value);persist();};$("show-nuclei").onchange=()=>{points.visible=$("show-nuclei").checked;render();};$("solo").onchange=update;
 $("save").onclick=async()=>{try{const p=payload();$("save").disabled=true;status("Saving SOI on D:…");const response=await fetch("/api/soi",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(p)});const result=await response.json();if(!response.ok||!result.ok)throw Error(result.error||"Save failed");update();$("saved").replaceChildren();const a=document.createElement("a");a.href=result.relative_json;a.target="_blank";a.textContent=`Saved on D: · ${result.selected_faces.toLocaleString()} faces · ${result.selected_nuclei.toLocaleString()} nuclei`;$('saved').append(a,document.createTextNode(` · ${result.folder}`));}catch(e){update();status(location.protocol==="file:"?"Open the localhost SOI viewer to save directly on D:, or use Download JSON":e.message);}};
 $("download").onclick=()=>{try{const url=URL.createObjectURL(new Blob([JSON.stringify(payload(),null,2)],{type:"application/json"})),a=document.createElement("a");a.href=url;a.download="st11_ring_seed_soi.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);}catch(e){status(e.message);}};
 renderer.domElement.addEventListener("pointerdown",e=>{if(e.button===0)down={x:e.clientX,y:e.clientY,id:e.pointerId};});
 renderer.domElement.addEventListener("pointerup",e=>{if(!ready||!down||e.pointerId!==down.id)return;const click=Math.hypot(e.clientX-down.x,e.clientY-down.y)<5;down=null;if(!click)return;try{const hit=hitAt(e);if(!hit){status("Click on the surface");return;}if(mode==="boundary")addBoundary(hit);else setSeed(hit);}catch(err){status(err.message);}});
 renderer.domElement.addEventListener("pointercancel",()=>{down=null;});orbit.addEventListener("change",render);orbit.addEventListener("end",()=>{if(ready)persist();});
 function resize(){const w=viewport.clientWidth,h=viewport.clientHeight;renderer.setSize(w,h,false);const aspect=w/Math.max(h,1),half=radius/Math.min(aspect,1);camera.left=-half*aspect;camera.right=half*aspect;camera.top=half;camera.bottom=-half;camera.updateProjectionMatrix();render();}
 new ResizeObserver(resize).observe(viewport);resize();resetCamera();
 restoreSavedSOI();
 try{const saved=JSON.parse(localStorage.getItem(storageKey)||"null");if(saved?.mesh_sha256===m.mesh_sha256){const s=saved.state;if(s.closed)G.split(s.path);S=s;mode=S.closed?"seed":"boundary";if(saved.camera){camera.position.fromArray(saved.camera.position);camera.up.fromArray(saved.camera.up);orbit.target.fromArray(saved.camera.target);camera.zoom=saved.camera.zoom;camera.updateProjectionMatrix();orbit.update();}}}catch{}
 ready=true;document.querySelectorAll("header button,header select,header input").forEach(e=>e.disabled=false);update();document.body.dataset.ready="true";
}
if(typeof document!=="undefined")startSOI().catch(error=>{document.getElementById("status").textContent=`Load failed: ${error.message}`;console.error(error);});
