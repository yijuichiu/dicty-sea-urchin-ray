(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const config = JSON.parse($('metadata').textContent);
  const volumes = new Map(config.volumes.map(volume => [volume.key, volume]));
  const cache = new Map();
  const volumeCanvas = $('volume');
  const sliceCanvas = $('slice');
  const sliceContext = sliceCanvas.getContext('2d', {alpha:false});
  const gl = volumeCanvas.getContext('webgl2', {alpha:false, antialias:false, preserveDrawingBuffer:true});
  let active, voxels, tissue, volumeVersion = 0;
  let yaw = 25, pitch = -18, distance = 1.95, pointer, drawPending = false;
  let currentSlice, probe, linkedPoint;
  const rad = Math.PI / 180;
  const stage = $('status');
  let intensityWindow, grayscale;

  function showError(error) {
    stage.hidden = false;
    stage.textContent = error.message;
    stage.classList.add('error');
    console.error(error);
  }
  if (!gl) { showError(new Error('3D rendering needs WebGL 2')); return; }

  const vertex = `#version 300 es
void main(){
  vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
  gl_Position=vec4(p*2.0-1.0,0.0,1.0);
}`;
  const fragment = `#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler3D volume;
uniform vec2 resolution;
uniform vec3 extent;
uniform vec2 intensityWindow;
uniform vec2 angles;
uniform float cameraDistance;
uniform float opacity;
uniform int steps;
uniform bool showLinkedPoint;
uniform vec3 linkedPosition;
out vec4 color;
vec3 inverseRotate(vec3 p){
  float cy=cos(angles.x),sy=sin(angles.x),cp=cos(angles.y),sp=sin(angles.y);
  p=vec3(cy*p.x-sy*p.z,p.y,sy*p.x+cy*p.z);
  return vec3(p.x,cp*p.y+sp*p.z,-sp*p.y+cp*p.z);
}
bool intersectBox(vec3 ro,vec3 rd,vec3 lo,vec3 hi,out float enter,out float leave){
  enter=0.0;leave=100.0;
  for(int axis=0;axis<3;axis++){
    if(abs(rd[axis])<1e-7){
      if(ro[axis]<lo[axis]||ro[axis]>hi[axis])return false;
    }else{
      float a=(lo[axis]-ro[axis])/rd[axis],b=(hi[axis]-ro[axis])/rd[axis];
      enter=max(enter,min(a,b));leave=min(leave,max(a,b));
    }
  }
  return leave>enter;
}
void main(){
  vec3 bg=vec3(.031,.047,.067);
  float aspect=resolution.x/resolution.y;
  vec2 uv=gl_FragCoord.xy/resolution*2.0-1.0;
  uv.x*=aspect;
  vec3 ro=inverseRotate(vec3(0.0,0.0,cameraDistance));
  vec3 rd=inverseRotate(normalize(vec3(uv*.34*max(1.0,1.0/aspect),-1.0)));
  vec3 lo=-.5*extent, hi=.5*extent;
  float enter,leave;
  if(!intersectBox(ro,rd,lo,hi,enter,leave)){color=vec4(bg,1.0);return;}
  float ds=(leave-enter)/float(steps);
  float alpha=0.0;
  vec3 acc=vec3(0.0);
  vec3 hue=vec3(.52,.98,.82);
  for(int i=0;i<1024;i++){
    if(i>=steps || alpha>.995)break;
    vec3 p=ro+rd*(enter+(float(i)+.5)*ds);
    vec3 tex=vec3(p.x,-p.y,p.z)/extent+.5;
    float raw=texture(volume,tex).r*255.0;
    float value=clamp((raw-intensityWindow.x)/(intensityWindow.y-intensityWindow.x),0.0,1.0);
    float a=1.0-exp(-opacity*pow(value,1.4)*ds);
    acc+=(1.0-alpha)*a*hue*pow(value,.35);
    alpha+=(1.0-alpha)*a;
  }
  vec3 result=acc+(1.0-alpha)*bg;
  if (showLinkedPoint) {
    vec3 toPoint=linkedPosition-ro;
    float along=dot(toPoint,rd);
    float angle=length(toPoint-along*rd)/max(along,.01);
    float ring=smoothstep(.004,.007,angle)*(1.0-smoothstep(.009,.012,angle));
    result=mix(result,vec3(.60,.95,1.0),ring);
  }
  color=vec4(clamp(result,0.0,1.0),1.0);
}`;

  function shader(type, code) {
    const compiled = gl.createShader(type);
    gl.shaderSource(compiled, code);
    gl.compileShader(compiled);
    if (!gl.getShaderParameter(compiled, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(compiled));
    return compiled;
  }
  let program, uniforms;
  try {
    program = gl.createProgram();
    gl.attachShader(program, shader(gl.VERTEX_SHADER,vertex));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER,fragment));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    uniforms = Object.fromEntries([
      'volume','resolution','extent','intensityWindow','angles','cameraDistance','opacity','steps',
      'showLinkedPoint','linkedPosition'
    ].map(name => [name, gl.getUniformLocation(program,name)]));
    gl.bindVertexArray(gl.createVertexArray());
  } catch (error) { showError(error); return; }

  function drawVolume() {
    if (!active || !tissue || !volumeCanvas.clientWidth) return;
    const w = Math.max(1,Math.min(pointer ? 390 : 620,Math.round(volumeCanvas.clientWidth)));
    const h = Math.max(1,Math.round(w * volumeCanvas.clientHeight / volumeCanvas.clientWidth));
    if (volumeCanvas.width !== w) volumeCanvas.width = w;
    if (volumeCanvas.height !== h) volumeCanvas.height = h;
    const field = active.dim_xyz.map((len,i) => len * active.spacing_xyz[i]);
    const extent = field.map(len => len / Math.max(...field));
    gl.viewport(0,0,w,h);
    gl.useProgram(program);
    gl.uniform1i(uniforms.volume,0);
    gl.uniform2f(uniforms.resolution,w,h);
    gl.uniform3fv(uniforms.extent,extent);
    gl.uniform2fv(uniforms.intensityWindow,intensityWindow);
    gl.uniform2f(uniforms.angles,yaw*rad,pitch*rad);
    gl.uniform1f(uniforms.cameraDistance,distance);
    gl.uniform1f(uniforms.opacity,active.opacity ?? 25);
    const steps = active.xy_bin === 2 ? 760 : active.key === 'whole' ? 430 : 230;
    gl.uniform1i(uniforms.steps,pointer ? 104 : steps);
    const showPoint = linkedPoint && containsPoint(active,linkedPoint);
    gl.uniform1i(uniforms.showLinkedPoint,showPoint ? 1 : 0);
    if (showPoint) {
      const [z0,y0,x0] = active.origin_zyx;
      const bin = active.xy_bin;
      const index = [(linkedPoint.x-x0-(bin-1)/2)/bin,(linkedPoint.y-y0-(bin-1)/2)/bin,linkedPoint.z-z0];
      const position = index.map((x,axis)=>
        ((x+.5)/active.dim_xyz[axis]-.5)*extent[axis]*(axis===1 ? -1 : 1));
      gl.uniform3fv(uniforms.linkedPosition,position);
    }
    gl.drawArrays(gl.TRIANGLES,0,3);
  }
  function scheduleVolume() {
    if (drawPending) return;
    drawPending = true;
    requestAnimationFrame(() => { drawPending = false; drawVolume(); });
  }
  function fitSlice() {
    if (!currentSlice) return;
    const box = $('sliceLayout');
    const ratio = Math.min(box.clientWidth/currentSlice.width,box.clientHeight/currentSlice.height);
    sliceCanvas.style.width = Math.floor(currentSlice.width*ratio) + 'px';
    sliceCanvas.style.height = Math.floor(currentSlice.height*ratio) + 'px';
  }
  function drawSlice() {
    if (!currentSlice) return;
    const {pixels,width,height,x0,y0,bin} = currentSlice;
    if (sliceCanvas.width !== width) sliceCanvas.width = width;
    if (sliceCanvas.height !== height) sliceCanvas.height = height;
    const image = sliceContext.createImageData(width,height);
    for (let i=0;i<pixels.length;i++) {
      const value=grayscale[pixels[i]], j=i*4;
      image.data[j]=image.data[j+1]=image.data[j+2]=value;
      image.data[j+3]=255;
    }
    sliceContext.putImageData(image,0,0);
    const label = bin === 1 ? 'Native XY' : 'XY';
    $('sliceTitle').textContent = active.display_window ? label + ' · ' + intensityWindow.join('–') : label;
    $('probe').value = '';
    if (probe) {
      const x=Math.floor((probe.x-x0)/bin), y=Math.floor((probe.y-y0)/bin);
      if (x>=0&&x<width&&y>=0&&y<height) {
        $('probe').value = 'X '+probe.x+' · Y '+probe.y+' · I '+pixels[y*width+x];
        const arm=Math.max(4,width/100);
        sliceContext.beginPath();
        sliceContext.moveTo(x-arm,y+.5);sliceContext.lineTo(x+arm,y+.5);
        sliceContext.moveTo(x+.5,y-arm);sliceContext.lineTo(x+.5,y+arm);
        sliceContext.lineWidth=Math.max(1,width/480);
        sliceContext.strokeStyle='#60f4c9';
        sliceContext.stroke();
      }
    }
    fitSlice();
  }
  function selectSlice() {
    if (!active || !voxels) return;
    const z=Number($('sliceZ').value);
    const [width,height] = active.dim_xyz;
    const [z0,y0,x0] = active.origin_zyx;
    $('zValue').value=z;
    const start=(z-1-z0)*width*height;
    currentSlice={pixels:voxels.subarray(start,start+width*height),width,height,x0,y0,bin:active.xy_bin};
    drawSlice();
  }
  async function loadBytes(key,total) {
    if (cache.has(key)) return cache.get(key);
    const encoded=$('data-'+key).textContent.trim();
    let packed;
    if (typeof Uint8Array.fromBase64==='function') packed=Uint8Array.fromBase64(encoded);
    else {
      const binary=atob(encoded);
      packed=new Uint8Array(binary.length);
      for(let i=0;i<binary.length;i++) packed[i]=binary.charCodeAt(i);
    }
    const reader=new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip')).getReader();
    const bytes=new Uint8Array(total);
    let offset=0;
    while (true) {
      const {value,done}=await reader.read();
      if (done) break;
      bytes.set(value,offset);
      offset+=value.length;
    }
    if (offset!==total) throw Error('The embedded volume is incomplete.');
    cache.set(key,bytes);
    return bytes;
  }
  async function selectVolume(key) {
    const version=++volumeVersion;
    const region=volumes.get(key);
    stage.classList.remove('error');
    stage.hidden = false;
    stage.textContent = 'Loading…';
    const total=region.dim_xyz.reduce((a,b)=>a*b,1);
    const data=await loadBytes(key,total);
    if (version!==volumeVersion) return;
    if (data.length!==total || Math.max(...region.dim_xyz)>gl.getParameter(gl.MAX_3D_TEXTURE_SIZE))
      throw Error('The volume size does not match the data or exceeds the graphics limit.');
    if (tissue) gl.deleteTexture(tissue);
    tissue=gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_3D,tissue);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
    gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
    for (const axis of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_R])
      gl.texParameteri(gl.TEXTURE_3D,axis,gl.CLAMP_TO_EDGE);
    gl.texImage3D(gl.TEXTURE_3D,0,gl.R8,...region.dim_xyz,0,gl.RED,gl.UNSIGNED_BYTE,data);
    if (gl.getError()!==gl.NO_ERROR) throw Error('The 3D volume could not be allocated.');
    active=region;voxels=data;
    intensityWindow=region.display_window ?? config.display_window;
    const [black,white]=intensityWindow;
    grayscale=Uint8ClampedArray.from({length:256},(_,i)=>
      Math.round(255*Math.pow(Math.min(1,Math.max(0,(i-black)/(white-black))),.85)));
    const slider=$('sliceZ');
    const first=region.origin_zyx[0]+1, last=first+region.dim_xyz[2]-1;
    slider.min=first;slider.max=last;
    if (linkedPoint && containsPoint(region,linkedPoint)) {
      const {x,y,z} = linkedPoint;
      probe={x:Math.round(x),y:Math.round(y)};
      slider.value=Math.round(z)+1;
    } else {
      slider.value=region.initial_z;
    }
    selectSlice();
    scheduleVolume();
    stage.hidden = true;
  }

  function containsPoint(region,point) {
    const [z0,y0,x0] = region.origin_zyx;
    const [nx,ny,nz] = region.dim_xyz;
    const {x,y,z} = {x:Math.round(point.x),y:Math.round(point.y),z:Math.round(point.z)};
    return x>=x0 && x<x0+nx*region.xy_bin && y>=y0 && y<y0+ny*region.xy_bin && z>=z0 && z<z0+nz;
  }

  if (window.parent!==window) {
    window.addEventListener('message',event=>{
      if (event.source!==window.parent) return;
      const request=event.data;
      if (request?.type==='st11-volume-layout') {
        document.documentElement.toggleAttribute('data-paired',request.paired===true);
        return;
      }
      if (request?.type==='st11-volume-clear') {
        linkedPoint=probe=undefined;
        drawSlice();
        scheduleVolume();
        return;
      }
      if (request?.type!=='st11-volume-point') return;
      const {x,y,z}=request;
      if (![x,y,z].every(Number.isFinite) || !containsPoint(volumes.get('whole'),{x,y,z})) return;
      linkedPoint={x,y,z};
      if (!active) return;
      if (!containsPoint(active,linkedPoint)) {
        if ($('dataset').value!=='whole') {
          $('dataset').value='whole';
          selectVolume('whole').catch(showError);
        }
        return;
      }
      probe={x:Math.round(x),y:Math.round(y)};
      $('sliceZ').value=Math.round(z)+1;
      selectSlice();
      scheduleVolume();
    });
    window.parent.postMessage({type:'st11-volume-ready'},'*');
  }

  for (const region of volumes.values()) $('dataset').add(new Option(region.label,region.key));
  $('dataset').addEventListener('change',()=>{ probe=undefined; selectVolume($('dataset').value).catch(showError); });
  $('sliceZ').addEventListener('input',selectSlice);
  $('slice').addEventListener('click',event=>{
    if (!currentSlice) return;
    const box=sliceCanvas.getBoundingClientRect();
    const {width,height,x0,y0,bin}=currentSlice;
    const x=Math.min(width-1,Math.max(0,Math.floor((event.clientX-box.left)*width/box.width)));
    const y=Math.min(height-1,Math.max(0,Math.floor((event.clientY-box.top)*height/box.height)));
    probe={x:x0+x*bin,y:y0+y*bin};
    drawSlice();
  });
  volumeCanvas.addEventListener('pointerdown',event=>{
    pointer={x:event.clientX,y:event.clientY};
    volumeCanvas.setPointerCapture(event.pointerId);
  });
  volumeCanvas.addEventListener('pointermove',event=>{
    if (!pointer) return;
    yaw+=(event.clientX-pointer.x)*.45;
    pitch=Math.max(-88,Math.min(88,pitch+(event.clientY-pointer.y)*.45));
    pointer={x:event.clientX,y:event.clientY};scheduleVolume();
  });
  for (const name of ['pointerup','pointercancel','lostpointercapture'])
    volumeCanvas.addEventListener(name,()=>{pointer=undefined;scheduleVolume();});
  volumeCanvas.addEventListener('wheel',event=>{
    event.preventDefault();
    distance=Math.max(.65,Math.min(4.4,distance*Math.exp(event.deltaY*.001)));
    scheduleVolume();
  },{passive:false});
  new ResizeObserver(scheduleVolume).observe(volumeCanvas);
  new ResizeObserver(fitSlice).observe($('sliceLayout'));
  selectVolume('whole').catch(showError);
})();
