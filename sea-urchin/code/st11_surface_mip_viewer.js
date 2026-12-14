const $ = id => document.getElementById(id);
const T = THREE;

function decode(text, Type) {
  if (typeof Uint8Array.fromBase64 === 'function') return new Type(Uint8Array.fromBase64(text).buffer);
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let i=0;i<binary.length;i++) bytes[i] = binary.charCodeAt(i);
  return new Type(bytes.buffer);
}

function triangles(positions, indices, textureUV, sourceFaces, normals) {
  const points = new Float32Array(indices.length * 3);
  const normal = new Float32Array(points.length);
  const uv = new Float32Array(indices.length * 2);
  for (let corner = 0; corner < indices.length; corner++) {
    const id = indices[corner];
    const fullCorner = sourceFaces ? 3 * sourceFaces[Math.floor(corner / 3)] + corner % 3 : corner;
    points.set(positions.subarray(3 * id, 3 * id + 3), 3 * corner);
    normal.set(normals ? normals.subarray(3 * id, 3 * id + 3) : [0, 0, 1], 3 * corner);
    uv.set(textureUV.subarray(2 * fullCorner, 2 * fullCorner + 2), 2 * corner);
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.BufferAttribute(points, 3));
  geometry.setAttribute('normal', new T.BufferAttribute(normal, 3));
  geometry.setAttribute('uv', new T.BufferAttribute(uv, 2));
  return geometry;
}

function overlay(points, material, Type) {
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(points.flat(), 3));
  return new Type(geometry, material);
}

function createView(container, geometry, atlas, membraneAtlas, model, halfSize, chart = false) {
  const surfaceOnly = model.surface_only === true;
  const scene = new T.Scene();
  scene.background = new T.Color('#0b1118');
  const camera = new T.OrthographicCamera(-halfSize, halfSize, halfSize, -halfSize, 0.01, 5000);
  const renderer = new T.WebGLRenderer({antialias:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.75));
  if (atlas.image.width > renderer.capabilities.maxTextureSize) throw Error('GPU texture limit is too small');
  renderer.domElement.setAttribute('aria-label', chart ? 'SOI fluorescence chart' : 'Full surface fluorescence');
  container.append(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableRotate = !chart;
  controls.screenSpacePanning = true;
  if (chart) controls.mouseButtons.LEFT = T.MOUSE.PAN;
  const uniforms = {
    atlas:{value:atlas}, low:{value:new T.Vector2(model.levels[0][0] / 255, model.levels[1][0] / 255)},
    membraneAtlas:{value:membraneAtlas}, membraneBand:{value:0},
    high:{value:new T.Vector2(model.levels[0][1] / 255, model.levels[1][1] / 255)},
    gain:{value:new T.Vector2(1,1)}, show:{value:new T.Vector2(1,1)}, isChart:{value:chart},
    surfaceOnly:{value:surfaceOnly},
  };
  const mesh = new T.Mesh(geometry, new T.ShaderMaterial({
    uniforms, side:T.DoubleSide,
    // Let coplanar Voronoi lines pass the depth test on the visible surface.
    polygonOffset:!chart, polygonOffsetFactor:1, polygonOffsetUnits:2,
    vertexShader:`
      uniform bool surfaceOnly;
      varying vec2 tex;
      varying vec3 n;
      void main(){
        tex = uv;
        n = surfaceOnly ? normalize(normalMatrix * normal) : normal;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0);
      }`,
    fragmentShader:`
      uniform sampler2D atlas;
      uniform sampler2D membraneAtlas;
      uniform int membraneBand;
      uniform vec2 low,high,gain,show;
      uniform bool isChart, surfaceOnly;
      varying vec2 tex;
      varying vec3 n;
      void main(){
        vec3 data = texture2D(atlas,tex).rgb;
        if (surfaceOnly) {
          float intensity = pow(clamp((data.r-low.y)/max(high.y-low.y,0.001),0.0,1.0),.85);
          float diffuse = isChart ? 1.0 : abs(dot(normalize(n),normalize(vec3(.36,.52,.78))));
          vec3 base = isChart ? vec3(.045,.065,.083) : vec3(.06,.083,.097) * (.65 + .7*diffuse);
          vec3 green = vec3(.22,1.0,.56) * intensity * (.73 + .27*diffuse);
          gl_FragColor = vec4(clamp(base + green,0.0,1.0),1.0);
          return;
        }
        if (membraneBand > 0) {
          vec3 alternatives = texture2D(membraneAtlas,tex).rgb;
          data.g = membraneBand == 1 ? alternatives.r : membraneBand == 2 ? alternatives.g : alternatives.b;
        }
        float shade = abs(dot(normalize(n),normalize(vec3(.55,-.65,1.0))));
        vec3 base = isChart ? vec3(.045,.065,.083) : vec3(.080,.104,.123) * (.7 + .7*shade);
        if (data.b < .98) { gl_FragColor = vec4(vec3(.25,.29,.33),1.0); return; }
        vec2 signals = pow(clamp((data.rg-low)/(high-low)*gain,0.0,1.0),vec2(.85)) * show;
        vec3 fluorescence = signals.x*vec3(1.0,.23,.68) + signals.y*vec3(.23,1.0,.45);
        gl_FragColor = vec4(clamp(base + .92*fluorescence,0.0,1.0),1.0);
      }`,
  }));
  scene.add(mesh);
  function render() { renderer.render(scene,camera); }
  function reset() {
    if (chart) {
      camera.up.set(0,1,0);
      camera.position.set(0,0,10);
      controls.target.set(0,0,0);
      camera.zoom = 1;
    } else {
      camera.up.fromArray(model.camera.up);
      camera.position.fromArray(model.camera.position);
      controls.target.fromArray(model.camera.target);
      camera.zoom = surfaceOnly ? 1 : model.camera.zoom;
    }
    camera.updateProjectionMatrix();
    controls.update();
    render();
  }
  function resize() {
    const w = container.clientWidth, h = container.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w,h,false);
    const aspect = w / h;
    const half = halfSize / Math.min(1,aspect);
    camera.left = -half * aspect;
    camera.right = half * aspect;
    camera.top = half;
    camera.bottom = -half;
    camera.updateProjectionMatrix();
    render();
  }
  controls.addEventListener('change',render);
  new ResizeObserver(resize).observe(container);
  reset();
  resize();
  return {scene,uniforms,reset,render,camera,mesh,canvas:renderer.domElement};
}

async function start() {
  const data = decode(modelPacked,Uint8Array);
  const model = JSON.parse(await new Response(new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'))).text());
  async function loadAtlas(url) {
    const texture = await new T.TextureLoader().loadAsync(url);
    texture.generateMipmaps = false;
    texture.minFilter = T.LinearFilter;
    texture.magFilter = T.LinearFilter;
    return texture;
  }
  const atlas = await loadAtlas(atlasURL);
  const membraneAtlas = membraneAtlasBase64 ? await loadAtlas('data:image/png;base64,' + membraneAtlasBase64) : atlas;
  const raw = decode(model.vertices,Float32Array);
  const normals = decode(model.normals,Float32Array);
  const faceIndices = decode(model.faces,Uint32Array);
  const atlasUV = decode(model.atlas_uv,Float32Array);
  const bounds = new T.Box3();
  for (let i=0;i<raw.length;i+=3) bounds.expandByPoint(new T.Vector3(raw[i],raw[i+1],raw[i+2]));
  const center = bounds.getCenter(new T.Vector3()).toArray();
  const centered = raw.map((value,i) => value - center[i % 3]);
  const halfSize = bounds.getSize(new T.Vector3()).length() * (model.surface_only ? .515 : .42);
  const whole = createView($('whole'),triangles(centered,faceIndices,atlasUV,null,normals),atlas,membraneAtlas,model,halfSize);
  const voronoiMaterial = new T.LineBasicMaterial({color:0xd3e2f2, transparent:true, opacity:.64, depthWrite:false});
  const voronoiXYZ = decode(model.voronoi_xyz,Float32Array);
  const voronoiGeometry = new T.BufferGeometry();
  voronoiGeometry.setAttribute('position',new T.BufferAttribute(voronoiXYZ.map((value,i) => value - center[i % 3]),3));
  const wholeVoronoi = new T.LineSegments(voronoiGeometry,voronoiMaterial);

  if (model.surface_only) {
    const voronoiToggle = $('showVoronoi');
    function updateVoronoi() {
      wholeVoronoi.visible = voronoiToggle.checked;
      whole.render();
    }
    voronoiToggle.addEventListener('input',updateVoronoi);
    whole.scene.add(wholeVoronoi);
    const frame = $('volumeFrame');
    const depth = decode(model.local_depth,Float32Array);
    const ray = new T.Raycaster();
    const markerGeometry = new T.BufferGeometry();
    const markerPosition = new T.BufferAttribute(new Float32Array(3),3);
    markerGeometry.setAttribute('position',markerPosition);
    const marker = new T.Points(markerGeometry,new T.PointsMaterial({
      color:0x99f3ff,size:9,sizeAttenuation:false,depthTest:false
    }));
    marker.frustumCulled = false;
    marker.visible = false;
    whole.scene.add(marker);
    let linkedPoint;
    let pointerStart;
    const sendVolume = message => frame.contentWindow?.postMessage(message,'*');
    function syncVolume() {
      sendVolume({type:'st11-volume-layout',paired:true});
      sendVolume(linkedPoint ? {type:'st11-volume-point',...linkedPoint} : {type:'st11-volume-clear'});
    }
    window.addEventListener('message',event=>{
      if (event.source===frame.contentWindow && event.data?.type==='st11-volume-ready') syncVolume();
    });
    whole.canvas.addEventListener('pointerdown',event=>{
      pointerStart=event.button===0 ? [event.clientX,event.clientY] : null;
    });
    whole.canvas.addEventListener('pointerup',event=>{
      const pressed=pointerStart;
      pointerStart=null;
      if (!pressed || Math.hypot(event.clientX-pressed[0],event.clientY-pressed[1])>4) return;
      const box=whole.canvas.getBoundingClientRect();
      ray.setFromCamera(new T.Vector2(
        2*(event.clientX-box.left)/box.width-1,
        1-2*(event.clientY-box.top)/box.height
      ),whole.camera);
      const hit=ray.intersectObject(whole.mesh,false)[0];
      if (!hit) return;

      const ids=Array.from(faceIndices.subarray(hit.faceIndex*3,hit.faceIndex*3+3));
      const triangle=new T.Triangle(...ids.map(id=>new T.Vector3().fromArray(centered,id*3)));
      const weights=triangle.getBarycoord(hit.point,new T.Vector3()).toArray();
      const normal=new T.Vector3();
      let offset=0;
      ids.forEach((id,i)=>{
        normal.addScaledVector(new T.Vector3().fromArray(normals,id*3),weights[i]);
        offset+=depth[id]*weights[i];
      });
      const sampled=hit.point.clone().addScaledVector(normal.normalize(),offset).toArray()
        .map((position,i)=>(position+center[i])/model.voxel_xyz_um[i]);
      const ijk=sampled.map(Math.round);
      markerPosition.setXYZ(0,hit.point.x,hit.point.y,hit.point.z);
      markerPosition.needsUpdate=true;
      marker.visible=true;
      if (ijk.every((value,i)=>value>=0 && value<model.source_xyz[i])) {
        const [x,y,z]=sampled;
        linkedPoint={x,y,z};
        $('compareHint').value=`Source X ${ijk[0]} · Y ${ijk[1]} · ImageJ Z ${ijk[2]+1}`;
      } else {
        linkedPoint=undefined;
        $('compareHint').value='The sampling center is outside the acquired stack.';
      }
      syncVolume();
      whole.render();
    });

    $('reset').addEventListener('click',whole.reset);
    voronoiToggle.disabled = $('reset').disabled = false;
    updateVoronoi();
    $('status').hidden = true;

    const status = $('volumeStatus');
    try {
      const source = $('rawVolumeData');
      const packed = decode(source.textContent.trim(),Uint8Array);
      const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'));
      frame.srcdoc = await new Response(stream).text();
      status.hidden = true;
      source.remove();
    } catch (error) {
      status.textContent = `Could not load original 3D: ${error.message}`;
    }
    return;
  }

  const chartFaces = decode(model.chart_faces,Uint32Array);
  const sourceFaces = decode(model.chart_source_faces,Uint32Array);
  const chartUV = decode(model.chart_uv,Float32Array);
  const xy = new Float32Array(chartUV.length / 2 * 3);
  for (let i=0;i<chartUV.length;i+=2) xy.set(chartUV.subarray(i,i+2),i/2*3);
  const chart = createView($('chart'),triangles(xy,chartFaces,atlasUV,sourceFaces,null),atlas,membraneAtlas,model,1.08,true);

  const chartToWhole = new Uint32Array(xy.length / 3);
  for (let i=0;i<chartFaces.length;i++) chartToWhole[chartFaces[i]]=faceIndices[sourceFaces[Math.floor(i/3)]*3+i%3];
  const border = model.boundary.concat(model.boundary[0]);
  const borderMaterial = new T.LineBasicMaterial({color:0x8acbdc, depthWrite:false});
  const wholeBorder = overlay(border.map(i => {
    const v=chartToWhole[i];
    return [0,1,2].map(k => centered[3*v+k] + .25 * normals[3*v+k]);
  }),borderMaterial,T.Line);
  const chartBorder = overlay(border.map(i => [xy[3*i],xy[3*i+1],.03]),borderMaterial,T.Line);
  const diagram = [];
  for (const line of model.voronoi_lines) {
    for (let i=1;i<line.length;i++) diagram.push([...line[i-1],.025],[...line[i],.025]);
  }
  const chartVoronoi = overlay(diagram,voronoiMaterial,T.LineSegments);
  const nuclei = overlay(model.nucleus_uv.map(p => [...p,.04]),new T.PointsMaterial({color:0xe5f6ff,size:3,sizeAttenuation:false}),T.Points);
  whole.scene.add(wholeBorder,wholeVoronoi);
  chart.scene.add(chartBorder,chartVoronoi,nuclei);

  function updateOverlays() {
    wholeBorder.visible = chartBorder.visible = $('showBoundary')?.checked ?? false;
    nuclei.visible = $('showNuclei')?.checked ?? false;
    wholeVoronoi.visible = chartVoronoi.visible = $('showVoronoi').checked;
  }

  const membraneControl = $('membraneBand');
  const membraneBands = model.membrane_bands ?? [model.depths[1]];
  const membraneLabels = model.membrane_labels ?? membraneBands.map(
    ([lo,hi],i) => `${lo} to ${hi} µm${i === 0 ? ' (original)' : ''}`
  );
  const membraneStatus = model.membrane_status ?? membraneBands.map(band => band.join(' to ') + ' µm');
  if (membraneAtlasBase64) {
    $('membraneDepth').hidden = false;
    membraneLabels.forEach((label,i) => membraneControl.add(new Option(label,i)));
    membraneControl.value = model.membrane_default;
    $('show405').checked = false;
    $('showVoronoi').checked = false;
    $('gain488').value = 1.5;
  }
  function update() {
    const band = Number(membraneControl.value);
    const mask = [Number($('show405').checked),Number($('show488').checked)];
    const gain = [Number($('gain405').value),Number($('gain488').value)];
    updateOverlays();
    for (const view of [whole,chart]) {
      view.uniforms.membraneBand.value = band;
      view.uniforms.gain.value.set(...gain);
      view.uniforms.show.value.set(...mask);
      view.render();
    }
    $('status').textContent = `${model.native ? 'Native TIFF' : 'Mean-pooled preview · 2× Z, 4× XY'} · 405 normal MIP ${model.depths[0].join(' to ')} µm · 488 ${membraneStatus[band]} · gray: outside acquisition`;
  }
  for (const input of document.querySelectorAll('input')) input.addEventListener('input',update);
  membraneControl.addEventListener('change',update);
  $('reset').addEventListener('click',() => { whole.reset(); chart.reset(); });
  document.querySelectorAll('input,button,select').forEach(input => { input.disabled=false; });
  update();
}

start().catch(error => { $('status').textContent = `Could not load: ${error.message}`; console.error(error); });
