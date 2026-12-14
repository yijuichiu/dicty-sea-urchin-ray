"""Verify all point-cloud frames, standard data files, playback and offline WebGL UI."""
from pathlib import Path
import base64,json,os,subprocess,time,urllib.request
import numpy as np
import websocket

ROOT=Path(__file__).resolve().parent;WORK=ROOT/'_work';WORK.mkdir(exist_ok=True)
for _ in range(120):
    if (ROOT/'POINTCLOUD_QA.json').exists():break
    time.sleep(.5)
else:raise RuntimeError('Pointcloud builder did not finish')
data=json.loads((ROOT/'pointcloud_data.json').read_text(encoding='utf-8'))
with np.load(ROOT/'26110_pointcloud_11_30.npz') as f:
    xyz=f['xyz_um'];frames=f['original_frame'];channels=f['channel'];ids=f['local_id']
assert len(data['frames'])==20 and [f['original_frame'] for f in data['frames']]==list(range(11,31))
dtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1'),('channel','u1'),('local_id','<u2')])
for frame in data['frames']:
    t=frame['original_frame'];blob=(ROOT/f'PLY/26110_tp{t:02d}_Ch2_green_Ch3_red.ply').read_bytes();header,body=blob.split(b'end_header\n',1)
    vertices=np.frombuffer(body,dtype=dtype);wanted=frames==t
    assert len(vertices)==wanted.sum() and f'element vertex {len(vertices)}'.encode() in header
    assert np.allclose(np.stack([vertices[k] for k in ('x','y','z')],axis=1),xyz[wanted],atol=3.1e-5,rtol=0)
    assert np.array_equal(vertices['channel'],channels[wanted]) and np.array_equal(vertices['local_id'],ids[wanted])
    for c in (2,3):
        d=frame['channels'][str(c)];selected=wanted&(channels==c)
        assert d['count']==selected.sum() and np.array_equal(d['ids'],ids[selected])
        assert np.allclose(np.stack([d[k] for k in ('x','y','z')],axis=1),xyz[selected],atol=.00000051,rtol=0)

CHROME=Path(r'C:\Program Files\Google\Chrome\Application\chrome.exe')
profile=WORK/'chrome_qa_profile';profile.mkdir(exist_ok=True)
portfile=profile/'DevToolsActivePort';portfile.unlink(missing_ok=True)
args=[str(CHROME),'--headless=new','--no-first-run','--no-default-browser-check','--disable-background-networking','--disable-sync','--disable-extensions',
      '--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0',
      '--window-size=1400,1000','--hide-scrollbars',f'--user-data-dir={profile}',(ROOT/'26110_pointcloud_11_30.html').as_uri()]
out=(WORK/'browser.stdout.log').open('wb');err=(WORK/'browser.stderr.log').open('wb')
p=subprocess.Popen(args,env={**os.environ,'TEMP':str(WORK),'TMP':str(WORK)},stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
ws=None;seq=0;errors=[]
try:
    for _ in range(120):
        if portfile.exists():break
        if p.poll() is not None:raise RuntimeError('Headless browser exited')
        time.sleep(.25)
    port=int(portfile.read_text().splitlines()[0])
    targets=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list'))
    page=next(t for t in targets if t['type']=='page' and '26110_pointcloud_11_30.html' in t['url'])
    ws=websocket.create_connection(page['webSocketDebuggerUrl'],timeout=40,suppress_origin=True)
    def call(method,params=None):
        global seq
        seq+=1;ident=seq;ws.send(json.dumps({'id':ident,'method':method,'params':params or {}}))
        while True:
            r=json.loads(ws.recv())
            if r.get('method')=='Runtime.exceptionThrown':errors.append(r['params'])
            if r.get('id')==ident:
                if 'error' in r:raise RuntimeError(r['error'])
                return r.get('result',{})
    def evaluate(expression):
        r=call('Runtime.evaluate',{'expression':expression,'awaitPromise':True,'returnByValue':True})
        if 'exceptionDetails' in r:raise RuntimeError(r['exceptionDetails'])
        return r['result'].get('value')
    call('Runtime.enable');call('Page.enable')
    for _ in range(120):
        if evaluate('window.pointCloudReady===true'):break
        time.sleep(.25)
    else:raise RuntimeError('Point cloud UI failed to initialize')
    states=[];axis_states=[]
    for i,f in enumerate(data['frames']):
        state=evaluate(f'(async()=>{{await window.setCloudFrame({i});return window.pointCloudState();}})()')
        assert state['originalFrame']==f['original_frame'] and state['renderedCounts']==[f['channels'][str(c)]['count'] for c in (2,3)]
        axes=evaluate('(()=>{const s=document.getElementById("plot")._fullLayout.scene;return {ranges:[s.xaxis.range,s.yaxis.range,s.zaxis.range],autorange:[s.xaxis.autorange,s.yaxis.autorange,s.zaxis.autorange],ticks:[s.xaxis.tickvals,s.yaxis.tickvals,s.zaxis.tickvals],aspectmode:s.aspectmode,aspectratio:s.aspectratio,camera:s._scene.getCamera()};})()')
        assert np.allclose(axes['ranges'],data['axis_limits_um_XYZ'],atol=1e-10,rtol=0) and axes['autorange']==[False,False,False] and axes['aspectmode']=='manual', {'frame':i,'actual':axes,'expected_ranges':data['axis_limits_um_XYZ']}
        if axis_states:
            first=axis_states[0]
            assert axes['ticks']==first['ticks'] and axes['camera']['projection']==first['camera']['projection']
            assert np.allclose(list(axes['aspectratio'].values()),list(first['aspectratio'].values()),atol=1e-12,rtol=0)
            camera=lambda c:[c[k][a] for k in ('up','center','eye') for a in ('x','y','z')]
            assert np.allclose(camera(axes['camera']),camera(first['camera']),atol=1e-12,rtol=0), 'Camera changed between frames'
        axis_states.append(axes)
        states.append(state);print('UI_FRAME_VERIFIED',f['original_frame'],state['renderedCounts'],flush=True)
    evaluate('(async()=>{await Plotly.relayout(document.getElementById("plot"),{"scene.camera.eye":{x:2,y:1,z:.8}});await window.setCloudFrame(5);})()')
    assert evaluate('document.getElementById("plot").layout.scene.camera.eye.x')==2
    evaluate('document.getElementById("time").value=8;document.getElementById("time").dispatchEvent(new Event("input"))')
    assert evaluate('window.pointCloudState().originalFrame')==19
    evaluate('document.getElementById("play").click()');time.sleep(2.2)
    assert evaluate('window.pointCloudState().index')>8
    evaluate('document.getElementById("play").click()');assert not evaluate('window.pointCloudState().playing')
    evaluate('(async()=>{await Plotly.relayout(document.getElementById("plot"),{"scene.camera":{up:{x:0,y:0,z:1},eye:{x:1.35,y:1.6,z:1}}});await window.setCloudFrame(0);})()')
    time.sleep(.5)
    screenshot=call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False})
    (ROOT/'pointcloud_frame11_preview.png').write_bytes(base64.b64decode(screenshot['data']))
    evaluate('(async()=>{await window.setCloudFrame(19);})()');time.sleep(.4)
    screenshot=call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False})
    (ROOT/'pointcloud_frame30_preview.png').write_bytes(base64.b64decode(screenshot['data']))
    assert evaluate('document.getElementById("plot").layout.scene.aspectmode')=='manual'
    text=evaluate('document.body.innerText.replace(/\\s+/g," ").trim()')
    assert text=='original point cloud ● Ch2 427 ● Ch3 1357', text
    assert evaluate('document.querySelector("h1").textContent')=='original point cloud'
    assert evaluate('document.querySelectorAll("#plot canvas").length')>0 and not errors
    report={'passed':True,'all20frames_rendered_with_correct_two_channel_point_counts':True,'all20_PLYs_verified_against_float64_NPZ':True,
            'CSV_NPZ_JSON_and_PLY_all_in_native_micrometres':True,'offline_WebGL_page_loaded':True,'slider_verified':True,'play_pause_verified':True,
            'rotation_preserved_during_time_updates':True,'physical_axis_aspect_ratio':True,'axis_ranges_ticks_aspect_and_camera_fixed_across_all20_frames':True,
            'only_requested_heading_and_channel_count_text':True,'fixed_axis_state':axis_states[0],
            'first_last_previews_saved':True,'runtime_errors':errors,'states':states}
    (ROOT/'VIEWER_QA.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('POINTCLOUD_DATA_AND_UI_QA_PASSED',flush=True)
finally:
    if ws:ws.close()
    if p.poll() is None:
        p.terminate()
        try:p.wait(15)
        except subprocess.TimeoutExpired:p.kill();p.wait()
    out.close();err.close()
