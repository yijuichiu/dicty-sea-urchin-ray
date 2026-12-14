"""Independent source-key, trajectory-integrity, HDF5 and offline-viewer checks."""
from pathlib import Path
import base64
import hashlib
import json
import os
import subprocess
import time
import urllib.request
import numpy as np
import pandas as pd
import h5py
import websocket

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'_work'
source=ROOT.parent/'pointcloud_11_30/26110_pointcloud_11_30.csv'
original=pd.read_csv(source).sort_values(['original_frame','channel','local_segmentation_id']).reset_index(drop=True)
output=pd.read_csv(ROOT/'26110_btrack_11_30_tracked_points.csv',keep_default_na=False).sort_values(['original_frame','channel','local_segmentation_id']).reset_index(drop=True)
report=json.loads((ROOT/'TRACKING_QA.json').read_text(encoding='utf-8'))
keys=['original_frame','channel','local_segmentation_id']
assert len(original)==len(output)==49996
assert original[keys].equals(output[keys]) and not output.duplicated(keys).any()
assert np.allclose(original[['x_um','y_um','z_um','volume_um3']],output[['x_um','y_um','z_um','volume_um3']],rtol=0,atol=1e-10)
assert hashlib.sha256(source.read_bytes()).hexdigest()==report['source_sha256']
assert np.array_equal(output.time_from_frame11_s,(output.original_frame-11)*140)
assert not output.loc[output.btrack_id.ge(0)].duplicated(['channel','btrack_id','original_frame']).any()
dataset=json.loads((ROOT/'tracking_data.json').read_text(encoding='utf-8'))
assert len(dataset['frames'])==20 and not dataset['outer_ROI_drawn']
assert [f['original_frame'] for f in dataset['frames']]==list(range(11,31))
assigned=[]
lookup=output.set_index(keys)
for tr in dataset['tracks']:
    assert all(b>a for a,b in zip(tr['t'][:-1],tr['t'][1:]))
    assert len(tr['t'])==len(tr['x'])==len(tr['y'])==len(tr['z'])==len(tr['dummy'])
    real_count=0
    for t,x,y,z,dummy,local in zip(tr['t'],tr['x'],tr['y'],tr['z'],tr['dummy'],tr['local_ids']):
        if dummy:
            assert local==-1
            continue
        identity=(t+11,tr['channel'],local)
        row=lookup.loc[identity]
        assert row.track_key==tr['key'] and row.btrack_id==tr['id']
        assert np.allclose([x,y,z],row[['x_um','y_um','z_um']].to_numpy(dtype=float),rtol=0,atol=.00000051)
        assigned.append(identity);real_count+=1
    assert real_count==tr['observed_count']
assert len(assigned)==len(set(assigned))==report['tracked_observations']
hdf=[]
for c in (2,3):
    with h5py.File(ROOT/f'Ch{c}/26110_Ch{c}_btrack.h5','r') as f:
        kind=f'obj_type_Ch{c}'
        assert kind in f['objects'] and kind in f['tracks']
        n=len(f[f'objects/{kind}/coords'])
        assert n==int(original.channel.eq(c).sum())
        hdf.append(dict(channel=c,objects=n,groups=list(f.keys())))

browser=Path(r'C:\Program Files\Google\Chrome\Application\chrome.exe')
profile=WORK/('browser_qa_'+str(time.time_ns()))
profile.mkdir()
portfile=profile/'DevToolsActivePort'
stdout=(WORK/'viewer_browser.stdout.log').open('wb')
stderr=(WORK/'viewer_browser.stderr.log').open('wb')
args=[str(browser),'--headless=new','--no-first-run','--no-default-browser-check','--disable-background-networking',
      '--disable-sync','--disable-extensions','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader',
      '--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--window-size=1480,1060','--hide-scrollbars',
      f'--user-data-dir={profile}',(ROOT/'26110_btrack_11_30.html').as_uri()]
process=subprocess.Popen(args,env={**os.environ,'TEMP':str(WORK),'TMP':str(WORK)},stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
ws=None;counter=0;runtime_errors=[]
try:
    for _ in range(180):
        if portfile.exists():break
        if process.poll() is not None:raise RuntimeError('QA browser exited')
        time.sleep(.25)
    else:raise RuntimeError('QA browser did not start')
    port=int(portfile.read_text().splitlines()[0])
    pages=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list'))
    page=next(p for p in pages if p['type']=='page' and '26110_btrack_11_30.html' in p['url'])
    ws=websocket.create_connection(page['webSocketDebuggerUrl'],timeout=60,suppress_origin=True)
    def call(method,params=None):
        global counter
        counter+=1;identifier=counter
        ws.send(json.dumps(dict(id=identifier,method=method,params=params or {})))
        while True:
            value=json.loads(ws.recv())
            if value.get('method')=='Runtime.exceptionThrown':runtime_errors.append(value['params'])
            if value.get('id')==identifier:
                if 'error' in value:raise RuntimeError(value['error'])
                return value.get('result',{})
    def evaluate(expression):
        response=call('Runtime.evaluate',dict(expression=expression,awaitPromise=True,returnByValue=True))
        if 'exceptionDetails' in response:raise RuntimeError(response['exceptionDetails'])
        return response['result'].get('value')
    call('Runtime.enable');call('Page.enable')
    for _ in range(240):
        if evaluate('window.trackingReady===true'):break
        time.sleep(.25)
    else:raise RuntimeError('Tracking viewer failed to initialize')
    assert evaluate('document.title')=='Brack of dicty point clouds'
    assert evaluate('document.querySelector("h1").textContent')=='Brack of dicty point clouds'
    assert evaluate('document.documentElement.lang')=='en'
    assert evaluate('document.querySelectorAll("#byTrack,#clear,#summary").length')==0
    assert evaluate('document.getElementById("trackDetails").hidden')
    assert evaluate('!/[\u3400-\u9fff]/.test(document.body.innerText)')
    assert evaluate('document.getElementById("timeLabel").textContent')=='Frame 0 · 00:00'
    assert evaluate('document.getElementById("pointSize").min')=='0.05'
    states=[]
    for i,frame in enumerate(dataset['frames']):
        state=evaluate(f'(async()=>{{await window.setTrackingFrame({i});return window.trackingState();}})()')
        assert state['originalFrame']==frame['original_frame']
        assert state['displayFrame']==i
        assert state['markerCounts']==[frame['channels'][str(c)]['count'] for c in (2,3)]
        assert evaluate('document.getElementById("timeLabel").textContent')==f'Frame {i} · {frame["time_s"]//60:02d}:{frame["time_s"]%60:02d}'
        for c in (2,3):
            assert evaluate(f'document.getElementById("count{c}").textContent')==f'Ch{c} {frame["channels"][str(c)]["count"]:,}'
        ranges=evaluate('(()=>{const s=document.getElementById("plot")._fullLayout.scene;return [s.xaxis.range,s.yaxis.range,s.zaxis.range];})()')
        assert np.allclose(ranges,dataset['axis_limits_um_XYZ'],rtol=0,atol=1e-9), {'frame':frame['original_frame'],'actual_ranges':ranges,'expected':dataset['axis_limits_um_XYZ']}
        states.append(state)
        print('TRACK_VIEW_FRAME_VERIFIED',state['originalFrame'],state['markerCounts'],flush=True)
    evaluate('(async()=>{await Plotly.relayout(document.getElementById("plot"),{"scene.camera.eye":{x:2,y:1,z:.8}});await window.setTrackingFrame(5);})()')
    assert abs(evaluate('document.getElementById("plot")._fullLayout.scene.camera.eye.x')-2)<1e-9
    evaluate('document.getElementById("ch3").checked=false;document.getElementById("ch3").dispatchEvent(new Event("change"))')
    state=evaluate('(async()=>{await window.setTrackingFrame(5);return window.trackingState();})()')
    assert state['markerCounts'][1]==0
    evaluate('document.getElementById("ch3").checked=true;document.getElementById("ch3").dispatchEvent(new Event("change"))')
    evaluate('document.getElementById("pointSize").value="0.05";document.getElementById("pointSize").dispatchEvent(new Event("input"))')
    tiny=evaluate('(async()=>{await window.setTrackingFrame(5);return {size:window.trackingState().pointSize,rendered:document.getElementById("plot").data.slice(0,2).map(t=>t.marker.size),label:document.getElementById("pointSizeValue").textContent};})()')
    assert tiny=={'size':.05,'rendered':[.05,.05],'label':'0.05'}
    evaluate('document.getElementById("pointSize").value="2.4";document.getElementById("pointSize").dispatchEvent(new Event("input"))')
    longest=max(dataset['tracks'],key=lambda t:t['observed_count'])
    state=evaluate(f'(async()=>{{await window.selectTrack({json.dumps(longest["key"])});return window.trackingState();}})()')
    assert state['selectedKey']==longest['key'] and state['selectedPoints']==longest['observed_count']
    evaluate('document.getElementById("predicted").checked=true;document.getElementById("predicted").dispatchEvent(new Event("change"))')
    state=evaluate('(async()=>{await window.setTrackingFrame(10);return window.trackingState();})()')
    expected=sum(t==10 and bool(d) for tr in dataset['tracks'] for t,d in zip(tr['t'],tr['dummy']))
    assert state['predictedPoints']==expected
    evaluate('document.getElementById("predicted").checked=false;document.getElementById("predicted").dispatchEvent(new Event("change"))')
    evaluate('document.getElementById("time").value=7;document.getElementById("time").dispatchEvent(new Event("input"))')
    assert evaluate('window.trackingState().originalFrame')==18
    evaluate('document.getElementById("play").click()');time.sleep(1.8)
    assert evaluate('window.trackingState().index')>7
    evaluate('document.getElementById("play").click()');assert not evaluate('window.trackingState().playing')
    evaluate('(async()=>{await window.selectTrack("");await Plotly.relayout(document.getElementById("plot"),{"scene.camera":{up:{x:0,y:0,z:1},eye:{x:1.35,y:1.6,z:1}}});await window.setTrackingFrame(0);})()')
    for i,label in [(0,'frame11'),(19,'frame30')]:
        evaluate(f'(async()=>{{await window.setTrackingFrame({i});return true;}})()');time.sleep(.35)
        screenshot=call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=False))
        (ROOT/f'tracking_{label}_preview.png').write_bytes(base64.b64decode(screenshot['data']))
    assert not runtime_errors and evaluate('document.querySelectorAll("#plot canvas").length')>0
    qa=dict(passed=True,source_observations_preserved=49996,all_source_keys_and_coordinates_verified=True,
        source_unchanged=True,track_ids_unique_per_frame_and_channel=True,predicted_points_separate=True,
        hdf5_verified=hdf,all20frames_rendered=True,physical_axis_ranges_fixed=True,
        axis_range_absolute_tolerance_um=1e-9,camera_preserved_across_frames=True,channel_toggle_verified=True,track_selection_verified=True,
        gap_prediction_toggle_verified=True,slider_play_pause_verified=True,offline_viewer=True,
        english_UI_verified=True,zero_based_display_frames_verified=True,min_point_size_rendered=.05,
        obsolete_controls_removed=True,simplified_channel_counts_verified=True,
        whole_sample_ROI_drawn=False,runtime_errors=runtime_errors,states=states)
    (ROOT/'DELIVERY_QA.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('BTRACK_DATA_AND_VIEWER_QA_PASSED',flush=True)
finally:
    if ws:ws.close()
    if process.poll() is None:
        process.terminate()
        try:process.wait(10)
        except subprocess.TimeoutExpired:process.kill();process.wait()
    stdout.close();stderr.close()
