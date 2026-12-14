"""Snapshot requested HTMLs, masks/raw TIFFs, points, tracks and source code."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,importlib.metadata,json,os,stat,time,zipfile

DATA=Path(r'D:\CellSorting_Ray\26110');OUT=DATA/'deliverables';OUT.mkdir(exist_ok=True)
PC=DATA/'pointcloud_11_30';TR=DATA/'btrack_11_30';SG=DATA/'segmentation_11_31_ROI'
BASE='26110_11_30_pointcloud_traj_tiff_data_code'
name=BASE;counter=1
while (OUT/(name+'.zip')).exists() or (OUT/(name+'.partial.zip')).exists():
    counter+=1;name=BASE+f'_v{counter}'
archive=OUT/(name+'.zip');partial=OUT/(name+'.partial.zip');PREFIX=name+'/'
files={};snapshots={};generated={};entries=[]

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def add(p,category,relative=None):
    p=Path(p);assert p.is_file(),p
    relative=relative or p.relative_to(DATA).as_posix();assert not relative.startswith('../')
    files[relative]=(p,category,p.stat())
def stable_read(p):
    for _ in range(4):
        before=p.stat();data=p.read_bytes();after=p.stat()
        if (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns):return data,after
    raise RuntimeError(f'Source is changing: {p}')
def extra(path,text,category='documentation'):
    assert path not in files and path not in generated
    generated[path]=(text.encode('utf-8') if isinstance(text,str) else text,category)

# Preserve original relative paths so the point/tracking code can find its data.
for folder,category in ((PC,'pointcloud'),(TR,'trajectory')):
    for p in folder.iterdir():
        if p.is_file() and p.name!='progress.json':add(p,category)
for p in (PC/'PLY').glob('*.ply'):add(p,'pointcloud_PLY')
for sub in ('Ch2','Ch3','pilot'):
    for p in (TR/sub).iterdir():
        if p.is_file():add(p,'trajectory_channel_data_and_config')
add(TR/'_work/Ch3_exact_diagnostic.json','tracking_diagnostic')
seg_docs={'README.md','OPEN_WITH_OUTLINES.md','FINAL_QA.json','TIFF_manifest.csv','display_ranges.json','memory_storage_equivalence.json','segmentation_complete.json','exports_complete.json'}
for p in SG.iterdir():
    if p.is_file() and (p.suffix in ('.py','.ijm') or p.name in seg_docs):add(p,'segmentation_code_and_metadata')
for c in (2,3):
    for p in (SG/f'Ch{c}').iterdir():
        if p.is_file():add(p,'raw16_with_outlines' if p.name.endswith('_raw16_maskROI.tif') else 'segmentation_table_preview_checks')
    for p in (SG/f'Ch{c}/labels').glob('*.tif'):add(p,'mask_ID_TIFF')
    for t in range(11,31):
        for n in ('objects.pkl','result.json'):add(SG/f'_work/ch{c}_tp{t:02d}/{n}','native_mask_objects')
for n in ('VerifyOutlined.java','VerifyOutlined.class'):add(SG/'_work'/n,'ImageJ_verification_code')
add(DATA/'ch3_native_segmentation_tp10_12/_work/segment26110.py','frozen_segmentation_dependency')
for n in ('mask_native_XY.npz','mask_metadata.json','user_polygon.json','mask_native_XY.png','native_masked_reader.py'):
    add(DATA/'OT_ROI_v1'/n,'ROI_and_reader')
add(Path(__file__),'packaging_source','code/package_bundle.py')

# Capture small editable files together, before the longer TIFF transfer.
for relative,(p,category,s) in list(files.items()):
    if p.suffix not in ('.tif','.tiff','.pkl','.h5','.npz') and s.st_size<20_000_000:
        data,s=stable_read(p);snapshots[relative]=data;files[relative]=(p,category,s)

pc_data=json.loads(snapshots['pointcloud_11_30/pointcloud_data.json'])
assert [f['original_frame'] for f in pc_data['frames']]==list(range(11,31))
assert read(SG/'FINAL_QA.json')['passed'] and read(TR/'DELIVERY_QA.json')['passed']
pc_csv=snapshots['pointcloud_11_30/26110_pointcloud_11_30.csv']
assert hashlib.sha256(pc_csv).hexdigest()==read(TR/'TRACKING_QA.json')['source_sha256']
coverage=set();raw_count=label_count=0
for c in (2,3):
    for start in range(11,31,3):
        frames=list(range(start,min(start+3,31)));tag=f'26110_Ch{c}_tp{start:02d}_{frames[-1]:02d}_nativeROI'
        q=read(SG/f'Ch{c}/{tag}_checks.json');assert q['passed'] and q['frame_range']==frames
        assert Path(q['file']).stat().st_size==q['file_bytes']
        assert q['uniform_segmentation_contour_color']=='cyan' and not q['whole_sample_ROI_drawn']
        for t,n in zip(frames,q['segmentation_counts']):assert pc_data['frames'][t-11]['channels'][str(c)]['count']==n
        coverage.update((c,t) for t in frames);raw_count+=1;label_count+=1
assert coverage=={(c,t) for c in (2,3) for t in range(11,31)} and raw_count==label_count==14

# These templates reproduce the delivered HTML snapshots, including later UI edits.
for folder,html,data_name,label,token in (
    ('pointcloud_11_30','26110_pointcloud_11_30.html','pointcloud_data.json','pointcloud','__POINTCLOUD_DATA__'),
    ('btrack_11_30','26110_btrack_11_30.html','tracking_data.json','trajectory','__TRACKING_DATA__')):
    text=snapshots[f'{folder}/{html}'].decode('utf-8')
    payload=json.dumps(json.loads(snapshots[f'{folder}/{data_name}']),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    start=text.index('<script>')+len('<script>');end=text.index('</script>',start)
    embedded_library=text[start:end]
    assert len(embedded_library)>1_000_000 and 'plotly.js' in embedded_library[:2048].lower(),folder
    assert text.count(payload)==1,(folder,'UI data snapshot mismatch')
    template=text[:start]+'__PLOTLY_LIBRARY__'+text[end:]
    template=template.replace(payload,token,1)
    assert template.replace('__PLOTLY_LIBRARY__',embedded_library).replace(token,payload)==text
    extra(f'code/ui_snapshots/{label}.template.html',template,'current_UI_source')
    extra(f'code/vendor/{label}.plotly.min.js',embedded_library,'Plotly_JS_used_in_delivered_HTML')

extra('code/rebuild_html.py','''from pathlib import Path
import json
r=Path(__file__).resolve().parent.parent
for folder,name,data,label,token in (
 ('pointcloud_11_30','26110_pointcloud_11_30.html','pointcloud_data.json','pointcloud','__POINTCLOUD_DATA__'),
 ('btrack_11_30','26110_btrack_11_30.html','tracking_data.json','trajectory','__TRACKING_DATA__')):
 payload=json.dumps(json.loads((r/folder/data).read_text(encoding='utf-8')),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
 template=(r/f'code/ui_snapshots/{label}.template.html').read_bytes()
 library=(r/f'code/vendor/{label}.plotly.min.js').read_bytes()
 html=template.replace(b'__PLOTLY_LIBRARY__',library).replace(token.encode('ascii'),payload)
 (r/folder/name).write_bytes(html)
 print('REBUILT',folder,name)
''','portable_rebuild_code')
extra('VERIFY_PACKAGE.py','''from pathlib import Path
import hashlib,json
r=Path(__file__).resolve().parent
m=json.loads((r/'MANIFEST.json').read_text(encoding='utf-8'))
for n,e in enumerate(m['files'],1):
 p=(r/e['path']).resolve()
 assert p.is_relative_to(r.resolve()) and p.is_file(),e['path']
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 assert p.stat().st_size==e['bytes'] and h.hexdigest()==e['sha256'],e['path']
 if n%20==0:print('VERIFIED',n,'/',len(m['files']))
print('ALL_PACKAGE_FILES_VERIFIED',len(m['files']))
''','portable_integrity_code')
versions={n:importlib.metadata.version(n) for n in ('numpy','scipy','scikit-image','tifffile','plotly','psutil','websocket-client')}
extra('code/requirements_main.txt','\n'.join(f'{k}=={v}' for k,v in versions.items())+'\n','environment')
tracking_versions=read(TR/'runtime_versions.json')['packages']
extra('code/requirements_tracking.txt','\n'.join(f'{k}=={v}' for k,v in tracking_versions.items())+'\n','environment')
extra('code/README.md','''# 程式碼與重建

目前兩個互動頁面的完整程式碼位於各HTML；code/ui_snapshots/另保存與交付版本逐位元相同的可重建模板，包含後續介面調整。

執行`python code/rebuild_html.py`，可從包內JSON及原版Plotly JS重建兩個HTML，不需另安裝Python套件或讀取原始顯微影像；原始換行格式亦會保留。

原始流程程式一併保留：
- segmentation_11_31_ROI/segment_worker.py、run_segmentation.py：原生3D分割；frozen依賴位於ch3_native_segmentation_tp10_12/_work/segment26110.py。
- segmentation_11_31_ROI/outline_export.py、run_exports.py：原圖、mask和ImageJ輪廓輸出；_work/VerifyOutlined.java為ImageJ讀回檢查。
- pointcloud_11_30/build_pointcloud.py、refresh_viewer.py、verify_viewer.py：點雲、介面與檢查。
- btrack_11_30/run_tracking.py、build_viewer.py、verify_tracking.py：btrack、介面與檢查；參數位於Ch2/Ch3和calibration_Ch*.json。

點雲可從所附40份objects.pkl和result.json重新建立；tracking可從點雲CSV及requirements_tracking.txt所列環境重新執行。btrack原運行環境與DLL校驗碼見runtime_versions.json。

從頭重新分割需要原始全幅ch-2/ch-3 TIFF。此包的影像為原生ROI矩形裁切；原始分割腳本按全幅檔案的命名／位置讀取。ImageJ驗證另需Fiji/ImageJ1.54p與JDK21，JAVA/JAR路徑須依安裝位置調整。原始工作站檢查腳本中的瀏覽器和資料絕對路徑也須相應調整。

package_bundle.py是本次封裝程式；VERIFY_PACKAGE.py可獨立核對解壓後全部檔案SHA-256。
''')
extra('README.md','''# 26110，第11–30幀：互動頁面、TIFF、點雲、軌跡與程式碼

請先將整包解壓到D槽，再開啟下列兩個檔案；兩個HTML皆可離線使用：
- pointcloud_11_30/26110_pointcloud_11_30.html
- btrack_11_30/26110_btrack_11_30.html

## TIFF

segmentation_11_31_ROI/Ch2及Ch3中的`*_raw16_maskROI.tif`為原始16-bit影像加青色分割輪廓，每通道7檔，共14檔；最後一組29–30為2幀。各通道labels/另外有7個mask ID TIFF。保留所有269個Z層，XY原生像素只裁到固定ROI矩形外加16pixel。整隻ROI外框不顯示。

在Fiji使用File > Import > TIFF Virtual Stack...開啟主TIFF，再使用Image > Overlay > Show Overlay；也可執行Open_any_TIFF_with_outlines.ijm選檔。一般File > Open在本機版本可能漏載壓縮TIFF的框線。資料夾名11_31為歷史命名，本包範圍僅原始11–30幀。

## 座標與資料

Ch2綠、Ch3紅；XY=0.51953125µm、Z=1µm，每幀140秒。輸出裁切原生YX起點為(192,267)，影像為834×644pixel。點雲使用原生全圖座標與voxel中心校正，單位µm，每點為一個3D分割mask的幾何質心；mask ID於各幀、各通道獨立。

- pointcloud_11_30/：49996個分割質心的CSV、NPZ、JSON，以及20份逐幀彩色PLY。
- btrack_11_30/：逐點track ID、軌跡摘要、連結、JSON/NPZ、分通道HDF5、參數和檢查報告；預測補點另外存放。
- segmentation_11_31_ROI/_work/：40份原生mask物件與統計，可依原始幀、通道與local ID回查；不含大型濾波快取。
- OT_ROI_v1/：沿用的ROI polygon、二維mask與校正。
- code/：套件版本、交付介面的可重建模板、重建方式與封裝程式；各流程的原始Python/Java/ImageJ macro也保留在相應資料夾。

詳細方法與檢查結果見各資料夾README與QA。MANIFEST.json列出每個檔案的大小與SHA-256；可執行`python VERIFY_PACKAGE.py`核對解壓結果。
''')
extra('DATASET.json',json.dumps({'dataset':'26110','original_frames':list(range(11,31)),'channels':{'2':'green','3':'red'},
    'frame_interval_seconds':140,'voxel_um_ZYX':[1,532/1024,532/1024],'native_shape_ZYX':[269,1026,1025],
    'TIFF_crop_shape_YX':[834,644],'TIFF_crop_origin_native_YX':[192,267],'mask_plus_data_TIFF_files':14,'mask_ID_TIFF_files':14,
    'pointcloud_points_all_frames':49996,'coordinate_units':'um','point_definition':'geometric mask centroid with voxel-center coordinates',
    'local_mask_ID_scope':'per original frame and channel'},ensure_ascii=False,indent=2)+'\n')

class HashingWriter:
    def __init__(self,f):self.f=f;self.position=0;self.hash=hashlib.sha256()
    def write(self,b):
        n=self.f.write(b);assert n==len(b);self.hash.update(b);self.position+=n;return n
    def tell(self):return self.position
    def seek(self,*args):raise OSError('Sequential ZIP stream')
    def flush(self):self.f.flush()

total=sum(s.st_size for p,c,s in files.values())+sum(len(b) for b,c in generated.values())
status_file=OUT/(name+'.status.json');started=time.monotonic();done_bytes=0;last_report=0
def progress(stage,count,path=''):
    d={'stage':stage,'files_done':count,'source_files':len(files)+len(generated),'source_bytes_total':total,'source_bytes_written':done_bytes,
       'elapsed_seconds':round(time.monotonic()-started,1),'current':path,'archive':str(archive)}
    temp=status_file.with_suffix('.partial.json');temp.write_text(json.dumps(d,indent=2)+'\n');os.replace(temp,status_file)
    print(stage,count,'source_GB',round(done_bytes/1e9,2),'/',round(total/1e9,2),path,flush=True)
print('PACKAGE_PLAN','source_files',len(files),'generated_files',len(generated),'source_bytes',total,flush=True)
with partial.open('wb') as output:
    writer=HashingWriter(output)
    with zipfile.ZipFile(writer,'w',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        items=[(r,None) for r in sorted(files)]+[(r,generated[r]) for r in sorted(generated)]
        for n,(relative,gen) in enumerate(items,1):
            if gen is None:
                source,category,s=files[relative];blob=snapshots.get(relative)
                if blob is None:
                    now=source.stat();assert (now.st_size,now.st_mtime_ns)==(s.st_size,s.st_mtime_ns),source
                length=s.st_size;timestamp=datetime.fromtimestamp(s.st_mtime,timezone.utc).timetuple()[:6]
            else:blob,category=gen;source=None;length=len(blob);timestamp=datetime.now(timezone.utc).timetuple()[:6]
            info=zipfile.ZipInfo(PREFIX+relative,date_time=timestamp);info.file_size=length
            info.compress_type=zipfile.ZIP_STORED if Path(relative).suffix.lower() in ('.tif','.tiff','.npz','.png') else zipfile.ZIP_DEFLATED
            info._compresslevel=1;info.external_attr=(stat.S_IFREG|0o644)<<16
            h=hashlib.sha256();written=0
            with z.open(info,'w',force_zip64=length>=2_000_000_000) as dst:
                if blob is not None:dst.write(blob);h.update(blob);written=len(blob);done_bytes+=written
                else:
                    with source.open('rb') as src:
                        while True:
                            b=src.read(8*1024*1024)
                            if not b:break
                            dst.write(b);h.update(b);written+=len(b);done_bytes+=len(b)
                            if time.monotonic()-last_report>12:
                                progress('writing_zip',n,relative);last_report=time.monotonic()
                    now=source.stat();assert (now.st_size,now.st_mtime_ns)==(s.st_size,s.st_mtime_ns),source
            assert written==length
            entries.append({'path':relative,'category':category,'bytes':length,'sha256':h.hexdigest(),'source':str(source) if source else 'generated package documentation/code'})
        manifest={'dataset':'26110','original_frames':list(range(11,31)),'created_UTC':datetime.now(timezone.utc).isoformat(),'source_bytes':total,
                  'source_code_included':True,'current_HTML_snapshots_rebuild_exactly':True,'raw16_outline_TIFFs':14,'mask_ID_TIFFs':14,'files':entries}
        manifest_bytes=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
        z.writestr(PREFIX+'MANIFEST.json',manifest_bytes)
    writer.flush();zip_sha=writer.hash.hexdigest();assert writer.position==output.tell()
os.replace(partial,archive)
(OUT/(name+'.manifest.json')).write_bytes(manifest_bytes)
(OUT/(name+'.zip.sha256')).write_text(zip_sha+'  '+archive.name+'\n',encoding='ascii')

progress('verifying_archive',0)
verified=0;last_report=time.monotonic()
with zipfile.ZipFile(archive) as z:
    assert len(z.namelist())==len(set(z.namelist()))==len(entries)+1
    assert set(z.namelist())=={PREFIX+e['path'] for e in entries}|{PREFIX+'MANIFEST.json'}
    assert z.read(PREFIX+'MANIFEST.json')==manifest_bytes
    for n,e in enumerate(entries,1):
        info=z.getinfo(PREFIX+e['path']);assert info.file_size==e['bytes'];h=hashlib.sha256()
        with z.open(info) as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b);verified+=len(b)
        assert h.hexdigest()==e['sha256'],e['path']
        if time.monotonic()-last_report>12:
            progress('verifying_archive',n,e['path']);last_report=time.monotonic()
qa={'passed':True,'archive':str(archive),'archive_bytes':archive.stat().st_size,'archive_sha256':zip_sha,
    'archived_files':len(entries)+1,'all_entry_CRC_and_SHA256_verified':True,'verified_uncompressed_bytes':verified,
    'raw16_outline_TIFFs':14,'mask_ID_TIFFs':14,'frames':list(range(11,31)),'offline_HTMLs':2,'source_code_included':True,
    'HTML_snapshot_templates_reproduce_delivered_HTMLs_exactly':True,'elapsed_seconds':round(time.monotonic()-started,1)}
(OUT/(name+'.QA.json')).write_text(json.dumps(qa,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
progress('complete',len(entries)+1)
print('PACKAGE_COMPLETE',json.dumps(qa),flush=True)
