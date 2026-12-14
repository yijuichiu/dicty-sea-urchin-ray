"""Preserve native16-bit pixels and add only segmentation vector contours."""
from pathlib import Path
import argparse,csv,hashlib,json,math,os,pickle,struct,subprocess,time
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import find_contours
import tifffile

ROOT=Path(__file__).resolve().parent;DATA=ROOT.parent;WORK=ROOT/'_work';XY=532/1024;NZ=269
JAVA=Path(r'C:\Users\User\Downloads\fiji-latest-win64-jdk\Fiji\java\win64\zulu21.42.19-ca-jdk21.0.7-win_x64\bin\java.exe')
JAR=Path(r'C:\Users\User\Downloads\fiji-latest-win64-jdk\Fiji\jars\ij-1.54p.jar')
with np.load(DATA/'OT_ROI_v1/mask_native_XY.npz') as f:ROI=f['mask']
ROI_META=json.loads((DATA/'OT_ROI_v1/mask_metadata.json').read_text(encoding='utf-8'))
assert hashlib.sha256(ROI.tobytes()).hexdigest()==ROI_META['mask_sha256']
POLYGON=np.asarray(json.loads((DATA/'OT_ROI_v1/user_polygon.json').read_text(encoding='utf-8'))['polygon_xy'],float)
yy,xx=np.nonzero(ROI);Y0=max(0,int(yy.min())-16);Y1=min(ROI.shape[0],int(yy.max())+17);X0=max(0,int(xx.min())-16);X1=min(ROI.shape[1],int(xx.max())+17)
HEIGHT,WIDTH=Y1-Y0,X1-X0;CROP=(slice(Y0,Y1),slice(X0,X1));CROPPED_ROI=ROI[CROP]
CYAN=0xff23f3dd;AMBER=0xffffaf4a;WHITE=0xffffffff
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.partial.json');q.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for attempt in range(100):
        try:os.replace(q,p);break
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def raw_path(c,t):
    files=list((DATA/f'ch-{c}').glob(f'sep_tp-{t}_*'));assert len(files)==1;return files[0]
def objects(c,t):
    w=WORK/f'ch{c}_tp{t:02d}';record=read(w/'result.json');assert record['complete'] and record['ROI_sha256']==ROI_META['mask_sha256']
    with (w/'objects.pkl').open('rb') as f:objs,neighbors,stats=pickle.load(f)
    assert len(objs)==record['masks'];return objs,record
def curve_path(points):
    points=np.asarray(points,dtype=np.float32)
    if len(points)>1 and np.allclose(points[0],points[-1]):points=points[:-1]
    assert len(points)>=3
    a=np.empty((len(points),3),np.float32);a[:,0]=1;a[0,0]=0;a[:,1:]=points
    return np.r_[a.ravel(),np.float32(4)]
def encode_roi(curves,name,z=0,t=0,color=CYAN,width=1.25):
    assert curves
    path=np.concatenate([curve_path(p) for p in curves]).astype('>f4')
    vertices=np.concatenate(curves);xmin,ymin=vertices.min(axis=0);xmax,ymax=vertices.max(axis=0)
    assert xmin>=-1e-4 and ymin>=-1e-4 and xmax<=WIDTH+1e-3 and ymax<=HEIGHT+1e-3
    namebytes=name.encode('utf-16be');header2=64+path.nbytes;payload=bytearray(header2+64+len(namebytes))
    payload[:4]=b'Iout';struct.pack_into('>H',payload,4,228);payload[6]=1
    struct.pack_into('>4H',payload,8,int(math.floor(ymin)),int(math.floor(xmin)),int(math.ceil(ymax)),int(math.ceil(xmax)))
    struct.pack_into('>H',payload,34,int(width));struct.pack_into('>I',payload,36,len(path));struct.pack_into('>I',payload,40,color)
    struct.pack_into('>I',payload,60,header2);payload[64:header2]=path.tobytes()
    struct.pack_into('>3I',payload,header2+4,0,z,t)
    struct.pack_into('>2I',payload,header2+16,header2+64,len(namebytes)//2)
    struct.pack_into('>f',payload,header2+36,width);payload[header2+64:]=namebytes
    return bytes(payload)
def user_roi_bytes():
    return encode_roi([POLYGON-np.array([X0,Y0])],'User_whole_sample_ROI',color=WHITE,width=2.5)
def contours_for_plane(labels,flags,z,t):
    curves_all=[];n=0
    for ident,bounds in enumerate(ndi.find_objects(labels),1):
        if bounds is None:continue
        ys,xs=bounds;mask=labels[bounds]==ident
        curves=find_contours(np.pad(mask.astype(np.uint8),1),.5,fully_connected='low')
        for p in curves:
            if len(p)<4:continue
            curves_all.append(np.column_stack((p[:,1]+xs.start-.5,p[:,0]+ys.start-.5)))
        n+=1
    rois=[]
    if curves_all:rois.append(encode_roi(curves_all,f'Segmentation_T{t}_Z{z}',z,t,CYAN))
    return rois,n
def label_planes(objs):
    points=np.concatenate([o['points'] for o in objs]).astype(np.int32)
    assert np.all(ROI[points[:,1],points[:,2]])
    points[:,1]-=Y0;points[:,2]-=X0
    assert np.all(points>=0) and np.all(points<np.array([NZ,HEIGHT,WIDTH]))
    ids=np.repeat(np.array([o['id'] for o in objs],np.uint16),[len(o['points']) for o in objs])
    keys=points.astype(np.int64)@np.array([HEIGHT*WIDTH,WIDTH,1]);assert len(np.unique(keys))==len(keys)
    order=np.argsort(points[:,0],kind='stable');points=points[order];ids=ids[order]
    limits=np.searchsorted(points[:,0],np.arange(NZ+1))
    for a,b in zip(limits,limits[1:]):
        labels=np.zeros((HEIGHT,WIDTH),np.uint16);labels[points[a:b,1],points[a:b,2]]=ids[a:b]
        assert np.count_nonzero(labels)==b-a
        yield labels
def fixed_ranges():
    target=ROOT/'display_ranges.json'
    if target.exists():return read(target)
    values={}
    for c in (2,3):
        sample=[]
        for t in range(11,31):
            with tifffile.TiffFile(raw_path(c,t)) as f:
                for z in (60,134,210):
                    a=f.pages[z].asarray()[CROP][::8,::8];sample.append(a[CROPPED_ROI[::8,::8]])
        v=np.concatenate(sample);lo,hi=np.percentile(v,[.5,99.9]);assert hi>lo
        values[str(c)]=[float(lo),float(hi)]
    result={'ROI_sha256':ROI_META['mask_sha256'],'channel_ranges':values,'rule':'Fixed display limits, native raw intensity ROI sample across all21 frames; pixels are not rescaled or quantized.'}
    write(target,result);return result
def metadata(frames,c,rois,ranges):
    return {'axes':'TZYX','unit':'um','spacing':1.,'finterval':140.,'tunit':'s','mode':'grayscale','min':ranges[0],'max':ranges[1],
            'xorigin':-X0,'yorigin':-Y0,'Info':f'26110 Ch{c}; original frames {frames}. Native unsigned16-bit raw intensities unchanged in the fixed ROI bounding rectangle plus16pixels; crop origin nativeXY=({X0},{Y0}). XY={XY}um, Z=1um, dt=140s. Cyan=3D watershed segmentation; whole-specimen ROI is used for computation but is not drawn. IDs independent per frame. Full269Z, no CG, no tracking. Overlay can be hidden without changing pixels.',
            'Overlays':rois,'Ranges':tuple(ranges),'Properties':{'OriginalFrames':','.join(map(str,frames)),'OriginalChannel':str(c),'NativeXYOrigin':f'{X0},{Y0}','ROI_sha256':ROI_META['mask_sha256']}}
def verify_java(path,nframes,nrois,png,expected_global=0):
    sentinel=Path(str(png)+'.verified.txt');assert sentinel.resolve().is_relative_to(ROOT.resolve());sentinel.unlink(missing_ok=True)
    cp=str(WORK)+os.pathsep+str(JAR)
    command=[str(JAVA),'-Djava.awt.headless=true','-Xmx2g','-cp',cp,'VerifyOutlined',str(path),str(WIDTH),str(HEIGHT),'269',str(nframes),str(nrois),str(XY),str(-X0),str(-Y0),str(png),str(expected_global)]
    subprocess.run(command,check=True,env={**os.environ,'TEMP':str(WORK),'TMP':str(WORK)},creationflags=subprocess.CREATE_NO_WINDOW)
    assert png.exists() and sentinel.exists() and 'IMAGEJ_OVERLAY_VERIFIED' in sentinel.read_text()
def pack(c,frames):
    nframes=len(frames)
    assert nframes in (2,3) and frames==list(range(frames[0],frames[0]+nframes)) and all(11<=t<=30 for t in frames)
    dest=ROOT/f'Ch{c}';dest.mkdir(exist_ok=True);labeldir=dest/'labels';labeldir.mkdir(exist_ok=True)
    tag=f'26110_Ch{c}_tp{frames[0]:02d}_{frames[-1]:02d}_nativeROI'
    path=dest/(tag+'_raw16_maskROI.tif');qa_path=dest/(tag+'_checks.json')
    if path.exists() and qa_path.exists() and read(qa_path).get('passed'):print('PACK_ALREADY_DONE',tag,flush=True);return
    snapshots=[(raw_path(c,t),raw_path(c,t).stat()) for t in frames]
    all_objects=[objects(c,t)[0] for t in frames];records=[objects(c,t)[1] for t in frames]
    ranges=fixed_ranges()['channel_ranges'][str(c)];rois=[];outline_counts=[]
    labelsfile=labeldir/(tag+'_labels.tif');temp_labels=labelsfile.with_suffix('.partial.tif')
    def labels_generator():
        for ti,(t,objs) in enumerate(zip(frames,all_objects),1):
            flags={o['id']:bool(o['flags']) for o in objs}
            for z,labels in enumerate(label_planes(objs),1):
                overlays,n=contours_for_plane(labels,flags,z,ti);rois.extend(overlays);outline_counts.append(n)
                if z%90==0 or z==NZ:print('OUTLINES',c,t,z,flush=True)
                yield labels
    tifffile.imwrite(temp_labels,data=labels_generator(),shape=(nframes,NZ,HEIGHT,WIDTH),dtype=np.uint16,imagej=True,byteorder='<',photometric='minisblack',
                     compression='zlib',compressionargs={'level':2},maxworkers=1,resolution=(1/XY,1/XY),resolutionunit='NONE',
                     metadata={'axes':'TZYX','unit':'um','spacing':1.,'finterval':140.,'tunit':'s','xorigin':-X0,'yorigin':-Y0,'Info':f'3D watershed segmentation labels; original frames{frames}, Ch{c}; independent IDs per frame.'})
    os.replace(temp_labels,labelsfile)
    raw_hashes=[];temp=path.with_suffix('.partial.tif')
    def raw_pages():
        for t in frames:
            with tifffile.TiffFile(raw_path(c,t)) as f:
                for z,pg in enumerate(f.pages):
                    a=pg.asarray()[CROP].copy();assert a.dtype==np.uint16
                    raw_hashes.append(hashlib.sha256(a.tobytes()).hexdigest())
                    if (z+1)%90==0 or z+1==NZ:print('RAW16_WRITTEN',c,t,z+1,flush=True)
                    yield a
    tifffile.imwrite(temp,data=raw_pages(),shape=(nframes,NZ,HEIGHT,WIDTH),dtype=np.uint16,imagej=True,byteorder='<',photometric='minisblack',
                     compression='zlib',compressionargs={'level':2},maxworkers=1,resolution=(1/XY,1/XY),resolutionunit='NONE',
                     metadata=metadata(frames,c,rois,ranges))
    with tifffile.TiffFile(temp) as f:
        assert f.series[0].shape==(nframes,NZ,HEIGHT,WIDTH) and f.series[0].axes=='TZYX' and f.series[0].dtype==np.uint16 and len(f.pages)==nframes*NZ
        seen=f.imagej_metadata['Overlays'];assert len(seen)==len(rois) and all(a==b for a,b in zip(seen,rois))
        for k,pg in enumerate(f.pages):
            assert hashlib.sha256(pg.asarray().tobytes()).hexdigest()==raw_hashes[k]
            if (k+1)%269==0:print('RAW16_VERIFIED',c,frames,(k+1)//269,flush=True)
    png=dest/(tag+'_preview_Z136.png');verify_java(temp,nframes,len(rois),png)
    for p,s in snapshots:assert p.stat().st_size==s.st_size and p.stat().st_mtime_ns==s.st_mtime_ns
    os.replace(temp,path)
    table=dest/(tag+'_cells.csv')
    with table.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['original_frame','channel','local_id','native_center_Z_fiji','native_center_Y_px','native_center_X_px','voxel_count'])
        for t,objs in zip(frames,all_objects):
            for o in objs:
                z,y,x=o['points'].mean(axis=0);w.writerow([t,c,o['id'],z+1,y,x,len(o['points'])])
    result={'passed':True,'file':str(path),'label_file':str(labelsfile),'frame_range':frames,'channel':c,'shape_TZYX':[nframes,NZ,HEIGHT,WIDTH],
            'raw16_pixel_sha256_all_pages_verified':True,'raw_page_count':nframes*NZ,'overlay_count':len(rois),'ROI_sha256':ROI_META['mask_sha256'],
            'native_crop_origin_YX':[Y0,X0],'native_voxel_um_ZYX':[1,XY,XY],'frame_interval_seconds':140,
            'segmentation_counts':[r['masks'] for r in records],'uniform_segmentation_contour_color':'cyan','whole_sample_ROI_drawn':False,
            'ImageJ_native_reader_verified':True,'source_files_unchanged':True,'file_bytes':path.stat().st_size,'preview':str(png)}
    write(qa_path,result);print('OUTLINED_TIFF_COMPLETE',json.dumps(result),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--channel',type=int,choices=(2,3),required=True);parser.add_argument('--first',type=int,required=True);a=parser.parse_args();pack(a.channel,list(range(a.first,min(a.first+3,31))))
