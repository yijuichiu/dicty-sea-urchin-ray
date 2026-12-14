"""Native3D candidate watershed in the fixed user ROI, using frozen trial settings."""
from pathlib import Path
import argparse,contextlib,hashlib,importlib.util,json,mmap,os,pickle,time
from collections import Counter
import numpy as np
from scipy import ndimage as ndi
import tifffile

ROOT=Path(__file__).resolve().parent;DATA=ROOT.parent;NATIVE=(269,1026,1025)
OLD=DATA/'ch3_native_segmentation_tp10_12/_work/segment26110.py'
def write(p,d):
    q=p.with_suffix('.partial.json');q.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for attempt in range(100):
        try:os.replace(q,p);break
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
def main(c,t):
    work=ROOT/f'_work/ch{c}_tp{t:02d}';work.mkdir(parents=True,exist_ok=True)
    status=work/'status.json';done=work/'result.json'
    with np.load(DATA/'OT_ROI_v1/mask_native_XY.npz') as f:ROI=f['mask']
    meta=json.loads((DATA/'OT_ROI_v1/mask_metadata.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(ROI.tobytes()).hexdigest()==meta['mask_sha256']
    files=list((DATA/f'ch-{c}').glob(f'sep_tp-{t}_*'));assert len(files)==1;source=files[0];source_stat=source.stat()
    if done.exists():
        prior=json.loads(done.read_text(encoding='utf-8'))
        if prior.get('complete') and prior['ROI_sha256']==meta['mask_sha256'] and prior['source_size']==source_stat.st_size and prior['source_mtime_ns']==source_stat.st_mtime_ns:
            print('SEGMENT_ALREADY_DONE',c,t,flush=True);return
    yy,xx=np.nonzero(ROI);Y0=max(0,int(yy.min())-96);Y1=min(NATIVE[1],int(yy.max())+97);X0=max(0,int(xx.min())-96);X1=min(NATIVE[2],int(xx.max())+97)
    local_roi=ROI[Y0:Y1,X0:X1];dims=(NATIVE[0],Y1-Y0,X1-X0)
    spec=importlib.util.spec_from_file_location('frozen_native_trial',OLD);trial=importlib.util.module_from_spec(spec);spec.loader.exec_module(trial)
    trial.DIMS=dims;trial.WORK=work
    start=time.monotonic()
    def progress(stage,**kwargs):
        write(status,{'channel':c,'frame':t,'stage':stage,'elapsed_seconds':time.monotonic()-start,**kwargs})
        print('SEG_STAGE',c,t,stage,kwargs,flush=True)
    raw_cache=None
    @contextlib.contextmanager
    def raw_crop():
        nonlocal raw_cache
        if raw_cache is not None:
            yield raw_cache
            return
        with tifffile.TiffFile(source) as f:
            assert f.series[0].shape==NATIVE and f.series[0].dtype==np.uint16 and len(f.pages)==NATIVE[0]
            offsets=np.asarray([int(p.dataoffsets[0]) for p in f.pages]);steps=np.diff(offsets)
            assert np.all(steps==steps[0]) and steps[0]>=NATIVE[1]*NATIVE[2]*2 and all(p.is_contiguous and int(p.compression)==1 for p in f.pages)
            raw_cache=np.empty(dims,dtype=np.uint16)
            for z,page in enumerate(f.pages):
                raw_cache[z]=page.asarray()[Y0:Y1,X0:X1]
                if (z+1)%66==0 or z+1==dims[0]:progress('loading_native_ROI',z_done=z+1,z_total=dims[0])
        yield raw_cache
    scorefile=work/f'tp{t:02d}_score.npy';compressed_score=work/f'tp{t:02d}_score.npz';score_ready=work/'score_complete.json'
    if score_ready.exists() and scorefile.exists():
        score=np.array(np.load(scorefile,mmap_mode='r'));assert score.shape==dims
    elif score_ready.exists() and compressed_score.exists():
        with np.load(compressed_score) as f:score=f['score']
        assert score.shape==dims
    else:
        stage=scorefile.with_suffix('.partial.npy');resume=0
        if stage.exists() and status.exists():
            previous=json.loads(status.read_text(encoding='utf-8'))
            if previous.get('stage')=='native_filtering':resume=int(previous.get('z_done',0))
        if resume:
            score=np.array(np.load(stage,mmap_mode='r'));assert score.shape==dims
            progress('native_filtering',z_done=resume,z_total=dims[0],resumed=True)
        else:score=np.empty(dims,dtype=np.int16)
        old_score=DATA/f'ch3_native_segmentation_tp10_12/_work/tp{t:02d}_score.npy'
        if c==3 and old_score.exists():
            cached=np.load(old_score,mmap_mode='r');assert cached.shape==NATIVE
            for z in range(0,dims[0],22):
                hi=min(dims[0],z+22);part=np.asarray(cached[z:hi,Y0:Y1,X0:X1]).copy();part[:,~local_roi]=-32768;score[z:hi]=part
                progress('copy_existing_native_score',z_done=hi,z_total=dims[0])
            del cached
        else:
            with raw_crop() as raw:
                for z in range(resume,dims[0],22):
                    hi=min(dims[0],z+22);part=trial.block_score(raw,z,hi);part[:,~local_roi]=-32768;score[z:hi]=part
                    if hi==dims[0] or hi%66==0:progress('native_filtering',z_done=hi,z_total=dims[0])
        cache_stage=compressed_score.with_suffix('.partial.npz')
        np.savez_compressed(cache_stage,score=score);os.replace(cache_stage,compressed_score)
        write(score_ready,{'complete':True,'shape':dims,'ROI_sha256':meta['mask_sha256'],'storage':'lossless_npz_RAM_arrays'})
    progress('finding_MIP_supported_seeds')
    with raw_crop() as raw:seeds=trial.seeds_from(raw,score)
    del raw;raw_cache=None
    assert seeds and all(local_roi[y,x] for z,y,x,_,_ in seeds)
    progress('native_3D_watershed',seed_count=len(seeds))
    class RamFloor(np.ndarray):
        def flush(self):pass
    original_open_memmap=np.lib.format.open_memmap
    def floor_in_memory(path,*args,**kwargs):
        assert Path(path)==work/f'tp{t:02d}_floor.npy' and kwargs['mode']=='w+' and kwargs['dtype']==bool
        return np.empty(kwargs['shape'],dtype=bool).view(RamFloor)
    np.lib.format.open_memmap=floor_in_memory
    try:objects,neighbors=trial.segment(score,seeds,t)
    finally:np.lib.format.open_memmap=original_open_memmap
    inner_edge=ROI&~ndi.binary_erosion(ROI)
    for obj in objects:
        p=obj['points'];p[:,1]+=Y0;p[:,2]+=X0
        assert np.all(ROI[p[:,1],p[:,2]])
        if np.any(inner_edge[p[:,1],p[:,2]]):obj['flags'].add('ROI_edge')
        z,y,x=obj['seed'];obj['seed']=(z,y+Y0,x+X0)
    assert [o['id'] for o in objects]==list(range(1,len(objects)+1)) and len(objects)<65535
    flags=Counter(k for o in objects for k in o['flags'])
    stats={'complete':True,'channel':c,'frame':t,'seed_count':len(seeds),'masks':len(objects),'review':sum(bool(o['flags']) for o in objects),
           'review_reasons':dict(flags),'seconds':time.monotonic()-start,'ROI_sha256':meta['mask_sha256'],
           'source_file':str(source),'source_size':source_stat.st_size,'source_mtime_ns':source_stat.st_mtime_ns,
           'score_shape_ZYX':dims,'score_crop_origin_YX':[Y0,X0],'native_shape_ZYX':NATIVE,
           'voxel_um_ZYX':[1,532/1024,532/1024],'all269_Z_processed':True,'cell_IDs_local_to_channel_and_frame':True,
           'intermediate_storage':'RAM raw/score/floor; lossless NPZ score checkpoint on D; unchanged numerical functions and parameters',
           'method':'Frozen native3D watershed trial, fixed local filters and grouped/short MIP peak support, constrained to exact user ROI; no Cellpose, tracking, forced cell count or new OT solve.'}
    assert (source.stat().st_size,source.stat().st_mtime_ns)==(source_stat.st_size,source_stat.st_mtime_ns)
    output=work/'objects.pkl';temp=output.with_suffix('.partial.pkl')
    with temp.open('wb') as f:pickle.dump((objects,neighbors,stats),f,protocol=5)
    os.replace(temp,output);write(done,stats);progress('complete',masks=len(objects),review=stats['review'])
    print('SEGMENT_COMPLETE',json.dumps(stats),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--channel',type=int,choices=(2,3),required=True);parser.add_argument('--frame',type=int,required=True);a=parser.parse_args()
    assert a.frame in range(11,31);main(a.channel,a.frame)
