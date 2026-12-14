import csv
import mmap
import pickle
import sys
import time
from collections import Counter,defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.segmentation import watershed
import tifffile

WORK=Path(__file__).resolve().parent
OUT=WORK.parent
ROOT=OUT.parent
DIMS=(269,1026,1025)
FRAMES=(10,11,12)
GROUPS=[(z,min(z+9,DIMS[0])) for z in range(0,DIMS[0],9)]
SHORT=[(z,z+5) for z in range(2,DIMS[0]-4,4)]
Q=8
FLOOR=round(5.0*Q)
STRONG=round(15.0*Q)
# Distances in this ellipse describe seed separation in measured image bins.
# XY physical pixel size has not been supplied.
SEED_RADIUS=np.array([4.5,5.7,5.7])


def source(frame):
    candidates=list((ROOT/'ch-3').glob(f'sep_tp-{frame}_*'))
    if len(candidates)!=1:
        raise RuntimeError(f'Expected one ch-3 TIFF for tp {frame}')
    return candidates[0]


@contextmanager
def open_raw(frame):
    path=source(frame)
    with tifffile.TiffFile(path) as f:
        s=f.series[0]
        if s.shape!=DIMS or s.dtype!=np.uint16 or len(f.pages)!=DIMS[0]:
            raise RuntimeError(f'Unexpected input geometry: {path}')
        offsets=np.array([pg.dataoffsets[0] for pg in f.pages],dtype=np.int64)
        delta=np.diff(offsets)
        if np.all(delta==delta[0]) and delta[0]>=DIMS[1]*DIMS[2]*2 and all(pg.is_contiguous for pg in f.pages):
            with path.open('rb') as raw_file:
                with mmap.mmap(raw_file.fileno(),0,access=mmap.ACCESS_READ) as mapped:
                    raw=np.ndarray(DIMS,dtype=np.dtype(f.byteorder+'u2'),buffer=mapped,offset=int(offsets[0]),
                                   strides=(int(delta[0]),DIMS[2]*2,2))
                    for z in (0,135,268):
                        if not np.array_equal(raw[z,390:420,495:525],f.pages[z].asarray()[390:420,495:525]):
                            raise RuntimeError(f'TIFF mapped-read mismatch at Z {z}')
                    yield raw
            return
        yield f.asarray(maxworkers=1)


def block_score(raw,lo,hi):
    start,stop=max(0,lo-4),min(DIMS[0],hi+4)
    local=ndi.gaussian_filter(raw[start:stop],(1.15,1.35,1.35),output=np.float32,truncate=3.)
    signal=local[lo-start:hi-start]
    signal-=ndi.gaussian_filter(signal,(0.,8.6,8.6),truncate=2.6)
    stripe=ndi.gaussian_filter(signal,(0.,.75,20.),truncate=2.6)
    stripe-=ndi.gaussian_filter1d(stripe,3.4,axis=1,truncate=2.6)
    signal-=.62*np.maximum(stripe,0)
    return np.rint(np.clip(signal*Q,-32768,32767)).astype(np.int16)


def write_score(raw,frame):
    dest=WORK/f'tp{frame:02d}_score.npy'
    if dest.exists():
        return np.load(dest,mmap_mode='r')
    stage=dest.with_suffix('.stage')
    a=np.lib.format.open_memmap(stage,mode='w+',dtype=np.int16,shape=DIMS)
    for z in range(0,DIMS[0],22):
        hi=min(DIMS[0],z+22)
        a[z:hi]=block_score(raw,z,hi)
        if hi>=DIMS[0] or hi%88==0:
            print(f'tp{frame}: filtered native plane {hi}/{DIMS[0]}',flush=True)
    a.flush()
    del a
    stage.replace(dest)
    return np.load(dest,mmap_mode='r')


def encode(z,y,x):
    return int((z*DIMS[1]+y)*DIMS[2]+x)


def zyx(key):
    z,offset=divmod(key,DIMS[1]*DIMS[2])
    y,x=divmod(offset,DIMS[2])
    return z,y,x


def native_maxima(score):
    peaks={}
    low=round(7.5*Q)
    for z in range(0,DIMS[0],22):
        hi=min(DIMS[0],z+22)
        start,stop=max(0,z-2),min(DIMS[0],hi+2)
        slab=score[start:stop]
        m=ndi.maximum_filter(slab,size=(5,7,7))
        sub=slab[z-start:hi-start]
        eligible=(sub>=low)&(sub==m[z-start:hi-start])
        for d,y,x in np.argwhere(eligible):
            strength=int(sub[d,y,x])
            peaks[encode(z+d,y,x)]=[strength,4 if strength>=STRONG else 0]
    return peaks


def mip_votes(raw,score,peaks):
    by_z=defaultdict(list)
    for key in peaks:
        z,y,x=zyx(key)
        by_z[z].append((key,y,x))
    for tag,windows in ((1,GROUPS),(2,SHORT)):
        for lo,hi in windows:
            mip=score[lo:hi].max(axis=0)
            raw_mip=ndi.gaussian_filter(raw[lo:hi].max(axis=0),.95,output=np.float32,truncate=2.5)
            response_top=ndi.maximum_filter(mip,size=9)
            raw_top=ndi.maximum_filter(raw_mip,size=9)
            filt=ndi.maximum_filter((mip>=round(9.25*Q))&(mip==response_top),size=5)
            native=ndi.maximum_filter((mip>=round(8.*Q))&(raw_mip==raw_top),size=5)
            for z in range(lo,hi):
                for key,y,x in by_z[z]:
                    if filt[y,x]:
                        peaks[key][1]|=tag
                    if native[y,x]:
                        peaks[key][1]|=tag*8
    print(f'checked {len(GROUPS)} fixed MIP groups and {len(SHORT)} short windows',flush=True)


def seeds_from(raw,score):
    peaks=native_maxima(score)
    mip_votes(raw,score,peaks)
    keys=[key for key,(v,flags) in peaks.items() if flags and
          (v>=round(9.5*Q) or (flags&3 and flags&24))]
    points=np.array([zyx(k) for k in keys],dtype=np.int16).reshape(-1,3)
    if not len(points):
        raise RuntimeError('No supported native peaks')
    scaled=points/SEED_RADIUS
    tree=cKDTree(scaled)
    order=sorted(range(len(keys)),key=lambda k:(-peaks[keys[k]][0],keys[k]))
    chosen=[]
    used=np.zeros(len(keys),dtype=bool)
    for k in order:
        if not used[k]:
            used[tree.query_ball_point(scaled[k],1.)]=True
            value,flags=peaks[keys[k]]
            chosen.append((*map(int,points[k]),value,flags))
    return chosen


def interface_info(parts,signal,valid):
    result={}
    for axis in range(3):
        lo=[slice(None)]*3
        hi=lo.copy()
        lo[axis]=slice(None,-1)
        hi[axis]=slice(1,None)
        lo,hi=tuple(lo),tuple(hi)
        a,b=parts[lo],parts[hi]
        hit=(a>0)&(b>0)&(a!=b)
        if not hit.any():
            continue
        for u,v,h in zip(a[hit],b[hit],np.minimum(signal[lo][hit],signal[hi][hit])):
            if u in valid and v in valid:
                key=tuple(sorted((int(u),int(v))))
                result[key]=max(result.get(key,0),int(h))
    return result


def seed_component(mask,loc):
    labels,_=ndi.label(mask)
    k=labels[tuple(loc)]
    return labels==k if k else np.zeros_like(mask)


def support_from(mask,signal,loc,peak):
    narrowed=False
    for fraction,base in ((.13,5.),(.19,6.6),(.26,8.1),(.34,9.7)):
        cut=max(round(base*Q),round(fraction*peak))
        support=seed_component(mask&(signal>=cut),loc)
        p=np.argwhere(support)
        if len(p)<65:
            return None
        extent=np.ptp(p,axis=0)+1
        if extent[0]>=3 and len(p)<=6800 and np.all(extent<=np.array([37,40,40])):
            return p,narrowed,cut
        narrowed=True
    return None


def segment(score,seeds,frame):
    floor=np.lib.format.open_memmap(WORK/f'tp{frame:02d}_floor.npy',mode='w+',dtype=bool,shape=DIMS)
    projection=np.zeros(DIMS[1:],dtype=bool)
    for z in range(0,DIMS[0],16):
        sub=score[z:z+16]>=FLOOR
        floor[z:z+len(sub)]=sub
        projection|=sub.any(axis=0)
    floor.flush()
    projection_ids,_=ndi.label(projection)
    xy_boxes=ndi.find_objects(projection_ids)
    seed_groups=defaultdict(list)
    for row in seeds:
        z,y,x=row[:3]
        key=int(projection_ids[y,x])
        if key and floor[z,y,x]:
            seed_groups[key].append(row)
    objects=[]
    neighbors=[]
    for group,records in seed_groups.items():
        ys,xs=xy_boxes[group-1]
        support=np.asarray(floor[:,ys,xs]&(projection_ids[ys,xs]==group)[None,...])
        layers=np.flatnonzero(support.any(axis=(1,2)))
        z0,z1=int(layers[0]),int(layers[-1])+1
        labeled,_=ndi.label(np.ascontiguousarray(support[z0:z1]))
        del support
        boxes=ndi.find_objects(labeled)
        groups=defaultdict(list)
        for row in records:
            z,y,x=row[:3]
            groups[int(labeled[z-z0,y-ys.start,x-xs.start])].append(row)
        for key,rows in groups.items():
            if not key:
                continue
            bz,by,bx=boxes[key-1]
            offset=np.array([z0+bz.start,ys.start+by.start,xs.start+bx.start])
            mask=labeled[bz,by,bx]==key
            region=tuple(slice(o,o+n) for o,n in zip(offset,mask.shape))
            signal=score[region]
            coords=np.array([r[:3] for r in rows])-offset
            if len(rows)==1:
                parts=mask.astype(np.int16)
            else:
                markers=np.zeros(mask.shape,dtype=np.int32)
                markers[tuple(coords.T)]=np.arange(1,len(rows)+1)
                parts=watershed(-signal,markers,mask=mask,connectivity=1)
            particle_boxes=ndi.find_objects(parts)
            valid={}
            for k,(loc,row) in enumerate(zip(coords,rows),1):
                bounds=particle_boxes[k-1]
                if bounds is None:
                    continue
                corner=np.array([s.start for s in bounds])
                result=support_from(parts[bounds]==k,signal[bounds],loc-corner,row[3])
                if result is None:
                    continue
                p,narrowed,cut=result
                p=(p+corner+offset).astype(np.int16)
                flags=set()
                if row[3]<STRONG:
                    flags.add('weak_peak')
                if narrowed:
                    flags.add('tightened_support')
                if np.any((p==0)|(p==(np.array(DIMS)-1))):
                    flags.add('field_edge')
                ident=len(objects)+1
                valid[k]=ident
                objects.append(dict(id=ident,points=p,seed=row[:3],peak=row[3]/Q,
                    flags=flags,sources=row[4],floor=cut/Q))
            if len(valid)>1:
                for (a,b),h in interface_info(parts,signal,valid).items():
                    i,j=valid[a],valid[b]
                    left,right=objects[i-1],objects[j-1]
                    ratio=(h/Q)/min(left['peak'],right['peak'])
                    if ratio>=.56:
                        left['flags'].add('shallow_saddle')
                        right['flags'].add('shallow_saddle')
                        neighbors.append((i,j,round(ratio,4)))
    del floor
    return objects,neighbors


def run(frame):
    start=time.monotonic()
    p=WORK/f'tp{frame:02d}_objects.pkl'
    if p.exists():
        return
    with open_raw(frame) as raw:
        score=write_score(raw,frame)
        seeds=seeds_from(raw,score)
    print(f'tp{frame}: {len(seeds)} raw/MIP-supported seed candidates',flush=True)
    objects,neighbors=segment(score,seeds,frame)
    flags=Counter(k for obj in objects for k in obj['flags'])
    stats={'frame':frame,'seed_count':len(seeds),'masks':len(objects),
           'review':sum(bool(obj['flags']) for obj in objects),'reasons':dict(flags),
           'seconds':round(time.monotonic()-start,1)}
    stage=p.with_suffix('.stage')
    with stage.open('wb') as f:
        pickle.dump((objects,neighbors,stats),f,protocol=5)
    stage.replace(p)
    print(stats,flush=True)


if __name__=='__main__':
    for f in (tuple(map(int,sys.argv[1:])) or FRAMES):
        run(f)
