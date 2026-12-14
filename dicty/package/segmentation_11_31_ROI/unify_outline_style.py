"""Apply one segmentation contour style without rewriting any pixel payload."""
from pathlib import Path
import csv,json,os,struct
import numpy as np
import tifffile
import outline_export as out

ROOT=Path(__file__).resolve().parent

def merged_rois(rois):
    groups={};white=[]
    for r in rois:
        h=struct.unpack_from('>I',r,60)[0]
        c,z,t=struct.unpack_from('>3I',r,h+4)
        if z==0 and t==0:
            assert struct.unpack_from('>I',r,40)[0]==out.WHITE
            white.append(r);continue
        assert c==0 and z>0 and t>0
        groups.setdefault((t,z),[]).append(r)
    assert len(white)<=1
    result=[]
    for (t,z),parts in sorted(groups.items()):
        paths=b''.join(r[64:struct.unpack_from('>I',r,60)[0]] for r in parts)
        bounds=np.array([struct.unpack_from('>4H',r,8) for r in parts])
        box=(int(bounds[:,0].min()),int(bounds[:,1].min()),int(bounds[:,2].max()),int(bounds[:,3].max()))
        name=f'Segmentation_T{t}_Z{z}'.encode('utf-16be');h=64+len(paths)
        r=bytearray(h+64+len(name));r[:4]=b'Iout';struct.pack_into('>H',r,4,228);r[6]=1
        struct.pack_into('>4H',r,8,*box);struct.pack_into('>H',r,34,1)
        struct.pack_into('>I',r,36,len(paths)//4);struct.pack_into('>I',r,40,out.CYAN)
        struct.pack_into('>I',r,60,h);r[64:h]=paths
        struct.pack_into('>3I',r,h+4,0,z,t);struct.pack_into('>2I',r,h+16,h+64,len(name)//2)
        struct.pack_into('>f',r,h+36,1.25);r[h+64:]=name
        result.append(bytes(r))
    return result

def edit_metadata(path,change):
    with tifffile.TiffFile(path,mode='r+') as f:
        layout=[(int(p.dataoffsets[0]),int(p.databytecounts[0])) for p in f.pages]
        starts=np.array([x for x,n in layout]);ends=starts+np.array([n for x,n in layout])
        def outside_pixels(lo,hi):assert not np.any((lo<ends)&(hi>starts))
        md=f.imagej_metadata.copy();change(md)
        for code,dtype,count,value,_ in tifffile.tifffile.imagej_metadata_tag(md,f.byteorder):
            tag=f.pages[0].tags[code]
            outside_pixels(tag.offset,tag.offset+12)
            outside_pixels(tag.valueoffset,tag.valueoffset+tag.count*struct.calcsize(tifffile.TIFF.DATA_FORMATS[tag.dtype]))
            newtag=tag.overwrite(value,dtype=dtype)
            outside_pixels(newtag.valueoffset,newtag.valueoffset+len(value))
    with tifffile.TiffFile(path) as f:
        assert [(int(p.dataoffsets[0]),int(p.databytecounts[0])) for p in f.pages]==layout
        assert f.series[0].shape==(3,269,out.HEIGHT,out.WIDTH) and f.series[0].dtype==np.dtype('uint16')
        return f.imagej_metadata

def main():
    for qpath in sorted(ROOT.glob('Ch*/*_checks.json')):
        q=out.read(qpath)
        if q.get('uniform_segmentation_contour_color')=='cyan':continue
        path=Path(q['file']);frames=q['frame_range'];c=q['channel']
        with tifffile.TiffFile(path) as f:
            rois=merged_rois(f.imagej_metadata['Overlays'])
        def raw_change(md):
            md['Overlays']=rois
            md['Info']=out.metadata(frames,c,rois,md['Ranges'])['Info']
        md=edit_metadata(path,raw_change)
        assert md['Overlays']==rois
        assert all(struct.unpack_from('>I',r,40)[0]==out.CYAN for r in rois)
        def label_change(md):md['Info']=f'3D watershed segmentation labels; original frames{frames}, Ch{c}; independent IDs per frame.'
        edit_metadata(Path(q['label_file']),label_change)
        table=qpath.with_name(qpath.name.replace('_checks.json','_cells.csv'))
        with table.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.reader(f))
        if rows and 'review_flags' in rows[0]:
            index=rows[0].index('review_flags');rows=[[v for i,v in enumerate(row) if i!=index] for row in rows]
            temp=table.with_suffix('.partial.csv')
            with temp.open('w',newline='',encoding='utf-8-sig') as f:csv.writer(f).writerows(rows)
            os.replace(temp,table)
        out.verify_java(path,3,len(rois),Path(q['preview']))
        q['segmentation_counts']=q.pop('candidate_counts',q.get('segmentation_counts'))
        q.pop('review_counts',None)
        q.update(overlay_count=len(rois),file_bytes=path.stat().st_size,uniform_segmentation_contour_color='cyan',whole_sample_ROI_drawn=False,metadata_only_update_pixel_payloads_untouched=True)
        out.write(qpath,q)
        print('UNIFORM_OUTLINES_VERIFIED',c,frames,'overlays',len(rois),flush=True)
    print('EXISTING_OUTLINE_STYLE_UPDATE_COMPLETE',flush=True)

if __name__=='__main__':main()
