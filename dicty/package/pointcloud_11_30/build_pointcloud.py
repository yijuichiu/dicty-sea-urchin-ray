"""One native 3D segmentation centroid per point, both channels, original11–30."""
from pathlib import Path
import csv, hashlib, json, os, pickle
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from plotly.offline import get_plotlyjs

ROOT=Path(__file__).resolve().parent
SEG=ROOT.parent/'segmentation_11_31_ROI'
XY=532/1024;DZ=1.;DT=140
COLORS={2:(55,239,139),3:(255,81,95)}

def main():
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'PLY').mkdir(exist_ok=True)
    frames=[];rows=[];all_xyz=[];all_frame=[];all_ch=[];all_id=[];sources=[];counts=[]
    plydtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1'),('channel','u1'),('local_id','<u2')])
    for t in range(11,31):
        frame={'original_frame':t,'time_s':(t-11)*DT,'channels':{}};parts=[]
        for c in (2,3):
            source=SEG/f'_work/ch{c}_tp{t:02d}/objects.pkl'
            blob=source.read_bytes();objs,neighbors,stats=pickle.loads(blob)
            record=json.loads(source.with_name('result.json').read_text())
            assert record['complete'] and len(objs)==record['masks']
            ids=np.array([o['id'] for o in objs],np.uint16)
            assert np.array_equal(ids,np.arange(1,len(objs)+1))
            xyz=np.array([(o['points'].sum(axis=0,dtype=np.int64)/len(o['points'])+.5)[::-1] for o in objs],np.float64)*[XY,XY,DZ]
            voxels=np.array([len(o['points']) for o in objs],np.int32)
            assert np.isfinite(xyz).all() and (xyz>=0).all() and (xyz<np.array([1025*XY,1026*XY,269*DZ])).all()
            frame['channels'][str(c)]={'x':xyz[:,0].round(6).tolist(),'y':xyz[:,1].round(6).tolist(),'z':xyz[:,2].round(6).tolist(),'ids':ids.tolist(),'count':len(ids)}
            for ident,p,n in zip(ids,xyz,voxels):rows.append([t,(t-11)*DT,c,int(ident),*p,int(n),float(n*XY*XY*DZ)])
            p=np.empty(len(ids),dtype=plydtype)
            for k,a in zip(('x','y','z'),xyz.T):p[k]=a
            for k,v in zip(('red','green','blue'),COLORS[c]):p[k]=v
            p['channel']=c;p['local_id']=ids;parts.append(p)
            all_xyz.append(xyz);all_frame.append(np.full(len(ids),t,np.uint8));all_ch.append(np.full(len(ids),c,np.uint8));all_id.append(ids)
            sources.append({'original_frame':t,'channel':c,'objects_file':str(source),'sha256':hashlib.sha256(blob).hexdigest(),'points':len(ids)})
            counts.append([t,(t-11)*DT,c,len(ids)])
        combined=np.concatenate(parts);ply=ROOT/f'PLY/26110_tp{t:02d}_Ch2_green_Ch3_red.ply'
        header=f'''ply
format binary_little_endian 1.0
comment coordinates_in_micrometres
comment original_frame_{t}_time_from_frame11_s_{(t-11)*DT}
comment local_id_is_independent_for_each_frame_and_channel
element vertex {len(combined)}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property uchar channel
property ushort local_id
end_header
'''.encode('ascii')
        with ply.open('wb') as f:f.write(header);f.write(combined.tobytes())
        assert ply.stat().st_size==len(header)+len(combined)*plydtype.itemsize
        frames.append(frame);print('POINTCLOUD_FRAME',t,'Ch2',len(parts[0]),'Ch3',len(parts[1]),flush=True)
    xyz=np.concatenate(all_xyz);fr=np.concatenate(all_frame);ch=np.concatenate(all_ch);ids=np.concatenate(all_id)
    np.savez_compressed(ROOT/'26110_pointcloud_11_30.npz',xyz_um=xyz,original_frame=fr,channel=ch,local_id=ids,voxel_um_XYZ=np.array([XY,XY,DZ]),frame_interval_s=DT)
    with (ROOT/'26110_pointcloud_11_30.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['original_frame','time_from_frame11_s','channel','local_segmentation_id','x_um','y_um','z_um','voxel_count','volume_um3']);w.writerows(rows)
    with (ROOT/'point_counts.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['original_frame','time_from_frame11_s','channel','point_count']);w.writerows(counts)
    limits=np.stack([xyz.min(axis=0)-8,xyz.max(axis=0)+8],axis=1).round(3).tolist()
    data={'dataset':'26110','frames':frames,'axis_limits_um_XYZ':limits,'frame_interval_s':DT,'voxel_um_XYZ':[XY,XY,DZ],
          'point_definition':'Geometric centroid of every 3D segmentation mask, using voxel centers; full native coordinates in micrometres.',
          'coordinate_formula':'(mean native index XYZ + 0.5) * (0.51953125, 0.51953125, 1) um',
          'ID_definition':'Local segmentation IDs are independent per frame and channel.','channel_colors':{'2':'#37ef8b','3':'#ff515f'}}
    jsdata=json.dumps(data,ensure_ascii=False,separators=(',',':'))
    (ROOT/'pointcloud_data.json').write_text(jsdata,encoding='utf-8')
    template=(ROOT/'viewer.template.html').read_text(encoding='utf-8')
    html=template.replace('__PLOTLY_LIBRARY__',get_plotlyjs()).replace('__POINTCLOUD_DATA__',jsdata)
    (ROOT/'26110_pointcloud_11_30.html').write_text(html,encoding='utf-8')
    report={'passed':True,'frames':list(range(11,31)),'channels':[2,3],'volumes':40,'points_across_all_frames':len(xyz),'point_definition':data['point_definition'],
            'voxel_um_XYZ':[XY,XY,DZ],'frame_interval_seconds':DT,'all_masks_included':True,'all_coordinates_finite_and_inside_native_FOV':True,'PLY_files':20,
            'point_counts':counts,'sources':sources}
    (ROOT/'POINTCLOUD_QA.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (ROOT/'README.md').write_text('''# 26110，第11–30幀點雲

開啟26110_pointcloud_11_30.html，可旋轉、縮放與拖曳時間軸播放20幀。頁面含完整資料及Plotly，不需要網路。

每個3D分割mask以一個幾何質心表示，納入兩個通道的所有mask。Ch2綠色、Ch3紅色；座標為µm，使用原始XYZ校正，沒有空間粗粒化。每幀相隔140秒，頁面時間從原始第11幀算起，至第30幀共44分20秒。

每點對應當幀的一個mask，ID為各幀、各通道獨立編號。質心使用voxel中心座標：(平均原生索引+0.5)×(0.51953125,0.51953125,1)µm。所有幀共用固定座標範圍和µm等比例軸。

PLY/有每幀一份彩色3D點雲。CSV與NPZ包含全部20幀座標；point_counts.csv為逐幀點數；POINTCLOUD_QA.json記錄來源與檢查。所有檔案存於D槽。
''',encoding='utf-8')
    print('POINTCLOUD_20_FRAMES_COMPLETE','total_points',len(xyz),'html_bytes',len(html.encode('utf-8')),flush=True)

if __name__=='__main__':main()
