"""Track the existing 20-frame, two-channel native-um centroid cloud with btrack."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import time

ROOT = Path(__file__).resolve().parent
WORK = ROOT / '_work'
WORK.mkdir(parents=True, exist_ok=True)
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['TEMP'] = os.environ['TMP'] = str(WORK)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import btrack
from btrack.config import TrackerConfig
from btrack.models import MotionModel, HypothesisModel
from btrack.constants import BayesianUpdates
from btrack.io import objects_from_dict

SOURCE = ROOT.parent / 'pointcloud_11_30' / '26110_pointcloud_11_30.csv'
XYZ = ['x_um', 'y_um', 'z_um']
DT = 140

def save_json(path, data):
    path = Path(path)
    temporary = path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temporary, path)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def calibrate(df):
    mutual, nearest, spacing = [], [], []
    for t in range(11, 30):
        a = df.loc[df.original_frame.eq(t), XYZ].to_numpy()
        b = df.loc[df.original_frame.eq(t+1), XYZ].to_numpy()
        distances, indexes = cKDTree(b).query(a, k=2)
        reverse = cKDTree(a).query(b)[1]
        match = reverse[indexes[:, 0]] == np.arange(len(a))
        mutual.extend(distances[match, 0])
        nearest.extend(distances[:, 0])
        spacing.extend(cKDTree(a).query(a, k=2)[0][:, 1])
    quantiles = [.1, .5, .9, .95, .99]
    q = np.quantile(mutual, quantiles)
    radius = float(np.clip(np.ceil(1.5*q[-1]), 10, 20))
    return dict(quantiles=quantiles, mutual_nearest_displacement_um=np.asarray(q).tolist(),
                nearest_displacement_um=np.quantile(nearest, quantiles).tolist(),
                within_frame_spacing_um=np.quantile(spacing, quantiles).tolist(),
                max_search_radius_um=radius,
                radius_rule='ceil(1.5 * pooled mutual-nearest-neighbor displacement 99th percentile), clipped to [10,20] um; heuristic, not validated ground truth')

def configuration(calibration, scale=1.0):
    identity = np.eye(3)
    a = np.block([[identity, identity], [np.zeros((3, 3)), identity]])
    h = np.block([identity, np.zeros((3, 3))])
    q = 1.5**2 * np.block([[.25*identity, .5*identity], [.5*identity, identity]])
    motion = MotionModel(name='native_um_3D_constant_velocity', measurements=3, states=6,
                         A=a, H=h, P=np.diag([4.,4.,9.,16.,16.,16.]),
                         R=np.diag([1.,1.,2.25])*scale**2, Q=q*scale**2,
                         dt=1., accuracy=3., max_lost=2, prob_not_assign=.1)
    hypothesis = HypothesisModel(name='birth_death_gap_link_no_divisions',
        hypotheses=['P_FP','P_init','P_term','P_link'], lambda_time=2., lambda_dist=5.,
        lambda_link=4., lambda_branch=5., eta=1e-10, theta_dist=5., theta_time=1.,
        dist_thresh=calibration['max_search_radius_um'], time_thresh=3., apop_thresh=2,
        segmentation_miss_rate=.1, apoptosis_rate=.01, relax=True)
    return TrackerConfig(name='26110_centroids_Ch_separate_20frames', motion_model=motion,
        hypothesis_model=hypothesis, max_search_radius=calibration['max_search_radius_um'],
        update_method=BayesianUpdates.APPROXIMATE, tracking_updates=['MOTION'],
        return_kalman=False, store_candidate_graph=False,
        optimizer_options={'tm_lim':120000,'msg_lev':'GLP_MSG_ERR'}, enable_optimisation=True)

def objects(df):
    values = {k: df[col].to_numpy() for k, col in zip(('x','y','z'), XYZ)}
    values.update(ID=df.index.to_numpy(dtype=np.int64),
                  t=df.original_frame.to_numpy(dtype=np.int64)-11,
                  local_segmentation_id=df.local_segmentation_id.to_numpy(dtype=np.int64),
                  volume_um3=df.volume_um3.to_numpy(),
                  original_frame=df.original_frame.to_numpy(dtype=np.int64),
                  channel=df.channel.to_numpy(dtype=np.int64))
    return objects_from_dict(values)

def track_metrics(tracks, df):
    seen, links, lengths = [], [], []
    for tr in tracks:
        refs = np.array(tr.refs)
        real = np.array(tr.dummy) == False
        ids = refs[real]
        seen.extend(ids.tolist())
        lengths.append(len(ids))
        coords = np.stack([tr.x, tr.y, tr.z], axis=1)[real]
        ts = np.asarray(tr.t)[real]
        if len(ts)>1:
            links.extend((np.linalg.norm(np.diff(coords,axis=0),axis=1)/np.diff(ts)).tolist())
    assert len(seen) == len(set(seen)), 'An observation belongs to multiple tracks'
    assert set(seen).issubset(set(df.index)), 'Unknown source object reference'
    return dict(tracks=len(tracks), assigned_observations=len(seen), total_observations=len(df),
                unassigned_observations=len(df)-len(seen),
                tracks_ge3=int(np.sum(np.asarray(lengths)>=3)),
                singletons=int(np.sum(np.asarray(lengths)==1)),
                observed_length_median=float(np.median(lengths)) if lengths else 0.,
                step_um_per_frame_q50_q95_q99=np.quantile(links,[.5,.95,.99]).tolist() if links else [])

def run_channel(df, c, pilot=False):
    # btrack.append() renumbers object IDs consecutively within each session.
    # Keep this local row index aligned with refs; source identity is the
    # unchanged (original_frame, channel, local_segmentation_id) tuple.
    df = df.reset_index(drop=True)
    dest = ROOT / ('pilot' if pilot else f'Ch{c}')
    dest.mkdir(exist_ok=True)
    cal = calibrate(df)
    save_json(ROOT/f'calibration_Ch{c}.json', cal)
    data = df.loc[df.original_frame.le(15)] if pilot else df
    cfg = configuration(cal)
    save_json(dest/f'config_Ch{c}.json', json.loads(cfg.model_dump_json()))
    begin = time.time()
    with btrack.BayesianTracker(verbose=True) as tracker:
        tracker.configure(cfg)
        tracker.volume = ((0.,1025*532/1024),(0.,1026*532/1024),(0.,269.))
        tracker.append(objects(data))
        # Use the documented default chunk size; check every input observation
        # is returned before allowing the optimizer to reject any tracklets.
        tracker.track(step_size=100)
        pre = track_metrics(tracker.tracks, data)
        initial_refs={int(r) for tr in tracker.tracks for r,dummy in zip(tr.refs,tr.dummy) if not dummy}
        missing=sorted(set(data.index)-initial_refs)
        if missing:
            data.loc[missing].to_csv(dest/f'Ch{c}_unassigned_by_linker.csv',index=False,encoding='utf-8-sig')
        # Keep every input point in the delivery, explicitly flagging any
        # observations the native linker does not return in its tracklets.
        if pilot:
            report = dict(channel=c,stage='motion_only_pilot',frames=[11,15],calibration=cal,
                          metrics=pre,seconds=time.time()-begin)
            save_json(dest/f'pilot_Ch{c}.json',report)
            print('PILOT_COMPLETE', json.dumps(report), flush=True)
            return report
        save_json(dest/'motion_only_metrics.json', pre)
        # Preserve the original tracklet references before the global optimizer.
        save_json(dest/'motion_only_tracklets.json',[
            dict(track_id=int(tr.ID),refs=list(map(int,tr.refs)),t=list(map(int,tr.t)),dummy=list(map(bool,tr.dummy)))
            for tr in tracker.tracks])
        save_json(ROOT/'progress.json',dict(stage='global_optimization',channel=c,elapsed_s=time.time()-begin))
        chosen = tracker.optimise()
        if not chosen:
            raise RuntimeError(f'Ch{c}: btrack global optimization failed; motion-only data saved')
        tracks = tracker.tracks
        tracker.export(dest/f'26110_Ch{c}_btrack.h5', obj_type=f'obj_type_Ch{c}')
        post = track_metrics(tracks, data)
        assignments = pd.DataFrame(index=data.index)
        assignments['btrack_id'] = -1
        assignments['track_key'] = ''
        assignments['assignment_status'] = 'rejected_by_global_optimizer'
        assignments.loc[missing,'assignment_status'] = 'unassigned_by_btrack_linker'
        trajectory_records, summary, predicted = [], [], []
        for tr in tracks:
            key = f'Ch{c}_T{int(tr.ID):05d}'
            refs = np.asarray(tr.refs,dtype=np.int64)
            ts = np.asarray(tr.t,dtype=np.int64)
            real = ~np.asarray(tr.dummy,dtype=bool)
            coords = np.stack([tr.x,tr.y,tr.z],axis=1)
            assert np.all(np.diff(ts)>0), 'Non-increasing track time'
            real_refs, real_t, real_xyz = refs[real],ts[real],coords[real]
            source_xyz = data.loc[real_refs,XYZ].to_numpy()
            assert np.array_equal(source_xyz,real_xyz), 'Observed centroid coordinates were changed'
            assignments.loc[real_refs,['btrack_id','track_key','assignment_status']] = [int(tr.ID),key,'tracked']
            local_ids = np.full(len(ts),-1,dtype=int)
            local_ids[real] = data.loc[real_refs,'local_segmentation_id'].to_numpy(dtype=int)
            for t,point in zip(ts[~real],coords[~real]):
                predicted.append(dict(channel=c,btrack_id=int(tr.ID),track_key=key,frame_index=int(t),
                    original_frame=int(t+11),time_from_frame11_s=int(t*DT),x_um=point[0],y_um=point[1],z_um=point[2],is_observed=False))
            increments = np.linalg.norm(np.diff(real_xyz,axis=0),axis=1)
            gaps = np.diff(real_t)
            duration = int((real_t[-1]-real_t[0])*DT)
            summary.append(dict(channel=c,btrack_id=int(tr.ID),track_key=key,start_frame=int(real_t[0]+11),
                end_frame=int(real_t[-1]+11),observed_points=int(real.sum()),gap_predictions=int((~real).sum()),
                span_frames=int(real_t[-1]-real_t[0]+1),duration_s=duration,
                path_length_um=float(increments.sum()),net_displacement_um=float(np.linalg.norm(real_xyz[-1]-real_xyz[0])),
                mean_speed_um_per_min=float(increments.sum()/duration*60) if duration else 0.,
                max_step_um_per_frame=float(np.max(increments/gaps)) if len(gaps) else 0.,
                fate=tr.fate.name,parent=int(tr.parent or 0),root=int(tr.root or tr.ID)))
            trajectory_records.append(dict(channel=c,id=int(tr.ID),key=key,
                t=ts.tolist(),x=coords[:,0].round(6).tolist(),y=coords[:,1].round(6).tolist(),z=coords[:,2].round(6).tolist(),
                dummy=(~real).tolist(),local_ids=local_ids.tolist(),observed_count=int(real.sum())))
        result = data.join(assignments)
        result['btrack_id'] = result['btrack_id'].astype(int)
        result['frame_index'] = result.original_frame-11
        result.to_csv(dest/f'26110_Ch{c}_tracked_points.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(summary).to_csv(dest/f'26110_Ch{c}_tracks_summary.csv',index=False,encoding='utf-8-sig')
        predicted_cols=['channel','btrack_id','track_key','frame_index','original_frame','time_from_frame11_s','x_um','y_um','z_um','is_observed']
        pd.DataFrame(predicted,columns=predicted_cols).to_csv(dest/f'26110_Ch{c}_gap_predictions.csv',index=False,encoding='utf-8-sig')
        save_json(dest/'trajectories.json',trajectory_records)
        report = dict(channel=c,complete=True,btrack_version=btrack.__version__,before_global=pre,after_global=post,
            unassigned_by_native_linker=len(missing),
            optimization_selected_hypotheses=len(chosen),seconds=time.time()-begin,calibration=cal,
            real_coordinates_unchanged=True,channels_tracked_separately=True,divisions_enabled=False)
        save_json(dest/'tracking_QA.json',report)
        print('CHANNEL_TRACKING_COMPLETE',json.dumps(report),flush=True)
        return report

def build_links(df, trajectories, calibrations):
    trees = {(int(c),int(t)):cKDTree(d[XYZ].to_numpy()) for (c,t),d in df.groupby(['channel','original_frame'])}
    ids = {(int(c),int(t)):d.local_segmentation_id.to_numpy(dtype=int) for (c,t),d in df.groupby(['channel','original_frame'])}
    links=[]
    for tr in trajectories:
        real=np.flatnonzero(~np.asarray(tr['dummy'],dtype=bool))
        coords=np.stack([tr['x'],tr['y'],tr['z']],axis=1)
        for a,b in zip(real[:-1],real[1:]):
            c=tr['channel'];t1=tr['t'][a]+11;t2=tr['t'][b]+11;gap=t2-t1
            distance=float(np.linalg.norm(coords[b]-coords[a]))
            nearest,idx=trees[c,t2].query(coords[a],k=2)
            matching_nearest=int(ids[c,t2][idx[0]])==tr['local_ids'][b]
            ambiguous=bool(nearest[1]-nearest[0]<1.)
            large=bool(distance/gap>calibrations[str(c)]['mutual_nearest_displacement_um'][-1])
            reasons=[]
            if gap>1:reasons.append('gap_link')
            if not matching_nearest:reasons.append('not_nearest_next_detection')
            if ambiguous:reasons.append('nearby_alternative_within_1um')
            if large:reasons.append('large_step_vs_mutual_NN_q99')
            links.append(dict(channel=c,track_key=tr['key'],btrack_id=tr['id'],from_frame=t1,to_frame=t2,
                from_local_id=tr['local_ids'][a],to_local_id=tr['local_ids'][b],gap_frames=gap-1,
                displacement_um=distance,speed_um_per_min=distance/(gap*DT)*60,
                nearest_next_detection=matching_nearest,alternative_distance_margin_um=float(nearest[1]-nearest[0]),
                review_needed=bool(reasons),review_reasons=';'.join(reasons)))
    return pd.DataFrame(links)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--channels',nargs='+',type=int,default=[2,3])
    args=parser.parse_args()
    df=pd.read_csv(SOURCE)
    assert set(df.original_frame)==set(range(11,31)) and set(df.channel)=={2,3}
    assert not df.duplicated(['original_frame','channel','local_segmentation_id']).any()
    assert np.isfinite(df[XYZ]).all().all()
    assert np.array_equal(df.time_from_frame11_s,(df.original_frame-11)*DT)
    baseline=sha(SOURCE)
    reports=[]
    for c in args.channels:
        save_json(ROOT/'progress.json',dict(stage='motion_tracking',channel=c,pilot=args.pilot))
        reports.append(run_channel(df.loc[df.channel.eq(c)],c,args.pilot))
    assert sha(SOURCE)==baseline, 'Input point cloud changed'
    if args.pilot:return
    if not all((ROOT/f'Ch{c}/tracking_QA.json').exists() for c in (2,3)):return
    tables=[pd.read_csv(ROOT/f'Ch{c}/26110_Ch{c}_tracked_points.csv',keep_default_na=False) for c in (2,3)]
    all_points=pd.concat(tables,ignore_index=True).sort_values(['original_frame','channel','local_segmentation_id'])
    assert len(all_points)==len(df)
    all_points.to_csv(ROOT/'26110_btrack_11_30_tracked_points.csv',index=False,encoding='utf-8-sig')
    summaries=pd.concat([pd.read_csv(ROOT/f'Ch{c}/26110_Ch{c}_tracks_summary.csv') for c in (2,3)],ignore_index=True)
    summaries.to_csv(ROOT/'26110_btrack_11_30_tracks_summary.csv',index=False,encoding='utf-8-sig')
    trajectories=sum([json.loads((ROOT/f'Ch{c}/trajectories.json').read_text()) for c in (2,3)],[])
    cal={str(c):json.loads((ROOT/f'calibration_Ch{c}.json').read_text()) for c in (2,3)}
    links=build_links(df,trajectories,cal)
    links.to_csv(ROOT/'26110_btrack_11_30_links_review.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(ROOT/'26110_btrack_11_30.npz',xyz_um=all_points[XYZ].to_numpy(),
        original_frame=all_points.original_frame.to_numpy(),channel=all_points.channel.to_numpy(),
        local_segmentation_id=all_points.local_segmentation_id.to_numpy(),btrack_id=all_points.btrack_id.to_numpy(),
        track_key=all_points.track_key.to_numpy(dtype=str),frame_interval_s=DT)
    by_frame=[]
    for t,d in all_points.groupby('original_frame'):
        channels={}
        for c,p in d.groupby('channel'):
            channels[str(c)]=dict(x=p.x_um.round(6).tolist(),y=p.y_um.round(6).tolist(),z=p.z_um.round(6).tolist(),
                ids=p.local_segmentation_id.tolist(),track_ids=p.btrack_id.tolist(),keys=p.track_key.tolist(),
                volume=p.volume_um3.round(3).tolist(),count=len(p))
        by_frame.append(dict(original_frame=int(t),time_s=int((t-11)*DT),channels=channels))
    original=json.loads((SOURCE.parent/'pointcloud_data.json').read_text(encoding='utf-8'))
    dataset=dict(dataset='26110',frames=by_frame,tracks=trajectories,frame_interval_s=DT,
        axis_limits_um_XYZ=original['axis_limits_um_XYZ'],channel_colors=original['channel_colors'],
        source_sha256=baseline,btrack_version=btrack.__version__,outer_ROI_drawn=False)
    save_json(ROOT/'tracking_data.json',dataset)
    report=dict(passed=True,complete=True,btrack_version=btrack.__version__,python=platform.python_version(),
        source=str(SOURCE),source_sha256=baseline,source_unchanged=True,original_frames=list(range(11,31)),
        frame_interval_seconds=DT,observed_points=len(df),tracked_observations=int(all_points.btrack_id.ge(0).sum()),
        rejected_observations=int(all_points.btrack_id.lt(0).sum()),total_tracks=len(summaries),
        unassigned_by_native_linker=int(all_points.assignment_status.eq('unassigned_by_btrack_linker').sum()),
        rejected_by_global_optimizer=int(all_points.assignment_status.eq('rejected_by_global_optimizer').sum()),
        tracks_ge3_observations=int(summaries.observed_points.ge(3).sum()),
        tracks_all20_observed_frames=int(summaries.observed_points.eq(20).sum()),
        observed_links=len(links),links_flagged_for_review=int(links.review_needed.sum()),
        no_forced_cell_count=True,no_cross_channel_links=True,whole_sample_ROI_drawn=False,
        predicted_gap_points_separate_from_observations=True,
        channels=[json.loads((ROOT/f'Ch{c}/tracking_QA.json').read_text()) for c in (2,3)],
        limitations='Automatic centroid-only associations without manual ground truth. Review flags are geometry heuristics, not posterior confidence probabilities; cell divisions are not inferred.')
    save_json(ROOT/'TRACKING_QA.json',report)
    save_json(ROOT/'progress.json',dict(stage='complete',complete=True,total_tracks=len(summaries)))
    print('ALL20FRAMES_BTRACK_COMPLETE',json.dumps({k:v for k,v in report.items() if k!='channels'}),flush=True)

if __name__=='__main__':main()
