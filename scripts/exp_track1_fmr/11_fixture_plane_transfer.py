"""Untuned, temporally disjoint fixture-window experiment with exact source frames."""
import importlib
import json
from collections import Counter

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

from track1.camera import intrinsics, require_validated
from track1_fmr.fixture_plane import predict
from track1_fmr.rigid_patch import predict_affine, project, triangulate

base=importlib.import_module('08_probe_native_geometry')
strata=importlib.import_module('09_stratify_native_geometry')
ROOT=base.ROOT
OUT=base.OUT.parent/'fixture_plane_transfer_v1'


def windows(video, excluded):
    table=ROOT/f'canonical/v2/camera_frames.{video}.parquet'
    rows=pq.read_table(table,columns=['timestamp_us','camera_params','camera_width','camera_height',
                                       'T_world_to_camera'],filters=[('pose_valid','=',True)]).to_pylist()
    counts=Counter(r['timestamp_us'] for r in rows)
    rows=sorted((r for r in rows if counts[r['timestamp_us']]==1),key=lambda r:r['timestamp_us'])
    times=np.array([r['timestamp_us'] for r in rows])
    masks=pq.read_table(ROOT/f'canonical/v2/masks.{video}.parquet',columns=['timestamp_us'],
                        filters=[('source_kind','=','manual_sparse'),('entity_name_open','in',sorted(strata.FIXTURES))])
    starts=set(masks['timestamp_us'].to_pylist())
    eligible=[]
    for i,t in enumerate(times):
        if t not in starts or i==0:
            continue
        j=times.searchsorted(t+150000)
        if j>=len(times):
            continue
        h=times.searchsorted(times[j]+150000)
        if h+1>=len(times) or times[h]-t>400000:
            continue
        if any(times[u+1]-times[u-1]>65000 for u in (i,j,h)):
            continue
        if any(t-2000000<=b and times[h]+2000000>=a for a,b in excluded):
            continue
        if eligible and t-times[eligible[-1][0]]<2000000:
            continue
        eligible.append([i,j,h])
    chosen=np.linspace(0,len(eligible)-1,min(8,len(eligible)),dtype=int)
    return [[rows[z-1:z+2] for z in eligible[c]] for c in chosen]


def evaluate(video, triplet):
    ts=[v[1]['timestamp_us'] for v in triplet]
    rows=pq.read_table(ROOT/f'canonical/v1/frames.{video}.parquet',columns=['timestamp_us','pts_raw'],
                       filters=[('timestamp_us','in',ts)]).to_pylist()
    pts={r['timestamp_us']:r['pts_raw'] for r in rows}
    wanted=[pts[t] for t in ts]
    gray=[]
    with av.open(str(ROOT/f'dataset/videos/{video}.MP4')) as container:
        stream=container.streams.video[0]
        container.seek(wanted[0],stream=stream,backward=True)
        for frame in container.decode(stream):
            if frame.pts==wanted[len(gray)]:
                gray.append(frame.reformat(width=640,height=360,format='gray').to_ndarray())
            if len(gray)==3:
                break
    assert len(gray)==3
    row=triplet[0][1]
    k,d=intrinsics(dict(params=row['camera_params'],width=row['camera_width'],height=row['camera_height']),640,360)
    gray=[cv2.undistort(g,k,d) for g in gray]
    poses={o:[np.reshape(v[o+1]['T_world_to_camera'],(4,4))[:3] for v in triplet] for o in (-1,0,1)}
    empty=dict(video=video,timestamps_us=ts,pts=wanted,targets=0,scores=[])
    corners=cv2.goodFeaturesToTrack(gray[0],500,.01,5)
    if corners is None:
        return empty
    p=corners[:,0]
    q,ok=base.advance(gray[0],gray[1],p)
    p,q=p[ok],q[ok]
    if not len(p):
        return empty
    labels=strata.classify(video,dict(timestamp_us=ts[0]),p,q,k,d,poses[0])
    groups={}
    for i,label in enumerate(labels):
        if label['group']=='fixed_fixture':
            groups.setdefault(label['mask_uid'],[]).append(i)
    pending=[]
    for uid,ids in groups.items():
        # Fixed target split before seeing the second-to-third-view correspondences.
        targets=ids[::3]
        peers=[i for i in ids if i not in targets]
        models=predict(p[peers],q[peers],p[targets],k,poses)
        xyz,_=triangulate(p[targets],q[targets],poses[0][:2],k)
        nominal,z=project(xyz,poses[0][2],k)
        for j,i in enumerate(targets):
            pred={'velocity':q[i]+(q[i]-p[i])*(ts[2]-ts[1])/(ts[1]-ts[0])}
            if z[j]>0:
                pred['triangulated']=nominal[j]
            if models:
                pred.update(mixed=models['mixed'][j],fixed=models['fixed'][j],
                            selected=models['selected'][j],nominal_plane=models['nominal'][j])
            pending.append((i,uid,peers,pred,models.get('losses',{})))
    end,visible=base.advance(gray[1],gray[2],q)
    scores=[]
    for i,uid,peers,pred,losses in pending:
        if not visible[i]:
            continue
        near=[j for j in peers if visible[j]]
        near=sorted(near,key=lambda j:np.linalg.norm(q[j]-q[i]))[:8]
        if len(near)>=3:
            aff=predict_affine(q[near],end[near],q[i])
            if aff is not None:
                pred['affine']=aff
        scores.append(dict(feature=i,mask_uid=uid,losses=losses,
                           errors={m:float(np.linalg.norm(x-end[i])) for m,x in pred.items() if np.isfinite(x).all()}))
    return dict(video=video,timestamps_us=ts,pts=wanted,targets=len(pending),scores=scores)


if __name__=='__main__':
    cv2.setNumThreads(1)
    excluded={}
    for entry in json.loads((base.OUT.parent/'observation_identity_v4/native_progress.json').read_text()):
        ep=entry['episode_id']
        frames=json.loads((ROOT/f'work/track1_fmr/{ep}.keyframe.decode.json').read_text())['frames']
        excluded.setdefault(frames[0]['video_id'],[]).append((frames[0]['timestamp_us'],frames[-1]['timestamp_us']))
    out=[]
    for video,ranges in sorted(excluded.items()):
        require_validated(video)
        for triplet in windows(video,ranges):
            out.append(evaluate(video,triplet))
        print(video,len(out),flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT/'windows.json').write_text(json.dumps(out,allow_nan=False)+'\n')
