"""Static-world projection diagnostic using offline camera poses and exact native PTS."""
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
from track1.camera import intrinsics, require_validated
from track1_fmr.rigid_patch import predict_affine, project, triangulate

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'reports/track1_fmr/rigid_patch_probe_v1'


def advance(first, second, points):
    p = points.astype(np.float32).reshape(-1, 1, 2)
    q, good, _ = cv2.calcOpticalFlowPyrLK(first, second, p, None)
    back, returned, _ = cv2.calcOpticalFlowPyrLK(second, first, q, None)
    valid = (good.ravel()>0) & (returned.ravel()>0) & (np.linalg.norm((back-p)[:, 0], axis=1)<1.)
    return q[:, 0], valid


def run(episode, frames, cameras, classify=None):
    aligned = [f for f in frames if f['native_frame_uid'] in cameras]
    if not aligned:
        return dict(episode=episode, status='missing_pose')
    selected = [aligned[0]]
    for f in aligned:
        delta = f['timestamp_us']-selected[-1]['timestamp_us']
        if delta >= 150000:
            selected.append(f)
        if len(selected)==3:
            break
    if len(selected)<3:
        return dict(episode=episode, status='insufficient_span')
    video = frames[0]['video_id']
    timestamps = [f['pts_raw'] for f in selected]
    gray = []
    with av.open(str(ROOT/f'dataset/videos/{video}.MP4')) as container:
        stream = container.streams.video[0]
        container.seek(timestamps[0], stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts == timestamps[len(gray)]:
                gray.append(frame.reformat(width=640, height=360, format='gray').to_ndarray())
            if len(gray)==3:
                break
    if len(gray)!=3:
        raise ValueError('Exact source frame missing')
    rows = [cameras[f['native_frame_uid']] for f in selected]
    poses = [np.reshape(r['T_world_to_camera'], (4,4))[:3] for r in rows]
    row = rows[0]
    k, distortion = intrinsics(dict(params=row['camera_params'],width=row['camera_width'],
                                    height=row['camera_height']),640,360)
    gray = [cv2.undistort(g,k,distortion) for g in gray]
    p = cv2.goodFeaturesToTrack(gray[0], 160, .015, 8)[:,0]
    q, ok = advance(gray[0],gray[1],p)
    p,q = p[ok],q[ok]
    xyz, valid = triangulate(p,q,poses[:2],k)
    prediction, depth = project(xyz,poses[2],k)
    labels = classify(video, selected[0], p, q, k, distortion, poses) if classify else None
    # Predictions are fixed before reading the scoring correspondence.
    end, visible = advance(gray[1],gray[2],q)
    peers = np.flatnonzero(visible)
    scores = []
    for i in peers:
        if not valid[i] or depth[i]<=0:
            continue
        near = peers[peers!=i]
        near = near[np.argsort(np.linalg.norm(q[near]-q[i],axis=1))[:8]]
        if len(near)<3:
            continue
        affine = predict_affine(q[near],end[near],q[i])
        if affine is None:
            continue
        scores.append(dict(feature=int(i), world_xyz=xyz[i].tolist(), predicted_px=prediction[i].tolist(),
                           lk_px=end[i].tolist(), geometry_error=float(np.linalg.norm(prediction[i]-end[i])),
                           affine_error=float(np.linalg.norm(affine-end[i]))))
    if labels is not None:
        for score in scores:
            score.update(labels[score["feature"]])
    return dict(episode=episode, video=video, status='evaluated', pts=timestamps,
                timestamps_us=[f['timestamp_us'] for f in selected], alignment=[r['alignment_status'] for r in rows],
                geometry_scale='reconstruction_units', frame_size=[640,360], initialized=len(ok),
                tracked_pair=len(p), promoted=int(valid.sum()), third_view_fb=int(visible.sum()), scores=scores)


def evaluate(classify=None):
    cv2.setNumThreads(1)
    cohort=json.loads((ROOT/'reports/track1_fmr/observation_identity_v4/native_progress.json').read_text())
    jobs={}
    for entry in cohort:
        ep=entry['episode_id']
        frames=json.loads((ROOT/f'work/track1_fmr/{ep}.keyframe.decode.json').read_text())['frames']
        jobs.setdefault(frames[0]['video_id'],[]).append((ep,frames))
    results=[]
    for video,episodes in jobs.items():
        require_validated(video)
        uids={f['native_frame_uid'] for _,frames in episodes for f in frames}
        path=ROOT/f'canonical/v2/camera_frames.{video}.parquet'
        rows=pq.read_table(path,filters=[('pose_valid','=',True),('native_frame_uid','in',list(uids))],
                           columns=['native_frame_uid','camera_params','camera_width','camera_height',
                                    'T_world_to_camera','alignment_status']).to_pylist()
        cameras={}
        duplicates=set()
        for r in rows:
            uid=r['native_frame_uid']
            if uid in cameras:
                duplicates.add(uid)
            cameras[uid]=r
        for uid in duplicates:
            del cameras[uid]
        results.extend(run(ep,frames,cameras,classify) for ep,frames in episodes)
    return results


if __name__ == "__main__":
    results = evaluate()
    OUT.mkdir(exist_ok=True)
    (OUT/'native.json').write_text(json.dumps(results,allow_nan=False)+'\n')
