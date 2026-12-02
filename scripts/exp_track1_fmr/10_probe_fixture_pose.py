"""Fixed-cohort pose substitution and conditional triangulation sensitivity."""
import importlib
import json

import numpy as np
import pyarrow.parquet as pq

from track1_fmr.rigid_patch import project, triangulate

base = importlib.import_module('08_probe_native_geometry')


def assess(p, q, k, poses, target):
    xyz, possible = triangulate(p, q, poses[:2], k, 0., np.inf)
    predicted, z = project(xyz, poses[2], k)
    valid = possible & (z > 0)
    _, qualified = triangulate(p, q, poses[:2], k)
    errors = np.linalg.norm(predicted-target, axis=1)
    return dict(projectable=int(valid.sum()), passed_original_gates=int((qualified & valid).sum()),
                mean_px=float(errors[valid].mean()) if valid.any() else None)


def analyze(case, p, q, k, poses, labels):
    rows = [r for r in case['scores'] if r['group']=='fixed_fixture']
    indices = [r['feature'] for r in rows]
    peers=[i for i,label in enumerate(labels) if label['group']=='fixed_fixture' and i not in indices]
    peer_p,peer_q=p[peers],q[peers]
    p,q = p[indices].astype(float),q[indices].astype(float)
    target = np.array([r['lk_px'] for r in rows])
    stamps = case['timestamps_us']
    table = pq.read_table(base.ROOT/f"canonical/v2/camera_frames.{case['video']}.parquet",
                          columns=['timestamp_us','T_world_to_camera','alignment_error_us','alignment_status'],
                          filters=[('pose_valid','=',True),('timestamp_us','>=',stamps[0]-500000),
                                   ('timestamp_us','<=',stamps[-1]+500000)]).to_pylist()
    # Exclude ambiguous timestamp joins as in the native probe.
    times = [r['timestamp_us'] for r in table]
    timeline = sorted((r for r in table if times.count(r['timestamp_us'])==1),key=lambda r:r['timestamp_us'])
    times = [r['timestamp_us'] for r in timeline]
    centers = [times.index(t) for t in stamps]
    trials=[]
    for offsets in [(0,0,0)]+[tuple(d if j in axes else 0 for j in range(3))
                              for axes in [(0,), (1,), (2,), (0,1,2)] for d in [-1,1]]:
        ix = [a+b for a,b in zip(centers,offsets)]
        if min(ix)<0 or max(ix)>=len(times) or sorted(set(ix))!=ix:
            continue
        candidate = [np.reshape(timeline[i]['T_world_to_camera'],(4,4))[:3] for i in ix]
        peer_error=None
        if peers and len(set(offsets))==1:
            residual=importlib.import_module('09_stratify_native_geometry').epipolar_error(peer_p,peer_q,k,candidate)
            if np.isfinite(residual).all():
                peer_error=float(np.median(residual))
        trials.append(dict(peer_epipolar_px=peer_error, offsets=offsets,delta_us=[times[i]-t for i,t in zip(ix,stamps)],
                           **assess(p,q,k,candidate,target)))
    baseline = np.mean([r['geometry_error'] for r in rows])
    assert np.isclose(trials[0]['mean_px'],baseline) and trials[0]['passed_original_gates']==len(rows)
    xyz,_ = triangulate(p,q,poses[:2],k)
    nominal,depth = project(xyz,poses[2],k)
    rng=np.random.default_rng(20261118)
    shifts=[]
    relative_depth=[]
    accepted=0
    for _ in range(256):
        a=p+rng.normal(0,.5,p.shape)
        b=q+rng.normal(0,.5,q.shape)
        candidate,possible=triangulate(a,b,poses[:2],k,0.,np.inf)
        _,qualified=triangulate(a,b,poses[:2],k)
        uv,z=project(candidate,poses[2],k)
        positive=possible & (z>0)
        accepted+=int((qualified & positive).sum())
        shifts.extend(np.linalg.norm(uv[positive]-nominal[positive],axis=1))
        relative_depth.extend(np.abs(z[positive]/depth[positive]-1))
    return dict(disjoint_peer_count=len(peers),episode=case['episode'],points=len(p),timestamps_us=stamps,
                alignment_error_us=[timeline[i]['alignment_error_us'] for i in centers],
                alignment_status=case['alignment'],affine_mean_px=np.mean([r['affine_error'] for r in rows]),
                pose_trials=trials,noise=dict(draws_per_point=256,sigma_px=.5,
                    projectable=len(shifts),passed_original_gates=accepted,
                    displacement_px_p50_p95=np.percentile(shifts,[50,95]).tolist(),
                    relative_depth_change_p50_p95=np.percentile(relative_depth,[50,95]).tolist()))


def main():
    cases=json.loads((base.OUT.parent/'rigid_patch_strata_v1/points.json').read_text())
    cases={c['video']:c for c in cases if any(r['group']=='fixed_fixture' for r in c['scores'])}
    results={}
    def capture(video,frame,p,q,k,distortion,poses):
        case=cases.get(video)
        if case and frame['timestamp_us']==case['timestamps_us'][0]:
            labels=importlib.import_module('09_stratify_native_geometry').classify(video,frame,p,q,k,distortion,poses)
            results[video]=analyze(case,p,q,k,poses,labels)
        return [{} for _ in p]
    base.evaluate(capture)
    assert set(results)==set(cases)
    out=base.OUT.parent/'rigid_patch_pose_v1'
    out.mkdir(exist_ok=True)
    (out/'result.json').write_text(json.dumps(results,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main()
