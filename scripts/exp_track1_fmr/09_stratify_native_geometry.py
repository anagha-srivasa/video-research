"""Classify first-view material independently of third-view prediction errors."""
import importlib
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from pipeline.geometry import rasterize

probe = importlib.import_module('08_probe_native_geometry')
OUT = probe.OUT.parent/'rigid_patch_strata_v1'
FIXTURES = {'sink', 'hob', 'hob/cooktop/stovetop'}


def epipolar_error(p, q, k, poses):
    r = poses[1][:,:3] @ poses[0][:,:3].T
    x,y,z = poses[1][:,3] - r @ poses[0][:,3]
    cross = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    inv = np.linalg.inv(k)
    f = inv.T @ cross @ r @ inv
    lines = np.column_stack((p,np.ones(len(p)))) @ f.T
    norm = np.linalg.norm(lines[:,:2],axis=1)
    residual = np.abs(np.sum(lines*np.column_stack((q,np.ones(len(q)))),axis=1))
    return np.divide(residual,norm,out=np.full(len(p),np.nan),where=norm>1e-10)


def classify(video, frame, p, q, k, distortion, poses):
    rows = pq.read_table(probe.ROOT/f'canonical/v2/masks.{video}.parquet',
                         filters=[('timestamp_us','=',frame['timestamp_us']),('source_kind','=','manual_sparse')]).to_pylist()
    # LK runs on undistorted images. Project bearings back into distorted annotation space.
    rays = np.column_stack((p,np.ones(len(p)))) @ np.linalg.inv(k).T
    distorted = cv2.projectPoints(rays,np.zeros(3),np.zeros(3),k,distortion)[0][:,0]
    memberships = [[] for _ in p]
    boundary = np.zeros(len(p),bool)
    for row in rows:
        if row['geometry_status']=='quarantined':
            continue
        w,h = row['annotation_width'],row['annotation_height']
        full = rasterize(json.loads(row['segments_raw']),w,h)
        mask = cv2.resize(full,(640,360),interpolation=cv2.INTER_NEAREST)>0
        inner = cv2.erode(mask.astype('uint8'),np.ones((5,5),np.uint8))
        outer = cv2.dilate(mask.astype('uint8'),np.ones((5,5),np.uint8))
        xy = np.rint(distorted).astype(int)
        for i,(x,y) in enumerate(xy):
            if 0<=x<640 and 0<=y<360:
                boundary[i] |= bool(outer[y,x] and not inner[y,x])
                if inner[y,x]:
                    memberships[i].append((row['mask_uid'],row['entity_name_open']))
    err = epipolar_error(p,q,k,poses)
    labels=[]
    for i,hits in enumerate(memberships):
        name=uid=None
        group='unlabeled'
        if boundary[i] or len(hits)>1:
            group='boundary_or_overlap'
        elif hits:
            uid,name=hits[0]
            group='fixed_fixture' if name in FIXTURES else 'annotated_foreground'
        neighbors=[err[j] for j,other in enumerate(memberships)
                   if j!=i and not boundary[j] and other==hits and len(hits)==1 and np.isfinite(err[j])]
        median=float(np.median(neighbors)) if neighbors else None
        labels.append(dict(group=group,mask_uid=uid,entity=name,peer_count=len(neighbors),
                           peer_epipolar_median_px=median,
                           motion_supported=group=='annotated_foreground' and len(neighbors)>=3 and median>3.))
    return labels


if __name__=='__main__':
    results=probe.evaluate(classify)
    old=json.loads((probe.OUT/'native.json').read_text())
    assert len(old)==len(results)
    groups={}
    for original,current in zip(old,results,strict=True):
        assert original['episode']==current['episode'] and original['pts']==current['pts']
        for a,b in zip(original['scores'],current['scores'],strict=True):
            assert all(a[key]==b[key] for key in a)
            for group in [b['group']]+(['motion_supported_foreground'] if b['motion_supported'] else []):
                groups.setdefault(group,[]).append((current['episode'],b))
    summary={}
    for group,records in groups.items():
        summary[group]=dict(points=len(records),episodes=len({ep for ep,_ in records}),
                            geometry_mean_px=float(np.mean([s['geometry_error'] for _,s in records])),
                            affine_mean_px=float(np.mean([s['affine_error'] for _,s in records])))
    OUT.mkdir(exist_ok=True)
    (OUT/'points.json').write_text(json.dumps(results,allow_nan=False)+'\n')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
