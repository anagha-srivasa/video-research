"""Read pre-birth image history and exhaustively probe fixed footprints for development events."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns

import av
import numpy as np
import pyarrow.parquet as pq

from pipeline.common import ROOT, atomic_json, digest
from track1_fmr.disocclusion_features import candidate_boxes, freeze_memory, overlaps, residual, texture

DEFAULT = ROOT / 'work/track1_fmr/disocclusion_events_v1'


def extract_clip(args):
    clip, events = args
    fps = clip['nominal_fps'][0] / clip['nominal_fps'][1]
    schedule = defaultdict(list)
    history = defaultdict(list)
    templates = {}
    event_sources = {}
    boxes_by_event = {}
    costs = defaultdict(int)
    rows = []
    pred_paths = {e['prediction_path'] for e in events}
    if len(pred_paths) != 1:
        raise ValueError('mixed anchor sources within a clip')
    path = ROOT / next(iter(pred_paths))
    pred = pq.read_table(path, columns=['display_index','obs_boxes_xyxy','track_boxes_xyxy','track_ids','track_means_px']).to_pylist()
    if any(r['display_index'] != i for i, r in enumerate(pred)):
        raise ValueError('invalid prediction indices')
    pts = pq.read_table(ROOT/clip['timeline'], columns=['raw_pts']).column(0).to_pylist()
    freeze_count = 0
    for e in events:
        i = e['event_id']
        anchor, birth = e['anchor_frame'], e['birth_frame']
        boxes_by_event[i] = candidate_boxes(e['anchor_xyxy'], clip['native_wh'])
        if not (0 <= birth <= anchor < min(e['decision_frames']) and max(e['decision_frames']) < clip['frames']):
            raise ValueError(f'invalid event times {i}')
        # Offline equivalent of a rolling 20s image history, queried only at nomination.
        # Sample on a release-clock lattice and keep detector/track-clear patches.
        interval = max(1, round(fps / 2))
        history_start = max(0, birth - round(20*fps))
        for f in range(((history_start + interval-1)//interval)*interval, birth, interval):
            schedule[f].append(('history', e))
        schedule[anchor].append(('anchor', e))
        for f in e['decision_frames']:
            schedule[f].append(('probe', e))
    last = max(schedule)
    with av.open(str(ROOT/clip['media'])) as con:
        stream = con.streams.video[0]
        stream.codec_context.thread_count = 1
        frames = iter(con.decode(stream))
        for f in range(last + 1):
            start = perf_counter_ns()
            frame = next(frames)
            costs['decode_ns'] += perf_counter_ns()-start
            if f not in schedule:
                continue
            if frame.pts != pts[f] or [frame.width,frame.height] != clip['native_wh']:
                raise ValueError('frame differs from prepared timeline')
            start = perf_counter_ns()
            gray = frame.to_ndarray(format='gray')
            costs['grayscale_ns'] += perf_counter_ns()-start
            for role,e in schedule[f]:
                i = e['event_id']
                boxes = boxes_by_event[i]
                if role == 'history':
                    start = perf_counter_ns()
                    occupied = pred[f]['obs_boxes_xyxy'] + pred[f]['track_boxes_xyxy']
                    for k,box in enumerate(boxes):
                        if not overlaps(box, occupied):
                            x,y,r,b = box
                            history[i,k].append((f, gray[y:b,x:r].astype(np.float32)))
                    costs['history_read_and_occupancy_ns'] += perf_counter_ns()-start
                    continue
                if role == 'anchor':
                    start = perf_counter_ns()
                    for k,(x,y,r,b) in enumerate(boxes):
                        obj = gray[y:b,x:r].astype(np.float32)
                        meta, ref = freeze_memory(history.pop((i,k),[]), obj, e['birth_frame'], f, fps)
                        templates[i,k] = (obj[1:-1,1:-1], texture(obj), meta, ref)
                    track_idx = pred[f]['track_ids'].index(e['track_id'])
                    event_sources[i] = float(np.linalg.norm(pred[f]['track_means_px'][track_idx][2:4]))
                    costs['anchor_nomination_and_memory_freeze_ns'] += perf_counter_ns()-start
                    freeze_count += 1
                    continue

                # Cyclic within-event donor permutation changes which remembered patch is compared
                # to the same live patch; epoch, update rule, patch size and outcome stay fixed.
                direction = 1 + hashlib.sha256(i.encode()).digest()[0] % 2
                for k,(x,y,r,b) in enumerate(boxes):
                    donor_id = (k + direction) % len(boxes)
                    obj, anchor_texture, meta, ref = templates[i,k]
                    _, _, donor_meta, donor_ref = templates[i,donor_id]
                    same_location = overlaps(boxes[k],[boxes[donor_id]]) and boxes[k] == boxes[donor_id]
                    stamp = perf_counter_ns()
                    cur = gray[y:b,x:r].astype(np.float32)
                    obj_sad,_ = residual(cur, obj)
                    edge_change = abs(texture(cur) - anchor_texture)
                    after_obj = perf_counter_ns()
                    bg_sad,bg_inlier = residual(cur,ref) if ref is not None else (None,None)
                    after_right = perf_counter_ns()
                    shuffle_sad,shuffle_inlier = residual(cur,donor_ref) if donor_ref is not None and not same_location else (None,None)
                    after_donor = perf_counter_ns()
                    obj_us = (after_obj-stamp)/1000
                    history_age = meta['history_age_s']
                    rows.append(dict(event_id=i, clip_id=clip['id'], camera=e['camera'], fold=e['fold'],
                                     cohort=e['cohort'], track_id=e['track_id'], anchor_frame=e['anchor_frame'],
                                     birth_frame=e['birth_frame'], decision_frame=f, age_s=(f-e['anchor_frame'])/fps,
                                     anchor_speed_px_s=event_sources[i], patch_id=k, xyxy=[x,y,r,b],
                                     shuffle_patch_id=donor_id, shuffle_xyxy=boxes[donor_id], pixels=(r-x)*(b-y),
                                     **(meta | {'history_age_s': history_age + (f-e['anchor_frame'])/fps if history_age is not None else None}),
                                     anchor_texture=anchor_texture, object_sad=obj_sad, edge_change=edge_change,
                                     bg_sad=bg_sad,bg_inlier=bg_inlier,shuffle_bg_sad=shuffle_sad,
                                     shuffle_bg_inlier=shuffle_inlier,shuffle_known=shuffle_sad is not None,
                                     shuffle_age_s=(f-donor_meta['history_last_frame'])/fps if donor_meta['history_last_frame'] is not None else None,
                                     pre_patch_read_monotonic_ns=stamp,post_patch_read_monotonic_ns=after_right,
                                     object_us=obj_us, sensor_us=(after_right-stamp)/1000,
                                     shuffle_us=obj_us+(after_donor-after_right)/1000))
    if freeze_count != len(events) or len(rows) != sum(len(e['decision_frames'])*3 for e in events):
        raise ValueError('incomplete clip extraction')
    receipt = dict(clip_id=clip['id'],source_sha256=clip['media_sha256'],timeline_sha256=clip['timeline_sha256'],
                   predictions_sha256=digest(path),decoded_frames=last+1,grayscale_frames=len(schedule),
                   rows=len(rows),stage_ns=dict(costs))
    return rows, receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir', type=Path, default=DEFAULT)
    ap.add_argument('--workers', type=int,default=3)
    args=ap.parse_args()
    target = args.dir
    manifest = target/'manifest.json'
    roster = json.loads(manifest.read_text())['events']
    clips = json.loads((ROOT/'work/track1_cctv/prepared/catalog/train.json').read_text())['streams']
    index = {c['id']:c for c in clips}
    groups = defaultdict(list)
    for event in roster:
        c = index[event['clip_id']]
        if c['camera'] != event['camera'] or c['split'] != 'development':
            raise ValueError('event not from training split')
        groups[c['id']].append(event)
    jobs = [(index[c],e) for c,e in sorted(groups.items())]
    receipts = []
    if not jobs:
        raise ValueError('empty event roster')
    import tempfile
    out = target/'evidence.jsonl'
    with tempfile.NamedTemporaryFile('w', dir=target, delete=False) as tmp:
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as proc:
                for rows, receipt in proc.map(extract_clip,jobs):
                    for row in rows:
                        tmp.write(json.dumps(row, allow_nan=False,separators=(',',':'))+'\n')
                    receipts.append(receipt)
                    print(f"{len(receipts)}/{len(jobs)} {receipt['clip_id']} {len(rows)} rows",flush=True)
            tmp.flush()
            os.replace(tmp.name,out)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    atomic_json(target/'evidence_receipt.json', dict(events=len(roster),manifest_sha256=digest(manifest),
        evidence_sha256=digest(out),extractor_sha256=digest(__file__),
        features_sha256=digest(ROOT/'src/track1_fmr/disocclusion_features.py'),
        units='native grayscale pixels; robust SAD clipped at 40, illumination offset capped at 12, registration ±1 native pixel',
        spatial_shuffle='deterministic cyclic donor among three predeclared locations of the same target footprint',
        history='strictly before first detector support, past 20 s at 2 Hz; reject overlapping boxes and tracks; 5 stable samples spanning >=2s, observed change at anchor required. Detector-clear history is an image proxy.',
        cost_scope='offline conditional sensor fetch/comparison. Raw decode, grayscale, occupancy history, memory freeze reported per clip. Input detector replay, association and paced live output not timed.',
        clips=receipts))
if __name__ == '__main__':
    main()
