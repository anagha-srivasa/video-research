"""Measure CPU foreground-proposal cost and coverage on MEVA evaluation-level positives."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import platform
import time

import av
import cv2
import numpy as np
import yaml

from pipeline.common import ROOT, atomic_json, digest


PILOT = ROOT/'work/track1_cctv/meva/pilot.json'
OUT = ROOT/'reports/track1_fmr/cctv_motion_tradeoff'
WIDTHS = (320, 640)


def load_inputs(clip):
    records = {name: clip['annotations'][name] for name in ('types', 'geom')}
    for item in [clip['video'], *records.values()]:
        if digest(ROOT/item['path']) != item['sha256']:
            raise ValueError(f"Changed input: {item['path']}")
    with (ROOT/records['types']['path']).open() as f:
        classes = {r['types']['id1']: max(r['types']['cset3'],key=r['types']['cset3'].get)
                   for r in yaml.safe_load(f) if 'types' in r}
    keyed = defaultdict(list)
    with (ROOT/records['geom']['path']).open() as f:
        for r in yaml.load(f, Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader)):
            if 'geom' not in r:
                continue
            row = r['geom']
            if row.get('keyframe') is True:
                box = np.array([float(x) for x in row['g0'].split()])
                if box.shape != (4,) or not np.isfinite(box).all() or (box[2:] <= box[:2]).any():
                    raise ValueError(f'Invalid KPF box {row}')
                keyed[row['ts0']].append((row['id1'], classes[row['id1']], box))
    return keyed


def max_iou(ref, proposals):
    if not len(proposals):
        return 0.
    overlap = np.maximum(0., np.minimum(ref[2:],proposals[:,2:])-np.maximum(ref[:2],proposals[:,:2])).prod(1)
    areas = (proposals[:,2:]-proposals[:,:2]).prod(1)
    return float(np.max(overlap / ((ref[2:]-ref[:2]).prod() + areas - overlap)))


def predict(frame, width, model, kernel):
    height = round(frame.height*width/frame.width)
    gray = frame.reformat(width=width,height=height,format='gray').to_ndarray()
    # Never feed labels into the state update or the choice of thresholds.
    foreground = model.apply(gray)
    mask = cv2.morphologyEx(foreground,cv2.MORPH_CLOSE,kernel)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    stats = stats[1:]
    minimum = round(12*(width/320)**2)
    keep = (stats[:,4]>=minimum) & (stats[:,4] < .5*width*height)
    boxes = stats[keep,:4].astype(float)
    boxes[:,2:] += boxes[:,:2]
    boxes *= [frame.width/width,frame.height/height]*2
    return boxes


def run(clip, width, keyed):
    total_ms, core_ms, counts, scored = [], [], [], []
    start = time.perf_counter_ns()
    model = cv2.createBackgroundSubtractorMOG2(history=500,varThreshold=16,detectShadows=False)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3) if width==320 else (5,5))
    with av.open(str(ROOT/clip['video']['path'])) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        decoded = container.decode(stream)
        while True:
            tick = time.perf_counter_ns()
            try:
                frame = next(decoded)
            except StopIteration:
                break
            parsed = time.perf_counter_ns()
            boxes = predict(frame,width,model,kernel)
            done = time.perf_counter_ns()
            n = len(counts)
            if n == 0:
                startup_ms = (done-start)/1e6
            total_ms.append((done-tick)/1e6)
            core_ms.append((done-parsed)/1e6)
            counts.append(len(boxes))
            for track, kind, reference in keyed.get(n, ()):
                scored.append(dict(ordinal=n, pts=frame.pts, track=track, category=kind,
                                   reference_xyxy=reference.tolist(),best_iou=max_iou(reference,boxes)))
    if len(scored)!=sum(map(len,keyed.values())):
        raise ValueError('Publisher keyframe references fell outside decoded presentation ordinals')
    return dict(clip_id=clip['clip_id'], width=width, frames=len(counts), candidates=sum(counts),
                cold_start_ms=startup_ms, source_hash=clip['video']['sha256'], scores=scored), total_ms, core_ms


def stats(values):
    data=np.asarray(values)
    return dict(mean=float(data.mean()),p50=float(np.percentile(data,50)),p95=float(np.percentile(data,95)))


def coverage(scores):
    return dict(positives=len(scores), iou30=sum(s['best_iou']>=.3 for s in scores),
                iou50=sum(s['best_iou']>=.5 for s in scores))


def main():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    clips=json.loads(PILOT.read_text())['clips']
    reports, summaries = [], {}
    refs = {c['clip_id']:load_inputs(c) for c in clips}
    for width in WIDTHS:
        total, core, early = [], [], []
        for clip in clips:
            result, all_ms, vision_ms = run(clip,width,refs[clip['clip_id']])
            result.update(warm_decode_inclusive_ms=stats(all_ms[30:]),warm_core_ms=stats(vision_ms[30:]),
                          first_30_decode_inclusive_ms=stats(all_ms[:30]),coverage=coverage(result['scores']))
            reports.append(result)
            total.extend(all_ms[30:]); core.extend(vision_ms[30:]); early.extend(all_ms[:30])
            print(clip['camera_id'],width,result['frames'],result['coverage'],flush=True)
        runs=[r for r in reports if r['width']==width]
        detections=[s for r in runs for s in r['scores']]
        summaries[width]=dict(frames=sum(r['frames'] for r in runs),candidates=sum(r['candidates'] for r in runs),
                              warm_frames=len(total),warm_core_ms=stats(core),warm_decode_inclusive_ms=stats(total),
                              first_30_per_clip_decode_inclusive_ms=stats(early),coverage=coverage(detections),
                              by_class={c:coverage([s for s in detections if s['category']==c]) for c in sorted({s['category'] for s in detections})})
    assert [(s['ordinal'],s['reference_xyxy'],s['track']) for r in reports if r['width']==320 for s in r['scores']] == [
        (s['ordinal'],s['reference_xyxy'],s['track']) for r in reports if r['width']==640 for s in r['scores']]
    atomic_json(OUT/'result.json',dict(pilot_sha256=digest(PILOT),script_sha256=digest(__file__),runs=reports,summary=summaries,
                                      python=platform.python_version(),machine=platform.machine(),opencv=cv2.__version__,av=av.__version__))
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':
    main()
