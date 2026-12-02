"""Build a camera/date-disjoint MEVA roster and frame-addressed development windows."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.common import ROOT, atomic_json, digest


DATA = ROOT / 'work/track1_cctv/meva'
REPORT = ROOT / 'reports/track1_fmr/cctv_curation'
SPLITS = ('development', 'validation', 'locked_test')
NAME = re.compile(r'(?P<date>\d{4}-\d{2}-\d{2})\.(?P<start>\d\d-\d\d-\d\d)\.(?P<end>\d\d-\d\d-\d\d)\.(?P<location>[^.]+)\.(?P<camera>[^.]+)\.r13\.avi$', re.I)


def lottery(key):
    return hashlib.sha256(('track1-cctv-v1|' + key).encode()).hexdigest()


def partition(values, development, salt=""):
    """Keep every pilot value in development. Reserve two disjoint groups if possible."""
    rest = sorted(set(values) - set(development), key=lambda v: lottery(salt + v))
    if len(rest) < 2:
        raise ValueError('Insufficient unexposed groups for three partitions')
    count = min(max(1, round(len(values) * .2)), len(rest) // 2)
    result = dict.fromkeys(values, 'development')
    result.update(dict.fromkeys(rest[:count], 'locked_test'))
    result.update(dict.fromkeys(rest[count:2*count], 'validation'))
    return result


def split_inventory(inventory, clips, evaluation_ids=None):
    rows = []
    excluded = Counter()
    seen = set()
    for item in inventory['objects']:
        key = item['key']
        if key in seen:
            raise ValueError(f'Duplicate source key {key}')
        seen.add(key)
        if not key.startswith('drops-123-r13/'):
            excluded['other_prefix'] += 1
            continue
        match = NAME.fullmatch(Path(key).name)
        if not match:
            excluded['nonstandard_filename'] += 1
            continue
        row = dict(key=key, bytes=item['bytes'], **match.groupdict())
        if evaluation_ids is not None:
            row['in_evaluation_annotation_index'] = Path(key).name.removesuffix('.r13.avi') in evaluation_ids
        rows.append(row)
    # Select by public annotation AVAILABILITY only, before opening any holdout.
    # A blind hash split can assign an entire assessment partition only a few labeled clips.
    annotated = Counter((r['camera'],r['date']) for r in rows if r.get('in_evaluation_annotation_index'))
    def coverage(cameras, dates, split):
        cells = [(c,d) for c,d in annotated if cameras[c] == dates[d] == split]
        return (len({c for c,d in cells}),len({d for c,d in cells}),
                len(cells),sum(annotated[cell] for cell in cells))

    best = None
    for seed in range(256 if annotated else 1):
        salt = f'{seed}|'
        dates = partition({r['date'] for r in rows}, {c['date'] for c in clips}, salt)
        cameras = partition({r['camera'] for r in rows}, {c['camera_id'] for c in clips}, salt)
        counts = [coverage(cameras, dates, split) for split in SPLITS[1:]]
        objective = tuple(min(pair) for pair in zip(*counts))
        if best is None or objective > best[0]:
            best = objective, seed, cameras, dates
    _, seed, cameras, dates = best
    for row in rows:
        camera_split, date_split = cameras[row['camera']], dates[row['date']]
        row['split'] = camera_split if camera_split == date_split else 'reserved_cross_cells'
    for clip in clips:
        if not any(r['date'] == clip['date'] and r['camera'] == clip['camera_id']
                   and r['split'] == 'development' and Path(r['key']).name == Path(clip['video']['path']).name
                   for r in rows):
            raise ValueError(f"Pilot release/split mismatch: {clip['clip_id']}")
    # Small reproducible acquisition queue; retain full sampling frame for weighting.
    cells = defaultdict(list)
    for row in rows:
        if row['split'] in SPLITS:
            cells[row['split'], row['camera'], row['date'], row.get('in_evaluation_annotation_index')].append(row)
    for group in cells.values():
        sorted(group, key=lambda r: lottery(r['key']))[0]['first_wave'] = True
    return dict(camera_groups=cameras, date_groups=dates, allocation_seed=seed, excluded=dict(excluded),
                counts=dict(Counter(r['split'] for r in rows)), objects=sorted(rows,key=lambda r:r['key']))


def describe_window(clip, index, samples, time_base, shape, scale):
    pts = [s[0] for s in samples]
    start_frame = samples[0][1]
    metrics = np.asarray([s[2:] for s in samples])
    return dict(clip_id=clip['clip_id'], video_path=clip['video']['path'], video_sha256=clip['video']['sha256'],
                camera_id=clip['camera_id'], date=clip['date'], split='development', window_index=index,
                start_pts=pts[0], end_pts=pts[-1], time_base=[time_base.numerator,time_base.denominator],
                first_decode_index=start_frame, last_decode_index=samples[-1][1], frames=len(pts),
                native_wh=list(shape), work_wh=list(scale), median_luma=float(np.median(metrics[:,0])),
                mean_changed_fraction=float(metrics[:,1].mean()), p95_luma_shift=float(np.percentile(metrics[:,2],95)),
                repeated_thumbnail_transitions=int(metrics[:,3].sum()),
                missing_raw_pts=sum(v is None for v in pts),
                selection_roles=[])


def pilot_windows(clip, timeline_dir, seconds=10):
    """Decode all frames once. Record pixel-quality proxies, never infer target truth."""
    if clip['split'] != 'development':
        raise ValueError('Pixel-based curation is restricted to development')
    path = ROOT / clip['video']['path']
    if digest(path) != clip['video']['sha256']:
        raise ValueError(f'Video content mismatch {path}')
    windows=[]
    samples=[]
    last_gray = None
    raw_pts=[]
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        tb = Fraction(stream.time_base)
        stream.codec_context.thread_count=1
        rate=Fraction(stream.average_rate)
        if rate<=0:
            raise ValueError(f'Invalid nominal release cadence {rate}')
        for n,frame in enumerate(container.decode(stream)):
            if Fraction(frame.time_base)!=tb:
                raise ValueError(f'Unsupported presentation timeline at {path} frame {n}')
            if n==0:
                # The r13 container can supply nonmonotone raw PTS for B-frames.
                shape=frame.width,frame.height
                scale=min(320,frame.width),max(1,round(frame.height*min(320,frame.width)/frame.width))
                window_index=0
            if (frame.width,frame.height)!=shape:
                raise ValueError(f'Resolution change in {path} at frame {n}')
            current_index=int(n//(rate*seconds))
            if current_index!=window_index:
                windows.append(describe_window(clip,window_index,samples,tb,shape,scale))
                samples=[]
                window_index=current_index
            gray=frame.reformat(width=scale[0],height=scale[1],format='gray').to_ndarray()
            changed=shift=repeat=0.
            if last_gray is not None:
                difference=gray.astype(np.int16)-last_gray
                changed=np.count_nonzero(np.abs(difference)>12)/gray.size
                shift=abs(float(difference.mean()))
                repeat=float(not difference.any())
            samples.append((frame.pts,n,float(gray.mean()),changed,shift,repeat))
            last_gray=gray
            raw_pts.append(frame.pts)
        if samples:
            windows.append(describe_window(clip,window_index,samples,tb,shape,scale))
    if not windows:
        raise ValueError(f'Empty source {path}')
    timeline_dir.mkdir(parents=True,exist_ok=True)
    timeline_path=timeline_dir/(clip['clip_id']+'.parquet')
    temp=timeline_path.with_suffix('.parquet.tmp')
    pq.write_table(pa.table({'display_index':np.arange(len(raw_pts),dtype=np.int32),
                             'raw_pts':pa.array(raw_pts, type=pa.int64())}),temp)
    temp.replace(timeline_path)
    for row in windows:
        row['nominal_fps']=[rate.numerator,rate.denominator]
    # Include the tail in the manifest. Prefer full-duration windows for selection.
    eligible=[w for w in windows if w['frames']>=rate*seconds*.9] or windows
    def mark(item,role):
        item['selection_roles'].append(role)
    mark(min(eligible,key=lambda w:lottery(f"{clip['clip_id']}|{w['window_index']}")), 'uniform')
    mark(max(eligible,key=lambda w:w['mean_changed_fraction']), 'peak_change')
    mark(min(eligible,key=lambda w:w['mean_changed_fraction']), 'quiet')
    mark(min(eligible,key=lambda w:w['median_luma']), 'dimmest')
    mark(max(eligible,key=lambda w:w['p95_luma_shift']), 'largest_luma_shift')
    return windows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path,default=DATA)
    parser.add_argument('--out',type=Path,default=REPORT)
    parser.add_argument('--roster-only', action='store_true',
                        help='Plan the grouped split from metadata without reading pixels')
    args=parser.parse_args()
    pilot=args.data/'pilot.json'
    clips=json.loads(pilot.read_text())['clips']
    inventory=args.data/'inventory.json'
    label_index=args.data/'evaluation_clip_ids.txt'
    if digest(label_index)!=json.loads(pilot.read_text())['label_index_sha256']:
        raise ValueError('Evaluation annotation index differs from pilot provenance')
    evaluation_ids=set(label_index.read_text().splitlines())
    roster=split_inventory(json.loads(inventory.read_text()),clips,evaluation_ids)
    roster['evaluation_index_sha256']=digest(label_index)
    roster['source_inventory_sha256']=digest(inventory)
    atomic_json(args.out/'split_roster.json',roster)
    if args.roster_only:
        print(roster['counts'])
        return
    result=[w for clip in clips for w in pilot_windows(clip,args.out/'frame_indices')]
    atomic_json(args.out/'pilot_windows.json',dict(pilot_sha256=digest(pilot),window_seconds=10,
                addressing='inclusive display indices, seconds from nominal r13 rate; PTS are raw provenance',proxy_grid='aspect-preserving grayscale thumbnail',windows=result))
    print(roster['counts'],len(result),'windows;',sum(bool(w['selection_roles']) for w in result),'selected')


if __name__=='__main__':
    main()
