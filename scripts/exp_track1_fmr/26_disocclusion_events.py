"""Freeze disappearance candidates from development only; render blinded native-time review media."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from hashlib import sha256
import html
import json
from pathlib import Path
import random
import tempfile

import pyarrow.parquet as pq

from pipeline.common import ROOT, atomic_json, digest

WORK = ROOT / 'work/track1_fmr'
OUT = WORK / 'disocclusion_events_v1'
CATALOG = ROOT / 'work/track1_cctv/prepared/catalog/train.json'
FOLDS = ROOT / 'reports/track1_fmr/cctv_curation/frozen_dev_folds.json'
BURSTS = WORK / 'cctv_bursts_v1/burst_manifest.json'
SEED = 20261202
RUBRIC = 'disocclusion_v1'
OFFSETS = (0.5, 1, 2, 3, 5)
CONTEXT = (-1, .25, .75, 1.5, 2.5, 4, 6)
STATES = ('visible', 'verified_occluded', 'verified_departed', 'unresolved')


def event_candidates(clip, path):
    """Each ID contributes only its first eligible loss of a detector-supported run."""
    rate = Fraction(*clip['nominal_fps'])
    fps = float(rate)
    columns = ['display_index', 'track_ids', 'track_support_source', 'track_boxes_xyxy']
    table = pq.ParquetFile(path)
    if table.metadata.num_rows != clip['frames']:
        raise ValueError(f'Prediction count mismatch: {path.name}')
    first_seen, runs, previous, already = {}, {}, {}, set()
    for batch in table.iter_batches(batch_size=512, columns=columns):
        for f, ids, sources, boxes in zip(*(col.to_pylist() for col in batch.columns)):
            current = {tid: box for tid, source, box in zip(ids, sources, boxes) if source == 'detector'}
            for tid, box in previous.items():
                if tid in current or tid in already:
                    continue
                anchor = f - 1
                if runs[tid] < 3 or first_seen[tid] < round(fps) or anchor + round(fps * 6) >= clip['frames']:
                    continue
                # Ignore unreviewably small nominations; retain countable false-person nominations as unresolved.
                if min(box[2]-box[0], box[3]-box[1]) < 8:
                    continue
                already.add(tid)
                yield dict(clip_id=clip['id'], camera=clip['camera'], fps=fps, native_wh=clip['native_wh'],
                           track_id=tid, anchor_frame=anchor, anchor_xyxy=box, birth_frame=first_seen[tid],
                           pre_gap_detector_streak=runs[tid],
                           decision_frames=[anchor + round(fps * delta) for delta in OFFSETS],
                           context_frames=[anchor + round(fps * delta) for delta in CONTEXT],
                           prediction_path=str(path.relative_to(ROOT)))
            runs = {tid: runs.get(tid, 0)+1 for tid in current}
            for tid in current:
                first_seen.setdefault(tid, f)
            previous = current


def challenge_tier(row):
    x1, y1, x2, y2 = row['anchor_xyxy']
    w, h = row['native_wh']
    border = min(x1/w, y1/h, (w-x2)/w, (h-y2)/h) < .08
    return ('edge' if border else 'interior') + ('_long' if row['pre_gap_detector_streak'] >= 10 else '_short')


def freeze(clips):
    if (OUT / 'manifest.json').is_file():
        manifest = json.loads((OUT / 'manifest.json').read_text())
        if manifest['train_manifest_sha256'] != digest(CATALOG) or manifest['folds_sha256'] != digest(FOLDS):
            raise ValueError('Frozen inputs changed; use a fresh event generation.')
        return manifest
    allowed = set(json.loads(BURSTS.read_text())['burst_eval_clips'])
    fold = {cam: name for name, group in json.loads(FOLDS.read_text())['folds']['camera_folds'].items()
            for cam in group['held_out_cameras']}
    pools = defaultdict(list)
    hashes = {}
    for cid in sorted(allowed):
        c = clips[cid]
        assert c['split'] == 'development'
        p = WORK/'unseen_policy_v1/predictions/recency_k1'/(cid+'.parquet')
        pools[c['camera']].extend(event_candidates(c, p))
        hashes[str(p.relative_to(ROOT))] = digest(p)
    rng = random.Random(SEED)
    chosen, counts = [], {}
    for i, (camera, pool) in enumerate(sorted(pools.items())):
        counts[camera] = dict(eligible=len(pool))
        if not pool:
            continue
        natural = rng.choice(pool)
        others = [item for item in pool if item['clip_id'] != natural['clip_id']]
        strata = sorted(set(challenge_tier(r) for r in others))
        tier = strata[i % len(strata)] if strata else None
        diagnostic = [r for r in others if challenge_tier(r) == tier]
        selected = [(natural, 'natural', 1/len(pool))]
        if diagnostic:
            selected.append((rng.choice(diagnostic), 'challenge', None))
        counts[camera].update(challenge_tier=tier, challenge_eligible=len(diagnostic))
        for r, cohort, inclusion in selected:
            opaque = sha256(f'{SEED}|{r["clip_id"]}|{r["anchor_frame"]}|{r["track_id"]}'.encode()).hexdigest()[:15]
            chosen.append(dict(r, event_id=opaque, fold=fold[camera], cohort=cohort,
                               inclusion_probability=inclusion, media_sha256=clips[r['clip_id']]['media_sha256']))
    if not chosen:
        raise ValueError('No eligible development triggers')
    result = dict(version=1, protocol=RUBRIC, split='development', source_role='burst_eval_clips',
                  seed=SEED, candidate_rule='first loss per track after >=3 consecutive detector frames; birth >=1s; 6s tail; anchor short side >=8px',
                  natural_sampling='one uniform eligible trigger per camera, conditional on the 32 previously selected development clips',
                  challenge_sampling='different clip within camera; rotate available boundary-distance and pre-gap duration strata',
                  train_manifest_sha256=digest(CATALOG), folds_sha256=digest(FOLDS), bursts_sha256=digest(BURSTS),
                  prediction_sha256=hashes, counts=counts, events=sorted(chosen, key=lambda e:e['event_id']))
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT/'manifest.json', result)
    return result


def render_event(job):
    import av
    from PIL import ImageDraw
    e, clip = job
    dest = OUT/'review/events'/e['event_id']
    anchor = e['anchor_frame']
    first, last = min(e['context_frames']), max(e['context_frames'])
    samples = set(e['context_frames']+e['decision_frames'])
    expected = {'anchor.jpg', 'clip.mp4', *(f'f{i}.jpg' for i in samples)}
    if dest.is_dir():
        if {p.name for p in dest.iterdir()} != expected:
            raise ValueError(f'Incomplete previously rendered packet: {dest}')
        return
    rate = Fraction(*clip['nominal_fps'])
    timeline = pq.read_table(ROOT/clip['timeline'], columns=['raw_pts']).column(0).to_pylist()
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/'event'
        stage.mkdir()
        with av.open(str(ROOT/clip['media'])) as video, av.open(str(stage/'clip.mp4'), 'w') as encoded:
            input_stream = video.streams.video[0]
            input_stream.codec_context.thread_count = 1
            stream = encoded.add_stream('libx264', rate=rate)
            scale = min(1, 960 / max(e['native_wh']))
            stream.width, stream.height = [2*max(1, round(dim*scale/2)) for dim in e['native_wh']]
            stream.pix_fmt = 'yuv420p'
            stream.options = {'crf':'19', 'preset':'veryfast', 'threads':'1'}
            for i, raw in enumerate(video.decode(input_stream)):
                if i < first:
                    continue
                if i > last:
                    break
                if raw.pts != timeline[i] or [raw.width,raw.height] != e['native_wh']:
                    raise ValueError('Video timeline or shape changed')
                if i in samples or i == anchor:
                    image = raw.to_image()
                    image.thumbnail((1280,1280))
                    if i == anchor:
                        w,h = image.size
                        x1,y1,x2,y2 = e['anchor_xyxy']
                        coords = (x1*w/raw.width,y1*h/raw.height,x2*w/raw.width,y2*h/raw.height)
                        ImageDraw.Draw(image).rectangle(coords, outline=(255,222,0), width=2)
                    image.save(stage/('anchor.jpg' if i == anchor else f'f{i}.jpg'), quality=91)
                frame = raw.reformat(width=stream.width,height=stream.height,format='yuv420p')
                # Reformat can share a frame when dimensions and format agree.
                frame.pts = i-first
                frame.time_base = 1/rate
                for packet in stream.encode(frame):
                    encoded.mux(packet)
            for packet in stream.encode():
                encoded.mux(packet)
        with av.open(str(stage/'clip.mp4')) as check:
            if sum(1 for _ in check.decode(video=0)) != last-first+1:
                raise ValueError('Truncated review video')
        if {p.name for p in stage.iterdir()} != expected:
            raise ValueError('Missing image or frame in review context')
        stage.rename(dest)


def write_packet(events):
    out = OUT/'review'
    items, labels, hashes = [], [], {}
    for e in events:
        subdir = Path('events')/e['event_id']
        d = {k:e[k] for k in ('event_id','fps','anchor_frame','decision_frames','context_frames')}
        items.append(dict(d,media_dir=str(subdir)))
        for p in sorted((out/subdir).iterdir()):
            hashes[str(p.relative_to(out))] = digest(p)
        labels.extend(dict(event_id=e['event_id'], display_index=i, state=None, reason=None)
                      for i in e['decision_frames'])
    packet = dict(rubric_version=RUBRIC, roster_sha256=digest(OUT/'manifest.json'), events=items, media_sha256=hashes)
    atomic_json(out/'packet.json',packet)
    atomic_json(out/'review_template.json',dict(roster_sha256=packet['roster_sha256'],rubric_version=RUBRIC,
                    reviewer=None, human_adjudicated=False, blinded=True, rows=labels))
    rubric = ('Use the yellow rectangle only to identify the specific person at the anchor. If the nomination '
              'is empty, contains several indistinguishable people, or is not a person, mark unresolved. '
              'For each decision frame mark visible when that person is discernible; verified_occluded only with '
              'direct occlusion evidence (such as a continuous path behind an identifiable occluder with '
              'identity-supported reappearance); verified_departed only with a witnessed exit from the camera view; '
              'otherwise unresolved. Leaving the yellow rectangle alone does not establish exit. '
              'Describe specific visual evidence and uncertainty. Later context may clarify reference truth. '
              'Review independently before comparison. Record identity and whether human or model in separate files. '
              'Fill each row in review_template.json in a separate copy; record reviewer and human_adjudicated '
              'according to actual provenance. Only send the review folder to a reviewer.')
    cards = []
    for e in items:
        path=e['media_dir']; anchor=e['anchor_frame']; fps=e['fps']
        links = ' · '.join(f'<a href="{path}/f{i}.jpg">frame {i} (+{(i-anchor)/fps:.1f}s)</a>' for i in e['decision_frames'])
        cards.append(f'<section><h2>{e["event_id"]}</h2><a href="{path}/anchor.jpg"><img width="350" src="{path}/anchor.jpg"></a> '
                     f'<video width="480" preload="none" controls src="{path}/clip.mp4"></video><p>{links}</p></section>')
    (out/'index.html').write_text('<meta charset="utf-8"><title>Development event review</title><h1>Development event review</h1>'
             f'<p>{html.escape(rubric)}</p><a href="review_template.json" download>Blank reference template</a>' + ''.join(cards))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roster-only', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args=parser.parse_args()
    clips={s['id']:s for s in json.loads(CATALOG.read_text())['streams']}
    manifest=freeze(clips)
    events=manifest['events']
    print(f'Frozen {len(events)} triggers across {len(set(e["camera"] for e in events))} cameras',flush=True)
    if args.roster_only:
        return
    (OUT/'review/events').mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,_ in enumerate(pool.map(render_event,[(e,clips[e['clip_id']]) for e in events]),1):
            print(f'Rendered {i}/{len(events)}', flush=True)
    write_packet(events)
    print(OUT/'review/index.html',flush=True)


if __name__ == '__main__':
    main()
