"""Step 2: Whole-clip reservation, stratified burst sampling, VLM draft review, and burst scoring."""
from __future__ import annotations

import base64
from collections import defaultdict
import hashlib
import http.client
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from pipeline.common import ROOT, atomic_json, digest
from track1_fmr.cctv_data import CATALOG, iter_clip
from track1_fmr.cctv_scorer import compute_iou_matrix

BURST_SEED = 20261130
BURST_OFFSETS = (0, 60, 120, 180, 240, 299)  # 6 frames spanning 10s at 30fps (0s, 2s, 4s, 6s, 8s, ~10s)

VISIBILITY_RULE = (
    'Annotate every visible movable person or vehicle with native shorter side >= 8 px and >= 20% visible area. '
    'Assign a persistent burst-local integer track_id >= 1 across the 6 time-ordered frames of the burst. '
    'Tag each box occlusion as "none" (>=80% visible) or "partial" (20-80% visible), and entry_state as '
    '"initially_present" (visible on frame 0 of burst), "entered" (newly entered after frame 0), or "reappeared". '
    'Emit ignore_regions for dense inseparable crowds, strong glass reflections, or ambiguous <20% occluded actors. '
    'Coordinates MUST be integers in [0, 1000] normalized to a 1000x1000 image grid [x1, y1, x2, y2].'
)

BURST_PROMPT = (
    'You are inspecting 6 time-ordered frames from a fixed 10-second CCTV burst (~2 seconds apart). '
    'Identify ALL visible people and ALL visible vehicles (both moving and stationary/parked) so occupancy is exhaustive. '
    'Follow these rules strictly:\n'
    f'{VISIBILITY_RULE}\n'
    'Return ONLY a compact single-line JSON object (no markdown fences, no prose) matching:\n'
    '{"frames":[{"sample_idx":0,"objects":[{"track_id":1,"kind":"person"|"vehicle"|"other",'
    '"bbox":[x1,y1,x2,y2],"occlusion":"none"|"partial",'
    '"entry_state":"initially_present"|"entered"|"reappeared"}],"ignore_regions":[[x1,y1,x2,y2]]}]}\n'
    'Include one entry per sample_idx 0..5 in order. Use empty lists if a frame has no visible objects or ignore regions.'
)


def build_burst_manifest(*, root: Path = ROOT, catalog: Path = CATALOG, seed: int = BURST_SEED) -> dict[str, Any]:
    """Reserve 2 whole clips per camera (32 total) for burst evaluation, keeping 53 clips disjoint for fitting.
    Draw 32 natural bursts (2 per camera from distinct clips) + 16 diagnostic challenge bursts."""
    root = Path(root)
    manifest = json.loads((root / catalog / 'train.json').read_text())
    tw = json.loads((root / catalog / 'train_windows.json').read_text())['windows']
    pilot_path = root / 'work/track1_cctv/meva/pilot.json'
    pilot_clips = {c['clip_id'] for c in json.loads(pilot_path.read_text())['clips']} if pilot_path.is_file() else set()

    rng = np.random.default_rng(seed)
    by_cam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in manifest['streams']:
        by_cam[c['camera']].append(c)

    windows_by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for w in tw:
        windows_by_clip[w['clip_id']].append(w)

    fit_clips: list[str] = []
    burst_eval_clips: list[str] = []
    clip_probs: dict[str, float] = {}
    clip_designs: dict[str, str] = {}

    for cam, cs in sorted(by_cam.items()):
        # Stratified deterministic clip assignment: if camera has annotated clips, include 1 annotated + 1 other when possible,
        # reserving at least 1 annotated clip (and >=2 total clips) in fit_clips.
        ann = sorted((c for c in cs if c['positive_boxes'] > 0), key=lambda x: x['id'])
        unann = sorted((c for c in cs if c['positive_boxes'] == 0), key=lambda x: x['id'])
        if len(ann) >= 2 and len(unann) >= 1:
            # Prefer non-pilot annotated clip for burst_eval when available so pilot exposure stays minimal.
            ann_non_pilot = [c for c in ann if c['id'] not in pilot_clips]
            ann_order = sorted(ann, key=lambda x: (x['id'] in pilot_clips, rng.random()))
            ann_pick = ann_order[0]
            unann_pick = unann[int(rng.integers(0, len(unann)))]
            chosen_eval = [ann_pick, unann_pick]
            ann_prob = (1.0 / len(ann_non_pilot)) if ann_non_pilot else (1.0 / len(ann))
            unann_prob = 1.0 / len(unann)
            design = 'stratified_nonpilot_ann_plus_unann' if ann_non_pilot else 'stratified_ann_plus_unann'
            per_prob = {ann_pick['id']: ann_prob, unann_pick['id']: unann_prob}
        elif len(ann) >= 2:
            perm = list(rng.permutation(len(ann)))
            chosen_eval = [ann[perm[0]], ann[perm[1]]]
            design = 'uniform_pair_annotated'
            per_prob = {c['id']: 2.0 / len(ann) for c in chosen_eval}
        else:
            perm = list(rng.permutation(len(cs)))
            chosen_eval = [cs[perm[0]], cs[perm[1]]]
            design = 'uniform_pair_all'
            per_prob = {c['id']: 2.0 / len(cs) for c in chosen_eval}
        chosen_ids = {c['id'] for c in chosen_eval}
        for c in cs:
            if c['id'] in chosen_ids:
                burst_eval_clips.append(c['id'])
                clip_probs[c['id']] = per_prob[c['id']]
                clip_designs[c['id']] = design
            else:
                fit_clips.append(c['id'])

    clip_meta = {c['id']: c for c in manifest['streams']}
    bursts: list[dict[str, Any]] = []
    used_windows: set[tuple[str, int]] = set()

    # 1. 32 Natural bursts: 1 random full-length (>=150 frames) 10s window from each of the 32 burst_eval_clips.
    for cid in sorted(burst_eval_clips):
        eligible = [w for w in windows_by_clip[cid] if (w['stop'] - w['first']) >= 150]
        pick = eligible[int(rng.integers(0, len(eligible)))]
        used_windows.add((cid, pick['window_index']))
        c_prob = clip_probs[cid]
        w_prob = 1.0 / len(eligible)
        joint_prob = c_prob * w_prob
        burst_id = f'nat_{pick["camera"]}_{pick["window_index"]:02d}_{hashlib.sha256(cid.encode()).hexdigest()[:6]}'
        bursts.append({
            'burst_id': burst_id,
            'cohort': 'natural',
            'challenge_category': 'natural_random',
            'clip_id': cid,
            'camera': pick['camera'],
            'date': clip_meta[cid]['date'],
            'native_wh': clip_meta[cid]['native_wh'],
            'window_index': int(pick['window_index']),
            'first': int(pick['first']),
            'stop': int(pick['stop']),
            'positive_boxes': int(pick['positive_boxes']),
            'selection_roles': list(pick['selection_roles']),
            'clip_selection_design': clip_designs[cid],
            'clip_sampling_prob': c_prob,
            'window_sampling_prob': w_prob,
            'joint_sampling_prob': joint_prob,
            'prevalence_weight': 1.0 / joint_prob,
            'pilot_exposed': cid in pilot_clips,
        })

    # 2. 16 Diagnostic challenge bursts drawn from disjoint windows in burst_eval_clips.
    candidates_all = [
        w for cid in sorted(burst_eval_clips) for w in windows_by_clip[cid]
        if (cid, w['window_index']) not in used_windows and (w['stop'] - w['first']) >= 150
    ]

    def _pick_challenge(category: str, pool: list[dict[str, Any]], n: int, sort_key) -> None:
        ranked = sorted(pool, key=sort_key)
        picked_cams: set[str] = set()
        # Prefer distinct cameras across challenge items where possible.
        for pass_distinct in (True, False):
            for w in ranked:
                if sum(1 for b in bursts if b['challenge_category'] == category) >= n:
                    return
                key = (w['clip_id'], w['window_index'])
                if key in used_windows:
                    continue
                if pass_distinct and w['camera'] in picked_cams:
                    continue
                used_windows.add(key)
                picked_cams.add(w['camera'])
                cid = w['clip_id']
                burst_id = f'chl_{category}_{w["camera"]}_{w["window_index"]:02d}_{hashlib.sha256(cid.encode()).hexdigest()[:6]}'
                bursts.append({
                    'burst_id': burst_id,
                    'cohort': 'challenge',
                    'challenge_category': category,
                    'clip_id': cid,
                    'camera': w['camera'],
                    'date': clip_meta[cid]['date'],
                    'native_wh': clip_meta[cid]['native_wh'],
                    'window_index': int(w['window_index']),
                    'first': int(w['first']),
                    'stop': int(w['stop']),
                    'positive_boxes': int(w['positive_boxes']),
                    'selection_roles': list(w['selection_roles']),
                    'clip_sampling_prob': None,
                    'window_sampling_prob': None,
                    'joint_sampling_prob': None,
                    'prevalence_weight': None,
                    'pilot_exposed': cid in pilot_clips,
                })

    _pick_challenge('stops', [w for w in candidates_all if 'most_keyframe_positives' in w['selection_roles'] or w['positive_boxes'] > 0], 3, lambda w: (-int('most_keyframe_positives' in w['selection_roles']), -w['positive_boxes'], w['clip_id']))
    _pick_challenge('initial_occupancy', [w for w in candidates_all if w['window_index'] == 0], 3, lambda w: (-w['positive_boxes'], w['camera'], w['clip_id']))
    _pick_challenge('departures', [w for w in candidates_all if 'peak_change' in w['selection_roles']], 3, lambda w: (-w['positive_boxes'], w['camera'], w['clip_id']))
    _pick_challenge('crowds', [w for w in candidates_all if w['positive_boxes'] > 0], 2, lambda w: (-w['positive_boxes'], w['clip_id'], w['window_index']))
    _pick_challenge('lighting_changes', [w for w in candidates_all if 'largest_luma_shift' in w['selection_roles'] or 'dimmest' in w['selection_roles']], 3, lambda w: (-int('largest_luma_shift' in w['selection_roles']), w['camera'], w['clip_id']))
    _pick_challenge('quiet', [w for w in candidates_all if 'quiet' in w['selection_roles']], 2, lambda w: (w['positive_boxes'], -(w['camera'] in {'G474', 'G475', 'G476', 'G479'}), w['camera'], w['clip_id']))

    if len([b for b in bursts if b['cohort'] == 'natural']) != 32:
        raise RuntimeError('Expected 32 natural bursts')
    if len([b for b in bursts if b['cohort'] == 'challenge']) != 16:
        raise RuntimeError(f'Expected 16 challenge bursts, got {len([b for b in bursts if b["cohort"] == "challenge"])}')

    # Define deterministic 12-burst double-review subset (8 natural + 4 challenge across cameras).
    nat_sorted = sorted((b for b in bursts if b['cohort'] == 'natural'), key=lambda b: (b['camera'], b['burst_id']))
    chl_sorted = sorted((b for b in bursts if b['cohort'] == 'challenge'), key=lambda b: (b['challenge_category'], b['burst_id']))
    double_review_ids = [b['burst_id'] for b in nat_sorted[::4][:8]] + [b['burst_id'] for b in chl_sorted[::4][:4]]
    for b in bursts:
        b['double_review_assigned'] = b['burst_id'] in set(double_review_ids)

    return {
        'version': 1,
        'seed': seed,
        'visibility_rule': VISIBILITY_RULE,
        'sample_offsets': list(BURST_OFFSETS),
        'fit_clips': sorted(fit_clips),
        'burst_eval_clips': sorted(burst_eval_clips),
        'bursts': bursts,
        'double_review_burst_ids': double_review_ids,
    }


def extract_burst_images(
    manifest: dict[str, Any],
    out_dir: Path,
    *,
    root: Path = ROOT,
    catalog: Path = CATALOG,
) -> dict[str, Any]:
    """Decode exact sampled frames per burst (blind to predictions) and verify SHA-256 + PTS."""
    root = Path(root)
    out_dir = Path(out_dir)
    img_dir = out_dir / 'images'
    img_dir.mkdir(parents=True, exist_ok=True)
    train_manifest = json.loads((root / catalog / 'train.json').read_text())
    clip_lookup = {c['id']: c for c in train_manifest['streams']}

    by_clip: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in manifest['bursts']:
        by_clip[b['clip_id']].append(b)

    records: dict[str, list[dict[str, Any]]] = {}
    for cid, cbursts in sorted(by_clip.items()):
        clip = clip_lookup[cid]
        needed: set[int] = set()
        burst_frames: dict[str, list[int]] = {}
        for b in cbursts:
            first, stop = b['first'], b['stop']
            span = stop - first
            indices = sorted({min(stop - 1, first + off) for off in BURST_OFFSETS if off < span} | {stop - 1})
            if len(indices) != 6:
                indices = np.linspace(first, stop - 1, 6, dtype=int).tolist()
            burst_frames[b['burst_id']] = indices
            needed.update(indices)

        decoded: dict[int, tuple[int, Path, str, tuple[int, int]]] = {}
        max_idx = max(needed)
        for sample in iter_clip(clip, root, stop=max_idx + 1, with_targets=False):
            idx = int(sample['display_index'])
            if idx not in needed:
                continue
            bid_tag = f'{cid}_{idx:05d}.jpg'
            img_path = img_dir / bid_tag
            if not img_path.is_file():
                im = Image.fromarray(sample['rgb'])
                # Preserve exact aspect ratio while capping long edge at 960 px for VLM vision input.
                im.thumbnail((960, 960), Image.Resampling.LANCZOS)
                im.save(img_path, 'JPEG', quality=90)
            decoded[idx] = (int(sample['raw_pts']), img_path, digest(img_path), tuple(clip['native_wh']))

        for b in cbursts:
            bid = b['burst_id']
            sample_rows = []
            for s_idx, f_idx in enumerate(burst_frames[bid]):
                pts, img_path, sha, wh = decoded[f_idx]
                sample_rows.append({
                    'sample_idx': s_idx,
                    'display_index': int(f_idx),
                    'raw_pts': pts,
                    'time_seconds': float(f_idx * clip['nominal_fps'][1] / clip['nominal_fps'][0]),
                    'native_wh': list(wh),
                    'image_path': str(img_path.relative_to(root)),
                    'image_sha256': sha,
                })
            records[bid] = sample_rows

    enriched = dict(manifest)
    for b in enriched['bursts']:
        b['samples'] = records[b['burst_id']]
    atomic_json(out_dir / 'burst_manifest.json', enriched)
    return enriched


def _scale_1000_box(raw_box: Any) -> list[float]:
    box = [float(v) for v in raw_box]
    if len(box) != 4 or not np.isfinite(box).all():
        raise ValueError(f'Invalid box length/finiteness: {raw_box}')
    # Reject ambiguous [0, 1] normalized floats rather than guessing coordinate scale.
    if max(box) <= 1.0:
        raise ValueError(f'Box appears to be in [0,1] instead of declared [0,1000] scale: {raw_box}')
    if not (0.0 <= box[0] < box[2] <= 1000.0 and 0.0 <= box[1] < box[3] <= 1000.0):
        raise ValueError(f'Out-of-bounds [0,1000] bbox: {raw_box}')
    return [v / 1000.0 for v in box]


def parse_vlm_burst_response(text: str, expected_samples: int = 6) -> list[dict[str, Any]]:
    """Parse and strictly validate a VLM burst annotation JSON object in declared [0, 1000] scale."""
    cleaned = text.strip()
    if cleaned.startswith('```'):
        lines = cleaned.splitlines()
        cleaned = '\n'.join(l for l in lines if not l.strip().startswith('```')).strip()
    start = cleaned.find('{')
    if start < 0:
        raise ValueError('No JSON object found in VLM response')
    try:
        parsed = json.JSONDecoder().raw_decode(cleaned[start:])[0]
    except json.JSONDecodeError:
        # Models occasionally omit only the outer `]}` after finishing the final frame object at EOS.
        if re.match(r'^\{\s*"frames"\s*:\s*\[', cleaned[start:]) and cleaned.endswith('}'):
            parsed = json.JSONDecoder().raw_decode(cleaned[start:] + ']}')[0]
        else:
            raise
    if not isinstance(parsed, dict) or 'frames' not in parsed or not isinstance(parsed['frames'], list):
        raise ValueError('Expected {"frames": [...]} schema')
    frames = parsed['frames']
    if len(frames) != expected_samples:
        raise ValueError(f'Expected {expected_samples} frame entries, got {len(frames)}')
    validated = []
    for expected_idx, entry in enumerate(frames):
        if int(entry.get('sample_idx', -1)) != expected_idx:
            raise ValueError(f'Expected sample_idx {expected_idx}, got {entry.get("sample_idx")}')
        objs = []
        for obj in entry.get('objects', []):
            tid = int(obj['track_id'])
            if tid < 1:
                raise ValueError(f'Track ID must be >= 1, got {tid}')
            box = _scale_1000_box(obj['bbox'])
            occ = obj.get('occlusion', 'none')
            if occ not in ('none', 'partial'):
                occ = 'partial'
            est = obj.get('entry_state', 'initially_present')
            if est not in ('initially_present', 'entered', 'reappeared'):
                est = 'initially_present'
            kind = obj.get('kind', 'person')
            if kind not in ('person', 'vehicle', 'other'):
                kind = 'other'
            objs.append({
                'track_id': tid,
                'kind': kind,
                'bbox_norm': box,
                'occlusion': occ,
                'entry_state': est,
            })
        ignores = []
        for reg in entry.get('ignore_regions', []):
            try:
                ignores.append(_scale_1000_box(reg))
            except ValueError:
                pass
        validated.append({
            'sample_idx': expected_idx,
            'objects': objs,
            'ignore_regions': ignores,
        })
    return validated


def query_lm_studio_burst(
    burst: dict[str, Any],
    *,
    model_id: str,
    root: Path = ROOT,
    host: str = '127.0.0.1',
    port: int = 1234,
    timeout: int = 900,
    reasoning: str | None = 'low',
    max_output_tokens: int = 12000,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Run one blinded VLM burst annotation call via local LM Studio /api/v1/chat."""
    root = Path(root)
    content: list[dict[str, Any]] = [{'type': 'text', 'content': BURST_PROMPT}]
    for s in burst['samples']:
        p = root / s['image_path']
        if digest(p) != s['image_sha256']:
            raise ValueError(f'Image hash mismatch for {p}')
        content.append({'type': 'text', 'content': f'sample_idx={s["sample_idx"]}, time_seconds={s["time_seconds"]:.2f}s'})
        content.append({
            'type': 'image',
            'data_url': 'data:image/jpeg;base64,' + base64.b64encode(p.read_bytes()).decode('ascii'),
        })

    payload: dict[str, Any] = {
        'model': model_id,
        'input': content,
        'temperature': float(temperature),
        'max_output_tokens': int(max_output_tokens),
        'store': False,
    }
    if reasoning is not None:
        payload['reasoning'] = reasoning
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request('POST', '/api/v1/chat', body=json.dumps(payload), headers={'Content-Type': 'application/json'})
        resp = conn.getresponse()
        raw_bytes = resp.read()
        if resp.status != 200:
            raise RuntimeError(f'LM Studio HTTP {resp.status}: {raw_bytes.decode(errors="replace")[:500]}')
        reply = json.loads(raw_bytes)
    finally:
        conn.close()

    text = ''.join(item.get('content', '') for item in reply.get('output', []) if item.get('type') == 'message')
    frames = parse_vlm_burst_response(text, expected_samples=len(burst['samples']))
    return {
        'burst_id': burst['burst_id'],
        'model_instance_id': reply.get('model_instance_id'),
        'human_adjudicated': False,
        'proxy_only': True,
        'frames': frames,
        'raw_text': text,
    }


def score_predictions_on_bursts(
    manifest: dict[str, Any],
    reviews_by_burst: dict[str, dict[str, Any]],
    preds_dir: Path,
    *,
    target_mode: str = 'observations',
    iou_thresh: float = 0.30,
) -> dict[str, Any]:
    """Score immutable predictions against VLM-reviewed exhaustive burst boxes/IDs (proxy metrics)."""
    import pyarrow.parquet as pq

    preds_dir = Path(preds_dir)
    by_clip_preds: dict[str, dict[int, dict[str, Any]]] = {}

    def _get_clip_rows(cid: str) -> dict[int, dict[str, Any]]:
        if cid not in by_clip_preds:
            rows = pq.read_table(preds_dir / f'{cid}.parquet').to_pylist()
            by_clip_preds[cid] = {int(r['display_index']): r for r in rows}
        return by_clip_preds[cid]

    totals = {'tp': 0, 'fp': 0, 'fn': 0, 'ignored_preds': 0, 'id_switches': 0, 'idtp': 0, 'false_alive_after_exit_frames': 0, 'exit_tracks_checked': 0}
    cohort_totals = {'natural': dict(totals), 'challenge': dict(totals)}
    weighted_nat_fp_num = 0.0
    weighted_nat_frame_den = 0.0
    per_burst = {}

    for b in manifest['bursts']:
        bid = b['burst_id']
        if bid not in reviews_by_burst:
            continue
        rev = reviews_by_burst[bid]
        cid = b['clip_id']
        w, h = b['native_wh']
        clip_rows = _get_clip_rows(cid)

        # Build track visibility spans across the 6 sampled timestamps for exit/false-alive & IDF1.
        gt_frames = rev['frames']
        last_visible_sample: dict[int, int] = {}
        for f_entry in gt_frames:
            for obj in f_entry['objects']:
                last_visible_sample[obj['track_id']] = max(last_visible_sample.get(obj['track_id'], -1), f_entry['sample_idx'])

        prev_gt_to_pred: dict[int, int] = {}
        pred_to_gt_counts: dict[tuple[int, int], int] = defaultdict(int)
        gt_total_objs = 0
        pred_total_objs = 0
        b_tp = b_fp = b_fn = b_ign = b_sw = 0
        gt_seen_preds_at_exit: dict[int, set[int]] = defaultdict(set)
        false_alive_frames = 0

        for s_meta, f_entry in zip(b['samples'], gt_frames):
            f_idx = int(s_meta['display_index'])
            row = clip_rows[f_idx]
            if target_mode == 'observations':
                p_boxes = np.asarray(row['obs_boxes_xyxy'], dtype=np.float64).reshape(-1, 4) if row['obs_boxes_xyxy'] else np.zeros((0, 4))
                p_ids = list(range(len(p_boxes)))
            elif target_mode == 'tracks_all':
                p_boxes = np.asarray(row['track_boxes_xyxy'], dtype=np.float64).reshape(-1, 4) if row['track_boxes_xyxy'] else np.zeros((0, 4))
                p_ids = [int(t) for t in row['track_ids']]
            elif target_mode == 'tracks_observed':
                sel = [(box, tid) for box, tid, st in zip(row['track_boxes_xyxy'], row['track_ids'], row['track_status']) if st == 'OBSERVED']
                p_boxes = np.asarray([x[0] for x in sel], dtype=np.float64).reshape(-1, 4) if sel else np.zeros((0, 4))
                p_ids = [int(x[1]) for x in sel]
            else:
                raise ValueError(f'Unsupported target_mode {target_mode}')

            gt_objs = f_entry['objects']
            g_boxes = np.array([[o['bbox_norm'][0] * w, o['bbox_norm'][1] * h, o['bbox_norm'][2] * w, o['bbox_norm'][3] * h] for o in gt_objs], dtype=np.float64).reshape(-1, 4)
            ign_boxes = np.array([[r[0] * w, r[1] * h, r[2] * w, r[3] * h] for r in f_entry.get('ignore_regions', [])], dtype=np.float64).reshape(-1, 4)

            # Check false-alive predictions on samples strictly after a matched GT track exited.
            if target_mode in ('tracks_all', 'tracks_observed'):
                for gt_tid, last_s in last_visible_sample.items():
                    if last_s < len(gt_frames) - 1 and f_entry['sample_idx'] > last_s:
                        if any(pid in p_ids for pid in gt_seen_preds_at_exit.get(gt_tid, ())):
                            false_alive_frames += 1

            ious = compute_iou_matrix(p_boxes, g_boxes)
            valid = ious >= iou_thresh
            matched_p: set[int] = set()
            matched_g: set[int] = set()
            if len(p_boxes) and len(g_boxes) and np.any(valid):
                cost = np.where(valid, 1.0 - ious, 1e6)
                rs, cs = linear_sum_assignment(cost)
                for r, c in zip(rs, cs):
                    if valid[r, c]:
                        matched_p.add(int(r))
                        matched_g.add(int(c))
                        gt_tid = gt_objs[c]['track_id']
                        p_tid = p_ids[r]
                        if target_mode != 'observations':
                            if gt_tid in prev_gt_to_pred and prev_gt_to_pred[gt_tid] != p_tid:
                                b_sw += 1
                            prev_gt_to_pred[gt_tid] = p_tid
                            pred_to_gt_counts[(gt_tid, p_tid)] += 1
                            gt_seen_preds_at_exit[gt_tid].add(p_tid)

            # Unmatched predictions overlapping ignore_regions (>=0.50 IoA) are ignored rather than FP.
            unmatched_p = [i for i in range(len(p_boxes)) if i not in matched_p]
            ign_hit = 0
            if unmatched_p and len(ign_boxes):
                for i in unmatched_p:
                    pb = p_boxes[i]
                    pa_area = max((pb[2] - pb[0]) * (pb[3] - pb[1]), 1e-6)
                    x1 = np.maximum(pb[0], ign_boxes[:, 0])
                    y1 = np.maximum(pb[1], ign_boxes[:, 1])
                    x2 = np.minimum(pb[2], ign_boxes[:, 2])
                    y2 = np.minimum(pb[3], ign_boxes[:, 3])
                    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
                    if (inter / pa_area).max() >= 0.50:
                        ign_hit += 1

            tp_f = len(matched_g)
            fp_f = len(unmatched_p) - ign_hit
            fn_f = len(g_boxes) - tp_f
            b_tp += tp_f
            b_fp += fp_f
            b_fn += fn_f
            b_ign += ign_hit
            gt_total_objs += len(g_boxes)
            pred_total_objs += len(p_boxes) - ign_hit

        b_idtp = 0
        if target_mode != 'observations' and pred_to_gt_counts:
            gt_u = sorted({k[0] for k in pred_to_gt_counts})
            pr_u = sorted({k[1] for k in pred_to_gt_counts})
            mat = np.zeros((len(gt_u), len(pr_u)), dtype=np.float64)
            for i_g, g_id in enumerate(gt_u):
                for i_p, p_id in enumerate(pr_u):
                    mat[i_g, i_p] = pred_to_gt_counts.get((g_id, p_id), 0)
            rs, cs = linear_sum_assignment(-mat)
            b_idtp = int(sum(mat[r, c] for r, c in zip(rs, cs)))

        exit_count = sum(1 for v in last_visible_sample.values() if v < len(gt_frames) - 1)
        coh = b['cohort']
        for dst in (totals, cohort_totals[coh]):
            dst['tp'] += b_tp
            dst['fp'] += b_fp
            dst['fn'] += b_fn
            dst['ignored_preds'] += b_ign
            dst['id_switches'] += b_sw
            dst['idtp'] += b_idtp
            dst['false_alive_after_exit_frames'] += false_alive_frames
            dst['exit_tracks_checked'] += exit_count

        if coh == 'natural' and b.get('prevalence_weight'):
            w_b = float(b['prevalence_weight'])
            weighted_nat_fp_num += w_b * (b_fp / len(gt_frames))
            weighted_nat_frame_den += w_b

        per_burst[bid] = {
            'cohort': coh,
            'challenge_category': b['challenge_category'],
            'camera': b['camera'],
            'tp': b_tp,
            'fp': b_fp,
            'fn': b_fn,
            'ignored': b_ign,
            'precision': (b_tp / (b_tp + b_fp)) if (b_tp + b_fp) else None,
            'recall': (b_tp / (b_tp + b_fn)) if (b_tp + b_fn) else None,
            'id_switches': b_sw,
            'idf1': (2 * b_idtp / (gt_total_objs + pred_total_objs)) if (gt_total_objs + pred_total_objs) else None,
            'false_alive_after_exit_frames': false_alive_frames,
            'exit_tracks_checked': exit_count,
        }

    def _summarize(d: dict[str, int]) -> dict[str, Any]:
        tp, fp, fn = d['tp'], d['fp'], d['fn']
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / (tp + fn) if (tp + fn) else None
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
        idf1 = (2 * d['idtp'] / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None
        return dict(d, precision=prec, recall=rec, f1=f1, idf1_approx=idf1)

    return {
        'proxy_only': True,
        'human_adjudicated': False,
        'target_mode': target_mode,
        'iou_thresh': iou_thresh,
        'all_bursts': _summarize(totals),
        'natural_cohort': _summarize(cohort_totals['natural']),
        'challenge_cohort': _summarize(cohort_totals['challenge']),
        'weighted_natural_fp_per_frame': (weighted_nat_fp_num / weighted_nat_frame_den) if weighted_nat_frame_den else None,
        'per_burst': per_burst,
    }
