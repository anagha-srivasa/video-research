"""Blinded CCTV persistence/departure/occlusion event review pack and right-censored evaluator."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from pipeline.common import ROOT, atomic_json, digest

EVENT_STATES = ('visible', 'verified_occluded', 'verified_departed', 'unresolved')


def _extract_burst_events(
    burst: dict[str, Any],
    obs_by_f: dict[int, list[list[float]]],
    trk_by_f: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build deterministic blinded candidate track events inside a burst window."""
    samples = burst['samples']
    sample_by_f = {int(s['display_index']): int(s['sample_idx']) for s in samples}
    nw, nh = int(burst['native_wh'][0]), int(burst['native_wh'][1])

    # Group track occurrences across the 6 sampled instants of this burst.
    tid_records: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for fidx, sidx in sorted(sample_by_f.items(), key=lambda x: x[1]):
        tr = trk_by_f.get(fidx)
        if not tr:
            continue
        obs = obs_by_f.get(fidx, [])
        obs_arr = np.asarray(obs, dtype=np.float64).reshape(-1, 4) if obs else np.zeros((0, 4))
        for tid, box, src in zip(tr['track_ids'], tr['track_boxes_xyxy'], tr['track_support_source']):
            bx = np.asarray(box, dtype=np.float64)
            det_iou = 0.0
            if len(obs_arr):
                ix0 = np.maximum(bx[0], obs_arr[:, 0])
                iy0 = np.maximum(bx[1], obs_arr[:, 1])
                ix1 = np.minimum(bx[2], obs_arr[:, 2])
                iy1 = np.minimum(bx[3], obs_arr[:, 3])
                inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
                union = np.maximum(1e-6, (bx[2] - bx[0]) * (bx[3] - bx[1]) + (obs_arr[:, 2] - obs_arr[:, 0]) * (obs_arr[:, 3] - obs_arr[:, 1]) - inter)
                det_iou = float((inter / union).max())
            tid_records[int(tid)].append({
                'sample_idx': sidx,
                'display_index': fidx,
                'box_xyxy': [round(float(v), 1) for v in bx],
                'box_norm': [
                    round(float(bx[0] / nw), 4),
                    round(float(bx[1] / nh), 4),
                    round(float(bx[2] / nw), 4),
                    round(float(bx[3] / nh), 4),
                ],
                'had_detector_overlap': det_iou >= 0.30,
            })

    events: list[dict[str, Any]] = []
    bid = burst['burst_id']
    for tid, recs in sorted(tid_records.items()):
        has_gap = any(not r['had_detector_overlap'] for r in recs)
        # Prioritize tracks that span >=2 sampled frames OR undergo a detector-loss transition.
        if len(recs) < 2 and not has_gap:
            continue
        eid = f'{bid}__trk{tid}'
        events.append({
            'event_id': eid,
            'burst_id': bid,
            'candidate_ref_hash': hashlib.sha256(eid.encode()).hexdigest()[:10],
            'priority_tier': 'high_ambiguity' if has_gap else 'persistent_support',
            'samples_present': recs,
            'default_labels': {
                str(r['sample_idx']): None for r in recs
            },
            'right_censor_ending': False,
        })
    return events


def build_blinded_event_review_pack(
    *,
    root: Path = ROOT,
    out_pack_path: Path | None = None,
    seed: int = 20261201,
    extra_natural_count: int = 8,
) -> dict[str, Any]:
    """Assemble 12 disagreement bursts + 8 random natural bursts into a blinded review pack."""
    root = Path(root)
    bman = json.loads((root / 'work/track1_fmr/cctv_bursts_v1/burst_manifest.json').read_text())
    dense_path = root / 'work/track1_fmr/training_ready_v1/eval_unseen_horizons.json'
    dense_by_burst: dict[str, dict[str, Any]] = {}
    if dense_path.is_file():
        for w in json.loads(dense_path.read_text())['windows']:
            dense_by_burst[w['source_burst_id']] = w

    double_ids = set(bman['double_review_burst_ids'])
    rng = np.random.default_rng(seed)
    nat_pool = [b for b in bman['bursts'] if b['cohort'] == 'natural' and b['burst_id'] not in double_ids]
    chosen_idx = rng.choice(len(nat_pool), size=min(extra_natural_count, len(nat_pool)), replace=False)
    selected_bursts = sorted(
        [b for b in bman['bursts'] if b['burst_id'] in double_ids] + [nat_pool[int(i)] for i in chosen_idx],
        key=lambda x: x['burst_id'],
    )

    preds_det_dir = root / 'work/track1_fmr/next_exp_v1/predictions/pyr_mog2_640'
    preds_trk_dir = root / 'work/track1_fmr/unseen_policy_v1/predictions/recency_k1'
    cache_obs: dict[str, dict[int, list[list[float]]]] = {}
    cache_trk: dict[str, dict[int, dict[str, Any]]] = {}

    review_bursts: list[dict[str, Any]] = []
    total_events = 0
    high_prio_events = 0

    for b in selected_bursts:
        cid = b['clip_id']
        if cid not in cache_obs:
            cache_obs[cid] = {
                int(r['display_index']): r['obs_boxes_xyxy']
                for r in pq.read_table(preds_det_dir / f'{cid}.parquet', columns=['display_index', 'obs_boxes_xyxy']).to_pylist()
            }
            cache_trk[cid] = {
                int(r['display_index']): r
                for r in pq.read_table(
                    preds_trk_dir / f'{cid}.parquet',
                    columns=['display_index', 'track_ids', 'track_boxes_xyxy', 'track_support_source'],
                ).to_pylist()
            }

        events = _extract_burst_events(b, cache_obs[cid], cache_trk[cid])
        total_events += len(events)
        high_prio_events += sum(1 for e in events if e['priority_tier'] == 'high_ambiguity')

        # Strictly blinded burst payload: strip category clues & VLM outputs!
        blind_samples = [
            {
                'sample_idx': int(s['sample_idx']),
                'display_index': int(s['display_index']),
                'time_seconds': float(s['time_seconds']),
                'image_path': s['image_path'],
                'image_sha256': s['image_sha256'],
            }
            for s in b['samples']
        ]
        dw = dense_by_burst.get(b['burst_id'])
        dense_frames = (
            [{'rel_offset': int(f['rel_offset']), 'display_index': int(f['display_index']), 'image_path': f['image_path']} for f in dw['frames']]
            if dw else []
        )
        review_bursts.append({
            'burst_id': b['burst_id'],
            'clip_id': cid,
            'camera': b['camera'],
            'native_wh': list(b['native_wh']),
            'in_double_review_seed': b['burst_id'] in double_ids,
            'samples': blind_samples,
            'dense_horizon_frames': dense_frames,
            'events': events,
        })

    pack = {
        'version': 1,
        'seed': seed,
        'blinded': True,
        'allowed_states': list(EVENT_STATES),
        'instructions': (
            'Inspect all 6 ordered frames (0s..10s). Do not guess ambiguous cases: mark "unresolved" '
            'and toggle right_censor_ending if departure vs occlusion cannot be resolved cleanly.'
        ),
        'bursts_count': len(review_bursts),
        'double_review_seed_count': sum(1 for r in review_bursts if r['in_double_review_seed']),
        'natural_random_sample_count': sum(1 for r in review_bursts if not r['in_double_review_seed']),
        'total_candidate_events': total_events,
        'high_ambiguity_events': high_prio_events,
        'bursts': review_bursts,
    }
    dest = out_pack_path or (root / 'work/track1_fmr/training_ready_v1/blinded_event_review_pack.json')
    atomic_json(dest, pack)
    return {
        'pack_path': str(dest),
        'pack_sha256': digest(dest),
        'bursts_count': pack['bursts_count'],
        'total_candidate_events': total_events,
        'high_ambiguity_events': high_prio_events,
    }


def render_blinded_review_ui(
    *,
    root: Path = ROOT,
    pack_path: Path | None = None,
    ui_dir: Path | None = None,
) -> Path:
    """Generate a self-contained blinded HTML5/Canvas review app with local save + JSON export."""
    root = Path(root)
    p_path = pack_path or (root / 'work/track1_fmr/training_ready_v1/blinded_event_review_pack.json')
    u_dir = ui_dir or (root / 'work/track1_fmr/cctv_review_ui')
    u_dir.mkdir(parents=True, exist_ok=True)
    pack = json.loads(p_path.read_text())

    # Convert repo-relative image paths to relative paths from ui_dir or serve path when served from ROOT.
    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Track 1 Blinded Event Review (Persistence / Occlusion / Departure)</title>
<style>
  :root { color-scheme: dark; --bg: #0f172a; --card: #1e293b; --border: #334155; --txt: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --occ: #f59e0b; --dep: #ef4444; --unres: #a855f7; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--txt); }
  header { padding: 12px 20px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
  .layout { display: grid; grid-template-columns: 320px 1fr; height: calc(100vh - 58px); }
  .sidebar { border-right: 1px solid var(--border); overflow-y: auto; padding: 12px; }
  .main { overflow-y: auto; padding: 16px 24px; display: flex; flex-direction: column; gap: 14px; }
  .burst-item { padding: 8px 10px; border: 1px solid var(--border); border-radius: 8px; margin-bottom: 8px; cursor: pointer; background: var(--card); }
  .burst-item.active { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
  .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  button { padding: 7px 12px; border-radius: 6px; border: 1px solid var(--border); background: var(--card); color: var(--txt); cursor: pointer; font-weight: 600; }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); color: #082f49; border-color: var(--accent); }
  button.state-visible.active { background: var(--ok); color: #052e16; border-color: var(--ok); }
  button.state-verified_occluded.active { background: var(--occ); color: #451a03; border-color: var(--occ); }
  button.state-verified_departed.active { background: var(--dep); color: #450a0a; border-color: var(--dep); }
  button.state-unresolved.active { background: var(--unres); color: #2e1065; border-color: var(--unres); }
  canvas { max-width: 100%; border-radius: 8px; border: 1px solid var(--border); background: #000; }
  .filmstrip { display: grid; grid-template-columns: repeat(6, 1fr); gap: 6px; }
  .thumb { cursor: pointer; border: 2px solid transparent; border-radius: 6px; overflow: hidden; background: #020617; }
  .thumb.active { border-color: var(--accent); }
  .thumb img { width: 100%; display: block; }
  .pill { font-size: 11px; padding: 2px 7px; border-radius: 999px; background: #334155; }
  .event-card { padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border); background: var(--card); }
  .muted { color: var(--muted); font-size: 13px; }
</style>
</head>
<body>
<header>
  <div>
    <strong>Track 1 Blinded Event Review</strong>
    <span class="muted" id="statsHeader"></span>
  </div>
  <div class="row">
    <label><input type="checkbox" id="highOnlyToggle" checked /> High-ambiguity events only</label>
    <button onclick="saveToServer()" class="primary">Save Reviews (POST / download)</button>
    <button onclick="downloadJson()">Export JSON</button>
  </div>
</header>
<div class="layout">
  <div class="sidebar" id="burstList"></div>
  <div class="main">
    <div class="row">
      <button onclick="stepFrame(-1)">&larr; Prev Frame</button>
      <span id="frameLabel" class="pill"></span>
      <button onclick="stepFrame(1)">Next Frame &rarr;</button>
      <button onclick="togglePlay()" id="playBtn">Play Loop</button>
      <span class="muted">Keys: [1] Visible, [2] Verified Occluded, [3] Verified Departed, [4] Unresolved, [C] Censor Ending</span>
    </div>
    <div class="row" style="align-items:flex-start;">
      <div style="flex: 2; min-width: 420px;">
        <canvas id="mainCanvas"></canvas>
        <div class="filmstrip" id="filmstrip" style="margin-top:8px;"></div>
      </div>
      <div style="flex: 1; min-width: 300px;" id="eventInspector"></div>
    </div>
  </div>
</div>
<script>
const PACK = __PACK_JSON__;
const REVIEWS_KEY = 'track1_blinded_reviews_v1';
let state = JSON.parse(localStorage.getItem(REVIEWS_KEY) || '{}');
let curBurstIdx = 0;
let curSampleIdx = 0;
let curEventIdx = 0;
let playTimer = null;

function imgUrl(relPath) {
  return '/' + relPath.replace(/^\\/+/, '');
}

function getVisibleEvents(burst) {
  const highOnly = document.getElementById('highOnlyToggle').checked;
  const evs = highOnly ? burst.events.filter(e => e.priority_tier === 'high_ambiguity') : burst.events;
  return evs.length ? evs : burst.events;
}

function getReviewEntry(eventId) {
  if (!state[eventId]) {
    state[eventId] = { labels: {}, right_censor_ending: false, notes: '' };
  }
  return state[eventId];
}

function saveLocal() {
  localStorage.setItem(REVIEWS_KEY, JSON.stringify(state));
  updateStats();
}

function updateStats() {
  let total = 0, done = 0;
  for (const b of PACK.bursts) {
    for (const ev of getVisibleEvents(b)) {
      total += 1;
      const ent = state[ev.event_id];
      if (ent && ev.samples_present.every(sp => !!ent.labels[String(sp.sample_idx)])) {
        done += 1;
      }
    }
  }
  document.getElementById('statsHeader').textContent = ` · ${PACK.bursts_count} bursts · ${done}/${total} events completed`;
}

function renderSidebar() {
  const el = document.getElementById('burstList');
  el.innerHTML = '';
  PACK.bursts.forEach((b, idx) => {
    const evs = getVisibleEvents(b);
    const done = evs.filter(ev => {
      const ent = state[ev.event_id];
      return ent && ev.samples_present.every(sp => !!ent.labels[String(sp.sample_idx)]);
    }).length;
    const div = document.createElement('div');
    div.className = 'burst-item' + (idx === curBurstIdx ? ' active' : '');
    div.innerHTML = `<div><strong>${b.burst_id}</strong></div><div class="muted">${b.camera} · ${done}/${evs.length} events</div>`;
    div.onclick = () => { curBurstIdx = idx; curEventIdx = 0; curSampleIdx = 0; renderAll(); };
    el.appendChild(div);
  });
}

function renderCanvas() {
  const b = PACK.bursts[curBurstIdx];
  const s = b.samples[curSampleIdx];
  const evs = getVisibleEvents(b);
  const activeEv = evs[Math.min(curEventIdx, evs.length - 1)];
  document.getElementById('frameLabel').textContent = `Sample ${s.sample_idx}/5 · frame ${s.display_index} · t=${s.time_seconds.toFixed(2)}s`;

  const canvas = document.getElementById('mainCanvas');
  const ctx = canvas.getContext('2d');
  const img = new Image();
  img.onload = () => {
    canvas.width = img.width;
    canvas.height = img.height;
    ctx.drawImage(img, 0, 0);
    if (activeEv) {
      const hit = activeEv.samples_present.find(sp => sp.sample_idx === s.sample_idx);
      if (hit) {
        const [nx0, ny0, nx1, ny1] = hit.box_norm;
        const x = nx0 * canvas.width, y = ny0 * canvas.height;
        const w = (nx1 - nx0) * canvas.width, h = (ny1 - ny0) * canvas.height;
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 3;
        ctx.strokeRect(x, y, w, h);
        ctx.fillStyle = '#38bdf8';
        ctx.font = 'bold 14px sans-serif';
        ctx.fillText(`Candidate #${activeEv.candidate_ref_hash}`, x, Math.max(16, y - 6));
      }
    }
  };
  img.src = imgUrl(s.image_path);

  const fs = document.getElementById('filmstrip');
  fs.innerHTML = '';
  b.samples.forEach((smp, i) => {
    const d = document.createElement('div');
    d.className = 'thumb' + (i === curSampleIdx ? ' active' : '');
    d.innerHTML = `<img src="${imgUrl(smp.image_path)}" /><div class="muted" style="text-align:center">${smp.time_seconds.toFixed(1)}s</div>`;
    d.onclick = () => { curSampleIdx = i; renderCanvas(); renderInspector(); };
    fs.appendChild(d);
  });
}

function setLabel(eventId, sIdx, val) {
  const ent = getReviewEntry(eventId);
  ent.labels[String(sIdx)] = val;
  saveLocal();
  renderSidebar();
  renderInspector();
}

function toggleCensor(eventId) {
  const ent = getReviewEntry(eventId);
  ent.right_censor_ending = !ent.right_censor_ending;
  saveLocal();
  renderInspector();
}

function renderInspector() {
  const b = PACK.bursts[curBurstIdx];
  const evs = getVisibleEvents(b);
  const el = document.getElementById('eventInspector');
  if (!evs.length) {
    el.innerHTML = '<div class="event-card">No candidate events in this burst filter.</div>';
    return;
  }
  curEventIdx = Math.min(curEventIdx, evs.length - 1);
  const ev = evs[curEventIdx];
  const ent = getReviewEntry(ev.event_id);
  const sIdx = b.samples[curSampleIdx].sample_idx;
  const curLab = ent.labels[String(sIdx)] || '';

  const btns = [
    ['visible', '1 · Visible'],
    ['verified_occluded', '2 · Verified Occluded'],
    ['verified_departed', '3 · Verified Departed'],
    ['unresolved', '4 · Unresolved (Censor)'],
  ].map(([k, label]) => `<button class="state-${k} ${curLab === k ? 'active' : ''}" onclick="setLabel('${ev.event_id}', ${sIdx}, '${k}')">${label}</button>`).join('');

  el.innerHTML = `
    <div class="event-card">
      <div class="row" style="justify-content:space-between;">
        <strong>Candidate ${curEventIdx + 1}/${evs.length} (#${ev.candidate_ref_hash})</strong>
        <span class="pill">${ev.priority_tier}</span>
      </div>
      <div class="muted" style="margin:6px 0;">Frames in event: ${ev.samples_present.map(x => x.sample_idx + ':' + (ent.labels[String(x.sample_idx)] || 'pending')).join(' · ')}</div>
      <div class="row" style="margin:10px 0;">${btns}</div>
      <div class="row">
        <button onclick="toggleCensor('${ev.event_id}')">${ent.right_censor_ending ? 'Right-censored ending ✓' : 'Censor ending (unresolved)'}</button>
        <button onclick="curEventIdx = Math.max(0, curEventIdx - 1); renderAll();">Prev Event</button>
        <button onclick="curEventIdx = Math.min(${evs.length - 1}, curEventIdx + 1); renderAll();">Next Event</button>
      </div>
    </div>`;
}

function stepFrame(d) {
  curSampleIdx = (curSampleIdx + d + 6) % 6;
  renderCanvas();
  renderInspector();
}

function togglePlay() {
  if (playTimer) {
    clearInterval(playTimer);
    playTimer = null;
    document.getElementById('playBtn').textContent = 'Play Loop';
  } else {
    playTimer = setInterval(() => stepFrame(1), 650);
    document.getElementById('playBtn').textContent = 'Pause';
  }
}

function buildExportPayload() {
  return {
    version: 1,
    pack_version: PACK.version,
    human_adjudicated: true,
    blinded: true,
    events: state,
  };
}

function downloadJson() {
  const blob = new Blob([JSON.stringify(buildExportPayload(), null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'human_reviewed_events.json';
  a.click();
}

async function saveToServer() {
  try {
    const resp = await fetch('/api/save_reviews', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(buildExportPayload()),
    });
    if (resp.ok) {
      alert('Saved to work/track1_fmr/training_ready_v1/human_reviewed_events.json');
      return;
    }
  } catch (e) {}
  downloadJson();
}

document.getElementById('highOnlyToggle').onchange = () => { curEventIdx = 0; renderAll(); };
window.addEventListener('keydown', (e) => {
  const b = PACK.bursts[curBurstIdx];
  const evs = getVisibleEvents(b);
  const ev = evs[curEventIdx];
  if (!ev) return;
  const sIdx = b.samples[curSampleIdx].sample_idx;
  if (e.key === 'ArrowRight') stepFrame(1);
  else if (e.key === 'ArrowLeft') stepFrame(-1);
  else if (e.key === '1') setLabel(ev.event_id, sIdx, 'visible');
  else if (e.key === '2') setLabel(ev.event_id, sIdx, 'verified_occluded');
  else if (e.key === '3') setLabel(ev.event_id, sIdx, 'verified_departed');
  else if (e.key === '4') setLabel(ev.event_id, sIdx, 'unresolved');
  else if (e.key.toLowerCase() === 'c') toggleCensor(ev.event_id);
});

function renderAll() { updateStats(); renderSidebar(); renderCanvas(); renderInspector(); }
renderAll();
</script>
</body>
</html>
""".replace('__PACK_JSON__', json.dumps(pack))

    out_html = u_dir / 'index.html'
    out_html.write_text(html)
    return out_html


def score_human_reviewed_events(
    *,
    reviewed_path: Path,
    pack_path: Path,
    policy_preds_by_name: dict[str, Path],
) -> dict[str, Any]:
    """Score policies over identical human-reviewed events, right-censoring unresolved states/endings."""
    rev = json.loads(Path(reviewed_path).read_text())
    if not rev.get('human_adjudicated'):
        raise ValueError('human_adjudicated=True required for independent event scoring')
    pack = json.loads(Path(pack_path).read_text())
    events_map = rev.get('events', {})

    counts = {s: 0 for s in EVENT_STATES}
    censored_endings = 0
    eligible_eval_points: list[tuple[str, int, list[float], bool]] = []

    for b in pack['bursts']:
        cid = b['clip_id']
        for ev in b['events']:
            ent = events_map.get(ev['event_id'])
            if not ent:
                continue
            labels = ent.get('labels', {})
            right_censor = bool(ent.get('right_censor_ending', False))
            if right_censor:
                censored_endings += 1
            for sp in ev['samples_present']:
                lab = labels.get(str(sp['sample_idx']))
                if lab not in EVENT_STATES:
                    continue
                counts[lab] += 1
                if lab == 'unresolved' or (right_censor and lab == 'verified_departed'):
                    continue  # Right-censored!
                y_present = lab in ('visible', 'verified_occluded')
                eligible_eval_points.append((cid, int(sp['display_index']), sp['box_xyxy'], y_present))

    per_policy: dict[str, Any] = {}
    clip_cache: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    for pname, pdir in sorted(policy_preds_by_name.items()):
        hits_present = 0
        n_present = 0
        false_alive_departed = 0
        n_departed = 0
        binding_failures = 0
        for cid, fidx, bx, y_pres in eligible_eval_points:
            ck = (pname, cid)
            if ck not in clip_cache:
                rows = pq.read_table(Path(pdir) / f'{cid}.parquet', columns=['display_index', 'track_boxes_xyxy']).to_pylist()
                clip_cache[ck] = {int(r['display_index']): r for r in rows}
            fr = clip_cache[ck].get(fidx)
            matched = False
            if fr and fr['track_boxes_xyxy']:
                tb = np.asarray(fr['track_boxes_xyxy'], dtype=np.float64).reshape(-1, 4)
                qb = np.asarray(bx, dtype=np.float64).reshape(1, 4)
                ix0 = np.maximum(qb[0, 0], tb[:, 0])
                iy0 = np.maximum(qb[0, 1], tb[:, 1])
                ix1 = np.minimum(qb[0, 2], tb[:, 2])
                iy1 = np.minimum(qb[0, 3], tb[:, 3])
                inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
                u = np.maximum(1e-6, (qb[0, 2] - qb[0, 0]) * (qb[0, 3] - qb[0, 1]) + (tb[:, 2] - tb[:, 0]) * (tb[:, 3] - tb[:, 1]) - inter)
                matched = float((inter / u).max()) >= 0.30
            else:
                binding_failures += 1
            if y_pres:
                n_present += 1
                if matched:
                    hits_present += 1
                else:
                    binding_failures += 1
            else:
                n_departed += 1
                if matched:
                    false_alive_departed += 1
        per_policy[pname] = {
            'present_recall': hits_present / max(1, n_present),
            'departed_false_persistence_rate': false_alive_departed / max(1, n_departed),
            'n_present': n_present,
            'n_departed': n_departed,
            'binding_failures': binding_failures,
        }

    return {
        'human_adjudicated': True,
        'state_counts': counts,
        'right_censored_endings': censored_endings,
        'eligible_resolved_points': len(eligible_eval_points),
        'per_policy': per_policy,
    }
