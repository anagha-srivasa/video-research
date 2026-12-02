"""Canonical streaming dataset readers for prepared external Track 1 CCTV corpora."""
from __future__ import annotations

from collections import defaultdict
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from torch.utils.data import IterableDataset, get_worker_info

from track1_fmr.cctv_data import CATALOG, ROOT, native_crop_bounds


def list_external_streams(
    dataset: str,
    *,
    root: Path = ROOT,
    catalog: Path = CATALOG,
    split: str | None = None,
) -> list[dict[str, Any]]:
    """Load catalog stream entries for an external dataset, optionally filtered by split."""
    manifest = json.loads((Path(root) / catalog / 'external.json').read_text())
    streams = [s for s in manifest['streams'] if s['dataset'] == dataset]
    if split is not None:
        streams = [s for s in streams if s['split'] == split]
    return streams


def _load_gray_mask(path: Path, expected_wh: tuple[int, int], *, is_roi: bool = False) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert('L'))
    w, h = expected_wh
    if is_roi:
        roi = arr != 0
        if not roi.any():
            raise ValueError(f'Empty spatial ROI: {path}')
        if (roi.shape[1], roi.shape[0]) != (w, h):
            if not roi.all():
                raise ValueError(f'Nonuniform spatial ROI size mismatch: {path}')
            return np.ones((h, w), dtype=bool)
        return roi
    if (arr.shape[1], arr.shape[0]) != (w, h):
        raise ValueError(f'Mask dimensions {arr.shape[::-1]} != {(w, h)} for {path}')
    return arr


def _shard_for_worker(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    info = get_worker_info()
    return items if info is None else items[info.id::info.num_workers]


def _xywh_list_to_xyxy(boxes_xywh: list[list[float]]) -> np.ndarray:
    if not boxes_xywh:
        return np.zeros((0, 4), dtype=np.float32)
    arr = np.asarray(boxes_xywh, dtype=np.float32).reshape(-1, 4)
    out = arr.copy()
    out[:, 2] = arr[:, 0] + arr[:, 2]
    out[:, 3] = arr[:, 1] + arr[:, 3]
    return out


def iter_cdnet_sequence(
    seq: dict[str, Any],
    root: Path = ROOT,
    *,
    first: int = 0,
    stop: int | None = None,
    with_targets: bool = True,
):
    """Stream native RGB frames and CDnet 2014 pixel ROI/FG/BG masks."""
    root = Path(root)
    n = int(seq['frames'])
    end = n if stop is None else int(stop)
    if not 0 <= first <= end <= n:
        raise ValueError(f'Invalid frame interval [{first},{end}) for {seq["id"]}')
    if first == end:
        return

    w, h = map(int, seq['native_wh'])
    src_root = root / seq['source_root']
    spatial_roi = _load_gray_mask(root / seq['roi'], (w, h), is_roi=True) if with_targets else None
    t_lo, t_hi = map(int, seq['temporal_roi_inclusive'])

    with (root / seq['index']).open() as handle:
        records = [json.loads(line) for line in handle]
    if len(records) != n:
        raise ValueError(f'CDnet index count {len(records)} != declared {n} for {seq["id"]}')

    for idx in range(first, end):
        rec = records[idx]
        if int(rec['frame']) != idx + 1:
            raise ValueError(f'Expected 1-based frame {idx + 1}, got {rec["frame"]} in {seq["id"]}')
        with Image.open(src_root / rec['image']) as im:
            rgb = np.asarray(im.convert('RGB'), dtype=np.uint8)
        if rgb.shape != (h, w, 3):
            raise ValueError(f'Image shape {rgb.shape} != {(h, w, 3)} in {seq["id"]}')
        sample: dict[str, Any] = {
            'dataset': 'cdnet2014',
            'clip_id': seq['id'],
            'split': seq['split'],
            'display_index': idx,
            'raw_pts': idx + 1,
            'time_seconds': float(idx) / 30.0,
            'new_clip': idx == first,
            'rgb': rgb,
        }
        if with_targets:
            assert spatial_roi is not None
            in_temporal = (t_lo <= idx + 1 <= t_hi) and rec.get('gt') is not None
            if in_temporal:
                gt = _load_gray_mask(src_root / rec['gt'], (w, h), is_roi=False)
                fg = (gt == 255) & spatial_roi
                bg = np.isin(gt, (0, 50)) & spatial_roi
                eligible = fg | bg
                supervision = 'dense_fg_bg' if int(eligible.sum()) > 0 else 'unknown'
            else:
                gt = np.zeros((h, w), dtype=np.uint8)
                fg = np.zeros((h, w), dtype=bool)
                bg = np.zeros((h, w), dtype=bool)
                eligible = np.zeros((h, w), dtype=bool)
                supervision = 'unknown'
            sample['targets'] = {
                'supervision': supervision,
                'spatial_roi': spatial_roi,
                'temporal_roi': bool(t_lo <= idx + 1 <= t_hi),
                'gt_mask': gt,
                'fg_mask': fg,
                'bg_mask': bg,
                'eligible_mask': eligible,
            }
        yield sample


class CDnetFrames(IterableDataset):
    """Streaming PyTorch IterableDataset over all 53 prepared CDnet 2014 sequences."""

    def __init__(self, *, root: Path = ROOT, catalog: Path = CATALOG, with_targets: bool = True, sequence_ids: set[str] | None = None):
        self.root = Path(root)
        self.with_targets = with_targets
        seqs = list_external_streams('cdnet2014', root=self.root, catalog=catalog)
        if sequence_ids is not None:
            seqs = [s for s in seqs if s['id'] in sequence_ids]
        self.sequences = seqs

    def __len__(self) -> int:
        return sum(int(s['frames']) for s in self.sequences)

    def __iter__(self):
        for seq in _shard_for_worker(self.sequences):
            yield from iter_cdnet_sequence(seq, self.root, with_targets=self.with_targets)


def iter_personpath_clip(
    clip: dict[str, Any],
    root: Path = ROOT,
    *,
    first: int = 0,
    stop: int | None = None,
    with_targets: bool = True,
):
    """Stream native RGB and preserved visible/amodal boxes for one PersonPath22 clip."""
    import av

    root = Path(root)
    n = int(clip['frames'])
    end = n if stop is None else int(stop)
    if not 0 <= first <= end <= n:
        raise ValueError(f'Invalid frame interval [{first},{end}) for {clip["id"]}')
    if first == end:
        return

    w, h = map(int, clip['native_wh'])
    tb_num, tb_den = map(int, clip['time_base'])
    timeline = pq.read_table(root / clip['timeline'], columns=['display_index', 'raw_pts']).to_pydict()
    pts_list = timeline['raw_pts']
    if len(pts_list) != n:
        raise ValueError(f'Timeline mismatch for PersonPath22 {clip["id"]}')

    by_frame: dict[int, dict[str, list[Any]]] = defaultdict(lambda: {'vis_b': [], 'vis_id': [], 'amo_b': [], 'amo_id': []})
    if with_targets and clip.get('references'):
        with gzip.open(root / clip['references'], 'rt') as handle:
            for line in handle:
                row = json.loads(line)
                fidx = int(row['frame_idx'])
                if not (first <= fidx < end):
                    continue
                tid = int(row['track_id'])
                for b in row.get('visible', []):
                    by_frame[fidx]['vis_b'].append(b['xywh'])
                    by_frame[fidx]['vis_id'].append(tid)
                for b in row.get('amodal', []):
                    by_frame[fidx]['amo_b'].append(b['xywh'])
                    by_frame[fidx]['amo_id'].append(tid)

    seen_pts: list[int] = []
    with av.open(str(root / clip['media'])) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        for i, frame in enumerate(container.decode(stream)):
            if i == end and end < n:
                break
            if i >= n or (frame.width, frame.height) != (w, h) or int(frame.pts) != int(pts_list[i]):
                raise ValueError(f'Decoded media differs from PersonPath22 index at {clip["id"]} frame {i}')
            if i < first:
                continue
            pts = int(frame.pts)
            seen_pts.append(pts)
            sample: dict[str, Any] = {
                'dataset': 'personpath22',
                'clip_id': clip['id'],
                'split': clip['split'],
                'display_index': i,
                'raw_pts': pts,
                'time_seconds': float(pts * tb_num / tb_den) if pts > 0 or i == 0 else float(i * 1001 / 24000),
                'new_clip': i == first,
                'rgb': frame.to_ndarray(format='rgb24'),
            }
            if with_targets:
                fdat = by_frame.get(i)
                if fdat and (fdat['vis_b'] or fdat['amo_b']):
                    vis_xyxy = _xywh_list_to_xyxy(fdat['vis_b'])
                    amo_xyxy = _xywh_list_to_xyxy(fdat['amo_b'])
                    sample['targets'] = {
                        'supervision': 'positive_only',
                        'visible_boxes_xyxy': vis_xyxy,
                        'visible_track_ids': np.asarray(fdat['vis_id'], dtype=np.int64),
                        'amodal_boxes_xyxy': amo_xyxy,
                        'amodal_track_ids': np.asarray(fdat['amo_id'], dtype=np.int64),
                        'visible_crop_bounds': [native_crop_bounds(b.tolist(), (w, h), box_format='xyxy') for b in vis_xyxy],
                    }
                else:
                    sample['targets'] = {
                        'supervision': 'unknown',
                        'visible_boxes_xyxy': np.zeros((0, 4), dtype=np.float32),
                        'visible_track_ids': np.zeros((0,), dtype=np.int64),
                        'amodal_boxes_xyxy': np.zeros((0, 4), dtype=np.float32),
                        'amodal_track_ids': np.zeros((0,), dtype=np.int64),
                        'visible_crop_bounds': [],
                    }
            yield sample


class PersonPathFrames(IterableDataset):
    """Streaming PyTorch IterableDataset over PersonPath22 core clips (split in {'train', 'test'})."""

    def __init__(self, split: str = 'train', *, root: Path = ROOT, catalog: Path = CATALOG, with_targets: bool = True):
        if split not in ('train', 'test'):
            raise ValueError(f'Unknown PersonPath22 split {split}')
        self.root = Path(root)
        self.with_targets = with_targets
        self.clips = list_external_streams('personpath22', root=self.root, catalog=catalog, split=split)

    def __len__(self) -> int:
        return sum(int(c['frames']) for c in self.clips)

    def __iter__(self):
        for clip in _shard_for_worker(self.clips):
            yield from iter_personpath_clip(clip, self.root, with_targets=self.with_targets)


def iter_cityflow_stream(
    stream_meta: dict[str, Any],
    root: Path = ROOT,
    *,
    first: int = 0,
    stop: int | None = None,
    use_publisher_horizon: bool = True,
    with_targets: bool = True,
):
    """Stream CityFlowV2 native RGB frames with calibration, homography, and sparse vehicle boxes."""
    import av

    root = Path(root)
    n_dec = int(stream_meta['frames'])
    n_horizon = min(n_dec, int(stream_meta['publisher_frames'])) if use_publisher_horizon else n_dec
    end = n_horizon if stop is None else int(stop)
    if not 0 <= first <= end <= n_horizon:
        raise ValueError(f'Invalid frame interval [{first},{end}) for {stream_meta["id"]}')
    if first == end:
        return

    w, h = map(int, stream_meta['native_wh'])
    timeline = pq.read_table(root / stream_meta['timeline'], columns=['raw_pts', 'scenario_seconds']).to_pydict()
    pts_list = timeline['raw_pts']
    scen_secs = timeline['scenario_seconds']
    if len(pts_list) != n_dec:
        raise ValueError(f'Timeline mismatch for CityFlowV2 {stream_meta["id"]}')

    by_frame: dict[int, tuple[list[list[float]], list[int]]] = defaultdict(lambda: ([], []))
    if with_targets and stream_meta.get('references'):
        with gzip.open(root / stream_meta['references'], 'rt') as handle:
            for line in handle:
                row = json.loads(line)
                fidx = int(row['display_index'])
                if first <= fidx < end:
                    by_frame[fidx][0].append(row['xywh'])
                    by_frame[fidx][1].append(int(row['vehicle_id']))

    with av.open(str(root / stream_meta['media'])) as container:
        vstream = container.streams.video[0]
        vstream.codec_context.thread_count = 1
        for i, frame in enumerate(container.decode(vstream)):
            if i == end:
                break
            if (frame.width, frame.height) != (w, h) or int(frame.pts) != int(pts_list[i]):
                raise ValueError(f'Decoded media differs from CityFlowV2 index at {stream_meta["id"]} frame {i}')
            if i < first:
                continue
            sample: dict[str, Any] = {
                'dataset': 'cityflowv2',
                'clip_id': stream_meta['id'],
                'split': stream_meta['split'],
                'camera': stream_meta['camera'],
                'scenario': stream_meta['scenario'],
                'display_index': i,
                'raw_pts': int(frame.pts),
                'time_seconds': float(scen_secs[i]),
                'new_clip': i == first,
                'rgb': frame.to_ndarray(format='rgb24'),
                'native_homography': stream_meta['native_homography'],
            }
            if with_targets:
                if stream_meta.get('references') and by_frame.get(i):
                    boxes_xywh, tids = by_frame[i]
                    boxes_xyxy = _xywh_list_to_xyxy(boxes_xywh)
                    sample['targets'] = {
                        'supervision': 'positive_only',
                        'boxes_xyxy': boxes_xyxy,
                        'track_ids': np.asarray(tids, dtype=np.int64),
                    }
                else:
                    sample['targets'] = {
                        'supervision': 'unknown',
                        'boxes_xyxy': np.zeros((0, 4), dtype=np.float32),
                        'track_ids': np.zeros((0,), dtype=np.int64),
                    }
            yield sample


class CityFlowFrames(IterableDataset):
    """Streaming PyTorch IterableDataset over CityFlowV2 streams."""

    def __init__(self, split: str = 'train', *, root: Path = ROOT, catalog: Path = CATALOG, with_targets: bool = True):
        if split not in ('train', 'validation', 'test'):
            raise ValueError(f'Unknown CityFlowV2 split {split}')
        self.root = Path(root)
        self.with_targets = with_targets
        self.streams = list_external_streams('cityflowv2', root=self.root, catalog=catalog, split=split)

    def __len__(self) -> int:
        return sum(int(s['publisher_frames']) for s in self.streams)

    def __iter__(self):
        for s in _shard_for_worker(self.streams):
            yield from iter_cityflow_stream(s, self.root, with_targets=self.with_targets)


def iter_wildtrack_instants(
    wt_meta: dict[str, Any] | None = None,
    root: Path = ROOT,
    *,
    catalog: Path = CATALOG,
    first: int = 0,
    stop: int | None = None,
    with_targets: bool = True,
):
    """Stream synchronized 7-camera WILDTRACK instants chronologically with ground positions."""
    root = Path(root)
    if wt_meta is None:
        wt_meta = list_external_streams('wildtrack', root=root, catalog=catalog)[0]
    inputs_doc = json.loads((root / wt_meta['inputs']).read_text())
    cals = json.loads((root / wt_meta['calibrations']).read_text())['cameras']
    refs = json.loads((root / wt_meta['references']).read_text())['rows'] if with_targets else []

    frames = inputs_doc['source_frames']
    n = len(frames)
    end = n if stop is None else int(stop)
    if not 0 <= first <= end <= n:
        raise ValueError(f'Invalid instant interval [{first},{end}) for WILDTRACK')
    if first == end:
        return

    w, h = map(int, wt_meta['native_wh'])
    base_dir = (root / wt_meta['inputs']).parent
    by_fid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in refs:
        by_fid[int(r['frame_id'])].append(r)

    for idx in range(first, end):
        inst = frames[idx]
        fid = int(inst['frame_id'])
        views = []
        for v in inst['views']:
            with Image.open(base_dir / v['path']) as im:
                rgb = np.asarray(im.convert('RGB'), dtype=np.uint8)
            if rgb.shape != (h, w, 3):
                raise ValueError(f'WILDTRACK image shape {rgb.shape} != {(h, w, 3)}')
            views.append({'view_id': int(v['view_id']), 'rgb': rgb})
        sample: dict[str, Any] = {
            'dataset': 'wildtrack',
            'clip_id': wt_meta['id'],
            'instant_index': idx,
            'frame_id': fid,
            'time_seconds': float(inst['time_ns']) / 1e9,
            'new_clip': idx == first,
            'views': views,
            'calibrations': cals,
        }
        if with_targets:
            rows = by_fid.get(fid, [])
            sample['targets'] = {
                'person_ids': np.asarray([int(r['person_id']) for r in rows], dtype=np.int64),
                'ground_xy_m': np.asarray([r['ground_xy_m'] for r in rows], dtype=np.float64).reshape(-1, 2),
                'boxes_by_view': {
                    int(v['view_id']): [r['boxes_xyxy'][str(v['view_id'])] for r in rows]
                    for v in inst['views']
                },
            }
        yield sample


class WILDTRACKInstants(IterableDataset):
    """Chronological 7-camera IterableDataset over WILDTRACK synchronized instants."""

    def __init__(self, *, root: Path = ROOT, catalog: Path = CATALOG, with_targets: bool = True):
        self.root = Path(root)
        self.catalog = catalog
        self.with_targets = with_targets
        self.meta = list_external_streams('wildtrack', root=self.root, catalog=catalog)[0]

    def __len__(self) -> int:
        return int(self.meta['instants'])

    def __iter__(self):
        # Single-process chronological order keeps all 7 camera views synchronized across instants.
        yield from iter_wildtrack_instants(self.meta, self.root, catalog=self.catalog, with_targets=self.with_targets)


def check_personpath_meva_disjoint(*, root: Path = ROOT, catalog: Path = CATALOG) -> dict[str, Any]:
    """Verify zero parent-recording overlap between prepared PersonPath22 core clips and MEVA splits."""
    root = Path(root)
    meva_ids: set[str] = set()
    for split_file in ('train.json', 'validation.json', 'test.json'):
        p = root / catalog / split_file
        if p.is_file():
            meva_ids.update(c['id'] for c in json.loads(p.read_text())['streams'])

    pp_core = root / 'work/track1_cctv/prepared/personpath22_core'
    overlaps = []
    checked = 0
    if pp_core.is_dir():
        for p in sorted(pp_core.rglob('*.prepared.json')):
            checked += 1
            clip = json.loads(p.read_text())['clip']
            grp = str(clip.get('source_overlap_group') or clip.get('source_locator') or '')
            if any(mid in grp or grp in mid for mid in meva_ids if grp):
                overlaps.append({'uid': clip['uid'], 'split': clip['split'], 'source_group': grp})
    return {
        'meva_total_clips': len(meva_ids),
        'personpath22_core_checked': checked,
        'overlap_count': len(overlaps),
        'overlaps': overlaps,
    }
