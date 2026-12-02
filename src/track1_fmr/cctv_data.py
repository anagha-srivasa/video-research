"""Streaming native RGB and sparse MEVA positives. Ambiguous box identities use -1."""
from collections import defaultdict
import json
from math import ceil, floor, isfinite
from operator import index
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import IterableDataset, get_worker_info

ROOT = Path(__file__).resolve().parents[2]
CATALOG = Path('work/track1_cctv/prepared/catalog')
PARTITIONS = {'train': 'development', 'validation': 'validation', 'test': 'locked_test'}


def native_batch(samples):
    """Keep each native image and its variable number of positives together."""
    return samples


def native_crop_bounds(box, native_wh, *, box_format):
    """Return integer XYXY bounds for a half-open pixel crop, or None if no pixels intersect."""
    if box_format not in ('xyxy', 'xywh'):
        raise ValueError('Use xyxy or xywh for native box coordinates')
    width, height = map(index, native_wh)
    if width <= 0 or height <= 0:
        raise ValueError('Native width and height must be positive')
    if box is None:
        return None
    left, top, right, bottom = box
    if box_format == 'xywh':
        right, bottom = left + right, top + bottom
    if not all(map(isfinite, (left, top, right, bottom))) or right <= left or bottom <= top:
        raise ValueError('Expected a finite box with positive area')
    x0, y0 = max(0, floor(left)), max(0, floor(top))
    x1, y1 = min(width, ceil(right)), min(height, ceil(bottom))
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def iter_clip(clip, root=ROOT, *, first=0, stop=None, with_targets=True):
    """Stream display ordinals [first, stop). Each call starts a fresh source decode."""
    # Import in the decoder worker so the OpenCV model process can use its own FFmpeg.
    import av
    root = Path(root)
    n = clip['frames']
    end = n if stop is None else stop
    if not 0 <= first <= end <= n:
        raise ValueError(f'Invalid frame interval [{first},{end}) for {clip["id"]}')
    if first == end:
        return
    rate_num, rate_den = clip['nominal_fps']
    if rate_num <= 0 or rate_den <= 0:
        raise ValueError('Invalid release cadence')
    timeline = pq.read_table(root / clip['timeline'], columns=['raw_pts']).column(0).to_pylist()
    if len(timeline) != n:
        raise ValueError(f'Frame count differs from manifest for {clip["id"]}')
    by_frame = defaultdict(list)
    if with_targets and clip['positives'] is not None:
        positives = pq.read_table(root / clip['positives']).to_pylist()
        for row in positives:
            i = row['display_index']
            if first <= i < end:
                by_frame[i].append(row)
    count = 0
    with av.open(str(root / clip['media'])) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        for i, frame in enumerate(container.decode(stream)):
            if i == end and end < n:
                break
            if i >= n or (frame.width, frame.height) != tuple(clip['native_wh']) or frame.pts != timeline[i]:
                raise ValueError(f'Decoded media differs from the index at {clip["id"]} frame {i}')
            if i < first:
                continue
            sample = dict(clip_id=clip['id'], display_index=i, raw_pts=frame.pts,
                          time_seconds=i*rate_den/rate_num, new_clip=(i == first),
                          rgb=frame.to_ndarray(format='rgb24'))
            if with_targets:
                rows = by_frame.get(i, ())
                sample['targets'] = dict(
                    boxes_xyxy=np.array([r['xyxy'] for r in rows],dtype=np.float32).reshape(-1,4),
                    track_ids=np.array([r['track_id'] for r in rows],dtype=np.int64),
                    identity_valid=np.array([r['identity_valid'] for r in rows],dtype=bool),
                    supervision='positive_only' if rows else 'unknown',
                )
            count += 1
            yield sample
    if count != end-first:
        raise ValueError(f'Decoder stopped early at {clip["id"]}: {count} of {end-first} frames')


class MEVAFrames(IterableDataset):
    """Each worker owns whole clips. Use native_batch and reset tracker state by clip_id."""
    def __init__(self, split='train', *, root=ROOT, catalog=CATALOG, with_targets=True):
        if split not in PARTITIONS:
            raise ValueError(f'Unknown MEVA partition {split}')
        self.root = Path(root)
        with (self.root / catalog / (split+'.json')).open() as f:
            manifest = json.load(f)
        self.clips = manifest['streams']
        self.with_targets = with_targets
        if (manifest['version'] != 1 or manifest['split'] != split or not self.clips
                or len({c['id'] for c in self.clips}) != len(self.clips)):
            raise ValueError('Invalid CCTV split manifest')
        for clip in self.clips:
            if clip['dataset'] != 'meva' or clip['split'] != PARTITIONS[split]:
                raise ValueError('Unexpected dataset or partition in MEVA manifest')

    def __len__(self):
        return sum(c['frames'] for c in self.clips)

    def __iter__(self):
        info = get_worker_info()
        clips = self.clips if info is None else self.clips[info.id::info.num_workers]
        for clip in clips:
            yield from iter_clip(clip, self.root, with_targets=self.with_targets)
