"""Verify the CCTV reader against actual decoded media and PyTorch worker sharding."""
import json

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from torch.utils.data import DataLoader

from track1_fmr.cctv_data import CATALOG, MEVAFrames, iter_clip, native_batch, native_crop_bounds


def source_clip(root, name, width, with_labels):
    media = root / (name + '.mkv')
    with av.open(str(media), 'w') as out:
        stream = out.add_stream('ffv1', rate=25)
        stream.width, stream.height, stream.pix_fmt = width, 16, 'bgr0'
        for intensity in [20, 40, 60]:
            frame = av.VideoFrame.from_ndarray(np.full((16,width,3), intensity, np.uint8), format='rgb24')
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    with av.open(str(media)) as inp:
        pts = [f.pts for f in inp.decode(video=0)]
    timeline = root / (name + '.parquet')
    pq.write_table(pa.table({'raw_pts': pts}), timeline)
    positives = None
    if with_labels:
        positives = name + '.labels.parquet'
        pq.write_table(pa.table(dict(display_index=[1, 1], track_id=[5, -1],
                               xyxy=[[1., 2., 3., 4.], [3., 4., 5., 6.]], identity_valid=[True, False])), root / positives)
    return dict(id=name, dataset='meva', split='development', frames=3, native_wh=[width,16],
                nominal_fps=[25,1], media=media.name, timeline=timeline.name, positives=positives)


def test_native_stream_multiworker_targets_and_reset(tmp_path):
    left = source_clip(tmp_path, 'left', 18, True)
    right = source_clip(tmp_path, 'right', 20, False)
    catalog = tmp_path / CATALOG
    catalog.mkdir(parents=True)
    (catalog / 'train.json').write_text(json.dumps(dict(version=1, split='train', streams=[left,right])))
    ds = MEVAFrames(root=tmp_path)
    assert len(ds) == 6
    batches = list(DataLoader(ds, batch_size=2, collate_fn=native_batch, num_workers=2))
    assert sorted(map(len,batches)) == [1,1,2,2]
    samples = {(s['clip_id'], s['display_index']): s for batch in batches for s in batch}
    assert len(samples) == 6
    for clip in [left,right]:
        for i in range(3):
            s = samples[clip['id'], i]
            assert s['new_clip'] == (i == 0) and s['time_seconds'] == pytest.approx(i/25)
            assert s['rgb'].shape == (16, clip['native_wh'][0], 3)
            assert np.all(s['rgb'] == 20*(i+1))
            target = s['targets']
            if i == 1 and clip is left:
                assert target['supervision'] == 'positive_only' and target['boxes_xyxy'].shape == (2,4)
                assert target['track_ids'].tolist() == [5,-1] and target['identity_valid'].tolist() == [True,False]
            else:
                assert target['supervision'] == 'unknown' and target['boxes_xyxy'].shape == (0,4)
    blind = list(iter_clip(dict(left, positives='missing'), tmp_path, first=1, stop=2, with_targets=False))
    assert len(blind) == 1 and blind[0]['new_clip'] and 'targets' not in blind[0]
    (catalog / 'train.json').write_text(json.dumps(dict(version=1, split='train', streams=[dict(left, split='locked_test')])))
    with pytest.raises(ValueError, match='partition'):
        MEVAFrames(root=tmp_path)


def test_source_timeline_disagreement_fails_on_full_read(tmp_path):
    clip = source_clip(tmp_path, 'example', 16, False)
    with pytest.raises(ValueError, match='Invalid frame interval'):
        list(iter_clip(clip, tmp_path, first=3, stop=2))
    table = pq.read_table(tmp_path / clip['timeline'])
    pq.write_table(table.slice(0, 2), tmp_path / clip['timeline'])
    with pytest.raises(ValueError, match='Frame count differs'):
        list(iter_clip(clip, tmp_path))
    with pytest.raises(ValueError, match='Decoded media differs'):
        list(iter_clip(dict(clip, frames=2), tmp_path))
    pq.write_table(pa.table({'raw_pts': [999, 40, 80]}), tmp_path / clip['timeline'])
    with pytest.raises(ValueError, match='Decoded media differs'):
        list(iter_clip(clip, tmp_path))


def test_pixel_crops_preserve_external_reference_extents_and_handle_unavailable_views():
    wh = (12, 8)
    source = [-3.5, 4.2, 9., 5.]
    assert native_crop_bounds(source, wh, box_format='xywh') == (0, 4, 6, 8)
    assert source == [-3.5, 4.2, 9., 5.]
    assert native_crop_bounds([11., 7., 12., 8.], wh, box_format='xyxy') == (11, 7, 12, 8)
    assert native_crop_bounds([13., -2., 17., 9.], wh, box_format='xyxy') is None
    assert native_crop_bounds(None, wh, box_format='xyxy') is None
    with pytest.raises(ValueError, match='positive area'):
        native_crop_bounds([1., 1., 0., 2.], wh, box_format='xywh')
