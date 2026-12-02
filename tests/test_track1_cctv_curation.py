import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/exp_track1_fmr/12_curate_cctv.py'
spec = importlib.util.spec_from_file_location('curate_cctv', SCRIPT)
curate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(curate)


def test_release_split_excludes_shared_cameras_and_days():
    rows = []
    for day in range(1,7):
        for camera in range(6):
            name = f'2018-03-0{day}.10-00-00.10-05-00.admin.G{camera}.r13.avi'
            rows.append(dict(key=f'drops-123-r13/{name}', bytes=100))
    pilot = [dict(date='2018-03-01',camera_id='G0',clip_id='pilot',video=dict(path=rows[0]['key']))]
    a = curate.split_inventory(dict(objects=rows),pilot)
    b = curate.split_inventory(dict(objects=rows[::-1]),pilot)
    assert a==b
    assert set(a['counts']) == {'development','validation','locked_test','reserved_cross_cells'}
    for dimension in ['camera','date']:
        groups = [{r[dimension] for r in a['objects'] if r['split']==s} for s in curate.SPLITS]
        assert len(set.union(*groups)) == sum(map(len,groups))
    with pytest.raises(ValueError,match='Duplicate'):
        curate.split_inventory(dict(objects=rows + rows[:1]),pilot)


def test_actorless_meva_marker_retains_nominal_span_without_frame_targets():
    spec = importlib.util.spec_from_file_location('meva_labels', SCRIPT.with_name('12b_index_meva_labels.py'))
    labels = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(labels)
    marker = dict(act2={'empty_37': 1.0}, id2=1, timespan=[{'tsr0': [0, 9000]}])
    actor = {'id1': 7, 'timespan': [{'tsr0': [3, 5]}]}
    activity = dict(act2={'person_walks': 1.0}, id2=2, actors=[actor], timespan=[{'tsr0': [2, 6]}])
    tracks, counts = labels.actor_spans([marker, activity], 8978)
    assert dict(tracks) == {7: [(3, 5, 2)]}
    assert counts == {'actorless_empty_markers': 1, 'empty_markers_past_last_frame': 1}
    assert marker['timespan'] == [{'tsr0': [0, 9000]}]
    with pytest.raises(ValueError, match='frame timespan'):
        labels.actor_spans([dict(activity, timespan=marker['timespan'])], 8978)
    with pytest.raises(ValueError, match='actor list'):
        labels.actor_spans([dict(activity, actors=None)], 8978)
    with pytest.raises(ValueError, match='frame timespan'):
        labels.actor_spans([dict(marker, timespan=[{'tsr0': [8, 2]}])], 8978)
