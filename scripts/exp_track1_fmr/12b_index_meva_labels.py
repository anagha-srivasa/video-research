"""Join MEVA's official activity-scoped boxes to decoded r13 presentation frames."""
import json
from collections import Counter, defaultdict
from fractions import Fraction

import av
import numpy as np
import yaml

from pipeline.common import ROOT, atomic_json, digest

RAW = ROOT / "work/track1_cctv/meva"
REPORT = ROOT / "reports/track1_fmr/cctv_curation/label_coverage.json"


def checked(source):
    path = ROOT / source["path"]
    if path.stat().st_size != source["bytes"] or digest(path) != source["sha256"]:
        raise ValueError(f"Source content changed: {path}")
    return path


def packets(source, kind):
    with checked(source).open() as handle:
        records = yaml.load(handle, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or []
    result = []
    for entry in records:
        if kind in entry:
            result.append(entry[kind])
        elif "meta" not in entry:
            raise ValueError(f"Unexpected {kind} schema")
    return result


def timeline(source):
    pts = []
    with av.open(str(checked(source))) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        wh = (stream.width, stream.height)
        tb = Fraction(stream.time_base)
        rate = Fraction(stream.average_rate)
        for frame in container.decode(stream):
            if (frame.width, frame.height) != wh or (frame.time_base is not None and frame.time_base != tb):
                raise ValueError("Unsupported r13 timeline or dimensions")
            pts.append(frame.pts)
    if not pts:
        raise ValueError("No r13 presentation frames")
    return pts, tb, rate, wh


def activity_spans(record, frame_count=None):
    spans = [item["tsr0"] for item in record["timespan"] if "tsr0" in item]
    if not spans or any(type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi
                        or (frame_count is not None and hi >= frame_count) for lo, hi in spans):
        raise ValueError(f"Invalid KPF frame timespan: {spans}")
    return spans


def actor_spans(activities, frame_count):
    by_track = defaultdict(list)
    counts = Counter()
    for activity in activities:
        actors = activity.get("actors")
        if set(activity.get("act2", {})) == {"empty_37"} and actors in (None, []):
            # This release marker has a nominal span and supplies no indexed geometry.
            spans = activity_spans(activity)
            counts["actorless_empty_markers"] += 1
            counts["empty_markers_past_last_frame"] += int(any(hi >= frame_count for _, hi in spans))
            continue
        activity_spans(activity, frame_count)
        if not isinstance(actors, list):
            raise ValueError(f"Missing actor list for KPF activity {activity['id2']}")
        for actor in actors:
            for start, end in activity_spans(actor, frame_count):
                by_track[actor["id1"]].append((start, end, activity["id2"]))
    return by_track, counts


def analyze(clip):
    pts, tb, rate, (w,h) = timeline(clip["video"])
    sources = clip["annotations"]
    geom = packets(sources["geom"], "geom")
    types = packets(sources["types"], "types")
    activities = packets(sources["activities"], "act")
    type_map = {r["id1"]:r["cset3"] for r in types}
    act_map = {r["id2"]:r for r in activities}
    if len(type_map)!=len(types) or len(act_map)!=len(activities):
        raise ValueError("Ambiguous KPF IDs")
    by_track, counts = actor_spans(activities, len(pts))

    frame_ids = np.arange(len(pts))*rate.denominator//(10*rate.numerator)
    windows = {}
    for ix in np.unique(frame_ids):
        indices = np.flatnonzero(frame_ids==ix)
        windows[int(ix)] = dict(window_index=int(ix), first_decode_index=int(indices[0]), last_decode_index=int(indices[-1]),
                                first_raw_pts=pts[indices[0]], last_raw_pts=pts[indices[-1]],
                                frames=len(indices), frames_with_boxes=set(), track_ids=set(), activity_ids=set(),
                                boxes=0,keyframe_boxes=0)
    ids = set()
    track_frames = set()
    positions = set()
    records = []
    scale_counts = {width:Counter(keyframe_boxes=0, short_side_lt4=0, short_side_lt8=0) for width in (320,640,960)}
    for r in geom:
        frame, track, det = r["ts0"], r["id1"], r["id0"]
        if not isinstance(frame,int) or not 0<=frame<len(pts):
            raise ValueError(f"Frame outside decoded range: {frame}")
        if det in ids or (track,frame) in track_frames:
            raise ValueError("Duplicate detection ID or track/frame")
        ids.add(det)
        track_frames.add((track,frame))
        xyxy = tuple(map(float,r["g0"].split()))
        if len(xyxy)!=4 or not np.all(np.isfinite(xyxy)):
            raise ValueError("Invalid g0")
        x1,y1,x2,y2 = xyxy
        if x2<=x1 or y2<=y1:
            raise ValueError(f"Empty or inverted g0: {xyxy}")
        in_bounds = 0<=x1<x2<=w and 0<=y1<y2<=h
        kf = r.get("keyframe")
        if kf is not None and not isinstance(kf,bool):
            raise ValueError("Unexpected keyframe flag")
        counts["out_of_bounds_boxes"] += int(not in_bounds)
        counts["missing_keyframe_flag"] += int(kf is None)
        counts["non_keyframe_boxes"] += int(kf is False)
        counts["duplicate_position_records"] += int((frame,xyxy) in positions)
        positions.add((frame,xyxy))
        if kf and in_bounds:
            for width, counter in scale_counts.items():
                sw = min(width,w)
                sh = max(1,round(h*sw/w))
                short = min((x2-x1)*sw/w,(y2-y1)*sh/h)
                counter["keyframe_boxes"]+=1
                counter["short_side_lt4"]+=int(short<4)
                counter["short_side_lt8"]+=int(short<8)
        acts = sorted({a for start,end,a in by_track[track] if start<=frame<=end})
        ix = int(frame_ids[frame])
        win = windows[ix]
        win["frames_with_boxes"].add(frame)
        win["track_ids"].add(track)
        win["activity_ids"].update(acts)
        win["boxes"]+=1
        win["keyframe_boxes"]+=int(kf is True)
        records.append([det,track,frame,pts[frame],*xyxy,kf,in_bounds,acts])
    joined = dict(clip_id=clip["clip_id"], time_base=[tb.numerator,tb.denominator], nominal_fps=[rate.numerator,rate.denominator], width=w, height=h,
                  columns=["id0","id1","ts0","pts","x1","y1","x2","y2","keyframe","inside_image","id2s"],
                  types=type_map, activities=activities, rows=records)
    for win in windows.values():
        win["frames_with_boxes"]=len(win["frames_with_boxes"])
        win["track_ids"]=sorted(win["track_ids"])
        win["unique_tracks"]=len(win["track_ids"])
        win["activity_ids"]=sorted(win["activity_ids"])
    geom_ids={t for t,_ in track_frames}
    summary = dict(clip_id=clip["clip_id"], frames=len(pts), native_wh=[w,h], nominal_fps=[rate.numerator,rate.denominator], time_base=[tb.numerator,tb.denominator],
                   null_raw_pts=sum(p is None for p in pts),
                   backward_raw_pts_transitions=sum(a is not None and b is not None and b<a for a,b in zip(pts,pts[1:])),
                   video_sha256=clip["video"]["sha256"], annotation_sha256={k:s["sha256"] for k,s in sources.items()},
                   boxes=len(geom), keyframe_boxes=sum(win["keyframe_boxes"] for win in windows.values()),
                   frames_with_boxes=sum(win["frames_with_boxes"] for win in windows.values()), unique_tracks=len(geom_ids),
                   types_by_track=dict(Counter(name for cat in type_map.values() for name in cat)),
                   activities=len(activities), geom_ids_without_types=sorted(geom_ids-set(type_map)),
                   referenced_actor_ids_without_geom=sorted(set(by_track)-geom_ids), box_size_by_work_width=scale_counts,
                   **counts,windows=list(windows.values()))
    return joined, summary


def main():
    import gzip
    import os
    import tempfile

    pilot=RAW/"pilot.json"
    source=json.loads(pilot.read_text())
    joined_path=RAW/"pilot_kpf_rows.jsonl.gz"
    summaries=[]
    with tempfile.NamedTemporaryFile(dir=RAW,delete=False) as handle:
        tmp=handle.name
    try:
        with open(tmp,"wb") as handle, gzip.GzipFile(filename="",mode="wb",fileobj=handle,mtime=0) as gz:
            for clip in source["clips"]:
                joined,summary=analyze(clip)
                gz.write((json.dumps(joined,separators=(",",":"),allow_nan=False)+"\n").encode())
                summaries.append(summary)
                print(clip["camera_id"],summary["frames"],summary["boxes"],summary["keyframe_boxes"],flush=True)
        os.replace(tmp,joined_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    totals={k:sum(c[k] for c in summaries) for k in ("frames","frames_with_boxes","boxes","keyframe_boxes",
             "non_keyframe_boxes","unique_tracks","activities","duplicate_position_records","out_of_bounds_boxes")}
    sizes={width:{k:sum(c["box_size_by_work_width"][width][k] for c in summaries) for k in
                  ("keyframe_boxes","short_side_lt4","short_side_lt8")} for width in (320,640,960)}
    atomic_json(REPORT,dict(pilot_sha256=digest(pilot),annotation_revision=source["annotation_revision"],
                            timeline="ts0 mapped to zero-based sequential decoder output; raw nullable PTS are preserved, 10-second windows use nominal FPS and ordinal",
                            scope="Activity-linked geometries. Missing records have unknown object coverage. Track IDs are clip-local. Non-keyframe boxes carry the publisher's interpolation flag.",
                            resolution="Native continuous corner differences times the aspect-preserving working-grid scale; only in-bounds keyframe boxes are counted.",
                            sidecar=str(joined_path.relative_to(ROOT)),sidecar_sha256=digest(joined_path),
                            totals=totals,box_size_by_work_width=sizes,clips=summaries))


if __name__=="__main__":
    main()
