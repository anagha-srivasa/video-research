"""Exact-PTS, single-frame intervention on native v4 windows; never injected into tracking."""
import hashlib
import json
import struct
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path


def decode(video, pts):
    # PyAV is kept in a separate process from Torch/OpenCV as in the native benchmark.
    import av
    if not video.startswith("P") or not video.replace("_", "").isalnum():
        raise ValueError("Unexpected video identifier")
    with av.open(str(Path("dataset/videos") / f"{video}.MP4")) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        for p in pts:
            container.seek(p, stream=stream, backward=True)
            for frame in container.decode(stream):
                if frame.pts == p:
                    if (frame.width, frame.height) != (1920, 1080):
                        raise ValueError("Unexpected native dimensions")
                    sys.stdout.buffer.write(struct.pack("<q", p))
                    sys.stdout.buffer.write(frame.to_ndarray(format="rgb24").tobytes())
                    break
                if frame.pts is not None and frame.pts > p:
                    raise ValueError(f"Absent PTS {p}")
            else:
                raise EOFError(f"Absent PTS {p}")


def verified_frames(video, records):
    import numpy as np
    pts = [r["pts_raw"] for r in records]
    command = [sys.executable, "-B", __file__, "--decode", video, json.dumps(pts)]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as child:
        try:
            for r in records:
                header = child.stdout.read(8)
                if len(header) != 8 or struct.unpack("<q", header)[0] != r["pts_raw"]:
                    raise ValueError("Native PTS mismatch")
                data = child.stdout.read(1920*1080*3)
                if len(data) != 1920*1080*3:
                    raise EOFError("Truncated RGB")
                yield r["timestamp_us"], np.frombuffer(data, np.uint8).reshape(1080, 1920, 3)
            if child.wait():
                raise RuntimeError("Decoder failed")
        finally:
            if child.poll() is None:
                child.terminate()


def main():
    import cv2
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    from track1_fmr.keyframe_identity import KeyframeDetector

    import hand_object as links

    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    protocol = json.loads((links.ARCHIVE/"protocol.json").read_text())
    detector = KeyframeDetector(revision="v4")
    with detector.checkpoint.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == protocol["checkpoint_hashes"]["work/yoloe-26s-seg-pf.pt"]
    detector.warmup()
    names = {e["episode_id"]: e["video_id"] for e in
             json.loads(Path("reports/track1_belief/anchor_data.json").read_text())["episodes"]}
    times = defaultdict(set)
    for row in json.loads((links.ARCHIVE/"result.json").read_text())["native"]:
        epi = row["episode_id"]
        with np.load(links.ARCHIVE/f"{epi}.observations.npz", allow_pickle=False) as z:
            ts = np.unique(np.rint(z["values"][:, 0]*1e6).astype(int))
        assert len(ts) == row["frames"]
        times[names[epi]].update(ts.tolist())
    out = Counter()
    for video, timestamps in sorted(times.items()):
        manual, masks = links.manual_rows(video, sorted(timestamps))
        ref_frames, ref_frame_id = links.manual_contours(video, manual, masks)
        positive = {t: [c for c in rows if c["contact_status"]=="resolved_target"] for t, rows in manual.items()}
        wanted = sorted(t for t, rows in positive.items() if rows)
        if not wanted:
            continue
        ledger = pq.read_table("dataset/context_v3/frames.parquet", columns=["timestamp_us","pts_raw"],
                               filters=[("video_id","=",video),("timestamp_us","in",wanted)]).to_pylist()
        ledger.sort(key=lambda r:r["timestamp_us"])
        assert [r["timestamp_us"] for r in ledger] == wanted
        tally = Counter()
        for t, rgb in verified_frames(video, ledger):
            # No annotation, role, or contact target enters detection.
            obs = [o for o in detector(rgb) if o.mask is not None]
            boxes = np.array([o.box for o in obs]).reshape(-1, 4)
            pts, trees = [], []
            for o in obs:
                m = cv2.resize(o.mask.astype(np.uint8), (480,270), interpolation=cv2.INTER_NEAREST)
                contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
                points = np.unique(np.concatenate(contours, axis=0).reshape(-1,2), axis=0)
                pts.append(points)
                trees.append(cKDTree(points))
            tally["frames"] += 1
            for c in positive[t]:
                tally["links"] += 1
                if len(obs) < 1:
                    continue
                hand_iou = links.iou(boxes, masks[c["hand_mask_uid"]])
                h = int(hand_iou.argmax())
                if hand_iou[h] < .5:
                    continue
                tally["hand_available"] += 1
                if len(obs) < 2:
                    continue
                order, _, _ = links.rank_boxes(np.arange(len(obs)), boxes, h, [])
                ranks = []
                for rank, j in enumerate(order):
                    a = trees[h].query(pts[j])[0]
                    b = trees[j].query(pts[h])[0]
                    shared = min(np.count_nonzero(a<=2), np.count_nonzero(b<=2)) / min(len(a),len(b))
                    ranks.append((j, float(a.min()), shared, rank))
                assignments = {"box":order[0],
                               "boundary_distance":min(ranks, key=lambda x:(x[1],x[3]))[0],
                               "boundary_extent":min(ranks, key=lambda x:(-x[2],x[1],x[3]))[0]}
                # A region sharing most of its visible support with the hand is a
                # weaker candidate for a distinct object. Demote it only in this role.
                # Both geometry variants use the same half-of-smaller-area criterion.
                box_area = (boxes[:,2:]-boxes[:,:2]).prod(axis=1)
                intersect = np.maximum(np.minimum(boxes[:,2:], boxes[h,2:]) -
                                       np.maximum(boxes[:,:2], boxes[h,:2]), 0).prod(axis=1)
                box_fraction = intersect / np.maximum(1e-12, np.minimum(box_area[h], box_area))
                hand_mask = obs[h].mask
                mask_fraction = [np.count_nonzero(hand_mask & o.mask) /
                                 min(np.count_nonzero(hand_mask), np.count_nonzero(o.mask)) for o in obs]
                for key, fraction in [("box_overlap_gate", box_fraction), ("mask_overlap_gate", mask_fraction)]:
                    assignments[key] = min(ranks, key=lambda x:(fraction[x[0]]>.5, x[1], x[3]))[0]
                assignments["confidence_only"] = max(order, key=lambda j:obs[j].confidence)
                target = links.iou(boxes, masks[c["target_mask_uid"]])
                tally["pair_available"] += int(np.max(target[order]) >= .5)
                for method, pick in assignments.items():
                    tally[method] += int(target[pick] >= .5)
                # Match the remaining boxes to distinct annotated instances, maximizing
                # the number above IoU .5 before maximizing overlap. Every scorer sees
                # the same matched candidates; the target UID only scores the ranking.
                hand_uid = c["hand_mask_uid"]
                if hand_uid not in ref_frame_id:
                    continue
                manual_shapes = ref_frames[ref_frame_id[hand_uid]]
                m_ids = sorted(uid for uid in manual_shapes if uid != hand_uid)
                if not m_ids:
                    continue
                pair_iou = np.array([links.iou(boxes[order], masks[uid]) for uid in m_ids])
                bonus = min(pair_iou.shape)+1
                valid = pair_iou >= .5
                ri, ci = linear_sum_assignment(-np.where(valid, bonus+pair_iou, 0))
                paired = {m_ids[i]:order[j] for i,j in zip(ri,ci) if valid[i,j]}
                target_uid = c["target_mask_uid"]
                if target_uid not in paired:
                    continue
                gt = paired[target_uid]
                inv = {j:uid for uid,j in paired.items()}
                pred_dist = {j:d for j,d,_,_ in ranks}
                pred_order = [j for j in order if j in inv]
                # Same tie break as the full-pool predicted comparison.
                pred_border = min(pred_order, key=lambda j:(pred_dist[j],order.index(j)))
                ref_boxes = np.array([masks[hand_uid]]+[masks[inv[j]] for j in pred_order])
                ref_order, _, _ = links.rank_boxes(np.arange(len(ref_boxes)), ref_boxes, 0, [])
                ref_candidates = [pred_order[k-1] for k in ref_order]
                htree = manual_shapes[hand_uid][1]
                ref_near = {j:float(htree.query(manual_shapes[inv[j]][0])[0].min()) for j in ref_candidates}
                ref_border = min(ref_candidates, key=lambda j:(ref_near[j],ref_candidates.index(j)))
                for suffix in (["", "_competitive"] if len(paired)>1 else [""]):
                    tally["matched_links"+suffix] += 1
                    tally["matched_chance_sum"+suffix] += 1/len(paired)
                    for key, chosen in [("raw_same_target", assignments["boundary_distance"]),
                                        ("matched_pred_box", pred_order[0]), ("matched_pred_border", pred_border),
                                        ("matched_manual_box", ref_candidates[0]), ("matched_manual_border", ref_border)]:
                        tally[key+suffix] += int(chosen==gt)
        print(video, dict(tally), flush=True)
        out.update(tally)
    print("Total", dict(out), flush=True)


if __name__ == "__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--decode":
        decode(sys.argv[2], json.loads(sys.argv[3]))
    else:
        main()
