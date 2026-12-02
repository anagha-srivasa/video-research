"""Query a blind v4 region stream for the target of manually annotated VISOR hand links."""
import hashlib
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
import pyarrow.parquet as pq

ARCHIVE = Path("reports/track1_fmr/observation_identity_v4")
CANON = Path("canonical/v1")


def manual_rows(video, timestamps):
    select = [("source_kind", "=", "manual_sparse"), ("timestamp_us", "in", timestamps)]
    contacts = pq.read_table(CANON/f"contacts.{video}.parquet", filters=select,
                             columns=["timestamp_us", "contact_uid", "contact_status",
                                      "hand_mask_uid", "target_mask_uid"]).to_pylist()
    fields = ["mask_uid", "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax",
              "annotation_width", "annotation_height"]
    masks = {}
    for m in pq.read_table(CANON/f"masks.{video}.parquet", filters=select, columns=fields).to_pylist():
        box = np.asarray([m[k] for k in fields[1:5]], float)
        if np.isfinite(box).all() and (box[2:] > box[:2]).all():
            masks[m["mask_uid"]] = box / ([m["annotation_width"], m["annotation_height"]] * 2)
    by_time = defaultdict(list)
    for c in contacts:
        by_time[c["timestamp_us"]].append(c)
    return by_time, masks


def iou(boxes, target):
    intersection = np.maximum(np.minimum(boxes[:, 2:], target[2:]) -
                              np.maximum(boxes[:, :2], target[:2]), 0).prod(axis=1)
    union = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) + (target[2:]-target[:2]).prod() - intersection
    return intersection / np.maximum(union, 1e-12)


def rank_boxes(ids, boxes, hand, history):
    # Relative scale in native 1920 x 1080 image space. Every other observed carrier competes.
    scale = np.array([1920, 1080])
    h = boxes[hand]
    gap = np.maximum(np.maximum(h[:2] - boxes[:, 2:], boxes[:, :2] - h[2:]), 0)
    center_delta = (boxes[:, :2]+boxes[:, 2:] - h[:2]-h[2:])/2
    distance = np.linalg.norm(gap * scale, axis=1) + .25 * np.linalg.norm(center_delta * scale, axis=1)
    order = [j for j in np.argsort(distance, kind="stable") if j != hand]
    nearest = order[:3]
    moving = []
    for rank, j in enumerate(nearest):
        pair = [np.linalg.norm((frame[ids[hand]]-frame[ids[j]])*scale)
                for frame in history if ids[hand] in frame and ids[j] in frame]
        if len(pair) >= 3:
            moving.append((float(np.median(pair)), rank, j))
    comparable = bool(nearest and len(moving) == len(nearest))
    choice = min(moving)[2] if comparable else (nearest[0] if nearest else None)
    return order, choice, comparable


def manual_contours(video, by_time, masks):
    # The box and contour controls see identical manually segmented candidates,
    # including other hands. Target identity is used only in the scoring step.
    times = [t for t, rows in by_time.items() if any(c["contact_status"] == "resolved_target" for c in rows)]
    if not times:
        return {}, {}
    fields = ["annotation_frame_uid", "mask_uid", "contours_json", "annotation_width", "annotation_height"]
    filters = [("source_kind", "=", "manual_sparse"), ("timestamp_us", "in", times)]
    frames = defaultdict(dict)
    frame_for = {}
    for m in pq.read_table(CANON/f"masks.{video}.parquet", filters=filters, columns=fields).to_pylist():
        uid = m["mask_uid"]
        if uid not in masks:
            continue
        scale = np.array([480/m["annotation_width"], 270/m["annotation_height"]])
        contour = np.zeros((270, 480), np.uint8)
        for ring in json.loads(m["contours_json"] or "[]"):
            pts = np.rint(np.array(ring["points"])*scale).astype(np.int32)
            if len(pts):
                cv2.polylines(contour, [pts], True, 1, 1)
        points = np.column_stack(contour.nonzero())
        if len(points):
            frame = m["annotation_frame_uid"]
            frames[frame][uid] = (points, cKDTree(points))
            frame_for[uid] = frame
    return frames, frame_for


def mask_control(video, by_time, masks):
    frames, frame_for = manual_contours(video, by_time, masks)
    scores = {}
    for t in by_time:
        for c in by_time[t]:
            hand = c["hand_mask_uid"]
            if c["contact_status"] != "resolved_target" or hand not in frame_for:
                continue
            candidates = frames[frame_for[hand]]
            hand_pts, hand_tree = candidates[hand]
            box = masks[hand]
            ranked = []
            for uid, (pts, tree) in candidates.items():
                if uid == hand:
                    continue
                other = masks[uid]
                gap = np.maximum(np.maximum(box[:2]-other[2:], other[:2]-box[2:]), 0)
                offset = (box[:2]+box[2:]-other[:2]-other[2:])/2
                proximity = np.linalg.norm(gap*[1920,1080]) + .25*np.linalg.norm(offset*[1920,1080])
                first = hand_tree.query(pts)[0]
                second = tree.query(hand_pts)[0]
                shared = min(np.count_nonzero(first<=2), np.count_nonzero(second<=2)) / min(len(pts), len(hand_pts))
                ranked.append((uid, proximity, float(first.min()), shared))
            target = c["target_mask_uid"]
            if ranked:
                by_box = min(ranked, key=lambda x: (x[1], x[0]))[0]
                by_dist = min(ranked, key=lambda x: (x[2], x[1], x[0]))[0]
                by_border = min(ranked, key=lambda x: (-x[3], x[2], x[1], x[0]))[0]
                scores[c["contact_uid"]] = Counter({
                    "manual_ranked": 1,
                    "manual_multicandidate": int(len(ranked)>1),
                    "manual_target_present": int(any(x[0] == target for x in ranked)),
                    "manual_chance_sum": 1/len(ranked) if any(x[0]==target for x in ranked) else 0.,
                    "manual_box_top1": int(by_box == target),
                    "manual_boundary_distance_top1": int(by_dist == target),
                    "manual_boundary_extent_top1": int(by_border == target),
                })
    return scores


def main():
    names = {m["episode_id"]:m["video_id"] for m in
             json.loads(Path("reports/track1_belief/anchor_data.json").read_text())["episodes"]}
    native = json.loads((ARCHIVE/"result.json").read_text())["native"]
    results = {}
    for episode in native:
        tag = episode["episode_id"]
        video = names[tag]
        path = ARCHIVE / f"{tag}.observations.npz"
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == episode["sha256"]
        with np.load(path, allow_pickle=False) as z:
            ts = np.rint(z["values"][:, 0]*1e6).astype(int)
            ids = z["values"][:, 1].astype(int)
            boxes, delta = z["support_boxes"], z["motion_delta"]
            supported = (z["fb_inliers"] >= 3) & (z["evidence"] == "fb_lk") & (z["motion_dt"] > 0)
        times, begin = np.unique(ts, return_index=True)
        assert np.all(ts[1:] >= ts[:-1])
        assert len(times) == episode["frames"]
        manual, masks = manual_rows(video, times.tolist())
        manual_control = mask_control(video, manual, masks)
        history = deque(maxlen=5)
        for t, start, stop in zip(times, begin, [*begin[1:], len(ts)]):
            sl = slice(start, stop)
            active = ids[sl]
            b = boxes[sl]
            history.append(dict(zip(active[supported[sl]], delta[sl][supported[sl]])))
            for c in manual[t]:
                # For duplicate clip coverage take the longer available prefix, by timestamp alone.
                uid = c["contact_uid"]
                prefix = (int(t-times[0]), tag)
                if uid in results and results[uid][0] >= prefix:
                    continue
                row = Counter({c["contact_status"]:1})
                row.update(manual_control.get(uid, {}))
                results[uid] = (prefix, video, row)
                if c["contact_status"] != "resolved_target":
                    continue
                h, obj = masks.get(c["hand_mask_uid"]), masks.get(c["target_mask_uid"])
                if h is None or obj is None:
                    continue
                row["label_boxes_available"] = 1
                hand_iou = iou(b, h)
                hand = hand_iou.argmax()
                if hand_iou[hand] < .5:
                    continue
                row["hand_localized"] = 1
                # Target label is consulted only AFTER ranking, exclusively to score candidates.
                order, pick, comparable = rank_boxes(active, b, hand, history)
                overlap = iou(b, obj)
                if order and overlap[order].max() >= .5:
                    row["target_available_with_hand"] = 1
                if order:
                    row["geometry_top1"] = int(overlap[order[0]] >= .5)
                    row["geometry_top3"] = int(overlap[order[:3]].max() >= .5)
                    row["motion_rerank_top1"] = int(overlap[pick] >= .5)
                    row["motion_comparable"] = int(comparable)
                    row["changed_top1"] = int(pick != order[0])
                    row["gained"] = int(overlap[pick] >= .5 > overlap[order[0]])
                    row["lost"] = int(overlap[order[0]] >= .5 > overlap[pick])
    total = Counter()
    videos = defaultdict(Counter)
    for _, video, row in results.values():
        total.update(row)
        videos[video].update(row)
    print("Unique manual hand annotations", len(results), "across", len(videos), "videos")
    print(json.dumps(total, sort_keys=True))
    for v, r in sorted(videos.items()):
        print(v, r["resolved_target"], r["hand_localized"], r["target_available_with_hand"],
              r["geometry_top1"], r["motion_rerank_top1"], r["manual_box_top1"],
              r["manual_boundary_distance_top1"], r["manual_boundary_extent_top1"])


if __name__ == "__main__":
    main()
