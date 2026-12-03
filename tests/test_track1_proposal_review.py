import json
from pathlib import Path

import pytest

from pipeline.common import ROOT, digest
from track1_fmr.proposal_review import ARMS, _matches, review_template, score_reviews

BOX = [1, 2, 10, 12]
OTHER = [20, 20, 30, 30]


def write(path, record):
    path.write_text(json.dumps(record))
    return path


@pytest.fixture
def run(tmp_path):
    target = tmp_path / "proposal_compare"
    target.mkdir()
    stop = 62
    clip = dict(
        clip_id="a",
        camera="G1",
        stop=stop,
        start=0,
        native_wh=[48, 48],
        nominal_fps=[30, 1],
    )
    frames = target / "frames.jsonl"
    with frames.open("w") as output:
        for t in range(stop):
            arms = {arm: dict(boxes_xyxy=[], births=[]) for arm in ARMS}
            for start, box in [(31, BOX), (32, OTHER), (50, OTHER)]:
                if t == start:
                    arms["transport"]["boxes_xyxy"].append(box)
                    arms["transport"]["births"].append(
                        dict(id=str(start), box_xyxy=box)
                    )
            output.write(
                json.dumps(
                    dict(
                        clip_id="a",
                        camera="G1",
                        native_wh=[48, 48],
                        frame_index=t,
                        nominal_fps=[30, 1],
                        arms=arms,
                    )
                )
                + "\n"
            )
    paths = [
        Path("src/track1_fmr") / name
        for name in ("proposal_review.py", "cctv_scorer.py", "discovery_replay.py")
    ]
    plan = write(
        tmp_path / "protocol.json",
        dict(
            tag="test",
            clips=[dict(id="a", camera="G1", stop=stop)],
            sources={str(p): digest(ROOT / p) for p in paths},
        ),
    )
    receipt = dict(
        frames_sha256=digest(frames),
        tag="test",
        protocol_sha256=digest(plan),
        clips=[clip],
    )
    write(target / "receipt.json", receipt)
    rr = []
    for name in ["r1", "r2"]:
        review = review_template(receipt) | dict(
            source="human", reviewer=name, blinded=True
        )
        # The declaration on frame 31 belongs to a guard entrant. The late
        # declaration on frame 50 recovers the second scored entrant at delay 4.
        review["windows"]["a"].update(
            status="exhaustive",
            entrances=[
                dict(entry_index=t, visible_boxes=[box] * 16)
                for t, box in ((28, BOX), (34, BOX), (46, OTHER))
            ],
        )
        rr.append(write(tmp_path / (name + ".json"), review))
    return target, rr


def test_guard_matching_and_exposure(run):
    target, reviews = run
    result = score_reviews(target, reviews)
    score = result["pooled"]["transport"]
    assert result["status"] == "complete"
    assert score["entrances"] == 2 and score["hits"] == score["proposed"] == 1
    assert score["declarations"] == 2 and score["false_births"] == 1
    assert score["false_births_per_hour"] == pytest.approx(30 * 3600 / 17)
    assert score["median_delay_seconds"] == 4 / 30
    assert result["pooled"]["mog2"]["missed"] == 2


def test_disagreement_and_missing_evidence_abstain(run, tmp_path):
    target, reviews = run
    second = json.loads(reviews[1].read_text())
    second["windows"]["a"]["entrances"].pop()
    write(reviews[1], second)
    result = score_reviews(target, reviews)
    assert (
        result["status"] == "unscored"
        and result["pooled"]["transport"]["false_births_per_hour"] is None
    )
    assert result["excluded_windows"]["a"]["reported_entrances"] == [3, 2]
    adjudication = second | dict(
        reviewer="reconciler", review_sha256=[digest(r) for r in reviews]
    )
    assert (
        score_reviews(target, reviews, write(tmp_path / "agreed", adjudication))[
            "status"
        ]
        == "complete"
    )
    second["source"] = "vlm_proxy"
    write(reviews[1], second)
    with pytest.raises(ValueError, match="human"):
        score_reviews(target, reviews)


def test_scheduled_inventory_independence_and_integrity(run):
    target, reviews = run
    with pytest.raises(ValueError, match="distinct"):
        score_reviews(target, [reviews[0], reviews[0]])
    saved = reviews[1].read_bytes()
    review = json.loads(saved)
    review["windows"].clear()
    write(reviews[1], review)
    with pytest.raises(ValueError, match="Every scheduled"):
        score_reviews(target, reviews)
    reviews[1].write_bytes(saved)
    (target / "frames.jsonl").write_text("")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        score_reviews(target, reviews)


def test_one_to_one_earliest_eligible_and_duplicate_calls():
    refs = [
        dict(entry_index=1, visible_boxes=[BOX, BOX]),
        dict(entry_index=1, visible_boxes=[OTHER, OTHER]),
    ]
    calls = [(0, BOX), (1, BOX), (2, BOX), (2, OTHER)]
    assert _matches(calls, refs) == {0: 1, 1: 3}
