"""Run an isolated, local model review of a blinded disocclusion event packet."""
import argparse
import base64
import hashlib
import http.client
import json
import time
from pathlib import Path

from pipeline.common import ROOT, atomic_json

STATES = {"visible", "verified_occluded", "verified_departed", "unresolved"}
DEFAULT = ROOT / "work/track1_fmr/disocclusion_events_v1"
REASONING_LEVELS = ("off", "low", "medium", "on")
RUBRIC = """Review this single fixed-camera sequence from pixels alone. Follow the ONE PERSON
nominated by a rectangle in the anchor image. If no unique person can be identified
at the anchor, return unresolved for every checkpoint. Frame numbers refer to display
frames of this clip. Inspect the temporal context. At each requested frame mark
visible if that same person can be localized; verified_occluded only if a visible
occluding surface and continuity/reappearance support the interpretation; verified_departed
only with positive evidence the person left the field of view (for example, visible
crossing of its edge). Leaving the nominated patch is insufficient. Disappearance
behind a structure with an unseen exit is unresolved if presence cannot be established.
When identity, crossing, or visibility is ambiguous use unresolved. Background alone
is insufficient evidence of departure. Give a short concrete visual reason per frame.
Return only a JSON object {"rows":[{"display_index":INTEGER,"state":STRING,"reason":STRING}]}.
Use exactly one row for each requested checkpoint and no other rows."""


def resolve_loaded_instance(model_key: str, instance_arg: str | None) -> str:
    """Return a loaded LM Studio vision instance identifier when one matches unambiguously."""
    if instance_arg:
        return instance_arg
    conn = http.client.HTTPConnection("127.0.0.1", 1234, timeout=30)
    try:
        conn.request("GET", "/api/v1/models")
        resp = conn.getresponse()
        if resp.status != 200:
            return model_key
        models = json.loads(resp.read()).get("models", [])
    except OSError:
        return model_key
    finally:
        conn.close()
    matches = [
        inst["id"]
        for m in models
        if m.get("key") == model_key and m.get("capabilities", {}).get("vision") is True
        for inst in m.get("loaded_instances", [])
    ]
    return matches[0] if len(matches) == 1 else model_key


def extract_json_rows(message: str) -> list[dict]:
    """Parse structured checkpoint rows from raw or fenced JSON model output."""
    cleaned = message.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[len("```json"):].strip()
    elif cleaned.startswith("```"):
        cleaned = cleaned[len("```"):].strip()
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        if start < 0:
            raise ValueError("No JSON object found in model reply")
        obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    if not isinstance(obj, dict) or "rows" not in obj:
        raise ValueError("JSON object missing 'rows' key")
    return obj["rows"]


def review_event(event, media, model_target, reasoning="on", max_output_tokens=12000, temperature=0.0):
    frames = list(map(int, event["decision_frames"]))
    indices = sorted(set(frames) | set(map(int, event["context_frames"])))
    images = [(None, media / "anchor.jpg")] + [
        (i, media / f"f{i}.jpg") for i in indices if i != event["anchor_frame"]
    ]
    trace = hashlib.sha256()
    content = [{"type": "text", "content": RUBRIC + "\nCheckpoint frames: " + str(frames)}]
    for index, image_path in images:
        label = f"Target nomination at frame {event['anchor_frame']}" if index is None else f"Frame {index}"
        data = image_path.read_bytes()
        trace.update(label.encode() + hashlib.sha256(data).digest())
        content.extend([{"type": "text", "content": label}, {
            "type": "image", "data_url": "data:image/jpeg;base64," + base64.b64encode(data).decode(),
        }])
    request = {
        "model": model_target,
        "input": content,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
        "store": False,
    }
    if "qwen" in model_target.lower() or reasoning is not None:
        request["reasoning"] = reasoning
    conn = http.client.HTTPConnection("127.0.0.1", 1234, timeout=1200)
    try:
        conn.request("POST", "/api/v1/chat", json.dumps(request), {"Content-Type": "application/json"})
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"Local model HTTP {response.status}: {body[:500]!r}")
        result = json.loads(body)
    finally:
        conn.close()
    message = "".join(m["content"] for m in result["output"] if m.get("type") == "message")
    rows = extract_json_rows(message)
    if (not isinstance(rows, list) or sorted(row["display_index"] for row in rows) != sorted(frames)
            or any(row["state"] not in STATES or not isinstance(row["reason"], str)
                   or not row["reason"].strip() for row in rows)):
        raise ValueError("Missing checkpoints or invalid review response")
    return {
        "model_instance_id": result.get("model_instance_id"),
        "stats": result.get("stats"),
        "image_sequence_sha256": trace.hexdigest(),
        "response": message,
        "rows": [dict(row, event_id=event["event_id"]) for row in rows],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--model", choices=["qwen/qwen3.8-27b", "google/gemma-4-31b-qat"], default="qwen/qwen3.8-27b")
    parser.add_argument("--instance", default=None, help="Loaded LM Studio instance identifier (auto-resolved if unique)")
    parser.add_argument("--reasoning", choices=REASONING_LEVELS, default="on")
    parser.add_argument("--max-output-tokens", type=int, default=12000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--retry-temperature", type=float, default=0.2)
    parser.add_argument("--start", type=int, default=0, help="Start event index (0-based) for batchwise review")
    parser.add_argument("--limit", type=int, default=None, help="Max events to process starting at --start")
    args = parser.parse_args()
    if args.start < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--start must be >= 0 and --limit must be >= 1")
    model_key = args.model
    model_target = resolve_loaded_instance(model_key, args.instance)
    base = args.root
    packet_path = base / "review/packet.json"
    packet = json.loads(packet_path.read_bytes())
    roster_hash = hashlib.sha256((base / "manifest.json").read_bytes()).hexdigest()
    reviewer = model_key.replace("/", "_")
    rubric_hash = hashlib.sha256(RUBRIC.encode()).hexdigest()
    metadata = {
        "roster_sha256": roster_hash,
        "reviewer": reviewer,
        "model_key": model_key,
        "reasoning": args.reasoning,
        "max_output_tokens": args.max_output_tokens,
        "human_adjudicated": False,
        "proxy_only": True,
        "rubric_version": rubric_hash,
        "blinded": True,
        "packet_sha256": hashlib.sha256(packet_path.read_bytes()).hexdigest(),
    }
    folder = base / "model_reviews" / reviewer
    folder.mkdir(parents=True, exist_ok=True)
    events = packet["events"]
    total = len(events)
    end = total if args.limit is None else min(total, args.start + args.limit)
    for i in range(args.start, end):
        event = events[i]
        path = folder / (event["event_id"] + ".json")
        if path.is_file():
            entry = json.loads(path.read_bytes())
            if entry["metadata"] != metadata:
                raise ValueError(f"Different review inputs for cached event {path}")
            print(f"{reviewer} cached {i + 1}/{total} ({event['event_id']})", flush=True)
            continue
        media = packet_path.parent / "events" / event["event_id"]
        t0 = time.perf_counter()
        for retry in range(2):
            attempt_tokens = args.max_output_tokens if retry == 0 else max(args.max_output_tokens, 16384)
            attempt_temp = args.temperature if retry == 0 else args.retry_temperature
            try:
                entry = dict(
                    review_event(
                        event,
                        media,
                        model_target,
                        reasoning=args.reasoning,
                        max_output_tokens=attempt_tokens,
                        temperature=attempt_temp,
                    ),
                    temperature_used=attempt_temp,
                    max_output_tokens_used=attempt_tokens,
                    metadata=metadata,
                )
                break
            except (ValueError, KeyError, json.JSONDecodeError, http.client.HTTPException, TimeoutError, OSError) as err:
                if retry:
                    raise
                print(
                    f"Retrying {event['event_id']} with max_output_tokens={max(args.max_output_tokens, 16384)} "
                    f"temperature={args.retry_temperature}: {err}",
                    flush=True,
                )
        atomic_json(path, entry)
        dt = time.perf_counter() - t0
        print(f"{reviewer} reviewed {i + 1}/{total} ({event['event_id']}) in {dt:.1f}s", flush=True)

    # Assemble the full aggregate file only when all packet events are reviewed cleanly.
    all_rows = []
    cached_count = 0
    for event in events:
        path = folder / (event["event_id"] + ".json")
        if not path.is_file():
            continue
        entry = json.loads(path.read_bytes())
        if entry["metadata"] != metadata:
            raise ValueError(f"Different review inputs for cached event {path}")
        all_rows.extend(entry["rows"])
        cached_count += 1
    if cached_count == total:
        atomic_json(base / "model_reviews" / (reviewer + ".json"), dict(metadata, rows=all_rows))
        print(f"Wrote aggregate review: {cached_count}/{total} events, {len(all_rows)} rows", flush=True)
    else:
        print(f"Batch finished ({cached_count}/{total} events cached); aggregate deferred until all complete.", flush=True)


if __name__ == "__main__":
    main()
