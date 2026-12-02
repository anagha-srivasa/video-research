"""Inventory the MEVA ground r13 release and acquire three labeled development clips."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, urlencode

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "work/track1_cctv/meva"
BUCKET = "mevadata-public-01"
PREFIX = "drops-123-r13/"
S3 = f"https://{BUCKET}.s3.amazonaws.com"
PROJECT = "https://gitlab.kitware.com/api/v4/projects/4078"
REVISION = "421841a75577b697c314e952e585aecbb1b99e17"
LABELS = "annotation/DIVA-phase-2/MEVA/kitware"
CURL = ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
        "--connect-timeout", "20", "--max-time", "600"]
VIDEO_NAME = re.compile(r"(\d{4}-\d\d-\d\d)\.(\d\d-\d\d-\d\d)\.(\d\d-\d\d-\d\d)\.([\w-]+)\.(G\d+)")
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")
    os.replace(handle.name, path)


def inventory():
    objects = []
    params = {"list-type": "2", "prefix": PREFIX}
    while True:
        page = ET.fromstring(subprocess.check_output(CURL + [S3 + "/?" + urlencode(params)]))
        for row in page.findall(NS + "Contents"):
            objects.append(dict(key=row.findtext(NS + "Key"), bytes=int(row.findtext(NS + "Size")),
                                etag=row.findtext(NS + "ETag").strip('"')))
        if page.findtext(NS + "IsTruncated") == "false":
            break
        token = page.findtext(NS + "NextContinuationToken")
        if not token or token == params.get("continuation-token"):
            raise ValueError("Non-advancing S3 inventory")
        params["continuation-token"] = token
    if not objects or len({o["key"] for o in objects}) != len(objects):
        raise ValueError("Empty or duplicate S3 inventory")
    return dict(bucket=BUCKET, prefix=PREFIX, objects=objects)


def annotation_url(path):
    return f"{PROJECT}/repository/files/{quote(LABELS + '/' + path, safe='')}/raw?ref={REVISION}"


def select(objects, clip_names):
    candidates = []
    for row in objects:
        name = row["key"].rsplit("/", 1)[-1]
        if not name.endswith(".r13.avi"):
            continue
        clip = name[:-8]
        match = VIDEO_NAME.fullmatch(clip)
        if not match or clip not in clip_names or not 12_000_000 <= row["bytes"] <= 90_000_000:
            continue
        date, start, end, scene, camera = match.groups()
        duration = (datetime.strptime(end, "%H-%M-%S") - datetime.strptime(start, "%H-%M-%S")).total_seconds()
        if duration < 270 or duration > 310 or camera == "G639":
            continue
        candidates.append((clip, date, scene, camera, row))
    candidates.sort(key=lambda x: hashlib.sha256(("meva-ground-pilot-v1/" + x[0]).encode()).digest())
    chosen = []
    for c in candidates:
        if all(c[1] != o[1] and c[2] != o[2] and c[3] != o[3] for o in chosen):
            chosen.append(c)
        if len(chosen) == 3:
            return chosen
    raise ValueError("Insufficient labeled, diverse clips in release")


def fetch(url, destination, *, expected_size=None, checksum=None, etag=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or checksum is None or file_hash(destination) != checksum:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            headers = ["--header", f'If-Match: "{etag}"'] if etag else []
            subprocess.run(CURL + headers + ["--output", str(temporary), url], check=True)
            if expected_size is not None and temporary.stat().st_size != expected_size:
                raise ValueError(f"Unexpected size: {destination.name}")
            if temporary.stat().st_size == 0 or (checksum and file_hash(temporary) != checksum):
                raise ValueError(f"Content verification failed: {destination.name}")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return dict(path=str(destination.relative_to(ROOT)), url=url, bytes=destination.stat().st_size,
                sha256=file_hash(destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    inv = inventory()
    atomic_json(RAW / "inventory.json", inv)
    print("Inventory objects:", len(inv["objects"]), flush=True)
    if args.inventory_only:
        return
    label_index = subprocess.check_output(CURL + [annotation_url("list-of-annotated-meva-clips.txt")])
    (RAW / "evaluation_clip_ids.txt").write_bytes(label_index)
    previous_path = RAW / "pilot.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    known = {f["url"]: f["sha256"] for c in previous.get("clips", []) for f in [c["video"], *c["annotations"].values()]}
    selected = select(inv["objects"], set(label_index.decode().splitlines()))
    print("Selected:", [(c[0], c[-1]["bytes"]) for c in selected], flush=True)
    clips = []
    for clip, date, scene, camera, row in selected:
        url = S3 + "/" + quote(row["key"])
        destination = RAW / "media" / (clip + ".r13.avi")
        video = fetch(url, destination, expected_size=row["bytes"], etag=row["etag"], checksum=known.get(url))
        annotations = {}
        for kind in ("geom", "activities", "types"):
            name = f"{clip}.{kind}.yml"
            url = annotation_url(f"{date}/{clip.split('.')[1][:2]}/{name}")
            annotations[kind] = fetch(url, RAW / "annotations" / name, checksum=known.get(url))
        clips.append(dict(clip_id=clip, camera_id=camera, date=date, scene=scene, split="development",
                          video=video, annotations=annotations))
        print("Verified", clip, flush=True)
    atomic_json(previous_path, dict(dataset="MEVA", release="drops-123-r13", site="MUTC",
                                    annotation_revision=REVISION, publisher_annotation_level="evaluation",
                                    license="CC BY 4.0", license_url="https://mevadata.org/resources/MEVA-data-license.txt",
                                    attribution="Kitware Inc. and IARPA", annotation_index_url=annotation_url("list-of-annotated-meva-clips.txt"),
                                    label_index_sha256=hashlib.sha256(label_index).hexdigest(), clips=clips))


if __name__ == "__main__":
    main()
