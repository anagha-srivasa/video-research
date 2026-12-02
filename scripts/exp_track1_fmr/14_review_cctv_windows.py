"""Optional offline QA of selected development windows using a loaded local vision model."""
import argparse
import base64
import hashlib
import http.client
import io
import json
import tempfile
import time
from pathlib import Path

import av
from PIL import Image

from pipeline.common import ROOT, digest

OUT = ROOT / 'reports/track1_fmr/cctv_curation/vlm_qa'
FLAGS = ('low_light', 'blur', 'compression_artifacts', 'obstructed_view',
         'crowding', 'camera_motion', 'illumination_change', 'uncertain')
PROMPT = (
    'Review these time-ordered CCTV images solely for sample quality. '
    'Select only issues visible in the supplied images. Sparse samples can be ambiguous. '
    'Return exactly one JSON object with a "flags" list, for example {"flags": []}. Allowed flags: '
    + ', '.join(FLAGS) + '. Never return {} without the "flags" key; use {"flags": []} when no listed issue is apparent. '
    'Do not identify people, infer activities, or supply trajectories or labels.'
)


def local_api(route, body=None):
    # A direct loopback connection bypasses proxy and redirect handling.
    connection = http.client.HTTPConnection('127.0.0.1', 1234, timeout=300)
    try:
        connection.request('GET' if body is None else 'POST', route,
                           body=None if body is None else json.dumps(body),
                           headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f'Local LM Studio returned HTTP {response.status} for {route}')
        return json.loads(response.read())
    finally:
        connection.close()


def loaded_model(name):
    matched = []
    for model in local_api('/api/v1/models')['models']:
        if model.get('type') != 'llm' or model.get('capabilities', {}).get('vision') is not True:
            continue
        for instance in model.get('loaded_instances', []):
            if name in (model['key'], instance['id']):
                matched.append(dict(key=model['key'], instance=instance['id'],
                                    variant=model.get('selected_variant'),
                                    quantization=model.get('quantization'), config=instance.get('config')))
    if len(matched) != 1:
        raise ValueError('Specify a single already-loaded vision model or instance identifier')
    return matched[0]


def images_for_window(path, start, end):
    if type(start) is not int or type(end) is not int or not 0 <= start <= end:
        raise ValueError('Invalid inclusive display-frame interval')
    anchors = {start, (start + end) // 2, end}
    images = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        for index, frame in enumerate(container.decode(stream)):
            if index in anchors:
                image = frame.to_image().convert('RGB')
                image.thumbnail((512, 512), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                image.save(buffer, 'JPEG', quality=85)
                images.append((index, frame.pts, buffer.getvalue()))
            if index == end:
                break
    if len(images) != len(anchors):
        raise ValueError('Window falls outside the decoded presentation sequence')
    return images


def parse_flags(text):
    cleaned = text.strip()
    if cleaned.startswith('```json'):
        cleaned = cleaned[len('```json'):].strip()
    elif cleaned.startswith('```'):
        cleaned = cleaned[len('```'):].strip()
    if cleaned.endswith('```'):
        cleaned = cleaned[:-3].strip()
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find('{')
        if start < 0:
            raise ValueError('No JSON object found in QA response')
        value, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    if not isinstance(value, dict) or set(value) != {'flags'} or not isinstance(value['flags'], list):
        raise ValueError('Expected exactly one flags list')
    flags = value['flags']
    if any(not isinstance(flag, str) or flag not in FLAGS for flag in flags) or len(set(flags)) != len(flags):
        raise ValueError('Unknown or duplicate QA flag')
    return flags


def review(row, path, source_hash, model_name, prepare_only=False, out=OUT,
           reasoning='on', max_output_tokens=4096):
    images = images_for_window(path, row['first_decode_index'], row['last_decode_index'])
    if (images[0][1], images[-1][1]) != (row['start_pts'], row['end_pts']):
        raise ValueError('Source PTS provenance mismatch at requested display indices')
    record = {key: row[key] for key in ('clip_id','window_index','video_path','first_decode_index','last_decode_index','start_pts','end_pts','split','selection_roles')}
    record.update(source_sha256=source_hash, reviewer_code_sha256=digest(__file__),
                  sampled_images=[dict(display_index=i,raw_pts=t, jpeg_sha256=hashlib.sha256(b).hexdigest()) for i,t,b in images],
                  role='offline_window_qa', human_adjudicated=False, eligible_as_reference=False)
    if prepare_only:
        return dict(status='prepared', **record)
    model = loaded_model(model_name)
    record.update(model=model, prompt=PROMPT, temperature=0, max_output_tokens=max_output_tokens, reasoning=reasoning)
    key = hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()
    cache = out / (key + '.json')
    if cache.is_file():
        previous = json.loads(cache.read_text())
        if previous['input'] != record:
            raise ValueError('Cached review inputs differ')
        parse_flags(json.dumps(previous['qa']))
        return dict(status='cached', cache=cache.name)
    content = [dict(type='text', content=PROMPT)]
    for index, pts, jpeg in images:
        content += [dict(type='text', content=f'Display frame {index}, source PTS {pts}'), dict(type='image',
                    data_url='data:image/jpeg;base64,' + base64.b64encode(jpeg).decode())]
    for retry in range(2):
        temp = 0 if retry == 0 else 0.2
        attempt_tokens = max_output_tokens if retry == 0 else max(max_output_tokens, 8192)
        body = dict(model=model['instance'], input=content, store=False,
                    temperature=temp, max_output_tokens=attempt_tokens, reasoning=reasoning)
        reply = local_api('/api/v1/chat', body)
        if reply.get('model_instance_id') != model['instance']:
            raise ValueError('LM Studio response came from another instance')
        text = ''.join(item['content'] for item in reply['output'] if item['type']=='message')
        try:
            flags = parse_flags(text)
            break
        except (ValueError, json.JSONDecodeError):
            if retry:
                raise
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=out, suffix='.tmp', delete=False) as file:
        json.dump(dict(input=record, qa=dict(flags=flags), stats=reply.get('stats'), temperature_used=temp), file, indent=2, allow_nan=False)
        file.write('\n')
    Path(file.name).replace(cache)
    return dict(status='reviewed', cache=cache.name, flags=flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=OUT.parent/'pilot_windows.json')
    parser.add_argument('--model', help='Exact loaded LM Studio vision model or instance identifier')
    parser.add_argument('--role', action='append', help='Require a matching selection role (repeatable)')
    parser.add_argument('--start', type=int, default=0, help='Start index (0-based) for batchwise QA review')
    parser.add_argument('--limit', type=int, default=4)
    parser.add_argument('--reasoning', choices=('off', 'low', 'medium', 'on'), default='on')
    parser.add_argument('--max-output-tokens', type=int, default=4096)
    parser.add_argument('--prepare-only', action='store_true', help='Decode and hash RGB samples without inference')
    args = parser.parse_args()
    if args.start < 0 or not 1 <= args.limit <= 32 or not (args.prepare_only or args.model):
        parser.error('Use --start >= 0, --limit 1..32, and either --prepare-only or --model INSTANCE')
    manifest = json.loads(args.manifest.read_text())
    rows = manifest['windows']
    selected = [r for r in rows if r['split']=='development' and isinstance(r['selection_roles'], list)
                and r['selection_roles'] and (not args.role or set(r['selection_roles']).intersection(args.role))]
    hashes = {}
    completed = 0
    for row in selected[args.start:args.start + args.limit]:
        source = (ROOT / row['video_path']).resolve()
        if not source.is_relative_to(ROOT):
            raise ValueError('Source path outside project')
        if source not in hashes:
            hashes[source] = digest(source)
        if hashes[source] != row['video_sha256']:
            raise ValueError(f'CCTV media changed since curation: {source}')
        t0 = time.perf_counter()
        result = review(row, source, hashes[source], args.model, args.prepare_only,
                        reasoning=args.reasoning, max_output_tokens=args.max_output_tokens)
        result['elapsed_s'] = round(time.perf_counter() - t0, 1)
        print(json.dumps(result), flush=True)
        completed += 1
    print(json.dumps(dict(eligible=len(selected), start=args.start, processed=completed, prepare_only=args.prepare_only)))


if __name__ == '__main__':
    main()
