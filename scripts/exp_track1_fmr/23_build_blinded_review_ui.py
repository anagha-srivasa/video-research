"""Build (and optionally serve) the Track 1 blinded human event-review bundle and local UI."""
from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from pipeline.common import ROOT, atomic_json
from track1_fmr.cctv_review_pack import build_blinded_event_review_pack, render_blinded_review_ui


def serve_ui(root: Path, port: int) -> None:
    save_dest = root / 'work/track1_fmr/training_ready_v1/human_reviewed_events.json'

    class _Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(root), **kwargs)

        def do_POST(self) -> None:
            if self.path != '/api/save_reviews':
                self.send_error(404)
                return
            length = int(self.headers.get('Content-Length', 0))
            payload = json.loads(self.rfile.read(length).decode('utf-8'))
            atomic_json(save_dest, payload)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'saved': str(save_dest)}).encode('utf-8'))

        def do_GET(self) -> None:
            if self.path == '/':
                self.path = '/work/track1_fmr/cctv_review_ui/index.html'
            super().do_GET()

    srv = ThreadingHTTPServer(('127.0.0.1', port), _Handler)
    print(f'Serving Track 1 Blinded Event Review UI at http://127.0.0.1:{port}/')
    srv.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()

    meta = build_blinded_event_review_pack(root=ROOT)
    html_path = render_blinded_review_ui(root=ROOT)
    print(json.dumps({'review_pack': meta, 'ui_html': str(html_path)}, indent=2))
    if args.serve:
        serve_ui(ROOT, args.port)


if __name__ == '__main__':
    main()
