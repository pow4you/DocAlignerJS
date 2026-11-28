"""Static dev server for the demo and the parity test.

    python tools/serve.py [--port 8765] [--isolate]

--isolate sends COOP/COEP headers so the page is cross-origin isolated,
which onnxruntime-web needs for multi-threaded WebAssembly.
"""
import argparse
import functools
import http.server
import mimetypes
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mimetypes.add_type('text/javascript', '.mjs')
mimetypes.add_type('application/wasm', '.wasm')


class Handler(http.server.SimpleHTTPRequestHandler):
    isolate = False

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        if self.isolate:
            self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
            self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
            self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        super().end_headers()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--isolate', action='store_true')
    args = ap.parse_args()
    Handler.isolate = args.isolate
    handler = functools.partial(Handler, directory=ROOT)
    with http.server.ThreadingHTTPServer(('127.0.0.1', args.port), handler) as srv:
        print(f'Serving {ROOT} on http://localhost:{args.port}/ (isolated={args.isolate})', flush=True)
        srv.serve_forever()


if __name__ == '__main__':
    main()
