"""Serve the web/ app over HTTP for the in-browser peace-sign blur demo.

Usage:
    python serve.py                 # http://localhost:8000
    python serve.py --port 8765

Note: browser camera access (getUserMedia) only works in a "secure context":
localhost or HTTPS. Opening http://localhost:<port> on the same machine works.
To use a remote server, forward the port so it looks local, e.g.:
    ssh -L 8000:localhost:8000 user@server
then open http://localhost:8000 in your browser.
"""

import argparse
import functools
import http.server
import os
import socketserver

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=WEB_DIR
    )
    with socketserver.TCPServer(("", args.port), handler) as httpd:
        print(f"Serving {WEB_DIR} at http://localhost:{args.port} (Ctrl+C to stop)")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
