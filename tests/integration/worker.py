from __future__ import annotations

import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

port, mode, log = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
with log.open("a") as stream:
    stream.write("start\n")
attempt = len(log.read_text().splitlines())
started = time.monotonic()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if attempt == 1 and mode == "hang" and self.path == "/healthz":
            time.sleep(60)
        self.send_response(200)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        pass


if mode == "crash" or (mode == "crash-once" and attempt == 1):
    sys.exit(3)
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
