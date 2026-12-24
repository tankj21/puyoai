"""Serve the dashboard and training metrics on localhost."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from urllib.parse import urlsplit


class DashboardHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        self.path = urlsplit(self.path).path
        if self.path == "/":
            self.path = "/dashboard.html"
        if self.path not in ("/dashboard.html", "/match.html", "/run/match.json", "/run/demo.json") and not re.fullmatch(
            r"/run/(?:[a-z0-9][a-z0-9_-]{0,39}/)?progress\.json", self.path
        ):
            self.send_error(404)
            return None
        return super().send_head()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    handler = partial(DashboardHandler, directory=str(directory))
    with ThreadingHTTPServer(("127.0.0.1", 8765), handler) as server:
        print("http://127.0.0.1:8765/dashboard.html", flush=True)
        server.serve_forever()
