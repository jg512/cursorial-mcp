import contextlib
import http.server
import threading

import pytest

from cursorial.play import is_local, play


def test_local_only():
    for u in ("http://localhost:5177/a", "http://127.0.0.1", "http://[::1]:3", "http://app.localhost"):
        assert is_local(u)
    for u in ("https://example.com", "http://localhost.evil.com", "http://localhost@evil.com", "http://evil.com\\@localhost/", "http://a@localhost", "file:///c:/x", "//localhost"):
        assert not is_local(u)
    with pytest.raises(PermissionError):
        play("https://example.com", [])


@pytest.mark.parametrize("html", [b"<iframe src=/redir width=900 height=600></iframe>",
                                  b"<a href=/redir style='position:absolute;inset:0'>x</a>",
                                  b"<script>setTimeout(()=>location='/redir',300)</script>",
                                  b"<script>setTimeout(()=>location='http://127.0.0.2:PORT/x',300)</script>"])
def test_other_hosts_are_never_reached(html, tmp_path):
    """127.0.0.2 plays the foreign site; it must not get a single request."""
    hits = []

    class Foreign(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path); self.send_response(200); self.end_headers(); self.wfile.write(b"foreign")

        def log_message(self, *a): pass

    f = http.server.ThreadingHTTPServer(("127.0.0.2", 0), Foreign)
    port = f.server_port

    class Local(Foreign):
        def do_GET(self):
            if self.path == "/redir":
                self.send_response(302); self.send_header("location", f"http://127.0.0.2:{port}/x"); self.end_headers(); return
            self.send_response(200); self.send_header("content-type", "text/html"); self.end_headers()
            self.wfile.write(html.replace(b"PORT", str(port).encode()))

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Local)
    for x in (f, s):
        threading.Thread(target=x.serve_forever, daemon=True).start()
    try:
        play(f"http://127.0.0.1:{s.server_port}", [dict(x=300, y=300), dict(x=500, y=200)], seed=1, headless=True, linger=.2)
    except Exception:
        pass
    try:                                         # the same with recording, drag and double click
        play(f"http://127.0.0.1:{s.server_port}", [dict(x=300, y=300, double=True), dict(x=500, y=200, drag_to=dict(x=200, y=300))],
             seed=1, headless=True, linger=.2, record=tmp_path / "x.mp4")
    except Exception:
        pass        # stopping with an error is fine, reaching the other host is not
    with contextlib.suppress(Exception):         # start address that redirects away at once
        play(f"http://127.0.0.1:{s.server_port}/redir", [dict(x=300, y=300)], seed=1, headless=True, linger=.2)
    s.shutdown(); f.shutdown()
    assert hits == []
