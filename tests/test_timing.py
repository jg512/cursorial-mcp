"""Real-time checks. Run these alone: a busy computer makes them late."""
import http.server
import json
import threading
import time

import numpy as np

from cursorial.core import Mouse
from cursorial.play import play


PAGE = b"""<!doctype html><button id=a style="position:absolute;left:60px;top:60px;width:120px;height:40px">a</button>
<button id=b style="position:absolute;left:900px;top:500px;width:60px;height:30px">b</button><script>
window.ev=[];for(const k of['mousemove','mousedown','mouseup','click'])addEventListener(k,e=>ev.push([k,performance.now(),e.clientX,e.clientY,e.target.id||'']));
addEventListener('click',()=>fetch('/log',{method:'POST',body:JSON.stringify(ev)}))</script>"""


def test_move_latency():
    m = Mouse(seed=0); m.move((0, 0), (9, 90))
    t = []
    for _ in range(60):
        a = time.perf_counter(); m.move((0, 0), (500, 300)); t.append(time.perf_counter() - a)
    assert min(np.median(x) for x in np.split(np.array(t), 4)) < 0.05          # best of 4: other programs may be busy


def test_play_real_browser():
    logs = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.send_header("content-type", "text/html"); self.end_headers(); self.wfile.write(PAGE)

        def do_POST(self):
            logs.append(json.loads(self.rfile.read(int(self.headers["content-length"])))); self.send_response(204); self.end_headers()

        def log_message(self, *a): pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        r = play(f"http://127.0.0.1:{s.server_port}", [dict(selector="#a"), dict(selector="#b")], seed=3, headless=True, linger=.3)
    finally:
        s.shutdown()
    ev = max(logs, key=len)
    assert [e[4] for e in ev if e[0] == "click"] == ["a", "b"]
    assert sum(e[0] == "mousemove" for e in ev) > 30
    for c in r["clicks"]:
        assert abs(c["planned_press_ms"] - c["actual_press_ms"]) < 60
