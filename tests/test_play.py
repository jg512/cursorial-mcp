import http.server
import json
import subprocess
import threading

import numpy as np
import pytest

from cursorial.play import play


PAGE = b"""<!doctype html><button id=a style="position:absolute;left:60px;top:60px;width:120px;height:40px">a</button>
<button id=b style="position:absolute;left:900px;top:500px;width:60px;height:30px">b</button><script>
window.ev=[];for(const k of['mousemove','mousedown','mouseup','click'])addEventListener(k,e=>ev.push([k,performance.now(),e.clientX,e.clientY,e.target.id||'']));
addEventListener('click',()=>fetch('/log',{method:'POST',body:JSON.stringify(ev)}))</script>"""


DEMO = b"""<!doctype html><body style="margin:0;background:#1d2733"><style>*{position:absolute}</style>
<button id=a style="left:80px;top:80px;width:140px;height:50px">a</button>
<input id=s type=range value=20 style="left:400px;top:300px;width:400px;height:20px">
<input id=t style="left:900px;top:90px;width:200px;height:30px"><div id=h style="left:900px;top:560px;width:120px;height:60px;background:#456"></div>
<script>window.ev=[];for(const k of['mousemove','mousedown','mouseup','click','dblclick'])
addEventListener(k,e=>ev.push([k,performance.timeOrigin+performance.now(),e.clientX,e.clientY,e.target.id||'',e.buttons]),true);
setTimeout(()=>{const b=document.createElement('b');b.id='late';b.textContent='x';document.body.append(b)},2500);
setInterval(()=>fetch('/log',{method:'POST',body:JSON.stringify({ev,s:s.value,t:t.value,hov:h.matches(':hover')})}),150)</script>"""


def test_recorded_demo_with_all_steps(tmp_path):
    logs = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.send_header("content-type", "text/html"); self.end_headers(); self.wfile.write(DEMO)

        def do_POST(self):
            logs.append(json.loads(self.rfile.read(int(self.headers["content-length"])))); self.send_response(204); self.end_headers()

        def log_message(self, *a): pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url, out = f"http://127.0.0.1:{srv.server_port}", tmp_path / "demo.mp4"
    try:
        r = play(url, [dict(selector="#a", double=True), dict(selector="#s", drag_to=dict(value=80)), dict(selector="#h", hover=True),
                       dict(wait_for="#late"), dict(selector="#t", type="hello")], seed=5, headless=True, linger=.6, record=out)
        with pytest.raises(FileExistsError):
            play(url, [dict(selector="#a")], headless=True, record=out)
        for bad in (dict(), dict(selector="#a", drag_to=dict(value=5)), dict(x=1, y=1, drag_to=dict(value=1)), dict(selector="#a", double=True, hover=True)):
            with pytest.raises(ValueError):
                play(url, [bad], headless=True, linger=0)
    finally:
        srv.shutdown()
    last = max(logs, key=lambda l: (len(l["ev"]), len(l["t"])))
    ev = last["ev"]
    assert sum(e[0] == "dblclick" for e in ev) == 1 and [e[4] for e in ev if e[0] == "dblclick"] == ["a"]
    assert last["t"] == "hello" and 70 <= float(last["s"]) <= 90 and any(l["hov"] for l in logs)
    k = [i for i, e in enumerate(ev) if e[0] == "mousedown" and e[4] == "s"][0]
    up = next(i for i in range(k, len(ev)) if ev[i][0] == "mouseup")
    assert sum(e[0] == "mousemove" and e[5] == 1 for e in ev[k:up]) >= 10
    # the video: size, length, cursor in the picture, rings at the logged clicks
    v = r["video"]
    assert (v["width"], v["height"]) == (1280, 720) and abs(v["duration_s"] - v["run_s"]) < .5
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, 720, 1280, 3)
    ring = np.array([((g[..., 0].astype(int) - g[..., 2] > 90) & (g[..., 1] > 120)).sum() > 60 for g in f])
    downs = [c["t"] for c in r["clicks"]]
    starts = (np.flatnonzero(np.diff(ring.astype(int)) == 1) + 1) / 60
    assert len(starts) == 4                          # two for the double click, the drag, the text field
    for t in downs:
        assert np.abs(starts - t).min() < .1
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, ring, 0])))[::2]
    assert runs.min() >= 2
    # white rim of the arrow: brighter than anything else that moves; compare with the page without cursor
    page = np.median(f[::20], 0)
    seen = np.mean([(np.abs(g.astype(int) - page).sum(-1) > 150).sum() > 40 for g in f[30::6]])
    assert seen >= .95


def test_real_drag_and_drop(tmp_path):
    """HTML drag and drop: the browser sends dragover instead of mousemove."""
    html = (b"<div id=d draggable=true style='position:absolute;left:100px;top:100px;width:80px;height:80px;background:red'></div>"
            b"<div id=z style='position:absolute;left:700px;top:400px;width:200px;height:200px;background:#8cf'></div><script>"
            b"d.ondragstart=e=>e.dataTransfer.setData('text','1');z.ondragover=e=>e.preventDefault();z.ondrop=e=>{e.preventDefault();fetch('/drop')}</script>")
    hits = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path); self.send_response(200); self.send_header("content-type", "text/html"); self.end_headers(); self.wfile.write(html)

        def log_message(self, *a): pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        play(f"http://127.0.0.1:{srv.server_port}", [dict(selector="#d", drag_to=dict(selector="#z"))], seed=2, headless=True, linger=.4)
    finally:
        srv.shutdown()
    assert hits.count("/drop") == 1


EDGE = b"""<!doctype html><style>*{position:absolute}input{margin:0}.v{top:60px;width:20px;height:300px}</style><body style="margin:0;width:1200px;height:4000px">
<div id=src draggable=true style="left:100px;top:700px;width:80px;height:80px;background:red"></div>
<div class=z id=near style="left:500px;top:1150px;width:200px;height:100px;background:#8cf"></div>
<div class=z id=far style="left:500px;top:2500px;width:200px;height:100px;background:#8cf"></div>
<input id=v1 class=v type=range value=20 style="left:700px;writing-mode:vertical-lr"><input id=v2 class=v type=range value=20 style="left:760px;writing-mode:vertical-lr;direction:rtl">
<input id=h1 type=range value=20 style="left:200px;top:100px;width:300px;direction:rtl"><input id=h2 type=range min=0 max=3000 value=200 style="left:200px;top:160px;width:300px">
<input id=h3 type=range min=10 max=50 step=5 value=10 style="left:200px;top:200px;width:300px"><input id=h4 type=range value=20 style="left:860px;top:250px;width:300px;transform:rotate(90deg)">
<button id=c style="left:200px;top:300px;width:100px;height:40px">c</button><div id=lid style="left:190px;top:290px;width:200px;height:80px;background:#0008"></div><script>
src.ondragstart=e=>e.dataTransfer.setData('text','1');for(const z of document.querySelectorAll('.z')){z.ondragover=e=>e.preventDefault();z.ondrop=e=>{e.preventDefault();fetch('/drop-'+z.id)}}
</script>"""


def test_never_success_without_effect():
    hits = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path); self.send_response(200); self.send_header("content-type", "text/html"); self.end_headers(); self.wfile.write(EDGE)

        def log_message(self, *a): pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    run = lambda *steps, seed=1: play(f"http://127.0.0.1:{srv.server_port}", list(steps), seed=seed, headless=True, linger=.3)["clicks"]
    drag = lambda sel, **to: dict(selector=sel, drag_to=to)
    try:
        run(drag("#src", selector="#near"))                       # below the window, but both fit at once
        assert hits.count("/drop-near") == 1
        with pytest.raises(ValueError, match="both be visible"):
            run(drag("#src", selector="#far"))
        log = run(drag("#v1", value=80), drag("#v2", value=80), drag("#h1", value=80), drag("#h2", value=1234), drag("#h3", value=35))
        for e, want, step in zip(log, (80, 80, 80, 1234, 35), (1, 1, 1, 1, 5)):
            assert abs(e["value"] - want) <= step
        with pytest.raises(ValueError, match="ended at"):
            run(drag("#h4", value=90))                             # turned by CSS: must not pretend
        assert run(drag("#h1", value=20))[0]["value"] == 20         # already there
        with pytest.raises(ValueError, match="covered"):
            run(dict(selector="#c"))
        for bad in (drag("#h1", value=500), dict(x=5000, y=10), drag("#src", x=10, y=9000), dict(type="a", x=5), dict(selector="#c", wait=-1),
                    dict(wait_for="#nope", timeout=.2), dict(x=float("nan"), y=1)):
            with pytest.raises(ValueError):
                run(bad)
    finally:
        srv.shutdown()
    assert "/drop-far" not in hits
