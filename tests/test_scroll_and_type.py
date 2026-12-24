import contextlib
import http.server
import json
import threading

import pytest

from cursorial.play import play

PAGE = """<!doctype html><meta charset=utf8><title>long</title><style>body{margin:0;height:5000px}button,input,#list{position:absolute;left:200px}</style>
<button id=top style="top:100px">Top</button><input id=name style="top:200px" aria-label="Your name">
<div id=list style="top:320px;width:400px;height:200px;overflow:auto"><div style="height:2000px">list</div></div>
<button id=low style="top:3000px">Low</button><button id=hidden style="top:50px;display:none">no</button>
<script>const L=[];for(const n of ['wheel','scroll','keydown','keyup','click','input'])addEventListener(n,e=>L.push([n,performance.now(),
n=='wheel'?e.deltaY:n=='scroll'?scrollY:n=='click'?e.target.id:n=='input'?e.target.value:e.key]),true);
setInterval(()=>fetch('/log',{method:'POST',body:JSON.stringify([L,scrollY,list.scrollTop])}),100)</script>""".encode()


@contextlib.contextmanager
def site():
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
        yield f"http://127.0.0.1:{s.server_port}", logs
    finally:
        s.shutdown()


def test_scrolls_to_a_far_button_and_clicks_it():
    with site() as (url, logs):
        r = play(url, [{"selector": "#low"}, {"scroll": -400}], seed=2, headless=True, linger=.4)
    ev, y, inner = max(logs, key=lambda x: len(x[0]))
    assert [e[2] for e in ev if e[0] == "click"] == ["low"]
    assert sum(e[0] == "wheel" for e in ev) > 20 and inner == 0
    down, up = r["scrolls"]
    assert up["by"] == -400 and abs(y - (down["by"] + up["by"])) <= 1
    tops = [e[2] for e in ev if e[0] == "scroll"]
    assert max(abs(b - a) for a, b in zip(tops, tops[1:])) < 500          # it glides, it does not jump


def test_scroll_over_a_list_moves_the_page():
    with site() as (url, logs):
        play(url, [{"x": 300, "y": 400}, {"scroll": 700}], seed=5, headless=True, linger=.4)
    _, y, inner = max(logs, key=lambda x: len(x[0]))
    assert y == 700 and inner == 0


def test_types_with_overlapping_keys():
    text = "Grüße from the garden"
    with site() as (url, logs):
        play(url, [{"selector": "#name", "type": text}], seed=3, headless=True, linger=.4)
    ev = max(logs, key=lambda x: len(x[0]))[0]
    assert [e[2] for e in ev if e[0] == "input"][-1] == text
    downs = [e[1] for e in ev if e[0] == "keydown"]
    gaps = [b - a for a, b in zip(downs, downs[1:])]
    assert max(gaps) > 1.5 * min(gaps)                                   # not a metronome


def test_errors_for_scrolling():
    with site() as (url, _):
        with pytest.raises(ValueError, match="scroll"):
            play(url, [{"scroll": -300}], seed=1, headless=True, linger=0)
        for bad in ({"scroll": 0}, {"scroll": "far"}):
            with pytest.raises(ValueError):
                play(url, [bad], seed=1, headless=True, linger=0)


def test_element_list():
    with site() as (url, _):
        p = play(url, [], headless=True, linger=0, inspect=50)["page"]
    by = {e["selector"]: e for e in p["elements"]}
    assert set(by) == {"#top", "#name", "#low"} and by["#low"]["needs_scrolling"] and by["#name"]["text"] == "Your name"
