"""What a normal app has: dialogs, dropdowns, lists that scroll by themselves, text to replace."""
import contextlib
import http.server
import json
import subprocess
import sys
import threading

import pytest

from cursorial.play import _check_step, play

PAGE = """<!doctype html><meta charset=utf8><title>Tasks</title><style>body{margin:0;font:15px sans-serif;height:2600px}header{position:sticky;top:0;height:50px;background:#ddd}
#list{margin:20px;width:300px;height:200px;overflow:auto;border:1px solid}#list div{height:40px}dialog{width:400px}</style>
<header><button id=add>More ▾</button></header><div id=list></div><input id=title value="Old name" style="margin:20px">
<dialog id=dlg><form><label>Priority <select id=prio><option value=l>Low</option><option value=m>Medium</option><option value=h>High</option><option disabled>Never</option></select></label>
<button id=save>Save</button></form></dialog>
<button id=far style="position:absolute;top:2300px;left:300px">Far</button><a id=out href="https://example.com/x" style="margin:20px">out</a>
<div id=low style="position:absolute;top:1700px;left:60px;width:300px;height:200px;overflow:auto;border:1px solid"></div><script>
for(const [box,p] of [[list,'p'],[low,'q']])for(let i=0;i<30;i++){const d=document.createElement('div');d.id=p+i;d.style.height='40px';d.textContent='Person '+i;box.append(d)}
const L=[];add.onclick=()=>dlg.showModal();save.onclick=e=>{e.preventDefault();dlg.close()};
for(const n of ['click','change','keydown'])addEventListener(n,e=>L.push([n,e.target.id,n=='keydown'?e.key:e.target.value||'']),true);
let far=0,low0=0;addEventListener('scroll',e=>{far=Math.max(far,scrollY)},true);
setInterval(()=>fetch('/log',{method:'POST',body:JSON.stringify({L,far,y:scrollY,list:list.scrollTop,low:low.scrollTop,title:title.value,prio:prio.value,open:dlg.open,left:!!document.getElementById('cursorial-list')})}),60)
class Card extends HTMLElement{connectedCallback(){this.attachShadow({mode:'open'}).innerHTML='<select id=shade><option>Red<option>Blue</select><p><button>One</button><button>Two</button></p>'}}
customElements.define('my-card',Card);const card=document.createElement('my-card');card.id='card';card.style.cssText='position:absolute;left:450px;top:120px';document.body.append(card);
card.shadowRoot.addEventListener('click',e=>L.push(['inside',e.target.textContent,'']));
setInterval(()=>fetch('/log',{method:'POST',body:JSON.stringify({L,shade:card.shadowRoot.getElementById('shade').value,stand_in:!!card.shadowRoot.getElementById('cursorial-list')})}),60)
</script>""".encode()


@contextlib.contextmanager
def site(everything=False):
    logs = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.send_header("content-type", "text/html"); self.end_headers(); self.wfile.write(PAGE)

        def do_POST(self):
            d = json.loads(self.rfile.read(int(self.headers["content-length"]))); (logs if "far" in d or self.server.all else []).append(d); self.send_response(204); self.end_headers()

        def log_message(self, *a): pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    s.all = everything
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{s.server_port}", logs
    finally:
        s.shutdown()


def test_dropdown_in_a_dialog(tmp_path):
    with site() as (url, logs):
        r = play(url, [{"selector": "#add"}, {"selector": "#prio", "select": "High"}, {"selector": "#save"}], seed=1, headless=True, linger=.3,
                 record=tmp_path / "a.gif")
        assert [e[2] for e in logs[-1]["L"] if e[0] == "change"] == ["h"] and logs[-1]["prio"] == "h"
        assert not logs[-1]["open"] and not logs[-1]["left"]
        assert [e[1] for e in logs[-1]["L"] if e[0] == "click" and e[1]] == ["add", "save"] or [e[1] for e in logs[-1]["L"] if e[0] == "click"][-1] == "save"
        assert (tmp_path / "a.gif").read_bytes()[:3] == b"GIF" and r["video"]["width"] == 800
        for want, why in (("Never", "does not allow"), ("Huge", "Low, Medium, High")):
            with pytest.raises(ValueError, match=why):
                play(url, [{"selector": "#add"}, {"selector": "#prio", "select": want}], headless=True, linger=0)
        with pytest.raises(ValueError, match="dropdown"):
            play(url, [{"selector": "#add"}, {"selector": "#prio"}], headless=True, linger=0)


def test_inside_shadow_dom():
    with site(True) as (url, logs):
        page = play(url, [], headless=True, linger=.1, inspect=300)["page"]["elements"]
        two = [e["selector"] for e in page if e["text"] == "Two"]
        assert "#shade" in [e["selector"] for e in page] and len(two) == 1
        play(url, [{"selector": "#shade", "select": "Blue"}, {"selector": two[0]}], seed=1, headless=True, linger=.4)
    seen = [l for l in logs if "shade" in l]
    assert seen[-1]["shade"] == "Blue" and any(l["stand_in"] for l in seen) and not seen[-1]["stand_in"]
    assert [e[1] for e in seen[-1]["L"] if e[0] == "inside"][-1] == "Two"


def test_lists_scroll_by_themselves():
    with site() as (url, logs):
        play(url, [{"selector": "#p20"}], seed=1, headless=True, linger=.3)
        assert [e[1] for e in logs[-1]["L"] if e[0] == "click"] == ["p20"]
        assert logs[-1]["far"] == 0 and logs[-1]["list"] > 500           # the list moved, the page did not
        logs.clear()
        play(url, [{"selector": "#q20"}], seed=1, headless=True, linger=.3)
        assert [e[1] for e in logs[-1]["L"] if e[0] == "click"] == ["q20"] and logs[-1]["low"] > 500 and logs[-1]["y"] > 700


def test_scroll_to_keys_and_replacing_text():
    with site() as (url, logs):
        play(url, [{"selector": "#title", "clear": True, "type": "New", "keys": "Enter"}, {"scroll_to": "#far"}, {"keys": ["Control+Home", "Tab"]}],
             seed=1, headless=True, linger=.3)
        assert logs[-1]["title"] == "New" and logs[-1]["far"] > 1500
        assert [e[2] for e in logs[-1]["L"] if e[0] == "keydown"][-1] == "Tab"
        with pytest.raises(ValueError, match="not a key"):
            play(url, [{"keys": "Nonsense"}], headless=True, linger=0)
        assert "not_opened" in play(url, [{"selector": "#out"}], headless=True, linger=.3)


def test_typos_in_steps_are_errors():
    for bad, hint in (({"selector": "#a", "wiat": 2}, "wait"), ({"selector": "#a", "dobule": True}, "double"), ({"selector": "#a", "drag_to": {"valeu": 3}}, "value"),
                      ({"selector": "#a", "button": "right"}, "known keys")):
        with pytest.raises(ValueError, match=hint):
            _check_step(bad)
    for bad in ({"selector": "#a", "clear": True}, {"select": "x"}, {"keys": []}, {"selector": "#a", "select": "x", "hover": True}):
        with pytest.raises(ValueError):
            _check_step(bad)


def test_command_line():
    cli = lambda *a: subprocess.run([sys.executable, "-m", "cursorial.cli", *a], capture_output=True)
    with site() as (url, _):
        r = cli("elements", url, "--size", "960x540", "--steps", '[{"selector":"#add"}]')
    d = {e["selector"]: e for e in json.loads(r.stdout.decode("utf-8"))["elements"]}
    assert d["#add"]["text"] == "More ▾" and d["#title"]["value"] == "Old name"
    assert d["#prio"]["options"] == ["Low", "Medium", "High", "Never"] and d["#prio"]["value"] == "Low"
    r = cli("play", "http://localhost:9", "--headless", "--steps", '[{"keys":"Tab"}]')
    assert r.returncode and b"error:" in r.stderr and b"Traceback" not in r.stderr
