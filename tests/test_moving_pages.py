import http.server
import threading

import pytest

import cursorial.play as play_module
from cursorial.play import play


MOVING = b"""<!doctype html><style>body{margin:0;height:4000px}header{position:sticky;top:0;height:90px;background:#ccc;z-index:5}
.a{position:absolute}#pane{left:700px;top:200px;width:300px;height:300px;overflow:auto;background:#eee}</style><header id=head>header</header><div id=gap></div>
<div style="position:relative"><button id=under class=a style="left:100px;top:600px;width:120px;height:40px">under</button>
<button id=far class=a style="left:100px;top:2500px;width:120px;height:40px">far</button>
<div id=pane class=a><div style="height:1200px;position:relative"><div id=src draggable=true class=a style="left:20px;top:380px;width:60px;height:40px;background:red"></div>
<div id=dst class=a style="left:150px;top:560px;width:100px;height:60px;background:#8cf"></div></div></div>
<div id=card class=a style="left:300px;top:200px;width:120px;height:80px;background:#fa0"></div><div id=slot class=a style="left:300px;top:420px;width:200px;height:120px;background:#afa"></div></div>
<my-button id=host class=a style="left:100px;top:300px"></my-button>
<script>customElements.define('my-button',class extends HTMLElement{connectedCallback(){const r=this.attachShadow({mode:'open'});
r.innerHTML='<button style="width:120px;height:40px">inner</button>';r.firstChild.onclick=()=>fetch('/click-inner');r.firstChild.ondblclick=()=>fetch('/click-double')}});
addEventListener('click',e=>fetch('/click-'+e.target.id));src.ondragstart=e=>e.dataTransfer.setData('text','1');
addEventListener('dragover',e=>e.preventDefault());addEventListener('drop',e=>{e.preventDefault();fetch('/drop-'+e.target.id)});
let g=null;card.onpointerdown=e=>{g=card.cloneNode();g.id='ghost';document.body.append(g);e.preventDefault()};
addEventListener('pointermove',e=>{if(g){g.style.left=e.pageX-60+'px';g.style.top=e.pageY-40+'px'}});
addEventListener('pointerup',e=>{if(g){g.remove();g=null;fetch('/put-'+document.elementFromPoint(e.clientX,e.clientY).id)}});
addEventListener('mousedown',e=>{if(location.search==='?-1'&&e.target===under)setTimeout(()=>gap.style.height='220px',20)});
const ms=+location.search.slice(1);if(ms>0)setTimeout(()=>gap.style.height='220px',ms)</script>"""


def test_checks_what_is_under_the_cursor(monkeypatch):
    hits = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path); self.send_response(200); self.send_header("content-type", "text/html"); self.end_headers(); self.wfile.write(MOVING)

        def log_message(self, *a): pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def run(*steps, shift=0):
        hits.clear()
        play(f"http://127.0.0.1:{srv.server_port}/?{shift}", list(steps), seed=2, headless=True, linger=.3)
        return [h[1:] for h in hits if h.startswith(("/click", "/drop", "/put"))]
    try:
        # scrolling back up puts the button exactly under the sticky header
        assert run(dict(selector="#far"), dict(selector="#under")) == ["click-far", "click-under"]
        assert run(dict(selector="#under"), dict(selector="#far"), shift=-1) == ["click-under", "click-far"]      # between press and release
        for ms in (400, 900, 1500):
            assert run(dict(selector="#under"), dict(selector="#under"), shift=ms) == ["click-under"] * 2
        assert run(dict(selector="#src", drag_to=dict(selector="#dst"))) == ["drop-dst"]
        # web components: the real button is inside, the selector names the outer element
        assert sorted(run(dict(selector="#host"))) == ["click-host", "click-inner"]
        assert sorted(run(dict(selector="#host", double=True))) == ["click-double"] + ["click-host"] * 2 + ["click-inner"] * 2
        with pytest.raises(ValueError, match="#dst"):                # a point as the start: the target is still checked
            run(dict(x=360, y=330, drag_to=dict(selector="#dst")))
        assert "put-slot" in run(dict(selector="#card", drag_to=dict(selector="#slot")))       # a copy travels under the cursor
        assert run(dict(selector="#src", drag_to=dict(selector="#dst")), shift=1700) == ["drop-dst"]     # the target moves away meanwhile
        # the worst moment: after the last look, before the press. The guard in the page must stop the wrong click
        real = play_module._guard
        monkeypatch.setattr(play_module, "_guard", lambda page, sel, own: (real(page, sel, own), page.evaluate("gap.style.height = '220px'")))
        assert run(dict(selector="#under")) == ["click-under"]
    finally:
        srv.shutdown()
