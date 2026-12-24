import subprocess

import numpy as np
import pytest

from cursorial.render import probe, render, timeline, track


def test_timeline_hits_requested_times():
    clicks = [dict(t=1, x=100, y=100), dict(t=1.4, x=1100, y=600), dict(t=5, x=640, y=20)]
    plan = timeline(clicks, (1280, 720), seed=2)
    assert np.allclose([t0 + m.press for t0, m in plan], [1000, 1400, 5000])
    end = 0
    for t0, m in plan:
        assert t0 >= end - 1e-6
        end = t0 + m.release
    xy, down = track(plan, (640, 360), np.arange(0, 6000, 10.0))
    assert np.hypot(*np.diff(xy, axis=0).T).max() < 200 and down.any()
    with pytest.raises(ValueError):
        timeline([dict(t=1, x=5000, y=1)], (1280, 720))


def test_render_video(tmp_path):
    src, out = tmp_path / "in.mp4", tmp_path / "out.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0x204060:s=640x360:r=30:d=3", "-f", "lavfi",
                    "-i", "sine=d=3", "-shortest", str(src)], check=True)
    render(src, [dict(t=1.5, x=500, y=100)], out, seed=1)
    assert probe(out)[:2] == (640, 360) and abs(probe(out)[3] - 3) < .1
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, 360, 640, 3).astype(int)
    diff = np.abs(f - f[0, 0, 0]).sum(-1) > 90
    y, x = np.nonzero(diff[0]); assert abs(x.min() - 320) < 8 and abs(y.min() - 180) < 8
    y, x = np.nonzero(diff[-1]); assert abs(x.min() - 500) < 20 and abs(y.min() - 100) < 20
    yellow = [(((g[..., 0] - g[..., 2]) > 60).sum() > 20) for g in f]
    assert yellow.index(True) in range(44, 48)          # the click shows at 1.5 s
    with pytest.raises(FileExistsError):
        render(src, [dict(t=1, x=1, y=1)], out)


def test_render_gif_reports_its_real_size(tmp_path):
    src, out = tmp_path / "in.mp4", tmp_path / "out.gif"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=gray:s=960x540:r=30:d=2", "-pix_fmt", "yuv420p", str(src)], check=True)
    r = render(src, [dict(t=1.5, x=500, y=100)], out, seed=1)
    assert (r["width"], r["height"], r["fps"]) == probe(out)[:3] == (800, 450, 20)


def test_tight_clicks_and_bad_clicks():
    r = np.random.default_rng(0)
    for k in range(15):
        t = np.cumsum(r.uniform(.45, 1.2, 4))
        plan = timeline([dict(t=float(a), x=float(r.uniform(0, 1279)), y=float(r.uniform(0, 719))) for a in t], (1280, 720), seed=k)
        assert np.allclose([(a + m.press) / 1000 for a, m in plan], t)
        assert all(a2 >= a1 + m1.release - 1e-6 for (a1, m1), (a2, _) in zip(plan, plan[1:]))
    for bad in ([], [{}], [dict(t="1", x=1, y=1)], [dict(t=.05, x=1, y=1)], [dict(t=1, x=1, y=1), dict(t=1.05, x=900, y=1)]):
        with pytest.raises(ValueError):
            timeline(bad, (1280, 720))


def test_a_stalled_page_does_not_split_click_and_video(tmp_path):
    """The page freezes for a second just before the press. The ring in the video has to be as late as the real click."""
    import functools
    import http.server
    import threading

    from cursorial.play import play
    (tmp_path / "index.html").write_text(
        "<body style='margin:0;background:#1d2733'><button id=a style='position:absolute;left:900px;top:400px;width:140px;height:60px'>a</button>"
        "<script>a.onmouseenter=()=>{const t=performance.now();while(performance.now()-t<1300);}</script>")

    class H(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a): pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(H, directory=str(tmp_path)))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    out = tmp_path / "v.mp4"
    try:
        c = play(f"http://127.0.0.1:{s.server_port}", [{"selector": "#a"}], seed=2, headless=True, linger=.4, record=out)["clicks"][0]
    finally:
        s.shutdown()
    assert c["actual_press_ms"] - c["planned_press_ms"] > 300          # it really was late
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, 720, 1280, 3)
    ring = [((g[..., 0].astype(int) - g[..., 2] > 90) & (g[..., 1] > 120)).sum() > 60 for g in f]
    assert abs(ring.index(True) / 60 - c["t"]) < .05
