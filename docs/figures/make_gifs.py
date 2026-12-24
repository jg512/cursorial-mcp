"""Make the three GIFs of the README. Needs ffmpeg, Chrome and, for the comparison, the data in data/raw.

    python docs/figures/make_gifs.py demo versus compare
"""
import functools
import http.server
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/assets"
INK, SOFT, PAPER, BLUE, ORANGE = "#24292b", "#6b6a62", "#fbfaf7", "#257de0", "#f47230"


def gif(src, out, width, fps):
    f = f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *src, "-vf", f, str(out)], check=True)
    print(out.name, round(out.stat().st_size / 1e6, 2), "MB")


def scripted(mouse, pos, target, size, c, **kw):
    """What most scripts do: a straight line at steady speed, and a click the moment it arrives."""
    from cursorial.core import Motion
    way, t, press = [pos, target], [0.0, 400.0], 401.0
    if c.get("to") is not None:
        way, t = way + [target, c["to"]], t + [450.0, 850.0]
    end = t[-1] + 40
    return Motion(np.array(t + [end]), np.array(way + way[-1:], float), press, end, 1.0)


def record(steps, out, seed=8, plain=False):
    """The example app with these steps. plain: with the scripted cursor and evenly timed keys."""
    from unittest import mock

    from cursorial import play as player
    from cursorial.rhythm import Hands

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a): pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(ROOT / "examples/photo-desk")))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    go = lambda: player.play(f"http://127.0.0.1:{s.server_port}", steps, seed=seed, viewport=(960, 540), headless=True, record=out, linger=1.2)
    try:
        if not plain:
            return go()
        with mock.patch.object(player, "act", scripted), mock.patch.object(Hands, "type", lambda self, text: [(60 * i, 60 * i + 30) for i in range(len(text))]):
            return go()
    finally:
        s.shutdown()


STEPS = json.loads((ROOT / "examples/photo-desk/demo.json").read_text())


def demo():
    with tempfile.TemporaryDirectory() as d:
        record(STEPS, Path(d) / "demo.mp4")
        gif(["-ss", "0.3", "-i", str(Path(d) / "demo.mp4")], OUT / "demo.gif", 840, 20)


def versus():
    """The same steps twice: a plain scripted cursor and cursorial."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for name, plain in (("a", True), ("b", False)):
            record(STEPS[:4], d / f"{name}.mp4", plain=plain)
        W, H, top = 960, 540, 60
        im = Image.new("RGB", (2 * W + 20, H + top), PAPER); g = ImageDraw.Draw(im); font = ImageFont.truetype("segoeui.ttf", 32)
        g.text((8, 6), "A script: straight line, steady speed (repeats)", ORANGE, font); g.text((W + 28, 6), "cursorial", BLUE, font)
        im.save(d / "back.png")
        length = max(float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(d / f"{n}.mp4")],
                                          capture_output=True, text=True, check=True).stdout) for n in "ab")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", "60", "-i", str(d / "back.png"), "-stream_loop", "-1", "-i", str(d / "a.mp4"), "-i", str(d / "b.mp4"),
                        "-filter_complex", f"[0][1]overlay=0:{top}:eof_action=repeat[x];[x][2]overlay={W + 20}:{top}:eof_action=repeat", "-t", f"{length:.2f}", str(d / "v.mp4")], check=True)
        gif(["-ss", "0.3", "-i", str(d / "v.mp4")], OUT / "versus.gif", 960, 20)


def compare():
    from cursorial.core import Mouse
    from cursorial.lab.data import BOUN, load, split
    d = load(ROOT / "data/raw")
    ok = np.flatnonzero((d["src"] == BOUN) & split(d["user"])[0] & d["click"].astype(bool) & (d["D"] > 180) & (d["D"] < 520) & (d["T"] < 1100))
    pick = np.random.default_rng(11).permutation(ok)[:7]           # a random draw, not chosen by looks
    w, h, fps, gap = 300, 300, 25, 350
    lanes = [[], [], []]
    for n, i in enumerate(pick):
        D, a, T = float(d["D"][i]), float(d["ang"][i]), float(d["T"][i])
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        scale = 200 / max(D, 1) if D > 200 else 1.0
        end = np.array([D, 0]) @ R
        t0 = np.array([w / 2, h / 2 + 12]) - end * scale / 2
        real = (np.linspace(0, T, len(d["path"][i])), t0 + d["path"][i] * D @ R * scale, T + float(d["dwell"][i]))
        m = Mouse(seed=n).move((0, 0), end, 24)
        ours = (m.t - m.delay, t0 + m.xy * scale, m.press - m.delay)       # all three start moving together
        s = np.array([0.0, 1.0])
        lanes[0].append(real); lanes[1].append(ours); lanes[2].append((s * 600, t0 + s[:, None] * end * scale, 620))
    font = ImageFont.truetype("segoeui.ttf", 17); small = ImageFont.truetype("segoeui.ttf", 13)
    names = [("A real person", "recorded", INK), ("cursorial", "drawn by the model", BLUE), ("Straight line", "steady speed", ORANGE)]
    with tempfile.TemporaryDirectory() as tmp:
        k = 0
        for n in range(len(pick)):
            length = max(p[n][2] for p in lanes) + gap
            for ms in np.arange(0, length, 1000 / fps):
                im = Image.new("RGB", (w * 3 * 2, h * 2), PAPER); g = ImageDraw.Draw(im)
                for j, (title, sub, col) in enumerate(names):
                    t, xy, press = lanes[j][n]
                    o = np.array([j * w, 0])
                    P = lambda p: tuple(float(v) for v in (np.asarray(p) + o) * 2)
                    f2, s2 = font.font_variant(size=34), small.font_variant(size=26)
                    g.text(P((18, 12)), title, INK, f2); g.text(P((18, 36)), sub, SOFT, s2)
                    c = xy[-1]
                    g.ellipse([*P(c - 12), *P(c + 12)], outline="#b9b4a8", width=3)
                    for q in np.arange(0, min(ms, t[-1]) + 1, 1000 / 60):      # one dot per screen frame: close dots mean slow
                        p = np.array([np.interp(q, t, xy[:, 0]), np.interp(q, t, xy[:, 1])])
                        g.ellipse([*P(p - 2), *P(p + 2)], fill=col)
                    p = np.array([np.interp(ms, t, xy[:, 0]), np.interp(ms, t, xy[:, 1])])
                    if press <= ms < press + 200:
                        g.ellipse([*P(p - 17), *P(p + 17)], outline=col, width=5)
                    g.ellipse([*P(p - 5), *P(p + 5)], fill=col)
                    if j:
                        g.line([*P((0, 20)), *P((0, h - 20))], fill="#dcd8cf", width=2)
                im.save(Path(tmp) / f"{k:05d}.png"); k += 1
        gif(["-framerate", str(fps), "-i", str(Path(tmp) / "%05d.png")], OUT / "compare.gif", 900, fps)


if __name__ == "__main__":
    for x in sys.argv[1:] or ("demo", "versus", "compare"):
        {"demo": demo, "versus": versus, "compare": compare}[x]()
