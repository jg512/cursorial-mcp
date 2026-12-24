"""Make the two GIFs of the README. Needs ffmpeg, Chrome and, for the comparison, the data in data/raw.

    python docs/figures/make_gifs.py demo compare
"""
import functools
import http.server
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


def demo():
    import json

    from cursorial.play import play
    app = ROOT / "examples/photo-desk"

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a): pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(app)))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as d:
        mp4 = Path(d) / "demo.mp4"
        play(f"http://127.0.0.1:{s.server_port}", json.loads((app / "demo.json").read_text()), seed=8, headless=True, record=mp4, linger=.8)
        gif(["-ss", "0.6", "-i", str(mp4)], OUT / "demo.gif", 800, 20)
    s.shutdown()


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
    for x in sys.argv[1:] or ("demo", "compare"):
        {"demo": demo, "compare": compare}[x]()
