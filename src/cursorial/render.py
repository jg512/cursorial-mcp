"""Draw a moving, clicking cursor onto an existing video (audio is kept)."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .core import MODEL, REF_SIZE, Mouse, TooTight

ARROW = [(0, 0), (0, 17), (4, 13.2), (6.8, 19.6), (9.4, 18.5), (6.7, 12.3), (12.2, 12.3)]
PAD = 24    # room around the cursor tip for the click ring, before scaling


def cursor_image(scale=1.0, pressed=False):
    ss, side = 8, int(np.ceil(PAD * 2 * scale))
    im = Image.new("RGBA", (side * ss, side * ss), (0, 0, 0, 0))
    dr, c, k = ImageDraw.Draw(im), side * ss / 2, scale * ss
    if pressed:
        r = 15 * k
        dr.ellipse([c - r, c - r, c + r, c + r], fill=(255, 205, 60, 90), outline=(30, 20, 0, 235), width=int(3.6 * k))
        r -= 0.9 * k
        dr.ellipse([c - r, c - r, c + r, c + r], outline=(255, 205, 60, 255), width=int(1.8 * k))
    z = 0.9 if pressed else 1.0
    pts = [(c + x * k * z, c + y * k * z) for x, y in ARROW]
    dr.line(pts + pts[:2], fill=(255, 255, 255, 255), width=int(2.6 * k), joint="curve")
    dr.polygon(pts, fill=(20, 20, 20, 255))
    return im.resize((side, side), Image.LANCZOS)


def probe(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,avg_frame_rate:format=duration", "-of", "json", str(video)],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
    j = json.loads(r.stdout)
    s = j["streams"][0]
    a, b = map(int, s["avg_frame_rate"].split("/"))
    if not a or not b:
        raise ValueError(f"{video} has no usable frame rate")
    return s["width"], s["height"], a / b, float(j["format"]["duration"])


def timeline(clicks, size, start=None, style="normal", seed=None, model=MODEL):
    """Plan motions so that each button press lands at the requested second.

    clicks: [{"t": seconds, "x": px, "y": px, "size": px (optional)}]
    Add "double": true for a double click, or "to": [x, y] to drag there ("to_t": second of letting go, "to_size": px).
    Returns [(start_ms, Motion)].
    """
    clicks = check_clicks(clicks, size)
    m, pos, free, plan = Mouse(style, seed, model), np.array(start if start is not None else (size[0] / 2, size[1] / 2), float), 0.0, []
    for c in clicks:
        want = c["t"] * 1000
        try:
            mo = act(m, pos, (c["x"], c["y"]), c.get("size", REF_SIZE), c, bounds=size, max_press_ms=want - free)
        except TooTight as e:
            raise TooTight(f"click at {c['t']}s: {e}") from None
        plan.append((want - mo.press, mo))
        pos, free = mo.xy[-1], want - mo.press + mo.release
    return plan


def act(mouse, pos, target, size, c, **kw):
    """One step: click, double click or drag."""
    if "to" in c:
        drop = (c["to_t"] - c["t"]) * 1000 if "to_t" in c else None
        return mouse.drag(pos, target, c["to"], size, c.get("to_size", REF_SIZE), drop_ms=drop, **kw)
    return (mouse.double if c.get("double") else mouse.move)(pos, target, size, **kw)


def check_clicks(clicks, size):
    if not isinstance(clicks, list) or not clicks:
        raise ValueError("clicks must be a non-empty list")
    for c in clicks:
        bad = not isinstance(c, dict) or {"t", "x", "y"} - set(c) or any(
            isinstance(c[k], bool) or not isinstance(c[k], (int, float)) or not np.isfinite(c[k]) for k in ("t", "x", "y"))
        if bad:
            raise ValueError(f'each click needs numbers "t" (seconds), "x" and "y", got {c}')
        if not (0 <= c["x"] < size[0] and 0 <= c["y"] < size[1]):
            raise ValueError(f"click {c} is outside the {size[0]}x{size[1]} picture")
        num = lambda v: not isinstance(v, bool) and isinstance(v, (int, float)) and np.isfinite(v)
        if "to" in c:
            to = c["to"]
            if c.get("double") or not isinstance(to, (list, tuple)) or len(to) != 2 or not all(map(num, to)) or not (
                    0 <= to[0] < size[0] and 0 <= to[1] < size[1]):
                raise ValueError(f'"to" must be [x, y] inside the picture and cannot be combined with "double", got {c}')
        if "to_t" in c and ("to" not in c or not num(c["to_t"]) or c["to_t"] <= c["t"]):
            raise ValueError(f'"to_t" needs "to" and must be later than "t", got {c}')
    return sorted(clicks, key=lambda c: c["t"])


def track(plan, start, ms):
    """Cursor position and pressed state at each time in ms."""
    xy = np.repeat(np.asarray(start, float)[None], len(ms), 0)
    down = np.zeros(len(ms), bool)
    for t0, mo in plan:
        i = ms >= t0
        xy[i] = mo.at(ms[i] - t0)
        # keep the click visible for at least 120 ms, a real one can fall between frames
        # but never so long that two presses of a double click run into each other
        for k, (a, b) in enumerate(mo.held):
            stop = max(b, a + 120)
            if k + 1 < len(mo.held):
                stop = max(b, min(stop, mo.held[k + 1][0] - 40))
            down |= (ms >= t0 + a) & (ms <= t0 + stop)
    return xy, down


def overlay(video, out, xy, down, ms, fps, scale=1.5, source=(), pre=""):
    """Draw the cursor at xy (one row per frame, times in ms). source: ffmpeg options before the input. pre: filters first."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for n, p in (("up", False), ("down", True)):
            cursor_image(scale, p).save(Path(td) / f"{n}.png")
        off = cursor_image(scale).width / 2
        lines = []
        for i, t in enumerate(ms):
            x, y = np.round(xy[i] - off).astype(int)
            a, b = ((-9999, -9999), (x, y)) if down[i] else ((x, y), (-9999, -9999))
            lines.append(f"{max(t / 1000 - 0.25 / fps, 0):.5f} overlay@up x {a[0]}, overlay@up y {a[1]}, "
                         f"overlay@down x {b[0]}, overlay@down y {b[1]};")
        (Path(td) / "cmd.txt").write_text("\n".join(lines))
        g = (f"[0:v]{pre}setpts=PTS-STARTPTS,sendcmd=f=cmd.txt[v];[v][1:v]overlay@up=-9999:-9999:format=rgb[a];"
             "[a][2:v]overlay@down=-9999:-9999:format=rgb,format=yuv420p[o]")
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *source, "-i", str(video), "-i", "up.png", "-i", "down.png",
                            "-filter_complex", g, "-map", "[o]", "-map", "0:a?", "-c:a", "copy", "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", "18", "-movflags", "+faststart", str(out)],
                           cwd=td, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("ffmpeg failed: " + r.stderr[-800:])


def to_gif(video, out, width=800, fps=20):
    """A small, sharp GIF from a video. Returns (width, height, frames per second)."""
    w, h = probe(video)[:2]
    f = (f"fps={fps},scale={min(width, w)}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=diff[p];"
         "[b][p]paletteuse=dither=none:diff_mode=rectangle")
    out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf", f, str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("ffmpeg failed: " + r.stderr[-800:])
    return min(width, w), round(h * min(width, w) / w), fps


def render(video, clicks, out, start=None, style="normal", seed=None, scale=1.5, overwrite=False):
    video, out = Path(video).resolve(), Path(out).resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    if video == out:
        raise ValueError("out must be a different file from the input video")
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists; choose another name or pass overwrite")
    if out.suffix.lower() not in (".mp4", ".mov", ".mkv", ".gif"):
        raise ValueError("out must end in .mp4, .mov, .mkv or .gif")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found on PATH")
    w, h, fps, dur = probe(video)
    clicks = check_clicks(clicks, (w, h))
    late = [c for c in clicks if not 0 <= c["t"] <= dur or c.get("to_t", 0) > dur]
    if late:
        raise ValueError(f"clicks outside the {dur:.1f}s video: {late}")
    first = start if start is not None else (w / 2, h / 2)
    plan = timeline(clicks, (w, h), first, style, seed)
    ms = np.arange(int(np.ceil(dur * fps)) + 1) * 1000 / fps
    xy, down = track(plan, first, ms)
    if out.suffix.lower() == ".gif":
        with tempfile.TemporaryDirectory() as td:
            overlay(video, Path(td) / "v.mp4", xy, down, ms, fps, scale)
            w, h, fps = to_gif(Path(td) / "v.mp4", out)
    else:
        overlay(video, out, xy, down, ms, fps, scale)
    return {"out": str(out), "width": w, "height": h, "fps": fps, "duration_s": dur, "clicks": len(plan),
            "rushed_clicks_at_s": [round((t0 + m.press) / 1000, 3) for t0, m in plan if m.rushed]}
