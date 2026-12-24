import argparse
import json
import re
import sys
from pathlib import Path


def _json(s):
    return json.loads(Path(s[1:]).read_text(encoding="utf-8") if s.startswith("@") else s)


def _size(s):
    m = re.fullmatch(r"(\d{3,4})x(\d{3,4})", s)
    if not m:
        raise argparse.ArgumentTypeError("use WIDTHxHEIGHT, for example 960x540")
    return int(m[1]), int(m[2])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")        # Windows would otherwise fail on arrows and the like
    ap = argparse.ArgumentParser(prog="cursorial", description="Natural cursor motion with learned timing")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="print one motion as JSON")
    g.add_argument("--start", nargs=2, type=float, required=True)
    g.add_argument("--target", nargs=2, type=float, required=True)
    g.add_argument("--size", type=float, default=40)
    g.add_argument("--hz", type=int, default=60)
    r = sub.add_parser("render", help="draw a cursor onto a video")
    r.add_argument("video"); r.add_argument("out")
    r.add_argument("--clicks", required=True, help='JSON list or @file.json: [{"t":1.5,"x":300,"y":200}]')
    r.add_argument("--start", nargs=2, type=float)
    r.add_argument("--scale", type=float, default=1.5)
    r.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("play", help="click through your own app on localhost")
    p.add_argument("url"); p.add_argument("--steps", required=True, help='JSON list or @file.json: [{"selector":"#go"}]')
    p.add_argument("--headless", action="store_true")
    p.add_argument("--record", help="save the demo as a new .mp4 or .gif with the cursor in it")
    e = sub.add_parser("elements", help="list what can be clicked on a page of your own app, with selectors")
    e.add_argument("url"); e.add_argument("--steps", default="[]", help="carried out first, same format as play")
    for x in (p, e):
        x.add_argument("--size", type=_size, default=(1280, 720), help="size of the page, default 1280x720")
        x.add_argument("--locale", default="en-US", help="language of the browser, default en-US")
    for x in (g, r, p):
        x.add_argument("--style", choices=["calm", "normal", "fast"], default="normal")
        x.add_argument("--seed", type=int)
    sub.add_parser("serve", help="run the MCP server")
    sub.add_parser("install-browser", help="download Chromium, only needed without Chrome or Edge")
    a = ap.parse_args()
    if a.cmd == "serve":
        from .server import main as serve
        return serve()
    if a.cmd == "install-browser":
        import subprocess
        raise SystemExit(subprocess.call([sys.executable, "-m", "playwright", "install", "chromium"]))
    try:
        if a.cmd == "generate":
            from .api import motion
            res = motion(a.start, a.target, a.size, a.style, a.seed, a.hz)
        elif a.cmd == "render":
            from .render import render
            res = render(a.video, _json(a.clicks), a.out, a.start, a.style, a.seed, a.scale, a.overwrite)
        elif a.cmd == "elements":
            from .play import play
            res = play(a.url, _json(a.steps), viewport=a.size, headless=True, linger=0.3, inspect=300, locale=a.locale)["page"]
        else:
            from .play import play
            res = play(a.url, _json(a.steps), a.style, a.seed, a.size, a.headless, record=a.record, locale=a.locale)
    except (ValueError, OSError, RuntimeError, PermissionError) as e:
        raise SystemExit(f"error: {e}")
    except Exception as e:
        if type(e).__module__.startswith("playwright"):
            raise SystemExit(f"error: {str(e).splitlines()[0]}")
        raise
    print(json.dumps(res, indent=1 if a.cmd == "elements" else None, ensure_ascii=False))


if __name__ == "__main__":
    main()
