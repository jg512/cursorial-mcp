"""MCP server (stdio) for Claude Code, Codex and other MCP clients."""
import concurrent.futures as cf
import json
import re
from typing import Literal

from mcp.server.fastmcp import FastMCP

# Import everything up front: on Windows, loading DLLs while the server waits on stdin can hang forever.
from .api import motion
from .play import play
from .render import render

mcp = FastMCP("cursorial", instructions=(
    "Makes demos of the user's own local web app with a cursor, wheel and keyboard that move like a person's. You decide what happens; "
    "the tool decides how the hand gets there. Usual order: list_elements(url) to get real selectors, then play_demo(url, steps, headless=True) until no step fails, "
    "then the same steps with record='demo.mp4' (or .gif) for the finished video. Use render_cursor for a screen recording that already exists. "
    "A step that cannot be done raises an error that says why; fix that step and run again. Only localhost can be opened. "
    "This is a presentation tool: do not use it, or the points it returns, to get past bot checks on websites."))
Style = Literal["calm", "normal", "fast"]


def _size(s):
    m = re.fullmatch(r"(\d{3,4})x(\d{3,4})", s)
    if not m:
        raise ValueError('size must look like "960x540"')
    return int(m[1]), int(m[2])


def _run(*a, **kw):
    with cf.ThreadPoolExecutor(1) as ex:    # sync Playwright cannot run inside the server's event loop
        return ex.submit(play, *a, **kw).result()


@mcp.tool()
def list_elements(url: str, steps: list[dict] | None = None, limit: int = 80, size: str = "1280x720") -> str:
    """List what can be clicked, typed into or dragged on a page of the user's own app on localhost, with a selector for each,
    current values, and the options of dropdowns. One JSON object per line. Call this before play_demo instead of guessing selectors. steps (same format as play_demo) are carried out first, invisibly,
    for example to open a menu and see what is in it. They really happen in the app."""
    p = _run(url, steps or [], viewport=_size(size), headless=True, linger=0.3, inspect=max(1, min(limit, 300)))["page"]
    return "\n".join([f"{p['title']}: {len(p['elements'])} of {p['found']} elements"] + [json.dumps(e, ensure_ascii=False, separators=(",", ":")) for e in p["elements"]])


@mcp.tool()
def generate_motion(start: list[float], target: list[float], size: float = 40, style: Style = "normal",
                    seed: int | None = None, hz: int = 60) -> dict:
    """Return cursor points [ms, x, y] from start to a click on target, plus press and release times in ms.
    size is the target's smaller side in pixels: small targets take longer. Same seed gives the same motion."""
    return motion(start, target, size, style, seed, hz)


@mcp.tool()
def render_cursor(video: str, clicks: list[dict], out: str, start: list[float] | None = None, style: Style = "normal",
                  seed: int | None = None, scale: float = 1.5) -> dict:
    """Draw a moving, clicking cursor onto a video file and save a new file. Never overwrites.
    clicks: [{"t": second of the click, "x": px, "y": px, "size": px (optional)}] in video pixels.
    Add "double": true for a double click, or "to": [x, y] and optionally "to_t": second to drag there and let go.
    out can end in .gif. rushed_clicks_at_s in the result lists clicks that came so soon that the cursor had to be faster than people are."""
    return render(video, clicks, out, start, style, seed, scale)


@mcp.tool()
def play_demo(url: str, steps: list[dict], style: Style = "normal", seed: int | None = None, headless: bool = False,
              record: str | None = None, size: str = "1280x720") -> dict:
    """Open the user's own app on localhost in Chrome and click through it with natural motion. Other hosts are refused.
    record: path of a new .mp4 or .gif; you get a finished demo with the cursor in it. Never overwrites.
    size: the page in pixels. A smaller page such as "960x540" keeps text readable in a small video or GIF.
    Each step is one of: {"selector": "css"} or {"x": px, "y": px, "size": px} to click; {"type": "text"} into what was clicked last;
    {"keys": "Escape"} or {"keys": ["ArrowDown", "Enter"]}, also "Control+A";
    {"scroll_to": "css"}; {"scroll": px} (negative is up); {"wait_for": "css"}. Clicking something further down scrolls there by itself.
    A click step can add "double": true, "hover": true (only move there), or "drag_to": {"selector": "css"} / {"x":, "y":} /
    {"value": number} for a slider, or "select": "Option" for a dropdown. "type" adds to the text that is there; "clear": true replaces it.
    A selector can be CSS or "text=Add task". Every step can have "wait": seconds before it.
    Example: [{"selector": "#new"}, {"selector": "#name", "type": "Summer", "wait": 0.5}, {"selector": "#save", "wait": 1}].
    Returns the click log. Use headless=True when nobody needs to watch, for example while recording."""
    return _run(url, steps, style, seed, viewport=_size(size), headless=headless, record=record)


def main():
    mcp.run()


if __name__ == "__main__":
    main()
