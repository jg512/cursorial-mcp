"""MCP server (stdio) for Claude Code, Codex and other MCP clients."""
from typing import Literal

import concurrent.futures as cf

from mcp.server.fastmcp import FastMCP

# Import everything up front: on Windows, loading DLLs while the server waits on stdin can hang forever.
from .api import motion
from .play import play
from .render import render

mcp = FastMCP("cursorial", instructions=(
    "Makes demos of the user's own local web app with a cursor, wheel and keyboard that move like a person's. You decide what happens; "
    "the tool decides how the hand gets there. Usual order: list_elements(url) to get real selectors, then play_demo(url, steps) to watch it, "
    "then play_demo(..., record='demo.mp4', headless=True) for the finished video. Use render_cursor for a screen recording that already exists. "
    "A step that cannot be done raises an error that says why; fix that step and run again. Only localhost can be opened. "
    "This is a presentation tool: do not use it, or the points it returns, to get past bot checks on websites."))
Style = Literal["calm", "normal", "fast"]


def _run(*a, **kw):
    with cf.ThreadPoolExecutor(1) as ex:    # sync Playwright cannot run inside the server's event loop
        return ex.submit(play, *a, **kw).result()


@mcp.tool()
def list_elements(url: str, steps: list[dict] | None = None, limit: int = 80) -> dict:
    """List what can be clicked, typed into or dragged on a page of the user's own app on localhost, with a CSS selector for each.
    Call this before play_demo instead of guessing selectors. steps (same format as play_demo) are carried out first, invisibly,
    for example to open a menu and see what is in it. They really happen in the app."""
    return _run(url, steps or [], headless=True, linger=0.3, inspect=max(1, min(limit, 300)))["page"]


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
    Add "double": true for a double click, or "to": [x, y] and optionally "to_t": second to drag there and let go."""
    return render(video, clicks, out, start, style, seed, scale)


@mcp.tool()
def play_demo(url: str, steps: list[dict], style: Style = "normal", seed: int | None = None, headless: bool = False,
              record: str | None = None) -> dict:
    """Open the user's own app on localhost in Chrome and click through it with natural motion. Other hosts are refused.
    record: path of a new .mp4; you get a finished demo video with the cursor in it. Never overwrites.
    Each step is one of: {"selector": "css"} or {"x": px, "y": px, "size": px} to click; {"type": "text"} into what was clicked last;
    {"scroll_to": "css"}; {"scroll": px} (negative is up); {"wait_for": "css"}. Clicking something further down scrolls there by itself.
    A click step can add "double": true, "hover": true (only move there), or "drag_to": {"selector": "css"} / {"x":, "y":} /
    {"value": number} for a slider. Every step can have "wait": seconds before it.
    Example: [{"selector": "#new"}, {"selector": "#name", "type": "Summer", "wait": 0.5}, {"selector": "#save", "wait": 1}].
    Returns the click log. Use headless=True when nobody needs to watch, for example while recording."""
    return _run(url, steps, style, seed, headless=headless, record=record)


def main():
    mcp.run()


if __name__ == "__main__":
    main()
