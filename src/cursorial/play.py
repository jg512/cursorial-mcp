"""Play a demo live in YOUR OWN app on this computer. Other sites are refused by design."""
import base64
import difflib
import re
import shutil
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from playwright.sync_api import Error as PageError
from playwright.sync_api import TimeoutError as PageTimeout
from playwright.sync_api import sync_playwright

from .core import REF_SIZE, Mouse
from .render import act, overlay, probe, to_gif, track
from .rhythm import notch_curve

CURSOR_JS = """
addEventListener('DOMContentLoaded', () => {
  if (window.top !== window) return;
  const c = document.createElement('div');
  c.style.cssText = 'position:fixed;left:-99px;top:-99px;z-index:2147483647;pointer-events:none;transform-origin:0 0';
  c.innerHTML = '<svg width="20" height="30" viewBox="-2 -2 16 24"><path d="M0 0V17L4 13.2 6.8 19.6 9.4 18.5 6.7 12.3H12.2Z" fill="#141414" stroke="#fff" stroke-width="1.4"/></svg>';
  document.documentElement.append(c);
  const at = e => { c.style.left = e.clientX - 2 + 'px'; c.style.top = e.clientY - 2 + 'px'; };
  const ring = document.createElement('div');
  ring.style.cssText = 'position:absolute;left:-14px;top:-14px;width:30px;height:30px;border-radius:50%;border:2px solid #ffcd3c;background:#ffcd3c59;box-shadow:0 0 0 1px #1e1400;display:none';
  c.prepend(ring);
  let since = 0, off = 0;
  const down = () => { clearTimeout(off); since = performance.now(); ring.style.display = 'block'; };
  const up = () => { off = setTimeout(() => ring.style.display = 'none', Math.max(0, since + 90 - performance.now())); };
  for (const k of ['mousemove', 'dragover']) addEventListener(k, at, true);
  addEventListener('mousedown', down, true);
  for (const k of ['mouseup', 'dragend', 'drop']) addEventListener(k, up, true);
});
"""


# Chrome itself cannot resolve or reach any other host. This also covers redirects, frames and popups.
# Side effect: fonts or scripts your app loads from a CDN do not load either.
CHROME_ARGS = ["--disable-smooth-scrolling", "--lang=en-US", "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE localhost , EXCLUDE *.localhost , EXCLUDE 127.0.0.1 , EXCLUDE ::1 , EXCLUDE [::1]"]


def is_local(url):
    if re.search(r"[\\\s]", url):
        return False
    try:
        p = urlsplit(url)
    except ValueError:
        return False
    h = (p.hostname or "").lower()
    return p.scheme in ("http", "https") and "@" not in p.netloc and (
        h in ("localhost", "127.0.0.1", "::1") or h.endswith(".localhost"))


def _require_local(url):
    if not is_local(url):
        raise PermissionError(f"play_demo only works on localhost, not {url}")


def _check(page):
    """The page and every frame inside it must be local."""
    _require_local(page.url)
    for f in page.frames[1:]:
        u = f.url.removeprefix("blob:")
        if u and not u.startswith(("about:", "data:", "chrome-error:")):
            _require_local(u)


NOTCH_PX = 100     # how far one notch of a wheel moves a page in Chrome on Windows
FPS = 60           # of a recording
PAGE_LAG_MS = 33   # measured: a picture shows the mouse position from two screen refreshes earlier
STEP = """each step needs one of: "selector" or "x" and "y" (click there), "scroll_to" (selector), "scroll" (pixels, negative is up), "wait_for" (selector), "type" (text), "keys" ("Escape", "Control+A" or a list).
A click step can add "double": true, "hover": true, "select": "Option" (dropdowns) or "drag_to": {"selector": ...} / {"x":, "y":} / {"value":} (sliders).
"clear": true together with "type" replaces the old text"""
KNOWN = {"selector", "x", "y", "size", "double", "hover", "select", "drag_to", "scroll_to", "scroll", "wait_for", "timeout", "type", "clear", "keys", "wait"}


def _check_step(s):
    if isinstance(s, dict):
        to = s.get("drag_to") if isinstance(s.get("drag_to"), dict) else {}
        for d, known in ((s, KNOWN), (to, {"selector", "x", "y", "size", "value"})):
            for k in d:
                if k not in known:
                    near = difflib.get_close_matches(str(k), known, 1)
                    raise ValueError(f"unknown key {k!r} in {s}" + (f"; did you mean {near[0]!r}?" if near else f"; known keys: {', '.join(sorted(known))}"))
    ok = isinstance(s, dict) and ("selector" in s or {"x", "y"} <= set(s) or any(k in s for k in ("wait_for", "type", "scroll", "scroll_to", "keys")))
    ok = ok and sum(bool(s.get(k)) for k in ("double", "hover", "drag_to", "select")) <= 1
    to = s.get("drag_to") if ok else None
    if to is not None:
        ok = isinstance(to, dict) and ("selector" in to or {"x", "y"} <= set(to) or ("value" in to and "selector" in s))
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
    for d in (s, to or {}) if ok else ():
        ok = ok and ("x" in d) == ("y" in d) and all(num(d[k]) for k in ("x", "y", "value") if k in d)
    if ok and "scroll" in s:
        ok = num(s["scroll"]) and s["scroll"] != 0
    if ok and "keys" in s:
        keys = s["keys"] if isinstance(s["keys"], list) else [s["keys"]]
        ok = bool(keys) and all(isinstance(k, str) and k for k in keys)
    if ok and "clear" in s and "type" not in s:
        raise ValueError(f'"clear" needs "type": the new text, or "" to leave it empty; got {s}')
    ok = ok and ("select" not in s or ("selector" in s and isinstance(s["select"], (str, int))))
    if not ok:
        raise ValueError(f"{STEP}; got {s}")
    if not num(s.get("wait") or 0) or (s.get("wait") or 0) < 0:
        raise ValueError(f"wait must be 0 or more seconds, got {s}")


class Recorder:
    """Collects the page pictures Chrome sends, each with its time. The cursor is drawn on afterwards, at full frame rate."""

    def __init__(self, page, folder, size):
        self.dir, self.frames, self.size = Path(folder), [], size
        self.cdp = page.context.new_cdp_session(page)
        self.cdp.on("Page.screencastFrame", self._frame)
        self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": size[0], "maxHeight": size[1]})

    def _frame(self, e):
        f = self.dir / f"{len(self.frames):06}.jpg"
        f.write_bytes(base64.b64decode(e["data"]))
        self.frames.append((e["metadata"]["timestamp"] * 1000 - PAGE_LAG_MS, f.name))
        try:
            self.cdp.send("Page.screencastFrameAck", {"sessionId": e["sessionId"]})
        except PageError:            # the page is closing
            pass

    def stop(self):
        self.cdp.send("Page.stopScreencast")
        self.cdp.remove_listener("Page.screencastFrame", self._frame)

    def save(self, out, begin, end, plan, start, scale):
        """begin and end: epoch ms. plan: [(epoch ms, Motion)]."""
        if not self.frames:
            raise RuntimeError("Chrome sent no pictures")
        # the last picture before the start is what the page looked like then
        k = max([i for i, (t, _) in enumerate(self.frames) if t <= begin], default=0)
        fr = self.frames[k:]
        ts = [begin] + [t for t, _ in fr[1:] if t < end] + [end]
        lines = ["ffconcat version 1.0"]
        for (_, name), a, b in zip(fr, ts, ts[1:]):
            lines += [f"file {name}", f"duration {max(b - a, 1) / 1000:.6f}"]
        lines.append(lines[-2])
        lst = self.dir / "list.txt"
        lst.write_text("\n".join(lines))
        ms = np.arange(round((end - begin) * FPS / 1000)) * 1000 / FPS
        xy, down = track([(t - begin, m) for t, m in plan], start, ms)
        w, h = self.size
        overlay(lst, out, xy, down, ms, FPS, scale, ("-f", "concat", "-safe", "0"),
                f"fps={FPS},trim=end_frame={len(ms)},scale={w}:{h},")
        return down


def as_it_happened(mo, real):
    """The motion with its presses and releases at the times they really had, so the video shows a click when the page reacts to it.
    A stalled computer can make them late; the way there is stretched to fit."""
    planned = [x for d in mo.held for x in d]
    a = np.r_[0, min(mo.delay, planned[0]), planned]
    b = np.maximum.accumulate(np.r_[a[:2], real])
    keep = np.r_[True, np.diff(a) > 0]
    a, b = a[keep], b[keep]
    at = lambda t: np.where(np.asarray(t) > a[-1], t + b[-1] - a[-1], np.interp(t, a, b))
    downs = tuple(zip(real[::2], real[1::2]))
    return replace(mo, t=at(mo.t), press=real[0], release=real[-1], downs=downs)


def _box(page, sel, scroll=True):
    el = page.locator(sel).first
    try:
        if scroll:
            el.scroll_into_view_if_needed(timeout=10000)
        bb = el.bounding_box(timeout=10000)
    except PageTimeout:
        raise ValueError(f"{sel} was not found, is hidden, or never stands still (elements inside frames need x and y)") from None
    if not bb:
        raise ValueError(f"{sel} is not visible")
    return bb


def _wait_for(page, sel, seconds):
    try:
        page.locator(sel).first.wait_for(state="visible", timeout=1000 * seconds)
    except PageTimeout:
        raise ValueError(f"{sel} did not appear within {seconds} s") from None


INNER_JS = """e => {           // the nearest box around it that scrolls by itself, not counting the page
  const up = x => x.parentElement || (x.getRootNode() instanceof ShadowRoot ? x.getRootNode().host : null);
  for (let p = up(e); p && p !== document.scrollingElement && p !== document.body; p = up(p))
    if (/auto|scroll/.test(getComputedStyle(p).overflowY) && p.scrollHeight > p.clientHeight + 1) return p;
  return null; }"""
# where the page (or this box) is, how far it can go, and whether a wheel at this point would move it
SCROLL_JS = """([box, x, y]) => {
  const root = document.scrollingElement, r = box || root, up = x => x.parentElement || (x.getRootNode() instanceof ShadowRoot ? x.getRootNode().host : null);
  let e = document.elementFromPoint(x, y), h;
  while (e && e.shadowRoot && (h = e.shadowRoot.elementFromPoint(x, y)) && h !== e) e = h;
  const frame = !e || e.tagName === 'IFRAME';
  while (e && e !== root && e !== document.body && !(/auto|scroll/.test(getComputedStyle(e).overflowY) && e.scrollHeight > e.clientHeight + 1)) e = up(e);
  if (!e || e === document.body) e = root;
  return {y: r.scrollTop, max: r.scrollHeight - (box ? box.clientHeight : innerHeight), wheel: !frame && e === r}; }"""

# Chrome draws the list of a dropdown outside the page, where no recording can see it. So the page gets a stand-in for a moment.
SELECT_JS = """(e, want) => {
  if (!(e instanceof HTMLSelectElement)) return {error: 'is not a dropdown (<select>)'};
  if (e.multiple || e.size > 1) return {error: 'shows several options at once, which "select" cannot do'};
  const all = [...e.options], text = o => (o.label || o.text).trim();
  const i = all.indexOf(all.find(o => text(o) === String(want)) || all.find(o => o.value === String(want)));
  if (i < 0) return {error: `has no option ${JSON.stringify(want)}, only: ${all.map(text).join(', ')}`};
  if (all[i].disabled || e.disabled) return {error: `does not allow ${JSON.stringify(want)}`};
  e.addEventListener('mousedown', v => {
    v.preventDefault(); e.focus();
    const c = getComputedStyle(e), r = e.getBoundingClientRect(), host = document.createElement('div'), row = Math.max(26, Math.round(parseFloat(c.fontSize) * 1.9));
    const h = Math.min(all.length * row + 10, 320), below = r.bottom + 4 + h <= innerHeight || r.top < h;
    host.id = 'cursorial-list'; host.popover = 'manual';
    host.style.cssText = `all:initial;position:fixed;inset:auto;margin:0;padding:0;border:0;z-index:2147483646;left:${r.left}px;top:${below ? r.bottom + 4 : r.top - 4 - h}px`;
    const box = document.createElement('div'), dark = c.colorScheme.includes('dark') && !c.colorScheme.includes('light');
    box.style.cssText = `box-sizing:border-box;min-width:${r.width}px;max-height:${h}px;overflow-y:auto;padding:4px;border-radius:8px;border:1px solid ${dark ? '#555' : '#c4c4c4'};
      background:${dark ? '#2b2b2b' : '#fff'};color:${dark ? '#eee' : '#1c1c1c'};box-shadow:0 6px 22px #0003;font:${c.fontSize} ${c.fontFamily}`;
    all.forEach((o, k) => { const d = document.createElement('div'); d.textContent = text(o); d.dataset.i = k;
      d.style.cssText = `box-sizing:border-box;height:${row}px;line-height:${row}px;padding:0 12px;border-radius:5px;white-space:nowrap;cursor:default;` + (o.disabled ? 'opacity:.45' : k === e.selectedIndex ? 'font-weight:600' : '');
      d.onmouseenter = () => { d.style.background = dark ? '#3f5f8a' : '#dbe8fb'; }; d.onmouseleave = () => { d.style.background = ''; };
      box.append(d); });
    host.attachShadow({mode: 'open'}).append(box);
    for (const t of ['pointerdown', 'mousedown', 'pointerup', 'mouseup', 'click']) host.addEventListener(t, q => { q.stopPropagation(); q.preventDefault(); });
    (e.parentElement || e.parentNode).append(host); host.showPopover?.();
    window.__cursorialList = host;        // may sit inside a shadow root, where the document cannot find it
  }, {capture: true, once: true});
  return {i}; }"""


def launch(p, headless):
    """Installed Chrome or Edge first, then a Chromium that came with Playwright."""
    for channel in ("chrome", "msedge", None):
        try:
            return p.chromium.launch(channel=channel, headless=headless, args=CHROME_ARGS)
        except PageError as e:
            last = e
    raise RuntimeError("no browser found. Install Google Chrome, or run: cursorial install-browser") from last


ELEMENTS_JS = """most => {
  const q = 'a[href],button,input,select,textarea,summary,[role=button],[role=link],[role=tab],[role=menuitem],[role=checkbox],[role=switch],[role=slider],[role=option],[onclick],[draggable=true],[contenteditable=true]';
  const roots = [document];               // the page and every open shadow root in it; selectors of play look into those too
  for (const r of roots) for (const e of r.querySelectorAll('*')) if (e.shadowRoot) roots.push(e.shadowRoot);
  const one = s => { try { return roots.reduce((n, r) => n + r.querySelectorAll(s).length, 0) === 1; } catch { return false; } };
  const attr = (e, a) => e.hasAttribute(a) && `${e.localName}[${a}=${JSON.stringify(e.getAttribute(a))}]`;
  const name = e => {
    if (e.id && one('#' + CSS.escape(e.id))) return '#' + CSS.escape(e.id);
    for (const a of ['data-testid', 'data-test', 'name', 'aria-label', 'placeholder', 'href']) { const s = attr(e, a); if (s && one(s)) return s; }
    let s = '';
    for (let p = e; p && p !== document.documentElement; p = p.parentElement) {
      const top = p.parentNode instanceof ShadowRoot;
      if (p !== e && p.id && one('#' + CSS.escape(p.id))) return '#' + CSS.escape(p.id) + s;
      const i = [...p.parentNode.children].filter(o => o.localName === p.localName).indexOf(p) + 1;
      s = ` > ${p.localName}:nth-of-type(${i})` + s;
      if (top) return name(p.parentNode.host) + ' ' + s.slice(3);
    }
    return s.slice(3); };
  // things without a proper role still give themselves away by the hand they show
  const hand = e => /^(pointer|grab|move)$/.test(getComputedStyle(e).cursor);
  const all = roots.flatMap(r => [...r.querySelectorAll('*')]).filter(e => e.matches(q) || (hand(e) && !(e.parentElement && hand(e.parentElement)) && !e.closest(q))).filter(e => { const r = e.getBoundingClientRect(), c = getComputedStyle(e);
    return r.width > 1 && r.height > 1 && c.visibility === 'visible' && e.type !== 'hidden'; });
  return {title: document.title, found: all.length, elements: all.slice(0, most).map(e => { const r = e.getBoundingClientRect();
    const text = (e.getAttribute('aria-label') || e.innerText || e.labels?.[0]?.innerText || e.placeholder || e.title || '').trim().replace(/\\s+/g, ' ').slice(0, 60);
    const o = {selector: name(e), kind: e.localName === 'input' ? 'input ' + e.type : e.getAttribute('role') || (e.matches(q) ? e.localName : getComputedStyle(e).cursor === 'pointer' ? 'clickable' : 'draggable'), text};
    if (e.disabled) o.disabled = true;
    if (e.type === 'range') o.range = [+(e.min || 0), +(e.max || 100)];
    if (e.type === 'checkbox' || e.type === 'radio') o.checked = e.checked;
    else if (e.localName === 'select') { o.text = (e.getAttribute('aria-label') || e.labels?.[0]?.firstChild?.textContent || '').trim().slice(0, 60);
      o.value = e.selectedOptions[0]?.text.trim(); o.options = [...e.options].slice(0, 30).map(x => x.text.trim()); }
    else if (/^(input|textarea)$/.test(e.localName) && e.type !== 'password' && e.value) o.value = e.value.slice(0, 60);
    if (r.top >= innerHeight || r.bottom <= 0) o.needs_scrolling = true;
    return o; })}; }"""


def _middle(b):
    return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2


SLIDER_JS = """e => { if (!(e instanceof HTMLInputElement) || e.type !== 'range') return null;
  const c = getComputedStyle(e), lo = +(e.min || 0), hi = Math.max(lo, +(e.max || 100)), old = c.appearance === 'slider-vertical';
  const vertical = old || c.writingMode !== 'horizontal-tb';
  return {px: vertical ? e.offsetHeight : e.offsetWidth, value: +e.value, lo, hi, step: e.step === 'any' ? (hi - lo) / 100 : +(e.step || 1), vertical, back: old || c.direction === 'rtl'}; }"""


def _slider(page, sel):
    return page.locator(sel).first.evaluate(SLIDER_JS)


def _knob(page, sel, sl, value):
    """Where the slider's knob is at this value, and its size."""
    b, knob = _box(page, sel, scroll=False), 16
    f = (value - sl["lo"]) / ((sl["hi"] - sl["lo"]) or 1)
    f = 1 - f if sl["back"] else f
    x, y = _middle(b)
    if sl["vertical"]:
        return (x, b["y"] + knob / 2 + f * (b["height"] - knob)), (min(knob, b["width"]), knob)
    return (b["x"] + knob / 2 + f * (b["width"] - knob), y), (knob, min(knob, b["height"]))


def _set_exactly(page, sel, want):
    """The mouse lands within a pixel or two; on a fine slider the arrow keys do the rest, like a person would."""
    sl = _slider(page, sel)
    steps = round((want - sl["value"]) / sl["step"]) if sl["step"] else 0
    if abs(want - sl["value"]) <= 4 * (sl["hi"] - sl["lo"]) / max(sl["px"], 1):          # 4 px: too small to be seen
        for _ in range(abs(steps)):
            page.keyboard.press("ArrowUp" if steps > 0 else "ArrowDown")
    got = _slider(page, sel)["value"]
    if abs(got - want) > sl["step"] + 1e-9:
        raise ValueError(f"slider {sel} ended at {got:g} instead of {want:g}")
    return got


BOTH_JS = """([a, b]) => {        // bring the point between both to the middle of every scrolling box around them
  const mid = e => { const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; };
  for (let p = a.parentElement; p; p = p.parentElement) {
    const root = p === document.scrollingElement;
    if (!p.contains(b) || !(p.scrollHeight > p.clientHeight || p.scrollWidth > p.clientWidth)) continue;
    const [ax, ay] = mid(a), [bx, by] = mid(b), [cx, cy] = root ? [innerWidth / 2, innerHeight / 2] : mid(p);
    p.scrollBy({left: (ax + bx) / 2 - cx, top: (ay + by) / 2 - cy, behavior: 'instant'}); } }"""


def _aim(page, s, viewport):
    """(target, size, drop target, drop size, slider) for a step, all measured after the last scrolling."""
    sel, to = s.get("selector"), s.get("drag_to") or {}
    sl = _slider(page, sel) if sel and to and _box(page, sel, False) else None
    if "value" in to:
        if not sl:
            raise ValueError(f"{sel} is not a slider")
        if not sl["lo"] <= to["value"] <= sl["hi"]:
            raise ValueError(f"slider {sel} goes from {sl['lo']:g} to {sl['hi']:g}, not to {to['value']:g}")
    inside = lambda p: 0 <= p[0] < viewport[0] and 0 <= p[1] < viewport[1]
    sels = [x for x in (to.get("selector"), sel) if x]
    fixed = "x" in s or "x" in to                            # points are places in the window: scrolling would move the rest
    for x in sels:
        _box(page, x, scroll=not (fixed and to))

    def place(d):
        if "selector" in d:
            b = _box(page, d["selector"], False)
            return _middle(b), (b["width"], b["height"])
        return (d["x"], d["y"]), d.get("size", REF_SIZE)

    def measure():
        at = _knob(page, sel, sl, sl["value"]) if sl else place(s)
        drop = (_knob(page, sel, sl, to["value"])[0], (3, 3)) if "value" in to else place(to) if to else (None, None)
        return at, drop

    def free():
        """Nothing lies on top of the places we want to use."""
        return (not sel or _hits(page, sel, at[0])) and ("selector" not in to or _hits(page, to["selector"], drop[0]))

    at, drop = measure()
    if not free() or not all(inside(q[0]) for q in (at, drop) if q[0] is not None):
        if len(sels) == 2 and page.locator(sels[0]).count() and page.locator(sels[1]).count():
            page.evaluate(BOTH_JS, [page.locator(x).first.element_handle() for x in sels])
        elif sel and not (fixed and to):     # under a sticky header, or cut off by a scrolling box
            page.locator(sel).first.evaluate("e => e.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'})")
        at, drop = measure()
    at, size = at
    for p, d in ((at, s), (drop[0], to)):
        if p is not None and not inside(p):
            raise ValueError(f"{d.get('selector') or [round(float(v)) for v in p]} is outside the {viewport[0]}x{viewport[1]} window"
                             + ("; start and target of a drag must both be visible at once" if to else ""))
    return at, size, *drop, sl


HIT_JS = """(e, [x, y, drag]) => {
  let h = e.getRootNode().elementsFromPoint(x, y);
  if (drag) h = h.filter(o => {          // what is being carried does not count as covering the drop target
    if (drag.source && drag.source.contains(o)) return false;
    const r = drag.carried && drag.carried.contains(o) && drag.carried.getBoundingClientRect();
    return !(r && Math.hypot(r.x - drag.x, r.y - drag.y) > 5); });
  h = h[0];
  return !!h && (e === h || e.contains(h) || (!drag && h.closest('label')?.control === e)); }"""


# Asking the page right before a press would make the press late. So we ask a moment earlier and leave a guard in the page,
# which stops a press or click that lands on something else because the page moved in that last moment.
GUARD_JS = """(e, own) => {
  const box = () => { const r = e.getBoundingClientRect(); return [r.x, r.y]; };
  const g = window.__cursorial = {miss: false, start: box()}, types = ['pointerdown', 'mousedown', 'pointerup', 'mouseup', 'click', 'dblclick'];
  const f = v => { const h = v.composedPath()[0], on = v.composedPath().includes(e) || (h.closest && h.closest('label')?.control === e);
    const [x, y] = box(), away = Math.hypot(x - g.start[0], y - g.start[1]) > 2;
    if (!on && (v.type.endsWith('down') || (own && v.type === 'click' && away && e.isConnected))) g.miss = true;
    if (g.miss) { v.preventDefault(); v.stopImmediatePropagation(); } };
  types.forEach(t => addEventListener(t, f, true));
  g.off = () => types.forEach(t => removeEventListener(t, f, true)); }"""


def _guard(page, sel, own):
    try:
        page.locator(sel).first.evaluate(GUARD_JS, own, timeout=2000)
    except PageTimeout:
        raise ValueError(f"{sel} disappeared just before it was clicked") from None


def _missed(page, end=False):
    """Did the guard have to step in? end: also take it away."""
    try:
        return bool(page.evaluate("end => { const g = window.__cursorial; if (g && end) { g.off(); delete window.__cursorial; } return !!g && g.miss; }", end))
    except PageError:                    # the click opened another page: it did land
        return False


def _hits(page, sel, xy, drag=None):
    """Is this element really the top one at this point, right now?"""
    try:
        return bool(page.locator(sel).first.evaluate(HIT_JS, [float(xy[0]), float(xy[1]), drag], timeout=2000))
    except PageTimeout:
        return False


def _carried(page, sel, xy):
    """Halfway through a drag: the source and whatever is under the cursor, which may be a copy that travels along."""
    src = page.locator(sel).first.element_handle(timeout=2000) if sel and page.locator(sel).count() else None
    top = page.evaluate_handle("([x, y]) => document.elementFromPoint(x, y)", [float(v) for v in xy]).as_element()
    b = (top.bounding_box() if top else None) or {"x": 0, "y": 0}
    return {"source": src, "carried": top, "x": b["x"], "y": b["y"]}


def play(url, steps, style="normal", seed=None, viewport=(1280, 720), headless=False, linger=1.0, record=None, scale=1.5,
         inspect=0, locale="en-US"):
    """Run steps in your own app, see STEP. Every step can have "wait": seconds before it.

    record: path of a new .mp4 or .gif to save the demo to. The cursor is drawn into the video, not into the window, then.
    locale: language of the browser, so that dates and numbers look the same on every computer.
    inspect: return up to this many clickable elements of the page as it is after the last step."""
    _require_local(url)
    for s in steps:
        _check_step(s)
    if record is not None:
        record = Path(record).resolve()
        if record.suffix.lower() not in (".mp4", ".gif"):
            raise ValueError("record must be a path that ends in .mp4 or .gif")
        if record.exists():
            raise FileExistsError(f"{record} exists; choose another name")
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            raise RuntimeError("recording needs ffmpeg, which was not found on the PATH")
        if viewport[0] % 2 or viewport[1] % 2:
            raise ValueError("recording needs an even width and height")
    mouse, log, scrolls, plan, rec, video, seen, blocked = Mouse(style, seed), [], [], [], None, None, None, []
    with tempfile.TemporaryDirectory() as td, sync_playwright() as p:
        b = launch(p, headless)
        try:
            ctx = b.new_context(viewport={"width": viewport[0], "height": viewport[1]}, locale=locale)

            def gate(r):
                if r.request.is_navigation_request() and not is_local(r.request.url):
                    blocked.append(r.request.url[:200])
                    return r.abort()
                r.continue_()

            ctx.route("**/*", gate)
            if not record:
                ctx.add_init_script(CURSOR_JS)
            page = ctx.new_page()
            try:
                page.goto(url)
            except PageError as e:
                if "ERR_CONNECTION_REFUSED" in str(e) or "ERR_EMPTY_RESPONSE" in str(e):
                    raise RuntimeError(f"nothing answers at {url}. Is your app running, and is the port right?") from None
                raise
            _check(page)
            first = pos = np.array(viewport, float) / 2
            page.mouse.move(*pos)
            if record:
                rec = Recorder(page, td, viewport)
                page.wait_for_timeout(300)               # until the first picture is there
            epoch, begin = time.time() * 1000, time.perf_counter()
            clock = lambda: (time.perf_counter() - begin) * 1000        # ms since the demo began

            def idle(until):
                """Wait while still handling the page, so that no picture is late."""
                while (left := until - clock()) > 0:
                    if left > 3:
                        page.wait_for_timeout(min(left - 2, 50))
                    else:
                        time.sleep(left / 1000)

            def moved(sel, before):
                """Is it still there, but somewhere else? Menus that close or open on the press are fine and do not count."""
                now = page.locator(sel).first.bounding_box(timeout=2000) if before and page.locator(sel).count() else None
                return bool(now) and np.hypot(now["x"] - before["x"], now["y"] - before["y"]) > 2

            def follow(sel, spot, carried):
                """Still over the drop target? If it moved (browsers scroll boxes during a drag), carry on to where it is now."""
                for left in (3, 2, 1, 0):
                    if _hits(page, sel, spot, carried):
                        return True, spot
                    b = _box(page, sel, scroll=False)
                    if not left or not (0 <= _middle(b)[0] < viewport[0] and 0 <= _middle(b)[1] < viewport[1]):
                        return False, spot
                    m = mouse.move(spot, _middle(b), (b["width"], b["height"]), bounds=viewport)
                    k, t0 = np.searchsorted(m.t, m.press, "right"), clock() - m.delay      # no pause: the hand is already moving
                    end = float(m.t[k - 1])
                    plan.append((epoch + t0, replace(m, downs=((m.delay, end),), press=m.delay, release=end)))
                    while (now := clock() - t0) < end:
                        _check(page)
                        page.mouse.move(*m.at(now)[0])
                        idle(t0 + min(now + 8, end))
                    spot = m.xy[k - 1]
                    page.mouse.move(*spot)
                return False, spot

            def scroll(dy, pos, box=None):
                """Turn the wheel until the page (or this box in it) has moved by dy pixels, notch by notch like a finger does."""
                where = [box, float(pos[0]), float(pos[1])]
                at = page.evaluate(SCROLL_JS, where)
                way = round(min(max(at["y"] + dy, 0), max(at["max"], 0)) - at["y"])
                if not way:
                    raise ValueError("the page cannot scroll any further in that direction")
                n = max(1, round(abs(way) / NOTCH_PX))
                turns, t0, sent = np.array(mouse.hands.scroll(n)), clock(), 0
                end = turns[-1] + float(mouse.model.w["sc_curve_ms"])
                while sent != way:
                    _check(page)
                    now = clock() - t0
                    want = way if now >= end else round(way / n * float(notch_curve(mouse.model.w, now - turns).sum()))
                    if want != sent:
                        if at["wheel"]:
                            page.mouse.wheel(0, want - sent)
                        else:               # the cursor is over a list that would take the wheel for itself
                            page.evaluate("([box, d]) => (box || document.scrollingElement).scrollBy({top: d, behavior: 'instant'})", [box, want - sent])
                        sent = want
                    idle(t0 + now + 1000 / FPS)
                idle(clock() + 60)
                got = round(page.evaluate(SCROLL_JS, where)["y"] - at["y"])
                if not got:
                    raise ValueError("the page did not scroll")
                scrolls.append({"t": round(t0 / 1000, 3), "by": got, "notches": n})

            def bring(sels, pos, always=False):
                """Scroll until these elements can be seen, if they are not already. Returns where the cursor is then."""
                for x in sels:                          # inside a list that scrolls by itself?
                    b = _box(page, x, scroll=False)
                    inner = page.locator(x).first.evaluate_handle(INNER_JS).as_element()
                    ib = inner and inner.bounding_box()
                    if not ib or (b["y"] >= ib["y"] - 1 and b["y"] + b["height"] <= ib["y"] + ib["height"] + 1):
                        continue
                    if len(sels) > 1:
                        return pos                      # both ends of a drag have to fit: left to _aim
                    if ib["y"] < 0 or ib["y"] + min(ib["height"], 0.8 * viewport[1]) > viewport[1]:        # first the list itself
                        at = page.evaluate(SCROLL_JS, [None, float(pos[0]), float(pos[1])])
                        dy = ib["y"] + ib["height"] / 2 - 0.45 * viewport[1] if ib["height"] < 0.8 * viewport[1] else ib["y"] - 40
                        if abs(min(max(at["y"] + dy, 0), max(at["max"], 0)) - at["y"]) >= 20:
                            scroll(dy, pos)
                            ib = inner.bounding_box()
                    lo, hi = max(ib["y"], 0), min(ib["y"] + ib["height"], viewport[1])
                    if hi - lo < 10:
                        return pos
                    if not (ib["x"] < pos[0] < ib["x"] + ib["width"] and lo < pos[1] < hi):
                        pos = attempt({"x": ib["x"] + ib["width"] / 2, "y": (lo + hi) / 2, "size": min(ib["width"], hi - lo), "hover": True}, pos)[1]
                    b = _box(page, x, scroll=False)
                    at = page.evaluate(SCROLL_JS, [inner, float(pos[0]), float(pos[1])])
                    dy = b["y"] + b["height"] / 2 - (lo + hi) / 2
                    if abs(min(max(at["y"] + dy, 0), max(at["max"], 0)) - at["y"]) >= 1:
                        scroll(dy, pos, inner)
                    return pos
                for _ in range(3):                      # pages that load more while scrolling need another try
                    bs = [_box(page, x, scroll=False) for x in sels]
                    top, bottom = min(b["y"] for b in bs), max(b["y"] + b["height"] for b in bs)
                    if not always and top >= 0 and bottom <= viewport[1]:
                        break
                    at = page.evaluate(SCROLL_JS, [None, float(pos[0]), float(pos[1])])
                    dy = (top + bottom) / 2 - 0.45 * viewport[1] if bottom - top < 0.8 * viewport[1] else top - 40
                    if abs(min(max(at["y"] + dy, 0), max(at["max"], 0)) - at["y"]) < 20:
                        break
                    scroll(dy, pos)
                    always = False
                return pos

            def attempt(s, pos):
                """Carry out one mouse step. (False, position) if the element was not under the cursor when it mattered."""
                sel, to_sel = s.get("selector"), (s.get("drag_to") or {}).get("selector")
                target, size, to, to_size, slider = _aim(page, s, viewport)
                if slider and "value" in s["drag_to"] and np.hypot(*np.subtract(to, target)) < 6:
                    to = None                       # already there: only click the knob
                c = {"double": s.get("double")} | ({"to": to, "to_size": to_size} if to is not None else {})
                _check(page)
                mo = act(mouse, pos, target, size, c, bounds=viewport)
                # the same way without any click: for hovering, and if the target turns out to have moved
                k = np.searchsorted(mo.t, mo.press, "right")
                only = replace(mo, t=mo.t[:k], xy=mo.xy[:k], press=np.inf, release=float(mo.t[k - 1]), downs=((np.inf, np.inf),))
                if s.get("hover"):
                    mo = only
                t0 = clock()
                todo = [] if s.get("hover") else [(x, k, n) for n, d in enumerate(mo.held, 1) for k, x in zip(("down", "up"), d)]
                if todo and (sel or to_sel):
                    if sel:
                        todo.append((mo.press - 45, "aim", 0))
                    todo += [(max(d + 1, u - 25), "look", 0) for d, u in mo.held]
                    todo.sort(key=lambda x: x[0])
                real, last, carried, pressed_at, shifted = [], float(mo.t[-1]), None, None, None
                plan.append((epoch + t0, mo))
                idle(t0 + mo.delay)
                while todo or clock() - t0 < last:
                    now = clock() - t0
                    if todo and now >= todo[0][0]:
                        when, kind, n = todo.pop(0)
                        _check(page)
                        if kind == "aim":
                            spot = mo.at(mo.press)[0]
                            if not _hits(page, sel, spot):
                                page.mouse.move(*spot)
                                plan[-1] = (epoch + t0, only)
                                return False, spot
                            _guard(page, sel, to is None)
                            pressed_at = page.locator(sel).first.bounding_box(timeout=2000)
                            continue
                        spot = mo.at(when)[0] if shifted is None else shifted
                        if kind == "look":
                            if to_sel:
                                ok, new = follow(to_sel, mo.xy[-1], carried)
                                if not ok:
                                    raise ValueError(f"{to_sel} was covered or had moved when the drag arrived, so nothing was dropped; "
                                                     "use x and y if the page moves things around during a drag")
                                shifted = new
                            elif to is None and moved(sel, pressed_at) and not _hits(page, sel, spot):
                                ok, shifted = follow(sel, spot, None)      # it slid away under the pressed button: let go on it
                                if not ok:
                                    raise ValueError(f"{sel} moved away while it was being pressed, so it was not clicked")
                            continue
                        page.mouse.move(*spot)           # exactly on the planned spot before each press or release
                        getattr(page.mouse, kind)(click_count=n)
                        real.append(clock() - t0)
                        continue
                    if mo.t[1] <= now < last:
                        _check(page)
                        page.mouse.move(*mo.at(now)[0])
                        if to_sel and carried is None and now > (mo.press + last) / 2:
                            carried = _carried(page, sel, mo.at(now)[0])
                    idle(t0 + min([now + 8] + [x[0] for x in todo[:1]]) if now < last else t0 + todo[0][0])
                if sel and not s.get("hover") and _missed(page, end=True):
                    if len(real) > 2 or to is not None:
                        raise ValueError(f"the page moved while {sel} was being pressed, so this step did not work")
                    plan[-1] = (epoch + t0, only)
                    return False, mo.xy[-1]
                pos = mo.xy[-1] if shifted is None else shifted
                _check(page)
                page.mouse.move(*pos)
                if s.get("hover"):
                    return not sel or _hits(page, sel, pos), pos
                plan[-1] = (epoch + t0, as_it_happened(mo, real))
                x, y = mo.at(mo.press)[0]
                e = {"t": round((t0 + real[0]) / 1000, 3), "x": round(float(x), 1), "y": round(float(y), 1),
                     "planned_press_ms": round(mo.press), "actual_press_ms": round(real[0])}
                if s.get("double"):
                    e["double"] = True
                if to is not None:
                    e |= {"to": [round(float(v), 1) for v in pos], "to_t": round((t0 + real[-1]) / 1000, 3)}
                if slider and "value" in s["drag_to"]:
                    e["value"] = _set_exactly(page, sel, s["drag_to"]["value"])
                log.append(e)
                return True, pos

            def write(text):
                """Every key goes down and up at its own time; quick typists press the next one before letting go."""
                keys, t0 = mouse.hands.type(text), clock()
                todo = sorted([(d, 1, i) for i, (d, _) in enumerate(keys)] + [(u, 0, i) for i, (_, u) in enumerate(keys)])
                for when, down, i in todo:
                    idle(t0 + when)
                    _check(page)
                    key = {"\n": "Enter", "\t": "Tab"}.get(text[i], text[i])
                    if len(key) > 1 or " " <= key <= "~":
                        (page.keyboard.down if down else page.keyboard.up)(key)
                    elif down:                          # not on a US keyboard, for example an umlaut
                        page.keyboard.insert_text(key)

            def carry_out(s, pos):
                """One mouse step with everything around it. Returns where the cursor is then."""
                to = s.get("drag_to") or {}
                if "selector" in s and "x" not in to:
                    pos = bring([s["selector"]] + [to[k] for k in ("selector",) if k in to], pos)
                for _ in range(3):                      # the page may move while the cursor is on its way: then aim again
                    done, pos = attempt(s, pos)
                    if done:
                        return pos
                raise ValueError(f"{s['selector']} is covered by something else or keeps moving, so it was not clicked")

            def choose(s, pos):
                """Open a dropdown and click one of its options."""
                sel = s["selector"]
                _box(page, sel, scroll=False)
                r = page.locator(sel).first.evaluate(SELECT_JS, s["select"])
                if "error" in r:
                    raise ValueError(f"{sel} {r['error']}")
                pos = carry_out({"selector": sel}, pos)
                pos = carry_out({"selector": f"#cursorial-list [data-i='{r['i']}']"}, pos)
                page.evaluate("() => { window.__cursorialList?.remove(); delete window.__cursorialList; }")
                page.locator(sel).first.select_option(index=r["i"], timeout=3000)
                log[-1]["selected"] = str(s["select"])
                return pos

            def press(keys):
                for k in keys if isinstance(keys, list) else [keys]:
                    _check(page)
                    down, up = mouse.hands.type("a")[0]
                    try:
                        page.keyboard.press(k, delay=up - down)
                    except PageError as e:
                        raise ValueError(f"{k!r} is not a key. Examples: Enter, Escape, ArrowDown, Control+A") from e
                    idle(clock() + 120)

            for s in steps:
                if s.get("wait"):
                    idle(clock() + 1000 * s["wait"])
                if "wait_for" in s:
                    _wait_for(page, s["wait_for"], s.get("timeout", 15))
                if "scroll_to" in s:
                    pos = bring([s["scroll_to"]], pos, always=True)
                    there = _box(page, s["scroll_to"], scroll=False)
                    if there["y"] >= viewport[1] or there["y"] + there["height"] <= 0:
                        raise ValueError(f"could not scroll to {s['scroll_to']}")
                if "scroll" in s:
                    scroll(s["scroll"], pos)
                if "selector" in s or "x" in s:
                    if "selector" in s and not any(k in s for k in ("select", "type", "hover", "keys", "drag_to")):
                        _box(page, s["selector"], scroll=False)
                        if page.locator(s["selector"]).first.evaluate("e => e instanceof HTMLSelectElement && !e.multiple && e.size < 2"):
                            raise ValueError(f'{s["selector"]} is a dropdown; say which option: {{"selector": "{s["selector"]}", "select": "..."}}')
                    pos = (choose if "select" in s else carry_out)(s, pos)
                if s.get("clear"):
                    press(["ControlOrMeta+A"] + ([] if s["type"] else ["Backspace"]))
                if "keys" in s and "type" not in s:
                    press(s["keys"])
                if "type" in s:
                    write(str(s["type"]).replace("\r\n", "\n"))
                    if "keys" in s:
                        press(s["keys"])
            idle(clock() + 1000 * linger)
            end = clock()
            if inspect:
                seen = page.evaluate(ELEMENTS_JS, inspect)
            if rec:
                rec.stop()
        finally:
            b.close()
        if rec:
            record.parent.mkdir(parents=True, exist_ok=True)
            mp4 = record if record.suffix.lower() == ".mp4" else Path(td) / "demo.mp4"
            rec.save(mp4, epoch, epoch + end, plan, first, scale)
            w, h, fps, dur = probe(mp4)
            if mp4 != record:
                w, h, fps = to_gif(mp4, record)
            video = {"file": str(record), "width": w, "height": h, "fps": fps, "duration_s": round(dur, 2), "run_s": round(end / 1000, 2),
                     "page_pictures": len(rec.frames)}
    return {"clicks": log} | ({"scrolls": scrolls} if scrolls else {}) | ({"page": seen} if seen else {}) | (
        {"not_opened": sorted(set(blocked)), "note": "the app tried to open these, but only localhost is allowed"} if blocked else {}) | ({"video": video} if video else {})
