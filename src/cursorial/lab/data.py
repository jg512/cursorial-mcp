"""Turn raw mouse recordings into single "move to a point and click it" examples."""
import csv
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

N = 64            # path points, evenly spaced in time from first movement to last
PAUSE_MS = 250    # standing still this long means a new movement has started


def _rows(path):
    out = []
    with open(path, newline="") as f:
        next(f)
        for t, b, s, x, y in csv.reader(f):
            out.append((int(t), b, s, int(x), int(y)))
    return out


def _movements(rows):
    """Yield (t, xy, press_t, release_t, delay, is_click) for each movement that ends in a button press.

    Moves towards a drag or a right click are real aimed movements too, so they are kept for
    learning motion, but is_click is False and they are not used for click timing."""
    last_release, buf = None, []
    i = 0
    while i < len(rows):
        t, b, s, x, y = rows[i]
        if s == "Move":
            buf.append((t, x, y))
        elif b in ("Left", "Right") and s == "Pressed":
            j = i + 1
            while j < len(rows) and rows[j][2] == "Drag":
                j += 1
            if j >= len(rows) or rows[j][1:3] != (b, "Released"):
                buf, last_release, i = [], None, j
                continue
            rel = rows[j]
            if buf:
                click = b == "Left" and np.hypot(rel[3] - x, rel[4] - y) <= 5
                pts = np.array(buf + ([(t, x, y)] if (x, y) != buf[-1][1:] else []), float)
                cut = np.flatnonzero(np.diff(pts[:, 0]) >= PAUSE_MS)
                k = cut[-1] + 1 if len(cut) else 0
                before = pts[k - 1, 0] if k else last_release
                if before is not None:
                    yield pts[k:, 0], pts[k:, 1:], t, rel[0], pts[k, 0] - before, click
            buf, last_release, i = [], rel[0], j
        else:  # stray event: do not join movements across it
            buf, last_release = [], None
        i += 1


KEYS = ("path", "D", "ang", "T", "dwell", "hold", "delay", "user", "click", "cal", "src")
SAPI, BOUN = 0, 1          # click game in a browser / everyday desktop use


DRIVER_HOLD = (205, 229)    # ms. In BOUN many holds pile up at ~216 ms: the device driver, not a person


def _examples(rows, **tags):
    """Turn events into examples in a frame where start=(0,0), target=(1,0)."""
    for t, xy, press, release, delay, click in _movements(rows):
        # common rate for all sources: at most one position per 1/60 s, the last one
        frame = np.floor((t - t[0]) * 60 / 1000)
        keep = np.r_[np.diff(frame) > 0, True]
        keep[0] = True
        t, xy = t[keep], xy[keep]
        if len(t) < 6 or (np.diff(t) <= 0).any():
            continue
        v = xy[-1] - xy[0]
        D, T = np.hypot(*v), t[-1] - t[0]
        if D < 20 or not 100 <= T <= 2500 or press < t[-1] or release <= press:
            continue
        if press - t[-1] > 1500 or (click and release - press > 500) or not 0 <= delay <= 3000:
            continue
        if np.hypot(*np.diff(xy, axis=0).T).sum() > 3 * D:   # wandering, not aiming
            continue
        if tags["src"] == BOUN and DRIVER_HOLD[0] <= release - press <= DRIVER_HOLD[1]:
            click = False              # keep the movement, do not learn the click timing
        rel, c, s = (xy - xy[0]) / D, *(v / D)
        local = np.c_[rel @ [c, s], rel @ [-s, c]]
        tt = np.linspace(t[0], t[-1], N)
        path = np.c_[np.interp(tt, t, local[:, 0]), np.interp(tt, t, local[:, 1])]
        yield dict(path=path, D=D, ang=np.arctan2(v[1], v[0]), T=T, dwell=press - t[-1], hold=release - press,
                   delay=delay, click=click, **tags)


def _sapi(f):
    return list(_examples(_rows(f), user=int(f.parent.name.removeprefix("user")), cal="1min" in f.name, src=SAPI))


def _boun(folder, clicks=900, others=450, lines=400_000):
    """A capped number of movements per person, spread over sessions. Window names are ignored."""
    out, n = [], [0, 0]
    for f in sorted(folder.glob("*.z")):
        rows = []
        for l in zlib.decompress(f.read_bytes()).decode("utf8", "replace").splitlines()[1:lines]:
            p = l.split(",", 5)
            try:
                rows.append((float(p[0]) * 1000, p[3], p[4], int(float(p[1])), int(float(p[2]))))
            except (ValueError, IndexError):
                continue
        rows.sort(key=lambda r: r[0])
        got = [0, 0]
        for e in _examples(rows, user=1000 + int(folder.name.removeprefix("user")), cal=False, src=BOUN):
            k = 0 if e["click"] else 1
            if n[k] < (clicks, others)[k] and got[k] < (300, 150)[k]:
                out.append(e); n[k] += 1; got[k] += 1
    c = [e for e in out if e["click"]]
    for e in c[:len(c) // 4]:       # first quarter: used to measure habits, never for scoring
        e["cal"] = True
    return out


def load(raw="data/raw"):
    raw = Path(raw)
    cache = raw / "cache_v2.npz"
    if cache.exists() and cache.stat().st_mtime > Path(__file__).stat().st_mtime:
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    with ProcessPoolExecutor(4) as ex:
        ex_ = list(ex.map(_sapi, sorted((raw / "sapimouse").rglob("*.csv")), chunksize=16))
        ex_ += list(ex.map(_boun, sorted((raw / "boun/sessions").glob("user*"))))
    out = {k: np.array([e[k] for part in ex_ for e in part]) for k in KEYS}
    np.savez(cache, **out)
    return out


def split(users, seed=0):
    """Split by person, so tests use people the model never saw. Every 1000 ids are one source."""
    parts = {"test": [], "val": []}
    for src, n_te, n_va in ((SAPI, 24, 12), (BOUN, 5, 3)):
        u = np.unique(users[users // 1000 == src])
        u = np.random.default_rng(seed).permutation(u)
        parts["test"] += list(u[:n_te]); parts["val"] += list(u[n_te:n_te + n_va])
    test, val = np.isin(users, parts["test"]), np.isin(users, parts["val"])
    return ~(test | val), val, test
