"""Drags and double clicks from the raw Bogazici sessions.

Training uses 16 of the 19 people, 3 choose the settings, and the dataset's 5 "external" people are held back.
Their sessions do not say who is who, so together they count as one user, EXTERNAL."""
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import N, split

HELD_FOR_MS = 3000
DOUBLE_MS, DOUBLE_PX = 500, 5


EXTERNAL = 2000


def roles(users):
    """(train, val, held back) masks. The split is always drawn from all 19 ids: a subset would give a different one."""
    ids = np.arange(1001, 1020)
    val, held = np.isin(users, ids[split(ids)[1]]), users == EXTERNAL
    return ~(val | held), val, held


def _presses(lines):
    """Yield (press, held moves, release, window) for each clean left press; each event is (ms, x, y)."""
    press, buf = None, []
    for l in lines:
        p = l.split(",", 5)
        try:
            t, x, y, b, s = float(p[0]) * 1000, int(float(p[1])), int(float(p[2])), p[3], p[4]
        except (ValueError, IndexError):
            continue
        if b == "Left" and s == "Pressed":
            press, buf = (t, x, y), []
        elif press and s == "Drag":
            buf.append((t, x, y))
        elif press and b == "Left" and s == "Released":
            yield press, buf, (t, x, y), (p[5].strip() if len(p) > 5 else "")
            press = None
        elif s != "Move":
            press = None


def _drag(press, held, release):
    """Path in a frame where press=(0,0) and release=(1,0), or None if it is not one aimed drag."""
    a = np.array([press, *held, release], float)
    v = a[-1, 1:] - a[0, 1:]
    D = np.hypot(*v)
    moved = np.flatnonzero(np.hypot(*np.diff(a[:, 1:], axis=0).T) > 0)
    if D < 20 or not len(moved):
        return None
    i, j = moved[0], moved[-1] + 1            # last still position, first final position
    a = a[i:j + 1]
    first = a[1, 0]                            # the first event that shows movement
    t = np.r_[first - min(1000 / 60, first - press[0]), a[1:, 0]]
    xy = a[:, 1:]
    frame = np.floor((t - t[0]) * 60 / 1000)
    keep = np.r_[np.diff(frame) > 0, True]
    keep[0] = True
    t, xy = t[keep], xy[keep]
    if len(t) < 6 or (np.diff(t) <= 0).any():
        return None
    T, lag, settle = t[-1] - t[0], t[0] - press[0], max(release[0] - t[-1], 0)
    if not 100 <= T <= HELD_FOR_MS or lag > 1500 or settle > 1500:
        return None
    if np.hypot(*np.diff(xy, axis=0).T).sum() > 3 * D:
        return None
    rel, c, s = (xy - xy[0]) / D, *(v / D)
    local = np.c_[rel @ [c, s], rel @ [-s, c]]
    tt = np.linspace(t[0], t[-1], N)
    return dict(path=np.c_[np.interp(tt, t, local[:, 0]), np.interp(tt, t, local[:, 1])], D=D,
                ang=np.arctan2(v[1], v[0]), T=T, lag=lag, settle=settle)


def _person(folder):
    u = EXTERNAL if folder.name == "external" else 1000 + int(folder.name.removeprefix("user"))
    drags, doubles = [], []
    for si, f in enumerate(sorted(folder.glob("*.z"))):
        ps = list(_presses(zlib.decompress(f.read_bytes()).decode("utf8", "replace").splitlines()[1:]))
        for press, held, rel, win in ps:
            d = _drag(press, held, rel)
            if d:
                drags.append(dict(d, user=u, session=si, window=win[:40]))
        near = [b[0][0] - a[2][0] <= DOUBLE_MS and b[0][0] >= a[2][0] and np.hypot(b[0][1] - a[0][1], b[0][2] - a[0][2]) <= DOUBLE_PX
                for a, b in zip(ps, ps[1:])]
        for k, ok in enumerate(near):
            if ok and not (k and near[k - 1]) and not (k + 1 < len(near) and near[k + 1]):      # not part of a triple click
                a, b = ps[k], ps[k + 1]
                if b[2][0] - b[0][0] > 500 or np.hypot(b[2][1] - b[0][1], b[2][2] - b[0][2]) > 5:
                    continue                      # second press held or dragged: selecting text, not a double click
                doubles.append(dict(hold1=a[2][0] - a[0][0], gap=b[0][0] - a[2][0], hold2=b[2][0] - b[0][0],
                                    dx=b[0][1] - a[2][1], dy=b[0][2] - a[2][2], user=u, session=si, window=b[3][:40]))
    return drags, doubles


def load(raw="data/raw", held_back=False):
    """(drags, doubles) as dicts of arrays. held_back: the external people instead of the 19 others."""
    raw = Path(raw)
    cache = raw / ("cache_gestures_external.npz" if held_back else "cache_gestures_v2.npz")
    if not (cache.exists() and cache.stat().st_mtime > Path(__file__).stat().st_mtime):
        folders = [raw / "boun/external"] if held_back else sorted((raw / "boun/sessions").glob("user*"))
        with ProcessPoolExecutor(3) as ex:
            R = list(ex.map(_person, folders))
        out = {}
        for i, name in enumerate(("drag", "double")):
            rows = [e for r in R for e in r[i]]
            out |= {f"{name}_{k}": np.array([e[k] for e in rows]) for k in rows[0]}
        np.savez(cache, **out)
    with np.load(cache) as z:
        return tuple({k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(n + "_")} for n in ("drag", "double"))
