"""Runtime: generate cursor motion with numpy only (no torch needed)."""
import math
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .rhythm import Hands

MODEL = Path(__file__).resolve().parent / "weights" / "motion.npz"
# A persona is 4 habits (movement time, pause before click, hold, start delay)
# plus how regular the person is in each of them.
# Unit: how much people differ from each other (+1 = slower/longer than about 84% of people).
STYLES = {"calm": (1.2, 0.7, 0.5, 0.5), "normal": (0, 0, 0, 0), "fast": (-1.2, -0.7, -0.5, -0.5)}
MAX_RUSH = 2.0             # at most this much faster than the quickest real people
MAX_DELAY, MAX_DWELL = 1200, 600        # ms. A demo cursor does not sit and think for seconds
TRIES = 16                 # paths drawn at once; the first one that looks right is used
FITTS_MS_PER_BIT = 100.0   # textbook-range value, NOT learned: the dataset has no target sizes
REF_SIZE = 40.0            # size (px) at which no size correction is applied


def min_jerk(n):
    s = np.linspace(0, 1, n)
    return np.c_[10 * s**3 - 15 * s**4 + 6 * s**5, np.zeros(n)]


def silu(x):
    return x / (1 + np.exp(-np.clip(x, -60, 60)))


def hesitation(t, xy):
    """Longest stall in the middle of a move (ms) and number of clear speed peaks, as a viewer sees it at 60 fps."""
    tt = np.arange(t[0], t[-1], 1000 / 60)
    st = np.hypot(np.diff(np.interp(tt, t, xy[:, 0])), np.diff(np.interp(tt, t, xy[:, 1])))
    if len(st) < 6:
        return 0.0, 0
    cum = np.cumsum(st) / max(st.sum(), 1e-9)
    run = best = 0
    for slow in (st < 0.05 * st.max()) & (cum > 0.1) & (cum < 0.9):
        run = run + 1 if slow else 0
        best = max(best, run)
    k = np.convolve(st, [0.25, 0.5, 0.25], "same")
    return best * 1000 / 60, int(((k[1:-1] > k[:-2]) & (k[1:-1] >= k[2:]) & (k[1:-1] > 0.25 * k.max())).sum())


class TooTight(ValueError):
    """The requested click time is not humanly possible."""


@dataclass
class Motion:
    t: np.ndarray        # ms, starts at 0 = moment the instruction is given
    xy: np.ndarray       # px
    press: float         # ms
    release: float       # ms
    delay: float         # ms standing still before the first movement
    rushed: bool = False # True if the time limit forced it to be faster than people normally are
    downs: tuple = ()    # every (press, release) in ms; empty means just the one above

    @property
    def held(self):
        """All times the button is down. release is always the last one's end."""
        return self.downs or ((self.press, self.release),)

    def at(self, ms):
        return np.c_[np.interp(ms, self.t, self.xy[:, 0]), np.interp(ms, self.t, self.xy[:, 1])]

    def sampled(self, hz=60):
        """Evenly timed points up to the button release."""
        ms = np.append(np.arange(0, self.release, 1000 / hz), self.release)
        return ms, self.at(ms)


class Model:
    def __init__(self, path=MODEL):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} missing. Train it: uv run python -m cursorial.lab.train")
        with np.load(path) as z:
            self.w = {k: z[k].astype(np.float32) for k in z.files}
        self.parts = {}

    # --- conditions -------------------------------------------------------
    def base_cond(self, D, ang, persona, src=None):
        src = int(self.w["default_src"]) if src is None else src
        lo, hi = self.w["logD_range"]
        return np.c_[(np.clip(np.log(np.maximum(D, 1)), lo, hi) - self.w["logD_ms"][0]) / self.w["logD_ms"][1],
                     np.sin(ang), np.cos(ang), np.full(len(D), src), persona[:, 0]]

    def random_persona(self, rng, n, src=None):
        return rng.choice(self.w[f"personas{int(self.w['default_src']) if src is None else src}"], n)

    # --- timing: mixture of Gaussians over log(T, dwell, hold, delay) -----
    def timing(self, cond, persona, rng):
        w = self.w
        src = int(cond[0, 3])
        h = np.c_[cond[:, :4], persona[:, 3]]              # personal habits are added below, not learned by the net
        for i in range(2):
            h = silu(h @ w[f"tm{i}w"].T + w[f"tm{i}b"])
        o = h @ w["tm2w"].T + w["tm2b"]
        n, K, d = len(cond), int(w["tm_K"]), 4
        logit, mu, tri = o[:, :K], o[:, K:K + K * d].reshape(n, K, d), o[:, K + K * d:].reshape(n, K, -1)
        k = np.argmax(logit + rng.gumbel(size=logit.shape), 1)
        r = np.arange(n)
        L = np.zeros((n, d, d))
        il = np.tril_indices(d)
        L[:, il[0], il[1]] = tri[r, k]
        di = np.arange(d)
        L[:, di, di] = np.exp(np.clip(L[:, di, di], -4, 3))
        z = mu[r, k] + np.einsum("nij,nj->ni", L, rng.standard_normal((n, d)))
        z = z * w["tm_std"] * np.exp(persona[:, 4:]) + w["tm_mean"] + persona[:, :4] * w["persona_sd"][src]
        v = np.clip(np.exp(z) - w["tm_off"], w["tm_lo"], w["tm_hi"])
        moving = rng.random(n) < w["dwell_atom"][src]          # some clicks happen before the hand has stopped
        v[moving, 1] = rng.uniform(0, 1, moving.sum())
        return v

    def limit(self, name, D):
        return float(self.w[name][np.searchsorted(self.w["bins"], D)])

    # --- drags and double clicks: separate weights, see train_gestures.py ---
    def head(self, pre, logD, habit, rng):
        """n draws of the times in ms: (lag, T, settle) for dg_, (gap, second hold) for db_."""
        w, n = self.w, len(logD)
        if pre + "p" not in w:
            raise ValueError("this model has no drag and double click part; run cursorial.lab.train_gestures")
        p = w[pre + "p"].astype(float)
        k = rng.choice(len(p), n, p=p / p.sum())
        z = w[pre + "mu"][k] + np.einsum("nij,nj->ni", w[pre + "L"][k], rng.standard_normal((n, w[pre + "mu"].shape[1])))
        typical = np.stack([np.polyval(f, logD) for f in w[pre + "fit"].astype(float)], 1)
        return np.exp(typical + habit + z) - w[pre + "off"]

    def drag_paths(self, D, ang, T, rng, steps=10):
        w = self.w
        c = [(np.clip(np.log(x), *w["dg_range"][i]) - w["dg_ms"][i, 0]) / w["dg_ms"][i, 1] for i, x in enumerate((D, T))]
        return self._integrate(np.c_[c[0], np.sin(ang), np.cos(ang), c[1]].astype(np.float32), rng, steps, True, "dg_")

    # --- motion: flow matching in PCA space of (path - smooth base path) ---
    def _vel(self, x, t, c, pre=""):
        w = self.w if not pre else self._part(pre)
        f = np.exp(np.linspace(0, math.log(200), 16)) * t
        e = np.broadcast_to(np.r_[np.sin(f), np.cos(f)].astype(np.float32), (len(x), 32))
        cc = np.c_[c, e]
        h = x @ w["fl_inw"].T + w["fl_inb"]
        for i in range(int(w["fl_blocks"])):
            m = h.mean(1, keepdims=True)
            a = (h - m) / np.sqrt(((h - m) ** 2).mean(1, keepdims=True) + 1e-5)
            s, b = np.split(cc @ w[f"fl{i}cw"].T + w[f"fl{i}cb"], 2, 1)
            a = silu((a * (1 + s) + b) @ w[f"fl{i}aw"].T + w[f"fl{i}ab"])
            h = h + a @ w[f"fl{i}bw"].T + w[f"fl{i}bb"]
        return h @ w["fl_outw"].T + w["fl_outb"]

    def _part(self, pre):
        if pre not in self.parts:
            self.parts[pre] = {k[len(pre):]: v for k, v in self.w.items() if k.startswith(pre)}
        return self.parts[pre]

    def paths(self, cond, T, rng, steps=24, fix=True):
        w = self.w
        lT = np.clip(np.log(T), *w["logT_range"])
        c = np.c_[cond, (lT - w["logT_ms"][0]) / w["logT_ms"][1], np.ones(len(cond))].astype(np.float32)
        return self._integrate(c, rng, steps, fix)

    def _integrate(self, c, rng, steps, fix, pre=""):
        w = self.w if not pre else self._part(pre)
        x = rng.standard_normal((len(c), w["pca"].shape[0]), dtype=np.float32)
        ts = np.linspace(0, 1, steps + 1)
        for a, b in zip(ts[:-1], ts[1:]):       # Heun integration
            k1 = self._vel(x, a, c, pre)
            a, b = float(a), float(b)
            x = x + (b - a) / 2 * (k1 + self._vel(x + (b - a) * k1, b, c, pre))
        n = int(self.w["N"])
        res = ((x * w["pca_std"]) @ w["pca"] + w["pca_mean"]).reshape(-1, n, 2)
        p = min_jerk(n) + res
        if not fix:
            return p
        # endpoint fix: spread any leftover error over the path so both ends are exact
        s = np.linspace(0, 1, n)[None, :, None]
        return p - (p[:, :1] * (1 - s) + (p[:, -1:] - np.array([1.0, 0.0])) * s)

    def sample(self, D, ang, rng, persona=None, src=None):
        """Batch sampling. Returns paths (local frame) and [T, dwell, hold, delay] in ms."""
        D, ang = np.atleast_1d(D).astype(float), np.atleast_1d(ang).astype(float)
        pe = self.random_persona(rng, len(D), src) if persona is None else np.broadcast_to(persona, (len(D), 8))
        c = self.base_cond(D, ang, pe, src)
        tm = self.timing(c, pe, rng)
        return self.paths(c, tm[:, 0], rng), tm


@lru_cache(maxsize=4)
def _load(path, mtime):
    return Model(path)


def load_model(path=MODEL):
    """Read the file once; a retrained model is picked up because its time stamp changes."""
    p = Path(path)
    return _load(p, p.stat().st_mtime) if p.exists() else Model(p)


class Mouse:
    """A cursor with a consistent personality. Same seed gives the same motion."""

    def __init__(self, style="normal", seed=None, path=MODEL):
        if style not in STYLES:
            raise ValueError(f"style must be one of {sorted(STYLES)}")
        self.model, self.rng = load_model(path), np.random.default_rng(seed)
        self.rng2 = np.random.default_rng(None if seed is None else [seed, 1])     # drags and double clicks
        self.hands = Hands(self.model.w, STYLES[style][0], np.random.default_rng(None if seed is None else [seed, 2]))     # keys and wheel
        self.style = np.array(STYLES[style], float)
        # the style, plus a bit of one real person's habits; fixed for the life of this cursor
        who = self.model.random_persona(self.rng, 1)[0]
        self.persona = np.r_[STYLES[style], 0, 0, 0, 0] + 0.4 * who
        self.who = int(np.abs(self.model.w[f"personas{int(self.model.w['default_src'])}"] - who).sum(1).argmin())

    def aim(self, center, size, rng=None):
        """Pick a click point inside the target, usually near the middle."""
        size = np.broadcast_to(np.asarray(size, float), (2,))
        off = np.clip((rng or self.rng).normal(0, 0.14, 2), -0.35, 0.35) * size
        return np.asarray(center, float) + off

    def _habit(self, pre, style):
        """The same real person's habits as for clicks, plus the style."""
        w = self.model.w
        return (style * w[pre + "sd"] + 0.4 * w[pre + "habits"][self.who]).astype(float) if pre + "sd" in w else 0.0

    def double(self, start, target, size=REF_SIZE, bounds=None, max_press_ms=None):
        """Move to the target and double click it. The cursor stays still in between, like 9 of 10 real ones."""
        q = self.model.head("db_", np.zeros(64), self._habit("db_", self.style[[1, 2]]), self.rng2)
        m = self.move(start, target, size, bounds, max_press_ms)
        # systems only accept a second press within about 500 ms of the first
        room = min(400.0, 460.0 - (m.release - m.press))
        ok = np.flatnonzero((q[:, 0] >= 40) & (q[:, 0] <= room) & (q[:, 1] >= 30) & (q[:, 1] <= 300))
        gap, hold = q[ok[0]].astype(float) if len(ok) else (max(40.0, min(80.0, room)), 90.0)
        second = m.release + gap
        return replace(m, release=second + hold, downs=((m.press, m.release), (second, second + hold)))

    def drag(self, start, source, target, size=REF_SIZE, to_size=REF_SIZE, bounds=None, max_press_ms=None, drop_ms=None):
        """Move to source, press, carry it to target and let go.

        drop_ms: time from press to release. The nearest natural timing is stretched to fit exactly."""
        center, to_size = np.asarray(target, float), np.broadcast_to(np.asarray(to_size, float), (2,))
        if not (np.isfinite(center).all() and np.isfinite(to_size).all() and (to_size > 0).all()):
            raise ValueError("the drag target needs finite coordinates and a positive size")
        m = self.move(start, source, size, bounds, max_press_ms)
        a, b = m.xy[-1], self.aim(center, to_size, self.rng2)
        if bounds is not None:
            b = np.clip(b, 0, np.asarray(bounds, float) - 1)
        v = b - a
        D, ang = np.hypot(*v), np.arctan2(v[1], v[0])
        if D < 2:
            raise ValueError("a drag needs two different places")
        q = np.maximum(self.model.head("dg_", np.full(64, np.log(max(D, 20))), self._habit("dg_", self.style[[1, 0, 1]]), self.rng2), 0)
        tmin = self.model.limit("dg_min_T", D)
        q[:, 1] = np.maximum(q[:, 1], tmin)
        bits = np.log2(D / max(to_size.min(), 4) + 1) - np.log2(D / REF_SIZE + 1)
        extra = np.clip(FITTS_MS_PER_BIT * bits, -0.3 * q[:, 1], q[:, 1])
        over = (np.maximum(q[:, 1] + extra - min(1800, 900 + D), 0) + np.maximum(q[:, 0] - 350, 0) + np.maximum(q[:, 2] - 500, 0)
                + np.maximum(40 - q[:, 2], 0))
        rushed = m.rushed
        if drop_ms is None:
            i = int(np.argmin(over))
        else:
            total = q.sum(1) + extra
            i = int(np.argmin(np.abs(np.log(total / max(drop_ms, 1)))))
            f = drop_ms / total[i]
            if (q[i, 1] + extra[i]) * f < tmin / MAX_RUSH:
                raise TooTight(f"only {drop_ms:.0f} ms to drag {D:.0f} px")
            q[i] *= f; extra[i] *= f; rushed |= bool(f < 0.67)
        lag, T, settle = q[i].astype(float)
        ps = self.model.drag_paths(np.full(TRIES, D), np.full(TRIES, ang), np.full(TRIES, T), self.rng2)
        R = np.array([[v[0], v[1]], [-v[1], v[0]]])
        s = np.linspace(0, 1, ps.shape[1])
        t = m.press + lag + T * s + extra[i] * s**2
        xy = a + self._pick(ps, a, R, t, D, bounds, self.model.limit("dg_max_step", D)) @ R
        if bounds is not None:
            xy = np.clip(xy, 0, np.asarray(bounds, float) - 1)
        drop = float(t[-1] + settle) if drop_ms is None else m.press + float(drop_ms)
        return replace(m, t=np.r_[m.t, t], xy=np.r_[m.xy, xy], release=drop, downs=((m.press, drop),), rushed=rushed)

    def _pick(self, ps, start, R, t, D, bounds, cap=None):
        """First drawn path that looks like someone who knows where to click; otherwise the least bad one.

        Real people also take detours when distracted. That is human, but looks wrong in a demo, so the
        limits here are deliberately stricter than the data. evaluate.py scores the model without them.
        """
        far = 1.5 if D > 150 else 2.0           # short moves are naturally less straight
        cap, bad = cap or self.model.limit("max_step", D), []
        for p in ps:
            xy = start + p @ R
            tt = np.append(np.arange(t[0], t[-1], 1000 / 60), t[-1])
            steps = np.hypot(*np.diff(np.c_[np.interp(tt, t, xy[:, 0]), np.interp(tt, t, xy[:, 1])], axis=0).T)
            step = steps.max()
            arrive = steps[-4:-1].max() / step if len(steps) > 6 else 0.0      # still racing just before the stop?
            wander = np.hypot(*np.diff(p, axis=0).T).sum()
            back = (np.maximum.accumulate(p[:, 0]) - p[:, 0]).max()
            out = 0.0
            if bounds is not None:                  # leaving the picture would look like sliding along its edge
                b = np.asarray(bounds, float) - 1
                out = max(0.0, (-xy).max(), (xy - b).max())
            # swinging back by a third of the way is rare in real people and looks odd in a demo;
            # half a pixel of tolerance outside; much more than the direct way is a detour
            stall, peaks = hesitation(t, xy)
            score = max(0, stall - 85) / 100 + max(0, peaks - 3) / 2 + max(0, step / cap - 1) + max(0, wander / far - 1) + max(0, back - 0.2) + max(0, arrive - 0.4) + max(0, out - 0.5)
            if score == 0:
                return p
            bad.append(score)
        return ps[int(np.argmin(bad))]

    def move(self, start, target, size=REF_SIZE, bounds=None, max_press_ms=None):
        """max_press_ms: the click must happen this soon. Picks a naturally quick motion if possible."""
        start, center = np.asarray(start, float), np.asarray(target, float)
        size = np.broadcast_to(np.asarray(size, float), (2,))
        if not (np.isfinite(start).all() and np.isfinite(center).all() and np.isfinite(size).all()):
            raise ValueError("coordinates and size must be finite numbers")
        if (size <= 0).any():
            raise ValueError("size must be positive")
        end = self.aim(center, size)
        if bounds is not None:
            end = np.clip(end, 0, np.asarray(bounds, float) - 1)
        v = end - start
        D, ang = np.hypot(*v), np.arctan2(v[1], v[0])
        W = max(size.min(), 4)
        bits = np.log2(D / W + 1) - np.log2(D / REF_SIZE + 1)
        pe = np.repeat(self.persona[None], 64, 0)
        c = self.model.base_cond(np.full(64, max(D, 1)), np.full(64, ang), pe)
        tm = self.model.timing(c, pe, self.rng)
        # small target: extra time, large target: less. The path itself is drawn for the plain time,
        # because the model links long times with wandering.
        extra = np.clip(FITTS_MS_PER_BIT * bits, -0.4 * tm[:, 0], tm[:, 0]) if D >= 2 else -tm[:, 0]
        # of the 64 drawn timings use the first that suits a demo: no long waiting, no crawling
        slowest = min(1400, 800 + D)
        over = np.maximum(tm[:, 0] + extra - slowest, 0) + np.maximum(tm[:, 3] - MAX_DELAY, 0) + np.maximum(tm[:, 1] - MAX_DWELL, 0)
        i, rushed = int(np.argmin(over)), False         # argmin returns the first 0
        if max_press_ms is not None:
            need = 20 + (self.model.limit("min_T", D) / MAX_RUSH if D >= 2 else 0)
            if max_press_ms < need:
                raise TooTight(f"only {max_press_ms:.0f} ms to move {D:.0f} px and click, at least {need:.0f} ms are needed")
            total = tm[:, 0] + extra + tm[:, 1] + tm[:, 3]
            ok = np.flatnonzero(total <= max_press_ms)
            if len(ok):
                i = ok[np.argmin(over[ok])]
            else:                                   # nobody is that quick: no waiting, short pause, faster move
                i, rushed = int(np.argmin(total)), True
                tm[i, 3], tm[i, 1] = 0, min(tm[i, 1], 20)
                left = max_press_ms - tm[i, 1]
                if D >= 2 and tm[i, 0] + extra[i] > left:
                    tm[i, 0], extra[i] = left, 0
        T, dwell, hold, delay = tm[i].astype(float)
        if D < 2:                                   # already there: just click
            t, xy = np.array([0.0, delay]), np.array([start, start])
        else:
            ps = self.model.paths(c[:TRIES], np.full(TRIES, T), self.rng, steps=10)
            R = np.array([[v[0], v[1]], [-v[1], v[0]]])
            s = np.linspace(0, 1, ps.shape[1])
            t = delay + T * s + extra[i] * s**2     # the extra time goes mostly into the final approach
            xy = start + self._pick(ps, start, R, t, D, bounds) @ R
            t, xy = np.r_[0.0, t], np.r_[[start], xy]
            if bounds is not None:
                xy = np.clip(xy, 0, np.asarray(bounds, float) - 1)
        press = t[-1] + dwell
        return Motion(t, xy, float(press), float(press + hold), float(delay), rushed)
