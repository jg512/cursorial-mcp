"""Learn typing rhythm (KeyRecs) and wheel rhythm (AdSERP) and store them beside the motion weights, which stay untouched.

    python -m cursorial.lab.train_rhythm --out models/motion.npz              train and score on the people used for choosing
    python -m cursorial.lab.train_rhythm --out models/motion.npz --held-back  one final score on the held-back people
"""
import argparse
import collections
import csv
import io
import zipfile
from pathlib import Path

import numpy as np

from ..core import MODEL
from .gaps import gap
from ..rhythm import ALPHA, KEYS, kind, raw_flick, raw_flicks, raw_typing

Q = np.linspace(0, 1, 41)
FLICK_MS, READ_MS = 250, 1000       # a longer gap starts a new flick; an even longer one is reading
SIZES = 12


def people(ids, n, seed=0):
    """Split by person: (train, choosing, held back)."""
    p = np.random.default_rng(seed).permutation(sorted(ids))
    return set(p[2 * n:]), set(p[n:2 * n]), set(p[:n])


# --- typing -----------------------------------------------------------------

def key_char(k):
    return k if len(k) == 1 else " " if k == "Space" else None


def read_keys(raw):
    """{person: [(characters, interval ms, hold ms)]}: stretches of plain typing without a correction or a control key."""
    out, cur, prev = collections.defaultdict(list), None, None
    with open(Path(raw) / "keyrecs/free-text.csv", encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            a, b = key_char(r["key1"]), key_char(r["key2"] or "")
            try:
                hold, dd = float(r["DU.key1.key1"]) * 1000, float(r["DD.key1.key2"]) * 1000
            except (TypeError, ValueError):
                a = None
            who = (r["participant"], r["session"])
            if a is None or b is None or not 10 <= hold <= 500 or not 0 < dd <= 2000:
                cur = None
                continue
            if cur is None or prev != (who, a):
                cur = ([a], [0.0], [hold])
                out[r["participant"]].append(cur)
            cur[0].append(b); cur[1].append(dd); cur[2][-1] = hold; cur[2].append(np.nan)
            prev = (who, b)
    return {p: [("".join(c), np.array(g), np.array(h)) for c, g, h in v if len(c) >= 5] for p, v in out.items()}


def rows(text):
    k = [KEYS.index(kind(c)) for c in text]
    return np.array([a * len(KEYS) + b for a, b in zip(k, k[1:])]), np.array(k)


def table(x, fallback):
    return np.quantile(x, Q) if len(x) >= 60 else fallback


def fit_keys(D):
    from ..rhythm import pairs
    R, K, P, G, H, U = [], [], [], [], [], []
    for u, (p, v) in enumerate(sorted(D.items())):
        for text, g, h in v:
            r, k = rows(text)
            R.append(r); K.append(k[:-1]); P.append(pairs(text)); G.append(np.log(g[1:])); H.append(np.log(h[:-1])); U.append(np.full(len(r), u))
    first = np.cumsum([0] + [len(r) for r in R])[:-1]
    R, K, P, G, H, U = map(np.concatenate, (R, K, P, G, H, U))
    nk, n = len(KEYS), U.max() + 1
    whole = np.median(G)
    mid = np.array([np.median(G[R == r]) if (R == r).sum() >= 60 else whole for r in range(nk * nk)])
    speed, pair = np.zeros(n), np.zeros(len(ALPHA)**2)
    for _ in range(5):                                       # person and letter pair in turns
        speed = np.array([np.median((G - mid[R] - np.where(P >= 0, pair[P], 0))[U == u]) for u in range(n)])
        rest = G - mid[R] - speed[U]
        for q in np.unique(P[P >= 0]):
            x = rest[P == q]
            pair[q] = np.median(x) * len(x) / (len(x) + 30)
    mid = mid + speed.mean(); speed = speed - speed.mean()
    rest = G - mid[R] - speed[U] - np.where(P >= 0, pair[P], 0)
    spread = np.array([np.subtract(*np.percentile(rest[U == u], [75, 25])) for u in range(n)]); spread /= np.median(spread)
    rest = rest / spread[U]
    g_all = np.quantile(rest, Q)
    gaps = np.stack([table(rest[R == r], g_all) for r in range(nk * nk)])
    hold = np.array([np.median(H[U == u]) for u in range(n)]); hold_mid = hold.mean(); hold -= hold_mid
    hr = H - hold[U]
    holds = np.stack([table(hr[K == k], np.quantile(hr, Q)) for k in range(nk)])

    def rho(x):                                              # link between neighbours, on ranks so outliers do not matter
        r = np.argsort(np.argsort(x)) / len(x)
        a = np.ones(len(x) - 1, bool); a[first[1:] - 1] = False
        return np.corrcoef(r[:-1][a], r[1:][a])[0, 1]
    return dict(ky_mid=mid, ky_gap=gaps, ky_pair=pair, ky_hold=holds, ky_rho=np.array([rho(rest), rho(hr)]),
                ky_people=np.c_[speed, hold, spread])


def key_stats(texts):
    """Columns: interval, hold, overlap (hold minus interval, above 0 when the next key goes down first)."""
    return np.concatenate([np.c_[g[1:], h[:-1], h[:-1] - g[1:]] for _, g, h in texts])


def sample_keys(w, D, rng):
    """The same texts as the real people, each piece typed by a random training person."""
    out = []
    for v in D.values():
        for text, _, _ in v:
            who = w["ky_people"][rng.integers(len(w["ky_people"]))]
            out.append((text, *raw_typing(w, text, who, rng)))
    return out


# --- scrolling --------------------------------------------------------------

def read_wheel(raw):
    """{person: [(times of the notches, [(ms, page position)])]}, one entry per page visit."""
    out = collections.defaultdict(list)
    with zipfile.ZipFile(Path(raw) / "adserp/mouse-movement-data.zip") as z:
        for n in sorted(x for x in z.namelist() if x.endswith(".csv")):
            ev = [r for r in csv.reader(io.StringIO(z.read(n).decode("utf8", "replace"))) if len(r) > 3]
            w = np.array([float(r[0]) for r in ev if r[3] == "wheel"])
            s = np.array([(float(r[0]), float(r[2])) for r in ev if r[3] == "scroll"])
            if len(w) > 1:
                out[Path(n).name.split("-")[0]].append((w, s))
    return {p: v for p, v in out.items() if sum(len(w) for w, _ in v) >= 100}


def flicks(visits):
    """(gaps per flick as lists, flick sizes, pauses between flicks that are not reading)."""
    G, P = [], []
    for w, _ in visits:
        d = np.diff(w)
        G += [np.diff(c) for c in np.split(w, np.flatnonzero(d > FLICK_MS) + 1)]
        P += d[(d > FLICK_MS) & (d <= READ_MS)].tolist()
    return G, np.array([len(g) + 1 for g in G]), np.array(P)


def curve(D, ms=200, n=25):
    """How the page follows a single notch: the middle one of all notches with nothing else around them."""
    t, C = np.linspace(0, ms, n), []
    for v in D.values():
        for w, s in v:
            for i, a in enumerate(w):
                if (i and a - w[i - 1] < 400) or (i + 1 < len(w) and w[i + 1] - a < 400):
                    continue
                m = (s[:, 0] >= a - 1) & (s[:, 0] < a + 350) if len(s) else np.zeros(0, bool)
                before = s[s[:, 0] < a - 1] if len(s) else s
                if m.sum() >= 8 and len(before):
                    y = np.abs(s[m][:, 1] - before[-1, 1])
                    if 90 < y[-1] < 130:
                        C.append(np.interp(t, np.r_[0, s[m][:, 0] - a], np.r_[0, y / y[-1]]))
    c = np.maximum.accumulate(np.median(C, 0))
    return c / c[-1], ms, len(C)


def fit_wheel(D):
    F = [flicks(v) for _, v in sorted(D.items())]
    logs = [np.log(np.maximum(np.concatenate(g), 8)) for g, _, _ in F]
    whole = np.median(np.concatenate(logs))
    quick = np.array([np.median(x) - whole for x in logs])
    by = collections.defaultdict(list)
    for (g, _, _), q in zip(F, quick):
        for x in g:
            if len(x):
                by[min(len(x) + 1, 6)].append(np.log(np.maximum(x, 8)) - q)
    pause = [np.log(p) for _, _, p in F]
    pm = np.median(np.concatenate(pause))
    slow = np.array([(np.median(p) - pm) * len(p) / (len(p) + 20) if len(p) else 0 for p in pause])
    size = np.stack([np.bincount(np.minimum(s, SIZES) - 1, minlength=SIZES) / len(s) for _, s, _ in F])
    a = np.concatenate([x[:-1] for g, _, _ in F for x in g if len(x) > 1]); b = np.concatenate([x[1:] for g, _, _ in F for x in g if len(x) > 1])
    rk = lambda x: np.argsort(np.argsort(x))
    c, ms, n = curve(D)
    print("single notches behind the page curve:", n)
    return dict(sc_gap=np.stack([np.quantile(np.concatenate(by[k]), Q) for k in range(2, 7)]), sc_rho=np.corrcoef(rk(a), rk(b))[0, 1],
                sc_pause=np.quantile(np.concatenate([p - q for p, q in zip(pause, slow)]), Q), sc_size=size, sc_curve=c, sc_curve_ms=ms,
                sc_people=np.c_[quick, slow, np.arange(len(F))], sc_weight=np.array([len(s) for _, s, _ in F]))


def wheel_stats(D):
    F = [flicks(v) for v in D.values()]
    return [np.concatenate([x for g, _, _ in F for x in g]), np.concatenate([s for _, s, _ in F]).astype(float), np.concatenate([p for _, _, p in F])]


def sample_wheel(w, D, rng):
    G, S, P = [], [], []
    for i in rng.choice(len(w["sc_people"]), 300, p=w["sc_weight"] / w["sc_weight"].sum()):     # as in the data: who scrolls more, counts more
        who = w["sc_people"][i]
        s, p = raw_flicks(w, 40, who, rng)
        G += [np.minimum(raw_flick(w, int(n), who, rng), FLICK_MS) for n in s]; S.append(s); P.append(np.clip(p, FLICK_MS, READ_MS))
    return [np.concatenate(G), np.concatenate(S).astype(float), np.concatenate(P)]


# --- scoring ----------------------------------------------------------------

def score(name, cols, real, fake, floor, flat=None):
    ok_all, gs, fs = [], [], []
    for k, c in enumerate(cols):
        g, lim = gap(real[k], fake[k]), min(.15, max(.05, 1.5 * floor[k]))
        a, b = np.median(real[k]), np.median(fake[k])
        m = b / a - 1
        good = g <= lim and abs(m) <= .15
        ok_all.append(good); gs.append(g); fs.append(gap(real[k], np.full(100, np.median(flat[k]))))
        print(f"{'PASS' if good else 'FAIL'}  {name} {c}: gap {g:.3f} <= {lim:.3f} (people among themselves {floor[k]:.3f}, steady {fs[-1]:.3f}); "
              f"median {b:.0f} vs real {a:.0f} ({m:+.0%})")
    r = np.mean(fs) / np.mean(gs); ok_all.append(r >= 3)
    print(f"{'PASS' if r >= 3 else 'FAIL'}  {name}: {r:.1f}x closer to people than a steady rhythm")
    return all(ok_all)


def floors(D, n, stats):
    ids, out, rng = sorted(D), [], np.random.default_rng(1)
    for _ in range(20):
        q = rng.permutation(ids)
        a, b = stats({p: D[p] for p in q[:n]}), stats({p: D[p] for p in q[n:2 * n]})
        out.append([gap(x, y) for x, y in zip(a, b)])
    return np.mean(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw"); ap.add_argument("--base", default=str(MODEL)); ap.add_argument("--out", required=True)
    ap.add_argument("--held-back", action="store_true", help="score on the held-back people; meant for one final run")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    K, W = read_keys(a.raw), read_wheel(a.raw)
    ks, ws = people(K, 15), people(W, 7)
    part = lambda D, s: {p: D[p] for p in sorted(s)}
    kt, wt = part(K, ks[0]), part(W, ws[0])
    print(f"typing: {len(K)} people, {len(kt)} for training with {sum(len(t) for v in kt.values() for t, _, _ in v)} keys; "
          f"wheel: {len(W)} people, {len(wt)} for training with {sum(len(w) for v in wt.values() for w, _ in v)} notches")
    with np.load(a.base) as z:
        w = {k: z[k] for k in z.files if not k.startswith(("ky_", "sc_"))}
    w |= fit_keys(kt) | fit_wheel(wt)
    np.savez(a.out, **{k: np.asarray(v, np.float32) for k, v in w.items()})
    w = {k: np.asarray(v, float) for k, v in w.items()}
    ke, we = part(K, ks[2 if a.held_back else 1]), part(W, ws[2 if a.held_back else 1])
    st = lambda D: key_stats([t for v in D.values() for t in v]).T
    one = score("typing", ("interval", "hold"), st(ke)[:2], key_stats(sample_keys(w, ke, rng)).T[:2], floors(kt, len(ke), st), st(kt))
    r, f, fl = st(ke)[2], key_stats(sample_keys(w, ke, rng)).T[2], floors(kt, len(ke), st)[2]
    lim = min(.15, max(.05, 1.5 * fl)); g = gap(r, f)
    print(f"{'PASS' if g <= lim else 'FAIL'}  typing overlap: gap {g:.3f} <= {lim:.3f}; next key down before this one is up: {(f > 0).mean():.0%} vs real {(r > 0).mean():.0%}")
    two = score("scrolling", ("time between notches", "notches per flick", "pause between flicks"), wheel_stats(we), sample_wheel(w, we, rng),
                floors(wt, len(we), wheel_stats), wheel_stats(wt))
    print("all passed" if one and two and g <= lim else "something failed", "->", a.out)


if __name__ == "__main__":
    main()
