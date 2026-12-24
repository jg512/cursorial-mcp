"""Measure how real drags and double clicks look: against people, and what a viewer gets. Limits: docs/acceptance-v2.md."""
import argparse

import numpy as np

from ..core import MODEL, STYLES, Model, Mouse, hesitation
from .data import N
from .evaluate import as_recorded, features, gap
from .gestures import load, roles
from ..render import timeline, track
from .train_gestures import DOUBLE, DOUBLE_OFF, DRAG, DRAG_OFF, Head, capped, usable


def frames(t, xy):
    tt = np.append(np.arange(t[0], t[-1], 1000 / 60), t[-1])
    return np.hypot(np.diff(np.interp(tt, t, xy[:, 0])), np.diff(np.interp(tt, t, xy[:, 1])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--held-back", action="store_true", help="score on the 5 external people; meant for one final run")
    a = ap.parse_args()
    rng, m, rows = np.random.default_rng(0), Model(a.model), []

    def check(name, val, ok, limit=""):
        rows.append((name, bool(ok))); print(f"{'PASS' if ok else 'FAIL'}  {name}: {val}  {limit}", flush=True)

    g, d = load()
    X, XD = load(held_back=True) if a.held_back else (g, d)
    gu, du = usable(g, d); xu, xdu = usable(X, XD)
    size, train = 5 if a.held_back else 3, {}
    pick = 2 if a.held_back else 1
    for name, e, ok, z, zok, cols, off, deg, tol in (("double", d, du, XD, xdu, DOUBLE, DOUBLE_OFF, 0, .15), ("drag", g, gu, X, xu, DRAG, DRAG_OFF, 2, .20)):
        tr = roles(e["user"])[0]
        Y = lambda q, i: np.stack([q[c][i] for c in cols], 1)
        people, fl, r1 = np.unique(e["user"][tr & ok]), [], np.random.default_rng(1)
        for _ in range(20):
            q = r1.permutation(people)
            A, B = (np.flatnonzero(ok & np.isin(e["user"], s)) for s in (q[:size], q[size:2 * size]))
            fl.append([gap(Y(e, A)[:, k], Y(e, B)[:, k]) for k in range(len(cols))])
        floor = np.mean(fl, 0); lim = np.clip(1.5 * floor, .05, .15)
        train[name] = i = capped(e["user"], ok & tr)
        H, who = Head(e, cols, off, i, deg), np.flatnonzero(zok & roles(z["user"])[pick])
        # nobody's habits are known: every movement comes from a random training person
        F = H.sample(np.log(z["D"][who]) if deg else np.zeros(len(who)), H.table[rng.integers(len(H.table), size=len(who))], rng)
        R = Y(z, who)
        for k, c in enumerate(cols):
            v, md = gap(R[:, k], F[:, k]), np.median(F[:, k]) / np.median(R[:, k]) - 1
            check(f"{name} gap {c}", round(v, 3), v <= lim[k], f"<= {lim[k]:.3f} (people among themselves {floor[k]:.3f})")
            check(f"{name} median {c}", f"{np.median(F[:, k]):.0f} vs {np.median(R[:, k]):.0f} ms, {md:+.0%}", abs(md) <= tol, f"within {tol:.0%}")

    # C: shipped double clicks
    G = [Mouse(list(STYLES)[i % 3], i, a.model).double((100, 100), (600, 400), 60) for i in range(600)]
    gaps = np.array([o.held[1][0] - o.held[0][1] for o in G])
    check("C shipped gap range ms", f"{gaps.min():.0f}-{gaps.max():.0f}", gaps.min() >= 40 and gaps.max() <= 500, "40-500")
    mv = max(np.hypot(*(o.at(o.held[1][0]) - o.at(o.held[0][1]))[0]) for o in G)
    check("C movement between clicks px", round(mv, 2), mv <= 3, "<= 3")
    between = 99
    for i in range(200):
        plan = timeline([dict(t=3.0, x=600, y=400, double=True)], (1280, 720), seed=i, model=a.model)
        ms = np.arange(0, 5000, 1000 / 60)
        dn = track(plan, (640, 360), ms)[1]; on = np.flatnonzero(np.diff(dn.astype(int)) == 1); of = np.flatnonzero(np.diff(dn.astype(int)) == -1)
        between = min(between, on[1] - of[0] if len(on) == 2 else 0)
    check("C unpressed frames between two rings at 60 fps", int(between), between >= 1, ">= 1")

    # D: data, motion, shipped drags
    i = train["drag"]; n = np.unique(g["user"][i], return_counts=True)[1]
    check("D biggest share of one person", f"{n.max() / n.sum():.3f}", n.max() / n.sum() <= .15, "<= 0.15")
    check("D training people with 100+ drags", int((n >= 100).sum()), (n >= 100).sum() >= 8, ">= 8")
    F = lambda p, D, T, an: features(as_recorded(p, D, T, an, rng), np.c_[T, T, T, T], D)[:, 1:9]
    of = lambda e, q: F(e["path"][q], e["D"][q], e["T"][q], e["ang"][q])
    v = capped(X["user"], xu & roles(X["user"])[pick], share=1); real = of(X, v)
    fake = F(m.drag_paths(X["D"][v], X["ang"][v], X["T"][v], rng, steps=24), X["D"][v], X["T"][v], X["ang"][v])
    allf, who, ppl, fl = of(g, i), g["user"][i], np.unique(g["user"][i]), []
    for _ in range(20):
        q = rng.permutation(ppl); A, B = np.isin(who, q[:size]), np.isin(who, q[size:2 * size])
        fl.append(np.mean([gap(allf[A][:, k], allf[B][:, k]) for k in range(8)]))
    mg, lim = np.mean([gap(real[:, k], fake[:, k]) for k in range(8)]), min(.15, max(.05, 1.5 * np.mean(fl)))
    check("D drag motion mean gap", round(mg, 3), mg <= lim, f"<= {lim:.3f}")

    bins = m.w["bins"]; rb = np.searchsorted(bins, g["D"][i])
    s = np.linspace(0, 1, N)
    big = np.array([frames(s * g["T"][k], g["path"][k] * g["D"][k]).max() for k in i])
    top = {b: np.quantile(big[rb == b], .999) for b in np.unique(rb)}
    bad = dict(target=0, held=0); step = ratio = 0; stall = slow = 0; count = 600
    for j in range(count):
        r = np.random.default_rng(j)
        A, B, S = r.uniform([30, 30], [1250, 690], (2, 2)), r.uniform([30, 30], [1250, 690]), r.uniform(16, 80, 2)
        o = Mouse(list(STYLES)[j % 3], j, a.model).drag(A[0], A[1], B, S[0], S[1], bounds=(1280, 720))
        p, q = o.held[0]
        k = np.searchsorted(o.t, p, "right") - 1; k += o.t[k + 1] <= p
        t, xy = o.t[k + 1:], o.xy[k + 1:]
        D = np.hypot(*(xy[-1] - xy[0]))
        bad["target"] += (np.abs(o.at(p)[0] - A[1]) > S[0] / 2 + 1e-6).any() or (np.abs(o.at(q)[0] - B) > S[1] / 2 + 1e-6).any()
        bad["held"] += len(o.held) != 1 or t[0] < p or t[-1] > q
        f = frames(t, xy); step = max(step, f.max() / top[min(max(np.searchsorted(bins, D), min(top)), max(top))])
        ratio = max(ratio, np.hypot(*np.diff(xy, axis=0).T).sum() / D)
        stall += hesitation(t, xy)[0] >= 200; slow += t[-1] - t[0] > 2000
    check("D button not held throughout", bad["held"], bad["held"] == 0, "0 of 600")
    check("D start or end outside its target", bad["target"], bad["target"] == 0, "0 of 600")
    check("D largest step vs real p99.9", round(step, 2), step <= 1.25, "<= 1.25x")
    check("D longest path vs straight line", round(ratio, 2), ratio <= 2, "<= 2")
    check("D stall >= 200 ms", f"{stall / count:.1%}", stall / count <= .01, "<= 1%")
    check("D drag time <= 2 s", f"{1 - slow / count:.1%}", slow / count <= .03, ">= 97%")
    no = [r for r, ok in rows if not ok]
    print(f"\n{len(rows) - len(no)} of {len(rows)} passed. Failed: {no or 'none'}")


if __name__ == "__main__":
    main()
