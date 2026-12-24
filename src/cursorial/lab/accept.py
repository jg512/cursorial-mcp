"""Measure the reviewer's acceptance criteria 2-6 (reports/acceptance.md). 1 and 8 are in the tests."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..core import MODEL, STYLES, Model, Mouse, TooTight, hesitation
from .data import N
from .evaluate import FEATS, as_recorded, auc, features, gap
from ..render import timeline, track
from .train import prepare

COL = ("T", "dwell", "hold", "delay")
OFFS = np.array([0.0, 10.0, 5.0, 10.0])


def between_share(x, who):
    """Share of the variance that is between people (one-way ANOVA estimate)."""
    g = [x[who == u] for u in np.unique(who)]
    n = np.array([len(a) for a in g]); k = len(g)
    msb = sum(len(a) * (a.mean() - x.mean())**2 for a in g) / (k - 1)
    msw = sum(((a - a.mean())**2).sum() for a in g) / (n.sum() - k)
    vb = max(0, (msb - msw) / ((n.sum() - (n**2).sum() / n.sum()) / (k - 1)))
    return vb / (vb + msw)


def shape(t, xy, D, fps):
    tt = np.append(np.arange(t[0], t[-1], 1000 / fps), t[-1])
    p = np.c_[np.interp(tt, t, xy[:, 0]), np.interp(tt, t, xy[:, 1])]
    v = xy[-1] - xy[0]
    along = (p - xy[0]) @ v / (v @ v)
    st = np.hypot(*np.diff(p, axis=0).T)
    return st.max(), st.sum() / np.hypot(*v), (np.maximum.accumulate(along) - along).max() > 0.1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--sources", type=int, nargs="+", default=[1])
    ap.add_argument("--out")
    ap.add_argument("--part", choices=["all", "people", "view", "tight", "demo"], default="all", help="run parts side by side to save time")
    a = ap.parse_args()
    rng, m, rep, rows = np.random.default_rng(0), Model(a.model), {}, []
    d, (tr, va, te), _, _ = prepare(few_shot=True)
    ck, cal = d["click"].astype(bool), d["cal"].astype(bool)

    def check(name, val, ok, limit=""):
        rows.append((name, bool(ok))); rep[name] = dict(value=val, ok=bool(ok), limit=limit)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {val}  {limit}", flush=True)

    times = lambda i: np.stack([d[c][i] for c in COL], 1).astype(float)
    for s in a.sources if a.part in ("all", "people") else ():
        nm = ("sapi", "boun")[s]
        ev = np.flatnonzero(ck & ~cal & (d["src"] == s) & (te if a.split == "test" else va))
        # floor: two disjoint groups of real training people, each as many people as the scored group,
        # averaged over random draws because single groups of 5 people vary a lot
        pool = tr & ck & (d["src"] == s)
        ppl = np.unique(d["user"][pool]); k = min(len(np.unique(d["user"][ev])), len(ppl) // 2)
        F = lambda i: features(as_recorded(d["path"][i], d["D"][i], d["T"][i], d["ang"][i], rng), times(i), d["D"][i])
        allf = np.zeros((len(d["D"]), len(FEATS))); pi = np.flatnonzero(pool); allf[pi] = F(pi)
        fl = []
        for _ in range(20):
            q = rng.permutation(ppl)
            A, B = pool & np.isin(d["user"], q[:k]), pool & np.isin(d["user"], q[k:2 * k])
            fl.append([gap(allf[A][:, j], allf[B][:, j]) for j in range(len(FEATS))])
        floor = np.mean(fl, 0)
        D, ang = d["D"][ev], d["ang"][ev]
        p, tm = m.sample(D, ang, rng, d["persona"][ev], s)
        real, fake = F(ev), features(as_recorded(p, D, tm[:, 0], ang, rng), tm, D)
        g = np.array([gap(real[:, j], fake[:, j]) for j in range(len(FEATS))])
        med = np.median(fake, 0) / np.maximum(np.median(real, 0), 1e-9) - 1
        for j, tol in ((0, .15), (9, .25), (10, .15), (11, .25)):
            lim = min(.10, 1.5 * floor[j])
            check(f"2 {nm} gap {FEATS[j]}", round(g[j], 3), g[j] <= lim, f"<= {lim:.3f} (floor {floor[j]:.3f})")
            check(f"2 {nm} median {FEATS[j]}", f"{med[j]:+.0%}", abs(med[j]) <= tol, f"within {tol:.0%}")
        mot = slice(1, 9)
        check(f"4 {nm} motion mean gap", round(g[mot].mean(), 3), g[mot].mean() <= 1.5 * floor[mot].mean(), f"<= {1.5 * floor[mot].mean():.3f}")
        check(f"4 {nm} motion worst gap", round(g[mot].max(), 3), g[mot].max() <= .15, "<= 0.15")
        A = auc(real[:, mot], fake[:, mot]); check(f"4 {nm} motion AUC (optional)", round(A, 3), A <= .72, "<= 0.72")
        # 3: real training people against generated clicks of training personas
        i = np.flatnonzero(pool); lr = np.log(times(i) + OFFS)
        per = m.w[f"personas{s}"]; who = np.repeat(np.arange(len(per)), int(np.ceil(3000 / len(per))))
        j = rng.choice(i, len(who)); _, gt = m.sample(d["D"][j], d["ang"][j], rng, per[who], s)
        for c in (1, 2, 3):
            r, f = between_share(lr[:, c], d["user"][i]), between_share(np.log(gt[:, c] + OFFS[c]), who)
            check(f"3 {nm} personal share {COL[c]}", f"{f:.2f} vs real {r:.2f}", .6 <= f / r <= 1.4, "0.6-1.4x")
        rep[f"{nm} n"] = [int(len(ev)), int(len(np.unique(d["user"][ev])))]

    if a.part in ("all", "view"):
        # 3: presets
        Md = {}
        for st in STYLES:
            q = []
            for i in range(250):
                o = Mouse(st, i, a.model).move((200, 200), (680, 200), 40)
                q.append((o.t[-1] - o.delay, o.press - o.t[-1], o.release - o.press, o.delay))
            Md[st] = np.median(q, 0)
        for c in range(4):
            v = [Md[s][c] for s in ("calm", "normal", "fast")]
            check(f"3 preset order {COL[c]}", [round(float(x)) for x in v], v[0] >= v[1] >= v[2], "calm >= normal >= fast")

        # 5: what a viewer sees
        src = int(m.w["default_src"])
        ri = rng.choice(np.flatnonzero(tr & ck & (d["src"] == src)), 4000)
        bins = m.w["bins"]
        G = []
        for i in range(1000):
            r = np.random.default_rng(i)
            Dw, an, size = np.exp(r.uniform(np.log(30), np.log(2000))), r.uniform(-np.pi, np.pi), r.uniform(8, 150)
            o = Mouse(list(STYLES)[i % 3], i, a.model).move((0, 0), (Dw * np.cos(an), Dw * np.sin(an)), size)
            t, xy = o.t[1:], o.xy[1:]
            G.append((np.hypot(*(xy[-1] - xy[0])), t, xy))
        for fps in (30, 60):
            gs = np.array([(D, *shape(t, xy, D, fps)) for D, t, xy in G if D >= 20])
            rs = np.array([(d["D"][k], *shape(np.linspace(0, d["T"][k], N), d["path"][k] * d["D"][k], d["D"][k], fps)) for k in ri])
            gb, rb = np.searchsorted(bins, gs[:, 0]), np.searchsorted(bins, rs[:, 0])
            w = max(gs[gb == b, 1].max() / np.quantile(rs[rb == b, 1], .999) for b in np.unique(gb))
            check(f"5 {fps}fps largest step vs real p99.9", round(w, 2), w <= 1.25, "<= 1.25x")
            wt = np.array([(gb == b).mean() for b in range(len(bins) + 1)])          # same distance mix for real moves
            rate = lambda f: sum(wt[b] * f(rs[rb == b]).mean() for b in range(len(wt)) if wt[b])
            x, y = (gs[:, 2] > 2).mean(), rate(lambda z: z[:, 2] > 2)
            check(f"5 {fps}fps path/straight > 2", f"{x:.1%} vs real {y:.1%}, max {gs[:, 2].max():.2f}", x <= y + .02 and gs[:, 2].max() <= 3, "real + 2 pts, max 3")
            x, y = gs[:, 3].mean(), rate(lambda z: z[:, 3])
            check(f"5 {fps}fps backtracking", f"{x:.1%} vs real {y:.1%}", x <= y + .02, "real + 2 pts")
        q = {z: np.median([(lambda o: np.hypot(*np.diff(o.xy, axis=0).T).sum() / np.hypot(*(o.xy[-1] - o.xy[0])))(
            Mouse("normal", i, a.model).move((0, 0), (360, 0), z)) for i in range(300)]) for z in (6, 40)}
        check("5 path ratio size 6 vs 40", f"{q[6]:.3f} vs {q[40]:.3f}", abs(q[6] - q[40]) <= .05, "differ <= 0.05")

    if a.part in ("all", "tight"):
        # 6: tight clicks, press visibility
        n = rushed = err = refused = 0; worst, frames = 1.0, 99
        for i in range(200):
            r = np.random.default_rng(1000 + i)
            t = np.cumsum(r.uniform(.25, 1.5, 6))
            cl = [dict(t=float(x), x=float(r.uniform(0, 1279)), y=float(r.uniform(0, 719))) for x in t]
            try:
                plan = timeline(cl, (1280, 720), seed=i, model=a.model)
            except TooTight:
                refused += 1; continue
            ms = np.arange(0, t[-1] * 1000 + 400, 1000 / 30)
            _, down = track(plan, (640, 360), ms)
            for (t0, o), want in zip(plan, t):
                n += 1; err = max(err, abs(t0 + o.press - want * 1000))
                D, T = np.hypot(*(o.xy[-1] - o.xy[0])), o.t[-1] - o.delay
                if D > 20:
                    sp = max(1.0, m.limit("min_T", D) / T); worst = max(worst, sp); rushed += sp > 1.5
                frames = min(frames, down[(ms >= want * 1000) & (ms <= want * 1000 + 130)].sum())
        check("6 plans carried out", 200 - refused, refused <= 20, ">= 180 of 200, my own limit so that refusing cannot hide failures")
        check("6 press time error ms", round(err, 6), err < 1e-6, "0")
        check("6 faster than 1.5x the quickest people", f"{rushed / n:.1%} of {n} clicks, worst {worst:.2f}x", rushed / n <= .05 and worst <= 2.5, "<= 5%, max 2.5x")
        rep["6 plans refused with a clear error"] = refused; print("      plans refused with a clear error:", refused, "of 200")
        check("5 press visible frames at 30 fps", int(frames), frames >= 2, ">= 2")
    if a.part in ("all", "demo"):        # added by the reviewer in round 2: no hesitant cursor in a tutorial
        q = []
        for i in range(900):
            r = np.random.default_rng(i)
            A, B, size = r.uniform([20, 20], [1260, 700]), r.uniform([20, 20], [1260, 700]), r.uniform(10, 120)
            o = Mouse(list(STYLES)[i % 3], i, a.model).move(A, B, size, bounds=(1280, 720))
            if np.hypot(*(o.xy[-1] - o.xy[1])) >= 20:
                q.append((i % 3, *hesitation(o.t[1:], o.xy[1:]), o.t[-1] - o.delay, o.delay))
        q = np.array(q)
        for name, x, lim in (("stall >= 100 ms", q[:, 1] >= 100, .05), ("stall >= 200 ms", q[:, 1] >= 200, .01),
                             ("4+ speed peaks", q[:, 2] >= 4, .03), ("start delay > 1.5 s", q[:, 4] > 1500, .01)):
            check(f"9 {name}", f"{x.mean():.1%}", x.mean() <= lim, f"<= {lim:.0%}")
        for k, st in enumerate(STYLES):
            x = (q[q[:, 0] == k, 3] > 1500).mean()
            check(f"9 {st} movement > 1.5 s", f"{x:.1%}", x <= .03, "<= 3%")
    bad = [r for r, ok in rows if not ok]
    print(f"\n{len(rows) - len(bad)} of {len(rows)} passed. Failed: {bad or 'none'}")
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
