"""Train the drag and double click parts and store them beside the click weights, which stay untouched."""
import argparse
import math

import numpy as np
import torch
from sklearn.mixture import GaussianMixture

from ..core import MODEL, min_jerk
from .data import DRIVER_HOLD, N, split
from .gestures import load, roles
from .train import Flow, fit, limits, shrinkage

DRAG, DRAG_OFF = ("lag", "T", "settle"), np.array([10.0, 0.0, 10.0])
DOUBLE, DOUBLE_OFF = ("gap", "hold2"), np.array([0.0, 5.0])
SHARE, MOST = 0.15, 1500


def usable(drags, doubles, seed=0):
    """Masks: drags in apps (no games), and true double clicks."""
    g = drags["window"] != "gaming"
    h = doubles["hold2"]
    d = (doubles["gap"] >= 40) & (doubles["gap"] <= 500) & (h > 1) & ~((h >= DRIVER_HOLD[0]) & (h <= DRIVER_HOLD[1]))
    return g, d


def capped(users, mask, seed=0, share=SHARE):
    """Random rows with at most MOST per person and nobody above `share` of the total (needs enough people)."""
    r = np.random.default_rng(seed)
    n = {u: int((mask & (users == u)).sum()) for u in np.unique(users[mask])}
    cap = MOST
    while max(min(v, cap) for v in n.values()) > share * sum(min(v, cap) for v in n.values()):
        cap -= 10
        if cap <= 0:
            raise ValueError("too few people for this share")
    return np.sort(np.concatenate([r.permutation(np.flatnonzero(mask & (users == u)))[:cap] for u in n]))


def logs(e, cols, off, i, rng=None):
    y = np.stack([e[c][i] for c in cols], 1).astype(float)
    if rng is not None:
        y = np.maximum(y + rng.uniform(-.5, .5, y.shape), 0.5)      # times are rounded, avoid spikes
    return np.log(y + off)


class Head:
    """log times = typical value at this distance + personal habit + a mixture of Gaussians."""

    def __init__(self, e, cols, off, i, deg, K=6, seed=0):
        self.cols, self.off, self.deg = cols, off, deg
        y, u = logs(e, cols, off, i, np.random.default_rng(seed)), e["user"][i]
        x = np.log(e["D"][i]) if deg else np.zeros(len(i))
        self.fit_ = np.stack([np.polyfit(x, y[:, k], deg) for k in range(len(cols))])
        r = y - self.typical(x)
        self.people = np.unique(u)
        rs = [r[u == p] for p in self.people]
        self.k0 = shrinkage([q for q in rs if len(q) > 20])
        self.table = np.stack([q.sum(0) / (len(q) + self.k0) for q in rs])
        r = r - self.table[np.searchsorted(self.people, u)]
        self.gm = GaussianMixture(K, reg_covar=1e-3, n_init=2, random_state=seed).fit(r)

    def typical(self, x):
        return np.stack([np.polyval(f, x) for f in self.fit_], 1)

    def habit(self, e, i):
        x = np.log(e["D"][i]) if self.deg else np.zeros(len(i))
        return (logs(e, self.cols, self.off, i) - self.typical(x)).sum(0) / (len(i) + self.k0)

    def sample(self, x, habit, rng):
        k = rng.choice(len(self.gm.weights_), len(x), p=self.gm.weights_)
        L = np.linalg.cholesky(self.gm.covariances_)
        z = self.gm.means_[k] + np.einsum("nij,nj->ni", L[k], rng.standard_normal((len(x), len(self.cols))))
        return np.exp(self.typical(x) + habit + z) - self.off

    def export(self, pre, everyone):
        t = self.table[np.searchsorted(self.people, everyone)]       # same row order as the click personas
        return {pre + "fit": self.fit_, pre + "off": self.off, pre + "p": self.gm.weights_, pre + "mu": self.gm.means_,
                pre + "L": np.linalg.cholesky(self.gm.covariances_), pre + "habits": t, pre + "sd": self.table.std(0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(MODEL)); ap.add_argument("--out", default="models/motion.npz")
    ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--pcs", type=int, default=24); ap.add_argument("--width", type=int, default=192)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(0)
    g, d = load()
    gu, du = usable(g, d)
    gt, gv, gx = roles(g["user"]); dt, dv, dx = roles(d["user"])
    assert not gx.any() and not dx.any()
    everyone = np.arange(1001, 1020)[split(np.arange(1001, 1020))[0]]      # the click model's 11 people, in its row order
    i, v = capped(g["user"], gu & gt), capped(g["user"], gu & gv, share=1)
    n = [int((g["user"][i] == u).sum()) for u in np.unique(g["user"][i])]
    print("drags per training person", n, "biggest share %.3f" % (max(n) / sum(n)), "people with 100+:", sum(x >= 100 for x in n))
    w = {k: x for k, x in np.load(a.base).items() if not k.startswith(("dg_", "db_"))}
    assert len(w["personas1"]) == len(everyone)
    w |= Head(g, DRAG, DRAG_OFF, i, 2).export("dg_", everyone)
    w |= Head(d, DOUBLE, DOUBLE_OFF, capped(d["user"], du & dt), 0).export("db_", everyone)
    step, tmin = limits({k: g[k] for k in ("D", "T", "path")}, np.isin(np.arange(len(g["D"])), i))
    w |= {"dg_max_step": step, "dg_min_T": tmin}

    F = lambda x: torch.tensor(x, dtype=torch.float32)
    lD, lT = np.log(g["D"]), np.log(g["T"])
    ms = np.array([[x[i].mean(), x[i].std()] for x in (lD, lT)]); rg = np.array([np.percentile(x[i], [0.2, 99.8]) for x in (lD, lT)])
    C = F(np.c_[(np.clip(lD, *rg[0]) - ms[0, 0]) / ms[0, 1], np.sin(g["ang"]), np.cos(g["ang"]), (np.clip(lT, *rg[1]) - ms[1, 0]) / ms[1, 1]])
    R = (g["path"] - min_jerk(N)).reshape(len(lD), -1); mean = R[i].mean(0)
    _, S, V = np.linalg.svd(R[i] - mean, full_matrices=False)
    k = a.pcs; sd = S[:k] / math.sqrt(len(i)); X = F((R - mean) @ V[:k].T / sd)
    ti = torch.tensor(i); vi = torch.tensor(v).repeat(2)
    gen = torch.Generator().manual_seed(1); vn = torch.randn(len(vi), k, generator=gen); vt = torch.rand(len(vi), generator=gen)

    def loss(M, j, x0, t):
        return ((M((1 - t[:, None]) * x0 + t[:, None] * X[j], t, C[j]) - (X[j] - x0))**2).mean()

    fl = fit(Flow(k, a.width, cd=4, drop=0.2), lambda M, b: loss(M, ti[b], torch.randn(len(b), k), torch.rand(len(b))), len(i),
             lambda M: loss(M, vi, vn, vt).item(), a.steps, 1.5e-3, 512, "drag flow")
    w |= {"dg_ms": ms, "dg_range": rg, "dg_pca": V[:k], "dg_pca_std": sd, "dg_pca_mean": mean, "dg_fl_blocks": len(fl.a), "dg_val_loss": fl.best}
    lin = {"dg_fl_in": fl.inp, "dg_fl_out": fl.out}
    for b in range(len(fl.a)):
        lin |= {f"dg_fl{b}c": fl.c[b], f"dg_fl{b}a": fl.a[b], f"dg_fl{b}b": fl.b[b]}
    for name, l in lin.items():
        w[name + "w"], w[name + "b"] = l.weight.detach().numpy(), l.bias.detach().numpy()
    np.savez(a.out, **{q: np.asarray(x, dtype=np.float32) for q, x in w.items()})
    print("->", a.out)


if __name__ == "__main__":
    main()
