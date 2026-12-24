"""Train timing + motion models on CPU and export them to one .npz file."""
import argparse
import math
import time

import numpy as np
import torch
from torch import nn

from ..core import MODEL, min_jerk
from .data import N, load, split

COLS = ("T", "dwell", "hold", "delay")
OFF = np.array([0.0, 10.0, 5.0, 10.0])


def log_times(d):
    return np.log(np.stack([d[c] for c in COLS], 1).astype(float) + OFF)


def habits(d, mask, fits):
    """Each click's log deviation from the typical value at that distance."""
    return log_times(d)[mask] - np.stack([np.polyval(f, np.log(d["D"][mask])) for f in fits], 1)


def shrinkage(rs):
    """How many clicks one person's average is worth: spread within people / spread between people (empirical Bayes)."""
    n = np.array([len(r) for r in rs])
    within = np.mean([r.var(0, ddof=1) for r in rs], 0)
    between = np.stack([r.mean(0) for r in rs]).var(0, ddof=1) - within * np.mean(1 / n)
    return np.clip(within / np.maximum(between, 1e-6), 1, 30)


def evenness(r, typical, shrink=20):
    """How regular a person is: log of (own spread / typical spread), pulled to 0 for few clicks."""
    if len(r) < 5:
        return np.zeros(4)
    return np.clip(np.log(r.std(0) / typical), -0.5, 0.5) * len(r) / (len(r) + shrink)


BINS = np.array([0, 60, 150, 350, 700, 1200, 1e9])      # distance bins (px) for the runtime limits


def limits(d, m):
    """What real people do at most, per distance bin: biggest step in one 1/60 s frame, shortest time."""
    step, tmin = [], []
    s = np.linspace(0, 1, N)
    for a, b in zip(BINS[:-1], BINS[1:]):
        i = np.flatnonzero(m & (d["D"] >= a) & (d["D"] < b))
        q = []
        for k in i:
            t = np.arange(0, d["T"][k] + 1000 / 60, 1000 / 60) / d["T"][k]
            p = np.c_[np.interp(t, s, d["path"][k, :, 0]), np.interp(t, s, d["path"][k, :, 1])] * d["D"][k]
            q.append(np.hypot(*np.diff(p, axis=0).T).max())
        step.append(np.percentile(q, 99.5)); tmin.append(np.percentile(d["T"][i], 0.5))
    return np.array(step), np.array(tmin)


def prepare(raw="data/raw", seed=0, few_shot=False, sources=(0, 1)):
    """few_shot: for validation/test people, measure habits from their calibration part only."""
    d = load(raw)
    k = np.isin(d["src"], sources)
    d = {n: v[k] for n, v in d.items()}
    tr, va, te = split(d["user"], seed)
    ck, src, lD, lT = d["click"].astype(bool), d["src"], np.log(d["D"]), np.log(d["T"])
    ly = log_times(d)
    P, E, tables, sds = np.zeros((len(lD), 4)), np.zeros((len(lD), 4)), {}, {}
    for s in sources:                                  # habits are relative to people of the same source
        in_s = src == s
        b = tr & ck & in_s
        fits = np.stack([np.polyfit(lD[b], ly[b, k], 2) for k in range(4)])
        res = {}
        for u in np.unique(d["user"][in_s]):
            m = d["user"] == u
            res[u] = habits(d, m & ck & (d["cal"] | tr | (not few_shot)), fits)
        trp = np.unique(d["user"][tr & in_s])
        typical = np.sqrt(np.mean([res[u].var(0) for u in trp if len(res[u]) >= 5], 0))
        k0 = shrinkage([res[u] for u in trp if len(res[u]) >= 5])
        for u in res:
            m = d["user"] == u
            P[m] = res[u].sum(0) / (len(res[u]) + k0)
            E[m] = evenness(res[u], typical)
        t = np.stack([P[d["user"] == u][0] for u in trp])
        P[in_s] = (P[in_s] - t.mean(0)) / t.std(0)
        e = np.stack([E[d["user"] == u][0] for u in trp])
        tables[s], sds[s] = np.c_[(t - t.mean(0)) / t.std(0), e], t.std(0)
    d["persona"], d["persona_log"] = np.c_[P, E], P * np.stack([sds.get(s, sds[sources[0]]) for s in (0, 1)])[src]
    step, tmin = limits(d, tr)
    atom = [float((d["dwell"][tr & ck & (src == s)] <= 1).mean()) if s in sources else 0.0 for s in (0, 1)]
    stats = dict(logD_ms=np.array([lD[tr].mean(), lD[tr].std()]), logT_ms=np.array([lT[tr].mean(), lT[tr].std()]),
                 logD_range=np.percentile(lD[tr], [0.2, 99.8]), logT_range=np.percentile(lT[tr], [0.2, 99.5]),
                 persona_sd=np.stack([sds.get(s, sds[sources[0]]) for s in (0, 1)]), dwell_atom=np.array(atom),
                 bins=BINS[1:-1], max_step=step, min_T=tmin, default_src=max(sources))
    for s in (0, 1):
        stats[f"personas{s}"] = tables.get(s, tables[sources[0]])
    cond = np.c_[(np.clip(lD, *stats["logD_range"]) - stats["logD_ms"][0]) / stats["logD_ms"][1],
                 np.sin(d["ang"]), np.cos(d["ang"]), src, P[:, 0]]
    return d, (tr, va, te), cond, stats


class Timing(nn.Module):
    def __init__(self, K=8, h=64):
        super().__init__()
        self.K = K
        self.net = nn.Sequential(nn.Linear(5, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, K * 15))
        self.drop = nn.Dropout(0.1)

    def nll(self, c, y):
        o, K = self.net[4](self.drop(self.net[:4](c))), self.K
        mu, tri = o[:, K:5 * K].reshape(-1, K, 4), o[:, 5 * K:].reshape(-1, K, 10)
        il = torch.tril_indices(4, 4)
        L = torch.zeros(len(c), K, 4, 4)
        L[:, :, il[0], il[1]] = tri
        dg = torch.diagonal(L, dim1=-2, dim2=-1).clamp(-4, 3)
        L = torch.tril(L, -1) + torch.diag_embed(dg.exp())
        z = torch.linalg.solve_triangular(L, (y[:, None] - mu)[..., None], upper=False)[..., 0]
        lp = -0.5 * (z**2).sum(-1) - dg.sum(-1) - 2 * math.log(2 * math.pi)
        return -torch.logsumexp(lp + torch.log_softmax(o[:, :K], 1), 1).mean()


class Flow(nn.Module):
    def __init__(self, dim, h=320, blocks=4, cd=7, drop=0.0):
        super().__init__()
        self.inp, self.out = nn.Linear(dim, h), nn.Linear(h, dim)
        self.c = nn.ModuleList(nn.Linear(cd + 32, 2 * h) for _ in range(blocks))
        self.a = nn.ModuleList(nn.Linear(h, h) for _ in range(blocks))
        self.b = nn.ModuleList(nn.Linear(h, h) for _ in range(blocks))
        for m in (*self.c, *self.b, self.out):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.register_buffer("f", torch.exp(torch.linspace(0, math.log(200), 16)))
        self.h, self.drop = h, nn.Dropout(drop)

    def forward(self, x, t, c):
        e = t[:, None] * self.f
        cc = torch.cat([c, e.sin(), e.cos()], 1)
        h = self.inp(x)
        for lc, la, lb in zip(self.c, self.a, self.b):
            s, b = lc(cc).chunk(2, 1)
            h = h + lb(self.drop(nn.functional.silu(la(nn.functional.layer_norm(h, (self.h,)) * (1 + s) + b))))
        return self.out(h)


def fit(model, lossfn, n_tr, val, steps, lr, bs, name):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    ema = {k: v.clone() for k, v in model.state_dict().items()}
    best, best_sd, t0, it = 1e9, None, time.time(), 0
    while it < steps:
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (it + 1) / 200) * (0.5 + 0.5 * math.cos(math.pi * it / steps))
        loss = lossfn(model, torch.randint(n_tr, (bs,)))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                ema[k].lerp_(v, 0.002 if it > 1000 else 0.02)
        it += 1
        if it % 500 == 0:
            cur = {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema)
            model.eval()
            with torch.no_grad():
                v = val(model)
            model.train()
            if v < best:
                best, best_sd = v, {k: x.clone() for k, x in ema.items()}
            model.load_state_dict(cur)
            if it % 1000 == 0:
                print(f"{name} it {it} {time.time() - t0:.0f}s train {loss.item():.4f} val {v:.4f} best {best:.4f}", flush=True)
    model.load_state_dict(best_sd or ema)
    model.eval()
    print(f"{name} done: {it} steps, best val {best:.4f}", flush=True)
    model.best = best
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default=str(MODEL))
    ap.add_argument("--timing-steps", type=int, default=4000)
    ap.add_argument("--flow-steps", type=int, default=9000)
    ap.add_argument("--pcs", type=int, default=24)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--sources", type=int, nargs="+", default=[1], help="1 Bogazici, 0 SapiMouse (no licence stated: own experiments only, do not publish the result)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    d, (tr, va, te), cond, st = prepare(a.raw, sources=tuple(a.sources))
    print("movements train/val/test", tr.sum(), va.sum(), te.sum(), flush=True)
    F = lambda x: torch.tensor(x, dtype=torch.float32)

    # timing (values are whole ms, so jitter by half a ms to avoid spikes)
    y = np.stack([d[c] for c in COLS], 1).astype(float)
    ly = np.log(np.maximum(y + rng.uniform(-.5, .5, y.shape), 0) + OFF)
    ck = d["click"].astype(bool)
    aimed = ck & (d["dwell"] > 1)      # clicks made while still moving are drawn separately (dwell_atom)
    ly = ly - d["persona_log"]        # learn what is left after personal habits
    m, s = ly[tr & aimed].mean(0), ly[tr & aimed].std(0)
    ly = (ly - m) / np.exp(d["persona"][:, 4:]) + m      # and after personal regularity
    m, s = ly[tr & aimed].mean(0), ly[tr & aimed].std(0)
    Y = F((ly - m) / s); C = F(cond); C3 = torch.cat([C[:, :4], F(d["persona"][:, 3:4])], 1)   # start delay habit changes its shape too
    itr, iva = np.flatnonzero(tr), np.flatnonzero(va)
    ctr, cva = np.flatnonzero(tr & aimed), np.flatnonzero(va & aimed)
    tm = fit(Timing(), lambda M, i: M.nll(C3[ctr[i]], Y[ctr[i]]), len(ctr),
             lambda M: M.nll(C3[cva], Y[cva]).item(), a.timing_steps, 1e-3, 512, "timing")

    # motion
    R = (d["path"] - min_jerk(N)).reshape(len(cond), -1)
    mean = R[tr].mean(0)
    _, S, V = np.linalg.svd(R[tr] - mean, full_matrices=False)
    k = a.pcs
    print("PCA variance kept", round((S[:k]**2).sum() / (S**2).sum(), 6))
    pstd = S[:k] / math.sqrt(tr.sum())
    X = F((R - mean) @ V[:k].T / pstd)
    C2 = torch.cat([C, F((np.log(d["T"]) - st["logT_ms"][0]) / st["logT_ms"][1])[:, None], F(ck)[:, None]], 1)

    def loss(M, idx, noise=None, t=None):
        x1 = X[idx]
        x0 = torch.randn_like(x1) if noise is None else noise
        t = torch.rand(len(x1)) if t is None else t
        return ((M((1 - t[:, None]) * x0 + t[:, None] * x1, t, C2[idx]) - (x1 - x0))**2).mean()

    g = torch.Generator().manual_seed(1)
    if len(iva) > 3000:
        iva = np.random.default_rng(0).choice(iva, 3000, replace=False)
    vi = iva.repeat(2); vn = torch.randn(len(vi), k, generator=g); vt = torch.rand(len(vi), generator=g)
    fl = fit(Flow(k, a.width, drop=a.dropout), lambda M, i: loss(M, itr[i]), len(itr),
             lambda M: loss(M, vi, vn, vt).item(), a.flow_steps, 1.5e-3, 512, "flow")

    w = dict(st, N=N, cfg_val_loss=fl.best, cfg_flow_steps=a.flow_steps, cfg_dropout=a.dropout, cfg_seed=a.seed, pca=V[:k], pca_std=pstd, pca_mean=mean, tm_K=tm.K, tm_mean=m, tm_std=s, tm_off=OFF,
             tm_lo=np.percentile(y[tr & ck], 0.5, 0), tm_hi=np.percentile(y[tr & ck], 99.5, 0), fl_blocks=len(fl.a))
    lin = {f"tm{i}": tm.net[2 * i] for i in range(3)} | {"fl_in": fl.inp, "fl_out": fl.out}
    for i in range(len(fl.a)):
        lin |= {f"fl{i}c": fl.c[i], f"fl{i}a": fl.a[i], f"fl{i}b": fl.b[i]}
    for name, l in lin.items():
        w[name + "w"], w[name + "b"] = l.weight.detach().numpy(), l.bias.detach().numpy()
    np.savez(a.out, **{k: np.asarray(v, dtype=np.float32) for k, v in w.items()})
    print("params", sum(p.numel() for p in tm.parameters()), sum(p.numel() for p in fl.parameters()), "->", a.out)


if __name__ == "__main__":
    main()
