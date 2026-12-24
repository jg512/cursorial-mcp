"""Compare models with real movements of people who were never in training."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .baselines import GRU, Formula
from ..core import MODEL, Model
from .data import N
from .gaps import gap
from .train import fit, prepare

FEATS = ["duration", "peak speed", "peak/mean speed", "time of peak", "speed peaks", "path length ratio",
         "max bow", "overshoot", "last-fifth distance", "pause before click", "hold", "start delay"]


def as_recorded(p, D, T, ang, rng, hz=60):
    """Record a path like a browser would: ~60 Hz events, whole screen pixels.

    Applied to real AND generated paths, otherwise a classifier only learns the rounding."""
    out = np.empty_like(p)
    s = np.linspace(0, 1, N)
    for i in range(len(p)):
        t = np.arange(rng.uniform(0, 1000 / hz), T[i], 1000 / hz) / T[i]
        t = np.r_[0, t[(t > 0) & (t < 1)], 1]
        q = np.c_[np.interp(t, s, p[i, :, 0]), np.interp(t, s, p[i, :, 1])]
        c, n = np.cos(ang[i]), np.sin(ang[i])
        R = np.array([[c, n], [-n, c]])                 # local frame -> screen
        q = np.round(q * D[i] @ R) @ R.T / D[i]
        out[i] = np.c_[np.interp(s, t, q[:, 0]), np.interp(s, t, q[:, 1])]
    return out


def features(p, tm, D):
    T = tm[:, 0]
    st = np.hypot(*np.moveaxis(np.diff(p, axis=1), 2, 0))
    k = np.array([1, 2, 3, 2, 1]) / 9
    v = np.apply_along_axis(lambda a: np.convolve(a, k, "same"), 1, st)
    pk = v.max(1)
    peaks = ((v[:, 1:-1] > v[:, :-2]) & (v[:, 1:-1] >= v[:, 2:]) & (v[:, 1:-1] > 0.1 * pk[:, None])).sum(1)
    return np.c_[T, pk * D * (N - 1) / T, pk / v.mean(1), v.argmax(1) / (N - 1), peaks, st.sum(1),
                 np.abs(p[:, :, 1]).max(1), p[:, :, 0].max(1) - 1, 1 - p[:, int(N * .8), 0], tm[:, 1:]]


def auc(real, fake, seed=0):
    """0.5 = cannot be told apart. Times get +-8 ms noise on both sides, which hides the recorder's clock steps."""
    r = np.random.default_rng(seed)
    real, fake = real.copy(), fake.copy()
    if real.shape[1] == len(FEATS):
        for x in (real, fake):
            x[:, [0, 9, 10, 11]] += r.uniform(-8.5, 8.5, (len(x), 4))
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.model_selection import cross_val_score
    X = np.r_[real, fake]
    y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    from sklearn.model_selection import StratifiedKFold
    return float(cross_val_score(H(max_iter=120, random_state=seed), X, y, scoring="roc_auc",
                                 cv=StratifiedKFold(5, shuffle=True, random_state=seed)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--gru", default="models/gru.pt")
    ap.add_argument("--train-gru", type=int, default=0, help="steps")
    ap.add_argument("--out", default=None)
    ap.add_argument("--source", type=int, default=0, help="0 SapiMouse, 1 Bogazici")
    ap.add_argument("--split", choices=["val", "test"], default="val", help="test is for one final run")
    a = ap.parse_args()
    torch.set_num_threads(2); torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d, (tr, va, te), cond, st = prepare(a.raw, few_shot=True)
    step = np.diff(d["path"], axis=1)
    scale = torch.tensor(step[tr].std((0, 1)), dtype=torch.float32)
    F = lambda x: torch.tensor(x, dtype=torch.float32)
    lT = lambda T: (np.log(T) - st["logT_ms"][0]) / st["logT_ms"][1]
    gru = GRU()
    if a.train_gru:
        S, P, C = F(step) / scale, F(d["path"][:, :-1]), F(np.c_[cond, lT(d["T"])])
        it, iv = np.flatnonzero(tr), np.flatnonzero(va)
        # small batches of long sequences: validate rarely via the shared trainer
        fit(gru, lambda M, i: M.nll(S[it[i]], P[it[i]], C[it[i]]), len(it),
            lambda M: M.nll(S[iv], P[iv], C[iv]).item(), a.train_gru, 2e-3, 96, "gru")
        torch.save(gru.state_dict(), a.gru)
        return
    ck = d["click"].astype(bool)
    a.out = a.out or f"reports/eval_{a.split}_{("sapi", "boun")[a.source]}.json"
    # habits come from each person's calibration part, scoring uses the rest
    ev = ck & (te if a.split == "test" else va) & ~d["cal"].astype(bool) & (d["src"] == a.source)
    trs = tr & ck & (d["src"] == a.source)
    D, ang = d["D"][ev], d["ang"][ev]
    tm = np.stack([d[k][ev] for k in ("T", "dwell", "hold", "delay")], 1).astype(float)
    sets = {"real": (d["path"][ev], tm)}
    m = Model(a.model)
    sets["ours, known habits"] = m.sample(D, ang, rng, d["persona"][ev], a.source)
    sets["ours, random person"] = m.sample(D, ang, rng, None, a.source)
    sets["formula"] = Formula(d, trs).sample(D, ang, rng)
    if Path(a.gru).exists():
        gru.load_state_dict(torch.load(a.gru))
        pe = m.random_persona(rng, len(D), a.source)
        c = m.base_cond(D, ang, pe, a.source)
        t2 = m.timing(c, pe, rng)
        sets["GRU (V1)"] = (gru.sample(F(np.c_[c, lT(t2[:, 0])]), scale), t2)
    # floor: other people of the same source, as many people as in the scored group
    ppl = rng.choice(np.unique(d["user"][trs]), min(len(np.unique(d["user"][ev])), len(np.unique(d["user"][trs]))), replace=False)
    o = np.flatnonzero(trs & np.isin(d["user"], ppl)); o = rng.choice(o, min(len(D), len(o)), replace=False)
    ref = features(as_recorded(d["path"][o], d["D"][o], d["T"][o], d["ang"][o], rng), np.stack([d[k][o] for k in ("T", "dwell", "hold", "delay")], 1).astype(float), d["D"][o])
    real = features(as_recorded(sets["real"][0], D, tm[:, 0], ang, rng), tm, D)
    rep = {"n": int(len(D)), "people": int(len(np.unique(d["user"][ev])))}
    cols = {}
    for name, (p, t) in sets.items():
        if name == "real":
            continue
        t = np.maximum(np.round(t), 0)
        miss = float(np.median(np.hypot(p[:, -1, 0] - 1, p[:, -1, 1]) * D))
        f = features(as_recorded(p, D, t[:, 0], ang, rng), t, D)
        g = [gap(real[:, i], f[:, i]) for i in range(len(FEATS))]
        cols[name] = g
        rep[name] = {"gaps": dict(zip(FEATS, g)), "mean gap": float(np.mean(g)), "AUC all": auc(real, f),
                     "AUC motion only": auc(real[:, 1:9], f[:, 1:9]), "median miss px": miss,
                     "medians": dict(zip(FEATS, np.median(f, 0).round(3).tolist()))}
    g = [gap(real[:, i], ref[:, i]) for i in range(len(FEATS))]
    cols["other real people"] = g
    rep["other real people"] = {"mean gap": float(np.mean(g)), "AUC all": auc(real, ref), "AUC motion only": auc(real[:, 1:9], ref[:, 1:9])}
    rep["real medians"] = dict(zip(FEATS, np.median(real, 0).round(3).tolist()))
    c = m.base_cond(D, ang, d["persona"][ev], a.source)
    raw = m.paths(c, tm[:, 0], rng, fix=False)
    rep["our median miss px before endpoint fix"] = float(np.median(np.hypot(raw[:, -1, 0] - 1, raw[:, -1, 1]) * D))
    print("our median miss before the endpoint fix: %.1f px" % rep["our median miss px before endpoint fix"])
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(f"{'gap to real (0 = same)':24}" + "".join(f"{c:>19}" for c in cols))
    for i, n in enumerate(FEATS):
        print(f"{n:24}" + "".join(f"{v[i]:19.3f}" for v in cols.values()))
    for k in ("mean gap", "AUC all", "AUC motion only", "median miss px"):
        print(f"{k:24}" + "".join(f"{rep[c].get(k, float('nan')):19.3f}" for c in cols))


if __name__ == "__main__":
    main()
