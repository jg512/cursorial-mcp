"""Picture: real vs generated paths and speed curves for the same distances."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .baselines import Formula
from ..core import Model
from .data import N
from .evaluate import as_recorded
from .train import prepare


def main(out="reports/compare.png"):
    rng = np.random.default_rng(3)
    d, (tr, va, te), cond, _ = prepare()
    ck = d["click"].astype(bool)
    i = np.flatnonzero(te & ck & (d["src"] == 1) & (d["D"] > 200) & (d["D"] < 900))
    i = rng.choice(i, 400, replace=False)
    D, ang = d["D"][i], d["ang"][i]
    fl, ft = Model().sample(D, ang, rng, d["persona"][i], 1)
    fo, fot = Formula(d, tr & ck & (d["src"] == 1)).sample(D, ang, rng)
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharey="row", constrained_layout=True)
    for k, (name, p, T) in enumerate([("real people (not in training)", d["path"][i], d["T"][i].astype(float)),
                                      ("our model", fl, ft[:, 0]), ("plain formula", fo, fot[:, 0])]):
        p = as_recorded(p, D, T, ang, rng)
        for j in range(14):
            ax[0, k].plot(p[j, :, 0], p[j, :, 1], "-o", ms=2, lw=.8)
        ax[0, k].set(title=name, xlim=(-.1, 1.15), ylim=(-.3, .3), xlabel="share of the way to the target")
        v = np.hypot(*np.moveaxis(np.diff(p, axis=1), 2, 0)) * D[:, None] * (N - 1) / T[:, None]
        v = np.apply_along_axis(lambda a: np.convolve(a, np.ones(3) / 3, "same"), 1, v)
        for j in range(14):
            ax[1, k].plot(np.linspace(0, T[j], N - 1), v[j], lw=.9)
        ax[1, k].set(xlim=(0, 1300), ylim=(0, 6), xlabel="time (ms)")
    ax[0, 0].set_ylabel("sideways"); ax[1, 0].set_ylabel("speed (px per ms)")
    fig.savefig(out, dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:])
