"""Contact sheet for the reviewer: 40 random generated moves, each with path and speed curve."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..core import MODEL, STYLES, Mouse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL)); ap.add_argument("--out", default="reports/sheet.png")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drag", action="store_true", help="drags instead of clicks; the held part is red")
    a = ap.parse_args()
    fig, ax = plt.subplots(8, 10, figsize=(24, 16), constrained_layout=True)
    for i in range(40):
        r = np.random.default_rng(a.seed * 1000 + i)
        st, size = list(STYLES)[i % 3], r.uniform(10, 120)
        A, B = r.uniform([20, 20], [1260, 700]), r.uniform([20, 20], [1260, 700])
        mouse, C = Mouse(st, a.seed * 1000 + i, a.model), r.uniform([20, 20], [1260, 700])
        o = mouse.drag(A, B, C, size, size, bounds=(1280, 720)) if a.drag else mouse.move(A, B, size, bounds=(1280, 720))
        ms = np.append(np.arange(0, o.release, 1000 / 60), o.release); p = o.at(ms)
        x, y = ax[2 * (i // 10), i % 10], ax[2 * (i // 10) + 1, i % 10]
        x.plot(p[:, 0], p[:, 1], "-o", ms=2, lw=.8); x.plot(*o.xy[-1], "rx"); x.plot(*A, "k.")
        if a.drag:
            h = ms >= o.press; x.plot(p[h, 0], p[h, 1], "r-o", ms=2, lw=.8)
        x.set(xlim=(0, 1280), ylim=(720, 0), xticks=[], yticks=[], aspect="equal"); x.set_title(f"{i} {st} {size:.0f}px", fontsize=8)
        y.plot(ms[1:], np.hypot(*np.diff(p, axis=0).T), lw=.9); y.axvspan(o.press, o.release, color="r", alpha=.3)
        y.tick_params(labelsize=6); y.set_ylim(0)
    fig.savefig(a.out, dpi=70)


if __name__ == "__main__":
    main()
