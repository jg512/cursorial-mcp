"""Charts and diagrams for the docs: python docs/figures/make_charts.py (needs data/raw for the first chart)."""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/assets"
INK, SOFT, GRID, PAPER, REAL, OURS, STEADY = "#191919", "#666666", "#e4e2dc", "#ffffff", "#8a8880", "#257de0", "#f47230"
plt.rcParams |= {"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                 "ytick.color": SOFT, "axes.edgecolor": GRID, "svg.fonttype": "path", "svg.hashsalt": "cursorial", "figure.facecolor": PAPER}


def rhythm():
    from cursorial.core import Model
    from cursorial.lab import train_rhythm as R
    w = {k: v.astype(float) for k, v in Model().w.items()}
    K, W, rng = R.read_keys(ROOT / "data/raw"), R.read_wheel(ROOT / "data/raw"), np.random.default_rng(0)
    ke, we = ({p: D[p] for p in sorted(R.people(D, n)[2])} for D, n in ((K, 15), (W, 7)))
    a, b = R.key_stats([t for v in ke.values() for t in v]).T, R.key_stats(R.sample_keys(w, ke, rng)).T
    c, d = R.wheel_stats(we), R.sample_wheel(w, we, rng)
    panels = [("Typing: from one key press to the next", a[0], b[0], (0, 700)), ("Typing: how long a key is held", a[1], b[1], (0, 250)),
              ("Wheel: between two notches of a flick", c[0], d[0], (0, 250)), ("Wheel: pause between two flicks", c[2], d[2], (250, 1000))]
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 5.6), layout="constrained")
    for x, (title, real, ours, lim) in zip(ax.flat, panels):
        e = np.linspace(*lim, 36)
        m = (e[1:] + e[:-1]) / 2
        hr, ho = (np.histogram(v, e)[0] / len(v) * 100 for v in (real, ours))
        x.fill_between(m, hr, step="mid", color=REAL, alpha=.35, lw=0, label="real people the model never saw")
        x.step(m, ho, where="mid", color=OURS, lw=2, label="cursorial")
        x.set_title(title, loc="left", fontsize=11.5, fontweight="semibold"); x.set_xlabel("ms"); x.set_xlim(*lim); x.set_ylim(0)
        x.spines[["top", "right", "left"]].set_visible(False); x.grid(axis="y", color=GRID, lw=.8); x.set_axisbelow(True); x.tick_params(length=0)
        x.yaxis.set_major_formatter("{x:.0f}%")
    h, l = ax.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper left", ncols=2, frameon=False)
    fig.savefig(OUT / "rhythm.svg", metadata={"Date": None}); plt.close(fig)


def gaps():
    # numbers from docs/results/*.txt: (name, cursorial, two groups of real people, one constant value or plain formula)
    rows = [("Time between key presses", .061, .054, .308), ("Key held down", .044, .075, .307), ("Time between wheel notches", .067, .080, .304),
            ("Notches per flick", .015, .080, .278), ("Pause between flicks", .030, .046, .305)]
    fig, x = plt.subplots(figsize=(9.6, 3.5), layout="constrained")
    for i, (_, ours, people, steady) in enumerate(rows):
        x.plot([0, steady], [i, i], color=GRID, lw=1.5, zorder=1)
        for v, c, m in ((steady, STEADY, "s"), (people, REAL, "D"), (ours, OURS, "o")):
            x.scatter(v, i, s=95, color=c, marker=m, edgecolor=PAPER, lw=1.5, zorder=3)
    for c, m, l in ((OURS, "o", "cursorial"), (REAL, "D", "two groups of real people"), (STEADY, "s", "always the same value")):
        x.scatter([], [], s=80, color=c, marker=m, label=l)
    x.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK); x.invert_yaxis(); x.set_xlim(0, .34); x.set_ylim(len(rows) - .5, -.5)
    x.set_xlabel("distance to the held-back people (0 = the same)"); x.spines[["top", "right", "left"]].set_visible(False); x.tick_params(length=0)
    fig.legend(loc="outside upper left", ncols=3, frameon=False)
    fig.savefig(OUT / "gaps.svg", metadata={"Date": None}); plt.close(fig)


FONT = "font-family='-apple-system,Segoe UI,Helvetica,Arial,sans-serif'"
TONE = {"grey": ("#F1EFE8", "#5F5E5A", "#444441"), "blue": ("#E6F1FC", "#1c62b4", "#123f74"), "orange": ("#FDEEE5", "#b34c14", "#74300b")}


def svg(name, w, h, boxes, arrows, frames=()):
    s = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'>",
         "<defs><marker id='a' viewBox='0 0 10 10' refX='8' refY='5' markerWidth='6' markerHeight='6' orient='auto'><path d='M2 1L8 5L2 9' "
         "fill='none' stroke='#73726c' stroke-width='1.5'/></marker></defs>", f"<rect width='{w}' height='{h}' fill='#fff'/>"]
    for x, y, a, b, t in frames:
        s.append(f"<rect x='{x}' y='{y}' width='{a}' height='{b}' rx='12' fill='none' stroke='#B4B2A9' stroke-dasharray='4 4'/>"
                 f"<text x='{x + 16}' y='{y + 20}' font-size='12' fill='#5F5E5A' {FONT}>{t}</text>")
    for p in arrows:
        s.append(f"<path d='{p}' fill='none' stroke='#73726c' stroke-width='1.4' marker-end='url(#a)'/>")
    for x, y, a, b, tone, title, *lines in boxes:
        f, e, t = TONE[tone]
        s.append(f"<rect x='{x}' y='{y}' width='{a}' height='{b}' rx='8' fill='{f}' stroke='{e}'/>")
        top = y + b / 2 - 8.5 * len(lines) + 5
        s.append(f"<text x='{x + a / 2}' y='{top}' text-anchor='middle' font-size='14' font-weight='600' fill='{t}' {FONT}>{title}</text>")
        s += [f"<text x='{x + a / 2}' y='{top + 18 + 16 * i}' text-anchor='middle' font-size='12' fill='{e}' {FONT}>{l}</text>" for i, l in enumerate(lines)]
    (OUT / name).write_text("\n".join(s) + "\n</svg>\n", encoding="utf-8", newline="\n")


def diagrams():
    svg("pipeline.svg", 860, 392, [
        (24, 132, 150, 74, "grey", "You or an agent", "say what to do:", "click, drag, type"),
        (222, 132, 150, 74, "grey", "Steps", "checked and aimed", "at real elements"),
        (436, 48, 180, 62, "blue", "When", "timing models"),
        (436, 122, 180, 62, "blue", "Which way", "motion models"),
        (436, 196, 180, 62, "blue", "Keys and wheel", "rhythm model"),
        (436, 288, 180, 74, "orange", "Guards", "exact target, no detours,", "nothing in the way"),
        (686, 48, 150, 74, "grey", "Your app", "clicked live in Chrome,", "localhost only"),
        (686, 154, 150, 74, "grey", "A video", "recorded, or a cursor", "drawn onto yours"),
        (686, 288, 150, 74, "grey", "Plain numbers", "points and times", "for your own tool")],
        ["M174 169H214", "M372 169H414", "M526 266V282", "M616 325H652V85H680", "M652 191H680", "M652 325H680"],
        [(420, 18, 212, 248, "Learned from recordings")])
    svg("models.svg", 860, 470, [
        (24, 60, 150, 74, "grey", "Task", "distance, direction,", "one person's habits"),
        (222, 60, 180, 74, "blue", "Timing network", "draws 4 times together,", "12 thousand weights"),
        (450, 60, 180, 74, "blue", "Motion network", "draws the whole path,", "621 thousand weights"),
        (678, 60, 158, 74, "orange", "Pick 1 of 16", "first path that a", "viewer would accept"),
        (24, 214, 150, 74, "grey", "Drag or", "double click"),
        (222, 214, 180, 74, "blue", "Small mixtures", "lag, carry, settle;", "gap, second hold"),
        (450, 214, 180, 74, "blue", "Second motion network", "how people move while", "they hold something"),
        (678, 214, 158, 74, "orange", "Pick 1 of 16", "same rules"),
        (24, 368, 150, 74, "grey", "Text or distance", "to scroll"),
        (222, 368, 180, 74, "blue", "Quantile tables", "per kind of key,", "per flick size"),
        (450, 368, 180, 74, "blue", "Linked chance", "one slow beat often", "follows another"),
        (678, 368, 158, 74, "orange", "Cut long pauses", "a demo does not", "stop to think")],
        [f"M{a} {y}H{b}" for y in (97, 251, 405) for a, b in ((174, 216), (402, 444), (630, 672))],
        [(10, 24, 840, 126, "Click"), (10, 178, 840, 126, "Drag and double click"), (10, 332, 840, 126, "Typing and scrolling")])


if __name__ == "__main__":
    diagrams(); gaps(); rhythm()
