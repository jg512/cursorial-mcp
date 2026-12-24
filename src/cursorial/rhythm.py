"""Runtime for typing and scrolling: when the next key or wheel notch comes. numpy only.

Both work the same way. A typical value per kind of event, plus the habit of one real person, plus a random part drawn
from what real people do. Neighbouring random parts are linked (someone who hesitates once often hesitates again).
"""
import math

import numpy as np

KEYS = ("letter", "space", "back", "punct", "digit", "shift")
ALPHA = "abcdefghijklmnopqrstuvwxyz "
SLOWEST_KEY, QUICKEST_KEY = 700, 30       # ms between two key presses. A demo does not stop to think
SLOWEST_FLICK = 900                       # ms between two flicks of the wheel; longer pauses are reading, not scrolling


def kind(ch):
    return ("space" if ch in " \n\t" else "digit" if ch.isdigit() else "shift" if ch.isalpha() and ch.isupper()
            else "letter" if ch.isalpha() else "punct")


def linked(n, rho, rng):
    """n random numbers between 0 and 1, each one related to the one before."""
    z = rng.standard_normal(n)
    for i in range(1, n):
        z[i] = rho * z[i - 1] + math.sqrt(1 - rho * rho) * z[i]
    return np.array([0.5 * (1 + math.erf(v / math.sqrt(2))) for v in z])


def draw(table, u):
    """Values from a table of quantiles (one row per event, evenly spaced from 0 to 1)."""
    x = u * (table.shape[1] - 1)
    i = np.minimum(x.astype(int), table.shape[1] - 2)
    r = np.arange(len(u))
    return table[r, i] + (x - i) * (table[r, i + 1] - table[r, i])


def pairs(text):
    """Row in the table of letter pairs for every key after the first, or -1."""
    at = {c: i for i, c in enumerate(ALPHA)}
    ids = [at.get(c.lower(), -1) for c in text]
    return np.array([a * len(ALPHA) + b if a >= 0 and b >= 0 else -1 for a, b in zip(ids, ids[1:])], int)


def raw_typing(w, text, who, rng, speed=0.0):
    """(interval before each key, hold of each key) in ms, as people really type, pauses included."""
    k = np.array([KEYS.index(kind(c)) for c in text])
    n = len(k)
    hold = np.exp(draw(w["ky_hold"][k], linked(n, float(w["ky_rho"][1]), rng)) + who[1])
    gap = np.zeros(n)
    if n > 1:
        row = k[:-1] * len(KEYS) + k[1:]
        p = pairs(text)
        extra = np.where(p >= 0, w["ky_pair"][np.maximum(p, 0)], 0)
        u = linked(n - 1, float(w["ky_rho"][0]), rng)
        gap[1:] = np.exp(w["ky_mid"][row] + (draw(w["ky_gap"][row], u)) * who[2] + extra + who[0] + speed)
    return gap, hold


def typing(w, text, who, rng, speed=0.0):
    """[(press ms, release ms)] for every character, the first press at 0. Long thinking pauses are cut."""
    if not text:
        return []
    gap, hold = raw_typing(w, text, who, rng, speed)
    gap[1:] = np.clip(gap[1:], QUICKEST_KEY, SLOWEST_KEY)
    down = np.cumsum(gap)
    up, last = down + np.clip(hold, 25, 250), {}
    for i, c in enumerate(text):                    # a key must be up again before it can be pressed once more
        c = c.lower()
        if c in last:
            j = last[c]
            up[j] = min(up[j], max(down[i] - 12, down[j] + 10))
        last[c] = i
    return list(zip(down.tolist(), up.tolist()))


def raw_flick(w, n, who, rng):
    """ms between the n notches of one flick of the finger."""
    if n < 2:
        return np.zeros(0)
    u = linked(n - 1, float(w["sc_rho"]), rng)
    row = np.full(n - 1, min(n, len(w["sc_gap"]) + 1) - 2)
    return np.exp(draw(w["sc_gap"][row], u) + who[0])


def raw_flicks(w, count, who, rng):
    """Sizes of `count` flicks (in notches) and the pauses between them in ms."""
    p = w["sc_size"][int(who[2])]
    size = 1 + rng.choice(len(p), count, p=p / p.sum())
    pause = np.exp(draw(np.repeat(w["sc_pause"][None], count, 0), rng.random(count)) + who[1])
    return size, pause


def scrolling(w, notches, who, rng, speed=0.0):
    """Time in ms of every wheel notch needed to cover the way, the first one at 0."""
    t, out, left = 0.0, [], int(notches)
    while left > 0:
        size, pause = raw_flicks(w, 1, who, rng)
        n = min(int(size[0]), left)
        steps = np.clip(raw_flick(w, n, who, rng) * math.exp(speed), 12, 250)
        out += (t + np.r_[0, np.cumsum(steps)]).tolist()
        left -= n
        t = out[-1] + min(max(float(pause[0]) * math.exp(speed), 250), SLOWEST_FLICK)
    return out


def notch_curve(w, age):
    """Share of one notch's way that the page has already moved, `age` ms after the notch."""
    c = w["sc_curve"]
    return np.interp(age, np.linspace(0, float(w["sc_curve_ms"]), len(c)), c, left=0)      # nothing moves before the notch


class Hands:
    """One person's typing and scrolling rhythm. Same seed, same rhythm."""

    def __init__(self, w, style, rng):
        self.w, self.rng = w, rng
        a, b = w["ky_people"], w["sc_people"]
        k, s = a[rng.integers(len(a))], b[rng.integers(len(b))]
        self.key = np.array([0.4 * k[0], 0.4 * k[1], 1 + 0.4 * (k[2] - 1)])
        self.wheel = np.array([0.4 * s[0], 0.4 * s[1], s[2]])
        self.key_speed, self.wheel_speed = style * float(a[:, 0].std()), style * float(b[:, 0].std())

    def type(self, text):
        return typing(self.w, text, self.key, self.rng, self.key_speed)

    def scroll(self, notches):
        return scrolling(self.w, notches, self.wheel, self.rng, self.wheel_speed)
