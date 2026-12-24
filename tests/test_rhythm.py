import numpy as np

from cursorial.core import Model, Mouse
from cursorial.rhythm import notch_curve


def test_typing_plan():
    text = "Hello there, this is a little test 42!"
    a, b = Mouse(seed=4).hands.type(text), Mouse(seed=4).hands.type(text)
    assert a == b and len(a) == len(text) and a[0][0] == 0
    down, up = np.array(a).T
    assert (np.diff(down) >= 30 - 1e-6).all() and (np.diff(down) <= 700 + 1e-6).all() and (up > down).all()
    last = {}
    for c, d, u in zip(text.lower(), down, up):          # the same key is never pressed while it is still down
        assert last.get(c, -1) <= d
        last[c] = u
    assert Mouse(seed=4).hands.type("") == []


def test_scroll_plan():
    for n in (1, 2, 7, 40):
        t = np.array(Mouse(seed=n).hands.scroll(n))
        assert len(t) == n and t[0] == 0 and (np.diff(t) >= 12 - 1e-6).all() and (np.diff(t) <= 900 + 1e-6).all()
    w = Model().w
    c = notch_curve(w, np.linspace(-50, 400, 100))
    assert c[0] == 0 and abs(c[-1] - 1) < 1e-6 and (np.diff(c) >= -1e-9).all()


def test_rhythm_does_not_touch_the_mouse():
    a, b = Mouse(seed=1), Mouse(seed=1)
    a.hands.type("hello"); a.hands.scroll(9)
    assert np.array_equal(a.move((0, 0), (300, 200)).xy, b.move((0, 0), (300, 200)).xy)
