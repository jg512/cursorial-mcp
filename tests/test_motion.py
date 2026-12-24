import hashlib

import numpy as np
import pytest

from cursorial.api import motion
from cursorial.core import STYLES, Model, Mouse
from cursorial.render import timeline


def test_lands_inside_target_with_ordered_times():
    m, r = Mouse(seed=1), np.random.default_rng(1)
    for _ in range(300):
        a, b, s = r.uniform(0, 1900, 2), r.uniform(0, 1000, 2), r.uniform(5, 200)
        o = m.move(a, b, s)
        assert np.allclose(o.xy[0], a) and (np.abs(o.xy[-1] - b) <= s / 2).all()
        assert (np.diff(o.t) >= 0).all() and o.t[-1] <= o.press < o.release
        assert np.isfinite(o.xy).all()


def test_seed_style_and_size():
    assert motion([0, 0], [500, 300], seed=4) == motion([0, 0], [500, 300], seed=4)
    assert motion([0, 0], [500, 300], seed=4) != motion([0, 0], [500, 300], seed=5)
    dur = lambda st, size=40: np.median([(lambda o: o.t[-1] - o.delay)(Mouse(st, i).move((0, 0), (700, 200), size)) for i in range(80)])
    assert dur("fast") < dur("normal") < dur("calm")
    assert dur("normal", 10) > dur("normal", 150)


@pytest.mark.parametrize("a,b", [((5, 5), (5, 5)), ((5, 5), (6, 5)), ((0, 0), (3800, 2100)), ((9, 9), (12, 5))])
def test_extreme_distances(a, b):
    o = Mouse(seed=0).move(a, b, 10, bounds=(3840, 2160))
    assert np.isfinite(o.xy).all() and (o.xy >= 0).all() and o.release > o.press


@pytest.mark.parametrize("kw", [dict(size=0), dict(target=[float("nan"), 0]), dict(style="x"), dict(hz=0)])
def test_bad_input(kw):
    with pytest.raises(ValueError):
        motion(**({"start": [0, 0], "target": [10, 10]} | kw))


def test_small_targets_do_not_wander():
    def ratio(size):
        q = []
        for i in range(60):
            o = Mouse(seed=i).move((0, 0), (360, 0), size)
            q.append(np.hypot(*np.diff(o.xy, axis=0).T).sum() / np.hypot(*(o.xy[-1] - o.xy[0])))
        return np.median(q)
    assert ratio(6) < ratio(150) + .12


def test_click_output_is_unchanged():
    """Drags and double clicks must not change the signed-off click model by a single bit (same PC, same numpy)."""
    h = hashlib.sha256()
    for i in range(30):
        r = np.random.default_rng(i)
        o = Mouse(list(STYLES)[i % 3], i).move(r.uniform(0, 700, 2), r.uniform(0, 700, 2), float(r.uniform(8, 120)), bounds=(1280, 720))
        for a in (o.t, o.xy, np.array([o.press, o.release, o.delay])):
            h.update(np.asarray(a, float).tobytes())
    for a in Model().sample(np.full(50, 300.), np.linspace(-3, 3, 50), np.random.default_rng(0)):
        h.update(np.asarray(a, float).tobytes())
    assert h.hexdigest() == "83c391f65ff5810af83e427d3e60dd7483b4e1d7e5e660876649d56fdda046cf"


def test_drag_and_double_plans():
    m = Mouse(seed=3)
    o = m.drag((0, 0), (300, 300), (800, 500), 40, 30, drop_ms=900)
    assert abs(o.release - o.press - 900) < 1e-6 and (np.diff(o.t) >= 0).all() and (np.abs(o.xy[-1] - (800, 500)) <= 15).all()
    for bad in (lambda: m.drag((0, 0), (300, 300), (300, 300), 1, 1), lambda: m.drag((0, 0), (9, 9), (900, 9), drop_ms=20),
                lambda: m.drag((0, 0), (9, 9), (float("nan"), 9))):
        with pytest.raises(ValueError):
            bad()
    plan = timeline([dict(t=1.5, x=300, y=300, double=True), dict(t=4, x=600, y=300, to=[900, 600], to_t=5)], (1280, 720), seed=1)
    (a, d), (b, g) = plan
    assert abs(a + d.held[0][0] - 1500) < 1e-6 and b >= a + d.release and abs(b + g.press - 4000) < 1e-6 and abs(b + g.release - 5000) < 1e-6
    for bad in (dict(to=[1]), dict(to=[5000, 1]), dict(to=[9, 9], double=True), dict(to_t=3), dict(to=[9, 9], to_t=.5)):
        with pytest.raises(ValueError):
            timeline([dict(t=2, x=300, y=300) | bad], (1280, 720))
