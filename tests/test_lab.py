import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cursorial.core import Model


def test_numpy_runtime_matches_torch():
    torch = pytest.importorskip("torch")
    from cursorial.lab.train import Flow
    m = Model()
    w = {k: torch.tensor(v, dtype=torch.float64) for k, v in m.w.items()}
    f = Flow(m.w["pca"].shape[0], m.w["fl_inw"].shape[0], int(m.w["fl_blocks"])).double()
    sd = {"f": f.f}
    for a, b in {"inp": "fl_in", "out": "fl_out"}.items():
        sd |= {a + ".weight": w[b + "w"], a + ".bias": w[b + "b"]}
    for i in range(int(m.w["fl_blocks"])):
        for c in "cab":
            sd |= {f"{c}.{i}.weight": w[f"fl{i}{c}w"], f"{c}.{i}.bias": w[f"fl{i}{c}b"]}
    f.load_state_dict(sd)
    r = np.random.default_rng(0)
    x, c = r.standard_normal((7, m.w["pca"].shape[0])), r.standard_normal((7, 7))
    t = f(torch.tensor(x), torch.full((7,), .37, dtype=torch.float64), torch.tensor(c)).detach().numpy()
    assert np.allclose(t, m._vel(x, .37, c), atol=1e-4)


def test_training_is_repeatable(tmp_path):
    if not Path("data/raw/cache_v2.npz").exists():
        pytest.skip("no training data")
    out = [tmp_path / f"{k}.npz" for k in "ab"]
    ps = [subprocess.Popen([sys.executable, "-m", "cursorial.lab.train", "--threads", "1", "--sources", "1", "--timing-steps", "500", "--flow-steps", "500",
                            "--out", str(o)], stdout=subprocess.DEVNULL) for o in out]
    assert [p.wait(240) for p in ps] == [0, 0]
    a, b = (np.load(o) for o in out)
    assert abs(a["cfg_val_loss"] - b["cfg_val_loss"]) < 1e-6 and all(np.allclose(a[k], b[k], atol=1e-6) for k in a.files)
