"""Plain functions shared by the command line and the MCP server."""
from .core import REF_SIZE, Mouse


def motion(start, target, size=REF_SIZE, style="normal", seed=None, hz=60, bounds=None):
    if not 1 <= hz <= 1000:
        raise ValueError("hz must be between 1 and 1000")
    m = Mouse(style, seed).move(start, target, size, bounds)
    ms, xy = m.sampled(hz)
    return {"points": [[round(float(t), 1), round(float(x), 1), round(float(y), 1)] for t, (x, y) in zip(ms, xy)],
            "point_format": "[ms, x, y]", "start_delay_ms": round(m.delay, 1), "arrive_ms": round(float(m.t[-1]), 1),
            "press_ms": round(m.press, 1), "release_ms": round(m.release, 1)}
