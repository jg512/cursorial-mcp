"""The one number used everywhere to compare generated with real behaviour."""
import numpy as np


def gap(a, b):
    """Distance between two distributions, in units of the real spread (0 = identical)."""
    q = np.linspace(0.01, 0.99, 99)
    s = np.subtract(*np.percentile(a, [90, 10])) or a.std() or 1
    return float(np.abs(np.quantile(a, q) - np.quantile(b, q)).mean() / s)
