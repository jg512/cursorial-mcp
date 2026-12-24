"""Two things to beat: a plain formula, and a step-by-step GRU."""
import math

import numpy as np
import torch
from torch import nn

from ..core import min_jerk
from .data import N


class Formula:
    """Smooth minimum-jerk path, small random bow, log-normal timing around a distance fit."""

    def __init__(self, d, tr):
        self.fit = np.polyfit(np.log(d["D"][tr]), np.log(d["T"][tr]), 1)
        self.sd = np.std(np.log(d["T"][tr]) - np.polyval(self.fit, np.log(d["D"][tr])))
        self.bow = np.std(d["path"][tr][:, N // 2, 1])
        self.other = [(np.mean(l), np.std(l)) for l in (np.log(d[c][tr] + 10) for c in ("dwell", "hold", "delay"))]

    def sample(self, D, ang, rng):
        n = len(D)
        T = np.exp(np.polyval(self.fit, np.log(D)) + rng.normal(0, self.sd, n))
        p = np.repeat(min_jerk(N)[None], n, 0)
        p[:, :, 1] += rng.normal(0, self.bow, (n, 1)) * np.sin(np.pi * p[:, :, 0])
        o = [np.maximum(np.exp(rng.normal(m, s, n)) - 10, 0) for m, s in self.other]
        return p, np.c_[T, np.stack(o, 1)]


class GRU(nn.Module):
    """Predicts the next step from the movement so far (mixture of Gaussians)."""

    def __init__(self, K=6, h=128):
        super().__init__()
        self.K = K
        self.rnn = nn.GRU(2 + 2 + 6, h, 2, batch_first=True)
        self.out = nn.Linear(h, K * 5)

    def dist(self, h):
        o = self.out(h)
        K = self.K
        return o[..., :K], o[..., K:3 * K].unflatten(-1, (K, 2)), o[..., 3 * K:].unflatten(-1, (K, 2)).clamp(-6, 3)

    def nll(self, step, pos, c):
        x = torch.cat([torch.cat([torch.zeros_like(step[:, :1]), step[:, :-1]], 1), pos,
                       c[:, None].expand(-1, step.shape[1], -1)], -1)
        l, m, s = self.dist(self.rnn(x)[0])
        lp = (-0.5 * ((step[:, :, None] - m) / s.exp())**2 - s - 0.5 * math.log(2 * math.pi)).sum(-1)
        return -torch.logsumexp(lp + torch.log_softmax(l, -1), -1).mean()

    @torch.no_grad()
    def sample(self, c, scale):
        n = len(c)
        step, pos, h, out = torch.zeros(n, 1, 2), torch.zeros(n, 1, 2), None, [torch.zeros(n, 2)]
        for _ in range(N - 1):
            y, h = self.rnn(torch.cat([step, pos, c[:, None]], -1), h)
            l, m, s = self.dist(y[:, 0])
            k = torch.distributions.Categorical(logits=l).sample()
            r = torch.arange(n)
            step = (m[r, k] + s[r, k].exp() * torch.randn(n, 2))[:, None]
            pos = pos + step * scale
            out.append(pos[:, 0])
        return torch.stack(out, 1).numpy()
