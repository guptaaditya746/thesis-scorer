"""Shared statistics for the thesis code (scorer, paper-factory, evqa): one exact binomial interval, used everywhere.

paperfactory.numspans, paperfactory.readback and evqa.shortcut import clopper_pearson from here, so a fix lands
once. Standard library only.
"""
from __future__ import annotations

import math


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float] | None:
    """Exact (Clopper-Pearson) 1 - alpha interval of k in n, rounded to 4 decimals; None when n = 0. The binomial CDF
    is summed in log space, so any n works (plain float terms overflow above n ~ 1000)."""
    if n == 0:
        return None

    def cdf(x: int, p: float) -> float:          # P(X <= x), X ~ Binomial(n, p)
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 1.0 if x >= n else 0.0
        lp, lq = math.log(p), math.log1p(-p)
        t = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
             for i in range(x + 1)]
        top = max(t)
        return math.exp(top) * sum(math.exp(v - top) for v in t)

    def solve(f, target: float) -> float:        # f falls as p rises; bisection on [0, 1]
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > target else (lo, mid)
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(lambda p: cdf(k - 1, p), 1 - alpha / 2)
    high = 1.0 if k == n else solve(lambda p: cdf(k, p), alpha / 2)
    return [round(low, 4), round(high, 4)]
