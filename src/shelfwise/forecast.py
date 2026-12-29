"""Quantile forecasts of demand until the next delivery."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import nbinom
from sklearn.ensemble import HistGradientBoostingRegressor

from .world import WINDOW, Chain

LEVELS = (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.96, 0.99)
WARM_UP = 60


def features(chain: Chain, demand: np.ndarray, day: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Features for the ``length`` days after ``day``, scaled by the item's recent level."""
    past = demand[:, max(0, day - 90) : day + 1]
    scale = past[:, -28:].mean(1) + 0.15
    ahead = slice(day + 1, day + 1 + length)
    promo, recent = chain.discount[:, ahead], chain.discount[:, day - 27 : day + 1]
    same_days = [demand[:, day + 1 - 7 * w : day + 1 - 7 * w + length].mean(1) / scale for w in (1, 2, 3, 4)]
    quiet = recent == 0
    normal = (past[:, -28:] * quiet).sum(1) / np.maximum(quiet.sum(1), 1)
    last_week = slice(day - 6, day + 1)
    n = chain.n
    columns = [
        np.log(scale), past[:, -3:].mean(1) / scale, past[:, -7:].mean(1) / scale, past.mean(1) / scale, normal / scale,
        past[:, -28:].std(1) / scale, *same_days, promo.mean(1), promo.max(1), chain.discount[:, last_week].mean(1),
        recent.mean(1), np.full(n, chain.holiday[ahead].sum()), np.full(n, chain.holiday[last_week].sum()),
        np.full(n, (day + 1) % 7), np.full(n, np.sin(2 * np.pi * day / 365)), np.full(n, np.cos(2 * np.pi * day / 365)),
        chain.category, np.log(chain.price),
    ]  # fmt: skip
    return np.column_stack(columns), scale


def _stack(chain: Chain, demand: np.ndarray, days: range, length: int) -> tuple[np.ndarray, np.ndarray]:
    parts = [features(chain, demand, d, length) for d in days]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


class Unseen:
    """Estimates demand on days with an empty shelf (censored sales).

    Sales are a lower bound, so the estimate is E[D given D >= sales]. The model is refitted on the
    completed history, as in EM.
    """

    def __init__(self, chain: Chain, sales: np.ndarray, empty: np.ndarray, end: int, rounds: int = 2):
        self.chain = chain
        self.filled = sales[:, :end].astype(float)
        sold, out = sales[:, :end], empty[:, :end]
        # Start: at least the mean of the same weekday over four weeks.
        for day in range(28, end):
            usual = self.filled[:, [day - 7, day - 14, day - 21, day - 28]].mean(1)
            self.filled[:, day] = np.where(out[:, day], np.maximum(sold[:, day], usual), sold[:, day])
        days = range(WARM_UP, end - 1, 2)
        self.spread = 0.1
        for r in range(rounds):
            x, scale = _stack(chain, self.filled, days, 1)
            y = np.concatenate([self.filled[:, d + 1] for d in days])
            keep = ~np.concatenate([out[:, d + 1] for d in days]) if r == 0 else slice(None)
            self.model = HistGradientBoostingRegressor(max_iter=80, learning_rate=0.1, random_state=0)
            self.model.fit(x[keep], (y / scale)[keep])
            mean = np.maximum(self.model.predict(x[keep]) * scale[keep], 0.02)
            self.spread = float(np.clip((((y[keep] - mean) ** 2 - mean).sum()) / (mean**2).sum(), 0.02, 1.0))
            for day in range(WARM_UP, end - 1):
                self.filled[:, day + 1] = self.complete(self.filled, day + 1, sold[:, day + 1], out[:, day + 1])

    def complete(self, history: np.ndarray, day: int, sold: np.ndarray, empty: np.ndarray) -> np.ndarray:
        """Demand for one day given sales and stock-out."""
        out = sold.astype(float)
        rows = np.flatnonzero(empty)
        if len(rows):
            x, scale = features(self.chain, history, day - 1, 1)
            mean = np.maximum(self.model.predict(x[rows]) * scale[rows], 0.02)
            out[rows] = average_above(mean, self.spread, sold[rows])
        return out


def average_above(mean: np.ndarray, spread: float, least: np.ndarray) -> np.ndarray:
    """Mean of a negative binomial given that it is at least ``least``."""
    size = 1 / spread
    p = size / (size + mean)
    # k P(D=k; r) = mean * P(D=k-1; r+1)
    chance = nbinom.sf(least - 1, size, p)
    partial = mean * nbinom.sf(least - 2, size + 1, p)
    return np.where(chance > 1e-9, partial / np.maximum(chance, 1e-9), least)


class Forecaster:
    """One gradient boosting model per quantile, corrected on recent weeks."""

    def __init__(self, chain: Chain, demand: np.ndarray, end: int, *, skip: np.ndarray | None = None, recent: int = 60):
        self.chain = chain
        days = range(WARM_UP, end - recent - WINDOW, 4)
        x, scale = _stack(chain, demand, days, WINDOW)
        y = np.concatenate([demand[:, d + 1 : d + 1 + WINDOW].sum(1) for d in days]) / scale
        keep = slice(None)
        if skip is not None:
            keep = ~np.concatenate([skip[:, d + 1 : d + 1 + WINDOW].any(1) for d in days])
        self.models = []
        for q in LEVELS:
            m = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=90,
                learning_rate=0.1,
                max_leaf_nodes=15,
                min_samples_leaf=60,
                random_state=0,
            )
            self.models.append(m.fit(x[keep], y[keep]))
        self.offset = np.zeros(len(LEVELS))
        days = range(end - recent, end - WINDOW)
        x, scale = _stack(chain, demand, days, WINDOW)
        y = np.concatenate([demand[:, d + 1 : d + 1 + WINDOW].sum(1) for d in days]) / scale
        # conformal correction per quantile
        self.offset = np.array([np.quantile(y - m.predict(x), q) for m, q in zip(self.models, LEVELS, strict=True)])

    def predict(self, demand: np.ndarray, day: int, *, corrected: bool = True) -> np.ndarray:
        """Quantiles for the next window, one row per store and item."""
        x, scale = features(self.chain, demand, day, WINDOW)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = np.column_stack([m.predict(x) for m in self.models])
        raw = raw + self.offset * corrected
        return np.maximum(np.maximum.accumulate(raw, axis=1), 0) * scale[:, None]
