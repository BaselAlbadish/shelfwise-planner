"""Day-by-day simulation of an ordering policy.

All policies start with the same stock and see the same customers, but each one builds its own
sales history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .forecast import Forecaster, Unseen
from .plan import Terms, cut_to_fit, orders
from .world import CYCLE, WINDOW, Chain, Shelves


@dataclass
class State:
    """Data available on the evening of ``day``."""

    chain: Chain
    day: int
    sales: np.ndarray
    empty: np.ndarray
    stock: np.ndarray


class Policy(Protocol):
    def order(self, s: State) -> np.ndarray: ...


@dataclass
class RuleOfThumb:
    """Mean sales of four weeks plus a fixed extra."""

    extra: float = 1.35

    def order(self, s: State) -> np.ndarray:
        usual = s.sales[:, max(0, s.day - 27) : s.day + 1].mean(1)
        want = np.maximum(usual * WINDOW * self.extra - s.stock, 0)
        return cut_to_fit(want, s.chain.litres, s.chain.store, s.chain.truck)


@dataclass
class SafetyStock:
    """Safety-stock formula: weekday mean, promotion uplift, z times the spread."""

    z: float = 1.6
    uplift: float = 2.0

    def order(self, s: State) -> np.ndarray:
        d, promo = s.day, s.chain.discount
        weeks = [s.sales[:, d + 1 - 7 * w : d + 1 - 7 * w + WINDOW].sum(1) for w in (1, 2, 3, 4)]
        were = [(promo[:, d + 1 - 7 * w : d + 1 - 7 * w + WINDOW] > 0).mean(1) for w in (1, 2, 3, 4)]
        plain = np.mean([x / (1 + (self.uplift - 1) * p) for x, p in zip(weeks, were, strict=True)], axis=0)
        ahead = (promo[:, d + 1 : d + 1 + WINDOW] > 0).mean(1)
        mean = plain * (1 + (self.uplift - 1) * ahead)
        spread = s.sales[:, d - 27 : d + 1].std(1) * np.sqrt(WINDOW)
        want = np.maximum(mean + self.z * spread - s.stock, 0)
        return cut_to_fit(want, s.chain.litres, s.chain.store, s.chain.truck)


@dataclass
class Plan:
    """Record of one planning run."""

    day: int
    ranges: np.ndarray
    stock: np.ndarray
    price: np.ndarray


@dataclass
class Planner:
    """Shelfwise. ``unseen`` and ``share_truck`` can be turned off for the ablation."""

    forecaster: Forecaster
    unseen: Unseen | None
    wasted: float = 0.3  # share of the cost lost on fresh leftovers
    share_truck: bool = True
    history: np.ndarray | None = None
    upto: int = -1
    log: list[Plan] = field(default_factory=list)

    def terms(self, chain: Chain) -> Terms:
        excess = chain.holding * CYCLE + self.wasted * chain.cost * chain.fresh
        return Terms(chain.margin, excess, chain.litres, chain.store, chain.truck)

    def ranges(self, s: State) -> np.ndarray:
        if self.history is None:
            self.history, self.upto = s.sales.astype(float), s.day
            if self.unseen is not None:
                known = self.unseen.filled.shape[1]
                self.history[:, :known], self.upto = self.unseen.filled, known - 1
        for day in range(self.upto + 1, s.day + 1):
            sold = s.sales[:, day]
            done = self.unseen.complete(self.history, day, sold, s.empty[:, day]) if self.unseen else sold
            self.history[:, day] = done
        self.upto = s.day
        return self.forecaster.predict(self.history, s.day)

    def order(self, s: State) -> np.ndarray:
        terms, ranges = self.terms(s.chain), self.ranges(s)
        if self.share_truck:
            amount, price = orders(ranges, s.stock, terms)
            self.log.append(Plan(s.day, ranges, s.stock, price))
            return amount
        roomy = Terms(terms.margin, terms.excess, terms.litres, terms.store, terms.truck * 1e6)
        return cut_to_fit(orders(ranges, s.stock, roomy)[0].astype(float), terms.litres, terms.store, terms.truck)


@dataclass
class PerfectForecast:
    """Upper bound: knows demand until the next truck."""

    def order(self, s: State) -> np.ndarray:
        c = s.chain
        want = np.maximum(c.demand[:, s.day + 1 : s.day + 1 + WINDOW].sum(1) - s.stock, 0)
        out, left = np.zeros(c.n, int), c.truck.copy()
        for i in np.argsort(-c.margin / c.litres):  # best margin per litre first
            out[i] = min(want[i], int(left[c.store[i]] / c.litres[i]))
            left[c.store[i]] -= out[i] * c.litres[i]
        return out


@dataclass
class Start:
    """History and starting stock."""

    sales: np.ndarray
    empty: np.ndarray
    units: np.ndarray
    due: np.ndarray


def run(
    chain: Chain, policy: Policy, first: int, last: int, start: Start | None = None, demand: np.ndarray | None = None
) -> tuple[dict[str, float], Start]:
    """Simulate days ``first`` to ``last``. Orders go out every third evening and arrive two mornings later."""
    wants, shelves = chain.demand if demand is None else demand, Shelves(chain)
    if start is None:
        sales, empty = np.zeros_like(wants, dtype=int), np.zeros(wants.shape, bool)
        due = (chain.demand[:, :14].mean(1) * WINDOW * 1.5).astype(int)
        shelves.receive(due)
        due = np.zeros(chain.n, int)
    else:
        sales, empty, due = start.sales.copy(), start.empty.copy(), start.due.copy()
        shelves.units = start.units.copy()
    margin = holding = waste = 0.0
    thrown = 0
    for day in range(first, last):
        if day % CYCLE == 2:
            shelves.receive(due)
        sold, old, out = shelves.trade(wants[:, day])
        sales[:, day], empty[:, day] = sold, out
        margin += float((sold * chain.margin).sum())
        holding += float((shelves.on_hand * chain.holding).sum())
        waste += float((old * chain.cost).sum())
        thrown += int(old.sum())
        if day % CYCLE == 0:
            due = policy.order(State(chain, day, sales, empty, shelves.on_hand))
            if (np.bincount(chain.store, due * chain.litres) > chain.truck + 1e-6).any() or (due < 0).any():
                raise ValueError(f"{type(policy).__name__} planned an order that cannot be delivered on day {day}")
    sold, asked = sales[:, first:last], wants[:, first:last]
    fresh = max(int(sold[chain.fresh].sum()), 1)
    money = {
        "profit": margin - holding - waste,
        "margin": margin,
        "holding": holding,
        "waste": waste,
        "served": float(sold.sum() / asked.sum()),
        "empty_days": float(empty[:, first:last].mean()),
        "thrown_away": thrown / (fresh + thrown),
    }
    return money, Start(sales, empty, shelves.units, due)
