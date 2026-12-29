"""Order quantities under a truck limit.

Without a limit this is the newsvendor quantile. With one, space gets a price (Lagrange
multiplier) found by bisection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .forecast import LEVELS

GRID = np.array([0.0, *LEVELS, 1.0])


def level_for(ranges: np.ndarray, chance: np.ndarray) -> np.ndarray:
    """Interpolated quantile."""
    low = np.maximum(ranges[:, 0] - (ranges[:, 1] - ranges[:, 0]) / 3, 0)
    high = ranges[:, -1] + (ranges[:, -1] - ranges[:, -2])
    points = np.column_stack([low, ranges, high])
    chance = np.clip(chance, 0, 1)
    i = np.clip(np.searchsorted(GRID, chance, side="right") - 1, 0, len(GRID) - 2)
    rows = np.arange(len(points))
    share = (chance - GRID[i]) / (GRID[i + 1] - GRID[i])
    return points[rows, i] + share * (points[rows, i + 1] - points[rows, i])


@dataclass(frozen=True)
class Terms:
    """Planning inputs per store and item."""

    margin: np.ndarray  # margin per unit sold
    excess: np.ndarray  # loss per unit left over
    litres: np.ndarray
    store: np.ndarray
    truck: np.ndarray  # litres per delivery and store


def share_space(ranges: np.ndarray, stock: np.ndarray, terms: Terms) -> tuple[np.ndarray, np.ndarray]:
    """Continuous solution and the price of a litre per store."""
    margin, excess, litres, store, truck = terms.margin, terms.excess, terms.litres, terms.store, terms.truck

    def wanted(price: np.ndarray) -> np.ndarray:
        gain = margin - price[store] * litres
        best = level_for(ranges, gain / (margin + excess))
        # not worth its space at any level
        return np.where(gain > 0, np.maximum(best - stock, 0), 0)

    def load(amount: np.ndarray) -> np.ndarray:
        return np.bincount(store, amount * litres, minlength=len(truck))

    low = np.zeros(len(truck))
    free = wanted(low)
    full = load(free) > truck
    high = np.full(len(truck), (margin / litres).max())
    for _ in range(50):  # load falls with the price, so bisect
        middle = (low + high) / 2
        over = load(wanted(middle)) > truck
        low, high = np.where(over, middle, low), np.where(over, high, middle)
    # Items exactly at the final price take the remaining space.
    less, more = wanted(high), wanted(low)
    gap = load(more) - load(less)
    part = np.clip((truck - load(less)) / np.maximum(gap, 1e-12), 0, 1)
    tight = less + part[store] * (more - less)
    return np.where(full[store], tight, free), np.where(full, high, 0.0)


def whole_units(amount: np.ndarray, litres: np.ndarray, store: np.ndarray, truck: np.ndarray) -> np.ndarray:
    """Round to whole units without exceeding the truck."""
    near = np.floor(amount + 0.5)
    fits = np.bincount(store, near * litres, minlength=len(truck)) <= truck
    return np.where(fits[store], near, np.floor(amount + 1e-9)).astype(int)


def orders(ranges: np.ndarray, stock: np.ndarray, terms: Terms) -> tuple[np.ndarray, np.ndarray]:
    """Whole units and the price per litre."""
    amount, price = share_space(ranges, stock, terms)
    return whole_units(amount, terms.litres, terms.store, terms.truck), price


def cut_to_fit(amount: np.ndarray, litres: np.ndarray, store: np.ndarray, truck: np.ndarray) -> np.ndarray:
    """Baseline: scale every line down by the same factor."""
    load = np.bincount(store, amount * litres, minlength=len(truck))
    share = np.minimum(1, truck / np.maximum(load, 1e-9))
    return whole_units(amount * share[store], litres, store, truck)
