"""Simulated grocery chain with demand, stock, promotions and waste."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CATEGORIES = ("fruit & veg", "dairy", "bakery", "drinks", "snacks", "household")
NAMES = tuple(
    line.split(", ")
    for line in (
        "Tomatoes, Bananas, Apples, Salad, Carrots, Lemons, Potatoes, Berries, Peppers, Grapes, Onions",
        "Milk, Yoghurt, Butter, Mozzarella, Cream, Eggs, Kefir, Feta, Ricotta, Skyr, Oat drink",
        "Bread, Rolls, Croissants, Bagels, Focaccia, Muffins, Rye loaf, Wraps, Pretzels, Buns, Pita",
        "Water, Cola, Orange juice, Iced tea, Beer, Tonic, Lemonade, Coffee, Apple juice, Wine, Tea",
        "Crisps, Chocolate, Nuts, Biscuits, Popcorn, Crackers, Sweets, Granola, Olives, Dates, Raisins",
        "Soap, Dish liquid, Napkins, Detergent, Sponges, Foil, Bin bags, Shampoo, Candles, Batteries, Tape",
    )
)
FRESH_LIFE = 5  # shelf life in days
CYCLE, LEAD = 3, 1  # delivery every three days
WINDOW = CYCLE + LEAD  # days an order has to cover
DAYS, STORES, ITEMS = 730, 12, 50


@dataclass
class Chain:
    """One row per store and item."""

    seed: int
    stores: int = STORES
    items: int = ITEMS
    days: int = DAYS
    demand: np.ndarray = field(init=False)  # true demand, hidden from the planners

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        n, days = self.stores * self.items, self.days
        self.store = np.repeat(np.arange(self.stores), self.items)
        item = np.tile(np.arange(self.items), self.stores)
        category = rng.integers(0, 6, self.items)
        self.category, self.fresh = category[item], category[item] < 3
        rank = [int((category[:i] == category[i]).sum()) for i in range(self.items)]
        self.names = [
            f"{NAMES[c][k % 11]} {k // 11 + 1}".removesuffix(" 1") for c, k in zip(category, rank, strict=True)
        ]
        price = np.exp(rng.normal(1.1, 0.5, self.items)) + 0.6
        self.price = price[item].round(2)
        self.cost = (price * rng.uniform(0.58, 0.76, self.items))[item].round(2)
        self.litres = np.exp(rng.normal(-0.1, 0.6, self.items))[item]
        self.holding = 0.004 * self.cost  # holding cost per unit and day

        # Promotion dates and discounts are known in advance.
        promo = np.zeros((self.items, days))
        for i in range(self.items):
            day = int(rng.integers(5, 60))
            while day < days:
                promo[i, day : day + 7] = rng.uniform(0.15, 0.4)
                day += int(rng.integers(30, 75))
        self.discount = promo[item]
        t = np.arange(days)
        self.weekday = t % 7
        self.holiday = np.isin(t % 365, (5, 92, 93, 120, 226, 304, 341, 356, 357, 358, 364)).astype(float)

        base = np.exp(rng.normal(1.5, 0.9, self.items))[item] * np.exp(rng.normal(0, 0.35, self.stores))[self.store]
        week = np.exp(rng.normal(0, 0.12, (6, 7)) + np.array([-0.12, -0.12, -0.08, 0, 0.18, 0.3, -0.1]))
        year = 1 + rng.uniform(0.05, 0.3, 6)[:, None] * np.sin(2 * np.pi * (t / 365 + rng.random(6)[:, None]))
        drift = np.cumsum(rng.normal(0, 0.012, (n, days)), axis=1) + rng.normal(0, 0.12, n)[:, None] * t / 365
        lift = np.exp(rng.uniform(1.8, 4.0, self.items)[item][:, None] * self.discount)
        after = np.zeros((n, days))  # dip after a promotion
        after[:, 7:] = (self.discount[:, :-7] > 0) & (self.discount[:, 7:] == 0)
        mean = base[:, None] * week[self.category][:, self.weekday] * year[self.category] * np.exp(drift) * lift
        mean *= (1 + 0.45 * self.holiday) * (1 - 0.18 * after * ~self.fresh[:, None])
        shape = rng.uniform(6, 20, n)[:, None]
        self.demand = rng.poisson(mean * rng.gamma(shape, 1 / shape, (n, days)))
        typical = np.bincount(self.store, base * self.litres) * CYCLE
        self.truck = 1.35 * typical  # litres per delivery, tight around Christmas

    @property
    def n(self) -> int:
        return self.stores * self.items

    @property
    def margin(self) -> np.ndarray:
        return self.price - self.cost


class Shelves:
    """Stock by age. Oldest units are sold first, expired units are thrown away."""

    def __init__(self, chain: Chain):
        self.chain = chain
        self.units = np.zeros((chain.n, FRESH_LIFE), dtype=int)  # column 0 is the newest

    @property
    def on_hand(self) -> np.ndarray:
        return self.units.sum(1)

    def receive(self, quantity: np.ndarray) -> None:
        self.units[:, 0] += quantity

    def trade(self, demand: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One day of sales. Returns sold, wasted and stock-out flags."""
        left = demand.copy()
        for age in range(FRESH_LIFE - 1, -1, -1):
            taken = np.minimum(self.units[:, age], left)
            self.units[:, age] -= taken
            left -= taken
        empty = self.on_hand == 0
        old = self.units[:, -1].copy()
        waste = np.where(self.chain.fresh, old, 0)
        self.units[:, 1:] = self.units[:, :-1].copy()
        self.units[:, 0] = 0
        self.units[:, -1] += old - waste
        return demand - left, waste, empty
