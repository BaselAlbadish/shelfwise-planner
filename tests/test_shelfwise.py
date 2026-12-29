import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.stats import nbinom

from shelfwise.forecast import LEVELS, Unseen, average_above, features
from shelfwise.plan import GRID, Terms, cut_to_fit, level_for, orders, share_space
from shelfwise.simulate import PerfectForecast, RuleOfThumb, SafetyStock, State, run
from shelfwise.world import CYCLE, FRESH_LIFE, WINDOW, Chain, Shelves

SMALL = {"stores": 2, "items": 12, "days": 260}


@pytest.fixture(scope="module")
def chain():
    return Chain(91, **SMALL)


@pytest.fixture(scope="module")
def past(chain):
    return run(chain, RuleOfThumb(), 0, 240)


def test_every_unit_is_sold_thrown_away_or_still_there(chain):
    rng, shelves = np.random.default_rng(0), Shelves(chain)
    got = sold = thrown = 0
    for day in range(60):
        if day % CYCLE == 0:
            delivery = rng.integers(0, 30, chain.n)
            shelves.receive(delivery)
            got += delivery
        s, w, empty = shelves.trade(rng.poisson(6, chain.n))
        sold, thrown = sold + s, thrown + w
        assert (shelves.units >= 0).all() and (shelves.on_hand[empty] == 0).all()
    assert (got == sold + thrown + shelves.on_hand).all()
    assert (thrown[~chain.fresh] == 0).all() and thrown[chain.fresh].sum() > 0


def test_fresh_food_lasts_exactly_its_shelf_life(chain):
    shelves = Shelves(chain)
    shelves.receive(np.full(chain.n, 5))
    waste = [shelves.trade(np.zeros(chain.n, int))[1] for _ in range(FRESH_LIFE)]
    assert sum(w.sum() for w in waste[:-1]) == 0
    assert (waste[-1] == np.where(chain.fresh, 5, 0)).all()


def test_planners_cannot_see_the_future(chain, past):
    sales, demand = past[1].sales, chain.demand.copy()
    altered = sales.astype(float).copy()
    altered[:, 201:] = 1e6
    a, b = features(chain, sales.astype(float), 200, WINDOW), features(chain, altered, 200, WINDOW)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    state = State(chain, 200, sales, past[1].empty, past[1].units.sum(1))
    before = [p.order(state) for p in (RuleOfThumb(), SafetyStock())]
    chain.demand[:, 201:] += 50
    after = [p.order(state) for p in (RuleOfThumb(), SafetyStock())]
    chain.demand[:] = demand
    assert all(np.array_equal(x, y) for x, y in zip(before, after, strict=True))


def test_average_above_matches_a_direct_sum():
    mean, spread, least = np.array([3.0, 8.0, 0.4]), 0.15, np.array([4, 0, 2])
    k = np.arange(400)
    for m, low, got in zip(mean, least, average_above(mean, spread, least), strict=True):
        p = nbinom.pmf(k, 1 / spread, 1 / (1 + spread * m))
        assert got == pytest.approx((k * p)[low:].sum() / p[low:].sum(), rel=1e-6)


def test_estimates_are_closer_to_real_demand_than_sales(chain, past):
    sales, empty = past[1].sales, past[1].empty
    filled = Unseen(chain, sales, empty, 240, rounds=1).filled
    hidden = empty[:, 100:240]
    real = chain.demand[:, 100:240][hidden].mean()
    assert (filled >= sales[:, :240]).all() and np.array_equal(filled[~empty[:, :240]], sales[:, :240][~empty[:, :240]])
    assert abs(filled[:, 100:][hidden].mean() - real) < 0.5 * abs(sales[:, 100:240][hidden].mean() - real)


def problem(n=30, seed=0, room=0.6):
    rng = np.random.default_rng(seed)
    centre = rng.uniform(5, 60, n)
    ranges = centre[:, None] * (1 + np.linspace(-0.6, 0.9, len(LEVELS)))
    margin, litres = rng.uniform(0.3, 4, n), rng.uniform(0.3, 3, n)
    excess = rng.uniform(0.02, 1.5, n)
    truck = np.array([room * (level_for(ranges, margin / (margin + excess)) * litres).sum()])
    return ranges, Terms(margin, excess, litres, np.zeros(n, int), truck)


def expected_value(ranges, terms, stock):
    """Expected profit per line at a stock level."""
    total = 0.0
    for i, s in enumerate(stock):
        units = np.arange(0.005, s, 0.01)
        low = max(ranges[i, 0] - (ranges[i, 1] - ranges[i, 0]) / 3, 0)
        points = [low, *ranges[i], 2 * ranges[i, -1] - ranges[i, -2]]
        sells = 1 - np.interp(units, points, GRID)
        total += 0.01 * (sells * terms.margin[i] - (1 - sells) * terms.excess[i]).sum()
    return total


@pytest.mark.parametrize("room", [0.05, 0.3, 0.6, 0.9])
@pytest.mark.parametrize("seed", range(3))
def test_sharing_a_full_truck_matches_a_linear_program(seed, room):
    """An LP solver on the discretised problem must not find a better plan."""
    ranges, terms = problem(n=8, seed=seed, room=room)
    amount, price = share_space(ranges, np.zeros(8), terms)
    assert price[0] > 0 and (amount * terms.litres).sum() == pytest.approx(terms.truck[0], rel=1e-6)
    step, value, space, bounds = 0.25, [], [], []
    for i in range(8):
        low = max(ranges[i, 0] - (ranges[i, 1] - ranges[i, 0]) / 3, 0)
        points = [low, *ranges[i], 2 * ranges[i, -1] - ranges[i, -2]]
        for at in np.arange(step / 2, points[-1], step):
            sells = 1 - np.interp(at, points, GRID)
            value.append(-(sells * terms.margin[i] - (1 - sells) * terms.excess[i]))
            space.append(terms.litres[i])
            bounds.append((0, step))
    best = -linprog(value, A_ub=[space], b_ub=terms.truck, bounds=bounds).fun
    assert expected_value(ranges, terms, amount) == pytest.approx(best, rel=0.002)


@pytest.mark.parametrize("room", [0.0, 0.01, 0.1, 0.5, 0.99, 1.0, 3.0])
def test_no_plan_ever_overloads_the_truck(room):
    for seed in range(20):
        ranges, terms = problem(seed=seed, room=room)
        cut = cut_to_fit(ranges[:, 5], terms.litres, terms.store, terms.truck)
        for amount in (orders(ranges, np.zeros(30), terms)[0], cut):
            assert (amount >= 0).all() and (amount * terms.litres).sum() <= terms.truck[0]


def test_sharing_by_price_beats_cutting_equally():
    ranges, terms = problem(room=0.5)
    smart, _ = orders(ranges, np.zeros(30), terms)
    roomy = Terms(terms.margin, terms.excess, terms.litres, terms.store, terms.truck * 1e6)
    equal = cut_to_fit(orders(ranges, np.zeros(30), roomy)[0].astype(float), terms.litres, terms.store, terms.truck)
    assert (equal * terms.litres).sum() <= terms.truck[0]
    assert expected_value(ranges, terms, smart) > expected_value(ranges, terms, equal)


def test_space_is_free_when_the_truck_is_big_enough():
    ranges, terms = problem(room=1.2)
    amount, price = orders(ranges, np.zeros(30), terms)
    assert price[0] == 0
    assert np.abs(amount - level_for(ranges, terms.margin / (terms.margin + terms.excess))).max() <= 0.5


def test_stock_on_the_shelf_reduces_the_order():
    ranges, terms = problem(room=5)
    empty, _ = orders(ranges, np.zeros(30), terms)
    stocked, _ = orders(ranges, np.full(30, 7.0), terms)
    assert (stocked <= empty).all() and (orders(ranges, np.full(30, 1e4), terms)[0] == 0).all()


def test_higher_levels_never_ask_for_less():
    ranges, _ = problem()
    path = np.stack([level_for(ranges, np.full(30, q)) for q in np.linspace(0, 1, 50)])
    assert (np.diff(path, axis=0) >= -1e-9).all()


def test_knowing_demand_beats_the_rule_of_thumb(chain, past):
    start = run(chain, RuleOfThumb(), 0, 150)[1]
    rule, perfect = (run(chain, p, 150, 240, start)[0] for p in (RuleOfThumb(), PerfectForecast()))
    assert perfect["profit"] > rule["profit"] and perfect["served"] > rule["served"]
