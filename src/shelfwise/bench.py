"""Compares ordering policies on five simulated chains over 117 days."""

from __future__ import annotations

import copy
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .forecast import LEVELS, Forecaster, Unseen
from .plan import orders
from .simulate import PerfectForecast, Planner, RuleOfThumb, SafetyStock, Start, run
from .world import CATEGORIES, CYCLE, WINDOW, Chain

TUNE, TEST, END = 546, 609, 726  # multiples of three, so periods start on an order day
SEEDS = (1, 2, 3, 4, 5)  # chains 91+ were used during development
OURS = "Shelfwise"


def choose_settings(chain: Chain, start: Start) -> tuple[dict, Unseen, Forecaster]:
    """Tune every policy on the nine weeks before the test, against estimated demand."""
    seen = run(chain, RuleOfThumb(), TUNE, TEST, start)[1]
    unseen = Unseen(chain, seen.sales, seen.empty, TEST)
    guess = np.zeros_like(chain.demand)
    guess[:, :TEST] = np.round(unseen.filled)
    old = Forecaster(chain, unseen.filled[:, :TUNE], TUNE)

    def best(options: list, make) -> float:
        return max(options, key=lambda o: run(chain, make(o), TUNE, TEST, start, guess)[0]["profit"])

    before = Unseen.__new__(Unseen)
    before.__dict__ = {**unseen.__dict__, "filled": unseen.filled[:, :TUNE]}
    settings = {
        "extra": best([1.0, 1.2, 1.4, 1.6, 1.9, 2.3], RuleOfThumb),
        "z": best([0.3, 0.7, 1.1, 1.6, 2.2, 3.0], lambda z: SafetyStock(z)),
        "uplift": 2.0,
        "wasted": best([0.1, 0.25, 0.5, 0.8], lambda w: Planner(old, before, w)),
    }
    settings["uplift"] = best([1.5, 2.0, 2.6, 3.2], lambda u: SafetyStock(settings["z"], u))
    return settings, unseen, Forecaster(chain, unseen.filled, TEST)


def quality(chain: Chain, forecaster: Forecaster, history: np.ndarray, corrected: bool = True) -> dict:
    """Forecast error against true demand."""
    days = range(TEST, END, CYCLE)
    truth = np.stack([chain.demand[:, d + 1 : d + 1 + WINDOW].sum(1) for d in days])
    ranges = np.stack([forecaster.predict(history, d, corrected=corrected) for d in days])
    gap = truth[..., None] - ranges
    level = np.array(LEVELS)
    return {
        "off_by": float(np.abs(truth - ranges[..., LEVELS.index(0.5)]).sum() / truth.sum()),
        "bias": float((ranges[..., LEVELS.index(0.5)].sum() - truth.sum()) / truth.sum()),
        "loss": float(np.maximum(level * gap, (level - 1) * gap).mean() / truth.mean()),
        "below": {str(q): float((gap[..., i] <= 0).mean()) for i, q in enumerate(LEVELS)},
    }


def one_chain(seed: int) -> tuple[dict, tuple | None]:
    chain = Chain(seed)
    legacy = RuleOfThumb()
    _, at_tune = run(chain, legacy, 0, TUNE)
    settings, unseen, forecaster = choose_settings(chain, at_tune)
    _, start = run(chain, legacy, TUNE, TEST, at_tune)
    raw, out = start.sales[:, :TEST].astype(float), start.empty[:, :TEST]
    trusting, picky = Forecaster(chain, raw, TEST), Forecaster(chain, raw, TEST, skip=out)
    wasted = settings["wasted"]
    planner = Planner(forecaster, unseen, wasted)
    policies = {
        "Rule of thumb": RuleOfThumb(settings["extra"]),
        "Safety-stock formula": SafetyStock(settings["z"], settings["uplift"]),
        "Sales taken as demand": Planner(trusting, None, wasted),
        "Empty-shelf days dropped": Planner(picky, None, wasted),
        OURS: planner,
        "Perfect forecast": PerfectForecast(),
    }
    result = {name: run(chain, p, TEST, END, start)[0] for name, p in policies.items()}
    trucks = {}
    for size in (1.0, 0.75, 0.6):
        smaller = copy.copy(chain)
        smaller.truck = chain.truck * size
        profit = [
            run(smaller, Planner(forecaster, unseen, wasted, share), TEST, END, start)[0]["profit"]
            for share in (False, True)
        ]
        trucks[f"{size:.0%}"] = {"cut_equally": profit[0], "shared_by_price": profit[1]}
    hidden = out[:, 100:]
    real, sold = chain.demand[:, 100:TEST][hidden], raw[:, 100:][hidden]
    past = chain.demand.astype(float)
    past[:, :TEST] = unseen.filled
    price = np.stack([plan.price for plan in planner.log])
    measured = {
        "policies": result, "trucks": trucks, "settings": settings,
        "hidden_demand": {"share_of_days": float(hidden.mean()), "real": float(real.mean()), "sold": float(sold.mean()),
                          "estimated": float(unseen.filled[:, 100:][hidden].mean())},
        "forecast": quality(chain, forecaster, past), "forecast_uncorrected": quality(chain, forecaster, past, False),
        "deliveries_with_a_full_truck": float((price > 0).mean()),
    }  # fmt: skip
    return measured, (chain, planner) if seed == SEEDS[0] else None


def demo(root: Path, chain: Chain, planner: Planner) -> dict:
    """Data for the demo page, and timing of a full planning run."""
    price = np.stack([plan.price for plan in planner.log])
    usual = np.median(price[price > 0])
    step, store = np.unravel_index(int(np.where(price > 0, np.abs(price - usual), np.inf).argmin()), price.shape)
    plan, terms = planner.log[step], planner.terms(chain)
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        orders(planner.forecaster.predict(planner.history, plan.day), plan.stock, terms)
        times.append(1000 * (time.perf_counter() - t0))
    rows = np.flatnonzero(chain.store == store)
    ahead = chain.discount[:, plan.day + 1 : plan.day + 1 + WINDOW].max(1)
    items = [
        {
            "name": chain.names[i % chain.items],
            "category": CATEGORIES[chain.category[i]],
            "promo": round(float(ahead[i]), 2),
            "ranges": np.round(plan.ranges[i], 2).tolist(),
            "stock": int(plan.stock[i]),
            "margin": round(float(terms.margin[i]), 3),
            "excess": round(float(terms.excess[i]), 4),
            "litres": round(float(terms.litres[i]), 3),
        }
        for i in rows
    ]
    data = {"levels": LEVELS, "truck": round(float(chain.truck[store])), "items": items}
    (root / "docs/demo.js").write_text("window.DEMO = " + json.dumps(data) + ";\n")
    return {"planning_ms": float(np.median(times)), "lines": chain.n}


def _mean(rows: list):
    if isinstance(rows[0], dict):
        return {k: _mean([r[k] for r in rows]) for k in rows[0]}
    return float(np.mean(rows))


def bench(root: Path) -> dict:
    os.environ["OMP_NUM_THREADS"] = "2"  # two threads per chain
    with ProcessPoolExecutor(5, mp_context=mp.get_context("spawn")) as pool:
        done = list(pool.map(one_chain, SEEDS))
    chains, (chain, planner) = [d[0] for d in done], next(d[1] for d in done if d[1])
    speed = demo(root, chain, planner)  # timed after the workers have finished
    result = {"mean": _mean(chains), "chains": chains, "speed": speed}
    (root / "results").mkdir(exist_ok=True)
    (root / "results/metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
